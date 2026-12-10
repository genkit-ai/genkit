// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

// Package oaitest provides a shared contract test suite and wire helpers for
// OpenAI-compatible provider plugins under plugins/compat_oai.
package oaitest

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// Contract configures the shared behavioral checks for a compat_oai provider plugin.
type Contract struct {
	Provider         string
	APIKeyEnv        string
	BaseURLEnv       string
	BasePath         string
	DefaultModel     string
	DynamicModel     string
	DynamicSchemaKey string
	ModelsPath       string
	ModelsBody       string
	NewEmpty         func() genkit.Plugin
	NewPlugin        func(apiKey, baseURL string) genkit.Plugin
	ModelRef         func(name string) genkit.ModelRef
	// ModelRefConfig, when set, is the config ModelRef was given; the refs
	// it returns must carry that same value.
	ModelRefConfig     any
	ConfigProps        []string
	ConfigAbsentProps  []string
	ConfigBounds       map[string]map[string]any
	ConfigCheck        func(t *testing.T, props map[string]any)
	UnknownModelCases  map[string]status.Name
	UnknownModelStatus int
	SkipAPIKeyCheck    bool
	SkipPrecedence     bool
	SkipDynamic        bool
	SkipConcurrency    bool
}

// WriteSSE writes OpenAI-compatible SSE data frames followed by [DONE].
func WriteSSE(w http.ResponseWriter, events ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, event := range events {
		_, _ = io.WriteString(w, "data: "+event+"\n\n")
	}
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
}

// ChatCompletionJSON formats a minimal OpenAI chat completion JSON payload.
func ChatCompletionJSON(model, content string) string {
	b, _ := json.Marshal(map[string]any{
		"id":      "c1",
		"object":  "chat.completion",
		"created": 1,
		"model":   model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       map[string]any{"role": "assistant", "content": content},
			"finish_reason": "stop",
		}},
		"usage": map[string]any{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
	})
	return string(b)
}

// Capture records parsed chat completion requests served by NewCaptureServer.
type Capture struct {
	mu      sync.Mutex
	bodies  []map[string]any
	headers []http.Header
}

// NewCaptureServer starts an httptest.Server that records each request's JSON
// body and headers and replies with a standard chat completion.
func NewCaptureServer(t *testing.T, model, reply string) (*httptest.Server, *Capture) {
	t.Helper()
	cap := &Capture{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		cap.mu.Lock()
		cap.bodies = append(cap.bodies, body)
		cap.headers = append(cap.headers, r.Header.Clone())
		cap.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, ChatCompletionJSON(model, reply))
	}))
	t.Cleanup(srv.Close)
	return srv, cap
}

// LastBody returns the JSON body of the most recent captured request.
func (c *Capture) LastBody(t *testing.T) map[string]any {
	t.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.bodies) == 0 {
		t.Fatal("no requests captured")
	}
	return c.bodies[len(c.bodies)-1]
}

// Headers returns a copy of all captured request headers.
func (c *Capture) Headers() []http.Header {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]http.Header, len(c.headers))
	copy(out, c.headers)
	return out
}

// Bodies returns a copy of all captured request JSON bodies.
func (c *Capture) Bodies() []map[string]any {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]map[string]any, len(c.bodies))
	copy(out, c.bodies)
	return out
}

// RunContract executes the standard provider contract checks for c.
func RunContract(t *testing.T, c Contract) {
	t.Helper()

	if !c.SkipAPIKeyCheck && c.NewEmpty != nil && c.APIKeyEnv != "" {
		t.Run("RequiresAPIKey", func(t *testing.T) {
			t.Setenv(c.APIKeyEnv, "")
			// Never silently fall back to OPENAI_API_KEY on a non-OpenAI provider.
			if c.APIKeyEnv != "OPENAI_API_KEY" {
				t.Setenv("OPENAI_API_KEY", "sk-should-not-be-used")
			}
			_, err := c.NewEmpty().Init(t.Context())
			want := c.Provider + " plugin initialization failed: apiKey is required"
			if err == nil || err.Error() != want {
				t.Fatalf("Init() error = %v, want %q", err, want)
			}
		})
	}

	if !c.SkipPrecedence && c.NewPlugin != nil && c.APIKeyEnv != "" && c.BaseURLEnv != "" {
		t.Run("ConfigPrecedence", func(t *testing.T) {
			var mu sync.Mutex
			var rightHit, wrongHit bool
			var gotAuth string

			right := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				rightHit = true
				gotAuth = r.Header.Get("Authorization")
				mu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, ChatCompletionJSON(c.DefaultModel, "ok"))
			}))
			defer right.Close()

			wrong := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				wrongHit = true
				mu.Unlock()
				w.WriteHeader(http.StatusInternalServerError)
			}))
			defer wrong.Close()

			t.Setenv(c.APIKeyEnv, "env-key")
			t.Setenv(c.BaseURLEnv, wrong.URL+c.BasePath)

			ctx := t.Context()
			g := genkit.MustInit(ctx,
				genkit.WithPlugins(c.NewPlugin("struct-key", right.URL+c.BasePath)),
				genkit.WithDefaultModel(c.Provider+"/"+c.DefaultModel),
			)
			t.Cleanup(func() { _ = g.Close() })

			if _, err := genkit.Generate(ctx, g, genkit.WithPrompt("hi")); err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			mu.Lock()
			defer mu.Unlock()
			if !rightHit || wrongHit {
				t.Fatalf("rightHit = %v, wrongHit = %v, want struct config to beat env vars", rightHit, wrongHit)
			}
			if gotAuth != "Bearer struct-key" {
				t.Errorf("Authorization = %q, want %q", gotAuth, "Bearer struct-key")
			}
		})
	}

	if c.ModelRef != nil || len(c.ConfigProps) > 0 || len(c.ConfigAbsentProps) > 0 || len(c.ConfigBounds) > 0 || c.ConfigCheck != nil {
		t.Run("ModelRefAndConfigSchema", func(t *testing.T) {
			fullName := c.Provider + "/" + c.DefaultModel
			if c.ModelRef != nil {
				for _, name := range []string{c.DefaultModel, fullName} {
					ref := c.ModelRef(name)
					if ref.Name() != fullName {
						t.Errorf("ModelRef(%q).Name() = %q, want %q", name, ref.Name(), fullName)
					}
					if c.ModelRefConfig != nil && ref.Config() != c.ModelRefConfig {
						t.Errorf("ModelRef(%q).Config() = %v, want %v", name, ref.Config(), c.ModelRefConfig)
					}
				}
			}
			if len(c.ConfigProps) == 0 && len(c.ConfigAbsentProps) == 0 && len(c.ConfigBounds) == 0 && c.ConfigCheck == nil {
				return
			}
			g := genkit.MustInit(t.Context(), genkit.WithPlugins(c.NewPlugin("test-key", "http://127.0.0.1:0"+c.BasePath)))
			t.Cleanup(func() { _ = g.Close() })
			m := genkit.LookupModel(g, fullName)
			if m == nil {
				t.Fatalf("%s not registered by Init", fullName)
			}
			modelMeta := m.Desc().Metadata["model"].(map[string]any)
			schema, ok := modelMeta["customOptions"].(map[string]any)
			if !ok {
				t.Fatalf("customOptions missing, got %v", modelMeta["customOptions"])
			}
			props, ok := schema["properties"].(map[string]any)
			if !ok {
				t.Fatalf("customOptions has no properties: %v", schema)
			}
			for _, key := range c.ConfigProps {
				if props[key] == nil {
					t.Errorf("config schema missing property %q", key)
				}
			}
			for _, key := range c.ConfigAbsentProps {
				if props[key] != nil {
					t.Errorf("config schema should not advertise %q", key)
				}
			}
			for field, bounds := range c.ConfigBounds {
				prop, _ := props[field].(map[string]any)
				for key, want := range bounds {
					if got := prop[key]; !reflect.DeepEqual(got, want) {
						t.Errorf("%s.%s = %#v, want %#v", field, key, got, want)
					}
				}
			}
			if c.ConfigCheck != nil {
				c.ConfigCheck(t, props)
			}
		})
	}

	if !c.SkipDynamic && c.DynamicModel != "" && c.NewPlugin != nil {
		t.Run("DynamicListingAndResolution", func(t *testing.T) {
			modelsPath := c.ModelsPath
			if modelsPath == "" {
				modelsPath = c.BasePath + "/models"
			}
			modelsBody := c.ModelsBody
			if modelsBody == "" {
				modelsBody = fmt.Sprintf(`{"object":"list","data":[{"id":%q,"object":"model","owned_by":%q}]}`, c.DynamicModel, c.Provider)
			}

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				if r.URL.Path == modelsPath {
					_, _ = io.WriteString(w, modelsBody)
					return
				}
				_, _ = io.WriteString(w, ChatCompletionJSON(c.DynamicModel, "resolved"))
			}))
			defer server.Close()

			ctx := t.Context()
			plugin := c.NewPlugin("test-key", server.URL+c.BasePath)
			g := genkit.MustInit(ctx, genkit.WithPlugins(plugin))
			t.Cleanup(func() { _ = g.Close() })

			dyn, ok := plugin.(genkit.DynamicPlugin)
			if !ok {
				t.Fatalf("%T does not implement genkit.DynamicPlugin", plugin)
			}
			descs, err := dyn.ListActions(ctx)
			if err != nil {
				t.Fatalf("ListActions() error = %v", err)
			}
			wantName := c.Provider + "/" + c.DynamicModel
			var listed *action.Desc
			for i := range descs {
				if descs[i].Name == wantName {
					listed = &descs[i]
					break
				}
			}
			if listed == nil {
				t.Fatalf("ListActions() missing %q", wantName)
			}
			if c.DynamicSchemaKey != "" {
				modelMeta := listed.Metadata["model"].(map[string]any)
				schema, _ := modelMeta["customOptions"].(map[string]any)
				props, _ := schema["properties"].(map[string]any)
				if props[c.DynamicSchemaKey] == nil {
					t.Errorf("listed model schema missing %q", c.DynamicSchemaKey)
				}
			}

			resp, err := genkit.Generate(ctx, g,
				genkit.WithModelName(wantName),
				genkit.WithPrompt("hi"),
			)
			if err != nil {
				t.Fatalf("Generate(%q) error = %v", wantName, err)
			}
			if got := resp.Text(); got != "resolved" {
				t.Errorf("Text() = %q, want %q", got, "resolved")
			}
		})
	}

	if len(c.UnknownModelCases) > 0 && c.NewPlugin != nil {
		t.Run("UnknownModelStatus", func(t *testing.T) {
			httpStatus := c.UnknownModelStatus
			if httpStatus == 0 {
				httpStatus = http.StatusBadRequest
			}
			for body, want := range c.UnknownModelCases {
				for _, stream := range []bool{false, true} {
					server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						w.Header().Set("Content-Type", "application/json")
						w.WriteHeader(httpStatus)
						_, _ = io.WriteString(w, body)
					}))
					g := genkit.MustInit(t.Context(), genkit.WithPlugins(c.NewPlugin("test-key", server.URL+c.BasePath)))
					opts := []genkit.GenerateOption{
						genkit.WithModelName(c.Provider + "/no-such-model"),
						genkit.WithPrompt("hi"),
					}
					if stream {
						opts = append(opts, genkit.WithStreaming(func(context.Context, *genkit.ModelResponseChunk) error { return nil }))
					}
					_, err := genkit.Generate(t.Context(), g, opts...)
					_ = g.Close()
					server.Close()
					if got := status.Of(err); got != want {
						t.Errorf("stream=%v body %s: status = %q, want %q (err: %v)", stream, body, got, want, err)
					}
				}
			}
		})
	}

	if !c.SkipConcurrency && c.NewPlugin != nil && c.DefaultModel != "" {
		t.Run("ConcurrentGenerateAndStream", func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct {
					Model    string `json:"model"`
					Stream   bool   `json:"stream"`
					Messages []struct {
						Role    string `json:"role"`
						Content any    `json:"content"`
					} `json:"messages"`
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				var prompt string
				for _, m := range body.Messages {
					if m.Role == "user" {
						switch v := m.Content.(type) {
						case string:
							prompt = v
						case []any:
							if len(v) > 0 {
								if part, ok := v[0].(map[string]any); ok {
									prompt, _ = part["text"].(string)
								}
							}
						}
					}
				}
				if body.Stream {
					chunk1, _ := json.Marshal(map[string]any{
						"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": body.Model,
						"choices": []map[string]any{{"index": 0, "delta": map[string]any{"role": "assistant", "content": "echo:"}, "finish_reason": nil}},
					})
					chunk2, _ := json.Marshal(map[string]any{
						"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": body.Model,
						"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": prompt}, "finish_reason": nil}},
					})
					done, _ := json.Marshal(map[string]any{
						"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": body.Model,
						"choices": []map[string]any{{"index": 0, "delta": map[string]any{}, "finish_reason": "stop"}},
					})
					WriteSSE(w, string(chunk1), string(chunk2), string(done))
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, ChatCompletionJSON(body.Model, "echo:"+prompt))
			}))
			defer server.Close()

			ctx := t.Context()
			g := genkit.MustInit(ctx,
				genkit.WithPlugins(c.NewPlugin("test-key", server.URL+c.BasePath)),
				genkit.WithDefaultModel(c.Provider+"/"+c.DefaultModel),
			)
			t.Cleanup(func() { _ = g.Close() })

			const workers = 16
			start := make(chan struct{})
			errCh := make(chan error, workers)
			var wg sync.WaitGroup
			wg.Add(workers)
			for i := range workers {
				go func(id int) {
					defer wg.Done()
					<-start
					tag := fmt.Sprintf("w-%d", id)
					want := "echo:" + tag
					if id%2 == 0 {
						resp, err := genkit.Generate(ctx, g, genkit.WithPrompt(tag))
						if err != nil {
							errCh <- fmt.Errorf("worker %d unary: %w", id, err)
							return
						}
						if resp.Text() != want {
							errCh <- fmt.Errorf("worker %d unary = %q, want %q", id, resp.Text(), want)
						}
						return
					}
					var sb strings.Builder
					resp, err := genkit.Generate(ctx, g,
						genkit.WithPrompt(tag),
						genkit.WithStreaming(func(_ context.Context, chunk *genkit.ModelResponseChunk) error {
							sb.WriteString(chunk.Text())
							return nil
						}),
					)
					if err != nil {
						errCh <- fmt.Errorf("worker %d stream: %w", id, err)
						return
					}
					if resp.Text() != want || sb.String() != want {
						errCh <- fmt.Errorf("worker %d stream = (%q, %q), want %q", id, sb.String(), resp.Text(), want)
					}
				}(i)
			}
			close(start)
			wg.Wait()
			close(errCh)
			for err := range errCh {
				t.Error(err)
			}
		})
	}
}
