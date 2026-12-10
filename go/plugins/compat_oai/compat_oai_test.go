// Copyright 2025 Google LLC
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

package compat_oai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

// headerRecordingServer serves one chat completion and reports the headers of
// the last request it answered.
func headerRecordingServer(t *testing.T) (url string, lastHeader func() http.Header) {
	t.Helper()
	var mu sync.Mutex
	var header http.Header
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		header = r.Header.Clone()
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id":"c1","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
		}`)
	}))
	t.Cleanup(server.Close)
	return server.URL, func() http.Header {
		mu.Lock()
		defer mu.Unlock()
		return header
	}
}

// assertHeaderAbsent fails unless the header carries no values at all.
// [http.Header.Get] cannot tell an absent header from one sent with an empty
// value, and clearing the identity without a WithHeaderDel leaves exactly
// that on the wire, so asserting on Get would pass either way.
func assertHeaderAbsent(t *testing.T, header http.Header, name string) {
	t.Helper()
	if values := header.Values(name); len(values) != 0 {
		t.Errorf("%s = %q, want the header dropped rather than blanked", name, values)
	}
}

// generateOnce runs one request through an initialized plugin.
func generateOnce(t *testing.T, o *OpenAICompatible) {
	t.Helper()
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	genkit.RegisterAction(g, o.NewModel("m", genkit.ModelOptions{}))
	if _, err := genkit.Generate(ctx, g, genkit.WithModelName(o.Provider+"/m"), genkit.WithPrompt("hi")); err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
}

// TestInitDropsInheritedOpenAIIdentity pins the boundary the OpenAI SDK does
// not draw for us: openai.NewClient prepends OPENAI_API_KEY, OPENAI_ORG_ID,
// and OPENAI_PROJECT_ID to every client, so a plugin serving another provider
// would forward OpenAI's identity to that provider's endpoint. None of the
// three may reach the wire, whether the plugin configures a key of its own or
// not, and the plugin's own key must survive the scrub.
func TestInitDropsInheritedOpenAIIdentity(t *testing.T) {
	tests := []struct {
		name     string
		apiKey   string
		wantAuth string
	}{
		{
			name:     "provider key wins",
			apiKey:   "provider-key",
			wantAuth: "Bearer provider-key",
		},
		{
			// The plugins that fail on a missing key never get here; a
			// plugin that instead authenticates out of Opts, or not at all,
			// must send nothing rather than OpenAI's key.
			name:     "no key sends none",
			apiKey:   "",
			wantAuth: "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OPENAI_API_KEY", "sk-must-not-leak")
			t.Setenv("OPENAI_ORG_ID", "org-must-not-leak")
			t.Setenv("OPENAI_PROJECT_ID", "proj-must-not-leak")

			url, lastHeader := headerRecordingServer(t)
			o := &OpenAICompatible{Provider: "testprovider", APIKey: tt.apiKey, BaseURL: url}
			o.Init(context.Background())
			generateOnce(t, o)

			got := lastHeader()
			if tt.wantAuth == "" {
				assertHeaderAbsent(t, got, "Authorization")
			} else if auth := got.Get("Authorization"); auth != tt.wantAuth {
				t.Errorf("Authorization = %q, want %q", auth, tt.wantAuth)
			}
			assertHeaderAbsent(t, got, "OpenAI-Organization")
			assertHeaderAbsent(t, got, "OpenAI-Project")
		})
	}
}

// TestInitOptsOverrideTheIdentityScrub pins the scrub as a floor rather than a
// ban: it applies before what the plugin composes, so a plugin that wants an
// OpenAI-shaped header sets it and wins. This is how the openai plugin keeps
// serving its own organization and project.
func TestInitOptsOverrideTheIdentityScrub(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-must-not-leak")
	t.Setenv("OPENAI_ORG_ID", "org-must-not-leak")
	t.Setenv("OPENAI_PROJECT_ID", "proj-must-not-leak")

	url, lastHeader := headerRecordingServer(t)
	o := &OpenAICompatible{
		Provider: "testprovider",
		APIKey:   "provider-key",
		BaseURL:  url,
		Opts: []option.RequestOption{
			option.WithOrganization("org-chosen"),
			option.WithProject("proj-chosen"),
		},
	}
	o.Init(context.Background())
	generateOnce(t, o)

	got := lastHeader()
	if org := got.Get("OpenAI-Organization"); org != "org-chosen" {
		t.Errorf("OpenAI-Organization = %q, want the configured organization", org)
	}
	if project := got.Get("OpenAI-Project"); project != "proj-chosen" {
		t.Errorf("OpenAI-Project = %q, want the configured project", project)
	}
	if auth := got.Get("Authorization"); auth != "Bearer provider-key" {
		t.Errorf("Authorization = %q, want the plugin's own key", auth)
	}
}

// TestClientForKeyKeepsTheIdentityScrub pins the scrub on the second place a
// client is built. A per-request key override clones the plugin's options, so
// the scrub has to live in them rather than only in the client Init makes.
func TestClientForKeyKeepsTheIdentityScrub(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-must-not-leak")
	t.Setenv("OPENAI_ORG_ID", "org-must-not-leak")
	t.Setenv("OPENAI_PROJECT_ID", "proj-must-not-leak")

	url, lastHeader := headerRecordingServer(t)
	o := &OpenAICompatible{Provider: "testprovider", APIKey: "provider-key", BaseURL: url}
	o.Init(context.Background())

	client := o.clientForKey("request-key")
	if _, err := client.Chat.Completions.New(context.Background(), openai.ChatCompletionNewParams{
		Model:    "m",
		Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage("hi")},
	}); err != nil {
		t.Fatalf("Completions.New() error = %v", err)
	}

	got := lastHeader()
	if auth := got.Get("Authorization"); auth != "Bearer request-key" {
		t.Errorf("Authorization = %q, want the per-request key", auth)
	}
	assertHeaderAbsent(t, got, "OpenAI-Organization")
	assertHeaderAbsent(t, got, "OpenAI-Project")
}

// TestSDKModelsCountReasoningApart pins that every path to a model whose
// config is the SDK's request type reads usage by the plugin's
// SeparateReasoningTokens. A response with no total_tokens leaves nothing
// else to decide by, so a path that drops the flag subtracts reasoning the
// provider counted apart from the completion.
func TestSDKModelsCountReasoningApart(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id":"c1","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":10,"completion_tokens":7,"completion_tokens_details":{"reasoning_tokens":5}}
		}`)
	}))
	t.Cleanup(server.Close)
	o := &OpenAICompatible{Provider: "testprovider", APIKey: "stub", BaseURL: server.URL, SeparateReasoningTokens: true}
	o.Init(context.Background())

	for name, m := range map[string]action.Any{
		"NewModel":           o.NewModel("m", genkit.ModelOptions{}),
		"ResolveAction":      o.ResolveAction(action.TypeModel, "m"),
		"ResolveModelAction": ResolveModelAction(o, action.TypeModel, "m", func(string) genkit.ModelOptions { return genkit.ModelOptions{} }),
	} {
		t.Run(name, func(t *testing.T) {
			resp, err := m.(*genkit.Model).Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}, nil)
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if got := resp.Usage.OutputTokens; got != 7 {
				t.Errorf("OutputTokens = %d, want 7, the reasoning counted apart", got)
			}
		})
	}
}

// TestModelsSendToolMediaByMediaSupport pins that each model constructor
// hands the model's media support to the request builder: media a tool
// returns reaches a model that reads media, and becomes a note for one that
// does not, which would otherwise reject the request or drop the media.
func TestModelsSendToolMediaByMediaSupport(t *testing.T) {
	var mu sync.Mutex
	var body struct {
		Messages []map[string]any `json:"messages"`
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		body.Messages = nil
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decoding request body: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id":"c1","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
		}`)
	}))
	t.Cleanup(server.Close)
	o := &OpenAICompatible{Provider: "testprovider", APIKey: "stub", BaseURL: server.URL}
	o.Init(context.Background())

	messages := []*genkit.Message{
		genkit.NewUserTextMessage("look"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Ref: "call_1", Name: "shot", Input: map[string]any{}})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{
			Ref: "call_1", Name: "shot",
			Content: []*genkit.Part{genkit.NewMediaPart("image/png", "data:image/png;base64,AAA")},
		})),
	}
	for _, media := range []bool{true, false} {
		opts := genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true, Media: media}}
		for name, m := range map[string]*genkit.Model{
			"NewModel":     o.NewModel("m", opts),
			"NewChatModel": NewChatModel[testChatConfig](o, "m", opts),
		} {
			t.Run(fmt.Sprintf("%s/media=%v", name, media), func(t *testing.T) {
				if _, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: messages}, nil); err != nil {
					t.Fatalf("Generate() error = %v", err)
				}
				mu.Lock()
				defer mu.Unlock()
				last := body.Messages[len(body.Messages)-1]
				if media {
					if last["role"] != "user" {
						t.Errorf("last message = %v, want the image in a user message", last)
					}
					return
				}
				const note = "[image/png content omitted: not supported by the model]"
				if last["role"] != "tool" || last["content"] != note {
					t.Errorf("last message = %v, want the tool message with content %q", last, note)
				}
			})
		}
	}
}

// TestInitDoesNotRunMiddlewareOrHTTP pins that warming up openai-go client
// options during Init aborts inside RequestConfig.Apply before any middleware
// or HTTP request executes.
func TestInitDoesNotRunMiddlewareOrHTTP(t *testing.T) {
	var middlewareCalled, httpCalled bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		httpCalled = true
		w.WriteHeader(http.StatusInternalServerError)
	}))
	t.Cleanup(server.Close)

	o := &OpenAICompatible{
		Provider: "warmup-test",
		APIKey:   "test-key",
		BaseURL:  server.URL + "/v1",
		Opts: []option.RequestOption{
			option.WithMiddleware(func(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
				middlewareCalled = true
				return next(req)
			}),
		},
	}
	if _, err := o.Init(t.Context()); err != nil {
		t.Fatalf("Init() error = %v", err)
	}
	if middlewareCalled || httpCalled {
		t.Fatalf("Init ran middleware=%v http=%v, want neither", middlewareCalled, httpCalled)
	}
}
