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
//
// SPDX-License-Identifier: Apache-2.0

package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

var _ genkit.Plugin = (*Ollama)(nil)
var _ genkit.DynamicPlugin = (*Ollama)(nil)

func TestConcatMessages(t *testing.T) {
	tests := []struct {
		name     string
		messages []*genkit.Message
		roles    []genkit.Role
		want     string
	}{
		{
			name: "Single message with matching role",
			messages: []*genkit.Message{
				{
					Role:    genkit.RoleUser,
					Content: []*genkit.Part{genkit.NewTextPart("Hello, how are you?")},
				},
			},
			roles: []genkit.Role{genkit.RoleUser},
			want:  "Hello, how are you?",
		},
		{
			name: "Multiple messages with mixed roles",
			messages: []*genkit.Message{
				{
					Role:    genkit.RoleUser,
					Content: []*genkit.Part{genkit.NewTextPart("Tell me a joke.")},
				},
				{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewTextPart("Why did the scarecrow win an award? Because he was outstanding in his field!")},
				},
			},
			roles: []genkit.Role{genkit.RoleModel},
			want:  "Why did the scarecrow win an award? Because he was outstanding in his field!",
		},
		{
			name: "No matching role",
			messages: []*genkit.Message{
				{
					Role:    genkit.RoleUser,
					Content: []*genkit.Part{genkit.NewTextPart("Any suggestions?")},
				},
			},
			roles: []genkit.Role{genkit.RoleSystem},
			want:  "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			input := &genkit.ModelRequest{Messages: tt.messages}
			got := concatMessages(input, tt.roles)
			if got != tt.want {
				t.Errorf("concatMessages() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestTranslateGenerateChunk(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    *genkit.ModelResponseChunk
		wantErr bool
	}{
		{
			name:  "Valid JSON response",
			input: `{"model": "my-model", "created_at": "2024-06-20T12:34:56Z", "response": "This is a test response."}`,
			want: &genkit.ModelResponseChunk{
				Content: []*genkit.Part{genkit.NewTextPart("This is a test response.")},
			},
			wantErr: false,
		},
		{
			name:    "Invalid JSON",
			input:   `{invalid}`,
			want:    nil,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, _, err := translateGenerateChunk(tt.input)
			if (err != nil) != tt.wantErr {
				t.Errorf("translateGenerateChunk() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr && !equalContent(got.Content, tt.want.Content) {
				t.Errorf("translateGenerateChunk() got = %v, want %v", got, tt.want)
			}
		})
	}
}

// Helper function to compare content
func equalContent(a, b []*genkit.Part) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].IsText() {
			if !b[i].IsText() || a[i].Text != b[i].Text {
				return false
			}
		} else if a[i].IsReasoning() {
			if !b[i].IsReasoning() || a[i].Text != b[i].Text {
				return false
			}
		} else {
			// For other types, we might need more specific checks,
			// but for now return false if kinds don't match or not handled
			return false
		}
	}
	return true
}

func newTestOllama(serverAddress string) *Ollama {
	o := &Ollama{ServerAddress: serverAddress, Timeout: 30}
	o.Init(context.Background())
	return o
}

func modelSupportsMetadata(t *testing.T, desc genkit.ActionDesc) map[string]any {
	t.Helper()
	modelMetadata, ok := desc.Metadata["model"].(map[string]any)
	if !ok {
		t.Fatalf("model metadata has type %T, want map[string]any", desc.Metadata["model"])
	}
	supports, ok := modelMetadata["supports"].(map[string]any)
	if !ok {
		t.Fatalf("model supports metadata has type %T, want map[string]any", modelMetadata["supports"])
	}
	return supports
}

func TestDynamicPlugin(t *testing.T) {
	t.Run("listLocalModels", func(t *testing.T) {
		tests := []struct {
			name       string
			response   ollamaTagsResponse
			statusCode int
			wantCount  int
			wantErr    bool
		}{
			{
				name: "successful response with multiple models",
				response: ollamaTagsResponse{
					Models: []ollamaLocalModel{
						{Name: "llama3:latest", Model: "llama3:latest"},
						{Name: "mistral:7b", Model: "mistral:7b"},
					},
				},
				statusCode: http.StatusOK,
				wantCount:  2,
			},
			{
				name:       "empty model list",
				response:   ollamaTagsResponse{Models: []ollamaLocalModel{}},
				statusCode: http.StatusOK,
				wantCount:  0,
			},
			{
				name:       "server error",
				statusCode: http.StatusInternalServerError,
				wantErr:    true,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path != "/api/tags" {
						t.Errorf("unexpected path: %s", r.URL.Path)
					}
					if r.Method != http.MethodGet {
						t.Errorf("unexpected method: %s", r.Method)
					}
					w.WriteHeader(tt.statusCode)
					if tt.statusCode == http.StatusOK {
						json.NewEncoder(w).Encode(tt.response)
					}
				}))
				defer server.Close()

				o := newTestOllama(server.URL)
				models, err := o.listLocalModels(context.Background())
				if (err != nil) != tt.wantErr {
					t.Errorf("listLocalModels() error = %v, wantErr %v", err, tt.wantErr)
					return
				}
				if !tt.wantErr && len(models) != tt.wantCount {
					t.Errorf("listLocalModels() returned %d models, want %d", len(models), tt.wantCount)
				}
			})
		}
	})

	t.Run("ListActions", func(t *testing.T) {
		t.Run("filters embed models", func(t *testing.T) {
			response := ollamaTagsResponse{
				Models: []ollamaLocalModel{
					{Name: "llama3:latest", Model: "llama3:latest"},
					{Name: "nomic-embed-text:latest", Model: "nomic-embed-text:latest"},
					{Name: "moondream:v2", Model: "moondream:v2"},
				},
			}

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				json.NewEncoder(w).Encode(response)
			}))
			defer server.Close()

			o := newTestOllama(server.URL)
			actions, err := o.ListActions(context.Background())
			if err != nil {
				t.Fatal(err)
			}

			if len(actions) != 2 {
				t.Fatalf("ListActions() returned %d actions, want 2", len(actions))
			}

			names := make(map[string]bool)
			for _, a := range actions {
				names[a.Name] = true
			}
			if !names["ollama/llama3:latest"] {
				t.Error("ListActions() missing ollama/llama3:latest")
			}
			if !names["ollama/moondream:v2"] {
				t.Error("ListActions() missing ollama/moondream:v2")
			}
			if names["ollama/nomic-embed-text:latest"] {
				t.Error("ListActions() should have filtered out embed model")
			}
		})

		t.Run("server unreachable", func(t *testing.T) {
			o := newTestOllama("http://localhost:0")
			actions, err := o.ListActions(context.Background())
			if err == nil {
				t.Error("ListActions() error = nil, want one when the server is unreachable")
			}
			if actions != nil {
				t.Errorf("ListActions() should return nil when server is unreachable, got %v", actions)
			}
		})

		t.Run("preserves dynamic model defaults when capabilities are unavailable", func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/api/tags" {
					json.NewEncoder(w).Encode(ollamaTagsResponse{
						Models: []ollamaLocalModel{{Name: "brand-new-model"}},
					})
					return
				}
				http.NotFound(w, r)
			}))
			defer server.Close()

			actions, err := newTestOllama(server.URL).ListActions(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			if len(actions) != 1 {
				t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
			}
			supports := modelSupportsMetadata(t, actions[0])
			if supports["tools"] != true || supports["media"] != true {
				t.Errorf("fallback supports = %v, want tools and media enabled", supports)
			}
		})

		t.Run("does not fall back for an explicitly empty capabilities list", func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					json.NewEncoder(w).Encode(ollamaTagsResponse{
						Models: []ollamaLocalModel{{Name: "qwen2.5"}},
					})
				case "/api/show":
					json.NewEncoder(w).Encode(map[string]any{"capabilities": []string{}})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			actions, err := newTestOllama(server.URL).ListActions(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			if len(actions) != 1 {
				t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
			}
			supports := modelSupportsMetadata(t, actions[0])
			if supports["tools"] != false || supports["media"] != false {
				t.Errorf("supports = %v, want tools and media disabled", supports)
			}
		})

		t.Run("caches capabilities by model digest", func(t *testing.T) {
			var tagsCalls atomic.Int32
			var showCalls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					digest := "digest-1"
					if tagsCalls.Add(1) == 3 {
						digest = "digest-2"
					}
					_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: []ollamaLocalModel{{
						Name: "qwen2.5", Digest: digest,
					}}})
				case "/api/show":
					showCalls.Add(1)
					_ = json.NewEncoder(w).Encode(map[string]any{"capabilities": []string{"completion", "tools"}})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			o := newTestOllama(server.URL)
			for range 3 {
				actions, err := o.ListActions(t.Context())
				if err != nil {
					t.Fatal(err)
				}
				if len(actions) != 1 {
					t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
				}
			}
			if got := showCalls.Load(); got != 2 {
				t.Fatalf("/api/show calls = %d, want 2 (initial digest and changed digest)", got)
			}
		})

		t.Run("shares discovered capabilities with ResolveAction", func(t *testing.T) {
			var showCalls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: []ollamaLocalModel{{
						Name: "dynamic-model", Digest: "digest-1",
					}}})
				case "/api/show":
					showCalls.Add(1)
					_ = json.NewEncoder(w).Encode(map[string]any{"capabilities": []string{"completion"}})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			o := newTestOllama(server.URL)
			actions, err := o.ListActions(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(actions) != 1 {
				t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
			}
			action := o.ResolveAction(genkit.ActionTypeModel, "dynamic-model")
			if action == nil {
				t.Fatal("ResolveAction() returned nil")
			}
			supports := modelSupportsMetadata(t, action.Desc())
			if supports["tools"] != false || supports["media"] != false {
				t.Errorf("resolved supports = %v, want discovered capabilities", supports)
			}
			if got := showCalls.Load(); got != 1 {
				t.Errorf("/api/show calls = %d, want 1", got)
			}
		})

		t.Run("shares latest-tag capabilities with bare model names", func(t *testing.T) {
			var showCalls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: []ollamaLocalModel{{
						Name: "moondream:latest", Digest: "digest-1",
					}}})
				case "/api/show":
					showCalls.Add(1)
					_ = json.NewEncoder(w).Encode(map[string]any{
						"capabilities": []string{"completion", "vision"},
					})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			o := newTestOllama(server.URL)
			actions, err := o.ListActions(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(actions) != 1 {
				t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
			}

			resolved := o.ResolveAction(genkit.ActionTypeModel, "moondream")
			if resolved == nil {
				t.Fatal("ResolveAction() returned nil")
			}
			resolvedSupports := modelSupportsMetadata(t, resolved.Desc())
			if resolvedSupports["tools"] != false || resolvedSupports["media"] != true {
				t.Errorf("resolved supports = %v, want detected tools=false and media=true", resolvedSupports)
			}

			g := genkit.MustInit(t.Context())
			defined := o.DefineModel(g, ModelDefinition{Name: "moondream", Type: "chat"}, nil)
			definedAction := defined
			definedSupports := modelSupportsMetadata(t, definedAction.Desc())
			if definedSupports["tools"] != false || definedSupports["media"] != true {
				t.Errorf("defined supports = %v, want detected tools=false and media=true", definedSupports)
			}
			if got := showCalls.Load(); got != 1 {
				t.Errorf("/api/show calls = %d, want 1", got)
			}
		})

		t.Run("retries capability detection after a cached failure expires", func(t *testing.T) {
			var showCalls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: []ollamaLocalModel{{
						Name: "recovering-model", Digest: "digest-1",
					}}})
				case "/api/show":
					if showCalls.Add(1) == 1 {
						http.Error(w, "temporarily unavailable", http.StatusServiceUnavailable)
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"capabilities": []string{"completion"}})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			o := newTestOllama(server.URL)
			for range 2 {
				actions, err := o.ListActions(t.Context())
				if err != nil {
					t.Fatal(err)
				}
				if len(actions) != 1 {
					t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
				}
				if got := modelSupportsMetadata(t, actions[0])["tools"]; got != true {
					t.Fatalf("fallback tools support = %v, want true", got)
				}
			}
			if got := showCalls.Load(); got != 1 {
				t.Fatalf("/api/show calls before cache expiry = %d, want 1", got)
			}

			o.capMu.Lock()
			entry := o.capabilitiesCache["recovering-model"]
			entry.expires = time.Now().Add(-time.Second)
			o.capabilitiesCache["recovering-model"] = entry
			o.capMu.Unlock()

			actions, err := o.ListActions(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(actions) != 1 {
				t.Fatalf("ListActions() after recovery returned %d actions, want 1", len(actions))
			}
			if got := modelSupportsMetadata(t, actions[0])["tools"]; got != false {
				t.Errorf("detected tools support after recovery = %v, want false", got)
			}
			if got := showCalls.Load(); got != 2 {
				t.Errorf("/api/show calls after cache expiry = %d, want 2", got)
			}
		})

		t.Run("queries uncached models concurrently", func(t *testing.T) {
			started := make(chan struct{}, 2)
			release := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: []ollamaLocalModel{
						{Name: "model-a", Digest: "a"},
						{Name: "model-b", Digest: "b"},
					}})
				case "/api/show":
					started <- struct{}{}
					<-release
					_ = json.NewEncoder(w).Encode(map[string]any{"capabilities": []string{"completion"}})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			result := make(chan []genkit.ActionDesc, 1)
			go func() {
				actions, err := newTestOllama(server.URL).ListActions(t.Context())
				if err != nil {
					t.Error(err)
				}
				result <- actions
			}()
			for range 2 {
				select {
				case <-started:
				case <-time.After(time.Second):
					close(release)
					t.Fatal("capability requests did not run concurrently")
				}
			}
			close(release)
			if actions := <-result; len(actions) != 2 {
				t.Fatalf("ListActions() returned %d actions, want 2", len(actions))
			}
		})

		t.Run("bounds concurrent capability queries", func(t *testing.T) {
			var active atomic.Int32
			var peak atomic.Int32
			release := make(chan struct{})
			started := make(chan struct{}, maxConcurrentCapabilityQueries+1)
			models := make([]ollamaLocalModel, maxConcurrentCapabilityQueries+2)
			for i := range models {
				models[i] = ollamaLocalModel{
					Name: fmt.Sprintf("model-%d", i), Digest: fmt.Sprintf("digest-%d", i),
				}
			}

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: models})
				case "/api/show":
					current := active.Add(1)
					for {
						previous := peak.Load()
						if current <= previous || peak.CompareAndSwap(previous, current) {
							break
						}
					}
					started <- struct{}{}
					<-release
					active.Add(-1)
					_ = json.NewEncoder(w).Encode(map[string]any{"capabilities": []string{"completion"}})
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			result := make(chan []genkit.ActionDesc, 1)
			go func() {
				actions, err := newTestOllama(server.URL).ListActions(t.Context())
				if err != nil {
					t.Error(err)
				}
				result <- actions
			}()
			for range maxConcurrentCapabilityQueries {
				select {
				case <-started:
				case <-time.After(time.Second):
					close(release)
					t.Fatal("capability queries did not reach the concurrency limit")
				}
			}
			select {
			case <-started:
				close(release)
				t.Fatalf("more than %d capability queries ran concurrently", maxConcurrentCapabilityQueries)
			case <-time.After(50 * time.Millisecond):
			}
			close(release)
			if actions := <-result; len(actions) != len(models) {
				t.Fatalf("ListActions() returned %d actions, want %d", len(actions), len(models))
			}
			if got := peak.Load(); got != maxConcurrentCapabilityQueries {
				t.Errorf("peak concurrent queries = %d, want %d", got, maxConcurrentCapabilityQueries)
			}
		})

		t.Run("cancellation does not return a partial list", func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/tags":
					_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: []ollamaLocalModel{
						{Name: "model-a", Digest: "a"}, {Name: "model-b", Digest: "b"},
					}})
				case "/api/show":
					cancel()
					_ = json.NewEncoder(w).Encode(map[string]any{"capabilities": []string{"completion"}})
				}
			}))
			defer server.Close()

			actions, err := newTestOllama(server.URL).ListActions(ctx)
			if !errors.Is(err, context.Canceled) {
				t.Errorf("ListActions() error = %v, want context.Canceled", err)
			}
			if actions != nil {
				t.Fatalf("ListActions() returned partial actions after cancellation: %v", actions)
			}
		})
	})

	t.Run("ResolveAction", func(t *testing.T) {
		o := newTestOllama("http://localhost:11434")

		t.Run("model action type", func(t *testing.T) {
			action := o.ResolveAction(genkit.ActionTypeModel, "llama3:latest")
			if action == nil {
				t.Fatal("ResolveAction() returned nil for model type")
			}
			desc := action.Desc()
			if desc.Name != "ollama/llama3:latest" {
				t.Errorf("ResolveAction() name = %q, want %q", desc.Name, "ollama/llama3:latest")
			}
		})

		t.Run("non-model action type", func(t *testing.T) {
			action := o.ResolveAction(genkit.ActionTypeExecutablePrompt, "llama3:latest")
			if action != nil {
				t.Error("ResolveAction() should return nil for non-model action type")
			}
		})

		t.Run("preserves dynamic model defaults when capabilities are unavailable", func(t *testing.T) {
			server := httptest.NewServer(http.NotFoundHandler())
			defer server.Close()

			action := newTestOllama(server.URL).ResolveAction(genkit.ActionTypeModel, "brand-new-model")
			if action == nil {
				t.Fatal("ResolveAction() returned nil for model type")
			}
			supports := modelSupportsMetadata(t, action.Desc())
			if supports["tools"] != true || supports["media"] != true {
				t.Errorf("fallback supports = %v, want tools and media enabled", supports)
			}
		})

		t.Run("works before Init", func(t *testing.T) {
			var called atomic.Bool
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				called.Store(true)
				http.Error(w, "unexpected request", http.StatusInternalServerError)
			}))
			defer server.Close()

			o := &Ollama{ServerAddress: server.URL}
			action := o.ResolveAction(genkit.ActionTypeModel, "new-model")
			if action == nil {
				t.Fatal("ResolveAction() returned nil for model type")
			}
			supports := modelSupportsMetadata(t, action.Desc())
			if supports["tools"] != true {
				t.Errorf("resolved model supports = %v, want historical dynamic defaults", supports)
			}
			if called.Load() {
				t.Error("ResolveAction() performed network I/O")
			}
		})
	})

	t.Run("newModel", func(t *testing.T) {
		o := newTestOllama("http://localhost:11434")
		model := o.newModel("test-model", genkit.ModelOptions{Supports: &defaultOllamaSupports})
		if model == nil {
			t.Fatal("newModel() returned nil")
		}
		action := model
		desc := action.Desc()
		if desc.Name != "ollama/test-model" {
			t.Errorf("newModel() name = %q, want %q", desc.Name, "ollama/test-model")
		}
	})
}

func TestParseThinking(t *testing.T) {
	tests := []struct {
		name         string
		content      string
		wantThinking string
		wantRest     string
	}{
		{
			name:         "Single think tag",
			content:      "<think>I am thinking</think>Hello world",
			wantThinking: "I am thinking",
			wantRest:     "Hello world",
		},
		{
			name:         "Single thinking tag",
			content:      "<thinking>I am thinking</thinking>Hello world",
			wantThinking: "I am thinking",
			wantRest:     "Hello world",
		},
		{
			name:         "Multiple think tags",
			content:      "<think>First thought</think> Some text <think>Second thought</think> Final text",
			wantThinking: "First thought\n\nSecond thought",
			wantRest:     "Some text  Final text",
		},
		{
			name:         "Mixed think and thinking tags",
			content:      "<think>First thought</think> <thinking>Second thought</thinking> Final text",
			wantThinking: "First thought\n\nSecond thought",
			wantRest:     "Final text",
		},
		{
			name:         "Multiline thinking",
			content:      "<think>\nLine 1\nLine 2\n</think>Hello",
			wantThinking: "Line 1\nLine 2",
			wantRest:     "Hello",
		},
		{
			name:         "No thinking tags",
			content:      "Just plain text",
			wantThinking: "",
			wantRest:     "Just plain text",
		},
		{
			name:         "Case insensitive tags",
			content:      "<THINK>Shouting thoughts</THINK>Quiet response",
			wantThinking: "Shouting thoughts",
			wantRest:     "Quiet response",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotThinking, gotRest := parseThinking(tt.content)
			if gotThinking != tt.wantThinking {
				t.Errorf("parseThinking() gotThinking = %q, want %q", gotThinking, tt.wantThinking)
			}
			if gotRest != tt.wantRest {
				t.Errorf("parseThinking() gotRest = %q, want %q", gotRest, tt.wantRest)
			}
		})
	}
}

func TestTranslateChatResponse(t *testing.T) {
	tests := []struct {
		name            string
		input           string
		thinkingEnabled bool
		want            *genkit.ModelResponse
		wantReasoning   string
		wantErr         bool
	}{
		{
			name:            "Thinking field present (always honored regardless of thinkingEnabled)",
			input:           `{"model": "deepseek-r1", "created_at": "2024-06-20T12:34:56Z", "message": {"role": "assistant", "content": "Hello", "thinking": "I should say hello"}}`,
			thinkingEnabled: false,
			want: &genkit.ModelResponse{
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewReasoningPart("I should say hello", nil),
						genkit.NewTextPart("Hello"),
					},
				},
			},
			wantReasoning: "I should say hello",
		},
		{
			name:            "Thinking in content tag with thinking enabled",
			input:           `{"model": "deepseek-r1", "created_at": "2024-06-20T12:34:56Z", "message": {"role": "assistant", "content": "<think>I should say hello</think>Hello"}}`,
			thinkingEnabled: true,
			want: &genkit.ModelResponse{
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewReasoningPart("I should say hello", nil),
						genkit.NewTextPart("Hello"),
					},
				},
			},
			wantReasoning: "I should say hello",
		},
		{
			name:            "Think tags in content NOT parsed when thinking disabled",
			input:           `{"model": "llama3", "created_at": "2024-06-20T12:34:56Z", "message": {"role": "assistant", "content": "<think>Not reasoning</think>Hello"}}`,
			thinkingEnabled: false,
			want: &genkit.ModelResponse{
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewTextPart("<think>Not reasoning</think>Hello"),
					},
				},
			},
			wantReasoning: "",
		},
		{
			name:            "Thinking in thinking tag with thinking enabled",
			input:           `{"model": "ollama-model", "created_at": "2024-06-20T12:34:56Z", "message": {"role": "assistant", "content": "<thinking>I am thinking</thinking>Hello"}}`,
			thinkingEnabled: true,
			want: &genkit.ModelResponse{
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewReasoningPart("I am thinking", nil),
						genkit.NewTextPart("Hello"),
					},
				},
			},
			wantReasoning: "I am thinking",
		},
		{
			name:            "Multiple thinking blocks",
			input:           `{"model": "ollama-model", "created_at": "2024-06-20T12:34:56Z", "message": {"role": "assistant", "content": "<think>First</think><think>Second</think>Hello"}}`,
			thinkingEnabled: true,
			want: &genkit.ModelResponse{
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewReasoningPart("First\n\nSecond", nil),
						genkit.NewTextPart("Hello"),
					},
				},
			},
			wantReasoning: "First\n\nSecond",
		},
		{
			name:            "Only thinking in content",
			input:           `{"model": "deepseek-r1", "created_at": "2024-06-20T12:34:56Z", "message": {"role": "assistant", "content": "<think>Just thinking</think>"}}`,
			thinkingEnabled: true,
			want: &genkit.ModelResponse{
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewReasoningPart("Just thinking", nil),
					},
				},
			},
			wantReasoning: "Just thinking",
		},
		{
			name:            "No thinking",
			input:           `{"model": "llama3", "created_at": "2024-06-20T12:34:56Z", "message": {"role": "assistant", "content": "Hello"}}`,
			thinkingEnabled: false,
			want: &genkit.ModelResponse{
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewTextPart("Hello"),
					},
				},
			},
			wantReasoning: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := translateChatResponse([]byte(tt.input), tt.thinkingEnabled)
			if (err != nil) != tt.wantErr {
				t.Errorf("translateChatResponse() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr {
				if got.Reasoning() != tt.wantReasoning {
					t.Errorf("translateChatResponse() Reasoning = %q, want %q", got.Reasoning(), tt.wantReasoning)
				}
				if !equalContent(got.Message.Content, tt.want.Message.Content) {
					t.Errorf("translateChatResponse() got = %v, want %v", got.Message.Content, tt.want.Message.Content)
				}
			}
		})
	}
}

func TestGetModelCapabilities(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/show" {
			var req map[string]string
			json.NewDecoder(r.Body).Decode(&req)
			caps := map[string][]string{
				"gemma4:e2b":  {"completion", "vision", "audio", "tools", "thinking"},
				"llama3.2":    {"completion", "tools"},
				"nomic-embed": {"embedding"},
				"empty-model": {},
			}
			json.NewEncoder(w).Encode(map[string]any{"capabilities": caps[req["model"]]})
			return
		}
		http.NotFound(w, r)
	}))
	defer server.Close()

	o := &Ollama{ServerAddress: server.URL, client: &http.Client{}, initted: true}

	t.Run("gemma4 reports tools capability", func(t *testing.T) {
		caps, err := o.getModelCapabilities(context.Background(), "gemma4:e2b")
		if err != nil {
			t.Fatalf("getModelCapabilities() error = %v", err)
		}
		if !slices.Contains(caps, "tools") {
			t.Errorf("expected 'tools' in capabilities, got %v", caps)
		}
	})

	t.Run("embed model has no tools", func(t *testing.T) {
		caps, err := o.getModelCapabilities(context.Background(), "nomic-embed")
		if err != nil {
			t.Fatalf("getModelCapabilities() error = %v", err)
		}
		if slices.Contains(caps, "tools") {
			t.Error("embed model should not have tools capability")
		}
	})

	t.Run("empty capabilities are detected", func(t *testing.T) {
		caps, err := o.getModelCapabilities(context.Background(), "empty-model")
		if err != nil {
			t.Fatalf("getModelCapabilities() error = %v", err)
		}
		if len(caps) != 0 {
			t.Errorf("expected empty capabilities, got %v", caps)
		}
	})

	t.Run("missing capabilities are not detected", func(t *testing.T) {
		caps, err := o.getModelCapabilities(context.Background(), "unknown-model")
		if err == nil {
			t.Errorf("expected missing capabilities to return an error, got %v", caps)
		}
	})

	t.Run("uses default HTTP client before Init", func(t *testing.T) {
		uninitialized := &Ollama{ServerAddress: server.URL}
		caps, err := uninitialized.getModelCapabilities(context.Background(), "llama3.2")
		if err != nil || !slices.Contains(caps, "tools") {
			t.Errorf("capabilities = %v, error = %v; want tools detected", caps, err)
		}
	})

	t.Run("normalizes trailing slash", func(t *testing.T) {
		withSlash := &Ollama{ServerAddress: server.URL + "/"}
		caps, err := withSlash.getModelCapabilities(context.Background(), "llama3.2")
		if err != nil || !slices.Contains(caps, "tools") {
			t.Errorf("capabilities = %v, error = %v; want tools detected", caps, err)
		}
	})
}

func TestModelCapabilitiesContext(t *testing.T) {
	tests := []struct {
		name        string
		timeout     int
		wantTimeout time.Duration
	}{
		{name: "unset timeout", timeout: 0, wantTimeout: modelCapabilitiesTimeout},
		{name: "long generation timeout", timeout: 30, wantTimeout: modelCapabilitiesTimeout},
		{name: "short configured timeout", timeout: 2, wantTimeout: 2 * time.Second},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := &Ollama{Timeout: tt.timeout}
			ctx, cancel := o.modelCapabilitiesContext(context.Background())
			defer cancel()

			deadline, ok := ctx.Deadline()
			if !ok {
				t.Fatal("capability context has no deadline")
			}
			remaining := time.Until(deadline)
			if remaining > tt.wantTimeout || remaining < tt.wantTimeout-time.Second {
				t.Errorf("capability timeout = %v, want approximately %v", remaining, tt.wantTimeout)
			}
		})
	}
}

func TestModelSupportsFromCapabilities(t *testing.T) {
	t.Run("dynamic capabilities with tools and vision", func(t *testing.T) {
		s := modelSupportsFromCapabilities([]string{"completion", "vision", "tools"})
		if !s.Tools {
			t.Error("expected Tools=true")
		}
		if !s.Media {
			t.Error("expected Media=true (vision)")
		}
	})

	t.Run("no tools in capabilities", func(t *testing.T) {
		s := modelSupportsFromCapabilities([]string{"completion"})
		if s.Tools {
			t.Error("expected Tools=false")
		}
	})

	t.Run("audio alone does not advertise unsupported media input", func(t *testing.T) {
		s := modelSupportsFromCapabilities([]string{"completion", "audio"})
		if s.Media {
			t.Error("expected Media=false when only audio is reported")
		}
	})

	t.Run("empty capabilities do not fall back", func(t *testing.T) {
		s := modelSupportsFromCapabilities([]string{})
		if s.Tools || s.Media {
			t.Errorf("expected empty capabilities to disable tools and media, got %+v", s)
		}
	})
}

func TestModelSupportsFromStaticLists(t *testing.T) {
	t.Run("qwen2.5 supports tools", func(t *testing.T) {
		s := modelSupportsFromStaticLists("qwen2.5")
		if !s.Tools {
			t.Error("expected Tools=true from static fallback")
		}
	})

	t.Run("unknown model has no optional capabilities", func(t *testing.T) {
		s := modelSupportsFromStaticLists("brand-new-model")
		if s.Tools {
			t.Error("expected Tools=false for unknown model")
		}
	})

	t.Run("tagged tool model preserves exact-match fallback", func(t *testing.T) {
		s := modelSupportsFromStaticLists("qwen2.5:7b")
		if s.Tools {
			t.Error("expected tagged qwen2.5 model to preserve legacy Tools=false fallback")
		}
	})

	t.Run("tagged media model preserves exact-match fallback", func(t *testing.T) {
		s := modelSupportsFromStaticLists("llava:34b")
		if s.Media {
			t.Error("expected tagged llava model to preserve legacy Media=false fallback")
		}
	})
}

func TestDefineModelNonChatDoesNotSupportTools(t *testing.T) {
	var called atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called.Store(true)
		http.Error(w, "unexpected request", http.StatusInternalServerError)
	}))
	defer server.Close()

	o := newTestOllama(server.URL)
	g := genkit.MustInit(context.Background())
	model := o.DefineModel(g, ModelDefinition{Name: "qwen2.5", Type: "generate"}, nil)
	action := model
	supports := modelSupportsMetadata(t, action.Desc())
	if supports["tools"] != false {
		t.Errorf("non-chat model supports tools: %v", supports)
	}
	if called.Load() {
		t.Error("DefineModel() performed network I/O")
	}
}

func TestDefineModelPreservesStaticFallback(t *testing.T) {
	o := newTestOllama("http://localhost:11434")
	// An unavailable capability response uses the static fallback for explicitly
	// registered models, not the permissive dynamic fallback.
	o.cacheModelSupports("qwen2.5", "digest-1", &defaultOllamaSupports, false)
	g := genkit.MustInit(t.Context())
	model := o.DefineModel(g, ModelDefinition{Name: "qwen2.5", Type: "chat"}, nil)
	action := model
	supports := modelSupportsMetadata(t, action.Desc())
	if supports["tools"] != true {
		t.Errorf("defined model supports = %v, want static tools fallback", supports)
	}
}

func TestDefineModelReusesDiscoveredCapabilities(t *testing.T) {
	var showCalls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags":
			_ = json.NewEncoder(w).Encode(ollamaTagsResponse{Models: []ollamaLocalModel{{
				Name: "brand-new-model", Digest: "digest-1",
			}}})
		case "/api/show":
			showCalls.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"capabilities": []string{"completion", "tools"},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	o := newTestOllama(server.URL)
	actions, err := o.ListActions(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 {
		t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
	}
	g := genkit.MustInit(t.Context())
	model := o.DefineModel(g, ModelDefinition{Name: "brand-new-model", Type: "chat"}, nil)
	action := model
	supports := modelSupportsMetadata(t, action.Desc())
	if supports["tools"] != true {
		t.Errorf("defined model supports = %v, want discovered tools capability", supports)
	}
	if got := showCalls.Load(); got != 1 {
		t.Errorf("/api/show calls = %d, want 1; DefineModel must not perform I/O", got)
	}
}

// TestGenerateReportsUsage pins that a response reports the token counts
// Ollama sends on its last message, which a stream carries on its final
// chunk, for chat and generate models alike. The plugin used to report an
// empty usage on every path.
func TestGenerateReportsUsage(t *testing.T) {
	const counts = `"done":true,"prompt_eval_count":26,"prompt_eval_cached_count":20,"eval_count":9`
	for _, tc := range []struct {
		name      string
		modelType string
		stream    bool
		body      string
	}{
		{
			name:      "chat",
			modelType: "chat",
			body:      `{"model":"llama3","message":{"role":"assistant","content":"Hi"},` + counts + `}`,
		},
		{
			name:      "chat stream",
			modelType: "chat",
			stream:    true,
			body: `{"model":"llama3","message":{"role":"assistant","content":"H"},"done":false}
{"model":"llama3","message":{"role":"assistant","content":"i"},"done":false}
{"model":"llama3","message":{"role":"assistant","content":""},` + counts + `}
`,
		},
		{
			name:      "generate",
			modelType: "generate",
			body:      `{"model":"llama3","response":"Hi",` + counts + `}`,
		},
		{
			name:      "generate stream",
			modelType: "generate",
			stream:    true,
			body: `{"model":"llama3","response":"H","done":false}
{"model":"llama3","response":"i","done":false}
{"model":"llama3","response":"",` + counts + `}
`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()

			g := &generator{model: ModelDefinition{Name: "llama3", Type: tc.modelType}, serverAddress: server.URL, timeout: 30}
			var cb func(context.Context, *genkit.ModelResponseChunk) error
			if tc.stream {
				cb = func(context.Context, *genkit.ModelResponseChunk) error { return nil }
			}
			resp, err := g.generate(t.Context(), &genkit.ModelRequest{
				Messages: []*genkit.Message{genkit.NewUserTextMessage("hello")},
			}, cb)
			if err != nil {
				t.Fatalf("generate() error = %v", err)
			}
			want := genkit.GenerationUsage{InputTokens: 26, CachedContentTokens: 20, OutputTokens: 9, TotalTokens: 35}
			if resp.Usage == nil || !reflect.DeepEqual(*resp.Usage, want) {
				t.Errorf("Usage = %+v, want %+v", resp.Usage, want)
			}
			// A stream's text arrives one chunk at a time and must still
			// come back as one part.
			if c := resp.Message.Content; len(c) != 1 || c[0].Text != "Hi" {
				t.Errorf("Message.Content = %+v, want one text part %q", c, "Hi")
			}
		})
	}
}

// TestUsageInputCoversCache pins the input to at least its cached part. An
// older server leaves prompt_eval_count out when the whole prompt came from
// the cache, which would report more cached tokens than input tokens.
func TestUsageInputCoversCache(t *testing.T) {
	got := ollamaUsage{PromptEvalCachedCount: 20, EvalCount: 9}.toGenkit()
	want := &genkit.GenerationUsage{InputTokens: 20, CachedContentTokens: 20, OutputTokens: 9, TotalTokens: 29}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("toGenkit() = %+v, want %+v", got, want)
	}
}

// roundTripFunc adapts a function to an [http.RoundTripper].
type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

// TestHeadersAndHTTPClientReachEveryEndpoint pins that every request the
// plugin makes goes through HTTPClient and carries Headers, so a hosted or
// proxied server can authenticate discovery, generation and embedding alike.
func TestHeadersAndHTTPClientReachEveryEndpoint(t *testing.T) {
	var mu sync.Mutex
	viaClient := map[string]bool{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer token" {
			t.Errorf("%s: Authorization = %q, want %q", r.URL.Path, got, "Bearer token")
		}
		if got := r.Header.Get("Content-Type"); r.Method == http.MethodPost && got != "application/json" {
			t.Errorf("%s: Content-Type = %q, want application/json", r.URL.Path, got)
		}
		switch r.URL.Path {
		case "/api/tags":
			fmt.Fprint(w, `{"models":[{"name":"llama3","model":"llama3"}]}`)
		case "/api/show":
			fmt.Fprint(w, `{"capabilities":["completion"]}`)
		case "/api/chat":
			fmt.Fprint(w, `{"model":"llama3","message":{"role":"assistant","content":"hi"},"done":true}`)
		case "/api/generate":
			fmt.Fprint(w, `{"model":"llama3","response":"hi","done":true}`)
		case "/api/embed":
			fmt.Fprint(w, `{"embeddings":[[0.1]]}`)
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
		}
	}))
	defer server.Close()

	o := &Ollama{
		ServerAddress: server.URL,
		Headers:       http.Header{"Authorization": {"Bearer token"}},
		HTTPClient: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			mu.Lock()
			viaClient[req.URL.Path] = true
			mu.Unlock()
			return http.DefaultTransport.RoundTrip(req)
		})},
	}
	g := genkit.MustInit(t.Context(), genkit.WithPlugins(o))

	actions, err := o.ListActions(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if len(actions) != 1 {
		t.Fatalf("ListActions() returned %d actions, want 1", len(actions))
	}
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hello")}}
	for _, typ := range []string{"chat", "generate"} {
		m := o.DefineModel(g, ModelDefinition{Name: "llama3-" + typ, Type: typ}, nil)
		if _, err := m.Generate(t.Context(), req, nil); err != nil {
			t.Fatalf("%s model Generate() error = %v", typ, err)
		}
	}
	e := o.DefineEmbedder(g, "all-minilm", 1, nil)
	if _, err := e.Embed(t.Context(), &genkit.EmbedRequest{Input: []*genkit.Document{genkit.DocumentFromText("test", nil)}}); err != nil {
		t.Fatalf("Embed() error = %v", err)
	}

	for _, path := range []string{"/api/tags", "/api/show", "/api/chat", "/api/generate", "/api/embed"} {
		if !viaClient[path] {
			t.Errorf("%s did not go through HTTPClient", path)
		}
	}
}

// TestGenerateTimeoutWithHTTPClient pins that Timeout still bounds a generate
// request sent through a caller-supplied client that has no timeout of its own.
func TestGenerateTimeoutWithHTTPClient(t *testing.T) {
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-time.After(5 * time.Second):
		}
	}))
	defer server.Close()
	defer close(release)

	g := &generator{
		model:         ModelDefinition{Name: "llama3", Type: "chat"},
		serverAddress: server.URL,
		timeout:       1,
		client:        &http.Client{},
	}
	_, err := g.generate(t.Context(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hello")}}, nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("generate() error = %v, want context.DeadlineExceeded", err)
	}
}

// TestAPIKeyFromEnvironment pins that OLLAMA_API_KEY fills in a missing
// Authorization header and never overrides one the caller set, whatever the
// case of its key.
func TestAPIKeyFromEnvironment(t *testing.T) {
	t.Setenv("OLLAMA_API_KEY", "env-key")
	for _, tc := range []struct {
		name    string
		headers http.Header
		want    string
	}{
		{name: "no headers", want: "Bearer env-key"},
		{name: "other headers", headers: http.Header{"X-Proxy": {"1"}}, want: "Bearer env-key"},
		{name: "explicit authorization", headers: http.Header{"Authorization": {"Bearer explicit"}}, want: "Bearer explicit"},
		{name: "lowercase authorization", headers: http.Header{"authorization": {"Bearer explicit"}}, want: "Bearer explicit"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				got = r.Header.Values("Authorization")
				fmt.Fprint(w, `{"models":[]}`)
			}))
			defer server.Close()

			o := &Ollama{ServerAddress: server.URL, Headers: tc.headers}
			o.Init(t.Context())
			if _, err := o.listLocalModels(t.Context()); err != nil {
				t.Fatalf("listLocalModels() error = %v", err)
			}
			if len(got) != 1 || got[0] != tc.want {
				t.Errorf("Authorization = %q, want [%q]", got, tc.want)
			}
		})
	}
}

// TestGenerateSendsToolResponseContent pins how tool responses reach the
// model: one tool message per response, named for its tool, with text
// content after the output, and the inline images of every response in one
// user message after the tool messages. Content was once dropped, so a tool
// that answers in content alone, as MCP tools do, reached the model as
// "null", and parallel responses were run together in one message.
func TestGenerateSendsToolResponseContent(t *testing.T) {
	var body struct {
		Messages []map[string]any `json:"messages"`
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decoding request body: %v", err)
		}
		fmt.Fprint(w, `{"model":"llava","message":{"role":"assistant","content":"ok"},"done":true}`)
	}))
	defer server.Close()

	g := &generator{model: ModelDefinition{Name: "llava", Type: "chat"}, serverAddress: server.URL, timeout: 30, media: true}
	_, err := g.generate(t.Context(), &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserTextMessage("weather and map?"),
		genkit.NewModelMessage(
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "weather", Input: map[string]any{}}),
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "map", Input: map[string]any{}}),
		),
		genkit.NewMessage(genkit.RoleTool, nil,
			genkit.NewToolResponsePart(&genkit.ToolResponse{
				Name:   "weather",
				Output: map[string]any{"sky": "sunny"},
				Content: []*genkit.Part{
					genkit.NewTextPart("map attached"),
					genkit.NewMediaPart("image/png", "data:image/png;base64,AAAA"),
					genkit.NewMediaPart("", "data:application/pdf;base64,JVBERi0="),
					genkit.NewMediaPart("image/png", "https://example.com/remote.png"),
				},
			}),
			genkit.NewToolResponsePart(&genkit.ToolResponse{
				Name:    "map",
				Content: []*genkit.Part{genkit.NewMediaPart("", "data:image/jpeg;base64,BBBB")},
			}),
		),
	}}, nil)
	if err != nil {
		t.Fatalf("generate() error = %v", err)
	}

	want := []map[string]any{
		{
			"role":      "tool",
			"tool_name": "weather",
			"content":   "{\"sky\":\"sunny\"}\n\nmap attached\n\n[application/pdf content omitted: not supported by the model]\n\n[image/png content omitted: not supported by the model]",
		},
		{"role": "tool", "tool_name": "map", "content": "null"},
		{"role": "user", "content": "Images returned by the tool calls above:", "images": []any{"AAAA", "BBBB"}},
	}
	if len(body.Messages) != 5 {
		t.Fatalf("messages = %v, want user, assistant, and the three above", body.Messages)
	}
	if got := body.Messages[2:]; !reflect.DeepEqual(got, want) {
		t.Errorf("messages[2:] = %v\nwant %v", got, want)
	}

	// A response with no output and text content sends the text alone.
	_, err = g.generate(t.Context(), &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserTextMessage("search"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "search", Input: map[string]any{}})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{
			Name: "search", Content: []*genkit.Part{genkit.NewTextPart("first"), genkit.NewTextPart("second")},
		})),
	}}, nil)
	if err != nil {
		t.Fatalf("generate() error = %v", err)
	}
	if got := body.Messages[len(body.Messages)-1]["content"]; got != "first\n\nsecond" {
		t.Errorf("tool message content = %q, want %q", got, "first\n\nsecond")
	}

	// A string output is sent as it is, not as JSON.
	_, err = g.generate(t.Context(), &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserTextMessage("weather"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "weather", Input: map[string]any{}})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "weather", Output: "sunny"})),
	}}, nil)
	if err != nil {
		t.Fatalf("generate() error = %v", err)
	}
	if got := body.Messages[len(body.Messages)-1]["content"]; got != "sunny" {
		t.Errorf("tool message content = %q, want %q", got, "sunny")
	}

	// A model that does not read images gets a note in place of each one.
	textOnly := &generator{model: ModelDefinition{Name: "llama3", Type: "chat"}, serverAddress: server.URL, timeout: 30}
	_, err = textOnly.generate(t.Context(), &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserTextMessage("map?"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "map", Input: map[string]any{}})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{
			Name: "map", Content: []*genkit.Part{genkit.NewMediaPart("image/png", "data:image/png;base64,AAAA")},
		})),
	}}, nil)
	if err != nil {
		t.Fatalf("generate() error = %v", err)
	}
	last := body.Messages[len(body.Messages)-1]
	if want := "[image/png content omitted: not supported by the model]"; last["role"] != "tool" || last["content"] != want {
		t.Errorf("last message = %v, want the tool message with content %q", last, want)
	}
}

func TestGenerateErrors(t *testing.T) {
	input := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}

	t.Run("stops and returns the callback's error", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			for _, text := range []string{"a", "b", "c"} {
				fmt.Fprintf(w, `{"message":{"role":"assistant","content":%q},"done":false}`+"\n", text)
			}
		}))
		defer server.Close()

		g := &generator{model: ModelDefinition{Name: "test-model", Type: "chat"}, serverAddress: server.URL}
		wantErr := errors.New("client went away")
		calls := 0
		_, err := g.generate(t.Context(), input, func(context.Context, *genkit.ModelResponseChunk) error {
			calls++
			return wantErr
		})
		if !errors.Is(err, wantErr) {
			t.Errorf("generate() error = %v, want %v", err, wantErr)
		}
		if calls != 1 {
			t.Errorf("callback called %d times, want 1", calls)
		}
	})

	// The status check runs before either read path, for both endpoints.
	for _, modelType := range []string{"chat", "generate"} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("returns an error for a non-200 reply (%s, stream=%v)", modelType, stream), func(t *testing.T) {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					http.Error(w, `{"error":"model \"llama9\" not found, try pulling it first"}`, http.StatusNotFound)
				}))
				defer server.Close()

				g := &generator{model: ModelDefinition{Name: "llama9", Type: modelType}, serverAddress: server.URL}
				calls := 0
				var cb func(context.Context, *genkit.ModelResponseChunk) error
				if stream {
					cb = func(context.Context, *genkit.ModelResponseChunk) error {
						calls++
						return nil
					}
				}
				_, err := g.generate(t.Context(), input, cb)
				if err == nil || !strings.Contains(err.Error(), "non-200 status: 404") {
					t.Errorf("generate() error = %v, want a non-200 status error", err)
				}
				if calls != 0 {
					t.Errorf("callback called %d times, want 0", calls)
				}
			})
		}
	}

	// Once a stream has started, Ollama reports a failure as an error line
	// in the 200 reply.
	for _, tc := range []struct{ modelType, first string }{
		{"chat", `{"message":{"role":"assistant","content":"a"},"done":false}`},
		{"generate", `{"response":"a","done":false}`},
	} {
		t.Run("returns an error line from the stream ("+tc.modelType+")", func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprintln(w, tc.first)
				fmt.Fprintln(w, `{"error":"llama runner process has terminated"}`)
			}))
			defer server.Close()

			g := &generator{model: ModelDefinition{Name: "test-model", Type: tc.modelType}, serverAddress: server.URL}
			calls := 0
			_, err := g.generate(t.Context(), input, func(context.Context, *genkit.ModelResponseChunk) error {
				calls++
				return nil
			})
			if err == nil || !strings.Contains(err.Error(), "llama runner process has terminated") {
				t.Errorf("generate() error = %v, want the stream's error", err)
			}
			if calls != 1 {
				t.Errorf("callback called %d times, want 1", calls)
			}
		})
	}

	// A proxy or server edge case can send an error object on a 200
	// non-streaming reply.
	for _, modelType := range []string{"chat", "generate"} {
		t.Run("returns an error object from a 200 reply ("+modelType+")", func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprint(w, `{"error":"llama runner process has terminated"}`)
			}))
			defer server.Close()

			g := &generator{model: ModelDefinition{Name: "test-model", Type: modelType}, serverAddress: server.URL}
			_, err := g.generate(t.Context(), input, nil)
			if err == nil || !strings.Contains(err.Error(), "llama runner process has terminated") {
				t.Errorf("generate() error = %v, want the reply's error", err)
			}
		})
	}

	t.Run("keeps a deadline that ends the stream matchable", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":"a"},"done":false}`)
			w.(http.Flusher).Flush()
			<-r.Context().Done()
		}))
		defer server.Close()

		ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
		defer cancel()
		g := &generator{model: ModelDefinition{Name: "test-model", Type: "chat"}, serverAddress: server.URL}
		_, err := g.generate(ctx, input, func(context.Context, *genkit.ModelResponseChunk) error { return nil })
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("generate() error = %v, want %v", err, context.DeadlineExceeded)
		}
	})
}
