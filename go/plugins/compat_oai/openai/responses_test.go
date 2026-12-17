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

package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"sync"
	"testing"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	openaiGo "github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
)

func TestIsResponsesOnlyModel(t *testing.T) {
	for id, want := range map[string]bool{
		"gpt-5.3-codex":                      true,
		"openai/gpt-5.3-codex":               true,
		"o3-pro-2025-06-10":                  true,
		"gpt-5.5-pro":                        true,
		"codex-mini-latest":                  true,
		"gpt-5.6-cyber":                      true,
		"ft:gpt-5.1-codex-mini:acme::abc123": true,
		"gpt-5.4":                            false,
		"gpt-6-cyber":                        false,
		"o3":                                 false,
		"gpt-5-professional-edition-from-a-proxy": false,
		"gpt-5.5-codex":                       false,
		"gpt-5.7-pro":                         false,
		"ft:gpt-4o-mini-2024-07-18:acme::abc": false,
	} {
		if got := isResponsesOnlyModel(id); got != want {
			t.Errorf("isResponsesOnlyModel(%q) = %v, want %v", id, got, want)
		}
	}
}

// fakeOpenAIHost serves the requests a plugin sends to https://api.openai.com
// from a local server, keeping the base URL the plugin resolves on OpenAI's
// host. It records each request's path and JSON body.
type fakeOpenAIHost struct {
	*httptest.Server
	mu     sync.Mutex
	paths  []string
	bodies []map[string]any
}

func newFakeOpenAIHost(t *testing.T) *fakeOpenAIHost {
	t.Helper()
	// The plugin resolves its host from the options and the environment; a
	// gateway in OPENAI_BASE_URL would take these tests off OpenAI's host.
	t.Setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
	f := &fakeOpenAIHost{}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		f.mu.Lock()
		f.paths = append(f.paths, r.URL.Path)
		f.bodies = append(f.bodies, body)
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/responses":
			_, _ = io.WriteString(w, `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt-5.3-codex",
				"output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"from responses","annotations":[]}]}],
				"usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}}`)
		case "/v1/chat/completions":
			_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","model":"gpt-5.4",
				"choices":[{"index":0,"message":{"role":"assistant","content":"from chat"},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
		case "/v1/models":
			_, _ = io.WriteString(w, `{"object":"list","data":[
				{"id":"gpt-5.4","object":"model","created":1,"owned_by":"openai"},
				{"id":"gpt-5.3-codex","object":"model","created":1,"owned_by":"openai"},
				{"id":"o3-pro-2025-06-10","object":"model","created":1,"owned_by":"openai"},
				{"id":"dall-e-3","object":"model","created":1,"owned_by":"system"}
			]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(f.Close)
	return f
}

// client returns an HTTP client that sends every request to the local server.
func (f *fakeOpenAIHost) client() *http.Client {
	target, _ := url.Parse(f.URL)
	return &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		r = r.Clone(r.Context())
		r.URL.Scheme = target.Scheme
		r.URL.Host = target.Host
		return http.DefaultTransport.RoundTrip(r)
	})}
}

func (f *fakeOpenAIHost) lastPath() string {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.paths) == 0 {
		return ""
	}
	return f.paths[len(f.paths)-1]
}

func (f *fakeOpenAIHost) lastBody() map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.bodies) == 0 {
		return nil
	}
	return f.bodies[len(f.bodies)-1]
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// TestResponsesOnlyModelStage pins that a Responses-only model with an
// announced shutdown is marked deprecated, dated forms included.
func TestResponsesOnlyModelStage(t *testing.T) {
	o := &OpenAI{}
	for id, want := range map[string]genkit.ModelStage{
		"gpt-5.3-codex":            genkit.ModelStageDeprecated,
		"gpt-5.3-codex-2026-02-05": genkit.ModelStageDeprecated,
		"gpt-5.5-pro":              genkit.ModelStageStable,
	} {
		if got := o.responsesModelOptions(id).Stage; got != want {
			t.Errorf("%s stage = %v, want %v", id, got, want)
		}
	}
}

// TestResponsesOnlyModelsOnOpenAIHost pins the routing on OpenAI's own host:
// the served Responses-only models register at Init and go to /v1/responses,
// a dated ID resolves the same way, and every other model stays on Chat
// Completions.
func TestResponsesOnlyModelsOnOpenAIHost(t *testing.T) {
	host := newFakeOpenAIHost(t)
	ctx := context.Background()
	o := &OpenAI{APIKey: "test-key", Opts: []option.RequestOption{option.WithHTTPClient(host.client())}}
	g := genkit.MustInit(ctx, genkit.WithPlugins(o))

	for _, id := range servedResponsesOnlyModels {
		m := g.LookupModel("openai/" + id)
		if m == nil {
			t.Fatalf("LookupModel(openai/%s) = nil, want it registered at Init", id)
		}
		schema := m.Desc().Metadata["model"].(map[string]any)["customOptions"].(map[string]any)
		props := schema["properties"].(map[string]any)
		if _, ok := props["store"]; !ok {
			t.Errorf("%s config schema has no store: want the Responses params", id)
		}
		if _, ok := props["messages"]; ok {
			t.Errorf("%s config schema has messages: want the Responses params, not Chat Completions'", id)
		}
	}

	for _, tt := range []struct {
		model, wantPath, wantText string
	}{
		{"openai/gpt-5.3-codex", "/v1/responses", "from responses"},
		{"openai/o3-pro-2025-06-10", "/v1/responses", "from responses"},
		{"openai/gpt-5.4", "/v1/chat/completions", "from chat"},
	} {
		resp, err := g.Generate(ctx, genkit.WithModelName(tt.model), genkit.WithPrompt("hi"))
		if err != nil {
			t.Fatalf("Generate(%s) error = %v", tt.model, err)
		}
		if got := host.lastPath(); got != tt.wantPath {
			t.Errorf("Generate(%s) sent to %s, want %s", tt.model, got, tt.wantPath)
		}
		if got := resp.Text(); got != tt.wantText {
			t.Errorf("Generate(%s) text = %q, want %q", tt.model, got, tt.wantText)
		}
	}
	body := host.bodies[1]
	if body["model"] != "o3-pro-2025-06-10" || body["store"] != false {
		t.Errorf("Responses body = %v, want model o3-pro-2025-06-10 and store false", body)
	}
}

func TestResponsesModelRef(t *testing.T) {
	host := newFakeOpenAIHost(t)
	ctx := context.Background()
	g := genkit.MustInit(ctx, genkit.WithPlugins(&OpenAI{APIKey: "test-key", Opts: []option.RequestOption{option.WithHTTPClient(host.client())}}))

	_, err := g.Generate(ctx, genkit.WithModel(ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{
		Model:           "gpt-5.3-codex-2026-01-01",
		MaxOutputTokens: openaiGo.Int(64),
		Store:           openaiGo.Bool(true),
	})), genkit.WithPrompt("hi"))
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	body := host.lastBody()
	for key, want := range map[string]any{
		"model":             "gpt-5.3-codex-2026-01-01",
		"max_output_tokens": 64.0,
		"store":             true,
	} {
		if got := body[key]; got != want {
			t.Errorf("body[%q] = %v, want %v", key, got, want)
		}
	}
}

func TestListActionsOnOpenAIHostListsResponsesOnlyModels(t *testing.T) {
	host := newFakeOpenAIHost(t)
	o := &OpenAI{APIKey: "test-key", Opts: []option.RequestOption{option.WithHTTPClient(host.client())}}
	genkit.MustInit(context.Background(), genkit.WithPlugins(o))

	descs, err := o.ListActions(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, d := range descs {
		got = append(got, d.Name)
		props := d.Metadata["model"].(map[string]any)["customOptions"].(map[string]any)["properties"].(map[string]any)
		_, responsesSchema := props["max_output_tokens"]
		if want := isResponsesOnlyModel(d.Name); responsesSchema != want {
			t.Errorf("%s advertises the Responses config = %v, want %v", d.Name, responsesSchema, want)
		}
	}
	slices.Sort(got)
	want := []string{"openai/gpt-5.3-codex", "openai/gpt-5.4", "openai/o3-pro-2025-06-10"}
	if !slices.Equal(got, want) {
		t.Errorf("ListActions() names = %v, want %v", got, want)
	}
}

// TestResponsesOnlyModelsElsewhereStayOnChat pins that behind a gateway or
// proxy, which may not serve /v1/responses, the served Responses-only models
// still register at Init, over Chat Completions, and one named resolves to a
// chat model.
func TestResponsesOnlyModelsElsewhereStayOnChat(t *testing.T) {
	var paths []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","model":"gpt-5.3-codex",
			"choices":[{"index":0,"message":{"role":"assistant","content":"from chat"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	defer server.Close()

	ctx := context.Background()
	o := &OpenAI{APIKey: "test-key", Opts: []option.RequestOption{option.WithBaseURL(server.URL)}}
	g := genkit.MustInit(ctx, genkit.WithPlugins(o))
	if hooks.OnOpenAIHost(&o.openAICompatible) {
		t.Fatal("OnOpenAIHost() = true for a local server")
	}
	for _, id := range servedResponsesOnlyModels {
		m := g.LookupModel("openai/" + id)
		if m == nil {
			t.Fatalf("LookupModel(openai/%s) = nil, want it registered at Init", id)
		}
		props := m.Desc().Metadata["model"].(map[string]any)["customOptions"].(map[string]any)["properties"].(map[string]any)
		if _, ok := props["messages"]; !ok {
			t.Errorf("%s config schema has no messages: want the Chat Completions params", id)
		}
	}
	if m := o.ResolveAction(action.TypeModel, "gpt-5.3-codex"); m == nil {
		t.Fatal("ResolveAction(gpt-5.3-codex) = nil")
	}
	if _, err := g.Generate(ctx, genkit.WithModelName("openai/gpt-5.3-codex"), genkit.WithPrompt("hi")); err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if want := []string{"/chat/completions"}; !slices.Equal(paths, want) {
		t.Errorf("request paths = %v, want %v", paths, want)
	}
}

func TestModelsOverrideAppliesToResponsesModels(t *testing.T) {
	host := newFakeOpenAIHost(t)
	o := &OpenAI{APIKey: "test-key", Opts: []option.RequestOption{option.WithHTTPClient(host.client())},
		Models: map[string]genkit.ModelOptions{"gpt-5.3-codex": {Label: "Codex (pinned)"}}}
	g := genkit.MustInit(context.Background(), genkit.WithPlugins(o))
	m := g.LookupModel("openai/gpt-5.3-codex")
	if m == nil {
		t.Fatal("LookupModel(openai/gpt-5.3-codex) = nil")
	}
	model := m.Desc().Metadata["model"].(map[string]any)
	if got := model["label"]; got != "Codex (pinned)" {
		t.Errorf("label = %v, want the Models entry's", got)
	}
	if supports, _ := model["supports"].(map[string]any); fmt.Sprint(supports["constrained"]) != "all" || supports["tools"] != true {
		t.Errorf("supports = %v, want the Responses capabilities kept under the override", supports)
	}
}

// TestResponsesModelBuiltInTools pins that built-in tools in config reach
// the request whether the config is typed or JSON, which the SDK params alone
// would drop, and that tools the app runs are refused before any request.
func TestResponsesModelBuiltInTools(t *testing.T) {
	host := newFakeOpenAIHost(t)
	ctx := context.Background()
	g := genkit.MustInit(ctx, genkit.WithPlugins(&OpenAI{APIKey: "test-key", Opts: []option.RequestOption{option.WithHTTPClient(host.client())}}))

	if _, err := g.Generate(ctx, genkit.WithModel(ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{
		Tools: []responses.ToolUnionParam{{OfWebSearchPreview: &responses.WebSearchToolParam{Type: responses.WebSearchToolTypeWebSearchPreview}}},
	})), genkit.WithPrompt("hi")); err != nil {
		t.Fatalf("typed config: Generate() error = %v", err)
	}
	if got := asJSONString(host.lastBody()["tools"]); got != `[{"type":"web_search_preview"}]` {
		t.Errorf("typed config: tools = %s", got)
	}

	if _, err := g.Generate(ctx, genkit.WithModelName("openai/gpt-5.3-codex"), genkit.WithPrompt("hi"),
		genkit.WithConfig(map[string]any{"tools": []any{map[string]any{"type": "web_search", "search_context_size": "low"}}})); err != nil {
		t.Fatalf("JSON config: Generate() error = %v", err)
	}
	if got := asJSONString(host.lastBody()["tools"]); got != `[{"search_context_size":"low","type":"web_search"}]` {
		t.Errorf("JSON config: tools = %s, want the raw object kept", got)
	}

	before := len(host.paths)
	for _, tool := range []map[string]any{
		{"type": "function", "name": "f", "parameters": map[string]any{}},
		{"type": "computer_use_preview"},
		{"type": "mcp", "server_label": "docs", "server_url": "https://example.com/mcp"},
	} {
		_, err := g.Generate(ctx, genkit.WithModelName("openai/gpt-5.3-codex"), genkit.WithPrompt("hi"),
			genkit.WithConfig(map[string]any{"tools": []any{tool}}))
		if err == nil {
			t.Errorf("tool %v: Generate() error = nil, want it refused", tool)
		}
	}
	if len(host.paths) != before {
		t.Errorf("a refused config sent %d requests, want none", len(host.paths)-before)
	}
}

func asJSONString(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}

func TestIsNonStreamingResponsesModel(t *testing.T) {
	for id, want := range map[string]bool{
		"o3-pro":            true,
		"o3-pro-2025-06-10": true,
		"openai/o1-pro":     true,
		"gpt-5.3-codex":     false,
		"gpt-5.5-pro":       false,
		"o3":                false,
	} {
		if got := isNonStreamingResponsesModel(id); got != want {
			t.Errorf("isNonStreamingResponsesModel(%q) = %v, want %v", id, got, want)
		}
	}
}
