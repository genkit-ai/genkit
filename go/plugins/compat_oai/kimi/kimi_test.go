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

package kimi_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"

	"genkit.dev/genkit/plugins/compat_oai/internal/oaitest"
	"genkit.dev/genkit/plugins/compat_oai/kimi"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/middleware"
	"github.com/openai/openai-go/option"
)

func TestContract(t *testing.T) {
	t.Setenv("MOONSHOT_API_KEY", "")
	cfg := &kimi.ChatConfig{ReasoningEffort: "high"}
	oaitest.RunContract(t, oaitest.Contract{
		Provider:     "kimi",
		APIKeyEnv:    "KIMI_API_KEY",
		BasePath:     "/v1",
		DefaultModel: "kimi-k3",
		NewEmpty:     func() genkit.Plugin { return &kimi.Kimi{} },
		NewPlugin: func(apiKey, baseURL string) genkit.Plugin {
			return &kimi.Kimi{APIKey: apiKey, Opts: []option.RequestOption{option.WithBaseURL(baseURL)}}
		},
		ModelRef:       func(name string) genkit.ModelRef { return kimi.ModelRef(name, cfg) },
		ModelRefConfig: cfg,
		ConfigProps: []string{
			"maxOutputTokens", "stopSequences", "logProbs", "topLogProbs", "thinking", "reasoningEffort", "version", "extra",
		},
		ConfigAbsentProps: []string{"temperature", "topP", "frequencyPenalty", "presencePenalty"},
		ConfigBounds: map[string]map[string]any{
			"maxOutputTokens": {"minimum": 1.0},
			"stopSequences":   {"maxItems": 5.0},
			"topLogProbs":     {"minimum": 0.0, "maximum": 20.0},
			"reasoningEffort": {"enum": []any{
				string(kimi.ReasoningEffortLow), string(kimi.ReasoningEffortHigh), string(kimi.ReasoningEffortMax),
			}},
		},
		ConfigCheck: func(t *testing.T, props map[string]any) {
			stop, _ := props["stopSequences"].(map[string]any)
			if stopItems, _ := stop["items"].(map[string]any); stopItems["maxLength"] != 32.0 {
				t.Errorf("stopSequences items maxLength = %v, want 32", stopItems["maxLength"])
			}
			thinking, _ := props["thinking"].(map[string]any)
			thinkingProps, _ := thinking["properties"].(map[string]any)
			thinkingType, _ := thinkingProps["type"].(map[string]any)
			if got, want := thinkingType["enum"], []any{string(kimi.ThinkingTypeEnabled), string(kimi.ThinkingTypeDisabled)}; !reflect.DeepEqual(got, want) {
				t.Errorf("thinking.type enum = %#v, want %#v", got, want)
			}
			if keep, _ := thinkingProps["keep"].(map[string]any); keep["enum"] != nil {
				t.Errorf("thinking.keep enum = %v, want none", keep["enum"])
			}
		},
	})
}

func TestPluginRegistersKimiModelsAndHandlesReasoning(t *testing.T) {
	var mu sync.Mutex
	var requests int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		requests++
		mu.Unlock()
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("path = %q, want %q", r.URL.Path, "/v1/chat/completions")
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("Authorization = %q, want bearer token", got)
		}

		var body struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		if body.Model != "kimi-k3" {
			t.Errorf("model = %q, want %q", body.Model, "kimi-k3")
		}

		if body.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, event := range []string{
				`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"kimi-k3","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Think "},"finish_reason":null}]}`,
				`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"kimi-k3","choices":[{"index":0,"delta":{"reasoning_content":"carefully."},"finish_reason":null}]}`,
				`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"kimi-k3","choices":[{"index":0,"delta":{"content":"Final answer"},"finish_reason":null}]}`,
				`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"kimi-k3","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			} {
				_, _ = io.WriteString(w, "data: "+event+"\n\n")
			}
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id":"chatcmpl-1",
			"object":"chat.completion",
			"created":1,
			"model":"kimi-k3",
			"choices":[{
				"index":0,
				"message":{
					"role":"assistant",
					"reasoning_content":"Think carefully.",
					"content":"Final answer"
				},
				"finish_reason":"stop"
			}],
			"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}
		}`)
	}))
	defer server.Close()

	ctx := context.Background()
	plugin := &kimi.Kimi{
		APIKey: "test-key",
		Opts:   []option.RequestOption{option.WithBaseURL(server.URL + "/v1")},
	}
	g := genkit.MustInit(
		ctx,
		genkit.WithPlugins(plugin),
		genkit.WithDefaultModelName("kimi/kimi-k3"),
	)

	if plugin.Name() != "kimi" {
		t.Fatalf("Name() = %q, want %q", plugin.Name(), "kimi")
	}
	// Tool-choice steering is K3's alone: the K2 generation rejects
	// tool_choice required as incompatible with thinking, which is on by
	// default.
	for model, wantToolChoice := range map[string]bool{
		"kimi-k3":                  true,
		"kimi-k2.5":                false,
		"kimi-k2.6":                false,
		"kimi-k2.7-code":           false,
		"kimi-k2.7-code-highspeed": false,
	} {
		m := g.LookupModel("kimi/" + model)
		if m == nil {
			t.Errorf("LookupModel(%q) = nil", model)
			continue
		}
		supports := m.Desc().Metadata["model"].(map[string]any)["supports"].(map[string]any)
		if got := supports["toolChoice"]; got != wantToolChoice {
			t.Errorf("%s toolChoice support = %v, want %v", model, got, wantToolChoice)
		}
	}
	for _, model := range []string{
		"kimi-k3",
		"kimi-k2.5",
		"kimi-k2.6",
		"kimi-k2.7-code",
		"kimi-k2.7-code-highspeed",
	} {
		action := g.LookupModel("kimi/" + model)
		modelMetadata := action.Desc().Metadata["model"].(map[string]any)
		supports := modelMetadata["supports"].(map[string]any)
		if got := supports["media"]; got != true {
			t.Errorf("%s media support = %v, want true", model, got)
		}
	}
	k25Metadata := g.LookupModel("kimi/kimi-k2.5").
		Desc().Metadata["model"].(map[string]any)
	if got := k25Metadata["stage"]; got != genkit.ModelStageDeprecated {
		t.Errorf("%s stage = %v, want %q", "kimi-k2.5", got, genkit.ModelStageDeprecated)
	}

	t.Run("complete", func(t *testing.T) {
		resp, err := g.Generate(ctx, genkit.WithPrompt("Solve this."))
		if err != nil {
			t.Fatalf("Generate() error = %v", err)
		}
		if got := resp.Reasoning(); got != "Think carefully." {
			t.Fatalf("Reasoning() = %q, want %q", got, "Think carefully.")
		}
		if got := resp.Text(); got != "Final answer" {
			t.Fatalf("Text() = %q, want %q", got, "Final answer")
		}
		if len(resp.Message.Content) != 2 ||
			!resp.Message.Content[0].IsReasoning() ||
			!resp.Message.Content[1].IsText() {
			t.Fatalf("content = %#v, want reasoning followed by text", resp.Message.Content)
		}
	})

	t.Run("streaming", func(t *testing.T) {
		var reasoning, text strings.Builder
		resp, err := g.Generate(
			ctx,
			genkit.WithPrompt("Solve this."),
			genkit.WithStreaming(func(_ context.Context, chunk *genkit.ModelResponseChunk) error {
				for _, part := range chunk.Content {
					switch {
					case part.IsReasoning():
						reasoning.WriteString(part.Text)
					case part.IsText():
						text.WriteString(part.Text)
					}
				}
				return nil
			}),
		)
		if err != nil {
			t.Fatalf("Generate() error = %v", err)
		}
		if got := reasoning.String(); got != "Think carefully." {
			t.Fatalf("streamed reasoning = %q, want %q", got, "Think carefully.")
		}
		if got := text.String(); got != "Final answer" {
			t.Fatalf("streamed text = %q, want %q", got, "Final answer")
		}
		if got := resp.Reasoning(); got != reasoning.String() {
			t.Fatalf("final reasoning = %q, want streamed %q", got, reasoning.String())
		}
		if got := resp.Text(); got != text.String() {
			t.Fatalf("final text = %q, want streamed %q", got, text.String())
		}
	})

	mu.Lock()
	defer mu.Unlock()
	if requests != 2 {
		t.Fatalf("requests = %d, want 2", requests)
	}
}

func TestPluginPreservesReasoningAndConfigAcrossToolCalls(t *testing.T) {
	var mu sync.Mutex
	var requests int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		requests++
		reqNum := requests
		mu.Unlock()
		var body struct {
			Messages   []map[string]any `json:"messages"`
			Model      string           `json:"model"`
			Thinking   map[string]any   `json:"thinking"`
			ToolChoice string           `json:"tool_choice"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		if body.Model != "kimi-k3" {
			t.Errorf("model = %q, want %q", body.Model, "kimi-k3")
		}
		if got := body.Thinking["type"]; got != "enabled" {
			t.Errorf("thinking.type = %v, want %q", got, "enabled")
		}
		if got := body.Thinking["keep"]; got != "all" {
			t.Errorf("thinking.keep = %v, want %q", got, "all")
		}
		// "required" forces the first call; after the tool response it
		// relaxes to "auto" so the model can answer.
		wantChoice := "required"
		if reqNum > 1 {
			wantChoice = "auto"
		}
		if body.ToolChoice != wantChoice {
			t.Errorf("request %d: tool_choice = %q, want %q", reqNum, body.ToolChoice, wantChoice)
		}

		w.Header().Set("Content-Type", "application/json")
		if reqNum == 1 {
			_, _ = io.WriteString(w, `{
				"id":"chatcmpl-tool-1",
				"object":"chat.completion",
				"created":1,
				"model":"kimi-k3",
				"choices":[{
					"index":0,
					"message":{
						"role":"assistant",
						"reasoning_content":"I should call the lookup tool.",
						"content":null,
						"tool_calls":[{
							"id":"call-1",
							"type":"function",
							"function":{"name":"lookup","arguments":"{\"value\":\"question\"}"}
						}]
					},
					"finish_reason":"tool_calls"
				}]
			}`)
			return
		}

		var assistant map[string]any
		for _, message := range body.Messages {
			if message["role"] == "assistant" {
				assistant = message
				break
			}
		}
		if assistant == nil {
			t.Error("second request has no assistant message")
		} else {
			if got := assistant["reasoning_content"]; got != "I should call the lookup tool." {
				t.Errorf("assistant reasoning_content = %v, want preserved reasoning", got)
			}
			if got := assistant["content"]; got == "I should call the lookup tool." {
				t.Errorf("assistant content incorrectly contains reasoning: %v", got)
			}
		}

		_, _ = io.WriteString(w, `{
			"id":"chatcmpl-tool-2",
			"object":"chat.completion",
			"created":1,
			"model":"kimi-k3",
			"choices":[{
				"index":0,
				"message":{
					"role":"assistant",
					"reasoning_content":"The tool returned the result.",
					"content":"Tool loop complete"
				},
				"finish_reason":"stop"
			}]
		}`)
	}))
	defer server.Close()

	ctx := context.Background()
	plugin := &kimi.Kimi{APIKey: "test-key", Opts: []option.RequestOption{option.WithBaseURL(server.URL + "/v1")}}
	g := genkit.MustInit(
		ctx,
		genkit.WithPlugins(plugin),
		genkit.WithDefaultModelName("kimi/kimi-k3"),
	)
	lookup := g.DefineTool(
		"lookup",
		"Looks up a value.",
		func(_ context.Context, input struct {
			Value string `json:"value"`
		}) (string, error) {
			return "result for " + input.Value, nil
		},
	)

	resp, err := g.Generate(
		ctx,
		genkit.WithPrompt("Use the lookup tool."),
		genkit.WithTools(lookup),
		genkit.WithToolChoice(genkit.ToolChoiceRequired),
		genkit.WithConfig(map[string]any{
			"thinking": map[string]any{
				"type": "enabled",
				"keep": "all",
			},
		}),
	)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if got := resp.Text(); got != "Tool loop complete" {
		t.Errorf("Text() = %q, want %q", got, "Tool loop complete")
	}
	if got := resp.Reasoning(); got != "The tool returned the result." {
		t.Errorf("Reasoning() = %q, want final-turn reasoning", got)
	}
	mu.Lock()
	defer mu.Unlock()
	if requests != 2 {
		t.Errorf("requests = %d, want 2", requests)
	}
}

// TestExtraPassthroughRidesTheWire pins the inherited passthrough on this
// plugin's own config: an undeclared field lands at the top level of the
// request, and a collision with the extra the plugin itself writes (thinking)
// resolves toward the caller's.
func TestExtraPassthroughRidesTheWire(t *testing.T) {
	var mu sync.Mutex
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decoding request body: %v", err)
		}
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id":"c1","object":"chat.completion","created":1,"model":"kimi-k3",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
		}`)
	}))
	defer server.Close()

	ctx := context.Background()
	plugin := &kimi.Kimi{APIKey: "test-key", Opts: []option.RequestOption{option.WithBaseURL(server.URL + "/v1")}}
	g := genkit.MustInit(ctx, genkit.WithPlugins(plugin))

	_, err := g.Generate(ctx, genkit.WithModelName("kimi/kimi-k3"),
		genkit.WithPrompt("hi"),
		genkit.WithConfig(map[string]any{
			"thinking": map[string]any{"type": "disabled"},
			"extra": map[string]any{
				"thinking":  map[string]any{"type": "enabled"},
				"kimi_beta": "on",
			},
		}),
	)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if got := body["kimi_beta"]; got != "on" {
		t.Errorf("kimi_beta = %v, want the undeclared field on the wire", got)
	}
	thinking, _ := body["thinking"].(map[string]any)
	if got := thinking["type"]; got != "enabled" {
		t.Errorf("thinking.type = %v, want the caller's extra winning over the config's own thinking", got)
	}
}

// TestToolChoiceRejectedOnK2Generation pins the capability split: Moonshot
// rejects tool_choice required on the K2 generation as "incompatible with
// thinking enabled", and thinking is on by default, so those models advertise
// no tool-choice steering and Genkit fails the request before the wire.
func TestToolChoiceRejectedOnK2Generation(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("request reached the server, want local rejection")
	}))
	defer server.Close()

	ctx := context.Background()
	plugin := &kimi.Kimi{APIKey: "test-key", Opts: []option.RequestOption{option.WithBaseURL(server.URL + "/v1")}}
	g := genkit.MustInit(ctx, genkit.WithPlugins(plugin))
	lookup := g.DefineTool("lookup", "Looks up a value.",
		func(_ context.Context, input struct {
			Value string `json:"value"`
		}) (string, error) {
			return "result for " + input.Value, nil
		})

	for _, model := range []string{"kimi-k2.5", "kimi-k2.6", "kimi-k2.7-code", "kimi-k2.7-code-highspeed"} {
		if _, err := g.Generate(ctx, genkit.WithModelName("kimi/"+model),
			genkit.WithPrompt("Use the lookup tool."),
			genkit.WithTools(lookup),
			genkit.WithToolChoice(genkit.ToolChoiceRequired),
		); err == nil {
			t.Errorf("%s Generate() error = nil, want the tool choice rejected", model)
		}
	}
}

// TestStopSequenceLengthRejected pins the per-entry limit end to end:
// Moonshot rejects a stop sequence over 32 ("stop sequence must not be longer
// than 32"), so the schema catches one before the wire.
func TestStopSequenceLengthRejected(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("request reached the server, want boundary validation to reject the config")
	}))
	defer server.Close()

	ctx := context.Background()
	plugin := &kimi.Kimi{APIKey: "test-key", Opts: []option.RequestOption{option.WithBaseURL(server.URL + "/v1")}}
	g := genkit.MustInit(ctx, genkit.WithPlugins(plugin))

	_, err := g.Generate(ctx, genkit.WithModelName("kimi/kimi-k3"),
		genkit.WithPrompt("Say OK."),
		genkit.WithConfig(map[string]any{"stopSequences": []string{strings.Repeat("x", 33)}}),
	)
	if err == nil {
		t.Fatal("Generate() error = nil, want the 33-character stop sequence rejected")
	}
	if !strings.Contains(err.Error(), "stopSequences") {
		t.Errorf("error = %v, want it to name stopSequences", err)
	}
}

// TestRequiredToolChoiceRelaxesWithFilesystemMiddleware runs a "required"
// tool loop through the filesystem middleware, which queues the file's
// contents as a user message after the tool response. The call is answered
// all the same, so the second request must relax to "auto" rather than
// force another read.
func TestRequiredToolChoiceRelaxesWithFilesystemMiddleware(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.txt"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var choices []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			ToolChoice string `json:"tool_choice"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
		}
		mu.Lock()
		choices = append(choices, body.ToolChoice)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		if body.ToolChoice == "required" {
			_, _ = io.WriteString(w, `{"id":"x","object":"chat.completion","created":1,"model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"filePath\":\"a.txt\"}"}}]},"finish_reason":"tool_calls"}]}`)
			return
		}
		_, _ = io.WriteString(w, `{"id":"y","object":"chat.completion","created":1,"model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()

	ctx := t.Context()
	g := genkit.MustInit(ctx, genkit.WithPlugins(&kimi.Kimi{APIKey: "test-key", Opts: []option.RequestOption{option.WithBaseURL(server.URL + "/v1")}}))
	resp, err := g.Generate(ctx, genkit.WithModelName("kimi/kimi-k3"), genkit.WithPrompt("Read a.txt."),
		genkit.WithToolChoice(genkit.ToolChoiceRequired), genkit.WithUse(middleware.Filesystem{RootDir: dir}), genkit.WithMaxTurns(4))
	if err != nil {
		t.Fatalf("Generate() error = %v (tool_choice per request: %v)", err, choices)
	}
	if got := resp.Text(); got != "done" {
		t.Errorf("Text() = %q, want %q", got, "done")
	}
	mu.Lock()
	defer mu.Unlock()
	if want := []string{"required", "auto"}; !reflect.DeepEqual(choices, want) {
		t.Errorf("tool_choice per request = %v, want %v", choices, want)
	}
}
