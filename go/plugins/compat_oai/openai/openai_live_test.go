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

package openai_test

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"genkit.dev/genkit/plugins/compat_oai/openai"
	"genkit.dev/genkit/plugins/internal/livetest"
	"genkit.dev/genkit/plugins/internal/oailive"
	"genkit.dev/genkit/v2"
	openaiGo "github.com/openai/openai-go"
	"github.com/openai/openai-go/responses"
	"github.com/openai/openai-go/shared"
)

func TestPluginLive(t *testing.T) {
	apiKey := livetest.Env(t, "OPENAI_API_KEY")
	oai := &openai.OpenAI{APIKey: apiKey}
	g := livetest.Init(t, oai)

	// gpt-5.6-luna calls tools in Chat Completions only at effort none.
	luna := openai.ModelRef("gpt-5.6-luna", &openaiGo.ChatCompletionNewParams{
		ReasoningEffort: shared.ReasoningEffort("none"),
	})

	oailive.Run(t, g, oailive.Suite{
		Suite: livetest.Suite{
			Model: luna,
			// The chat completions API takes the effort knob but keeps the
			// reasoning content server-side. gpt-5.2 takes tools at any effort.
			ReasoningModel: openai.ModelRef("gpt-5.2", &openaiGo.ChatCompletionNewParams{
				ReasoningEffort: shared.ReasoningEffortLow,
			}),
			VisionModel: luna,
			// Chat completions read input_audio on the audio models only.
			AudioModel:    openai.ModelRef("gpt-audio-1.5", nil),
			DocumentModel: luna,
			// Images a tool returns go in a user message after the tool
			// messages.
			ToolResponseMedia: true,
			LimitConfig: &openaiGo.ChatCompletionNewParams{
				MaxCompletionTokens: openaiGo.Int(16),
			},
			BadKeyPlugin: &openai.OpenAI{APIKey: "invalid"},
		},
		// No ExtraConfig: this plugin speaks the SDK's own request type,
		// which has no extra passthrough.
	})

	livetest.RunEmbedder(t, g, livetest.EmbedderSuite{
		Embedder:   g.LookupEmbedder("openai/text-embedding-3-small"),
		Dimensions: 1536,
		Normalized: true,
	})

	// The SDK's own request type carries the sampling fields, which reasoning
	// models accept only at effort none. gpt-5.6-luna rejects stop sequences.
	t.Run("sdk config", func(t *testing.T) {
		resp, err := g.Generate(t.Context(), genkit.WithModel(openai.ModelRef("gpt-5.6-luna", &openaiGo.ChatCompletionNewParams{
			ReasoningEffort:     shared.ReasoningEffort("none"),
			Temperature:         openaiGo.Float(0.2),
			MaxCompletionTokens: openaiGo.Int(50),
			TopP:                openaiGo.Float(0.5),
		})),
			genkit.WithPrompt("Write a short sentence about artificial intelligence."),
		)
		if err != nil {
			t.Fatalf("Generate() error = %v", err)
		}
		if resp.Text() == "" {
			t.Error("Text() is empty")
		}
	})
}

// TestResponsesLive runs the shared checklist against a model OpenAI serves
// only over the Responses API.
func TestResponsesLive(t *testing.T) {
	apiKey := livetest.Env(t, "OPENAI_API_KEY")
	g := livetest.Init(t, &openai.OpenAI{APIKey: apiKey})
	codex := openai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{
		Reasoning: shared.ReasoningParam{Effort: shared.ReasoningEffortLow},
	})
	livetest.Run(t, g, livetest.Suite{
		Model:         codex,
		VisionModel:   codex,
		DocumentModel: codex,
		ReasoningModel: openai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{
			Reasoning: shared.ReasoningParam{Effort: shared.ReasoningEffortMedium, Summary: shared.ReasoningSummaryDetailed},
		}),
		// OpenAI returns a reasoning summary only some of the time for a short
		// question, so the summary itself is pinned by the unit tests.
		ReasoningContent: false,
		LimitConfig: &openai.ResponsesConfig{ResponseNewParams: responses.ResponseNewParams{
			Reasoning:       shared.ReasoningParam{Effort: shared.ReasoningEffortLow},
			MaxOutputTokens: openaiGo.Int(16),
		}},
		ToolResponseMedia: true,
	}, livetest.Group{Name: "responses", Cases: responsesReplayCases(t, g)})
}

// responsesReplayCases replay items with no Genkit equivalent, which only the
// Responses API produces, on the turn after them.
func responsesReplayCases(t *testing.T, g *genkit.Genkit) []livetest.Case {
	followUp := func(t *testing.T, config map[string]any, prompt, next string) {
		t.Helper()
		ctx := t.Context()
		first, err := g.Generate(ctx, genkit.WithModelName("openai/gpt-5.3-codex"), genkit.WithConfig(config), genkit.WithPrompt(prompt))
		if err != nil {
			t.Fatalf("first turn: Generate() error = %v", err)
		}
		carried := 0
		for _, p := range first.Message.Content {
			if p.IsCustom() {
				carried++
			}
		}
		if carried == 0 {
			t.Fatalf("first turn kept no built-in tool items: %+v", first.Message.Content)
		}
		second, err := g.Generate(ctx, genkit.WithModelName("openai/gpt-5.3-codex"), genkit.WithConfig(config),
			genkit.WithMessages(append(first.History(), genkit.NewUserTextMessage(next))...))
		if err != nil {
			t.Fatalf("second turn, replaying %d carried items: Generate() error = %v", carried, err)
		}
		if second.Text() == "" {
			t.Error("second turn: Text() is empty")
		}
	}
	return []livetest.Case{
		{Name: "web search replay", Run: func(t *testing.T) {
			followUp(t, map[string]any{"tools": []any{map[string]any{"type": "web_search_preview"}}},
				"Search the web for the latest Node.js LTS release and name it.", "When was it released?")
		}},
		{Name: "code interpreter replay", Run: func(t *testing.T) {
			followUp(t, map[string]any{"tools": []any{map[string]any{"type": "code_interpreter", "container": map[string]any{"type": "auto"}}}},
				"Use the python tool to compute 2**100 and reply with the number.", "Now divide that by 3 with the tool.")
		}},
		{Name: "chat model over the Responses API", Run: func(t *testing.T) {
			resp, err := g.Generate(t.Context(), genkit.WithModel(openai.ResponsesModelRef("gpt-4.1-mini", nil)),
				genkit.WithPrompt("Reply with the word pong."))
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if !strings.Contains(strings.ToLower(resp.Text()), "pong") {
				t.Errorf("Text() = %q, want pong", resp.Text())
			}
		}},
		{Name: "tools on a model that takes them only over the Responses API", Run: func(t *testing.T) {
			double := g.DefineTool("doubleIt", "Doubles a number.", func(_ context.Context, in struct{ N int }) (int, error) { return in.N * 2, nil })
			resp, err := g.Generate(t.Context(), genkit.WithModel(openai.ResponsesModelRef("gpt-6-astra", nil)), genkit.WithTools(double),
				genkit.WithPrompt("Use the doubleIt tool on 21 and reply with just the result."))
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if !strings.Contains(resp.Text(), "42") {
				t.Errorf("Text() = %q, want 42", resp.Text())
			}
		}},
		{Name: "chained tool loop", Run: func(t *testing.T) {
			ctx := t.Context()
			first, err := g.Generate(ctx, genkit.WithModel(openai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{Store: openaiGo.Bool(true)})),
				genkit.WithPrompt("Remember the number 21. Reply with OK."))
			if err != nil {
				t.Fatal(err)
			}
			id, _ := first.Message.Metadata["openai"].(map[string]any)["responseId"].(string)
			double := g.DefineTool("doubleChained", "Doubles a number.", func(_ context.Context, in struct{ N int }) (int, error) { return in.N * 2, nil })
			resp, err := g.Generate(ctx, genkit.WithModel(openai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{PreviousResponseID: openaiGo.String(id)})),
				genkit.WithTools(double), genkit.WithPrompt("Use doubleChained on the number I asked you to remember, then reply with just the result."))
			if err != nil {
				t.Fatalf("chained Generate() error = %v", err)
			}
			if !strings.Contains(resp.Text(), "42") {
				t.Errorf("Text() = %q, want 42", resp.Text())
			}
		}},
		{Name: "edited history", Run: func(t *testing.T) {
			ctx := t.Context()
			first, err := g.Generate(ctx, genkit.WithModelName("openai/gpt-5.3-codex"), genkit.WithPrompt("Reply with the word apple."))
			if err != nil {
				t.Fatal(err)
			}
			history := first.History()
			last := history[len(history)-1]
			for _, p := range last.Content {
				if p.IsText() {
					p.Text = "banana"
				}
			}
			resp, err := g.Generate(ctx, genkit.WithModelName("openai/gpt-5.3-codex"),
				genkit.WithMessages(append(history, genkit.NewUserTextMessage("Which fruit did you just say? One word."))...))
			if err != nil {
				t.Fatalf("Generate() with an edited reply error = %v", err)
			}
			if !strings.Contains(strings.ToLower(resp.Text()), "banana") {
				t.Errorf("Text() = %q, want the edited reply seen", resp.Text())
			}
		}},
	}
}

// TestPluginTransportLive sends a chat model over the Responses API through
// the plugin's Transport, with no config.
func TestPluginTransportLive(t *testing.T) {
	apiKey := livetest.Env(t, "OPENAI_API_KEY")
	g := livetest.Init(t, &openai.OpenAI{APIKey: apiKey, Transport: openai.TransportResponses})
	resp, err := g.Generate(t.Context(), genkit.WithModelName("openai/gpt-4.1-mini"), genkit.WithPrompt("Reply with the word pong."))
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	raw, _ := resp.Raw.(json.RawMessage)
	var body struct {
		Object string `json:"object"`
	}
	if err := json.Unmarshal(raw, &body); err != nil || body.Object != "response" {
		t.Errorf("Raw object = %q (%v), want a Responses API response", body.Object, err)
	}
}
