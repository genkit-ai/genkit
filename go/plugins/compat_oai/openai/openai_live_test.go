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
// only over the Responses API. Tools are not offered there yet, so the tool
// cases skip.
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
		ReasoningContent: true,
		LimitConfig: &responses.ResponseNewParams{
			Reasoning:       shared.ReasoningParam{Effort: shared.ReasoningEffortLow},
			MaxOutputTokens: openaiGo.Int(16),
		},
		Skip: map[string]string{
			"generate/streaming":              "the reply arrives as one chunk until the Responses stream is mapped",
			"generate/cancel while streaming": "the reply arrives as one chunk until the Responses stream is mapped",
			"generate/array output streaming": "the reply arrives as one chunk until the Responses stream is mapped",
			"generate/jsonl output streaming": "the reply arrives as one chunk until the Responses stream is mapped",
			"generate/reasoning streaming":    "the reply arrives as one chunk until the Responses stream is mapped",
			"agent/abort while streaming":     "the reply arrives as one chunk until the Responses stream is mapped",
			"agent/reasoning across turns":    "reasoning streams once the Responses stream is mapped and is replayed once output items are",
		},
	})
}
