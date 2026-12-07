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

	"github.com/genkit-ai/genkit-go/plugins/compat_oai/openai"
	"github.com/genkit-ai/genkit-go/plugins/internal/livetest"
	"github.com/genkit-ai/genkit-go/plugins/internal/oailive"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	openaiGo "github.com/openai/openai-go"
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
		Embedder:   genkit.LookupEmbedder(g, "openai/text-embedding-3-small"),
		Dimensions: 1536,
		Normalized: true,
	})

	// The SDK's own request type carries the sampling fields, which reasoning
	// models accept only at effort none. gpt-5.6-luna rejects stop sequences.
	t.Run("sdk config", func(t *testing.T) {
		resp, err := genkit.Generate(t.Context(), g,
			ai.WithModel(openai.ModelRef("gpt-5.6-luna", &openaiGo.ChatCompletionNewParams{
				ReasoningEffort:     shared.ReasoningEffort("none"),
				Temperature:         openaiGo.Float(0.2),
				MaxCompletionTokens: openaiGo.Int(50),
				TopP:                openaiGo.Float(0.5),
			})),
			ai.WithPrompt("Write a short sentence about artificial intelligence."),
		)
		if err != nil {
			t.Fatalf("Generate() error = %v", err)
		}
		if resp.Text() == "" {
			t.Error("Text() is empty")
		}
	})
}
