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

package googlegenai_test

import (
	"testing"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	"github.com/genkit-ai/genkit-go/plugins/internal/livetest"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	"google.golang.org/genai"
)

func TestGoogleAILive(t *testing.T) {
	apiKey := livetest.Env(t, "GEMINI_API_KEY", "GOOGLE_API_KEY")
	g := livetest.Init(t, &googlegenai.GoogleAI{APIKey: apiKey})

	const flash = "gemini-3.5-flash"
	runGenAI(t, g, genaiSuite{
		Suite: livetest.Suite{
			Model: googlegenai.ModelRef("googleai/"+flash, nil),
			ReasoningModel: googlegenai.ModelRef("googleai/"+flash, &genai.GenerateContentConfig{
				ThinkingConfig: &genai.ThinkingConfig{IncludeThoughts: true},
			}),
			// Gemini thinks on every request but returns its thought
			// summaries only on some, so the content is not checked; the
			// thought signatures still have to survive every turn.
			LimitConfig:       &genai.GenerateContentConfig{MaxOutputTokens: 16},
			ToolResponseMedia: true,
			BadKeyPlugin:      &googlegenai.GoogleAI{APIKey: "invalid"},
		},
		ref: func(id string, c *genai.GenerateContentConfig) ai.ModelRef {
			return googlegenai.ModelRef("googleai/"+id, c)
		},
		flash:       flash,
		imageModel:  "gemini-3.1-flash-image",
		speechModel: "gemini-2.5-flash-preview-tts",
		videoModel:  "veo-3.1-lite-generate-preview",
		videoRef:    func(id string) ai.ModelRef { return googlegenai.VideoModelRef("googleai/"+id, nil) },
	})

	livetest.RunEmbedder(t, g, livetest.EmbedderSuite{
		Embedder:   genkit.LookupEmbedder(g, "googleai/gemini-embedding-001"),
		Dimensions: 3072,
		Normalized: true,
	})
}

// TestGoogleAIInteractionsLive runs the checklist against a model the
// Interactions API serves.
func TestGoogleAIInteractionsLive(t *testing.T) {
	apiKey := livetest.Env(t, "GEMINI_API_KEY", "GOOGLE_API_KEY")
	g := livetest.Init(t, &googlegenai.GoogleAI{APIKey: apiKey})

	const flash = "gemini-3.8-flash"
	runGenAI(t, g, genaiSuite{
		Suite: livetest.Suite{
			Model: googlegenai.ModelRef("googleai/"+flash, nil),
			ReasoningModel: googlegenai.ModelRef("googleai/"+flash, &genai.GenerateContentConfig{
				ThinkingConfig: &genai.ThinkingConfig{IncludeThoughts: true},
			}),
			LimitConfig:       &genai.GenerateContentConfig{MaxOutputTokens: 16},
			ToolResponseMedia: true,
			BadKeyPlugin:      &googlegenai.GoogleAI{APIKey: "invalid"},
		},
		ref: func(id string, c *genai.GenerateContentConfig) ai.ModelRef {
			return googlegenai.ModelRef("googleai/"+id, c)
		},
		flash: flash,
	})
}
