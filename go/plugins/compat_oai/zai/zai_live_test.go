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

package zai_test

import (
	"testing"

	"github.com/genkit-ai/genkit-go/plugins/compat_oai/zai"
	"github.com/genkit-ai/genkit-go/plugins/internal/livetest"
	"github.com/genkit-ai/genkit-go/plugins/internal/oailive"
)

func TestPluginLive(t *testing.T) {
	livetest.Env(t, "ZAI_API_KEY")
	g := livetest.Init(t, &zai.ZAI{})

	// Thinking is on by default, so the cheap checks turn it off and the
	// reasoning checks turn it back on.
	noThinking := &zai.ThinkingConfig{Type: zai.ThinkingTypeDisabled}
	oailive.Run(t, g, oailive.Suite{
		Suite: livetest.Suite{
			Model: zai.ModelRef("glm-5.1", &zai.ChatConfig{Thinking: noThinking}),
			// GLM 5.1 rather than a later model: GLM 5.3 at times skips
			// thinking before a simple tool call, which the reasoning cases
			// need to see.
			ReasoningModel: zai.ModelRef("glm-5.1", &zai.ChatConfig{
				Thinking: &zai.ThinkingConfig{Type: zai.ThinkingTypeEnabled},
			}),
			ReasoningContent: true,
			VisionModel:      zai.ModelRef("glm-5.3-flashx", nil),
			DocumentModel:    zai.ModelRef("glm-5.3-flashx", nil),
			LimitConfig:      &zai.ChatConfig{MaxOutputTokens: 16, Thinking: noThinking},
			BadKeyPlugin:     &zai.ZAI{APIKey: "invalid"},
			Skip:             map[string]string{},
		},
		ExtraConfig: map[string]any{
			"thinking": map[string]any{"type": "disabled"},
			"extra":    map[string]any{"user_id": "genkit-livetest"},
		},
	})
}
