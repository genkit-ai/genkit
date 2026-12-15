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
	"os"
	"strings"
	"testing"

	"genkit.dev/genkit/plugins/googlegenai"
	"genkit.dev/genkit/plugins/internal/livetest"
	"genkit.dev/genkit/v2"
	"google.golang.org/genai"
)

func TestVertexAILive(t *testing.T) {
	// Authentication is ambient (Application Default Credentials).
	projectID := livetest.Env(t, "GOOGLE_CLOUD_PROJECT")
	location := os.Getenv("GOOGLE_CLOUD_LOCATION")
	if location == "" {
		location = "global"
	}
	g := livetest.Init(t, &googlegenai.GoogleGenAI{
		ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise, Project: projectID, Location: location},
	})

	const flash = "gemini-3.5-flash"
	s := genaiSuite{
		Suite: livetest.Suite{
			Model: googlegenai.ModelRef(flash, nil),
			ReasoningModel: googlegenai.ModelRef(flash, &genai.GenerateContentConfig{
				ThinkingConfig: &genai.ThinkingConfig{IncludeThoughts: true},
			}),
			// Gemini thinks on every request but returns its thought
			// summaries only on some, so the content is not checked; the
			// thought signatures still have to survive every turn.
			LimitConfig:       &genai.GenerateContentConfig{MaxOutputTokens: 16},
			ToolResponseMedia: true,
		},
		ref: func(id string, c *genai.GenerateContentConfig) genkit.ModelRef {
			return googlegenai.ModelRef(id, c)
		},
		flash:       flash,
		speechModel: "gemini-2.5-flash-tts",
		videoModel:  "veo-3.1-lite-generate-001",
		videoRef:    func(id string) genkit.ModelRef { return googlegenai.VideoModelRef(id, nil) },
	}
	// Gemini image output is served only from the global location.
	if location == "global" {
		s.imageModel = "gemini-3.1-flash-image"
	}
	runGenAI(t, g, s)

	livetest.RunEmbedder(t, g, livetest.EmbedderSuite{
		Embedder:   g.LookupEmbedder("googlegenai/gemini-embedding-001"),
		Dimensions: 3072,
		Normalized: true,
	})

	// sayHello generates on a fresh Genkit instance with plugin, which these
	// checks configure differently from the one above.
	sayHello := func(t *testing.T, plugin *googlegenai.GoogleGenAI) {
		t.Helper()
		gAlt := genkit.MustInit(t.Context(), genkit.WithPlugins(plugin))
		resp, err := gAlt.Generate(t.Context(), genkit.WithModel(googlegenai.ModelRef(flash, nil)),
			genkit.WithPrompt("Say hello in one short sentence."))
		if err != nil {
			t.Fatalf("Generate() error = %v", err)
		}
		if strings.TrimSpace(resp.Text()) == "" {
			t.Error("Text() is empty")
		}
	}

	t.Run("tuned gemini endpoint", func(t *testing.T) {
		endpointID := os.Getenv("GENKIT_VERTEX_TUNED_ENDPOINT")
		if endpointID == "" {
			t.Skip("GENKIT_VERTEX_TUNED_ENDPOINT is not set")
		}
		name := endpointID
		if !strings.HasPrefix(name, "endpoints/") && !strings.HasPrefix(name, "projects/") {
			name = "endpoints/" + name
		}
		// The plugin resolves a tuned endpoint from its name, in either form.
		gTuned := genkit.MustInit(t.Context(), genkit.WithPlugins(&googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise, Project: projectID, Location: location},
		}))
		resp, err := gTuned.Generate(t.Context(), genkit.WithModelName("googlegenai/"+name),
			genkit.WithPrompt("Say hello in one short sentence."))
		if err != nil {
			t.Fatalf("Generate() error = %v", err)
		}
		if strings.TrimSpace(resp.Text()) == "" {
			t.Error("Text() is empty")
		}
	})

	// Multi-region ("us"/"eu") endpoints are not enabled on every project,
	// so the check is opt-in.
	t.Run("multi-region location", func(t *testing.T) {
		multiRegion := os.Getenv("GENKIT_VERTEX_MULTIREGION_LOCATION")
		if multiRegion == "" {
			t.Skip("GENKIT_VERTEX_MULTIREGION_LOCATION is not set")
		}
		sayHello(t, &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise, Project: projectID, Location: multiRegion},
		})
	})

	t.Run("plugin-level apiVersion override", func(t *testing.T) {
		sayHello(t, &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{
				Backend:     genai.BackendEnterprise,
				Project:     projectID,
				Location:    location,
				HTTPOptions: genai.HTTPOptions{APIVersion: "v1"},
			},
		})
	})
}

// TestVertexAIInteractionsLive runs the checklist against a model the
// Interactions API serves on Vertex AI.
func TestVertexAIInteractionsLive(t *testing.T) {
	projectID := livetest.Env(t, "GOOGLE_CLOUD_PROJECT")
	location := os.Getenv("GOOGLE_CLOUD_LOCATION")
	if location == "" {
		location = "global"
	}
	g := livetest.Init(t, &googlegenai.GoogleGenAI{
		ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise, Project: projectID, Location: location},
	})

	const flash = "gemini-3.8-flash"
	runGenAI(t, g, genaiSuite{
		Suite: livetest.Suite{
			Model: googlegenai.ModelRef(flash, nil),
			ReasoningModel: googlegenai.ModelRef(flash, &genai.GenerateContentConfig{
				ThinkingConfig: &genai.ThinkingConfig{IncludeThoughts: true},
			}),
			LimitConfig:       &genai.GenerateContentConfig{MaxOutputTokens: 16},
			ToolResponseMedia: true,
		},
		ref: func(id string, c *genai.GenerateContentConfig) genkit.ModelRef {
			return googlegenai.ModelRef(id, c)
		},
		flash: flash,
	})
}
