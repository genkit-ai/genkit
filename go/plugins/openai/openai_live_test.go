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
//
// SPDX-License-Identifier: Apache-2.0

package openai_test

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/openai/openai-go"
	oresp "github.com/openai/openai-go/responses"
	"github.com/openai/openai-go/shared"

	openaiPlugin "genkit.dev/genkit/plugins/openai"
	"genkit.dev/genkit/v2"
)

func TestOpenAILive(t *testing.T) {
	if _, ok := requireEnv("OPENAI_API_KEY"); !ok {
		t.Skip("OPENAI_API_KEY not found in the environment")
	}

	type outFormat struct {
		Country string `json:"country"`
	}

	ctx := context.Background()
	plugin := &openaiPlugin.OpenAI{}
	if baseURL, ok := os.LookupEnv("OPENAI_BASE_URL"); ok {
		plugin.BaseURL = baseURL
	}
	g, err := genkit.Init(ctx, genkit.WithPlugins(plugin))
	if err != nil {
		t.Fatal(err)
	}

	modelName := requireEnvValue("OPENAI_MODEL", "gpt-4.1")

	t.Run("text generation", func(t *testing.T) {
		m := openaiPlugin.ModelRef(modelName, nil)
		resp, err := g.Generate(ctx,
			genkit.WithModel(m),
			genkit.WithMessages(genkit.NewUserMessage(genkit.NewTextPart("Say ARR exactly once and be short."))),
		)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(resp.Text(), "ARR") {
			t.Fatalf("expected ARR in response, got: %s", resp.Text())
		}
	})

	t.Run("streaming", func(t *testing.T) {
		m := openaiPlugin.ModelRef(modelName, nil)
		streamed := ""
		final, err := g.Generate(ctx,
			genkit.WithModel(m),
			genkit.WithPrompt("Tell me a short story about a frog."),
			genkit.WithStreaming(func(ctx context.Context, c *genkit.ModelResponseChunk) error {
				streamed += c.Text()
				return nil
			}),
		)
		if err != nil {
			t.Fatal(err)
		}
		if streamed == "" {
			t.Fatal("expected streamed content")
		}
		if final.Text() == "" {
			t.Fatal("expected final text")
		}
	})

	t.Run("structured output", func(t *testing.T) {
		m := openaiPlugin.ModelRef(modelName, nil)
		resp, err := g.Generate(ctx,
			genkit.WithModel(m),
			genkit.WithPrompt("Which country was Napoleon emperor of?"),
			genkit.WithOutputType(outFormat{}),
		)
		if err != nil {
			t.Fatal(err)
		}
		ans, err := resp.OutputAs[outFormat]()
		if err != nil {
			t.Fatal(err)
		}
		if ans.Country == "" {
			t.Fatal("expected structured output country")
		}
	})

	t.Run("tools", func(t *testing.T) {
		m := openaiPlugin.ModelRef(modelName, nil)
		weatherTool := g.DefineTool(
			"weather",
			"Returns the weather for the given location",
			func(ctx context.Context, input struct {
				Location string `json:"location"`
			}) (string, error) {
				return "sunny", nil
			},
		)

		resp, err := g.Generate(ctx,
			genkit.WithModel(m),
			genkit.WithPrompt("What is the weather in San Francisco?"),
			genkit.WithTools(weatherTool),
		)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Text() == "" {
			t.Fatal("expected tool-assisted response")
		}
	})

	// A reasoning model replays its reasoning items across the tool loop,
	// stored or, with store false, from their encrypted content.
	reasoningModel := requireEnvValue("OPENAI_REASONING_MODEL", "gpt-5.4-mini")
	for i, tc := range []struct {
		store, encrypted bool
	}{{true, false}, {false, true}, {false, false}} {
		store := tc.store
		t.Run(fmt.Sprintf("reasoning tool loop store=%v encrypted=%v", tc.store, tc.encrypted), func(t *testing.T) {
			lookup := g.DefineTool(
				fmt.Sprintf("lookup_code_%d", i),
				"Returns the secret code for a name",
				func(ctx context.Context, input struct {
					Name string `json:"name"`
				}) (string, error) {
					return "code-" + input.Name, nil
				},
			)
			config := &oresp.ResponseNewParams{
				Store:     openai.Bool(store),
				Reasoning: shared.ReasoningParam{Effort: shared.ReasoningEffortLow, Summary: shared.ReasoningSummaryAuto},
			}
			if tc.encrypted {
				config.Include = []oresp.ResponseIncludable{oresp.ResponseIncludableReasoningEncryptedContent}
			}
			resp, err := g.Generate(ctx,
				genkit.WithModel(openaiPlugin.ModelRef(reasoningModel, config)),
				genkit.WithPrompt("Look up the secret codes for alice and then for bob, one call at a time, and reply with both codes."),
				genkit.WithTools(lookup),
			)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(resp.Text(), "code-alice") || !strings.Contains(resp.Text(), "code-bob") {
				t.Fatalf("reply %q is missing the codes", resp.Text())
			}
		})
	}

	t.Run("structured output with a map and an array root", func(t *testing.T) {
		type withMap struct {
			Name  string         `json:"name"`
			Attrs map[string]any `json:"attrs"`
		}
		out, _, err := g.GenerateData[withMap](ctx,
			genkit.WithModel(openaiPlugin.ModelRef(modelName, nil)),
			genkit.WithPrompt("Describe a red apple: name it apple, with attrs color=red and taste=sweet."),
		)
		if err != nil {
			t.Fatal(err)
		}
		if out.Attrs["color"] == nil {
			t.Fatalf("map field came back empty: %+v", out)
		}

		list, _, err := g.GenerateData[[]string](ctx,
			genkit.WithModel(openaiPlugin.ModelRef(modelName, nil)),
			genkit.WithPrompt("List three primary colors."),
		)
		if err != nil {
			t.Fatal(err)
		}
		if len(list) != 3 {
			t.Fatalf("got %v, want three colors", list)
		}
	})

	t.Run("previous response id", func(t *testing.T) {
		m := openaiPlugin.ModelRef(modelName, nil)
		first, err := g.Generate(ctx,
			genkit.WithModel(m),
			genkit.WithPrompt("Reply with exactly: first"),
		)
		if err != nil {
			t.Fatal(err)
		}

		raw, ok := first.Raw.(string)
		if !ok || raw == "" {
			t.Skip("raw response not stored as string; skipping previous_response_id test")
		}

		req := oresp.Response{}
		if err := req.UnmarshalJSON([]byte(raw)); err != nil {
			t.Skipf("unable to decode raw response: %v", err)
		}
		if req.ID == "" {
			t.Skip("response id unavailable")
		}

		second, err := g.Generate(ctx,
			genkit.WithModel(m),
			genkit.WithConfig(&oresp.ResponseNewParams{
				PreviousResponseID: openai.String(req.ID),
			}),
			genkit.WithPrompt("Now reply with exactly: second"),
		)
		if err != nil {
			t.Fatal(err)
		}
		if second.Text() == "" {
			t.Fatal("expected continuation response")
		}
	})
}

func requireEnv(key string) (string, bool) {
	val, ok := os.LookupEnv(key)
	return val, ok
}

func requireEnvValue(key, fallback string) string {
	if val, ok := os.LookupEnv(key); ok && val != "" {
		return val
	}
	return fallback
}
