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

package genkit_test

import (
	"context"
	"slices"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/internal/genkittest"
	"github.com/google/go-cmp/cmp"
)

func TestCollectionOptionsAccumulate(t *testing.T) {
	t.Parallel()

	t.Run("messages append across WithMessages and WithMessagesFn without aliasing caller history", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		sm := genkittest.DefineScriptModel(t, g, "test/msg-accum", genkittest.Turn{Text: "ok"})

		history := make([]*genkit.Message, 1, 4)
		history[0] = genkit.NewUserTextMessage("a")

		_, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithMessages(history...),
			genkit.WithMessages(genkit.NewUserTextMessage("b"), genkit.NewUserTextMessage("c")),
			genkit.WithMessagesFn(func(context.Context, any) ([]*genkit.Message, error) {
				return []*genkit.Message{genkit.NewUserTextMessage("d")}, nil
			}),
		)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}

		// Appending to caller's spare capacity must not mutate messages already delivered to the model.
		history = append(history, genkit.NewUserTextMessage("caller-next"))

		reqs := sm.Requests()
		if len(reqs) != 1 {
			t.Fatalf("got %d requests, want 1", len(reqs))
		}
		var got []string
		for _, m := range reqs[0].Messages {
			got = append(got, m.Text())
		}
		if diff := cmp.Diff([]string{"a", "b", "c", "d"}, got); diff != "" {
			t.Errorf("messages mismatch (-want +got):\n%s", diff)
		}
		if history[0].Text() != "a" || history[1].Text() != "caller-next" {
			t.Errorf("caller history mutated: %q, %q", history[0].Text(), history[1].Text())
		}
	})

	t.Run("tools, docs, resources, and middleware accumulate in order", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		sm := genkittest.DefineScriptModel(t, g, "test/accum", genkittest.Turn{Text: "ok"})

		t1 := genkit.NewTool("t1", "first", func(context.Context, struct{}) (string, error) { return "1", nil })
		t2 := genkit.NewTool("t2", "second", func(context.Context, struct{}) (string, error) { return "2", nil })
		t3 := genkit.NewTool("t3", "third", func(context.Context, struct{}) (string, error) { return "3", nil })

		resA := genkit.NewResource("a", "res://a", func(context.Context, *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart("from-a")}}, nil
		})
		resB := genkit.NewResource("b", "res://b", func(context.Context, *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart("from-b")}}, nil
		})

		var order []string
		mw := func(label string) genkit.MiddlewareFunc {
			return func(context.Context) (*genkit.Hooks, error) {
				return &genkit.Hooks{
					WrapModel: func(ctx context.Context, p *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
						order = append(order, label)
						return next(ctx, p)
					},
				}, nil
			}
		}

		_, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithMessages(genkit.NewUserMessage(
				genkit.NewResourcePart("res://a"),
				genkit.NewResourcePart("res://b"),
			)),
			genkit.WithTools(t1, t2),
			genkit.WithTools(t3),
			genkit.WithDocs(genkit.DocumentFromText("doc1", nil)),
			genkit.WithTextDocs("doc2"),
			genkit.WithResources(resA),
			genkit.WithResources(resB),
			genkit.WithUse(mw("first")),
			genkit.WithUse(mw("second"), mw("third")),
		)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}

		req := sm.Requests()[0]
		var toolNames []string
		for _, td := range req.Tools {
			toolNames = append(toolNames, td.Name)
		}
		if !slices.Equal(toolNames, []string{"t1", "t2", "t3"}) {
			t.Errorf("tools = %v, want [t1 t2 t3]", toolNames)
		}
		if len(req.Docs) != 2 {
			t.Errorf("len(Docs) = %d, want 2", len(req.Docs))
		}
		if !slices.Equal(order, []string{"first", "second", "third"}) {
			t.Errorf("middleware order = %v, want [first second third]", order)
		}
		if got := req.Messages[0].Text(); !strings.Contains(got, "from-afrom-b") || !strings.Contains(got, "doc1") || !strings.Contains(got, "doc2") {
			t.Errorf("resolved message text = %q, want resources and docs", got)
		}
	})
}

func TestSingleValueOptionsLastWins(t *testing.T) {
	t.Parallel()

	t.Run("model, config, tool choice, system, prompt, and stream take last value", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		first := genkittest.DefineScriptModel(t, g, "test/first", genkittest.Turn{Text: "from-first"})
		second := genkittest.DefineScriptModel(t, g, "test/second", genkittest.Turn{
			Text:   "from-second",
			Chunks: []string{"chunk"},
		})

		type optionTestConfig struct {
			Temperature float64 `json:"temperature,omitempty"`
		}
		var firstStreamCalls, secondStreamCalls int
		resp, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(first.Model),
			genkit.WithModelName("test/second"),
			// A typed nil *Model must not erase an earlier model selection.
			genkit.WithModel((*genkit.Model)(nil)),
			genkit.WithConfig(&optionTestConfig{Temperature: 0.1}),
			genkit.WithConfig(&optionTestConfig{Temperature: 0.9}),
			genkit.WithToolChoice(genkit.ToolChoiceAuto),
			genkit.WithToolChoice(genkit.ToolChoiceRequired),
			genkit.WithSystem("sys-one"),
			genkit.WithSystemFn(func(context.Context, any) (string, error) { return "sys-two", nil }),
			genkit.WithPromptFn(func(context.Context, any) (string, error) { return "usr-one", nil }),
			genkit.WithPrompt("usr-two"),
			genkit.WithStreaming(func(context.Context, *genkit.ModelResponseChunk) error {
				firstStreamCalls++
				return nil
			}),
			genkit.WithStreaming(func(context.Context, *genkit.ModelResponseChunk) error {
				secondStreamCalls++
				return nil
			}),
		)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if resp.Text() != "from-second" || first.Calls() != 0 || second.Calls() != 1 {
			t.Fatalf("model routing: text=%q first=%d second=%d", resp.Text(), first.Calls(), second.Calls())
		}
		if firstStreamCalls != 0 || secondStreamCalls != 1 {
			t.Errorf("stream callbacks: first=%d second=%d, want 0 and 1", firstStreamCalls, secondStreamCalls)
		}

		req := second.Requests()[0]
		cfg, ok := req.Config.(*optionTestConfig)
		if !ok || cfg.Temperature != 0.9 {
			t.Errorf("Config = %#v, want Temperature 0.9", req.Config)
		}
		if req.ToolChoice != genkit.ToolChoiceRequired {
			t.Errorf("ToolChoice = %q, want %q", req.ToolChoice, genkit.ToolChoiceRequired)
		}
		if len(req.Messages) != 2 || req.Messages[0].Role != genkit.RoleSystem || req.Messages[0].Text() != "sys-two" || req.Messages[1].Text() != "usr-two" {
			t.Errorf("messages = %+v, want [system:sys-two user:usr-two]", req.Messages)
		}
	})

	t.Run("output schema overrides WithOutputType while keeping JSON format", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		sm := genkittest.DefineScriptModel(t, g, "test/out-schema", genkittest.Turn{
			Message: &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewJSONPart(`{"n":"ok"}`)}},
		})
		custom := map[string]any{
			"type":       "object",
			"properties": map[string]any{"n": map[string]any{"type": "string"}},
			"required":   []any{"n"},
		}
		if _, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithPrompt("go"),
			genkit.WithOutputType(struct {
				Value int `json:"value"`
			}{}),
			genkit.WithOutputSchema(custom),
		); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		req := sm.Requests()[0]
		if req.Output == nil || req.Output.Format != genkit.OutputFormatJSON {
			t.Fatalf("Output = %+v, want JSON format", req.Output)
		}
		if diff := cmp.Diff(custom, req.Output.Schema); diff != "" {
			t.Errorf("Output.Schema mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("input schema name overrides WithInputType and clears stale defaults", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		genkit.DefineSchema(g, "Override", map[string]any{
			"type":       "object",
			"properties": map[string]any{"label": map[string]any{"type": "string"}},
		})
		p := genkit.DefinePrompt[map[string]any](g, "override-prompt",
			genkit.WithPrompt("test={{test}} label={{label}}"),
			genkit.WithInputType(struct {
				Test string `json:"test"`
			}{Test: "stale"}),
			genkit.WithInputSchemaName("Override"),
		)
		req, err := p.Render(t.Context(), map[string]any{"label": "fresh"})
		if err != nil {
			t.Fatalf("Render: %v", err)
		}
		if got := req.Messages[0].Text(); got != "test= label=fresh" {
			t.Errorf("rendered = %q, want stale default cleared", got)
		}
	})
}

func TestWithOutputEnums(t *testing.T) {
	t.Parallel()
	g := genkittest.MustInit(t)
	sm := genkittest.DefineScriptModel(t, g, "test/enum",
		genkittest.Turn{Text: "green"},
		genkittest.Turn{Text: "blue"},
	)

	type color string
	for i, opt := range []genkit.GenerateOption{
		genkit.WithOutputEnums("red", "green", "blue"),
		genkit.WithOutputEnums(color("red"), color("blue")),
	} {
		resp, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithPrompt("pick a color"),
			opt,
		)
		if err != nil {
			t.Fatalf("case %d Generate: %v", i, err)
		}
		req := sm.Requests()[i]
		if req.Output == nil || req.Output.Format != genkit.OutputFormatEnum {
			t.Fatalf("case %d Output = %+v, want enum format", i, req.Output)
		}
		if resp.Text() == "" {
			t.Errorf("case %d returned empty text", i)
		}
	}
}

type withInputTypeQuery struct {
	City string `json:"city"`
}

// TestWithInputTypeAppliesToTools pins that WithInputType satisfies both
// ToolOption and PromptOption at compile time and shapes a tool's schema.
func TestWithInputTypeAppliesToTools(t *testing.T) {
	t.Parallel()
	var _ genkit.ToolOption = genkit.WithInputType(withInputTypeQuery{})
	var _ genkit.PromptOption = genkit.WithInputType(withInputTypeQuery{})

	tl := genkit.NewTool("withInputTypeTool", "takes a typed input",
		func(ctx context.Context, in any) (string, error) { return "ok", nil },
		genkit.WithInputType(withInputTypeQuery{}))

	props, ok := tl.Definition().InputSchema["properties"].(map[string]any)
	if !ok || props["city"] == nil {
		t.Errorf("InputSchema = %v, want the schema derived from withInputTypeQuery", tl.Definition().InputSchema)
	}
}
