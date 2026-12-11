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
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/genkittest"
	"genkit.dev/genkit/v2/tool"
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

	t.Run("resume parts accumulate across WithResume calls and split by kind", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)

		type gateIn struct {
			ID string `json:"id"`
		}
		type approval struct {
			OK bool `json:"ok"`
		}
		gate := genkit.DefineResumableTool[gateIn, string, approval](g, "gate", "asks before acting",
			func(ctx context.Context, in gateIn, approved *approval) (string, error) {
				if approved == nil {
					return "", tool.Interrupt(ctx, map[string]any{"id": in.ID})
				}
				return "restarted:" + in.ID, nil
			},
		)

		var resumed *genkit.ModelRequest
		sm := genkittest.DefineScriptModel(t, g, "test/resume-accum",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "gate", Input: map[string]any{"id": "a"}, Ref: "a"}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "gate", Input: map[string]any{"id": "b"}, Ref: "b"}),
				},
			}},
			genkittest.Turn{Fn: func(_ context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				resumed = req
				return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("done")}, nil
			}},
		)

		first, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model), genkit.WithTools(gate), genkit.WithPrompt("go"))
		if err != nil {
			t.Fatalf("Generate (initial): %v", err)
		}
		calls := map[string]*genkit.InterruptedCall[gateIn, string, approval]{}
		for _, p := range first.Interrupts() {
			call, ok := gate.Interrupted(p)
			if !ok {
				t.Fatalf("gate.Interrupted did not claim %+v", p)
			}
			calls[p.ToolRequest.Ref] = call
		}
		if len(calls) != 2 {
			t.Fatalf("interrupted refs = %v, want a and b", calls)
		}

		if _, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model), genkit.WithTools(gate),
			genkit.WithMessages(first.History()...),
			genkit.WithResume(calls["a"].Respond("answered:a")),
			genkit.WithResume(calls["b"].Restart(approval{OK: true})),
		); err != nil {
			t.Fatalf("Generate (resume): %v", err)
		}

		got := map[string]string{}
		for _, p := range resumed.Messages[len(resumed.Messages)-1].Content {
			if p.IsToolResponse() {
				got[p.ToolResponse.Ref] = fmt.Sprint(p.ToolResponse.Output)
			}
		}
		if diff := cmp.Diff(map[string]string{"a": "answered:a", "b": "restarted:b"}, got); diff != "" {
			t.Errorf("tool responses mismatch (-want +got):\n%s", diff)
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

	t.Run("max turns and return tool requests take last value", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		var runs atomic.Int64
		tl := genkit.DefineTool(g, "step", "counts runs",
			func(context.Context, struct{}) (string, error) {
				runs.Add(1)
				return "ok", nil
			},
		)
		toolTurn := genkittest.Turn{Message: &genkit.Message{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "step", Input: map[string]any{}})},
		}}
		sm := genkittest.DefineScriptModel(t, g, "test/turns", toolTurn, toolTurn, genkittest.Turn{Text: "done"})

		// Two tool turns exceed a limit of 1, so only the last WithMaxTurns lets
		// the run finish; WithReturnToolRequests(false) last means tools run.
		resp, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithTools(tl),
			genkit.WithPrompt("go"),
			genkit.WithMaxTurns(1), genkit.WithMaxTurns(5),
			genkit.WithReturnToolRequests(true), genkit.WithReturnToolRequests(false),
		)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if resp.Text() != "done" || runs.Load() != 2 || sm.Calls() != 3 {
			t.Errorf("text=%q tool runs=%d model calls=%d, want done, 2, 3", resp.Text(), runs.Load(), sm.Calls())
		}
	})

	t.Run("WithFailOnToolError uses last value", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		tl := genkit.DefineTool(g, "fail", "always fails", func(context.Context, struct{}) (string, error) {
			return "", errors.New("boom")
		})
		toolTurn := genkittest.Turn{Message: &genkit.Message{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "fail", Input: map[string]any{}})},
		}}
		sm := genkittest.DefineScriptModel(t, g, "test/fail-opt", toolTurn, genkittest.Turn{Text: "recovered"})

		resp, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithTools(tl),
			genkit.WithPrompt("go"),
			genkit.WithFailOnToolError(true), genkit.WithFailOnToolError(false),
		)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if resp.Text() != "recovered" {
			t.Errorf("text=%q, want recovered", resp.Text())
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

// TestPromptOptions pins the prompt-only options and the execute options a
// prompt call layers over its definition.
func TestPromptOptions(t *testing.T) {
	t.Parallel()

	t.Run("description and metadata reach the action descriptor", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		p := genkit.DefinePrompt[map[string]any](g, "described",
			genkit.WithDescription("test description"),
			genkit.WithMetadata(map[string]any{"key": "value"}),
			genkit.WithPrompt("hi"),
		)
		desc := p.Desc()
		if desc.Description != "test description" {
			t.Errorf("Description = %q, want %q", desc.Description, "test description")
		}
		if !strings.Contains(fmt.Sprint(desc.Metadata), "key:value") {
			t.Errorf("Metadata = %v, want it to carry key=value", desc.Metadata)
		}
	})

	t.Run("execute options override the definition", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		defined := genkittest.DefineScriptModel(t, g, "test/defined", genkittest.Turn{Text: "from-defined"})
		override := genkittest.DefineScriptModel(t, g, "test/override",
			genkittest.Turn{Text: "from-override", Chunks: []string{"chunk"}})
		tl := genkit.NewTool("noop", "does nothing", func(context.Context, struct{}) (string, error) { return "", nil })

		p := genkit.DefinePrompt[map[string]any](g, "overridable",
			genkit.WithModel(defined.Model),
			genkit.WithConfig(&testGenConfig{Temperature: 0.1}),
			genkit.WithPrompt("hi"),
		)
		var chunks int
		_, resp, err := p.Execute(t.Context(), map[string]any{},
			genkit.WithModel(override.Model),
			genkit.WithConfig(&testGenConfig{Temperature: 0.7}),
			genkit.WithTools(tl),
			genkit.WithToolChoice(genkit.ToolChoiceNone),
			genkit.WithDocs(genkit.DocumentFromText("doc", nil)),
			genkit.WithStreaming(func(context.Context, *genkit.ModelResponseChunk) error {
				chunks++
				return nil
			}),
		)
		if err != nil {
			t.Fatalf("Execute: %v", err)
		}
		if resp.Text() != "from-override" || defined.Calls() != 0 || chunks != 1 {
			t.Fatalf("text=%q defined calls=%d chunks=%d, want from-override, 0, 1", resp.Text(), defined.Calls(), chunks)
		}
		req := override.Requests()[0]
		if cfg, ok := req.Config.(*testGenConfig); !ok || cfg.Temperature != 0.7 {
			t.Errorf("Config = %#v, want Temperature 0.7", req.Config)
		}
		if len(req.Tools) != 1 || req.Tools[0].Name != "noop" || req.ToolChoice != genkit.ToolChoiceNone {
			t.Errorf("tools=%v choice=%q, want [noop] none", req.Tools, req.ToolChoice)
		}
		if len(req.Docs) != 1 {
			t.Errorf("len(Docs) = %d, want 1", len(req.Docs))
		}
	})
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

func TestOptionNormalization(t *testing.T) {
	t.Parallel()

	t.Run("WithMaxTurns and WithMaxToolConcurrency allow zero reset and reject negative", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		sm := genkittest.DefineScriptModel(t, g, "test/int-opts", genkittest.Turn{Text: "ok"})

		if _, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithPrompt("go"),
			genkit.WithMaxTurns(5),
			genkit.WithMaxTurns(-1),
		); err == nil {
			t.Error("expected error when last WithMaxTurns is negative")
		}

		if _, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithPrompt("go"),
			genkit.WithMaxToolConcurrency(2),
			genkit.WithMaxToolConcurrency(-1),
		); err == nil {
			t.Error("expected error when last WithMaxToolConcurrency is negative")
		}

		// Resetting to 0 succeeds (default maxTurns=50 / unbounded concurrency).
		if _, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithPrompt("go"),
			genkit.WithMaxTurns(1),
			genkit.WithMaxTurns(0),
			genkit.WithMaxToolConcurrency(1),
			genkit.WithMaxToolConcurrency(0),
		); err != nil {
			t.Fatalf("Generate with 0 reset failed: %v", err)
		}
	})

	t.Run("WithResources matches last-wins within a call and across prompt execute", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		sm := genkittest.DefineScriptModel(t, g, "test/res-last",
			genkittest.Turn{Text: "ok"},
			genkittest.Turn{Text: "ok"},
		)
		resFirst := genkit.NewResource("first", "doc://x", func(context.Context, *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart("from-first")}}, nil
		})
		resSecond := genkit.NewResource("second", "doc://x", func(context.Context, *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart("from-second")}}, nil
		})

		if _, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithPromptParts(genkit.NewResourcePart("doc://x")),
			genkit.WithResources(resFirst),
			genkit.WithResources(resSecond),
		); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if got := sm.Requests()[0].Messages[0].Text(); got != "from-second" {
			t.Errorf("Generate resource text = %q, want from-second", got)
		}

		p := genkit.DefinePrompt[any](g, "resPrompt",
			genkit.WithModel(sm.Model),
			genkit.WithPromptParts(genkit.NewResourcePart("doc://x")),
			genkit.WithResources(resFirst),
		)
		if _, _, err := p.Execute(t.Context(), nil, genkit.WithResources(resSecond)); err != nil {
			t.Fatalf("Execute: %v", err)
		}
		if got := sm.Requests()[1].Messages[0].Text(); got != "from-second" {
			t.Errorf("Execute resource text = %q, want from-second", got)
		}
	})

	t.Run("WithTools deduplicates identical tools while preserving order", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)
		sm := genkittest.DefineScriptModel(t, g, "test/tool-dedupe", genkittest.Turn{Text: "ok"})
		t1 := genkit.DefineTool(g, "t1", "first", func(context.Context, struct{}) (string, error) { return "1", nil })
		t2 := genkit.NewTool("t2", "second", func(context.Context, struct{}) (string, error) { return "2", nil })

		if _, err := genkit.Generate(t.Context(), g,
			genkit.WithModel(sm.Model),
			genkit.WithPrompt("go"),
			genkit.WithTools(t1, t2),
			genkit.WithTools(genkit.ToolName("t1"), t2),
		); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		var names []string
		for _, td := range sm.Requests()[0].Tools {
			names = append(names, td.Name)
		}
		if diff := cmp.Diff([]string{"t1", "t2"}, names); diff != "" {
			t.Errorf("tool names mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("variadic options and option lists skip nil and typed nil", func(t *testing.T) {
		t.Parallel()
		var nilPlugin *nilTestPlugin
		var nilHooks *genkit.Hooks
		var nilTool *genkit.Tool[struct{}, string]
		var nilRes *genkit.Resource
		var initOpt genkit.InitOption
		var genOpt genkit.GenerateOption
		var promptOpt genkit.PromptOption
		var execOpt genkit.PromptExecuteOption
		var toolOpt genkit.ToolOption
		var resOpt genkit.ResourceOption

		g, err := genkit.Init(t.Context(),
			initOpt,
			genkit.WithPlugins(nil, nilPlugin),
			genkit.WithDefaultUse(nil, nilHooks, genkit.MiddlewareFunc(nil)),
		)
		if err != nil {
			t.Fatalf("Init with nil options/items: %v", err)
		}
		t.Cleanup(func() { _ = g.Close() })

		sm := genkittest.DefineScriptModel(t, g, "test/nil-skip",
			genkittest.Turn{Text: "ok"},
			genkittest.Turn{Text: "ok"},
		)
		realTool := genkit.NewTool("real", "real tool", func(context.Context, struct{}) (string, error) {
			return "ok", nil
		}, toolOpt)
		realRes := genkit.NewResource("res", "doc://a", func(context.Context, *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart("from-res")}}, nil
		}, resOpt)

		var mwRan bool
		realMW := genkit.Hooks{
			WrapGenerate: func(ctx context.Context, p *genkit.GenerateParams, next genkit.GenerateNext) (*genkit.ModelResponse, error) {
				mwRan = true
				return next(ctx, p)
			},
		}

		if _, err := genkit.Generate(t.Context(), g,
			genOpt,
			genkit.WithModel(sm.Model),
			genkit.WithSystemParts(nil, genkit.NewTextPart("sys"), nil),
			genkit.WithMessages(nil, genkit.NewUserTextMessage("hist"), nil),
			genkit.WithPromptParts(nil, genkit.NewTextPart("ask "), genkit.NewResourcePart("doc://a"), nil),
			genkit.WithDocs(nil, genkit.DocumentFromText("doc1", nil), nil),
			genkit.WithTools(nil, nilTool, realTool),
			genkit.WithResources(nil, nilRes, realRes),
			genkit.WithUse(nil, nilHooks, genkit.MiddlewareFunc(nil), realMW),
		); err != nil {
			t.Fatalf("Generate with nil options/items: %v", err)
		}
		if !mwRan {
			t.Error("expected real middleware to run")
		}
		req := sm.Requests()[0]
		if len(req.Messages) != 3 {
			t.Fatalf("Messages len = %d, want 3", len(req.Messages))
		}
		if got := req.Messages[0].Text(); got != "sys" {
			t.Errorf("system = %q, want sys", got)
		}
		if got := req.Messages[1].Text(); got != "hist" {
			t.Errorf("history = %q, want hist", got)
		}
		if got := req.Messages[2].Text(); !strings.HasPrefix(got, "ask from-res") {
			t.Errorf("prompt = %q, want prefix %q", got, "ask from-res")
		}
		if len(req.Docs) != 1 || req.Docs[0].Content[0].Text != "doc1" {
			t.Errorf("Docs = %+v, want [doc1]", req.Docs)
		}
		if len(req.Tools) != 1 || req.Tools[0].Name != "real" {
			t.Errorf("Tools = %+v, want [real]", req.Tools)
		}

		p := genkit.DefinePrompt[any](g, "nilSkipPrompt",
			promptOpt,
			genkit.WithModel(sm.Model),
			genkit.WithPrompt("hi"),
			genkit.WithTools(nil, nilTool, realTool),
			genkit.WithResources(nil, nilRes, realRes),
			genkit.WithUse(nil, nilHooks),
		)
		if _, _, err := p.Execute(t.Context(), nil,
			execOpt,
			genkit.WithTools(nil, nilTool),
			genkit.WithResources(nil, nilRes),
			genkit.WithDocs(nil),
			genkit.WithMessages(nil),
			genkit.WithUse(nil, nilHooks),
		); err != nil {
			t.Fatalf("Prompt.Execute with nil options/items: %v", err)
		}
	})
}

type nilTestPlugin struct{}

func (*nilTestPlugin) Name() string                               { return "nil-test" }
func (*nilTestPlugin) Init(context.Context) ([]action.Any, error) { return nil, nil }
