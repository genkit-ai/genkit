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

// Tests for tool.go, the resumable tool surface included, that drive tools
// the way callers do, through the ai/tool runtime verbs. They live in package
// ai_test rather than in tool_test.go because ai/tool imports ai: an internal
// test file importing it would close an import cycle, so the external test
// package is the escape hatch.
package genkit_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tool"
	"github.com/google/go-cmp/cmp"
)

// newToolTestRegistry returns a registry with the formats and generate action
// configured, ready for genkit.Generate / genkit.GenerateStream.

// untypedModelFunc is a test model function that reads its config from the
// request rather than taking it as a parameter.
type untypedModelFunc = func(context.Context, *genkit.ModelRequest, genkit.ModelStreamCallback) (*genkit.ModelResponse, error)

// withAnyConfig adapts fn to an [genkit.ModelFunc] that accepts any config.
func withAnyConfig(fn untypedModelFunc) genkit.ModelFunc[any] {
	return func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return fn(ctx, req, cb)
	}
}

func newToolTestRegistry(t *testing.T) *genkit.Genkit {
	t.Helper()
	return genkit.MustInit(context.Background())
}

// defineTestModel builds and registers a model, the two steps
// genkit.DefineModel fuses for an application.
func defineTestModel(reg *genkit.Genkit, name string, opts *genkit.ModelOptions, fn untypedModelFunc) *genkit.Model {
	m := genkit.NewModel(name, opts, withAnyConfig(fn))
	reg.RegisterActions(m)
	return m
}

// defineTestTool builds and registers a tool, the two steps
// genkit.DefineTool fuses for an application.
func defineTestTool[In, Out any](reg *genkit.Genkit, name, description string, fn genkit.ToolFunc[In, Out]) *genkit.Tool[In, Out] {
	tl := genkit.NewTool(name, description, fn)
	reg.RegisterActions(tl)
	return tl
}

// defineTestResumableTool builds and registers a resumable tool, the
// two steps genkit.DefineResumableTool fuses for an application.
func defineTestResumableTool[In, Out, Res any](reg *genkit.Genkit, name, description string, fn genkit.ResumableToolFunc[In, Out, Res], opts ...genkit.ToolOption) *genkit.ResumableTool[In, Out, Res] {
	tl := genkit.NewResumableTool(name, description, fn, opts...)
	reg.RegisterActions(tl)
	return tl
}

// defineToolThenFinishModel defines "test/model": on the first turn it returns
// reqs (typically tool requests), and once a tool response is in history it
// returns the final text "done". This drives a single tool round per Generate.
func defineToolThenFinishModel(reg *genkit.Genkit, reqs ...*genkit.Part) {
	defineTestModel(reg, "test/model",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			for _, m := range req.Messages {
				if m.Role == genkit.RoleTool {
					return &genkit.ModelResponse{
						Request:      req,
						Message:      genkit.NewModelTextMessage("done"),
						FinishReason: genkit.FinishReasonStop,
					}, nil
				}
			}
			return &genkit.ModelResponse{
				Request:      req,
				Message:      &genkit.Message{Role: genkit.RoleModel, Content: reqs},
				FinishReason: genkit.FinishReasonStop,
			}, nil
		})
}

type weatherIn struct {
	City string `json:"city"`
}

// TestTool_AttachParts verifies AttachParts folds extra content into the tool's
// multipart response without changing the function signature.
func TestTool_AttachParts(t *testing.T) {
	reg := newToolTestRegistry(t)
	shot := defineTestTool(reg, "screenshot", "takes a screenshot",
		func(ctx context.Context, _ struct{}) (string, error) {
			// A nil part is ignored, so a failed constructor result can be
			// passed without a check.
			tool.AttachParts(ctx, nil, genkit.NewMediaPart("image/png", "pngbytes"))
			return "captured", nil
		})

	resp, err := shot.RunRaw(context.Background(), struct{}{})
	if err != nil {
		t.Fatalf("RunRaw: %v", err)
	}
	if resp.Output != "captured" {
		t.Errorf("output = %v, want %q", resp.Output, "captured")
	}
	if len(resp.Content) != 1 || !resp.Content[0].IsMedia() {
		t.Fatalf("expected one attached media part, got %+v", resp.Content)
	}
}

// TestTool_AttachMetadata verifies AttachMetadata lands on the tool's
// response: repeated calls merge, a later key wins, and the attached map is
// copied, so a change after the call does not reach the response.
func TestTool_AttachMetadata(t *testing.T) {
	stamp := genkit.NewTool("stamp", "stamps its response",
		func(ctx context.Context, _ struct{}) (string, error) {
			md := map[string]any{"skill": "first", "kept": true}
			tool.AttachMetadata(ctx, md)
			md["kept"] = false
			tool.AttachMetadata(ctx, map[string]any{"skill": "second"})
			return "ok", nil
		})

	resp, err := stamp.RunRaw(context.Background(), struct{}{})
	if err != nil {
		t.Fatalf("RunRaw: %v", err)
	}
	if resp.Output != "ok" || resp.Metadata["skill"] != "second" || resp.Metadata["kept"] != true {
		t.Errorf("response = %+v, want output ok and metadata {skill: second, kept: true}", resp)
	}
}

// progressChunk is the chunk a test tool streams: one line of text, marked
// as the tool's.
func progressChunk(text string) *genkit.ModelResponseChunk {
	return &genkit.ModelResponseChunk{Role: genkit.RoleTool, Content: []*genkit.Part{genkit.NewTextPart(text)}}
}

// toolTexts returns the text of every tool-role chunk on the stream of a
// generation with opts, failing the test on a stream error.
func toolTexts(t *testing.T, reg *genkit.Genkit, opts ...genkit.GenerateOption) []string {
	t.Helper()
	var texts []string
	for val, err := range reg.GenerateStream(context.Background(), opts...) {
		if err != nil {
			t.Fatalf("GenerateStream: %v", err)
		}
		if val.Done || val.Chunk.Role != genkit.RoleTool {
			continue
		}
		for _, p := range val.Chunk.Content {
			if p.IsText() {
				texts = append(texts, p.Text)
			}
		}
	}
	return texts
}

// TestTool_SendChunkNoOpWithoutStreaming confirms SendChunk is a safe no-op
// when no streaming callback is wired (here, a direct RunRaw).
func TestTool_SendChunkNoOpWithoutStreaming(t *testing.T) {
	reg := newToolTestRegistry(t)
	tl := defineTestTool(reg, "noop", "streams when it can",
		func(ctx context.Context, _ struct{}) (string, error) {
			if err := tool.SendChunk(ctx, progressChunk("halfway")); err != nil {
				return "", err
			}
			return "ok", nil
		})

	out, err := tl.RunRaw(context.Background(), struct{}{})
	if err != nil {
		t.Fatalf("RunRaw: %v", err)
	}
	if out.Output != "ok" {
		t.Errorf("output = %v, want %q", out.Output, "ok")
	}
}

type transferIn struct {
	Amount float64 `json:"amount"`
}
type transferInterrupt struct {
	Reason string  `json:"reason"`
	Amount float64 `json:"amount"`
}
type confirmation struct {
	Approved bool `json:"approved"`
}

// approve builds the restart part that re-executes the interrupted call to
// tl with {"approved": true} as its resume data.
func approve[In, Out any](t *testing.T, tl *genkit.Tool[In, Out], interrupt *genkit.Part) *genkit.Part {
	t.Helper()
	call, ok := tl.Interrupted(interrupt)
	if !ok {
		t.Fatalf("Interrupted: the part is not an interrupt of %q", tl.Name())
	}
	return call.Restart(map[string]any{"approved": true})
}

// singleInterrupt returns the one interrupt part of resp.
func singleInterrupt(t *testing.T, resp *genkit.ModelResponse) *genkit.Part {
	t.Helper()
	interrupts := resp.Interrupts()
	if len(interrupts) != 1 {
		t.Fatalf("expected 1 interrupt, got %d (finish=%s)", len(interrupts), resp.FinishReason)
	}
	return interrupts[0]
}

// TestTool_InterruptAndResumeData covers the verbs from a tool with no resume
// type: it interrupts with tool.Interrupt and, when restarted, reads the typed
// answer with tool.ResumeDataAs off its context.
func TestTool_InterruptAndResumeData(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{
		Name: "gate", Input: map[string]any{"amount": 200},
	}))

	var (
		gotResume confirmation
		gotOK     bool
	)
	gate := defineTestTool(reg, "gate", "interrupts once, then reads its resume data",
		func(ctx context.Context, in transferIn) (string, error) {
			res, ok := tool.ResumeDataAs[confirmation](ctx)
			if !ok {
				return "", tool.Interrupt(ctx, transferInterrupt{Reason: "confirm", Amount: in.Amount})
			}
			gotResume, gotOK = res, ok
			return "ok", nil
		})

	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithPrompt("go"), genkit.WithTools(gate))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	interrupt := singleInterrupt(t, resp)
	meta, ok := interrupt.InterruptAs[transferInterrupt]()
	if !ok || meta.Reason != "confirm" || meta.Amount != 200 {
		t.Fatalf("InterruptAs = %+v, %v; want the typed interrupt data", meta, ok)
	}
	resp, err = reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithMessages(resp.History()...),
		genkit.WithTools(gate), genkit.WithResume(approve(t, gate, interrupt)))
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	if got := resp.Text(); got != "done" {
		t.Errorf("final text = %q, want %q", got, "done")
	}
	if !gotOK || !gotResume.Approved {
		t.Errorf("ResumeDataAs = %+v, %v; want {true}, true", gotResume, gotOK)
	}
}

// TestInterruptAs_DecodesIntoAnyMatchingType pins that the interrupt data a
// tool sent as a struct reads back into any type with the same JSON shape:
// the loop records the data as the JSON object it serializes to, so a handler
// in another package with its own view of the payload decodes it.
func TestInterruptAs_DecodesIntoAnyMatchingType(t *testing.T) {
	type transferInterruptView struct {
		Reason string  `json:"reason"`
		Amount float64 `json:"amount"`
	}
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{
		Name: "transfer", Input: map[string]any{"amount": 200},
	}))
	transfer := defineTestTool(reg, "transfer", "transfers money",
		func(ctx context.Context, in transferIn) (string, error) {
			return "", tool.Interrupt(ctx, transferInterrupt{Reason: "large_amount", Amount: in.Amount})
		})
	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithPrompt("go"), genkit.WithTools(transfer))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	interrupt := singleInterrupt(t, resp)

	if _, ok := interrupt.ToolRequest.Interrupt.Data.(map[string]any); !ok {
		t.Errorf("Interrupt.Data = %T, want the JSON object the tool's struct serializes to", interrupt.ToolRequest.Interrupt.Data)
	}
	view, ok := interrupt.InterruptAs[transferInterruptView]()
	if !ok || view.Reason != "large_amount" || view.Amount != 200 {
		t.Errorf("InterruptAs[view] = (%+v, %v), want the payload decoded", view, ok)
	}
	same, ok := interrupt.InterruptAs[transferInterrupt]()
	if !ok || same.Reason != "large_amount" {
		t.Errorf("InterruptAs[same type] = (%+v, %v), want the payload decoded", same, ok)
	}
}

// TestInterrupt_NonObjectData_ReturnsClearError pins that interrupting with a
// scalar fails the call with a clear error when the loop records the
// interrupt, for both kinds of tool.
func TestInterrupt_NonObjectData_ReturnsClearError(t *testing.T) {
	for _, tc := range []struct {
		name   string
		define func(reg *genkit.Genkit) genkit.AnyTool
	}{
		{"resumable", func(reg *genkit.Genkit) genkit.AnyTool {
			return defineTestResumableTool(reg, "bad", "interrupts with a scalar",
				func(ctx context.Context, _ struct{}, _ *struct{}) (string, error) {
					return "", tool.Interrupt(ctx, "not an object")
				})
		}},
		{"plain", func(reg *genkit.Genkit) genkit.AnyTool {
			return defineTestTool(reg, "bad", "interrupts with a scalar",
				func(ctx context.Context, _ struct{}) (string, error) {
					return "", tool.Interrupt(ctx, "not an object")
				})
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newToolTestRegistry(t)
			tl := tc.define(reg)
			defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "bad", Input: map[string]any{}}))

			_, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
				genkit.WithPrompt("go"),
				genkit.WithTools(tl))
			if err == nil {
				t.Fatal("expected an error interrupting with non-object data")
			}
			if !strings.Contains(err.Error(), "JSON object") {
				t.Errorf("error = %q, want it to mention the JSON object constraint", err)
			}
		})
	}
}

// TestSendChunk_StreamsFromATool asserts a tool's SendChunk calls arrive on
// the stream as the chunks the tool built.
func TestSendChunk_StreamsFromATool(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "progressTool", Input: map[string]any{}}))
	defineTestTool(reg, "progressTool", "streams progress",
		func(ctx context.Context, _ struct{}) (string, error) {
			if err := tool.SendChunk(ctx, progressChunk("halfway")); err != nil {
				return "", err
			}
			return "complete", nil
		})

	got := toolTexts(t, reg,
		genkit.WithModelName("test/model"),
		genkit.WithPrompt("go"),
		genkit.WithTools(genkit.ToolName("progressTool")))
	if diff := cmp.Diff([]string{"halfway"}, got); diff != "" {
		t.Errorf("tool chunks mismatch (-want +got):\n%s", diff)
	}
}

// TestSendChunk_ReturnsCallbackError verifies SendChunk returns errors from the
// streaming callback and lets the tool choose whether to continue.
func TestSendChunk_ReturnsCallbackError(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "progressTool", Input: map[string]any{}}))

	streamErr := errors.New("sink broken")
	var gotErr error
	defineTestTool(reg, "progressTool", "streams progress",
		func(ctx context.Context, _ struct{}) (string, error) {
			gotErr = tool.SendChunk(ctx, progressChunk("halfway"))
			return "complete", nil
		})

	resp, err := reg.Generate(context.Background(),
		genkit.WithModelName("test/model"),
		genkit.WithPrompt("go"),
		genkit.WithTools(genkit.ToolName("progressTool")),
		genkit.WithStreaming(func(ctx context.Context, chunk *genkit.ModelResponseChunk) error {
			if chunk.Role == genkit.RoleTool && len(chunk.ToolResponses()) == 0 {
				return streamErr
			}
			return nil
		}))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if !errors.Is(gotErr, streamErr) {
		t.Errorf("SendChunk error = %v, want %v", gotErr, streamErr)
	}
	if resp.Text() != "done" {
		t.Errorf("Text() = %q, want %q", resp.Text(), "done")
	}
}

// TestSendChunk_StopsLoopOnStreamBreak verifies that breaking out of
// GenerateStream causes SendChunk to return an error, and returning that error
// stops the tool loop without another model turn.
func TestSendChunk_StopsLoopOnStreamBreak(t *testing.T) {
	reg := newToolTestRegistry(t)
	modelCalls := 0
	defineTestModel(reg, "test/model",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			modelCalls++
			if modelCalls > 1 {
				return &genkit.ModelResponse{
					Request:      req,
					Message:      genkit.NewModelTextMessage("unexpected second turn"),
					FinishReason: genkit.FinishReasonStop,
				}, nil
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "progressTool", Input: map[string]any{}}),
					},
				},
				FinishReason: genkit.FinishReasonStop,
			}, nil
		})

	sent := 0
	defineTestTool(reg, "progressTool", "streams progress",
		func(ctx context.Context, _ struct{}) (string, error) {
			for i := range 10 {
				sent++
				if err := tool.SendChunk(ctx, progressChunk(fmt.Sprint(i))); err != nil {
					return "", err
				}
			}
			return "complete", nil
		})

	var got []string
	for val, err := range reg.GenerateStream(context.Background(),
		genkit.WithModelName("test/model"),
		genkit.WithPrompt("go"),
		genkit.WithTools(genkit.ToolName("progressTool"))) {
		if err != nil {
			t.Fatalf("GenerateStream: %v", err)
		}
		if !val.Done && val.Chunk.Role == genkit.RoleTool {
			got = append(got, val.Chunk.Text())
			break
		}
	}

	if diff := cmp.Diff([]string{"0"}, got); diff != "" {
		t.Errorf("received chunks mismatch (-want +got):\n%s", diff)
	}
	if sent != 1 {
		t.Errorf("tool attempted %d SendChunk calls, want 1", sent)
	}
	if modelCalls != 1 {
		t.Errorf("model called %d times, want 1 (loop must stop on stream break)", modelCalls)
	}
}

// TestSendChunk_StreamsFromARestartedTool pins that a restarted tool streams
// as a tool of a model turn does: its SendChunk calls arrive on the resumed
// generation's stream.
func TestSendChunk_StreamsFromARestartedTool(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "progressTool", Ref: "r1", Input: map[string]any{}}))
	progress := defineTestTool(reg, "progressTool", "streams progress after approval",
		func(ctx context.Context, _ struct{}) (string, error) {
			if _, ok := tool.ResumeDataAs[confirmation](ctx); !ok {
				return "", tool.Interrupt(ctx, nil)
			}
			if err := tool.SendChunk(ctx, progressChunk("halfway")); err != nil {
				return "", err
			}
			return "complete", nil
		})

	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithPrompt("go"), genkit.WithTools(progress))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	got := toolTexts(t, reg,
		genkit.WithModelName("test/model"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(progress),
		genkit.WithResume(approve(t, progress, singleInterrupt(t, resp))))
	if diff := cmp.Diff([]string{"halfway"}, got); diff != "" {
		t.Errorf("tool chunks on the resumed stream mismatch (-want +got):\n%s", diff)
	}
}

// TestConcurrentStreamingTools_NoDataRace is the regression for the streaming
// race: when a model emits multiple tool calls in one turn and more than one
// streams via SendChunk, the per-tool senders run on concurrent goroutines.
// They must be serialized so they don't race on the shared stream callback.
// Run under `go test -race` to detect a regression.
func TestConcurrentStreamingTools_NoDataRace(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg,
		genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "toolA", Input: map[string]any{}}),
		genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "toolB", Input: map[string]any{}}))

	// A rendezvous so both tools enter their SendChunk loops at the same
	// time, maximizing the chance of overlapping callback invocations.
	var ready sync.WaitGroup
	ready.Add(2)
	start := make(chan struct{})
	go func() { ready.Wait(); close(start) }()

	streamer := func(ctx context.Context, _ struct{}) (string, error) {
		ready.Done()
		<-start
		for i := 0; i < 200; i++ {
			if err := tool.SendChunk(ctx, progressChunk(fmt.Sprint(i))); err != nil {
				return "", err
			}
		}
		return "ok", nil
	}
	defineTestTool(reg, "toolA", "streams", streamer)
	defineTestTool(reg, "toolB", "streams", streamer)

	for _, err := range reg.GenerateStream(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("go"),
		genkit.WithTools(genkit.ToolName("toolA"), genkit.ToolName("toolB"))) {
		if err != nil {
			t.Fatalf("GenerateStream: %v", err)
		}
	}
}

// TestAttachParts_FromWrapToolHook pins that the part sink spans the whole
// tool call: a WrapTool hook attaches parts before and after running the
// tool, and they land on the tool response next to the tool's own, in call
// order, instead of vanishing because the sink was installed inside the call.
func TestAttachParts_FromWrapToolHook(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "shot", Input: map[string]any{}}))
	shot := defineTestTool(reg, "shot", "takes a screenshot",
		func(ctx context.Context, _ struct{}) (string, error) {
			tool.AttachParts(ctx, genkit.NewTextPart("tool"))
			return "captured", nil
		})
	attach := genkit.MiddlewareFunc(func(ctx context.Context) (*genkit.Hooks, error) {
		return &genkit.Hooks{
			WrapTool: func(ctx context.Context, p *genkit.ToolParams, next genkit.ToolNext) (*genkit.ToolResult, error) {
				tool.AttachParts(ctx, genkit.NewTextPart("before"))
				resp, err := next(ctx, p)
				tool.AttachParts(ctx, genkit.NewTextPart("after"))
				return resp, err
			},
		}, nil
	})

	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("go"),
		genkit.WithTools(shot),
		genkit.WithUse(attach))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	var got []string
	for _, m := range resp.History() {
		if m.Role != genkit.RoleTool {
			continue
		}
		for _, p := range m.Content[0].ToolResponse.Content {
			got = append(got, p.Text)
		}
	}
	if diff := cmp.Diff([]string{"before", "tool", "after"}, got); diff != "" {
		t.Errorf("attached parts mismatch (-want +got):\n%s", diff)
	}
}

// restartThen defines "outer", a tool that interrupts on its first call and,
// once restarted, runs then, and generates until outer is restarted with an
// approval. It returns outer's output.
func restartThen(t *testing.T, reg *genkit.Genkit, then func(ctx context.Context) (string, error)) string {
	t.Helper()
	outer := defineTestTool(reg, "outer", "outer",
		func(ctx context.Context, _ struct{}) (string, error) {
			if _, ok := tool.ResumeDataAs[confirmation](ctx); !ok {
				return "", tool.Interrupt(ctx, nil)
			}
			return then(ctx)
		})
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "outer", Input: map[string]any{}}))
	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithPrompt("go"), genkit.WithTools(outer))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	resp, err = reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithMessages(resp.History()...),
		genkit.WithTools(outer), genkit.WithResume(approve(t, outer, singleInterrupt(t, resp))))
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	for _, m := range resp.History() {
		for _, p := range m.Content {
			if p.IsToolResponse() && p.ToolResponse.Name == "outer" {
				out, _ := p.ToolResponse.Output.(string)
				return out
			}
		}
	}
	t.Fatal("no response from outer in history")
	return ""
}

// TestToolCall_NestedGenerateAnswersNoRestart pins that a Generate a restarted
// tool runs is a fresh generation: its model and its tools see no resume, so
// a tool that asks for approval asks rather than taking the enclosing call's
// answer as its own.
func TestToolCall_NestedGenerateAnswersNoRestart(t *testing.T) {
	reg := newToolTestRegistry(t)
	innerResumed, modelResumed := false, false
	inner := defineTestTool(reg, "inner", "inner",
		func(ctx context.Context, _ struct{}) (string, error) {
			if _, ok := tool.ResumeDataAs[map[string]any](ctx); ok {
				innerResumed = true
				return "ran", nil
			}
			return "", tool.Interrupt(ctx, nil)
		})
	defineTestModel(reg, "test/inner",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if _, ok := tool.ResumeDataAs[map[string]any](ctx); ok {
				modelResumed = true
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "inner", Input: map[string]any{}}),
				}},
			}, nil
		})

	out := restartThen(t, reg, func(ctx context.Context) (string, error) {
		resp, err := reg.Generate(ctx, genkit.WithModelName("test/inner"), genkit.WithPrompt("go"), genkit.WithTools(inner))
		if err != nil {
			return "", err
		}
		return string(resp.FinishReason), nil
	})
	if innerResumed {
		t.Error("the nested tool took the enclosing restart's answer as its own")
	}
	if modelResumed {
		t.Error("the nested model saw the enclosing restart's answer")
	}
	if out != string(genkit.FinishReasonInterrupted) {
		t.Errorf("nested generation finished %q, want %q", out, genkit.FinishReasonInterrupted)
	}
}

// TestToolCall_DirectRunIsItsOwnCall pins that a tool a restarted tool runs
// directly is a call of its own: the parts it attaches land on its own
// response rather than the enclosing call's, and it sees no resume.
func TestToolCall_DirectRunIsItsOwnCall(t *testing.T) {
	reg := newToolTestRegistry(t)
	chartResumed := false
	chart := defineTestTool(reg, "chart", "chart",
		func(ctx context.Context, _ struct{}) (string, error) {
			_, chartResumed = tool.ResumeDataAs[map[string]any](ctx)
			tool.AttachParts(ctx, genkit.NewMediaPart("image/png", "chart"))
			return "chart", nil
		})

	out := restartThen(t, reg, func(ctx context.Context) (string, error) {
		resp, err := chart.RunRaw(ctx, struct{}{})
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("chart parts: %d", len(resp.Content)), nil
	})
	if chartResumed {
		t.Error("the directly run tool took the enclosing restart's answer as its own")
	}
	if out != "chart parts: 1" {
		t.Errorf("outer saw %q, want the attached part on the directly run tool's response", out)
	}
}

// TestToolCall_RetriedToolStageKeepsTheRestart pins that a hook running the
// tool stage more than once, as a retry does, delivers the restart to every
// run: each run of the tool stage is the call's own.
func TestToolCall_RetriedToolStageKeepsTheRestart(t *testing.T) {
	reg := newToolTestRegistry(t)
	retry := genkit.MiddlewareFunc(func(ctx context.Context) (*genkit.Hooks, error) {
		return &genkit.Hooks{
			WrapTool: func(ctx context.Context, p *genkit.ToolParams, next genkit.ToolNext) (*genkit.ToolResult, error) {
				if _, err := next(ctx, p); err != nil {
					return nil, err
				}
				return next(ctx, p)
			},
		}, nil
	})
	var runs []bool
	tl := defineTestTool(reg, "outer", "outer",
		func(ctx context.Context, _ struct{}) (string, error) {
			res, ok := tool.ResumeDataAs[confirmation](ctx)
			if !ok {
				return "", tool.Interrupt(ctx, nil)
			}
			runs = append(runs, res.Approved)
			return "ok", nil
		})
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "outer", Input: map[string]any{}}))
	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithPrompt("go"), genkit.WithTools(tl), genkit.WithUse(retry))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if _, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithMessages(resp.History()...),
		genkit.WithTools(tl), genkit.WithUse(retry), genkit.WithResume(approve(t, tl, singleInterrupt(t, resp)))); err != nil {
		t.Fatalf("resume: %v", err)
	}
	if diff := cmp.Diff([]bool{true, true}, runs); diff != "" {
		t.Errorf("resume per run (-want +got):\n%s", diff)
	}
}

// pauseOnce defines "transfer", a tool that pauses on its first pass and,
// when restarted, records the resume data it read and completes.
func pauseOnce(t *testing.T, reg *genkit.Genkit) (*genkit.Tool[transferIn, string], func() *confirmation) {
	t.Helper()
	var got *confirmation
	tl := defineTestTool(reg, "transfer", "transfers money",
		func(ctx context.Context, in transferIn) (string, error) {
			res, ok := tool.ResumeDataAs[confirmation](ctx)
			if !ok {
				return "", tool.Interrupt(ctx, transferInterrupt{Reason: "large_amount", Amount: in.Amount})
			}
			got = &res
			return "completed", nil
		})
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{
		Name: "transfer", Input: map[string]any{"amount": 200},
	}))
	return tl, func() *confirmation { return got }
}

// restartWith builds the restart part that re-executes the interrupted call
// with resume as its resume data.
func restartWith(t *testing.T, interrupt *genkit.Part, resume map[string]any) *genkit.Part {
	t.Helper()
	restart, err := interrupt.ToToolRestart(resume)
	if err != nil {
		t.Fatalf("ToToolRestart: %v", err)
	}
	return restart
}

// restartWithInput is restartWith with the call's input replaced by input.
func restartWithInput(t *testing.T, interrupt *genkit.Part, input any, resume map[string]any) *genkit.Part {
	t.Helper()
	restart, err := interrupt.ToToolRestartWithInput(input, resume)
	if err != nil {
		t.Fatalf("ToToolRestartWithInput: %v", err)
	}
	return restart
}

// gate is an inline WrapTool middleware that holds every call until a restart
// answers it with {"ok": true}, logging what each invocation saw: "held",
// "answered", or "released". Two gates in one chain share the inline name,
// which the chain tells apart.
func gate(log *[]string) genkit.MiddlewareFunc {
	return func(ctx context.Context) (*genkit.Hooks, error) {
		return &genkit.Hooks{
			WrapTool: func(ctx context.Context, p *genkit.ToolParams, next genkit.ToolNext) (*genkit.ToolResult, error) {
				if tool.Released(ctx) {
					*log = append(*log, "released")
					return next(ctx, p)
				}
				if answer, ok := tool.ResumeDataAs[map[string]any](ctx); ok {
					*log = append(*log, "answered")
					if answer["ok"] == true {
						return next(ctx, p)
					}
				}
				*log = append(*log, "held")
				return nil, tool.Interrupt(ctx, map[string]any{"gate": "held"})
			},
		}, nil
	}
}

// viaJSON round-trips messages through JSON, as a client that stores or
// forwards a conversation does, so a test can pin what survives the wire.
func viaJSON(t *testing.T, msgs []*genkit.Message) []*genkit.Message {
	t.Helper()
	raw, err := json.Marshal(msgs)
	if err != nil {
		t.Fatalf("marshal history: %v", err)
	}
	var out []*genkit.Message
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("unmarshal history: %v", err)
	}
	return out
}

// TestRestart_AnswersTheStageThatInterrupted pins that a restart answers
// whoever interrupted. A WrapTool hook that holds a call raises its own
// interrupt: the restart that answers it is read by the hook alone, and the
// tool then runs as a fresh call, asks its own question with no resume data,
// and gets that answer while the hook, which released the call before, lets
// the restart through. The stage rides on the interrupted request in
// history, so the flow survives a wire hop.
func TestRestart_AnswersTheStageThatInterrupted(t *testing.T) {
	for _, tc := range []struct {
		name string
		hop  func(t *testing.T, msgs []*genkit.Message) []*genkit.Message
	}{
		{"in process", func(_ *testing.T, msgs []*genkit.Message) []*genkit.Message { return msgs }},
		{"after a wire hop", viaJSON},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newToolTestRegistry(t)
			transfer, saw := pauseOnce(t, reg)
			var log []string
			hold := gate(&log)
			resume := func(history []*genkit.Message, part *genkit.Part) (*genkit.ModelResponse, error) {
				return reg.Generate(context.Background(), genkit.WithModelName("test/model"),
					genkit.WithMessages(tc.hop(t, history)...),
					genkit.WithTools(transfer),
					genkit.WithUse(hold),
					genkit.WithResume(part))
			}

			resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
				genkit.WithPrompt("transfer 200"),
				genkit.WithTools(transfer),
				genkit.WithUse(hold))
			if err != nil {
				t.Fatalf("Generate: %v", err)
			}
			held := singleInterrupt(t, resp)
			if held.ToolRequest.Interrupt == nil || held.ToolRequest.Interrupt.RaisedBy != "inline" {
				t.Fatalf("held part interrupt = %+v, want one raised by the inline hook", held.ToolRequest.Interrupt)
			}

			// Answering the hook releases the call: the tool runs afresh,
			// with no resume, and asks its own question, which pauses the
			// resume.
			resp2, err := resume(resp.History(), restartWith(t, held, map[string]any{"ok": true}))
			if err != nil || resp2 == nil {
				t.Fatalf("resume = (%v, %v), want the tool's own interrupt", resp2, err)
			}
			if res := saw(); res != nil {
				t.Fatalf("tool saw resume = %+v, want none: the answer to the hook must not reach it", *res)
			}
			asked := singleInterrupt(t, resp2)
			if asked.ToolRequest.Interrupt == nil || asked.ToolRequest.Interrupt.RaisedBy != "" {
				t.Fatalf("re-interrupt = %+v, want one the tool raised", asked.ToolRequest.Interrupt)
			}

			// Answering the tool passes the hook, which released the call.
			resp3, err := resume(resp2.History(), restartWith(t, asked, map[string]any{"approved": true}))
			if err != nil {
				t.Fatalf("second resume: %v", err)
			}
			if resp3.Text() != "done" {
				t.Errorf("Text() = %q, want done", resp3.Text())
			}
			if res := saw(); res == nil || !res.Approved {
				t.Errorf("tool saw resume = %+v, want approved", res)
			}
			if diff := cmp.Diff([]string{"held", "answered", "released"}, log); diff != "" {
				t.Errorf("hook saw (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRestart_TwoGatesAnswerInTurn pins the chain positions a restart is
// delivered by: with two holding hooks, answering the first reaches it alone
// and the second then holds; answering the second reaches it while the first,
// which released the call, lets it through; and answering the tool's own
// question passes both. Both hooks are inline, so they share a name and the
// chain tells them apart.
func TestRestart_TwoGatesAnswerInTurn(t *testing.T) {
	reg := newToolTestRegistry(t)
	transfer, saw := pauseOnce(t, reg)
	var logA, logB []string
	a, b := gate(&logA), gate(&logB)
	generate := func(opts ...genkit.GenerateOption) (*genkit.ModelResponse, error) {
		return reg.Generate(context.Background(), append([]genkit.GenerateOption{
			genkit.WithModelName("test/model"), genkit.WithTools(transfer), genkit.WithUse(a, b),
		}, opts...)...)
	}
	answer := func(t *testing.T, part *genkit.Part) genkit.GenerateOption {
		t.Helper()
		return genkit.WithResume(restartWith(t, part, map[string]any{"ok": true}))
	}

	resp, err := generate(genkit.WithPrompt("transfer 200"))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	heldA := singleInterrupt(t, resp)
	if heldA.ToolRequest.Interrupt.RaisedBy != "inline" {
		t.Fatalf("first hold raised by %q, want the first inline hook", heldA.ToolRequest.Interrupt.RaisedBy)
	}

	resp2, err := generate(genkit.WithMessages(resp.History()...), answer(t, heldA))
	if err != nil || resp2 == nil {
		t.Fatalf("answering the first hook = (%v, %v), want the second hook's hold", resp2, err)
	}
	heldB := singleInterrupt(t, resp2)
	if heldB.ToolRequest.Interrupt.RaisedBy != "inline#2" {
		t.Fatalf("second hold raised by %q, want the second inline hook", heldB.ToolRequest.Interrupt.RaisedBy)
	}

	resp3, err := generate(genkit.WithMessages(resp2.History()...), answer(t, heldB))
	if err != nil || resp3 == nil {
		t.Fatalf("answering the second hook = (%v, %v), want the tool's own interrupt", resp3, err)
	}
	asked := singleInterrupt(t, resp3)
	if asked.ToolRequest.Interrupt.RaisedBy != "" {
		t.Fatalf("re-interrupt raised by %q, want the tool", asked.ToolRequest.Interrupt.RaisedBy)
	}
	if res := saw(); res != nil {
		t.Fatalf("tool saw resume = %+v before it was answered", *res)
	}

	resp4, err := generate(genkit.WithMessages(resp3.History()...),
		genkit.WithResume(restartWith(t, asked, map[string]any{"approved": true})))
	if err != nil {
		t.Fatalf("answering the tool: %v", err)
	}
	if resp4.Text() != "done" {
		t.Errorf("Text() = %q, want done", resp4.Text())
	}
	if res := saw(); res == nil || !res.Approved {
		t.Errorf("tool saw resume = %+v, want approved", res)
	}
	if diff := cmp.Diff([]string{"held", "answered", "released", "released"}, logA); diff != "" {
		t.Errorf("first hook saw (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"held", "answered", "released"}, logB); diff != "" {
		t.Errorf("second hook saw (-want +got):\n%s", diff)
	}
}

// TestRestart_ReleasesOnlyTheHooksThatLetTheCallThrough pins that a restart
// answering the tool releases only the hooks the interrupted call records
// letting it through, and only while the input stands: a gate added to the
// chain since holds the call, and so does the recorded gate once the restart
// replaces the input.
func TestRestart_ReleasesOnlyTheHooksThatLetTheCallThrough(t *testing.T) {
	setup := func(t *testing.T) (*genkit.Genkit, *genkit.Tool[transferIn, string], genkit.MiddlewareFunc, *[]string, *genkit.ModelResponse, *genkit.Part) {
		t.Helper()
		reg := newToolTestRegistry(t)
		transfer, _ := pauseOnce(t, reg)
		var log []string
		a := gate(&log)
		generate := func(opts ...genkit.GenerateOption) (*genkit.ModelResponse, error) {
			return reg.Generate(context.Background(), append([]genkit.GenerateOption{
				genkit.WithModelName("test/model"), genkit.WithTools(transfer), genkit.WithUse(a),
			}, opts...)...)
		}
		resp, err := generate(genkit.WithPrompt("transfer 200"))
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		restart := restartWith(t, singleInterrupt(t, resp), map[string]any{"ok": true})
		resp, err = generate(genkit.WithMessages(resp.History()...), genkit.WithResume(restart))
		if err != nil || resp == nil {
			t.Fatalf("answering the gate = (%v, %v), want the tool's own interrupt", resp, err)
		}
		asked := singleInterrupt(t, resp)
		if diff := cmp.Diff([]string{"inline"}, asked.ToolRequest.Interrupt.ReleasedBy); diff != "" {
			t.Fatalf("ReleasedBy (-want +got):\n%s", diff)
		}
		return reg, transfer, a, &log, resp, asked
	}

	t.Run("a gate added since holds", func(t *testing.T) {
		reg, transfer, a, _, resp, asked := setup(t)
		var logB []string
		b := gate(&logB)
		out, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithMessages(viaJSON(t, resp.History())...),
			genkit.WithTools(transfer), genkit.WithUse(a, b),
			genkit.WithResume(restartWith(t, asked, map[string]any{"approved": true})))
		if err != nil || out.FinishReason != genkit.FinishReasonInterrupted {
			t.Fatalf("resume = (%v, %v), want the new gate's hold", out, err)
		}
		if diff := cmp.Diff([]string{"held"}, logB); diff != "" {
			t.Errorf("new gate saw (-want +got):\n%s", diff)
		}
	})

	t.Run("a replaced input faces the gate again", func(t *testing.T) {
		reg, transfer, a, log, resp, asked := setup(t)
		out, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithMessages(resp.History()...),
			genkit.WithTools(transfer), genkit.WithUse(a),
			genkit.WithResume(restartWithInput(t, asked, transferIn{Amount: 5000}, map[string]any{"approved": true})))
		if err != nil || out.FinishReason != genkit.FinishReasonInterrupted {
			t.Fatalf("resume = (%v, %v), want the gate's hold on the new input", out, err)
		}
		if got := (*log)[len(*log)-1]; got != "held" {
			t.Errorf("gate's last decision = %q, want held; log %v", got, *log)
		}
	})
}

type reportItem struct {
	Name string `json:"name"`
}

type reportOut struct {
	Title string       `json:"title"`
	Items []reportItem `json:"items"`
}

// TestResumableTool_OutputSchemaMatchesNewTool guards against the multipart
// envelope leaking into the tool definition: a resumable tool must
// advertise the same output schema NewTool would for the same Out, including a
// pointer Out (whose zero value is a nil pointer) and a nested struct that
// exercises schema inlining.
func TestResumableTool_OutputSchemaMatchesNewTool(t *testing.T) {
	classic := genkit.NewTool("classic", "d",
		func(tc context.Context, _ weatherIn) (reportOut, error) { return reportOut{}, nil })
	want := classic.Definition().OutputSchema
	if want == nil {
		t.Fatal("genkit.NewTool unexpectedly produced a nil output schema")
	}

	resumable := genkit.NewResumableTool("resumable", "d",
		func(ctx context.Context, _ weatherIn, _ *confirmation) (reportOut, error) { return reportOut{}, nil })
	pointer := genkit.NewResumableTool("pointer", "d",
		func(ctx context.Context, _ weatherIn, _ *confirmation) (*reportOut, error) { return nil, nil })

	for _, tc := range []struct {
		name string
		got  any
	}{
		{"struct output", resumable.Definition().OutputSchema},
		{"pointer output", pointer.Definition().OutputSchema},
	} {
		if !reflect.DeepEqual(tc.got, want) {
			t.Errorf("%s output schema = %#v\nwant %#v (matching genkit.NewTool)", tc.name, tc.got, want)
		}
		props, _ := tc.got.(map[string]any)["properties"].(map[string]any)
		if _, ok := props["title"]; !ok {
			t.Errorf("%s output schema missing the real %q field: %#v", tc.name, "title", tc.got)
		}
		if _, ok := props["content"]; ok {
			t.Errorf("%s output schema leaked the multipart envelope (has %q): %#v", tc.name, "content", tc.got)
		}
	}
}

// TestResumableTool_OutputSchemaSurvivesLookup is the test that matters for
// what the model actually receives: the generate loop resolves tools by name
// out of the registry, so the real output schema has to survive that type
// erasure.
func TestResumableTool_OutputSchemaSurvivesLookup(t *testing.T) {
	reg := newToolTestRegistry(t)

	var gotTools []*genkit.ToolDefinition
	defineTestModel(reg, "test/model",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			gotTools = req.Tools
			return &genkit.ModelResponse{
				Request:      req,
				Message:      genkit.NewModelTextMessage("done"),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		})

	report := defineTestResumableTool(reg, "report", "builds a report",
		func(ctx context.Context, _ weatherIn, _ *confirmation) (reportOut, error) { return reportOut{}, nil })

	if _, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("report"),
		genkit.WithTools(report)); err != nil {
		t.Fatalf("Generate: %v", err)
	}

	if len(gotTools) != 1 {
		t.Fatalf("model saw %d tools, want 1", len(gotTools))
	}
	props, _ := gotTools[0].OutputSchema["properties"].(map[string]any)
	if _, ok := props["title"]; !ok {
		t.Errorf("model saw output schema %#v, want the real Out type", gotTools[0].OutputSchema)
	}
	if _, ok := props["content"]; ok {
		t.Errorf("model saw the multipart envelope as the output schema: %#v", gotTools[0].OutputSchema)
	}
}

// TestResumableTool_ResumeSchemaAdvertised pins that a tool advertises the
// schema of its resume type, the one it validates a payload against:
// inferred from Res with its fields widened to accept null, surfaced as the
// definition's "resumeSchema" metadata, and intact after a registry lookup. A
// tool without a resume type advertises the object schema, since the loop
// delivers its resume payload as a map.
func TestResumableTool_ResumeSchemaAdvertised(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, _ := interruptOnce(t, reg)

	want := schema.Infer(confirmation{})
	want["properties"].(map[string]any)["approved"] = map[string]any{"type": []any{"boolean", "null"}}
	for _, tc := range []struct {
		name string
		tool genkit.AnyTool
	}{
		{"defined", transfer},
		{"looked up", reg.LookupTool("transfer")},
	} {
		if diff := cmp.Diff(want, tc.tool.Definition().Metadata["resumeSchema"]); diff != "" {
			t.Errorf("%s: resumeSchema mismatch (-want +got):\n%s", tc.name, diff)
		}
	}

	plain := defineTestTool(reg, "plain", "no resume type",
		func(ctx context.Context, _ struct{}) (string, error) { return "", nil })
	if diff := cmp.Diff(map[string]any{"type": "object"}, plain.Definition().Metadata["resumeSchema"]); diff != "" {
		t.Errorf("plain tool resumeSchema mismatch (-want +got):\n%s", diff)
	}
}

// TestResumableTool_OutputSchemaOptions pins that NewResumableTool
// runs the output schema check NewTool runs (tool_test.go covers the option
// itself; both constructors share newTool): with a concrete Out the
// constructor panics, naming itself, rather than advertising a schema that
// disagrees with the type.
func TestResumableTool_OutputSchemaOptions(t *testing.T) {
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected panic for an output schema option with concrete Out")
		}
		err, ok := r.(error)
		if !ok || !strings.Contains(err.Error(), "NewResumableTool") {
			t.Errorf("panic = %v, want it to name NewResumableTool", r)
		}
	}()
	genkit.NewResumableTool("t", "d",
		func(ctx context.Context, input any, res *struct{}) (string, error) { return "", nil },
		genkit.WithOutputSchemaName("Answer"))
}

type transferOut struct {
	Status string `json:"status"`
}

// interruptOnce returns a resumable tool that pauses on its first pass and
// records what it saw when it re-executes, plus accessors for those recordings.
func interruptOnce(t *testing.T, reg *genkit.Genkit) (
	*genkit.ResumableTool[transferIn, transferOut, confirmation],
	func() (*confirmation, transferIn, any),
) {
	t.Helper()
	var (
		gotResume   *confirmation
		gotInput    transferIn
		gotOriginal any
	)
	tl := defineTestResumableTool(reg, "transfer", "transfers money",
		func(ctx context.Context, in transferIn, res *confirmation) (transferOut, error) {
			if res == nil {
				return transferOut{}, tool.Interrupt(ctx, transferInterrupt{Reason: "large_amount", Amount: in.Amount})
			}
			gotResume, gotInput = res, in
			if orig, ok := tool.OriginalInputAs[transferIn](ctx); ok {
				gotOriginal = orig
			}
			if !res.Approved {
				return transferOut{Status: "cancelled"}, nil
			}
			return transferOut{Status: "completed"}, nil
		})
	return tl, func() (*confirmation, transferIn, any) { return gotResume, gotInput, gotOriginal }
}

// generateUntilInterrupt runs the first turn and returns the response plus its
// single interrupt part.
func generateUntilInterrupt(t *testing.T, reg *genkit.Genkit, tl genkit.ToolArg) (*genkit.ModelResponse, *genkit.Part) {
	t.Helper()
	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("transfer 200"),
		genkit.WithTools(tl))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	interrupts := resp.Interrupts()
	if len(interrupts) != 1 {
		t.Fatalf("expected 1 interrupt, got %d (finish=%s)", len(interrupts), resp.FinishReason)
	}
	return resp, interrupts[0]
}

// resumeWith continues an interrupted generation with the given restart or
// response parts and returns the final text.
func resumeWith(t *testing.T, reg *genkit.Genkit, resp *genkit.ModelResponse, tl genkit.ToolArg, opt genkit.GenerateOption) string {
	t.Helper()
	resp2, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(tl),
		opt)
	if err != nil {
		t.Fatalf("resume Generate: %v", err)
	}
	return resp2.Text()
}

// bareConfirmation is confirmation with its field optional, so the resume
// schema inferred from it admits the empty payload a bare restart delivers.
type bareConfirmation struct {
	Approved bool `json:"approved,omitempty"`
}

// interruptOnceBare is interruptOnce for a tool that accepts a bare restart:
// its resume type has no required field, where interruptOnce's has one and
// the loop rejects a bare restart of it (see TestRestart_ResumeDataValidated).
func interruptOnceBare(t *testing.T, reg *genkit.Genkit) (
	*genkit.ResumableTool[transferIn, transferOut, bareConfirmation],
	func() *bareConfirmation,
) {
	t.Helper()
	var gotResume *bareConfirmation
	tl := defineTestResumableTool(reg, "transfer", "transfers money",
		func(ctx context.Context, in transferIn, res *bareConfirmation) (transferOut, error) {
			if res == nil {
				return transferOut{}, tool.Interrupt(ctx, nil)
			}
			gotResume = res
			return transferOut{Status: "completed"}, nil
		})
	return tl, func() *bareConfirmation { return gotResume }
}

func newTransferTestRegistry(t *testing.T) *genkit.Genkit {
	t.Helper()
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{
		Name: "transfer", Input: map[string]any{"amount": 200},
	}))
	return reg
}

// claim is Interrupted with a failed claim fatal, for the tests that assert
// what follows the claim.
func claim[In, Out, Res any](t *testing.T, tl *genkit.ResumableTool[In, Out, Res], part *genkit.Part) *genkit.InterruptedCall[In, Out, Res] {
	t.Helper()
	call, ok := tl.Interrupted(part)
	if !ok {
		t.Fatalf("%s.Interrupted did not claim the tool's own interrupt", tl.Name())
	}
	return call
}

// TestResumableTool_TypedRestart pins the core interrupt/resume contract:
// the tool interrupts with typed data on the first pass, the caller claims the
// part with Interrupted and reads the input typed, reads the interrupt data
// with genkit.InterruptAs, restarts with a typed value, and the value reaches the
// function's *Res parameter on re-execution.
func TestResumableTool_TypedRestart(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, recorded := interruptOnce(t, reg)
	resp, interrupt := generateUntilInterrupt(t, reg, transfer)

	call := claim(t, transfer, interrupt)
	if call.Input.Amount != 200 {
		t.Errorf("call.Input = %+v, want the input decoded from the wire {200}", call.Input)
	}
	if call.Part == nil || !call.Part.ToolRequest.IsInterrupt() {
		t.Errorf("call.Part = %+v, want the interrupted part", call.Part)
	}
	meta, ok := call.Part.InterruptAs[transferInterrupt]()
	if !ok {
		t.Fatal("InterruptAs failed to decode the typed interrupt data")
	}
	if meta.Reason != "large_amount" || meta.Amount != 200 {
		t.Errorf("interrupt data = %+v, want {large_amount 200}", meta)
	}

	restart := call.Restart(confirmation{Approved: true})
	if got := resumeWith(t, reg, resp, transfer, genkit.WithResume(restart)); got != "done" {
		t.Errorf("final text after restart = %q, want %q", got, "done")
	}
	gotResume, _, _ := recorded()
	if gotResume == nil || !gotResume.Approved {
		t.Errorf("resumed tool saw %+v, want Approved=true", gotResume)
	}
}

// TestResumableTool_BareRestart documents what a restart with the zero
// value delivers: the tool re-executes with a non-nil, zero-valued resume
// parameter, which is what makes a bare restart read as approval for tools
// that key on the presence of a resume.
func TestResumableTool_BareRestart(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, recorded := interruptOnce(t, reg)
	resp, interrupt := generateUntilInterrupt(t, reg, transfer)

	restart := claim(t, transfer, interrupt).Restart(confirmation{})
	if got := resumeWith(t, reg, resp, transfer, genkit.WithResume(restart)); got != "done" {
		t.Errorf("final text after bare restart = %q, want %q", got, "done")
	}

	gotResume, _, _ := recorded()
	if gotResume == nil {
		t.Fatal("a bare restart must still deliver a non-nil resume parameter")
	}
	if gotResume.Approved {
		t.Errorf("bare restart resume = %+v, want the zero value", *gotResume)
	}
}

// TestResumableTool_RestartWithInput covers the caller revising the
// arguments before approving: the tool re-executes with the new input and can
// still read what it was originally called with.
func TestResumableTool_RestartWithInput(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, recorded := interruptOnce(t, reg)
	resp, interrupt := generateUntilInterrupt(t, reg, transfer)

	restart := claim(t, transfer, interrupt).RestartWithInput(transferIn{Amount: 50}, confirmation{Approved: true})
	if got := resumeWith(t, reg, resp, transfer, genkit.WithResume(restart)); got != "done" {
		t.Errorf("final text = %q, want %q", got, "done")
	}

	_, gotInput, gotOriginal := recorded()
	if gotInput.Amount != 50 {
		t.Errorf("re-executed tool saw amount %v, want the new input 50", gotInput.Amount)
	}
	orig, ok := gotOriginal.(transferIn)
	if !ok || orig.Amount != 200 {
		t.Errorf("tool.OriginalInputAs = %+v (%T), want transferIn{200}", gotOriginal, gotOriginal)
	}
}

// TestResumableTool_RestartWithInputAmendsHistory pins that history
// records the request as a restart with a new input ran it: a second
// interrupt claims the new input, so restarting it runs that input again,
// and the completed call reads the new input in history, while the caller's
// history is left as it was.
func TestResumableTool_RestartWithInputAmendsHistory(t *testing.T) {
	type note struct {
		Note string `json:"note,omitempty"`
	}
	reg := newTransferTestRegistry(t)
	var ran []float64
	transfer := defineTestResumableTool(reg, "transfer", "transfers money",
		func(ctx context.Context, in transferIn, res *note) (transferOut, error) {
			if res == nil || res.Note == "" {
				return transferOut{}, tool.Interrupt(ctx, nil)
			}
			ran = append(ran, in.Amount)
			return transferOut{Status: "completed"}, nil
		})
	generate := func(opts ...genkit.GenerateOption) (*genkit.ModelResponse, error) {
		return reg.Generate(context.Background(), append([]genkit.GenerateOption{
			genkit.WithModelName("test/model"), genkit.WithTools(transfer),
		}, opts...)...)
	}
	resp, err := generate(genkit.WithPrompt("transfer 200"))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	original := resp.History()

	restart := claim(t, transfer, singleInterrupt(t, resp)).RestartWithInput(transferIn{Amount: 50}, note{})
	resp, err = generate(genkit.WithMessages(original...), genkit.WithResume(restart))
	if err != nil || resp == nil {
		t.Fatalf("resume = (%v, %v), want the tool to interrupt again", resp, err)
	}
	again := claim(t, transfer, singleInterrupt(t, resp))
	if again.Input.Amount != 50 {
		t.Fatalf("second interrupt claims amount %v, want the new input 50", again.Input.Amount)
	}
	for _, m := range original {
		for _, p := range m.Content {
			if p.IsToolRequest() && fmt.Sprint(p.ToolRequest.Input) != "map[amount:200]" {
				t.Errorf("caller's history request = %v, want it untouched", p.ToolRequest.Input)
			}
		}
	}

	resp, err = generate(genkit.WithMessages(resp.History()...), genkit.WithResume(again.Restart(note{Note: "ok"})))
	if err != nil {
		t.Fatalf("second resume: %v", err)
	}
	if diff := cmp.Diff([]float64{50}, ran); diff != "" {
		t.Errorf("tool ran with (-want +got):\n%s", diff)
	}
	var recorded any
	for _, m := range resp.History() {
		for _, p := range m.Content {
			if p.IsToolRequest() {
				recorded = p.ToolRequest.Input
			}
		}
	}
	if in, ok := recorded.(transferIn); !ok || in.Amount != 50 {
		t.Errorf("history records input %#v, want transferIn{50}", recorded)
	}
}

// TestResumableTool_Respond resolves an interrupt with a pre-computed
// result instead of re-executing the tool. The output is validated against the
// tool's advertised output schema on the way through, so this also covers the
// schema surviving the registry lookup.
func TestResumableTool_Respond(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, recorded := interruptOnce(t, reg)
	resp, interrupt := generateUntilInterrupt(t, reg, transfer)

	response := claim(t, transfer, interrupt).Respond(transferOut{Status: "manually approved"})
	if got := resumeWith(t, reg, resp, transfer, genkit.WithResume(response)); got != "done" {
		t.Errorf("final text after respond = %q, want %q", got, "done")
	}
	if gotResume, _, _ := recorded(); gotResume != nil {
		t.Error("Respond must resolve the interrupt without re-executing the tool")
	}
}

// TestPartToRestart_Flow covers the genkit.Part verbs used by callers that don't
// have the tool value in scope (e.g. a UI handler holding only the part): they
// build the same parts as the typed verbs of a claimed call, so the loop run
// in TestResumableTool_TypedRestart covers both.
func TestPartToRestart_Flow(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, _ := interruptOnce(t, reg)
	_, interrupt := generateUntilInterrupt(t, reg, transfer)
	call := claim(t, transfer, interrupt)

	restart, err := interrupt.ToToolRestart(confirmation{Approved: true})
	if err != nil {
		t.Fatalf("ToToolRestart: %v", err)
	}
	if diff := cmp.Diff(call.Restart(confirmation{Approved: true}), restart); diff != "" {
		t.Errorf("ToToolRestart differs from InterruptedCall.Restart (-typed +part):\n%s", diff)
	}

	response, err := interrupt.ToToolResponse(transferOut{Status: "manually approved"})
	if err != nil {
		t.Fatalf("ToToolResponse: %v", err)
	}
	if diff := cmp.Diff(call.Respond(transferOut{Status: "manually approved"}), response); diff != "" {
		t.Errorf("ToToolResponse differs from InterruptedCall.Respond (-typed +part):\n%s", diff)
	}
}

type question struct {
	Text string `json:"text"`
}

// newQuestionTool builds and registers the pure-question tool: it always
// pauses, without data, and the answer is its output.
func newQuestionTool(reg *genkit.Genkit) *genkit.ResumableTool[question, string, struct{}] {
	return defineTestResumableTool(reg, "askUser", "asks the user a question",
		func(ctx context.Context, _ question, _ *struct{}) (string, error) {
			return "", tool.Interrupt(ctx, nil)
		})
}

// TestResumableTool_QuestionPattern covers a tool whose whole job is to
// ask: the model's input is the question, the interrupt carries no data of
// its own, and Respond on the claimed call is the answer the model then sees.
// A restart re-asks, which the loop reports rather than repeating silently.
func TestResumableTool_QuestionPattern(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{
		Name: "askUser", Input: map[string]any{"text": "proceed?"},
	}))
	askUser := newQuestionTool(reg)

	resp, interrupt := generateUntilInterrupt(t, reg, askUser)
	call := claim(t, askUser, interrupt)
	if call.Input.Text != "proceed?" {
		t.Errorf("call.Input = %+v, want the question the model asked", call.Input)
	}
	if _, ok := interrupt.InterruptAs[map[string]any](); ok {
		t.Error("a question tool's interrupt must carry no data of its own")
	}

	if got := resumeWith(t, reg, resp, askUser, genkit.WithResume(call.Respond("yes"))); got != "done" {
		t.Errorf("final text after respond = %q, want %q", got, "done")
	}

	out, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(askUser),
		genkit.WithResume(call.Restart(struct{}{})))
	if err != nil || out.FinishReason != genkit.FinishReasonInterrupted {
		t.Errorf("restarting a question tool = (%v, %v), want the repeated interrupt", out, err)
	}
}

// TestWithResume_MixedKinds resumes two interrupts from one turn with a
// single WithResume: one restarted, one answered.
func TestWithResume_MixedKinds(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg,
		genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "transfer", Ref: "a", Input: map[string]any{"amount": 200}}),
		genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "askUser", Ref: "b", Input: map[string]any{"text": "sure?"}}))
	transfer, recorded := interruptOnce(t, reg)
	askUser := newQuestionTool(reg)

	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("go"),
		genkit.WithTools(transfer, askUser))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	interrupts := resp.Interrupts()
	if len(interrupts) != 2 {
		t.Fatalf("got %d interrupts, want 2", len(interrupts))
	}

	var parts []*genkit.Part
	for _, part := range interrupts {
		if call, ok := transfer.Interrupted(part); ok {
			parts = append(parts, call.Restart(confirmation{Approved: true}))
		}
		if call, ok := askUser.Interrupted(part); ok {
			parts = append(parts, call.Respond("yes"))
		}
	}
	if len(parts) != 2 {
		t.Fatalf("claimed %d parts, want each interrupt claimed by exactly one tool", len(parts))
	}

	resumed, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(transfer, askUser),
		genkit.WithResume(parts...))
	if err != nil {
		t.Fatalf("resume Generate: %v", err)
	}
	if resumed.Text() != "done" {
		t.Errorf("final text = %q, want %q", resumed.Text(), "done")
	}
	if gotResume, _, _ := recorded(); gotResume == nil || !gotResume.Approved {
		t.Errorf("restarted tool saw %+v, want Approved=true", gotResume)
	}
}

// TestWithResume_RejectsPausedPart pins that an interrupt passed to
// WithResume as is fails the call, naming the verbs that resolve it, rather
// than re-running the tool with no answer.
func TestWithResume_RejectsPausedPart(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, recorded := interruptOnce(t, reg)
	resp, _ := generateUntilInterrupt(t, reg, transfer)

	_, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(transfer),
		genkit.WithResume(resp.Interrupts()...))
	if !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "ToToolRestart") {
		t.Errorf("err = %v, want INVALID_ARGUMENT naming the resolving verbs", err)
	}
	if gotResume, _, _ := recorded(); gotResume != nil {
		t.Errorf("the tool re-ran with %+v, want it not run", gotResume)
	}
}

// TestWithResume_Empty pins that WithResume with no parts still resumes a
// conversation that ends on interrupts, so one a claim loop skipped fails
// as unresolved rather than reaching the model, and is a no-op on any other
// conversation, so a caller may pass it on every turn.
func TestWithResume_Empty(t *testing.T) {
	reg := newTransferTestRegistry(t)
	transfer, _ := interruptOnce(t, reg)
	resp, _ := generateUntilInterrupt(t, reg, transfer)

	_, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(transfer),
		genkit.WithResume())
	if !errors.Is(err, genkit.ErrUnresolvedToolRequest) {
		t.Errorf("unanswered interrupt: err = %v, want ErrUnresolvedToolRequest", err)
	}

	if _, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("go"),
		genkit.WithTools(transfer),
		genkit.WithResume()); err != nil {
		t.Errorf("fresh conversation: err = %v, want nil", err)
	}
}

// TestInterrupted_ClaimsOnlyOwnUnresolvedInterrupts checks that Interrupted
// reports false for everything that is not an unresolved interrupt the tool
// raised itself, a hold its middleware raised included, and on a nil tool.
func TestInterrupted_ClaimsOnlyOwnUnresolvedInterrupts(t *testing.T) {
	mine := genkit.NewResumableTool("mine", "d",
		func(ctx context.Context, _ struct{}, _ *confirmation) (string, error) { return "", nil })

	foreign := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "other", Interrupt: &genkit.ToolInterrupt{}})
	resolved := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "mine", Interrupt: &genkit.ToolInterrupt{Resolved: true}})
	plain := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "mine"})
	held := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "mine", Interrupt: &genkit.ToolInterrupt{RaisedBy: "genkit-middleware/toolApproval"}})

	for name, part := range map[string]*genkit.Part{
		"another tool's interrupt": foreign,
		"a resolved interrupt":     resolved,
		"a hook's hold":            held,
		"a plain tool request":     plain,
		"a text part":              genkit.NewTextPart("hi"),
		"a nil part":               nil,
	} {
		if _, ok := mine.Interrupted(part); ok {
			t.Errorf("Interrupted claimed %s", name)
		}
	}

	own := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "mine", Interrupt: &genkit.ToolInterrupt{}})
	if _, ok := mine.Interrupted(own); !ok {
		t.Error("Interrupted did not claim the tool's own interrupt")
	}
	var nilTool *genkit.ResumableTool[struct{}, string, confirmation]
	if _, ok := nilTool.Interrupted(own); ok {
		t.Error("a nil tool claimed a part")
	}
}

// TestMiddlewareInterrupted_ClaimsOnlyItsHolds checks that a middleware claims
// the holds its own stages raised, a repeat's "#n" stage included, and
// nothing else: a caller restarts every hold it claims, so a stray claim
// would answer another stage's question.
func TestMiddlewareInterrupted_ClaimsOnlyItsHolds(t *testing.T) {
	const name = "genkit-middleware/toolApproval"
	held := func(raisedBy string, resolved bool) *genkit.Part {
		return genkit.NewToolRequestPart(&genkit.ToolRequest{
			Name:      "transfer",
			Input:     map[string]any{"amount": 200},
			Interrupt: &genkit.ToolInterrupt{RaisedBy: raisedBy, Resolved: resolved},
		})
	}
	claim := func(p *genkit.Part) bool {
		_, ok := genkit.MiddlewareInterrupted[map[string]any](name, p)
		return ok
	}

	for raisedBy, want := range map[string]bool{
		name:                         true,
		name + "#2":                  true,
		"":                           false, // the tool's own interrupt, or a hold that records no stage
		name + "Judge":               false,
		name + "#":                   false,
		name + "#two":                false,
		"genkit-middleware/budget":   false,
		"genkit-middleware/budget#2": false,
	} {
		if got := claim(held(raisedBy, false)); got != want {
			t.Errorf("claim of a hold raised by %q = %v, want %v", raisedBy, got, want)
		}
	}
	if claim(held(name, true)) {
		t.Error("claimed a resolved hold")
	}
	if claim(nil) {
		t.Error("claimed a nil part")
	}

	// A hold read back from the wire carries its stage in metadata.
	msgs := viaJSON(t, []*genkit.Message{{Role: genkit.RoleModel, Content: []*genkit.Part{held(name, false)}}})
	call, ok := genkit.MiddlewareInterrupted[map[string]any](name, msgs[0].Content[0])
	if !ok {
		t.Fatal("did not claim a hold read back from JSON")
	}
	if in, _ := call.Input.(map[string]any); in["amount"] != float64(200) {
		t.Errorf("Input = %v, want the held call's input", call.Input)
	}
}

// TestNewResumableTool_RejectsNonObjectResumeType covers the documented
// constraint: resume data must serialize to a JSON object. A resume type that
// cannot is rejected at definition, which is what lets Restart on a claimed
// call return the part without an error.
func TestNewResumableTool_RejectsNonObjectResumeType(t *testing.T) {
	for _, tc := range []struct {
		name   string
		define func()
	}{
		{"a string", func() {
			genkit.NewResumableTool("scalar", "d",
				func(ctx context.Context, _ struct{}, _ *string) (string, error) { return "", nil })
		}},
		// A struct by kind, but it encodes itself as a JSON string.
		{"time.Time", func() {
			genkit.NewResumableTool("when", "d",
				func(ctx context.Context, _ struct{}, _ *time.Time) (string, error) { return "", nil })
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				r := recover()
				if r == nil {
					t.Fatalf("expected a panic defining a tool whose resume type is %s", tc.name)
				}
				err, ok := r.(error)
				if !ok || !strings.Contains(err.Error(), "NewResumableTool") || !strings.Contains(err.Error(), "JSON object") {
					t.Errorf("panic = %v, want it to name NewResumableTool and the JSON object constraint", r)
				}
			}()
			tc.define()
		})
	}
}

// TestResume_ReadByJSONShape pins that a resume payload reads the same
// whether it stayed in process or crossed the wire: a Res with nil slice and
// pointer fields reaches the tool as built, since the compiler checked it; a
// struct of another type with the same fields decodes by its shape; and a
// named map type decodes from the plain map a wire hop yields.
func TestResume_ReadByJSONShape(t *testing.T) {
	type detail struct {
		Reason string `json:"reason"`
	}
	type answer struct {
		Approved bool     `json:"approved"`
		Notes    []string `json:"notes"`
		Detail   *detail  `json:"detail"`
	}
	type approval map[string]any

	for _, hop := range []struct {
		name string
		fn   func(t *testing.T, msgs []*genkit.Message) []*genkit.Message
	}{
		{"in process", func(_ *testing.T, msgs []*genkit.Message) []*genkit.Message { return msgs }},
		{"after a wire hop", viaJSON},
	} {
		t.Run(hop.name, func(t *testing.T) {
			// resumeOnce defines a tool with resume type Res that interrupts
			// once, restarts it with the part restart builds, and returns
			// the resume the tool saw.
			resumeOnce := func(t *testing.T, define func(reg *genkit.Genkit, saw func(any)) genkit.AnyTool, restart func(*genkit.Part) *genkit.Part) any {
				t.Helper()
				reg := newTransferTestRegistry(t)
				var seen any
				tl := define(reg, func(v any) { seen = v })
				resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithPrompt("go"), genkit.WithTools(tl))
				if err != nil {
					t.Fatalf("Generate: %v", err)
				}
				history := resp.History()
				part := restart(singleInterrupt(t, resp))
				if hop.name != "in process" {
					history = hop.fn(t, history)
					part = hop.fn(t, []*genkit.Message{{Role: genkit.RoleTool, Content: []*genkit.Part{part}}})[0].Content[0]
				}
				if _, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"), genkit.WithMessages(history...),
					genkit.WithTools(tl), genkit.WithResume(part)); err != nil {
					t.Fatalf("resume: %v", err)
				}
				return seen
			}
			defineAnswer := func(reg *genkit.Genkit, saw func(any)) genkit.AnyTool {
				return defineTestResumableTool(reg, "transfer", "transfers money",
					func(ctx context.Context, _ transferIn, res *answer) (string, error) {
						if res == nil {
							return "", tool.Interrupt(ctx, nil)
						}
						saw(*res)
						return "ok", nil
					})
			}

			t.Run("a Res with nil fields", func(t *testing.T) {
				var tl *genkit.ResumableTool[transferIn, string, answer]
				got := resumeOnce(t, func(reg *genkit.Genkit, saw func(any)) genkit.AnyTool {
					tl = defineAnswer(reg, saw).(*genkit.ResumableTool[transferIn, string, answer])
					return tl
				}, func(p *genkit.Part) *genkit.Part {
					return claim(t, tl, p).Restart(answer{Approved: true})
				})
				if a, ok := got.(answer); !ok || !a.Approved {
					t.Errorf("tool saw %#v, want an approved answer", got)
				}
			})

			t.Run("a struct of another type", func(t *testing.T) {
				got := resumeOnce(t, defineAnswer, func(p *genkit.Part) *genkit.Part {
					restart, err := p.ToToolRestart(struct {
						Approved bool     `json:"approved"`
						Notes    []string `json:"notes"`
						Detail   *detail  `json:"detail"`
					}{Approved: true, Notes: []string{}, Detail: &detail{Reason: "ok"}})
					if err != nil {
						t.Fatalf("ToToolRestart: %v", err)
					}
					return restart
				})
				if a, ok := got.(answer); !ok || !a.Approved || a.Detail == nil || a.Detail.Reason != "ok" {
					t.Errorf("tool saw %#v, want the answer decoded by shape", got)
				}
			})

			t.Run("a named map", func(t *testing.T) {
				var tl *genkit.ResumableTool[transferIn, string, approval]
				got := resumeOnce(t, func(reg *genkit.Genkit, saw func(any)) genkit.AnyTool {
					tl = defineTestResumableTool(reg, "transfer", "transfers money",
						func(ctx context.Context, _ transferIn, res *approval) (string, error) {
							if res == nil {
								return "", tool.Interrupt(ctx, nil)
							}
							saw(*res)
							return "ok", nil
						})
					return tl
				}, func(p *genkit.Part) *genkit.Part {
					return claim(t, tl, p).Restart(approval{"approved": true})
				})
				if a, ok := got.(approval); !ok || a["approved"] != true {
					t.Errorf("tool saw %#v, want the approval", got)
				}
			})
		})
	}
}

// TestRestart_ResumeDataValidated pins that a restart's payload is validated
// against the schema inferred from Res before the tool re-executes, as the
// model's input is against In: a mistyped or missing field fails the resume
// with an error naming the field, and the tool never runs. The untyped verb is
// the path a payload from the wire takes; the typed Restart cannot build these
// payloads.
func TestRestart_ResumeDataValidated(t *testing.T) {
	for _, tc := range []struct {
		name   string
		resume any
		want   string
	}{
		{"mistyped field", map[string]any{"approved": "yes"}, "approved"},
		{"missing field on a bare restart", nil, "approved is required"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newTransferTestRegistry(t)
			transfer, recorded := interruptOnce(t, reg)
			resp, interrupt := generateUntilInterrupt(t, reg, transfer)

			restart, err := interrupt.ToToolRestart(tc.resume)
			if err != nil {
				t.Fatalf("ToToolRestart: %v", err)
			}
			_, err = reg.Generate(context.Background(), genkit.WithModelName("test/model"),
				genkit.WithMessages(resp.History()...),
				genkit.WithTools(transfer),
				genkit.WithResume(restart))
			if !errors.Is(err, status.ErrInvalidArgument) {
				t.Fatalf("resume error = %v, want status.ErrInvalidArgument", err)
			}
			if !strings.Contains(err.Error(), "resume data") || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error = %q, want it to name the resume data and %q", err, tc.want)
			}
			if gotResume, _, _ := recorded(); gotResume != nil {
				t.Errorf("tool re-executed with %+v; a rejected payload must not reach it", *gotResume)
			}
		})
	}
}

// TestResumableTool_UnregisteredViaWithTools passes a resumable tool
// created with genkit.NewResumableTool, never registered, straight to Generate.
// It is an genkit.Tool, so the loop registers it for the call the way it does an
// unregistered genkit.NewTool.
func TestResumableTool_UnregisteredViaWithTools(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "unregistered", Input: map[string]any{"city": "Lima"}}))

	ran := false
	tl := genkit.NewResumableTool("unregistered", "d",
		func(ctx context.Context, in weatherIn, _ *confirmation) (reportOut, error) {
			ran = true
			return reportOut{}, nil
		})

	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("weather"),
		genkit.WithTools(tl))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if !ran {
		t.Error("the unregistered resumable tool did not run")
	}
	if got := resp.Text(); got != "done" {
		t.Errorf("Text() = %q, want done", got)
	}
}

// TestResume_PayloadReachesEveryReaderAlike pins that one restart reads the
// same through every reader: a map restarted in process keeps its Go types
// in the tool's resume parameter and in tool.ResumeDataAs, rather than widening
// to float64 in one of them.
func TestResume_PayloadReachesEveryReaderAlike(t *testing.T) {
	reg := newToolTestRegistry(t)
	defineToolThenFinishModel(reg, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "count", Input: map[string]any{}}))

	var (
		paramType, dataType string
	)
	count := defineTestResumableTool(reg, "count", "d",
		func(ctx context.Context, _ struct{}, res *map[string]any) (string, error) {
			if res == nil {
				return "", tool.Interrupt(ctx, nil)
			}
			paramType = fmt.Sprintf("%T", (*res)["n"])
			rd, _ := tool.ResumeDataAs[map[string]any](ctx)
			dataType = fmt.Sprintf("%T", rd["n"])
			return "ok", nil
		})

	resp, err := reg.Generate(context.Background(), genkit.WithModelName("test/model"),
		genkit.WithPrompt("count"),
		genkit.WithTools(count))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	interrupts := resp.Interrupts()
	if len(interrupts) != 1 {
		t.Fatalf("expected 1 interrupt, got %d", len(interrupts))
	}
	call := claim(t, count, interrupts[0])
	if got := resumeWith(t, reg, resp, count, genkit.WithResume(call.Restart(map[string]any{"n": 5}))); got != "done" {
		t.Errorf("Text() = %q, want done", got)
	}
	if paramType != "int" || dataType != "int" {
		t.Errorf("resume parameter saw %s, tool.ResumeDataAs saw %s; want int, int", paramType, dataType)
	}
}
