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

package genkitx

import (
	"context"
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// TestObserverSeesEveryModelCall pins where calls are reported: in the model
// action, which every route reaches. A report from the generate loop would
// miss the model the tool calls directly, and an agent boundary must not hide
// calls from an observer around it. Neither model sets Response.Request, which
// the observer still gets.
func TestObserverSeesEveryModelCall(t *testing.T) {
	reg := newTestRegistry(t)
	inner := defineTestModel(reg, "test/inner", nil, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("inner")}, nil
	})
	ask := defineTestTool(reg, "ask", "Asks another model.", func(tc context.Context, _ any) (string, error) {
		resp, err := inner.Generate(tc, &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("q")}}, nil)
		if err != nil {
			return "", err
		}
		return resp.Text(), nil
	})
	defineTestModel(reg, "test/outer", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if last := req.Messages[len(req.Messages)-1]; last.Role == genkit.RoleTool {
				return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("done")}, nil
			}
			return &genkit.ModelResponse{Message: &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "ask"}),
			}}}, nil
		})
	af := DefineCustomAgent(reg, "observed",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				_, err := genkit.Generate(ctx, reg, genkit.WithModelName("test/outer"), genkit.WithTools(ask), genkit.WithPrompt("go"))
				return nil, err
			})
		})

	var (
		mu     sync.Mutex
		models []string
	)
	ctx := tracing.WithInstrumentation(t.Context(), Observer{
		ModelDone: func(_ context.Context, call *ModelCall) {
			mu.Lock()
			defer mu.Unlock()
			models = append(models, call.Model)
			if call.Response == nil || call.Response.Request == nil {
				t.Errorf("%s: Response = %+v, want one carrying the request", call.Model, call.Response)
			}
		},
	})
	if _, err := af.RunText(ctx, "go"); err != nil {
		t.Fatalf("RunText: %v", err)
	}
	slices.Sort(models)
	if want := []string{"test/inner", "test/outer", "test/outer"}; !slices.Equal(models, want) {
		t.Errorf("observed %v, want %v", models, want)
	}
}

// TestObserverSeesAFailedCall pins that a call that fails without a response
// still reaches the observer with one: the failure record, with the request
// and the error.
func TestObserverSeesAFailedCall(t *testing.T) {
	reg := newTestRegistry(t)
	boom := errors.New("boom")
	m := defineTestModel(reg, "test/failing", nil, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return nil, boom
	})
	var got *ModelCall
	ctx := tracing.WithInstrumentation(t.Context(), Observer{ModelDone: func(_ context.Context, call *ModelCall) { got = call }})
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}
	if _, err := m.Generate(ctx, req, nil); !errors.Is(err, boom) {
		t.Fatalf("Generate error = %v, want %v", err, boom)
	}
	if got == nil || !errors.Is(got.Err, boom) {
		t.Fatalf("observed %+v, want the call with its error", got)
	}
	if r := got.Response; r == nil || r.FinishReason != genkit.FinishReasonFailed || r.Error == nil || r.Request == nil {
		t.Errorf("Response = %+v, want a failure record with the request", r)
	}
}

// TestObserverFillsTheRequest pins that the observer gets the request even
// from a model action that does not set Response.Request, without changing
// the response its caller gets.
func TestObserverFillsTheRequest(t *testing.T) {
	raw := action.NewStreaming(action.TypeModel, "test/raw", nil,
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.StreamCallback[*genkit.ModelResponseChunk]) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("raw")}, nil
		})
	var got *ModelCall
	ctx := tracing.WithInstrumentation(t.Context(), Observer{ModelDone: func(_ context.Context, call *ModelCall) { got = call }})
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}
	resp, err := raw.Run(ctx, req, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || got.Response.Request != req {
		t.Errorf("observed %+v, want the response with the request", got)
	}
	if resp.Request != nil {
		t.Errorf("caller's Response.Request = %+v, want it left nil", resp.Request)
	}
}

// observing is the middleware the Observer doc shows: it adds an observer in
// WrapGenerate's first iteration.
type observing struct {
	done func(context.Context, *ModelCall)
}

func (observing) Name() string { return "test/observing" }

func (o observing) New(context.Context) (*genkit.Hooks, error) {
	return &genkit.Hooks{WrapGenerate: func(ctx context.Context, p *genkit.GenerateParams, next genkit.GenerateNext) (*genkit.ModelResponse, error) {
		if p.Iteration == 0 {
			ctx = tracing.WithInstrumentation(ctx, Observer{ModelDone: o.done})
		}
		return next(ctx, p)
	}}, nil
}

// TestObserverAddedInTheFirstIteration pins the pattern the Observer doc
// shows: each iteration runs under the first one's context, so an observer
// added there sees every turn of the tool loop, once.
func TestObserverAddedInTheFirstIteration(t *testing.T) {
	reg := newTestRegistry(t)
	noop := defineTestTool(reg, "noop", "Does nothing.", func(context.Context, any) (string, error) { return "ok", nil })
	defineTestModel(reg, "test/looping", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if req.Messages[len(req.Messages)-1].Role == genkit.RoleTool {
				return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("done")}, nil
			}
			return &genkit.ModelResponse{Message: &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "noop"}),
			}}}, nil
		})
	var calls atomic.Int32
	mw := &observing{done: func(context.Context, *ModelCall) { calls.Add(1) }}
	if _, err := genkit.Generate(t.Context(), reg, genkit.WithModelName("test/looping"), genkit.WithTools(noop), genkit.WithPrompt("go"), genkit.WithUse(mw)); err != nil {
		t.Fatal(err)
	}
	if n := calls.Load(); n != 2 {
		t.Errorf("observed %d model calls, want 2", n)
	}
}
