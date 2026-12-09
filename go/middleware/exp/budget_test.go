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

package middlewarex

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/exp/localstore"
	"github.com/genkit-ai/genkit-go/v2/middleware"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// defineStepModel defines a model that asks for the "step" tool until the
// conversation holds `steps` tool responses, then answers "done". Each call
// reports usage (10 input tokens when nil) and is counted in calls. It
// returns the model and the tool.
func defineStepModel(t *testing.T, g *genkit.Genkit, steps int, calls *atomic.Int32, usage *genkit.GenerationUsage) (*genkit.Model, genkit.AnyTool) {
	t.Helper()
	if usage == nil {
		usage = &genkit.GenerationUsage{InputTokens: 10}
	}
	step := genkit.DefineTool(g, "step", "takes a step",
		func(ctx context.Context, in struct {
			V string `json:"v"`
		}) (string, error) {
			return "stepped", nil
		})
	m := toolModel(t, g, "test/steps", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls.Add(1)
		responses := 0
		for _, msg := range req.Messages {
			for _, p := range msg.Content {
				if p.IsToolResponse() {
					responses++
				}
			}
		}
		resp := textResp(req, "done")
		if responses < steps {
			resp = toolReqResp(req, &genkit.ToolRequest{Name: "step", Input: map[string]any{"v": "x"}})
		}
		resp.FinishReason = genkit.FinishReasonStop
		resp.Usage = usage
		return resp, nil
	})
	return m, step
}

func TestBudgetStopsTheRunBeforeTheTurnPastItsLimit(t *testing.T) {
	g := newTestGenkit(t)
	var calls atomic.Int32
	m, step := defineStepModel(t, g, 100, &calls, nil)

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(step),
		genkit.WithUse(&Budget{Limit: genkit.GenerationUsage{InputTokens: 25}}),
	)
	if !errors.Is(err, genkit.ErrBudgetExceeded) {
		t.Fatalf("err = %v, want ErrBudgetExceeded", err)
	}
	// 10 and 20 are under 25, so the second and third turns run; 30 is not,
	// so the fourth never does.
	if got := calls.Load(); got != 3 {
		t.Errorf("model calls = %d, want 3", got)
	}
	if resp.FinishReason != genkit.FinishReasonAborted {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, genkit.FinishReasonAborted)
	}
}

// A hook can call the model more than once per turn. Each of those calls is
// billed, so each one counts.
func TestBudgetCountsCallsAHookMakes(t *testing.T) {
	g := newTestGenkit(t)
	var calls atomic.Int32
	m, step := defineStepModel(t, g, 100, &calls, nil)
	twice := genkit.MiddlewareFunc(func(ctx context.Context) (*genkit.Hooks, error) {
		return &genkit.Hooks{WrapModel: func(ctx context.Context, p *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
			if _, err := next(ctx, p); err != nil {
				return nil, err
			}
			return next(ctx, p)
		}}, nil
	})

	_, err := genkit.Generate(ctx, g,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(step),
		genkit.WithUse(&Budget{Limit: genkit.GenerationUsage{InputTokens: 20}}, twice),
	)
	if !errors.Is(err, genkit.ErrBudgetExceeded) {
		t.Fatalf("err = %v, want ErrBudgetExceeded", err)
	}
	if got := calls.Load(); got != 2 {
		t.Errorf("model calls = %d, want 2: the first turn's two calls spend the budget", got)
	}
}

// Any field the limit sets is a cap, a provider's custom cost included.
func TestBudgetCapsCustomUsage(t *testing.T) {
	g := newTestGenkit(t)
	var calls atomic.Int32
	m, step := defineStepModel(t, g, 100, &calls, &genkit.GenerationUsage{Custom: map[string]float64{"cost": 0.5}})

	_, err := genkit.Generate(ctx, g,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(step),
		genkit.WithUse(&Budget{Limit: genkit.GenerationUsage{Custom: map[string]float64{"cost": 1}}}),
	)
	if !errors.Is(err, genkit.ErrBudgetExceeded) {
		t.Fatalf("err = %v, want ErrBudgetExceeded", err)
	}
	if got := calls.Load(); got != 2 {
		t.Errorf("model calls = %d, want 2", got)
	}
}

// A limit that is not a finite number can never be reached, so New rejects
// it and names the field.
func TestBudgetRejectsANonFiniteLimit(t *testing.T) {
	for _, v := range []float64{math.NaN(), math.Inf(1)} {
		_, err := Budget{Limit: genkit.GenerationUsage{InputTokens: 10, Custom: map[string]float64{"cost": v}}}.New(ctx)
		if !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "custom.cost") {
			t.Errorf("New with cost %v = %v, want INVALID_ARGUMENT naming custom.cost", v, err)
		}
	}
}

// A subagent's calls stay out of its parent's reported usage, but a budget
// on the parent's run counts them, so delegation cannot spend around it.
func TestBudgetRunScopeCountsSubagents(t *testing.T) {
	g := newTestGenkit(t)
	child := genkitx.DefineAgent[any](g, "child", genkitx.InlinePrompt{
		genkit.WithModel(toolModel(t, g, "test/child", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			resp := textResp(req, "answered")
			resp.Usage = &genkit.GenerationUsage{InputTokens: 10}
			return resp, nil
		})),
	})
	ask := genkit.DefineTool(g, "ask", "asks the child agent",
		func(ctx context.Context, in struct {
			V string `json:"v"`
		}) (string, error) {
			out, err := child.RunText(ctx, "question")
			if err != nil {
				return "", err
			}
			return out.Message.Text(), nil
		})
	var calls atomic.Int32
	parent := toolModel(t, g, "test/parent", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls.Add(1)
		resp := toolReqResp(req, &genkit.ToolRequest{Name: "ask", Input: map[string]any{"v": "x"}})
		resp.Usage = &genkit.GenerationUsage{InputTokens: 10}
		return resp, nil
	})

	_, err := genkit.Generate(ctx, g,
		genkit.WithModel(parent),
		genkit.WithPrompt("go"),
		genkit.WithTools(ask),
		genkit.WithUse(&Budget{Limit: genkit.GenerationUsage{InputTokens: 15}}),
	)
	if !errors.Is(err, genkit.ErrBudgetExceeded) {
		t.Fatalf("err = %v, want ErrBudgetExceeded", err)
	}
	// The parent's 10 plus the child's 10 reach 15 before the second turn.
	if got := calls.Load(); got != 1 {
		t.Errorf("parent model calls = %d, want 1", got)
	}
}

// A session budget carries across invocations: the next invocation of a
// session that is over its limit stops before it calls the model.
func TestBudgetSessionScope(t *testing.T) {
	g := newTestGenkit(t)
	var calls atomic.Int32
	m, step := defineStepModel(t, g, 2, &calls, nil)
	agent := genkitx.DefineAgent[any](g, "budgeted", genkitx.InlinePrompt{
		genkit.WithModel(m),
		genkit.WithTools(step),
		genkit.WithUse(&Budget{Limit: genkit.GenerationUsage{InputTokens: 15}, Scope: BudgetScopeSession}),
	}, genkitx.WithSessionStore[any](localstore.NewInMemorySessionStore[any]()))

	// 10, then 20: the third turn would start over the limit.
	out, err := agent.RunText(ctx, "go")
	if err != nil {
		t.Fatal(err)
	}
	if out.FinishReason != genkitx.AgentFinishReasonAborted {
		t.Fatalf("FinishReason = %q, want %q", out.FinishReason, genkitx.AgentFinishReasonAborted)
	}

	before := calls.Load()
	out, err = agent.RunText(ctx, "again", genkitx.WithSessionID[any](out.SessionID))
	if err != nil {
		t.Fatal(err)
	}
	if out.FinishReason != genkitx.AgentFinishReasonAborted {
		t.Errorf("FinishReason = %q, want %q", out.FinishReason, genkitx.AgentFinishReasonAborted)
	}
	if calls.Load() != before {
		t.Errorf("model calls = %d after the invocation, want %d", calls.Load(), before)
	}
}

func TestBudgetRejectsAnUnenforceableSessionBudget(t *testing.T) {
	t.Run("client-managed agent", func(t *testing.T) {
		// The caller sends the state back, usage included, so it could
		// reset the count; only a store makes it hold.
		g := newTestGenkit(t)
		var calls atomic.Int32
		m, _ := defineStepModel(t, g, 0, &calls, nil)
		agent := genkitx.DefineAgent[any](g, "clientManaged", genkitx.InlinePrompt{
			genkit.WithModel(m),
			genkit.WithUse(&Budget{Limit: genkit.GenerationUsage{InputTokens: 15}, Scope: BudgetScopeSession}),
		})
		out, err := agent.RunText(ctx, "go")
		if err != nil {
			t.Fatal(err)
		}
		if out.Error == nil || out.Error.Status != status.FailedPrecondition {
			t.Errorf("Error = %+v, want FAILED_PRECONDITION", out.Error)
		}
	})
	t.Run("interrupt", func(t *testing.T) {
		// A later turn would start over the limit with no tool call to
		// pause on.
		_, err := Budget{Limit: genkit.GenerationUsage{InputTokens: 15}, Scope: BudgetScopeSession, Interrupt: true}.New(ctx)
		if !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("New err = %v, want INVALID_ARGUMENT", err)
		}
	})
}

// With Interrupt, a run that reaches its limit pauses at its tool calls and
// says what it spent against which limit. A restart that does not approve
// stops the run; an approval continues it with a fresh count.
func TestBudgetInterruptPausesTheRun(t *testing.T) {
	g := newTestGenkit(t)
	var calls atomic.Int32
	m, step := defineStepModel(t, g, 2, &calls, nil)
	budget := &Budget{Limit: genkit.GenerationUsage{InputTokens: 15}, Interrupt: true}

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(step),
		genkit.WithUse(budget),
	)
	if err != nil {
		t.Fatal(err)
	}
	interrupts := resp.Interrupts()
	if resp.FinishReason != genkit.FinishReasonInterrupted || len(interrupts) != 1 {
		t.Fatalf("FinishReason = %q with %d interrupts, want one interrupt", resp.FinishReason, len(interrupts))
	}
	call, ok := BudgetInterrupted(interrupts[0])
	if !ok {
		t.Fatalf("BudgetInterrupted(%+v) = false, want the budget's hold", interrupts[0])
	}
	data, _ := genkit.InterruptAs[BudgetExceeded](call.Part)
	if data.Spent["inputTokens"] != 20 || data.Limit["inputTokens"] != 15 {
		t.Errorf("hold = %v spent of %v, want 20 of 15", data.Spent, data.Limit)
	}

	resume := func(decision BudgetDecision) (*genkit.ModelResponse, error) {
		return genkit.Generate(ctx, g,
			genkit.WithModel(m),
			genkit.WithMessages(resp.History()...),
			genkit.WithTools(step),
			genkit.WithResume(call.Restart(decision)),
			genkit.WithUse(budget),
		)
	}

	// A restart that does not approve stops the run before the held call
	// runs, with the caller's reason.
	before := calls.Load()
	refused, err := resume(BudgetDecision{Reason: "too costly"})
	if !errors.Is(err, genkit.ErrBudgetExceeded) || !strings.Contains(err.Error(), "too costly") {
		t.Fatalf("refused resume = %v, want ErrBudgetExceeded with the reason", err)
	}
	if refused == nil || refused.FinishReason != genkit.FinishReasonAborted || calls.Load() != before {
		t.Errorf("refused resume = %+v after %d more model calls, want aborted after none", refused, calls.Load()-before)
	}

	// A response stands in for the held call's output and refuses the hold,
	// saying so.
	before = calls.Load()
	_, err = genkit.Generate(ctx, g,
		genkit.WithModel(m),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(step),
		genkit.WithResume(call.Respond("stepped")),
		genkit.WithUse(budget),
	)
	if !errors.Is(err, genkit.ErrBudgetExceeded) || !strings.Contains(err.Error(), "answered with a response") || calls.Load() != before {
		t.Errorf("responded resume = %v after %d more model calls, want a refusal after none", err, calls.Load()-before)
	}

	// Approving the budget's own hold renews the limit.
	resp, err = resume(BudgetDecision{Approved: true})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "done" {
		t.Errorf("Text = %q, want %q", resp.Text(), "done")
	}
}

// With Interrupt, a run that goes over while its tools run has no tool call
// left to hold, so it stops at the next check, and says it could not pause.
func TestBudgetInterruptCannotPauseSpendInATool(t *testing.T) {
	g := newTestGenkit(t)
	inner := toolModel(t, g, "test/inner", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		resp := textResp(req, "checked")
		resp.Usage = &genkit.GenerationUsage{InputTokens: 100}
		return resp, nil
	})
	check := genkit.DefineTool(g, "check", "asks another model",
		func(ctx context.Context, _ struct{}) (string, error) {
			resp, err := genkit.Generate(ctx, g, genkit.WithModel(inner), genkit.WithPrompt("check"))
			if err != nil {
				return "", err
			}
			return resp.Text(), nil
		})
	outer := toolModel(t, g, "test/outer", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		resp := toolReqResp(req, &genkit.ToolRequest{Name: "check", Input: map[string]any{}})
		resp.Usage = &genkit.GenerationUsage{InputTokens: 10}
		return resp, nil
	})

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModel(outer),
		genkit.WithPrompt("go"),
		genkit.WithTools(check),
		genkit.WithUse(&Budget{Limit: genkit.GenerationUsage{InputTokens: 50}, Interrupt: true}),
	)
	if !errors.Is(err, genkit.ErrBudgetExceeded) || !strings.Contains(err.Error(), "could not pause") {
		t.Fatalf("Generate error = %v, want ErrBudgetExceeded saying it could not pause", err)
	}
	if resp == nil || len(resp.Interrupts()) != 0 {
		t.Errorf("response = %+v, want one with no holds", resp)
	}
}

// A resume continues the run's count, so answering another middleware's hold
// cannot renew the budget: only answering the budget's own hold does, and a
// new turn of the conversation starts from zero.
func TestBudgetCountsARunAcrossResumes(t *testing.T) {
	g := newTestGenkit(t)
	var calls atomic.Int32
	m, step := defineStepModel(t, g, 1, &calls, nil) // 10 input tokens a call
	use := genkit.WithUse(&middleware.ToolApproval{}, &Budget{Limit: genkit.GenerationUsage{InputTokens: 10}, Interrupt: true})
	approve := middleware.ToolCallDecision{Approved: true}
	generate := func(opts ...genkit.GenerateOption) (*genkit.ModelResponse, error) {
		return genkit.Generate(ctx, g, append([]genkit.GenerateOption{genkit.WithModel(m), genkit.WithTools(step), use}, opts...)...)
	}
	// The conversation crosses the wire between calls, as a client's would.
	overWire := func(msgs []*genkit.Message) []*genkit.Message {
		b, err := json.Marshal(msgs)
		if err != nil {
			t.Fatal(err)
		}
		var out []*genkit.Message
		if err := json.Unmarshal(b, &out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	only := func(resp *genkit.ModelResponse, claim func(*genkit.Part) bool) *genkit.Part {
		t.Helper()
		if resp == nil || resp.FinishReason != genkit.FinishReasonInterrupted || len(resp.Interrupts()) != 1 || !claim(resp.Interrupts()[0]) {
			t.Fatalf("response = %+v, want one interrupt of the expected kind", resp)
		}
		return resp.Interrupts()[0]
	}

	// The first turn spends the whole budget, and the approval gate holds
	// its call before the budget sees it.
	resp, err := generate(genkit.WithPrompt("go"))
	if err != nil {
		t.Fatal(err)
	}
	held := only(resp, func(p *genkit.Part) bool { _, ok := middleware.ToolApprovalInterrupted(p); return ok })
	approval, _ := middleware.ToolApprovalInterrupted(held)

	// Approving it resumes the same run, still over its limit: the budget
	// holds the call instead of letting it run on a fresh count.
	resp, _ = generate(genkit.WithMessages(overWire(resp.History())...), genkit.WithResume(approval.Restart(approve)))
	held = only(resp, func(p *genkit.Part) bool { _, ok := BudgetInterrupted(p); return ok })
	if n := calls.Load(); n != 1 {
		t.Fatalf("model called %d times, want 1: the approval must not buy another turn", n)
	}

	// Approving the budget renews it, and the run finishes. The approval
	// crosses the wire too, so the budget reads it by its JSON shape.
	cont, _ := BudgetInterrupted(held)
	approved := overWire([]*genkit.Message{genkit.NewModelMessage(cont.Restart(BudgetDecision{Approved: true}))})[0].Content[0]
	resp, err = generate(genkit.WithMessages(overWire(resp.History())...), genkit.WithResume(approved))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "done" {
		t.Fatalf("Text = %q, want done", resp.Text())
	}

	// A new turn is a new run, whatever the last one spent.
	if _, err := generate(genkit.WithMessages(overWire(resp.History())...), genkit.WithPrompt("again")); err != nil {
		t.Errorf("new turn = %v, want a fresh budget", err)
	}

	// Without Interrupt, the approved call runs and the run stops before
	// the model call it would lead to.
	calls.Store(0)
	use = genkit.WithUse(&middleware.ToolApproval{}, &Budget{Limit: genkit.GenerationUsage{InputTokens: 10}})
	resp, err = generate(genkit.WithPrompt("go"))
	if err != nil {
		t.Fatal(err)
	}
	approval, _ = middleware.ToolApprovalInterrupted(only(resp, func(p *genkit.Part) bool { _, ok := middleware.ToolApprovalInterrupted(p); return ok }))
	_, err = generate(genkit.WithMessages(overWire(resp.History())...), genkit.WithResume(approval.Restart(approve)))
	if !errors.Is(err, genkit.ErrBudgetExceeded) || calls.Load() != 1 {
		t.Errorf("approved resume = %v after %d model calls, want ErrBudgetExceeded after 1", err, calls.Load())
	}
}
