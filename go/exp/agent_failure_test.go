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
	"fmt"
	genkit "github.com/genkit-ai/genkit-go/v2"
	actionx "github.com/genkit-ai/genkit-go/v2/action/exp"
	"github.com/genkit-ai/genkit-go/v2/internal/tracingtest"
	"github.com/genkit-ai/genkit-go/v2/status"
	"strings"
	"testing"
	"time"
)

func TestAgent_ErrorInTurn(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "errorFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				return nil, fmt.Errorf("turn failed")
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendText(t, conn, "trigger error")
	conn.Close()

	// A failed turn resolves the invocation gracefully rather than
	// failing the action: the outcome is on the output.
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonFailed, out.FinishReason)
	}
	if out.Error == nil || !strings.Contains(out.Error.Message, "turn failed") {
		t.Errorf("expected output error containing %q, got %+v", "turn failed", out.Error)
	}
	// Client-managed: the last-good state rides the output. No turn
	// succeeded, so it is the initial empty state — excluding the failed
	// turn's partial mutations (the user message added before fn ran).
	if out.State == nil {
		t.Fatal("expected last-good state on failed output")
	}
	if got := len(out.State.Messages); got != 0 {
		t.Errorf("expected 0 messages in last-good state, got %d", got)
	}
}

// defineLastGoodTestAgent defines a client- or server-managed echo agent
// whose turn fails (with partial session mutations) when the user sends
// "boom". Successful turns report [AgentFinishReasonStop].
func defineLastGoodTestAgent(reg *genkit.Genkit, name string, opts ...AgentOption[testState]) *Agent[testState] {
	return DefineCustomAgent(reg, name,
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				text := input.Message.Content[0].Text
				if text == "boom" {
					// Partial mutations of the failing turn: these must not
					// leak into the recovered last-good state.
					sess.AddMessages(genkit.NewModelTextMessage("partial reply"))
					sess.UpdateCustom(func(s testState) testState {
						s.Counter = 999
						return s
					})
					return nil, status.Errorf(status.ErrUnavailable, "model timeout")
				}
				sess.AddMessages(genkit.NewModelTextMessage("echo: " + text))
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			}); err != nil {
				return nil, err
			}
			return sess.Result(), nil
		},
		opts...,
	)
}

func TestAgent_FailedTurn_ClientManagedReturnsLastGoodState(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := defineLastGoodTestAgent(reg, "lastGoodClient")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	for _, text := range []string{"one", "two", "boom"} {
		sendText(t, conn, text)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonFailed, out.FinishReason)
	}
	if out.Error == nil {
		t.Fatal("expected error on failed output")
	}
	if out.Error.Status != status.Unavailable {
		t.Errorf("expected original status %q preserved, got %q", status.Unavailable, out.Error.Status)
	}
	if !strings.Contains(out.Error.Message, "model timeout") {
		t.Errorf("expected error message to contain %q, got %q", "model timeout", out.Error.Message)
	}

	// The last-good state holds both successful turns (user + echo each)
	// and excludes the failed turn entirely: no "boom" user message, no
	// partial reply, no counter clobber.
	if out.State == nil {
		t.Fatal("expected last-good state on failed output")
	}
	if got := len(out.State.Messages); got != 4 {
		t.Fatalf("expected 4 messages in last-good state, got %d", got)
	}
	if got := out.State.Messages[3].Content[0].Text; got != "echo: two" {
		t.Errorf("expected last message %q, got %q", "echo: two", got)
	}
	if got := out.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2 in last-good state, got %d", got)
	}
}

func TestAgent_FailedTurn_LastGoodStateIsResumable(t *testing.T) {
	// On failure, the client resumes a fresh invocation from the
	// last-good state in the failed output.
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := defineLastGoodTestAgent(reg, "lastGoodResume")

	out, err := af.RunText(ctx, "boom", WithState(&SessionState[testState]{
		Messages: []*genkit.Message{
			genkit.NewUserTextMessage("one"),
			genkit.NewModelTextMessage("echo: one"),
		},
		Custom: testState{Counter: 1},
	}))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Fatalf("expected finish reason %q, got %q", AgentFinishReasonFailed, out.FinishReason)
	}
	// The failed output echoes back the state the failed turn started
	// with: exactly what the client sent.
	if got := len(out.State.Messages); got != 2 {
		t.Fatalf("expected 2 messages in last-good state, got %d", got)
	}

	retry, err := af.RunText(ctx, "two", WithState(out.State))
	if err != nil {
		t.Fatalf("RunText(retry): %v", err)
	}
	if retry.FinishReason != AgentFinishReasonStop {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonStop, retry.FinishReason)
	}
	if retry.Error != nil {
		t.Errorf("expected no error on retry, got %+v", retry.Error)
	}
	if got := len(retry.State.Messages); got != 4 {
		t.Errorf("expected 4 messages after retry, got %d", got)
	}
	if got := retry.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2 after retry, got %d", got)
	}
}

func TestAgent_FailedTurn_ServerManagedWritesRowAtLastGoodState(t *testing.T) {
	// Server-managed: a turn that fails without committing still writes a
	// failed row, so its spend lands in the ledger. The row's messages are the
	// last committed turn's, and the failed output points at it.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineLastGoodTestAgent(reg, "recoveryDedup", WithSessionStore[testState](store))

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	turn0 := sendTurn(t, conn, "one")
	if turn0.SnapshotID == "" {
		t.Fatal("expected turn 0 snapshot")
	}

	sendText(t, conn, "boom")
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonFailed, out.FinishReason)
	}
	row, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if row.Status != SnapshotStatusFailed || row.ParentID != turn0.SnapshotID {
		t.Errorf("row = %s with parent %q, want failed on %q", row.Status, row.ParentID, turn0.SnapshotID)
	}
	prev, err := store.GetSnapshot(ctx, turn0.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if got, want := len(row.State.Messages), len(prev.State.Messages); got != want {
		t.Errorf("row has %d messages, want the last committed turn's %d", got, want)
	}
}

// cancelAwareStore fails reads under a cancelled context, as a networked
// store does.
type cancelAwareStore[State any] struct{ *testInMemStore[State] }

func TestAgent_CancelledTurn_ServerManagedWritesRowAtLastGoodState(t *testing.T) {
	// A turn the caller cancels before it commits still writes its row, and
	// the row holds the turns committed before it, not the state the
	// invocation began with, even when the store's reads honor the
	// cancellation.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := &cancelAwareStore[testState]{newTestInMemStore[testState]()}
	connCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	af := DefineCustomAgent(reg, "cancelledTurn",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				if input.Message.Content[0].Text == "hang" {
					cancel()
					<-ctx.Done()
					return nil, ctx.Err()
				}
				sess.AddMessages(genkit.NewModelTextMessage("echo"))
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			})
		},
		WithSessionStore[testState](store),
	)

	conn, err := af.Connect(connCtx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	turn0 := sendTurn(t, conn, "one")
	sendText(t, conn, "hang")
	_, _ = conn.Output()

	prev, err := store.GetSnapshot(ctx, turn0.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	row, err := store.GetLatestSnapshot(ctx, prev.SessionID)
	if err != nil {
		t.Fatalf("GetLatestSnapshot: %v", err)
	}
	if row.SnapshotID == turn0.SnapshotID {
		t.Fatal("the cancelled turn wrote no row")
	}
	if got, want := len(row.State.Messages), len(prev.State.Messages); got != want {
		t.Errorf("row has %d messages, want the last committed turn's %d", got, want)
	}
}

// defineCommittingFailureAgent is defineLastGoodTestAgent's counterpart for a
// turn that fails holding state worth continuing from: it mutates the session
// and returns a TurnResult alongside the error, which commits the turn.
func defineCommittingFailureAgent(reg *genkit.Genkit, name string, opts ...AgentOption[testState]) *Agent[testState] {
	return DefineCustomAgent(reg, name,
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("as far as it got"))
				sess.UpdateCustom(func(s testState) testState {
					s.Counter = 5
					return s
				})
				return &TurnResult{FinishReason: AgentFinishReasonFailed},
					status.Errorf(status.ErrUnavailable, "model timeout")
			})
		},
		opts...,
	)
}

func TestAgent_CommittedFailedTurn_SnapshotsUnderFailed(t *testing.T) {
	// A failed turn that committed writes its own row: status failed, the
	// error on it for the client to judge, and the state the turn reached.
	// That row is the resume point the failed output reports.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineCommittingFailureAgent(reg, "committedFailure", WithSessionStore[testState](store))

	out, err := af.RunText(ctx, "go")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Fatalf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
	}
	if out.SnapshotID == "" {
		t.Fatal("committed failure wrote no snapshot")
	}

	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.Status != SnapshotStatusFailed {
		t.Errorf("snapshot status = %q, want %q", snap.Status, SnapshotStatusFailed)
	}
	if snap.Error == nil || snap.Error.Status != status.Unavailable {
		t.Errorf("snapshot error = %+v, want the turn's UNAVAILABLE", snap.Error)
	}
	if got := snap.State.Custom.Counter; got != 5 {
		t.Errorf("snapshot counter = %d, want the failed turn's own 5", got)
	}
	if got := len(snap.State.Messages); got != 2 {
		t.Errorf("snapshot has %d messages, want 2 (the input and what the turn added)", got)
	}
}

func TestAgent_CommittedFailedTurn_AdvancesLastGoodState(t *testing.T) {
	// Client-managed: the state a committed failure hands back is the failed
	// turn's own, not the state it started with. Nothing else moves
	// lastGoodState, so this pins the capture on a committed failure.
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := defineCommittingFailureAgent(reg, "committedFailureClient")

	out, err := af.RunText(ctx, "go", WithState(&SessionState[testState]{
		Messages: []*genkit.Message{genkit.NewUserTextMessage("earlier")},
		Custom:   testState{Counter: 1},
	}))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.State == nil {
		t.Fatal("expected state on the failed output")
	}
	if got := out.State.Custom.Counter; got != 5 {
		t.Errorf("counter = %d, want the failed turn's own 5", got)
	}
	last := out.State.Messages[len(out.State.Messages)-1]
	if got := last.Content[0].Text; got != "as far as it got" {
		t.Errorf("last message = %q, want what the failed turn added", got)
	}
}

func TestAgent_FailedFirstTurn_AfterResume_WritesRowOnParent(t *testing.T) {
	// Resuming from a snapshot and failing before any turn commits: the
	// failed row chains off the resumed snapshot and carries its messages,
	// since nothing newer committed.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	parent, err := store.SaveSnapshot(ctx, "",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				Status: SnapshotStatusCompleted,
				State: &SessionState[testState]{
					Messages: []*genkit.Message{
						genkit.NewUserTextMessage("one"),
						genkit.NewModelTextMessage("echo: one"),
					},
					Custom: testState{Counter: 1},
				},
			}, nil
		})
	if err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}

	af := defineLastGoodTestAgent(reg, "resumeFailFirst", WithSessionStore[testState](store))

	out, err := af.RunText(ctx, "boom", WithSnapshotID[testState](parent.SnapshotID))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonFailed, out.FinishReason)
	}
	row, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if row.Status != SnapshotStatusFailed || row.ParentID != parent.SnapshotID {
		t.Errorf("row = %s with parent %q, want failed on %q", row.Status, row.ParentID, parent.SnapshotID)
	}
	if got := len(row.State.Messages); got != 2 {
		t.Errorf("row has %d messages, want the resumed snapshot's 2", got)
	}
}

func TestAgent_FailedTurn_EmitsFailedTurnEnd(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	// fn returns the turn's error at once, so the TurnEnd can still be in
	// the router's hands when the invocation resolves. Repeated runs catch a
	// resolution that drops it.
	af := DefineCustomAgent(reg, "failedTurnEnd",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				return nil, fmt.Errorf("boom")
			})
		},
	)

	for i := range 200 {
		conn, err := af.Connect(ctx)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		sendText(t, conn, "hi")

		turnEnd := nextTurnEnd(t, conn)
		if turnEnd.FinishReason != AgentFinishReasonFailed {
			t.Fatalf("run %d: expected TurnEnd finish reason %q, got %q", i, AgentFinishReasonFailed, turnEnd.FinishReason)
		}
		if turnEnd.SnapshotID != "" {
			t.Fatalf("run %d: failed turn must not snapshot its partial state, got snapshot %q", i, turnEnd.SnapshotID)
		}

		out, err := conn.Output()
		if err != nil {
			t.Fatalf("run %d: Output: %v", i, err)
		}
		if out.FinishReason != AgentFinishReasonFailed {
			t.Fatalf("run %d: expected finish reason %q, got %q", i, AgentFinishReasonFailed, out.FinishReason)
		}
	}
}

func TestAgent_CustomAgentContinuesAfterFailedTurn(t *testing.T) {
	// A custom agent may treat a turn failure as recoverable: swallow the
	// error from Run and keep processing queued inputs. The intake must
	// keep pacing inputs after a failed turn for this to work.
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "continueAfterFail",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			for {
				err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					text := input.Message.Content[0].Text
					if text == "boom" {
						return nil, fmt.Errorf("recoverable failure")
					}
					sess.AddMessages(genkit.NewModelTextMessage("echo: " + text))
					return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
				})
				if err == nil {
					break // input channel closed
				}
			}
			return sess.Result(), nil
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	for _, text := range []string{"one", "boom", "two"} {
		sendText(t, conn, text)
	}

	// A hang here means intake pacing after a failed turn is broken.
	out, err := outputWithin(t, conn, 2*time.Second)
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	// The agent recovered: the invocation succeeds with the live state
	// (including the failed turn's user message, which the agent chose
	// to keep by continuing).
	if out.FinishReason != AgentFinishReasonStop {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonStop, out.FinishReason)
	}
	if out.Error != nil {
		t.Errorf("expected no error on recovered invocation, got %+v", out.Error)
	}
	// user one, echo one, user boom, user two, echo two.
	if got := len(out.State.Messages); got != 5 {
		t.Errorf("expected 5 messages, got %d", got)
	}
}

// TestAgent_SwallowedTurnErrorIsTheOutcome pins the other side of
// TestAgent_CustomAgentContinuesAfterFailedTurn: a function that hands back
// neither a result nor an error after Run returned a failed turn has not
// overruled it, so the invocation takes the turn's outcome, with its status,
// its reason, and its error, on the attached output and the detached row
// alike.
func TestAgent_SwallowedTurnErrorIsTheOutcome(t *testing.T) {
	// swallowing defines an agent whose single turn ends the way turn says and
	// whose function returns nil, nil whatever Run returned.
	swallowing := func(t *testing.T, name string, store SessionStore[testState], turn func(ctx context.Context) (*TurnResult, error)) *Agent[testState] {
		t.Helper()
		return DefineCustomAgent(newTestRegistry(t), name,
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				_ = sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					sess.AddMessages(genkit.NewModelTextMessage("partial"))
					return turn(ctx)
				})
				return nil, nil
			},
			WithSessionStore(store),
		)
	}
	failing := func(context.Context) (*TurnResult, error) { return nil, errors.New("provider returned 500") }

	t.Run("an attached run reports the failed turn", func(t *testing.T) {
		af := swallowing(t, "swallowAttached", newTestInMemStore[testState](), failing)
		out, err := af.RunText(t.Context(), "go")
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		if out.FinishReason != AgentFinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
		}
		if out.Error == nil || !strings.Contains(out.Error.Message, "provider returned 500") {
			t.Errorf("Error = %v, want the turn's error", out.Error)
		}
		if out.Message != nil {
			t.Errorf("Message = %v, want none on a failed output", out.Message)
		}
	})

	t.Run("a turn stopped by a budget reports aborted", func(t *testing.T) {
		overBudget := func(context.Context) (*TurnResult, error) {
			return nil, status.Errorf(genkit.ErrBudgetExceeded, "spent 10 of 5 tokens")
		}
		af := swallowing(t, "swallowBudget", newTestInMemStore[testState](), overBudget)
		out, err := af.RunText(t.Context(), "go")
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		// A limit the caller set stopped the turn; nothing broke.
		if out.FinishReason != AgentFinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonAborted)
		}
	})

	t.Run("a detached run lands the failed turn", func(t *testing.T) {
		release := make(chan struct{})
		af := swallowing(t, "swallowDetached", newTestInMemStore[testState](), func(ctx context.Context) (*TurnResult, error) {
			<-release
			return failing(ctx)
		})
		task, err := af.RunDetached(t.Context(), &AgentInput{Message: genkit.NewUserTextMessage("go")})
		if err != nil {
			t.Fatalf("RunDetached: %v", err)
		}
		close(release)
		snap, err := task.Wait(t.Context())
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if snap.Status != SnapshotStatusFailed || snap.FinishReason != AgentFinishReasonFailed {
			t.Errorf("row = %q/%q, want %q/%q", snap.Status, snap.FinishReason, SnapshotStatusFailed, AgentFinishReasonFailed)
		}
		if snap.Error == nil || !strings.Contains(snap.Error.Message, "provider returned 500") {
			t.Errorf("row error = %v, want the turn's error", snap.Error)
		}
		if snap.State == nil || len(snap.State.Messages) != 0 {
			t.Errorf("state = %+v, want the unfinished turn shed", snap.State)
		}
	})

	t.Run("a detached run lands the aborted turn", func(t *testing.T) {
		entered := make(chan struct{})
		af := swallowing(t, "swallowAborted", newTestInMemStore[testState](), func(ctx context.Context) (*TurnResult, error) {
			close(entered)
			<-ctx.Done()
			return nil, ctx.Err()
		})
		task, err := af.RunDetached(t.Context(), &AgentInput{Message: genkit.NewUserTextMessage("go")})
		if err != nil {
			t.Fatalf("RunDetached: %v", err)
		}
		<-entered
		if got, err := task.Abort(t.Context()); err != nil || got != SnapshotStatusAborting {
			t.Fatalf("Abort = (%q, %v), want (%q, nil)", got, err, SnapshotStatusAborting)
		}
		snap, err := task.Wait(t.Context())
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if snap.Status != SnapshotStatusAborted || snap.FinishReason != AgentFinishReasonAborted {
			t.Errorf("row = %q/%q, want %q/%q", snap.Status, snap.FinishReason, SnapshotStatusAborted, AgentFinishReasonAborted)
		}
		if snap.Error == nil {
			t.Error("aborted row carries no error, want the cancellation kept")
		}
		if snap.State == nil || len(snap.State.Messages) != 0 {
			t.Errorf("state = %+v, want the unfinished turn shed", snap.State)
		}
	})
}

func TestAgent_InitFailure_FailsActionWithStatus(t *testing.T) {
	// Pre-turn precondition/validation failures fail the action outright
	// (no failed-AgentOutput conversion, no snapshot): the invocation never
	// reached the input phase, so there is no conversation state to hand
	// back. The error keeps its original status.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	echo := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
			return nil, nil
		})
	}
	serverManaged := DefineCustomAgent(reg, "initFailServer", echo, WithSessionStore[testState](store))
	clientManaged := DefineCustomAgent(reg, "initFailClient", echo)

	tests := []struct {
		name       string
		run        func() (*AgentOutput[testState], error)
		wantStatus status.Name
		wantMsg    string
	}{
		{
			name: "state rejected when server-managed",
			run: func() (*AgentOutput[testState], error) {
				return serverManaged.RunText(ctx, "hi", WithState(&SessionState[testState]{}))
			},
			wantStatus: status.FailedPrecondition,
			wantMsg:    "session store",
		},
		{
			name: "snapshot ID rejected when client-managed",
			run: func() (*AgentOutput[testState], error) {
				return clientManaged.RunText(ctx, "hi", WithSnapshotID[testState]("some-id"))
			},
			wantStatus: status.FailedPrecondition,
			wantMsg:    "no session store",
		},
		{
			name: "missing snapshot",
			run: func() (*AgentOutput[testState], error) {
				return serverManaged.RunText(ctx, "hi", WithSnapshotID[testState]("nope"))
			},
			wantStatus: status.NotFound,
			wantMsg:    "not found",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := tc.run()
			if err == nil {
				t.Fatalf("expected error, got output: %+v", out)
			}
			if out != nil {
				t.Errorf("expected nil output on init failure, got %+v", out)
			}
			ge := status.Convert(err)
			if ge.Status != tc.wantStatus {
				t.Errorf("expected status %q, got %q (err: %v)", tc.wantStatus, ge.Status, err)
			}
			if !strings.Contains(ge.Message, tc.wantMsg) {
				t.Errorf("expected error message to contain %q, got %q", tc.wantMsg, ge.Message)
			}
		})
	}
}

// TestAgent_CommittedFailedTurn_TurnSpanCarriesSnapshotID verifies that a
// failed turn that committed tags its own turn span with the snapshot it
// persisted and records that snapshot's state as the span output, as a
// successful turn does, and does not tag the root agent span it ran under.
func TestAgent_CommittedFailedTurn_TurnSpanCarriesSnapshotID(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	spans := tracingtest.Capture(t)

	const agentName = "committedFailureSpanFlow"
	af := defineCommittingFailureAgent(reg, agentName, WithSessionStore[testState](store))

	out, err := af.RunText(ctx, "go")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("committed failure wrote no snapshot")
	}

	span := spans.First("runTurn-1")
	if span == nil {
		t.Fatal("missing span runTurn-1")
	}
	got, ok := tracingtest.Attr(span, snapshotIDSpanAttrKey)
	if !ok {
		t.Fatalf("turn span: missing %s", snapshotIDSpanAttrKey)
	}
	if got != out.SnapshotID {
		t.Errorf("turn span %s = %q, want %q (the failed turn's snapshot)", snapshotIDSpanAttrKey, got, out.SnapshotID)
	}
	// The turn span still records the failure.
	if v, _ := tracingtest.Attr(span, "genkit:state"); v != "error" {
		t.Errorf("turn span genkit:state = %q, want %q", v, "error")
	}
	// Its output is the state the failed turn's snapshot saved, as a
	// committed success's is.
	state := turnSpanState(t, span)
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if got, want := state.Custom.Counter, snap.State.Custom.Counter; got != want || got != 5 {
		t.Errorf("turn span state.custom.counter = %d, want %d (the failed turn's snapshot) and 5", got, want)
	}
	if got, want := len(state.Messages), len(snap.State.Messages); got != want {
		t.Errorf("turn span len(state.messages) = %d, want %d (the failed turn's snapshot)", got, want)
	}

	root := spans.First(agentName)
	if root == nil {
		t.Fatalf("missing root action span %q", agentName)
	}
	if v, ok := tracingtest.Attr(root, snapshotIDSpanAttrKey); ok {
		t.Errorf("root span %q: unexpected %s = %q (want it on the turn span only)", agentName, snapshotIDSpanAttrKey, v)
	}
}

// TestAgent_FnPanicReturnsError verifies that a panic inside the agent
// function is recovered and surfaced as an error, rather than crashing the
// process or hanging the streaming goroutine.
func TestAgent_FnPanicResolvesAsFailedOutput(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "panicFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				resp.SendModelChunk(&genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("before-panic")},
				})
				panic("boom")
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	sendText(t, conn, "trigger")

	// A hang here means the streaming goroutine leaked.
	out, err := outputWithin(t, conn, 2*time.Second)
	if err != nil {
		t.Fatalf("expected panic to resolve as failed output, got error: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonFailed, out.FinishReason)
	}
	if out.Error == nil || !strings.Contains(out.Error.Message, "panicked") {
		t.Errorf("expected panic error on output, got: %+v", out.Error)
	}
	if out.Error != nil && out.Error.Status != status.Internal {
		t.Errorf("expected status %q, got %q", status.Internal, out.Error.Status)
	}
}

// TestAgent_FinishReason_TurnAndInvocation verifies that the reason a custom
// agent reports per turn (via TurnResult) rides the TurnEnd chunk, is
// persisted on the turn-end snapshot, and defaults the invocation's reason on
// AgentOutput.
func TestAgent_FinishReason_TurnAndInvocation(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "finishReasonFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("ok"))
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	sendText(t, conn, "hi")

	turnEnd := nextTurnEnd(t, conn)
	if turnEnd.FinishReason != AgentFinishReasonStop {
		t.Errorf("TurnEnd.FinishReason = %q, want %q", turnEnd.FinishReason, AgentFinishReasonStop)
	}

	// The turn-end snapshot records the reason.
	snap, err := store.GetSnapshot(context.Background(), turnEnd.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap == nil {
		t.Fatalf("turn-end snapshot %q missing", turnEnd.SnapshotID)
	}
	if snap.FinishReason != AgentFinishReasonStop {
		t.Errorf("snapshot.FinishReason = %q, want %q", snap.FinishReason, AgentFinishReasonStop)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonStop {
		t.Errorf("AgentOutput.FinishReason = %q, want %q (defaulted from last turn)", out.FinishReason, AgentFinishReasonStop)
	}
}

// TestAgent_FinishReason_OmittedWhenNil verifies that returning a nil
// TurnResult performs no implicit inference: the reason is omitted on both the
// turn-end signal and the invocation output.
func TestAgent_FinishReason_OmittedWhenNil(t *testing.T) {
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "noReasonFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("ok"))
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	turnEnd := sendTurn(t, conn, "hi")
	if turnEnd.FinishReason != "" {
		t.Errorf("TurnEnd.FinishReason = %q, want empty", turnEnd.FinishReason)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != "" {
		t.Errorf("AgentOutput.FinishReason = %q, want empty", out.FinishReason)
	}
}

// TestAgent_FinishReason_InvocationOverride verifies that a custom agent can
// override the invocation's finish reason via AgentResult.FinishReason without
// affecting the per-turn reason on TurnEnd.
func TestAgent_FinishReason_InvocationOverride(t *testing.T) {
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "overrideReasonFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("ok"))
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			}); err != nil {
				return nil, err
			}
			res := sess.Result()
			res.FinishReason = AgentFinishReasonOther
			return res, nil
		},
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	turnEnd := sendTurn(t, conn, "hi")
	if turnEnd.FinishReason != AgentFinishReasonStop {
		t.Errorf("TurnEnd.FinishReason = %q, want %q (per-turn, unaffected by override)", turnEnd.FinishReason, AgentFinishReasonStop)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonOther {
		t.Errorf("AgentOutput.FinishReason = %q, want %q (override)", out.FinishReason, AgentFinishReasonOther)
	}
}

// TestAgent_FinishReason_MultiTurnDistinct verifies that each turn's TurnEnd
// carries that turn's own reason, and the invocation defaults to the last
// turn's reason.
func TestAgent_FinishReason_MultiTurnDistinct(t *testing.T) {
	reg := newTestRegistry(t)

	// Turn 0 reports "stop"; turn 1 reports "interrupted".
	reasons := []AgentFinishReason{AgentFinishReasonStop, AgentFinishReasonInterrupted}

	turn := 0
	af := DefineCustomAgent(reg, "multiReasonFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("ok"))
				r := reasons[turn]
				turn++
				return &TurnResult{FinishReason: r}, nil
			})
		},
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	var got []AgentFinishReason
	for i := 0; i < len(reasons); i++ {
		sendText(t, conn, "turn")
		got = append(got, nextTurnEnd(t, conn).FinishReason)
	}
	for i, want := range reasons {
		if got[i] != want {
			t.Errorf("turn %d TurnEnd.FinishReason = %q, want %q", i, got[i], want)
		}
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonInterrupted {
		t.Errorf("AgentOutput.FinishReason = %q, want %q (last turn)", out.FinishReason, AgentFinishReasonInterrupted)
	}
}

// TestAgent_FinishReason_InvocationOverride_OutputOnly verifies that when a
// custom agent overrides the invocation reason (differing from the last
// turn's), the override rides on AgentOutput.FinishReason but is not
// persisted: with no invocation-end snapshot, the output points at the last
// turn-end row, which keeps that turn's own reason.
func TestAgent_FinishReason_InvocationOverride_OutputOnly(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "overrideOutputFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("ok"))
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			}); err != nil {
				return nil, err
			}
			res := sess.Result()
			res.FinishReason = AgentFinishReasonOther
			return res, nil
		},
		WithSessionStore(store),
	)

	ctx := context.Background()
	out, err := af.RunText(ctx, "hi")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	// The override is reported on the output...
	if out.FinishReason != AgentFinishReasonOther {
		t.Fatalf("AgentOutput.FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonOther)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected a snapshot ID")
	}
	// ...but only the turn-end snapshot exists, and no extra row was written
	// for the override.
	if rows := store.snapshotCount(); rows != 1 {
		t.Errorf("expected exactly 1 snapshot (turn-end only), got %d", rows)
	}
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.FinishReason != AgentFinishReasonStop {
		t.Errorf("snapshot.FinishReason = %q, want %q (the turn's own reason, not the invocation override)", snap.FinishReason, AgentFinishReasonStop)
	}
}

// TestAgent_FinishReason_MultiTurnDistinct_Persisted verifies each turn-end
// snapshot persists that turn's own reason and chains to its parent.
func TestAgent_FinishReason_MultiTurnDistinct_Persisted(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	reasons := []AgentFinishReason{AgentFinishReasonStop, AgentFinishReasonInterrupted}

	turn := 0
	af := DefineCustomAgent(reg, "multiReasonPersistedFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("ok"))
				r := reasons[turn]
				turn++
				return &TurnResult{FinishReason: r}, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	var ids []string
	for i := 0; i < len(reasons); i++ {
		te := sendTurn(t, conn, "turn")
		if te.FinishReason != reasons[i] {
			t.Errorf("turn %d TurnEnd.FinishReason = %q, want %q", i, te.FinishReason, reasons[i])
		}
		ids = append(ids, te.SnapshotID)
	}
	if _, err := conn.Output(); err != nil {
		t.Fatalf("Output: %v", err)
	}

	for i, id := range ids {
		snap, err := store.GetSnapshot(context.Background(), id)
		if err != nil {
			t.Fatalf("GetSnapshot[%d]: %v", i, err)
		}
		if snap.FinishReason != reasons[i] {
			t.Errorf("snapshot[%d].FinishReason = %q, want %q", i, snap.FinishReason, reasons[i])
		}
	}
	// The second turn's snapshot chains to the first.
	snap1, _ := store.GetSnapshot(context.Background(), ids[1])
	if snap1.ParentID != ids[0] {
		t.Errorf("snapshot[1].ParentID = %q, want %q", snap1.ParentID, ids[0])
	}
}

// TestAgent_FinishReason_OmittedPersisted verifies a turn that reports no
// reason persists an empty finishReason (no implicit inference at rest).
func TestAgent_FinishReason_OmittedPersisted(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "noReasonPersistedFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("ok"))
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	sendText(t, conn, "hi")
	snapID := nextTurnEnd(t, conn).SnapshotID
	if _, err := conn.Output(); err != nil {
		t.Fatalf("Output: %v", err)
	}
	snap, err := store.GetSnapshot(context.Background(), snapID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.FinishReason != "" {
		t.Errorf("snapshot.FinishReason = %q, want empty", snap.FinishReason)
	}
}

func TestAgent_FailedTurn_OutputCarriesSessionID(t *testing.T) {
	// A failed invocation still reports the session it belongs to, next to
	// the last-good snapshot ID.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "failedSessionFlow", WithSessionStore(store))

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	sendTurn(t, conn, "turn one")
	if err := conn.SendText("boom"); err != nil && !errors.Is(err, actionx.ErrActionCompleted) {
		t.Fatalf("SendText: %v", err)
	}
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Fatalf("expected failed output, got %q", out.FinishReason)
	}
	if out.SessionID == "" {
		t.Fatal("expected session ID on failed output")
	}
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.SessionID != out.SessionID {
		t.Errorf("last-good snapshot SessionID = %q, want %q", snap.SessionID, out.SessionID)
	}
}
