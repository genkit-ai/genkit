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
	"encoding/json"
	"errors"
	"fmt"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// TestAgent_CancelDuringStreamReleasesGoroutine verifies that cancelling the
// context mid-stream does not deadlock the streaming goroutine on outCh send.
func TestAgent_CancelDuringStreamReleasesGoroutine(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	reg := newTestRegistry(t)

	emitting := make(chan struct{})
	fnDone := make(chan struct{})
	af := DefineCustomAgent(reg, "cancelFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			defer close(fnDone)
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				close(emitting)
				// Emit until ctx cancels. Without the goroutine's
				// ctx-aware drain, this would deadlock once the consumer
				// stops reading.
				for {
					select {
					case <-ctx.Done():
						return nil, ctx.Err()
					default:
					}
					resp.SendModelChunk(&genkit.ModelResponseChunk{
						Content: []*genkit.Part{genkit.NewTextPart("tick")},
					})
				}
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	sendText(t, conn, "go")

	<-emitting
	cancel()

	select {
	case <-fnDone:
	case <-time.After(2 * time.Second):
		t.Fatal("agent fn did not return after ctx cancel; goroutine deadlock")
	}
	conn.Close()
}

func TestAgent_Detach_SuspendsTurnSnapshotsAndProcessesQueue(t *testing.T) {
	// Detach lands while turn 0 (input A) is mid-fn and an extra turn
	// (the detach input D itself) is waiting. The pending snapshot must:
	//   - Be written with empty state and no parent (A was suspended, so
	//     no turn-end snapshot landed before pending).
	//   - NOT write a separate turn-end snapshot for A or D (suspended).
	// After release, the finalized snapshot has both A's and D's effects.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	entered := make(chan struct{}, 4)
	release := make(chan struct{})

	af := DefineCustomAgent(reg, "detachInFlight",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				entered <- struct{}{}
				<-release
				sess.AddMessages(genkit.NewModelTextMessage("reply-" + input.Message.Text()))
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// Drain stream chunks in the background.
	drainInBackground(conn)

	// Send A and wait for it to enter fn (so it's in-flight when detach
	// arrives).
	sendText(t, conn, "A")
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("A did not enter fn")
	}

	// Send D, then Detach. The eager intake reader sees D queued and the
	// detach signal immediately, even though the runner is blocked on A.
	sendText(t, conn, "D")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected pending snapshot ID")
	}

	pending, err := store.GetSnapshot(context.Background(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot pending: %v", err)
	}
	if pending.Status != SnapshotStatusPending {
		t.Errorf("pending snapshot status = %q, want pending", pending.Status)
	}
	if pending.State != nil {
		t.Errorf("pending state = %+v, want nil (live state not yet committed)", pending.State)
	}

	// No separate turn-end snapshot for A should have been written.
	// (Walk the parent chain — pending should have no parent in this
	// invocation since A was the first turn and got suspended.)
	if pending.ParentID != "" {
		t.Errorf("pending ParentID = %q, want empty (A was suspended)", pending.ParentID)
	}

	close(release)

	final := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
	if final.State.Custom.Counter != 2 {
		t.Errorf("final counter = %d, want 2 (A + D both processed)", final.State.Custom.Counter)
	}
	if got := len(final.State.Messages); got != 4 {
		// 2 user (A, D) + 2 model replies = 4.
		t.Errorf("final messages = %d, want 4", got)
	}
}

func TestAgent_Detach_AfterPriorTurns_ChainsParent(t *testing.T) {
	// Run two normal turns first, then detach during a third (in-flight)
	// turn. The pending snapshot must chain off the second turn's snapshot.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	enter := make(chan struct{}, 4)
	release := make(chan struct{}, 4)

	af := DefineCustomAgent(reg, "detachChainParent",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				enter <- struct{}{}
				<-release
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

	// Background drainer.
	drainInBackground(conn)

	// Run two normal turns.
	for i := 0; i < 2; i++ {
		release <- struct{}{} // pre-load release so this turn's fn doesn't block
		sendText(t, conn, fmt.Sprintf("sync-%d", i))
		<-enter
	}
	// Brief settle so the second turn-end snapshot lands before detach.
	time.Sleep(20 * time.Millisecond)
	// Drain enter signal if buffered.
	for len(enter) > 0 {
		<-enter
	}

	// Now start a third turn but DON'T release it — the third turn is
	// in-flight when detach lands.
	sendText(t, conn, "inflight")
	<-enter // third turn entered fn

	// Send the queued input and detach.
	sendText(t, conn, "detach-msg")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	pending, err := store.GetSnapshot(context.Background(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if pending.ParentID == "" {
		t.Error("pending ParentID empty; expected parent = last sync turn snapshot")
	}

	// Release remaining turns and let finalize run.
	close(release)
	waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
}

func TestAgent_Detach_RequiresStore(t *testing.T) {
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "detachNoStore",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach send: %v", err)
	}
	conn.Close()

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("expected finish reason %q, got %q", AgentFinishReasonFailed, out.FinishReason)
	}
	if out.Error == nil || !strings.Contains(out.Error.Message, "detach requires a session store") {
		t.Errorf("unexpected output error: %+v", out.Error)
	}
	if out.Error != nil && out.Error.Status != status.FailedPrecondition {
		t.Errorf("expected status %q, got %q", status.FailedPrecondition, out.Error.Status)
	}
}

func TestAgent_Detach_PendingThenComplete(t *testing.T) {
	// Client detaches mid-flow; flow finishes naturally; pending snapshot
	// flips to status=completed with the full session state.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	release := make(chan struct{})
	entered := make(chan struct{})

	af := DefineCustomAgent(reg, "detachComplete",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				select {
				case entered <- struct{}{}:
				case <-ctx.Done():
				}
				<-release
				sess.AddMessages(genkit.NewModelTextMessage("finished"))
				sess.UpdateCustom(func(s testState) testState {
					s.Counter = 42
					return s
				})
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// Drain chunks so the responder isn't blocked.
	drainInBackground(conn)

	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}

	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("flow did not enter work phase")
	}

	// Output returns the pending snapshot ID immediately; the snapshot
	// itself should be in the store with status=pending.
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected snapshot ID after detach")
	}

	pending, err := store.GetSnapshot(context.Background(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot pending: %v", err)
	}
	if pending == nil {
		t.Fatal("pending snapshot not written")
	}
	if pending.Status != SnapshotStatusPending {
		t.Errorf("expected status=%q, got %q", SnapshotStatusPending, pending.Status)
	}
	if pending.State != nil {
		t.Errorf("pending snapshot should not carry session state, got %+v", pending.State)
	}

	// Release; finalizer rewrites the snapshot with the terminal state.
	close(release)

	finalSnap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
	if finalSnap.State.Custom.Counter != 42 {
		t.Errorf("expected counter=42 in final snapshot, got %d", finalSnap.State.Custom.Counter)
	}
	if got := len(finalSnap.State.Messages); got < 2 {
		t.Errorf("expected at least 2 messages in final snapshot, got %d", got)
	}
}

// savePendingWithHeartbeat writes a pending snapshot carrying the given
// heartbeat (nil for none) directly into the store, returning its ID. It
// stands in for an orphaned detached invocation whose worker died without
// finalizing the row.
func savePendingWithHeartbeat(t *testing.T, store *testInMemStore[testState], sessionID string, heartbeat *time.Time) string {
	t.Helper()
	now := time.Now()
	saved, err := store.SaveSnapshot(context.Background(), "",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				Status:      SnapshotStatusPending,
				HeartbeatAt: heartbeat,
				CreatedAt:   now,
				UpdatedAt:   now,
				State:       &SessionState[testState]{SessionID: sessionID, Custom: testState{Counter: 7}},
			}, nil
		})
	if err != nil {
		t.Fatalf("SaveSnapshot pending: %v", err)
	}
	return saved.SnapshotID
}

// defineNoopHeartbeatAgent registers a trivial server-managed agent so its
// getSnapshot companion action exists; the heartbeat compute-on-read tests
// drive that action against snapshots they write into the store directly.
func defineNoopHeartbeatAgent(t *testing.T, reg *genkit.Genkit, name string, store *testInMemStore[testState]) {
	t.Helper()
	DefineCustomAgent(reg, name,
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				return nil, nil
			})
		},
		WithSessionStore(store),
	)
}

func TestAgent_Detach_StampsHeartbeatOnPendingSnapshot(t *testing.T) {
	// A detached invocation's pending snapshot carries an initial heartbeat,
	// which the background refresh loop later advances and a reader uses to
	// tell a live worker from a dead one.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	release := make(chan struct{})
	entered := make(chan struct{})

	af := DefineCustomAgent(reg, "heartbeatStamp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				select {
				case entered <- struct{}{}:
				case <-ctx.Done():
				}
				<-release
				sess.AddMessages(genkit.NewModelTextMessage("done"))
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)

	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}

	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("flow did not enter work phase")
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected snapshot ID after detach")
	}

	pending, err := store.GetSnapshot(context.Background(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot pending: %v", err)
	}
	if pending == nil {
		t.Fatal("pending snapshot not written")
	}
	if pending.Status != SnapshotStatusPending {
		t.Errorf("status = %q, want %q", pending.Status, SnapshotStatusPending)
	}
	if pending.HeartbeatAt == nil {
		t.Error("pending detached snapshot should carry a heartbeatAt")
	}

	// Release; the finalizer stops the heartbeat and rewrites the row.
	close(release)
	waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
}

func TestAgent_Heartbeat_BeatAdvancesHeartbeatNotUpdatedAt(t *testing.T) {
	// A beat advances the liveness timestamp but must NOT advance UpdatedAt: a
	// heartbeat is not a state change, which is the whole reason HeartbeatAt is
	// a field of its own rather than reusing UpdatedAt.
	store := newTestInMemStore[testState]()
	old := time.Now().Add(-time.Hour)
	id := savePendingWithHeartbeat(t, store, "sess", &old)
	before, err := store.GetSnapshot(context.Background(), id)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}

	if err := beatHeartbeat(context.Background(), store, id); err != nil {
		t.Fatalf("beatHeartbeat: %v", err)
	}

	after, err := store.GetSnapshot(context.Background(), id)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if after.HeartbeatAt == nil || !after.HeartbeatAt.After(*before.HeartbeatAt) {
		t.Errorf("HeartbeatAt did not advance: before=%v after=%v", before.HeartbeatAt, after.HeartbeatAt)
	}
	if !after.UpdatedAt.Equal(before.UpdatedAt) {
		t.Errorf("UpdatedAt changed on heartbeat: before=%v after=%v", before.UpdatedAt, after.UpdatedAt)
	}
	if after.Status != SnapshotStatusPending {
		t.Errorf("status = %q, want %q", after.Status, SnapshotStatusPending)
	}
}

func TestAgent_Heartbeat_BeatIsNoopOnTerminalSnapshot(t *testing.T) {
	// A stray beat against a settled snapshot must never resurrect or mutate
	// it: the mutator's pending-guard returns nil, so no write happens.
	store := newTestInMemStore[testState]()
	saved, err := store.SaveSnapshot(context.Background(), "",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				Status: SnapshotStatusCompleted,
				State:  &SessionState[testState]{SessionID: "sess"},
			}, nil
		})
	if err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}
	before, err := store.GetSnapshot(context.Background(), saved.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}

	if err := beatHeartbeat(context.Background(), store, saved.SnapshotID); err != nil {
		t.Fatalf("beatHeartbeat: %v", err)
	}

	after, err := store.GetSnapshot(context.Background(), saved.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if after.Status != SnapshotStatusCompleted {
		t.Errorf("status = %q, want %q (beat must not change it)", after.Status, SnapshotStatusCompleted)
	}
	if after.HeartbeatAt != nil {
		t.Errorf("beat stamped a heartbeat on a terminal snapshot: %v", after.HeartbeatAt)
	}
	if !after.UpdatedAt.Equal(before.UpdatedAt) {
		t.Errorf("beat bumped UpdatedAt on a terminal snapshot: before=%v after=%v", before.UpdatedAt, after.UpdatedAt)
	}
}

func TestAgent_Heartbeat_BeatLandsInAbortWindDownWindow(t *testing.T) {
	// The abort flip stops the work, not the worker: while the aborting row
	// awaits its finalize, the worker keeps beating so readers see a live
	// wind-down instead of presuming it dead the moment the flip lands. The
	// beat must land on that row and must still no-op on a finalized aborted
	// row.
	store := newTestInMemStore[testState]()
	old := time.Now().Add(-time.Hour)
	winding, err := store.SaveSnapshot(context.Background(), "",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				SessionID:   "sess-winding",
				Status:      SnapshotStatusAborting,
				CreatedAt:   old,
				UpdatedAt:   old,
				HeartbeatAt: &old,
			}, nil
		})
	if err != nil {
		t.Fatalf("SaveSnapshot winding row: %v", err)
	}
	if err := beatHeartbeat(context.Background(), store, winding.SnapshotID); err != nil {
		t.Fatalf("beatHeartbeat: %v", err)
	}
	after, err := store.GetSnapshot(context.Background(), winding.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if after.HeartbeatAt == nil || !after.HeartbeatAt.After(old) {
		t.Errorf("beat did not land in the wind-down window: HeartbeatAt=%v", after.HeartbeatAt)
	}
	if after.Status != SnapshotStatusAborting || !after.UpdatedAt.Equal(old) {
		t.Errorf("beat changed more than the heartbeat: status=%q updatedAt=%v", after.Status, after.UpdatedAt)
	}

	finalized, err := store.SaveSnapshot(context.Background(), "",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				SessionID: "sess-finalized",
				Status:    SnapshotStatusAborted,
				State:     &SessionState[testState]{Messages: []*genkit.Message{genkit.NewUserTextMessage("kept")}},
				CreatedAt: old,
				UpdatedAt: old,
			}, nil
		})
	if err != nil {
		t.Fatalf("SaveSnapshot finalized row: %v", err)
	}
	if err := beatHeartbeat(context.Background(), store, finalized.SnapshotID); err != nil {
		t.Fatalf("beatHeartbeat: %v", err)
	}
	settled, err := store.GetSnapshot(context.Background(), finalized.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if settled.HeartbeatAt != nil {
		t.Errorf("beat stamped a heartbeat on a finalized aborted row: %v", settled.HeartbeatAt)
	}
}

func TestAgent_Detach_SendArtifactPostDetachLandsInSnapshot(t *testing.T) {
	// SendArtifact must behave the same way regardless of whether detach
	// has landed: the artifact is added to the session and shows up in
	// the finalized snapshot's state. The wire forward is the only thing
	// detach suppresses, so flow authors don't need to branch on detach.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	detached := make(chan struct{})
	release := make(chan struct{})

	af := DefineCustomAgent(reg, "detachArtifact",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				resp.SendArtifact(&Artifact{
					Name:  "before.txt",
					Parts: []*genkit.Part{genkit.NewTextPart("pre-detach")},
				})
				select {
				case <-detached:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
				resp.SendArtifact(&Artifact{
					Name:  "after.txt",
					Parts: []*genkit.Part{genkit.NewTextPart("post-detach")},
				})
				<-release
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)

	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected pending snapshot ID")
	}

	close(detached)
	close(release)

	final := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})

	names := make(map[string]bool, len(final.State.Artifacts))
	for _, a := range final.State.Artifacts {
		names[a.Name] = true
	}
	if !names["before.txt"] {
		t.Errorf("pre-detach artifact missing from final snapshot: %v", final.State.Artifacts)
	}
	if !names["after.txt"] {
		t.Errorf("post-detach artifact missing from final snapshot: %v", final.State.Artifacts)
	}
}

func TestAgent_Detach_SuppressesChunksFromTheDetachedTurn(t *testing.T) {
	// A detached run streams nothing to the client: it hands back a pending
	// snapshot and the rest is observed through the store (see
	// tests/specs/agent.yaml, "detached run emits no customPatch chunks").
	//
	// The suppression has to be in force before the input riding the detach
	// directive reaches the runner, not merely by the time the runtime
	// finishes handling the detach. This turn emits the instant it starts,
	// and the store gate parks the detach path at its first write (the
	// pending row, or a turn-end write racing snapshot suspension, which
	// blocks the detach handler just the same), so the detach handler
	// cannot finish before the turn has emitted. That is the ordering that
	// used to leak chunks onto the wire.
	reg := newTestRegistry(t)
	store := newBlockingSaveStore[testState]()

	emitted := make(chan struct{})
	af := DefineCustomAgent(reg, "detachSuppressesChunks",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				// Every way a turn produces a chunk: the custom-state
				// patcher, an explicit responder send, and the turn end.
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				resp.SendArtifact(&Artifact{
					Name:  "background.txt",
					Parts: []*genkit.Part{genkit.NewTextPart("written in the background")},
				})
				close(emitted)
				return nil, nil
			})
		},
		WithSessionStore[testState](store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// chunks is only read after <-drained, i.e. after the collector
	// goroutine has exited, so no synchronization is needed beyond the
	// channel close.
	var chunks []*AgentStreamChunk
	drained := make(chan struct{})
	go func() {
		defer close(drained)
		for chunk, rerr := range conn.Receive() {
			if rerr != nil {
				return
			}
			chunks = append(chunks, chunk)
		}
	}()

	if err := conn.Send(&AgentInput{
		Detach:  true,
		Message: genkit.NewUserTextMessage("go"),
	}); err != nil {
		t.Fatalf("Send: %v", err)
	}
	// The detach path is parked at its first store write and the
	// background turn has emitted everything it is going to; whatever the
	// client sees now, it would still see if the store were slower.
	<-store.entered
	<-emitted
	close(store.release)

	conn.Close()
	<-drained
	out, err := outputWithin(t, conn, 2*time.Second)
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonDetached {
		t.Fatalf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonDetached)
	}
	if len(chunks) != 0 {
		b, _ := json.Marshal(chunks)
		t.Errorf("detached run streamed %d chunk(s), want none: %s", len(chunks), b)
	}

	// The turn's work still lands: only the wire forward is suppressed.
	final := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
	if final.State.Custom.Counter != 1 {
		t.Errorf("final custom counter = %d, want 1", final.State.Custom.Counter)
	}
	if len(final.State.Artifacts) != 1 || final.State.Artifacts[0].Name != "background.txt" {
		t.Errorf("final artifacts = %v, want [background.txt]", final.State.Artifacts)
	}
}

func TestAgent_Detach_FlowErrorsBecomesError(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	release := make(chan struct{})
	entered := make(chan struct{})
	boom := errors.New("kaboom")

	af := DefineCustomAgent(reg, "detachErr",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				select {
				case entered <- struct{}{}:
				case <-time.After(time.Second):
				}
				<-release
				return nil, boom
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)

	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	<-entered

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected pending snapshot ID")
	}

	close(release)

	snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusFailed
	})
	if snap.Error == nil || !strings.Contains(snap.Error.Message, "kaboom") {
		t.Errorf("expected snapshot.Error.Message to contain %q, got %+v", "kaboom", snap.Error)
	}

	// The failure is recorded, not sealed: the row carries the error for the
	// caller to judge, and resuming from it is admitted rather than rejected
	// at init. This agent fails the same way every turn, so the resumed
	// invocation resolves with a failed output instead of an init error.
	go func() { <-entered }()
	resumeOut, err := af.RunText(context.Background(), "retry", WithSnapshotID[testState](out.SnapshotID))
	if err != nil {
		t.Fatalf("resume from the failed snapshot was rejected: %v", err)
	}
	if resumeOut.FinishReason != AgentFinishReasonFailed {
		t.Errorf("resumed FinishReason = %q, want %q", resumeOut.FinishReason, AgentFinishReasonFailed)
	}
}

func TestAgent_Detach_AbortStopsFlow(t *testing.T) {
	// Client detaches, then calls abortPendingSnapshot. The store's status
	// subscriber notifies the runtime, which cancels the work context, and
	// the finalizer rewrites the snapshot with status=aborted.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	entered := make(chan struct{})

	af := DefineCustomAgent(reg, "detachAbort",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				select {
				case entered <- struct{}{}:
				case <-time.After(time.Second):
				}
				<-ctx.Done()
				return nil, ctx.Err()
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)

	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	<-entered

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected pending snapshot ID")
	}

	// Abort via the store. The local caller already has the store
	// reference from WithSessionStore.
	status, err := abortPendingSnapshot(context.Background(), store, out.SnapshotID)
	if err != nil {
		t.Fatalf("abortPendingSnapshot: %v", err)
	}
	if status != SnapshotStatusAborting {
		t.Errorf("abortPendingSnapshot status = %q, want aborting", status)
	}

	// The subscriber wakes the runtime, cancels work, and the finalizer
	// settles the aborting row as aborted, with the state stamped on.
	finalSnap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusAborted && s.UpdatedAt.After(s.CreatedAt)
	})
	if finalSnap.State == nil {
		t.Fatal("aborted snapshot carries no state: the finalize did not stamp it on")
	}
	// The flow only blocked on ctx, so no state mutation is expected.
	if finalSnap.State.Custom.Counter != 0 {
		t.Errorf("unexpected counter value in aborted snapshot: %d", finalSnap.State.Custom.Counter)
	}
}

// silentSubscriberStore wraps the test store with a subscription that never
// delivers, so a test can land an abort flip in the store that the worker
// does not observe: the state a run is in when it ends on its own before the
// abort's cancellation reaches it.
type silentSubscriberStore[State any] struct{ *testInMemStore[State] }

func (s *silentSubscriberStore[State]) OnSnapshotStatusChange(ctx context.Context, _ string) <-chan SnapshotStatus {
	ch := make(chan SnapshotStatus)
	context.AfterFunc(ctx, func() { close(ch) })
	return ch
}

// TestAgent_Detach_AbortRacesFinish pins the finalize's answer when the abort
// flip lands while the turn is ending anyway. The abort is best effort: a turn
// that finishes without an error is committed however the cancellation
// reached it, only a turn that errors under the cancellation is the abort's
// doing, and the inputs queued behind the turn never start while the finished
// turn's outcome stands.
func TestAgent_Detach_AbortRacesFinish(t *testing.T) {
	// abortMidTurn detaches an agent with "go" and any queued inputs behind
	// it, aborts it once the first turn is in flight, lets that turn end the
	// way finish says, and returns the settled row. Exactly one turn runs:
	// the stop is in place before the first turn ends, so a queued input must
	// not start.
	abortMidTurn := func(t *testing.T, name string, store SessionStore[testState], finish func(ctx context.Context) (*TurnResult, error), queued ...string) *SessionSnapshot[testState] {
		t.Helper()
		entered := make(chan struct{})
		release := make(chan struct{})
		var turns atomic.Int32
		af := DefineCustomAgent(newTestRegistry(t), name,
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					if turns.Add(1) > 1 {
						return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
					}
					sess.AddMessages(genkit.NewModelTextMessage("answer"))
					close(entered)
					<-release
					return finish(ctx)
				})
			},
			WithSessionStore(store),
		)
		conn, err := af.Connect(t.Context())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		for _, text := range append([]string{"go"}, queued...) {
			sendText(t, conn, text)
		}
		if err := conn.Detach(); err != nil {
			t.Fatalf("Detach: %v", err)
		}
		<-entered
		out, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if got, err := af.Abort(t.Context(), out.SnapshotID); err != nil || got != SnapshotStatusAborting {
			t.Fatalf("Abort = (%q, %v), want (%q, nil)", got, err, SnapshotStatusAborting)
		}
		close(release)
		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status.Terminal()
		})
		if got := turns.Load(); got != 1 {
			t.Errorf("turns run = %d, want 1: an input queued behind the stop started", got)
		}
		return snap
	}
	finishAnyway := func(ctx context.Context) (*TurnResult, error) {
		// The cancellation reached the turn and it finished anyway: the
		// work is done, and the abort has nothing left to stop.
		<-ctx.Done()
		return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
	}

	t.Run("a turn that finishes under the cancellation is completed", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		snap := abortMidTurn(t, "abortRacesCompletion", store, finishAnyway)
		if snap.Status != SnapshotStatusCompleted || snap.FinishReason != AgentFinishReasonStop {
			t.Errorf("row = %q/%q, want %q/%q", snap.Status, snap.FinishReason, SnapshotStatusCompleted, AgentFinishReasonStop)
		}
		if snap.Error != nil {
			t.Errorf("completed row carries an error: %v", snap.Error)
		}
		if snap.State == nil || len(snap.State.Messages) != 2 {
			t.Fatalf("state = %+v, want the committed turn's two messages", snap.State)
		}
		if snap.HeartbeatAt != nil {
			t.Errorf("settled row still carries a heartbeat: %v", snap.HeartbeatAt)
		}
	})

	t.Run("a turn that errors under the cancellation is aborted and keeps the error", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		snap := abortMidTurn(t, "abortRacesError", store, func(ctx context.Context) (*TurnResult, error) {
			// The cancellation surfaces in a shape errors.Is cannot trace
			// back to it, as an SDK's own error type does; the cancelled
			// context is what says the caller stopped the run.
			<-ctx.Done()
			return nil, errors.New("stream closed by peer")
		})
		if snap.Status != SnapshotStatusAborted || snap.FinishReason != AgentFinishReasonAborted {
			t.Errorf("row = %q/%q, want %q/%q", snap.Status, snap.FinishReason, SnapshotStatusAborted, AgentFinishReasonAborted)
		}
		if snap.Error == nil || !strings.Contains(snap.Error.Message, "stream closed by peer") {
			t.Errorf("aborted row error = %v, want the turn's error text kept", snap.Error)
		}
		if snap.State == nil || len(snap.State.Messages) != 0 {
			t.Errorf("state = %+v, want the unfinished turn shed", snap.State)
		}
	})

	t.Run("a turn that errored before the cancellation reached it is failed", func(t *testing.T) {
		store := &silentSubscriberStore[testState]{newTestInMemStore[testState]()}
		snap := abortMidTurn(t, "abortRacesFailure", store, func(ctx context.Context) (*TurnResult, error) {
			// The flip has landed in the store, but the worker has not been
			// told: the failure is the run's own.
			if ctx.Err() != nil {
				t.Error("the abort's cancellation reached the turn; the silent subscriber let it through")
			}
			return nil, errors.New("provider returned 500")
		})
		if snap.Status != SnapshotStatusFailed || snap.FinishReason != AgentFinishReasonFailed {
			t.Errorf("row = %q/%q, want %q/%q", snap.Status, snap.FinishReason, SnapshotStatusFailed, AgentFinishReasonFailed)
		}
		if snap.Error == nil || !strings.Contains(snap.Error.Message, "provider returned 500") {
			t.Errorf("failed row error = %v, want the turn's error", snap.Error)
		}
	})

	t.Run("the inputs queued behind the stop never start", func(t *testing.T) {
		// The abort cancels work, not history: the turn in flight finished,
		// so the row settles completed holding exactly that turn, and the
		// queued inputs are dropped, which the helper's turn count pins.
		store := newTestInMemStore[testState]()
		snap := abortMidTurn(t, "abortStopsQueued", store, finishAnyway, "second", "third")
		if snap.Status != SnapshotStatusCompleted || snap.FinishReason != AgentFinishReasonStop {
			t.Errorf("row = %q/%q, want %q/%q", snap.Status, snap.FinishReason, SnapshotStatusCompleted, AgentFinishReasonStop)
		}
		if snap.State == nil || len(snap.State.Messages) != 2 {
			t.Fatalf("state = %+v, want the finished turn's two messages", snap.State)
		}
	})

	t.Run("a stop before any turn ran is the outcome", func(t *testing.T) {
		// Nothing finished for the run to stand on, so the stop is all there
		// is: the row settles aborted with the state the run began with.
		store := newTestInMemStore[testState]()
		af := DefineCustomAgent(newTestRegistry(t), "abortBeforeAnyTurn",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				<-ctx.Done()
				return nil, nil
			},
			WithSessionStore(store),
		)
		conn, err := af.Connect(t.Context())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "go")
		if err := conn.Detach(); err != nil {
			t.Fatalf("Detach: %v", err)
		}
		out, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if got, err := af.Abort(t.Context(), out.SnapshotID); err != nil || got != SnapshotStatusAborting {
			t.Fatalf("Abort = (%q, %v), want (%q, nil)", got, err, SnapshotStatusAborting)
		}
		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status.Terminal()
		})
		if snap.Status != SnapshotStatusAborted || snap.FinishReason != AgentFinishReasonAborted {
			t.Errorf("row = %q/%q, want %q/%q", snap.Status, snap.FinishReason, SnapshotStatusAborted, AgentFinishReasonAborted)
		}
		if snap.State == nil || len(snap.State.Messages) != 0 {
			t.Errorf("state = %+v, want the state the run began with", snap.State)
		}
	})
}

// TestAgent_AttachedCancelKeepsFinishedTurn pins the attached side of the same
// rule: a turn that finishes without an error under the caller's cancellation
// is committed, and the output reports it completed, as the detached finalize
// does for the same turn.
func TestAgent_AttachedCancelKeepsFinishedTurn(t *testing.T) {
	store := newTestInMemStore[testState]()
	entered := make(chan struct{})
	af := DefineCustomAgent(newTestRegistry(t), "attachedCancelFinishes",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				close(entered)
				// The cancellation reaches the turn, and it finishes anyway.
				<-ctx.Done()
				sess.AddMessages(genkit.NewModelTextMessage("answer"))
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			}); err != nil {
				return nil, err
			}
			return sess.Result(), nil
		},
		WithSessionStore(store),
	)
	ctx, cancel := context.WithCancel(t.Context())
	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)
	sendText(t, conn, "go")
	<-entered
	cancel()

	out, err := outputWithin(t, conn, 10*time.Second)
	if err != nil {
		t.Fatalf("Output error = %v, want none: the turn finished", err)
	}
	if out.FinishReason != AgentFinishReasonStop || out.Error != nil {
		t.Errorf("output = %q/%v, want %q with no error", out.FinishReason, out.Error, AgentFinishReasonStop)
	}
	if out.Message == nil {
		t.Error("output carries no message, want the finished turn's answer")
	}
	snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status.Terminal()
	})
	if snap.Status != SnapshotStatusCompleted || len(snap.State.Messages) != 2 {
		t.Errorf("snapshot = %q with %d messages, want %q with the finished turn's two", snap.Status, len(snap.State.Messages), SnapshotStatusCompleted)
	}
}

// abortTestAgent commits a message on its first turn, then blocks on its
// second so a stop always lands mid-turn with exactly one turn behind it.
// commit says whether the blocked turn returns a TurnResult beside its error,
// which is what a prompt-backed agent does whenever the generate call produced
// a partial response.
func abortTestAgent(t *testing.T, store SessionStore[testState], name string, commit bool, entered chan<- struct{}) *Agent[testState] {
	t.Helper()
	turns := 0
	return DefineCustomAgent(newTestRegistry(t), name,
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				turns++
				if turns == 1 {
					sess.AddMessages(genkit.NewModelTextMessage("first turn"))
					return nil, nil
				}
				sess.AddMessages(genkit.NewModelTextMessage("second turn"))
				select {
				case entered <- struct{}{}:
				case <-ctx.Done():
				}
				<-ctx.Done()
				if commit {
					return &TurnResult{}, ctx.Err()
				}
				return nil, ctx.Err()
			})
		},
		WithSessionStore(store),
	)
}

// TestAgent_AbortedRunsResume covers the roads to a stopped run. An attached
// caller cancels the context under it and a detached one calls abort; both
// land the same aborted snapshot, holding the work through the last turn that
// finished and resumable like any other.
func TestAgent_AbortedRunsResume(t *testing.T) {
	t.Run("an attached cancel returns the resume point with the error", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		entered := make(chan struct{})
		af := abortTestAgent(t, store, "attachedAbort", true, entered)

		ctx, cancel := context.WithCancel(context.Background())
		conn, err := af.Connect(ctx)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "one")
		sendText(t, conn, "two")
		<-entered
		cancel()

		out, err := outputWithin(t, conn, 10*time.Second)
		// Both, as genkit.Generate hands back a partial response beside the error
		// that ended it. The error alone left nothing to resume from.
		if err == nil {
			t.Fatal("Output err is nil, want the cancellation")
		}
		if out == nil {
			t.Fatal("Output is nil, want the resume point alongside the error")
		}
		if out.FinishReason != AgentFinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonAborted)
		}
		if out.SnapshotID == "" {
			t.Fatal("SnapshotID is empty, want the snapshot the run stopped at")
		}
		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status != SnapshotStatusPending
		})
		// The same status a detached run's abort writes: the row does not
		// record which way the invocation was running when it was stopped.
		if snap.Status != SnapshotStatusAborted {
			t.Errorf("snapshot status = %q, want %q", snap.Status, SnapshotStatusAborted)
		}
	})

	t.Run("an uncommitted turn rolls back its messages", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		entered := make(chan struct{})
		af := abortTestAgent(t, store, "attachedNoCommit", false, entered)

		ctx, cancel := context.WithCancel(context.Background())
		conn, err := af.Connect(ctx)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "one")
		sendText(t, conn, "two")
		<-entered
		cancel()

		out, err := outputWithin(t, conn, 10*time.Second)
		if err == nil {
			t.Fatal("Output err is nil, want the cancellation")
		}
		if out == nil {
			t.Fatal("Output is nil, want the resume point beside the error")
		}
		// The stopped turn committed nothing, so its row holds the messages
		// of the turn before it.
		snap, err := store.GetSnapshot(context.Background(), out.SnapshotID)
		if err != nil {
			t.Fatalf("GetSnapshot: %v", err)
		}
		if snap.Status != SnapshotStatusAborted {
			t.Errorf("snapshot status = %q, want %q", snap.Status, SnapshotStatusAborted)
		}
		for _, m := range snap.State.Messages {
			if m.Text() == "second turn" {
				t.Error("resume point holds the turn that did not finish")
			}
		}
	})

	t.Run("a detached abort keeps the work it had done", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		entered := make(chan struct{})
		af := abortTestAgent(t, store, "detachedAbort", false, entered)

		conn, err := af.Connect(context.Background())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		// Both inputs are queued before the detach, which the intake reads
		// while the second turn is still blocked; detach then suspends
		// per-turn snapshots for the rest of the invocation.
		sendText(t, conn, "one")
		sendText(t, conn, "two")
		<-entered
		if err := conn.Detach(); err != nil {
			t.Fatalf("Detach: %v", err)
		}
		out, err := outputWithin(t, conn, 10*time.Second)
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if _, err := af.Abort(context.Background(), out.SnapshotID); err != nil {
			t.Fatalf("Abort: %v", err)
		}

		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status == SnapshotStatusAborted && s.FinishReason == AgentFinishReasonAborted
		})
		// The row used to carry no state at all: abort only flipped the
		// pending row's status, and the finalize kept that row verbatim.
		if snap.State == nil {
			t.Fatal("aborted snapshot carries no state, so there is nothing to resume from")
		}
		var texts []string
		for _, m := range snap.State.Messages {
			texts = append(texts, m.Text())
		}
		if !slices.Contains(texts, "first turn") {
			t.Errorf("messages = %q, want the committed turn's reply", texts)
		}
		// Detach suspends per-turn snapshots, so the rollback comes off the
		// pending row's parent rather than a snapshot of its own.
		if slices.Contains(texts, "second turn") {
			t.Errorf("messages = %q, want the turn that did not finish rolled back", texts)
		}
	})

	t.Run("a detached abort with nothing committed rolls all the way back", func(t *testing.T) {
		// The rollback floor. This run detaches on its first input and that
		// turn never commits, so there is no last-good copy in memory and no
		// earlier snapshot to read one from: without the invocation's own
		// initial state as a source, the row keeps the mutations of a turn
		// that did not finish, on a row this PR makes resumable.
		store := newTestInMemStore[testState]()
		entered := make(chan struct{})
		af := DefineCustomAgent(newTestRegistry(t), "detachedAbortNothingCommitted",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					sess.AddMessages(genkit.NewModelTextMessage("uncommitted turn"))
					select {
					case entered <- struct{}{}:
					case <-ctx.Done():
					}
					<-ctx.Done()
					return nil, ctx.Err()
				})
			},
			WithSessionStore(store),
		)

		conn, err := af.Connect(context.Background())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "go")
		<-entered
		if err := conn.Detach(); err != nil {
			t.Fatalf("Detach: %v", err)
		}
		out, err := outputWithin(t, conn, 10*time.Second)
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if _, err := af.Abort(context.Background(), out.SnapshotID); err != nil {
			t.Fatalf("Abort: %v", err)
		}

		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status == SnapshotStatusAborted && s.FinishReason == AgentFinishReasonAborted
		})
		if snap.State == nil {
			t.Fatal("aborted snapshot carries no state")
		}
		var texts []string
		for _, m := range snap.State.Messages {
			texts = append(texts, m.Text())
		}
		if len(texts) != 0 {
			t.Errorf("messages = %q, want none: no turn committed, so there is nothing to keep", texts)
		}
	})

	t.Run("an aborted snapshot resumes", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		entered := make(chan struct{})
		af := abortTestAgent(t, store, "resumeAborted", true, entered)

		ctx, cancel := context.WithCancel(context.Background())
		conn, err := af.Connect(ctx)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "one")
		sendText(t, conn, "two")
		<-entered
		cancel()
		out, _ := outputWithin(t, conn, 10*time.Second)
		if out == nil {
			t.Fatal("Output is nil, want the resume point")
		}
		waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status == SnapshotStatusAborted
		})

		// A fresh agent over the same store, so nothing in memory carries
		// over: the snapshot is the whole resume point.
		resumed := DefineCustomAgent(newTestRegistry(t), "resumeAbortedContinuation",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					sess.AddMessages(genkit.NewModelTextMessage("continued"))
					return nil, nil
				})
			},
			WithSessionStore(store),
		)
		cont, err := resumed.RunText(context.Background(), "carry on",
			WithSnapshotID[testState](out.SnapshotID))
		if err != nil {
			t.Fatalf("resuming the aborted snapshot: %v", err)
		}
		contSnap, err := store.GetSnapshot(context.Background(), cont.SnapshotID)
		if err != nil {
			t.Fatalf("GetSnapshot: %v", err)
		}
		if contSnap.State.Messages[len(contSnap.State.Messages)-1].Text() != "continued" {
			t.Error("the resumed turn's reply is not the conversation's last message")
		}
	})

	t.Run("a service that answers ABORTED is a failure, not an abort", func(t *testing.T) {
		// The status map turns HTTP 409 into ABORTED and 504 into
		// DEADLINE_EXCEEDED, so a provider stamping the service's own status
		// reaches the same names a stopped caller does. Only the caller's
		// context and the limits it set decide aborted: persisting a dropped
		// request as aborted would tell a client the run stopped on request,
		// which is the class a retry loop is most likely to leave alone.
		ctx := context.Background()
		store := newTestInMemStore[testState]()
		af := DefineCustomAgent(newTestRegistry(t), "serviceAborted",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					sess.AddMessages(genkit.NewModelTextMessage("as far as it got"))
					return &TurnResult{}, status.Errorf(status.ErrAborted, "409 from the service")
				})
			},
			WithSessionStore(store),
		)

		out, err := af.RunText(ctx, "go")
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		if out.FinishReason != AgentFinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
		}
		snap, err := store.GetSnapshot(ctx, out.SnapshotID)
		if err != nil {
			t.Fatalf("GetSnapshot: %v", err)
		}
		if snap.Status != SnapshotStatusFailed {
			t.Errorf("snapshot status = %q, want %q", snap.Status, SnapshotStatusFailed)
		}
		// The classification itself is untouched: only who ended the run is
		// this layer's call.
		if snap.Error == nil || snap.Error.Status != status.Aborted {
			t.Errorf("snapshot error = %+v, want the service's ABORTED preserved", snap.Error)
		}
	})

	t.Run("an aborting row points at itself while its worker lives", func(t *testing.T) {
		// The abort flips the pending row to aborting and the finalize stamps
		// the state on, so a row caught between them carries none. What the
		// caller does next differs by whether the finalize is still coming,
		// and the heartbeat the abort left running is what says.
		ctx := context.Background()
		store := newTestInMemStore[testState]()
		af := defineCounterAgent(newTestRegistry(t), "resumeMidFinalize", WithSessionStore(store))

		aborting := func(beat time.Time) string {
			snap, err := store.SaveSnapshot(ctx, "",
				func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
					return &SessionSnapshot[testState]{
						Status:      SnapshotStatusAborting,
						HeartbeatAt: &beat,
					}, nil
				})
			if err != nil {
				t.Fatalf("SaveSnapshot: %v", err)
			}
			return snap.SnapshotID
		}

		for _, tc := range []struct {
			name string
			beat time.Time
			want string
		}{
			{"a live heartbeat means the write is coming", time.Now(), "retry this same snapshot ID"},
			{"a quiet heartbeat means it never will", time.Now().Add(-2 * defaultHeartbeatTimeout), "there is nothing to resume"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := af.RunText(ctx, "carry on", WithSnapshotID[testState](aborting(tc.beat)))
				if err == nil {
					t.Fatal("resuming an aborting row was accepted")
				}
				if !strings.Contains(err.Error(), tc.want) {
					t.Errorf("error %q does not contain %q", err, tc.want)
				}
				if ge := status.Convert(err); ge.Status != status.FailedPrecondition {
					t.Errorf("status = %q, want %q", ge.Status, status.FailedPrecondition)
				}
			})
		}
	})

	t.Run("a deadline aborts too, and the error says which", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		entered := make(chan struct{})
		af := abortTestAgent(t, store, "deadlineAborts", true, entered)

		ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
		defer cancel()
		conn, err := af.Connect(ctx)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "one")
		sendText(t, conn, "two")
		<-entered

		out, _ := outputWithin(t, conn, 10*time.Second)
		if out == nil {
			t.Fatal("Output is nil, want the resume point")
		}
		// The caller set the deadline, so it stopped the run as deliberately
		// as a cancel does, only in advance.
		if out.FinishReason != AgentFinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonAborted)
		}
		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status != SnapshotStatusPending
		})
		if snap.Status != SnapshotStatusAborted {
			t.Errorf("snapshot status = %q, want %q", snap.Status, SnapshotStatusAborted)
		}
		// The row does not say which stop it was. The work context is
		// decoupled from the client's, so the turn only ever sees
		// context.Canceled and the deadline does not reach the error either.
		if snap.Error == nil || snap.Error.Status != status.Cancelled {
			t.Errorf("Error = %+v, want a CANCELLED classification", snap.Error)
		}
	})
}

func TestAgent_Detach_NormalCompletionStillEmitsTurnEnd(t *testing.T) {
	// Sanity: a non-detached invocation against a store-backed flow still
	// behaves like a synchronous flow (turn-end snapshots, no pending row).
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "syncStillWorks",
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

	var turnEndID string
	turnEndID = nextTurnEnd(t, conn).SnapshotID
	if turnEndID == "" {
		t.Fatal("expected snapshot ID on TurnEnd chunk")
	}
	conn.Close()
	if _, err := conn.Output(); err != nil {
		t.Fatalf("Output: %v", err)
	}

	snap, err := store.GetSnapshot(context.Background(), turnEndID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.Status != SnapshotStatusCompleted {
		t.Errorf("turn-end snapshot status = %q, want completed", snap.Status)
	}
}

func TestAgent_TurnSnapshotSurvivesCancelledContext(t *testing.T) {
	// A turn that ends because the invocation's context was cancelled is
	// exactly the turn whose snapshot the client needs, so the write must not
	// ride the context that just died. Both in-memory stores ignore their
	// context, so the wrapper is what makes the defect visible.
	reg := newTestRegistry(t)
	store := &ctxHonoringStore[testState]{SessionStore: newTestInMemStore[testState]()}

	entered := make(chan struct{})
	snapshotIDs := make(chan string, 1)

	af := DefineCustomAgent(reg, "cancelCommits",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				snapshotIDs <- TurnContextFromContext(ctx).SnapshotID
				close(entered)
				<-ctx.Done()
				// Commit: the turn has state worth continuing from, which is
				// what makes it snapshot. See [SessionRunner.Run].
				return &TurnResult{FinishReason: AgentFinishReasonFailed}, ctx.Err()
			})
			return nil, err
		},
		WithSessionStore(store),
	)

	ctx, cancel := context.WithCancel(context.Background())
	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)

	sendText(t, conn, "go")
	<-entered
	cancel()

	turnID := <-snapshotIDs
	// The write is asynchronous with respect to this goroutine only in that fn
	// is still unwinding; poll briefly rather than sleeping a fixed time.
	var snap *SessionSnapshot[testState]
	for range 100 {
		snap, err = store.GetSnapshot(context.Background(), turnID)
		if err == nil && snap != nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap == nil {
		t.Fatalf("turn snapshot %q was never written (%d writes rejected on a dead context)", turnID, store.rejected.Load())
	}
	// The subject is that the row landed at all. Which terminal status a
	// cancelled turn writes is a separate question, asserted where it is
	// decided.
	if snap.Status == SnapshotStatusPending {
		t.Errorf("status = %q, want a terminal status", snap.Status)
	}
}

func TestAgent_Detach_ClientDisconnectBeforeDetachCancels(t *testing.T) {
	// Without detach, a client cancel still cancels the work — this is
	// the regression guard for "until detach=true is called, this is a
	// normal HTTP/WS connection that cancels on close."
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	entered := make(chan struct{})
	exited := make(chan error, 1)

	af := DefineCustomAgent(reg, "syncCancel",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				select {
				case entered <- struct{}{}:
				case <-ctx.Done():
				}
				<-ctx.Done()
				return nil, ctx.Err()
			})
			exited <- err
			return nil, err
		},
		WithSessionStore(store),
	)

	ctx, cancel := context.WithCancel(context.Background())
	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)

	sendText(t, conn, "go")
	<-entered
	cancel()

	select {
	case fnErr := <-exited:
		if fnErr == nil {
			t.Error("expected fn to exit with ctx error after client cancel")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("fn did not exit after client cancel")
	}
}

// TestAgent_Detach_CommitSurvivesClientDeadline is the other side of that
// guard. Once the runtime reads the detach directive the invocation is
// committed: the pending row is written on a context.WithoutCancel, the
// background goroutines own the turn, and the snapshot ID handed back is the
// only handle to the work. A client context that dies inside that window must
// not turn the handoff into an error. It used to, because the bidi framework
// adopted the connection context's cancel cause as the session's error
// whenever the function itself reported none, and a delegating caller reads
// that error as a failed launch: the sub-agent keeps running with nothing
// tracking or aborting it.
func TestAgent_Detach_CommitSurvivesClientDeadline(t *testing.T) {
	reg := newTestRegistry(t)
	store := newBlockingSaveStore[testState]()

	// The turn outlives the handoff, so the pending row is the only write the
	// gate below can catch. Released on every exit path: a failed assertion
	// must not leave the turn (and the runtime goroutines behind it) parked
	// for the rest of the run.
	turnRelease := make(chan struct{})
	releaseTurn := sync.OnceFunc(func() { close(turnRelease) })
	t.Cleanup(releaseTurn)
	af := DefineCustomAgent(reg, "detachDeadline",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				<-turnRelease
				return nil, nil
			})
		},
		WithSessionStore[testState](store),
	)

	// Cancelled with the cause a lapsed deadline carries: the cause is what
	// the framework mistook for an abort of its own, and firing it on the
	// gate pins it inside the commit window instead of guessing a wall-clock
	// timeout against the directive read.
	ctx, cancel := context.WithCancelCause(context.Background())
	defer cancel(nil)
	go func() {
		<-store.entered
		cancel(context.DeadlineExceeded)
		close(store.release)
	}()

	input, err := json.Marshal(&AgentInput{Detach: true, Message: genkit.NewUserTextMessage("go")})
	if err != nil {
		t.Fatalf("marshal input: %v", err)
	}
	// The one-shot JSON path, which is how a delegating caller launches a
	// background sub-agent.
	res, err := af.RunBidiJSON(ctx, input, nil, nil)
	if err != nil {
		t.Fatalf("RunBidiJSON: %v, want the detached output", err)
	}
	var out AgentOutput[testState]
	if err := json.Unmarshal(res.Output, &out); err != nil {
		t.Fatalf("unmarshal output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonDetached {
		t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonDetached)
	}
	if out.SnapshotID == "" {
		t.Fatal("SnapshotID is empty, want the pending snapshot's ID")
	}
	// The gate is what puts the cancellation inside the commit window. If a
	// future store write lands ahead of the pending row, the gate parks on
	// that instead and this test would pass while covering nothing.
	if cause := context.Cause(ctx); !errors.Is(cause, context.DeadlineExceeded) {
		t.Errorf("caller context cause = %v, want the deadline to have lapsed during the handoff", cause)
	}

	// The handle is good: the background work runs on and finalizes the row
	// the caller was handed.
	releaseTurn()
	waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
}

// TestAgent_Abort_Method verifies the in-process convenience flips a
// pending row to aborted through the store, mirroring the package-level
// [abortPendingSnapshot] and the abort companion action.
func TestAgent_Abort_Method(t *testing.T) {
	reg := newTestRegistry(t)
	ctx := context.Background()
	store := newTestInMemStore[testState]()
	af := defineCounterAgent(reg, "facadeAbort", WithSessionStore(store))

	// Seed a pending row the way a detached turn would.
	pending, err := store.SaveSnapshot(ctx, "", func(*SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{SessionID: "s1", Status: SnapshotStatusPending}, nil
	})
	if err != nil {
		t.Fatalf("seed pending: %v", err)
	}

	status, err := af.Abort(ctx, pending.SnapshotID)
	if err != nil {
		t.Fatalf("agent.Abort: %v", err)
	}
	if status != SnapshotStatusAborting {
		t.Errorf("returned status = %q, want aborting", status)
	}
	// No worker is behind this seeded row, so nothing finalizes it: the raw
	// row stays at the flip.
	got, err := store.GetSnapshot(ctx, pending.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if got.Status != SnapshotStatusAborting {
		t.Errorf("stored status = %q, want aborting", got.Status)
	}
}

func TestAgent_AbortAction_GatedOnCapabilities(t *testing.T) {
	// Verify the abort companion action is only registered when the
	// store implements SnapshotSubscriber. The getSnapshot action is
	// registered regardless.
	t.Run("aborter capability → both registered", func(t *testing.T) {
		reg := newTestRegistry(t)
		store := newTestInMemStore[testState]() // implements SnapshotSubscriber
		DefineCustomAgent(reg, "fullCaps",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, nil
			},
			WithSessionStore(store),
		)
		getAction := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
			reg, genkit.ActionTypeAgentSnapshot, "fullCaps")
		if getAction == nil {
			t.Error("getSnapshot action should be registered")
		}
		abortAction := resolveTestAction[*AgentAbortRequest, *AgentAbortResponse, struct{}](
			reg, genkit.ActionTypeAgentAbort, "fullCaps")
		if abortAction == nil {
			t.Error("abort action should be registered when store implements SnapshotSubscriber")
		}
	})

	t.Run("no aborter capability → abort not registered", func(t *testing.T) {
		reg := newTestRegistry(t)
		DefineCustomAgent(reg, "minCaps",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, nil
			},
			WithSessionStore[testState](minimalStore[testState]{}),
		)
		getAction := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
			reg, genkit.ActionTypeAgentSnapshot, "minCaps")
		if getAction == nil {
			t.Error("getSnapshot action should be registered even when store lacks SnapshotSubscriber")
		}
		// Waiting needs no subscription: without one it re-reads the row.
		waitAction := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
			reg, genkit.ActionTypeAgentWait, "minCaps")
		if waitAction == nil {
			t.Error("waitForSnapshot action should be registered even when store lacks SnapshotSubscriber")
		}
		abortAction := resolveTestAction[*AgentAbortRequest, *AgentAbortResponse, struct{}](
			reg, genkit.ActionTypeAgentAbort, "minCaps")
		if abortAction != nil {
			t.Error("abort action should NOT be registered when store lacks SnapshotSubscriber")
		}
	})
}

func TestAgent_AbortAction_NotFound(t *testing.T) {
	// The store's "not found" sentinel (empty status, nil error) must
	// surface as a NOT_FOUND *status.Error on the abort companion
	// action so callers (Dev UI, remote clients) see a proper status.
	reg := newTestRegistry(t)
	DefineCustomAgent(reg, "missingFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, nil
		},
		WithSessionStore(newTestInMemStore[testState]()),
	)

	abortAction := resolveTestAction[*AgentAbortRequest, *AgentAbortResponse, struct{}](
		reg, genkit.ActionTypeAgentAbort, "missingFlow")
	if abortAction == nil {
		t.Fatal("abort action should be registered")
	}

	_, err := abortAction.Run(context.Background(), &AgentAbortRequest{SnapshotID: "no-such-snap"}, nil)
	if err == nil {
		t.Fatal("expected error for missing snapshot, got nil")
	}
	var ge *status.Error
	if !errors.As(err, &ge) {
		t.Fatalf("expected *status.Error, got %T: %v", err, err)
	}
	if ge.Status != status.NotFound {
		t.Errorf("status = %q, want %q", ge.Status, status.NotFound)
	}
}

func TestAbortPendingSnapshot_AtomicAndIdempotent(t *testing.T) {
	// Aborting is an ordinary SaveSnapshot flip (abortPendingSnapshot); this
	// exercises its CAS semantics against the store's atomic read-mutate-write.
	ctx := context.Background()
	store := newTestInMemStore[testState]()

	// Abort on missing snapshot returns empty status, no error.
	if status, err := abortPendingSnapshot(ctx, store, "nope"); err != nil || status != "" {
		t.Fatalf("abort(missing) = %q, %v; want \"\", nil", status, err)
	}

	// Pending → aborted, UpdatedAt advances (verified via GetSnapshot).
	seedNow := time.Now()
	pending, err := store.SaveSnapshot(ctx, "snap-cas",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				Status:    SnapshotStatusPending,
				CreatedAt: seedNow,
				UpdatedAt: seedNow,
			}, nil
		})
	if err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}
	time.Sleep(time.Millisecond) // ensure measurable UpdatedAt delta
	status, err := abortPendingSnapshot(ctx, store, "snap-cas")
	if err != nil {
		t.Fatalf("abort: %v", err)
	}
	if status != SnapshotStatusAborting {
		t.Errorf("status after first abort = %q, want aborting", status)
	}
	afterFirst, err := store.GetSnapshot(ctx, "snap-cas")
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if !afterFirst.UpdatedAt.After(pending.UpdatedAt) {
		t.Errorf("UpdatedAt did not advance: %v vs %v", afterFirst.UpdatedAt, pending.UpdatedAt)
	}

	// Idempotent: a second abort on the aborting row returns aborting, no
	// error, no further mutation.
	firstUpdate := afterFirst.UpdatedAt
	status2, err := abortPendingSnapshot(ctx, store, "snap-cas")
	if err != nil {
		t.Fatalf("abort (second): %v", err)
	}
	if status2 != SnapshotStatusAborting {
		t.Errorf("status after second abort = %q, want aborting", status2)
	}
	afterSecond, err := store.GetSnapshot(ctx, "snap-cas")
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if !afterSecond.UpdatedAt.Equal(firstUpdate) {
		t.Errorf("UpdatedAt advanced on idempotent abort: %v vs %v", afterSecond.UpdatedAt, firstUpdate)
	}

	// Abort on terminal status is a no-op that returns the existing status.
	if _, err := store.SaveSnapshot(ctx, "snap-complete",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				Status: SnapshotStatusCompleted,
			}, nil
		}); err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}
	status3, err := abortPendingSnapshot(ctx, store, "snap-complete")
	if err != nil {
		t.Fatalf("abort on complete: %v", err)
	}
	if status3 != SnapshotStatusCompleted {
		t.Errorf("abort on complete returned status=%q, want completed", status3)
	}
}

// declinedSaveStore wraps the test store and signals the first SaveSnapshot
// call whose mutator declined to write (returned nil), the one kind of write a
// test cannot otherwise observe: nothing in the row changes.
type declinedSaveStore[State any] struct {
	*testInMemStore[State]
	declined chan struct{}
	once     sync.Once
}

func TestAgent_Detach_FinalizeLeavesSettledRow(t *testing.T) {
	// A writer other than the runtime lands a terminal status on the pending
	// row while fn is still running. The subscriber treats it as a stop, and
	// the finalize that follows leaves the row as that writer settled it: a
	// settled row describes itself, whatever the run went on to do.
	store := &declinedSaveStore[testState]{testInMemStore: newTestInMemStore[testState](), declined: make(chan struct{})}
	fnRelease := make(chan struct{})
	entered := make(chan struct{})

	af := DefineCustomAgent(newTestRegistry(t), "finalizeLeavesSettled",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				close(entered)
				<-fnRelease
				// Return cleanly without observing ctx: on a row still in
				// flight, this is what the finalize would land as completed.
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(t.Context())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)
	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	<-entered
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}

	// The foreign write: aborted landed directly, carrying no state.
	settleSnapshot(t, store, out.SnapshotID, SnapshotStatusAborted)
	settled, err := store.GetSnapshot(t.Context(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	close(fnRelease)

	// The finalize is the only writer that declines on this row inside the
	// window: a heartbeat would too, but it beats every 30s and stops before
	// the finalize. A write that changed the row shows up in the read below.
	select {
	case <-store.declined:
	case <-time.After(2 * time.Second):
		t.Fatalf("finalize did not attempt its write on %q", out.SnapshotID)
	}
	got, err := store.GetSnapshot(t.Context(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if got.Status != SnapshotStatusAborted || got.State != nil || !got.UpdatedAt.Equal(settled.UpdatedAt) {
		t.Errorf("finalize rewrote the settled row: status=%q state=%v updatedAt=%v, want the foreign write (aborted, no state, %v)",
			got.Status, got.State, got.UpdatedAt, settled.UpdatedAt)
	}
}

func TestAgent_Abort_NoOpOnTerminal(t *testing.T) {
	// Calling abortPendingSnapshot on an already-terminal snapshot is a no-op
	// that returns the existing status.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "abortNoop",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	ctx := context.Background()
	out, err := af.RunText(ctx, "hi")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}

	status, err := abortPendingSnapshot(ctx, store, out.SnapshotID)
	if err != nil {
		t.Fatalf("abortPendingSnapshot: %v", err)
	}
	if status != SnapshotStatusCompleted {
		t.Errorf("expected status=%q (existing terminal), got %q", SnapshotStatusCompleted, status)
	}

	// Confirm the store snapshot was not flipped.
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.Status != SnapshotStatusCompleted {
		t.Errorf("snapshot status = %q after abort-on-terminal, want completed", snap.Status)
	}
}

// TestAgent_Detach_BackgroundWorkSurvivesActionReturn verifies that the
// detached background work's context stays alive after the invocation
// returns the detached output and the framework releases the action
// context. The regression this guards: the pre-detach watcher that
// mirrors the client context could observe both its wake conditions
// (client context released, detach landed) at once and randomly pick the
// cancel arm, killing the background work. The race is scheduler-driven,
// so the test stacks iterations with a settle window; under
// single-threaded scheduling (GOMAXPROCS=1) the regression trips within
// a few iterations.
func TestAgent_Detach_BackgroundWorkSurvivesActionReturn(t *testing.T) {
	ctx := context.Background()
	for i := 0; i < 20; i++ {
		reg := newTestRegistry(t)
		store := newTestInMemStore[testState]()
		release := make(chan struct{})
		fnSaw := make(chan string, 1)

		af := DefineCustomAgent(reg, "detachSurviveFlow",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					select {
					case <-release:
						fnSaw <- "release"
					case <-ctx.Done():
						fnSaw <- "ctx"
					}
					return nil, nil
				})
			},
			WithSessionStore(store),
		)

		conn, err := af.Connect(ctx)
		if err != nil {
			t.Fatalf("iteration %d: Connect: %v", i, err)
		}
		drainInBackground(conn)
		if err := conn.SendText("go"); err != nil {
			t.Fatalf("iteration %d: SendText: %v", i, err)
		}
		if err := conn.Detach(); err != nil {
			t.Fatalf("iteration %d: Detach: %v", i, err)
		}
		out, err := conn.Output()
		if err != nil {
			t.Fatalf("iteration %d: Output: %v", i, err)
		}

		// The action has returned, so the framework's release of the
		// action context is imminent or done. Give a wrongly-cancelling
		// watcher time to land before letting the turn proceed.
		time.Sleep(20 * time.Millisecond)
		close(release)
		if saw := <-fnSaw; saw != "release" {
			t.Fatalf("iteration %d: detached background work saw its context cancelled", i)
		}
		// Wait out the finalizer so the iteration's goroutines wind down.
		waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status == SnapshotStatusCompleted
		})
	}
}

// TestAgent_Detach_FinishReasons covers the three detach outcomes: the output
// returned to the detaching client always reports "detached", while the
// persisted snapshot records how the background work actually ended
// (completed -> last turn's reason, failed, or aborted).
func TestAgent_Detach_FinishReasons(t *testing.T) {
	t.Run("complete", func(t *testing.T) {
		reg := newTestRegistry(t)
		store := newTestInMemStore[testState]()
		release := make(chan struct{})
		entered := make(chan struct{})

		af := DefineCustomAgent(reg, "detachReasonComplete",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					select {
					case entered <- struct{}{}:
					case <-ctx.Done():
					}
					<-release
					sess.AddMessages(genkit.NewModelTextMessage("done"))
					return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
				})
			},
			WithSessionStore(store),
		)

		conn, err := af.Connect(context.Background())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "go")
		if err := conn.Detach(); err != nil {
			t.Fatalf("Detach: %v", err)
		}
		<-entered

		out, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if out.FinishReason != AgentFinishReasonDetached {
			t.Errorf("AgentOutput.FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonDetached)
		}

		close(release)
		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status == SnapshotStatusCompleted
		})
		if snap.FinishReason != AgentFinishReasonStop {
			t.Errorf("finalized snapshot.FinishReason = %q, want %q", snap.FinishReason, AgentFinishReasonStop)
		}
	})

	t.Run("failed", func(t *testing.T) {
		reg := newTestRegistry(t)
		store := newTestInMemStore[testState]()
		release := make(chan struct{})
		entered := make(chan struct{})

		af := DefineCustomAgent(reg, "detachReasonFailed",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					select {
					case entered <- struct{}{}:
					case <-time.After(time.Second):
					}
					<-release
					return nil, errors.New("kaboom")
				})
			},
			WithSessionStore(store),
		)

		conn, err := af.Connect(context.Background())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "go")
		if err := conn.Detach(); err != nil {
			t.Fatalf("Detach: %v", err)
		}
		<-entered

		out, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if out.FinishReason != AgentFinishReasonDetached {
			t.Errorf("AgentOutput.FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonDetached)
		}

		close(release)
		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status == SnapshotStatusFailed
		})
		if snap.FinishReason != AgentFinishReasonFailed {
			t.Errorf("finalized snapshot.FinishReason = %q, want %q", snap.FinishReason, AgentFinishReasonFailed)
		}
	})

	t.Run("aborted", func(t *testing.T) {
		reg := newTestRegistry(t)
		store := newTestInMemStore[testState]()
		entered := make(chan struct{})

		af := DefineCustomAgent(reg, "detachReasonAborted",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					select {
					case entered <- struct{}{}:
					case <-time.After(time.Second):
					}
					<-ctx.Done()
					return nil, ctx.Err()
				})
			},
			WithSessionStore(store),
		)

		conn, err := af.Connect(context.Background())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		drainInBackground(conn)
		sendText(t, conn, "go")
		if err := conn.Detach(); err != nil {
			t.Fatalf("Detach: %v", err)
		}
		<-entered

		out, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if _, err := abortPendingSnapshot(context.Background(), store, out.SnapshotID); err != nil {
			t.Fatalf("abortPendingSnapshot: %v", err)
		}
		// abortPendingSnapshot flips status=aborted (finishReason still empty); the
		// finalizer then annotates the row with finishReason=aborted. Wait
		// for that second write rather than the bare status flip.
		snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
			return s.Status == SnapshotStatusAborted && s.FinishReason == AgentFinishReasonAborted
		})
		if snap.Status != SnapshotStatusAborted {
			t.Errorf("finalized snapshot.Status = %q, want %q", snap.Status, SnapshotStatusAborted)
		}
	})
}

// TestAgent_Detach_CompletedHonorsResultOverride verifies the detach finalizer
// applies an AgentResult.FinishReason override on clean success, matching the
// synchronous path (the override does not leak into the failed/aborted cases,
// which are covered by TestAgent_Detach_FinishReasons).
func TestAgent_Detach_CompletedHonorsResultOverride(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	release := make(chan struct{})
	entered := make(chan struct{})

	af := DefineCustomAgent(reg, "detachOverride",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				select {
				case entered <- struct{}{}:
				case <-ctx.Done():
				}
				<-release
				sess.AddMessages(genkit.NewModelTextMessage("done"))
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

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)
	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	<-entered

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonDetached {
		t.Errorf("AgentOutput.FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonDetached)
	}

	close(release)
	snap := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
	if snap.FinishReason != AgentFinishReasonOther {
		t.Errorf("finalized snapshot.FinishReason = %q, want %q (AgentResult override)", snap.FinishReason, AgentFinishReasonOther)
	}
}

func TestAgent_Detach_AssignsSessionID(t *testing.T) {
	// A detach on a fresh conversation carries the runtime-assigned session
	// ID on the pending row; the detached output reports it and the
	// finalized row keeps it.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	release := make(chan struct{})
	entered := make(chan struct{})
	af := DefineCustomAgent(reg, "detachSessionFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				select {
				case entered <- struct{}{}:
				case <-ctx.Done():
				}
				<-release
				sess.AddMessages(genkit.NewModelTextMessage("finished"))
				return nil, nil
			})
		},
		WithSessionStore(store),
	)

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)
	sendText(t, conn, "go")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	<-entered

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SessionID == "" {
		t.Fatal("expected session ID on detached output")
	}
	pending, err := store.GetSnapshot(context.Background(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if pending.SessionID != out.SessionID {
		t.Errorf("pending row SessionID = %q, want %q", pending.SessionID, out.SessionID)
	}

	close(release)
	final := waitForSnapshot(t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
	if final.SessionID != out.SessionID {
		t.Errorf("finalized row SessionID = %q, want %q", final.SessionID, out.SessionID)
	}
}

// blockingSaveStore wraps testInMemStore so a test can hold the first
// SaveSnapshot call open: the agent's turn-end write blocks until release
// is closed, modeling a slow store at the exact moment a detach lands.
type blockingSaveStore[State any] struct {
	*testInMemStore[State]
	entered chan struct{}
	release chan struct{}
	once    sync.Once
}

func newBlockingSaveStore[State any]() *blockingSaveStore[State] {
	return &blockingSaveStore[State]{
		testInMemStore: newTestInMemStore[State](),
		entered:        make(chan struct{}),
		release:        make(chan struct{}),
	}
}

func TestAgent_Detach_WaitsForInFlightTurnSnapshot(t *testing.T) {
	// A detach that lands while a turn-end snapshot write is still in
	// flight must wait for it: the pending row chains off the just-written
	// row instead of becoming its sibling (which would fork the session and
	// permanently break resume-by-session-ID), and the conversation stays
	// in one session.
	reg := newTestRegistry(t)
	store := newBlockingSaveStore[testState]()
	af := defineLastGoodTestAgent(reg, "detachMidWrite", WithSessionStore[testState](store))

	conn, err := af.Connect(context.Background())
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)
	sendText(t, conn, "one")
	// Wait until the turn-end snapshot write is in flight, then detach
	// while it is still blocked inside the store.
	<-store.entered
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	close(store.release)

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonDetached {
		t.Fatalf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonDetached)
	}

	final := waitForSnapshot[testState](t, store, out.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})

	// Find the turn-end row (the only row besides the detach row).
	var turnRowID, turnRowSession string
	others := 0
	store.testInMemStore.mu.RLock()
	for _, r := range store.testInMemStore.snapshots {
		if r.SnapshotID == out.SnapshotID {
			continue
		}
		others++
		turnRowID, turnRowSession = r.SnapshotID, r.SessionID
	}
	store.testInMemStore.mu.RUnlock()
	if others != 1 {
		t.Fatalf("expected exactly one turn-end row besides the detach row, got %d", others)
	}
	if final.ParentID != turnRowID {
		t.Errorf("detach row ParentID = %q, want turn-end row %q (a sibling row forks the session)", final.ParentID, turnRowID)
	}
	if final.SessionID != out.SessionID || turnRowSession != out.SessionID {
		t.Errorf("conversation split across sessions: turn=%q detach=%q output=%q", turnRowSession, final.SessionID, out.SessionID)
	}
	// The session stays linear and resolves to the finalized detach row.
	tip, err := store.GetLatestSnapshot(context.Background(), out.SessionID)
	if err != nil {
		t.Fatalf("GetLatestSnapshot: %v", err)
	}
	if tip == nil || tip.SnapshotID != out.SnapshotID {
		t.Errorf("session tip = %+v, want %q", tip, out.SnapshotID)
	}
}

// TestDetachIntake_SkipsNilInputs covers nil inputs that bypass the typed
// Send API (e.g. a JSON null decoded by a transport): the intake must drop
// them rather than crash its reader goroutine or end the stream early.
func TestDetachIntake_SkipsNilInputs(t *testing.T) {
	t.Run("read path", func(t *testing.T) {
		src := make(chan *AgentInput, 4)
		src <- nil
		src <- &AgentInput{Message: genkit.NewUserTextMessage("one")}
		src <- nil
		close(src)

		intake := startDetachIntake(src, func() {})
		defer intake.stopAndWait()

		var got []string
		for in := range intake.out() {
			got = append(got, in.Message.Text())
			intake.releaseForward()
		}
		if !slices.Equal(got, []string{"one"}) {
			t.Errorf("expected [one], got %v", got)
		}
	})

	t.Run("detach drain path", func(t *testing.T) {
		src := make(chan *AgentInput, 4)
		src <- &AgentInput{Detach: true, Message: genkit.NewUserTextMessage("final")}
		src <- nil
		src <- &AgentInput{Message: genkit.NewUserTextMessage("two")}
		close(src)

		intake := startDetachIntake(src, func() {})
		defer intake.stopAndWait()
		go func() { <-intake.detachSignal() }()

		var got []string
		for in := range intake.out() {
			got = append(got, in.Message.Text())
			intake.releaseForward()
		}
		if !slices.Equal(got, []string{"final", "two"}) {
			t.Errorf("expected [final two], got %v", got)
		}
	})
}

// TestAgent_ClientCancelMidStream reproduces an invocation hang: fn
// returns nil (the closed input stream ended sess.Run cleanly) while its
// last accepted chunk is still in the router's hands, parked on the full
// stream buffer, and the client then cancels instead of draining. The
// fn-done success path skips stopAndWait, so the router's forward must
// observe the cancelled action context itself (nothing will drain the
// stream again) for the invocation to resolve, and Output must unblock
// rather than waiting on completion unconditionally.
func TestAgent_ClientCancelMidStream(t *testing.T) {
	for i := range 10 {
		t.Run(fmt.Sprintf("iteration%d", i), func(t *testing.T) {
			reg := newTestRegistry(t)

			af := DefineCustomAgent(reg, "cancelFlow",
				func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
					return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
						resp.SendModelChunk(&genkit.ModelResponseChunk{
							Content: []*genkit.Part{genkit.NewTextPart("step0")},
						})
						resp.SendModelChunk(&genkit.ModelResponseChunk{
							Content: []*genkit.Part{genkit.NewTextPart("step1")},
						})
						return nil, nil
					})
				},
			)

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			conn, err := af.Connect(ctx)
			if err != nil {
				t.Fatalf("Connect failed: %v", err)
			}
			sendText(t, conn, "hello")
			// Close the input side so sess.Run ends cleanly and fn returns
			// nil once its sends are accepted.
			conn.Close()

			// Consume a single chunk: that frees a buffer slot so the fn's
			// remaining sends are accepted and fn returns, leaving the
			// router parked mid-forward on the full stream buffer.
			for range conn.Receive() {
				break
			}
			// Give the agent time to reach that parked state, then cancel
			// instead of draining.
			time.Sleep(50 * time.Millisecond)
			cancel()

			outputDone := make(chan struct{})
			go func() {
				defer close(outputDone)
				conn.Output()
			}()
			select {
			case <-outputDone:
			case <-time.After(10 * time.Second):
				t.Fatal("Output did not return after client cancellation")
			}

			// The invocation itself must also resolve: a wedged router
			// would leave the action goroutine (and its trace span) open
			// forever.
			select {
			case <-conn.Done():
			case <-time.After(10 * time.Second):
				t.Fatal("invocation did not complete after client cancellation")
			}
		})
	}
}

// TestAgent_OutputUnblocksOnCancel covers the caller's escape hatch when
// the agent fn does not observe cancellation: Output must return once the
// connection's context is cancelled instead of blocking on completion
// that may never come.
func TestAgent_OutputUnblocksOnCancel(t *testing.T) {
	reg := newTestRegistry(t)

	block := make(chan struct{})
	t.Cleanup(func() { close(block) }) // let the stubborn fn unwind

	af := DefineCustomAgent(reg, "stubbornFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			<-block // ignores ctx
			return nil, nil
		},
	)

	ctx, cancel := context.WithCancel(context.Background())
	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	cancel()

	type result struct {
		out *AgentOutput[testState]
		err error
	}
	resultCh := make(chan result, 1)
	go func() {
		out, err := conn.Output()
		resultCh <- result{out, err}
	}()

	select {
	case res := <-resultCh:
		if res.err == nil {
			t.Errorf("expected an error from Output after cancellation, got output %+v", res.out)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Output did not return after cancellation; no context escape")
	}
}
