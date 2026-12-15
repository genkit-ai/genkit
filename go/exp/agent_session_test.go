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
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
	"strings"
	"testing"
	"time"
)

func TestAgent_ResumeFromSnapshot(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineCounterAgent(reg, "resumeFlow", WithSessionStore(store))

	// First invocation: create a snapshot.
	conn1, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	sendText(t, conn1, "first message")
	for chunk, err := range conn1.Receive() {
		if err != nil {
			t.Fatalf("Receive error: %v", err)
		}
		if chunk.TurnEnd != nil {
			break
		}
	}
	conn1.Close()
	resp1, err := conn1.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}
	if resp1.SnapshotID == "" {
		t.Fatal("expected snapshot ID from first invocation")
	}

	// Second invocation: resume from snapshot.
	conn2, err := af.Connect(ctx, WithSnapshotID(resp1.SnapshotID))
	if err != nil {
		t.Fatalf("Connect with snapshot failed: %v", err)
	}
	sendTurn(t, conn2, "continued message")
	conn2.Close()
	resp2, err := conn2.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// The new snapshot should reference the previous as parent.
	if resp2.SnapshotID == "" {
		t.Fatal("expected snapshot ID from second invocation")
	}
	snap2, err := store.GetSnapshot(ctx, resp2.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot failed: %v", err)
	}

	// Should have messages from both invocations:
	// first: user + reply (2) + second: user + reply (2) = 4.
	if got := len(snap2.State.Messages); got != 4 {
		t.Errorf("expected 4 messages after resume, got %d", got)
	}
	// Counter should be 2 (1 from first + 1 from second).
	if got := snap2.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2, got %d", got)
	}
	// The parent chain: snap2's parent is a turn-end snapshot from the second invocation,
	// which itself has a parent from the first invocation's final snapshot.
	// We just verify that the parent chain exists (not empty).
	if snap2.ParentID == "" {
		t.Error("expected parent ID on resumed snapshot")
	}
}

func TestAgent_SingleTurnSnapshot(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineCounterAgent(reg, "singleTurnFlow", WithSessionStore(store))

	// Single-turn invocation: exactly 1 snapshot (the turn-end), which the
	// output reuses as its resume point. There is no second invocation-end
	// write.
	response, err := af.RunText(ctx, "hello")
	if err != nil {
		t.Fatalf("RunText failed: %v", err)
	}

	if response.SnapshotID == "" {
		t.Fatal("expected snapshot ID in response")
	}
	if rows := store.snapshotCount(); rows != 1 {
		t.Errorf("expected exactly 1 snapshot (turn-end only), got %d", rows)
	}

	snap, err := store.GetSnapshot(ctx, response.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot failed: %v", err)
	}
	// The turn-end snapshot should have no parent (first and only snapshot).
	if snap.ParentID != "" {
		t.Errorf("expected no parent (single snapshot), got parent %q", snap.ParentID)
	}
}

func TestAgent_MultiTurnSnapshot(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineCounterAgent(reg, "multiDedupFlow", WithSessionStore(store))

	// Multi-turn: one snapshot per turn; the output reuses the last one.
	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	var snapshotIDs []string
	for i := 0; i < 3; i++ {
		sendText(t, conn, fmt.Sprintf("turn %d", i))
		if te := nextTurnEnd(t, conn); te.SnapshotID != "" {
			snapshotIDs = append(snapshotIDs, te.SnapshotID)
		}
	}
	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// Should have 3 turn-end snapshots, one per turn.
	if got := len(snapshotIDs); got != 3 {
		t.Errorf("expected 3 turn-end snapshots, got %d", got)
	}

	// The output snapshot ID should reuse the last turn-end snapshot.
	if response.SnapshotID == "" {
		t.Fatal("expected snapshot ID in response")
	}
	if response.SnapshotID != snapshotIDs[len(snapshotIDs)-1] {
		t.Errorf("expected output snapshot to reuse last turn-end snapshot %q, got %q",
			snapshotIDs[len(snapshotIDs)-1], response.SnapshotID)
	}
}

func TestAgent_PostRunMutationNotSnapshotted(t *testing.T) {
	// Snapshots happen at turn end only. State a custom agent mutates after
	// its turn loop rides on the returned output but is not persisted: the
	// output's snapshot ID is the last turn-end row, which predates the
	// mutation, and no extra row is written.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "postRunMutateFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				sess.UpdateCustom(func(s testState) testState {
					s.Counter = 1
					return s
				})
				return nil, nil
			}); err != nil {
				return nil, err
			}
			// Mutate state after sess.Run returns: rides on the output but is
			// not snapshotted.
			sess.UpdateCustom(func(s testState) testState {
				s.Counter = 99
				return s
			})
			return sess.Result(), nil
		},
		WithSessionStore(store),
	)

	response, err := af.RunText(ctx, "hello")
	if err != nil {
		t.Fatalf("RunText failed: %v", err)
	}
	if response.SnapshotID == "" {
		t.Fatal("expected snapshot ID in response")
	}
	// Exactly one snapshot (the turn-end); the post-loop mutation wrote none.
	if rows := store.snapshotCount(); rows != 1 {
		t.Errorf("expected exactly 1 snapshot (no post-loop write), got %d", rows)
	}

	snap, err := store.GetSnapshot(ctx, response.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot failed: %v", err)
	}
	// The snapshot holds the turn-end state (counter=1), not the post-loop
	// mutation (counter=99).
	if snap.State.Custom.Counter != 1 {
		t.Errorf("expected turn-end counter=1 in snapshot, got %d", snap.State.Custom.Counter)
	}
}

func TestAgent_TurnEnd_CarriesSnapshotID(t *testing.T) {
	// Sanity: each TurnEnd chunk carries the snapshot ID of the turn-end
	// snapshot, and the snapshots themselves are persisted.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "turnEndSnapshotFlow",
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

	var observed []TurnEnd
	for turn := 0; turn < 3; turn++ {
		sendText(t, conn, fmt.Sprintf("turn %d", turn))
		observed = append(observed, *nextTurnEnd(t, conn))
	}
	conn.Close()
	if _, err := conn.Output(); err != nil {
		t.Fatalf("Output: %v", err)
	}

	if got := len(observed); got != 3 {
		t.Fatalf("observed %d TurnEnd chunks, want 3", got)
	}
	for i, te := range observed {
		if te.SnapshotID == "" {
			t.Errorf("TurnEnd[%d].SnapshotID is empty", i)
			continue
		}
		snap, err := store.GetSnapshot(context.Background(), te.SnapshotID)
		if err != nil {
			t.Fatalf("GetSnapshot: %v", err)
		}
		if snap == nil {
			t.Errorf("turn %d: snapshot %q not in store", i, te.SnapshotID)
		}
	}
}

// TestAgent_SnapshotsComeAfterTheirParent checks that each new snapshot is
// created at least a millisecond after its parent, even when the parent's
// CreatedAt is ahead of this clock, so a row never ties with its parent at the
// millisecond precision stores keep and GetLatestSnapshot finds the newest row.
func TestAgent_SnapshotsComeAfterTheirParent(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineCounterAgent(reg, "snapshotsAfterParent", WithSessionStore(store))
	ctx := context.Background()

	ahead := time.Now().Add(time.Hour)
	if _, err := store.SaveSnapshot(ctx, "seed", func(*SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{SessionID: "sess", Status: SnapshotStatusCompleted,
			State: &SessionState[testState]{}, CreatedAt: ahead, UpdatedAt: ahead}, nil
	}); err != nil {
		t.Fatalf("seed: %v", err)
	}
	turn, err := af.RunText(ctx, "turn", WithSnapshotID("seed"))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	conn, err := af.Connect(ctx, WithSnapshotID(turn.SnapshotID))
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)
	sendText(t, conn, "detached turn")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	pending, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	waitForSnapshot(t, store, pending.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})

	parentAt := ahead
	for _, id := range []string{turn.SnapshotID, pending.SnapshotID} {
		snap, err := store.GetSnapshot(ctx, id)
		if err != nil || snap == nil {
			t.Fatalf("GetSnapshot(%s) = (%v, %v)", id, snap, err)
		}
		if snap.CreatedAt.Before(parentAt.Add(time.Millisecond)) {
			t.Errorf("snapshot %s created at %v, want at least a millisecond after its parent's %v", id, snap.CreatedAt, parentAt)
		}
		parentAt = snap.CreatedAt
	}
	if latest, err := store.GetLatestSnapshot(ctx, "sess"); err != nil || latest == nil || latest.SnapshotID != pending.SnapshotID {
		t.Errorf("GetLatestSnapshot = (%v, %v), want the detached run's row %s", latest, err, pending.SnapshotID)
	}
}

// getSnapshotViaAction invokes the agent's getSnapshot companion action the
// way a remote client (or the Dev UI) would. Unlike a direct store read it
// resolves compute-on-read status such as expired.
func getSnapshotViaAction[State any](t *testing.T, reg *genkit.Genkit, agentName, snapshotID string) *SessionSnapshot[State] {
	t.Helper()
	action := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[State], struct{}](
		reg, action.TypeAgentSnapshot, agentName)
	if action == nil {
		t.Fatalf("getSnapshot action not registered for %q", agentName)
	}
	resp, err := action.Run(context.Background(), &GetSnapshotRequest{SnapshotID: snapshotID}, nil)
	if err != nil {
		t.Fatalf("getSnapshot action: %v", err)
	}
	return resp
}

func TestAgent_GetSnapshotAction_StaleHeartbeatReportsExpired(t *testing.T) {
	// An orphaned pending snapshot (heartbeat older than the expiry timeout) is
	// surfaced as expired on read, while the raw store row stays pending:
	// compute-on-read never writes the expired status back.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	defineNoopHeartbeatAgent(t, reg, "heartbeatExpired", store)

	stale := time.Now().Add(-2 * defaultHeartbeatTimeout)
	id := savePendingWithHeartbeat(t, store, "sess-expired", &stale)

	raw, err := store.GetSnapshot(context.Background(), id)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if raw.Status != SnapshotStatusPending {
		t.Errorf("raw store status = %q, want %q (compute-on-read must not write back)", raw.Status, SnapshotStatusPending)
	}

	viaAction := getSnapshotViaAction[testState](t, reg, "heartbeatExpired", id)
	if viaAction.Status != SnapshotStatusExpired {
		t.Errorf("getSnapshot status = %q, want %q", viaAction.Status, SnapshotStatusExpired)
	}
}

func TestAgent_GetSnapshotAction_FreshHeartbeatStaysPending(t *testing.T) {
	// A pending snapshot whose heartbeat is fresh is reported as pending: its
	// worker is presumed alive.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	defineNoopHeartbeatAgent(t, reg, "heartbeatFresh", store)

	fresh := time.Now()
	id := savePendingWithHeartbeat(t, store, "sess-fresh", &fresh)

	viaAction := getSnapshotViaAction[testState](t, reg, "heartbeatFresh", id)
	if viaAction.Status != SnapshotStatusPending {
		t.Errorf("getSnapshot status = %q, want %q", viaAction.Status, SnapshotStatusPending)
	}
}

func TestAgent_GetSnapshotAction_NoHeartbeatStaysPending(t *testing.T) {
	// A pending snapshot that has not written a first heartbeat yet is not
	// expired: the beat may simply not have fired.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	defineNoopHeartbeatAgent(t, reg, "heartbeatNone", store)

	id := savePendingWithHeartbeat(t, store, "sess-noheartbeat", nil)

	viaAction := getSnapshotViaAction[testState](t, reg, "heartbeatNone", id)
	if viaAction.Status != SnapshotStatusPending {
		t.Errorf("getSnapshot status = %q, want %q", viaAction.Status, SnapshotStatusPending)
	}
}

func TestAgent_ResumeFromErrorSnapshot_Allowed(t *testing.T) {
	// A failed row is a resume point, not a dead end: its state is what the
	// turn committed, and whether the recorded error is worth another attempt
	// is the caller's call.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	erroredID := "errored-456"
	if _, err := store.SaveSnapshot(context.Background(), erroredID,
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				Status: SnapshotStatusFailed,
				Error: &status.Error{
					Status:  status.Internal,
					Message: "underlying failure",
				},
				State: &SessionState[testState]{
					Custom: testState{Counter: 7},
				},
			}, nil
		}); err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}

	var resumed testState
	af := DefineCustomAgent(reg, "resumeErrored",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			resumed = sess.State().Custom
			return nil, nil
		},
		WithSessionStore(store),
	)

	out, err := af.RunText(context.Background(), "hi", WithSnapshotID(erroredID))
	if err != nil {
		t.Fatalf("resume from the failed snapshot: %v", err)
	}
	if out.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("resumed invocation failed: %+v", out.Error)
	}
	if resumed.Counter != 7 {
		t.Errorf("resumed counter = %d, want the failed row's committed state (7)", resumed.Counter)
	}
}

func TestAgent_GetSnapshotAction_ReturnsTransformedState(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	// Transform that scrubs a specific word from all messages. It also
	// (incorrectly) drops the framework-owned session ID, which the
	// action must re-stamp on the way out.
	transform := func(_ context.Context, s *SessionState[testState]) (*SessionState[testState], error) {
		for _, msg := range s.Messages {
			for _, p := range msg.Content {
				if p.Text != "" {
					p.Text = strings.ReplaceAll(p.Text, "secret", "[REDACTED]")
				}
			}
		}
		s.SessionID = ""
		return s, nil
	}

	af := DefineCustomAgent(reg, "transformedFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("the secret is out"))
				return nil, nil
			})
		},
		WithSessionStore(store),
		WithStateTransform[testState](transform),
	)

	ctx := context.Background()
	out, err := af.RunText(ctx, "tell me the secret")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}

	// Transform is action-layer behavior: invoke the registered action
	// directly the way a non-Go client would.
	action := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
		reg, action.TypeAgentSnapshot, "transformedFlow")
	if action == nil {
		t.Fatal("getSnapshot action not registered")
	}
	resp, err := action.Run(ctx, &GetSnapshotRequest{SnapshotID: out.SnapshotID}, nil)
	if err != nil {
		t.Fatalf("getSnapshot action: %v", err)
	}
	if resp.SnapshotID != out.SnapshotID {
		t.Errorf("SnapshotID mismatch: got %q want %q", resp.SnapshotID, out.SnapshotID)
	}
	if resp.Status != SnapshotStatusCompleted {
		t.Errorf("expected status=completed, got %q", resp.Status)
	}
	if resp.State == nil {
		t.Fatal("expected state in response")
	}
	// Both messages should be redacted: user message (from input) and model reply.
	for i, msg := range resp.State.Messages {
		for _, p := range msg.Content {
			if strings.Contains(p.Text, "secret") {
				t.Errorf("message %d still contains 'secret': %q", i, p.Text)
			}
		}
	}
	// The transform dropped the state-carried session ID; the action
	// re-stamps it from the row so outbound state stays self-describing.
	if resp.State.SessionID != resp.SessionID {
		t.Errorf("state-carried session ID = %q, want re-stamped %q", resp.State.SessionID, resp.SessionID)
	}

	// The stored snapshot must remain untransformed so the flow can be
	// resumed faithfully.
	stored, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot direct: %v", err)
	}
	foundRaw := false
	for _, msg := range stored.State.Messages {
		for _, p := range msg.Content {
			if strings.Contains(p.Text, "secret") {
				foundRaw = true
			}
		}
	}
	if !foundRaw {
		t.Error("expected stored snapshot to retain the original 'secret' text")
	}
}

// TestAgent_GetSnapshot_FacadeTransformsRawStoreDoesNot is the crux of the
// agent-as-facade design: reads through the agent apply the configured
// [WithStateTransform], while a direct store read returns raw state. A caller
// that reaches past the agent into the store therefore sees unredacted data,
// which is exactly why GetSnapshot/GetLatestSnapshot live on the agent.
func TestAgent_GetSnapshot_FacadeTransformsRawStoreDoesNot(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	transform := func(_ context.Context, s *SessionState[testState]) (*SessionState[testState], error) {
		for _, msg := range s.Messages {
			for _, p := range msg.Content {
				if p.Text != "" {
					p.Text = strings.ReplaceAll(p.Text, "secret", "[REDACTED]")
				}
			}
		}
		return s, nil
	}

	af := DefineCustomAgent(reg, "facadeTransform",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("the secret is out"))
				return nil, nil
			})
		},
		WithSessionStore(store),
		WithStateTransform[testState](transform),
	)

	ctx := context.Background()
	out, err := af.RunText(ctx, "tell me the secret")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}

	hasSecret := func(snap *SessionSnapshot[testState]) bool {
		for _, msg := range snap.State.Messages {
			for _, p := range msg.Content {
				if strings.Contains(p.Text, "secret") {
					return true
				}
			}
		}
		return false
	}

	// Through the agent: transformed (redacted).
	viaAgent, err := af.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("agent.GetSnapshot: %v", err)
	}
	if hasSecret(viaAgent) {
		t.Error("agent.GetSnapshot returned untransformed state (found 'secret')")
	}

	// GetLatestSnapshot resolves the same row by session and also transforms.
	viaLatest, err := af.GetLatestSnapshot(ctx, out.SessionID)
	if err != nil {
		t.Fatalf("agent.GetLatestSnapshot: %v", err)
	}
	if viaLatest.SnapshotID != out.SnapshotID {
		t.Errorf("GetLatestSnapshot id = %q, want %q", viaLatest.SnapshotID, out.SnapshotID)
	}
	if hasSecret(viaLatest) {
		t.Error("agent.GetLatestSnapshot returned untransformed state (found 'secret')")
	}

	// Directly via the store: raw, untransformed. This contrast is the point.
	raw, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("store.GetSnapshot: %v", err)
	}
	if !hasSecret(raw) {
		t.Error("raw store.GetSnapshot should retain the original 'secret' text")
	}
}

// TestAgent_SnapshotFacade_Errors covers the guard rails on the agent facade:
// a client-managed agent has no store, and empty IDs / missing rows are
// rejected before touching the store.
func TestAgent_SnapshotFacade_Errors(t *testing.T) {
	reg := newTestRegistry(t)
	ctx := context.Background()

	// Client-managed agent (no store): every facade method is FAILED_PRECONDITION.
	client := defineCounterAgent(reg, "facadeClient")
	_, e1 := client.GetSnapshot(ctx, "x")
	assertGenkitStatus(t, e1, status.FailedPrecondition, "client GetSnapshot")
	_, e2 := client.GetLatestSnapshot(ctx, "x")
	assertGenkitStatus(t, e2, status.FailedPrecondition, "client GetLatestSnapshot")
	_, e3 := client.Abort(ctx, "x")
	assertGenkitStatus(t, e3, status.FailedPrecondition, "client abortPendingSnapshot")

	// Server-managed agent: empty IDs are INVALID_ARGUMENT, missing rows NOT_FOUND.
	store := newTestInMemStore[testState]()
	server := defineCounterAgent(reg, "facadeServer", WithSessionStore(store))
	_, e4 := server.GetSnapshot(ctx, "")
	assertGenkitStatus(t, e4, status.InvalidArgument, "empty GetSnapshot")
	_, e5 := server.GetLatestSnapshot(ctx, "")
	assertGenkitStatus(t, e5, status.InvalidArgument, "empty GetLatestSnapshot")
	_, e6 := server.Abort(ctx, "")
	assertGenkitStatus(t, e6, status.InvalidArgument, "empty abortPendingSnapshot")
	_, e7 := server.GetSnapshot(ctx, "missing")
	assertGenkitStatus(t, e7, status.NotFound, "missing GetSnapshot")
}

// TestAgent_GetSnapshotAction_ReturnsFinishReason verifies the remote
// getSnapshot companion action surfaces the persisted finish reason, so a
// non-Go client or the Dev UI polling a detached/background invocation can
// report how it ended without re-deriving it from the messages.
func TestAgent_GetSnapshotAction_ReturnsFinishReason(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "finishReasonActionFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("done"))
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			})
		},
		WithSessionStore(store),
	)

	ctx := context.Background()
	out, err := af.RunText(ctx, "hi")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}

	action := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
		reg, action.TypeAgentSnapshot, "finishReasonActionFlow")
	if action == nil {
		t.Fatal("getSnapshot action not registered")
	}
	resp, err := action.Run(ctx, &GetSnapshotRequest{SnapshotID: out.SnapshotID}, nil)
	if err != nil {
		t.Fatalf("getSnapshot action: %v", err)
	}
	if resp.FinishReason != AgentFinishReasonStop {
		t.Errorf("getSnapshot FinishReason = %q, want %q", resp.FinishReason, AgentFinishReasonStop)
	}
}

// TestAgent_GetSnapshotAction_BySessionID verifies the getSnapshot companion
// action's session-ID modes: fetching the session's latest snapshot (whatever
// its status, the way a reconnecting client observes a session), composing
// with a snapshot ID as an integrity assertion, and the argument-validation
// edges.
func TestAgent_GetSnapshotAction_BySessionID(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "getBySessionFlow", WithSessionStore(store))

	ctx := context.Background()
	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	out2, err := af.RunText(ctx, "second", WithSessionID(out1.SessionID))
	if err != nil {
		t.Fatalf("RunText resume: %v", err)
	}

	action := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
		reg, action.TypeAgentSnapshot, "getBySessionFlow")
	if action == nil {
		t.Fatal("getSnapshot action not registered")
	}

	// sessionId alone resolves the session's latest snapshot (the second turn).
	resp, err := action.Run(ctx, &GetSnapshotRequest{SessionID: out1.SessionID}, nil)
	if err != nil {
		t.Fatalf("getSnapshot by sessionId: %v", err)
	}
	if resp.SnapshotID != out2.SnapshotID {
		t.Errorf("latest snapshot = %q, want most recent %q", resp.SnapshotID, out2.SnapshotID)
	}

	// sessionId + matching snapshotId returns that exact snapshot.
	resp, err = action.Run(ctx, &GetSnapshotRequest{SessionID: out1.SessionID, SnapshotID: out1.SnapshotID}, nil)
	if err != nil {
		t.Fatalf("getSnapshot by snapshotId+sessionId: %v", err)
	}
	if resp.SnapshotID != out1.SnapshotID {
		t.Errorf("snapshot = %q, want %q", resp.SnapshotID, out1.SnapshotID)
	}

	// A snapshotId whose session does not match the asserted sessionId is rejected.
	if _, err := action.Run(ctx, &GetSnapshotRequest{SessionID: "other-session", SnapshotID: out1.SnapshotID}, nil); err == nil {
		t.Fatal("expected snapshot/session mismatch to be rejected")
	} else if ge := status.Convert(err); ge.Status != status.InvalidArgument {
		t.Errorf("mismatch status = %q, want INVALID_ARGUMENT (err: %v)", ge.Status, err)
	}

	// Neither field set is rejected.
	if _, err := action.Run(ctx, &GetSnapshotRequest{}, nil); err == nil {
		t.Fatal("expected empty request to be rejected")
	} else if ge := status.Convert(err); ge.Status != status.InvalidArgument {
		t.Errorf("empty-request status = %q, want INVALID_ARGUMENT (err: %v)", ge.Status, err)
	}

	// An unknown session resolves to no snapshot (NOT_FOUND).
	if _, err := action.Run(ctx, &GetSnapshotRequest{SessionID: "no-such-session"}, nil); err == nil {
		t.Fatal("expected NOT_FOUND for unknown session")
	} else if ge := status.Convert(err); ge.Status != status.NotFound {
		t.Errorf("unknown-session status = %q, want NOT_FOUND (err: %v)", ge.Status, err)
	}

	// The session-ID lookup returns the latest row whatever its status, so a
	// reconnecting client can observe a failed/pending tip (unlike resume,
	// which rejects it).
	tip, err := store.GetSnapshot(ctx, out2.SnapshotID)
	if err != nil || tip == nil {
		t.Fatalf("GetSnapshot(%s) = (%v, %v)", out2.SnapshotID, tip, err)
	}
	failedAt := snapshotTime(tip.CreatedAt)
	failed, err := store.SaveSnapshot(ctx, "", func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{
			SessionID:    out1.SessionID,
			ParentID:     out2.SnapshotID,
			Status:       SnapshotStatusFailed,
			FinishReason: AgentFinishReasonFailed,
			CreatedAt:    failedAt,
			UpdatedAt:    failedAt,
		}, nil
	})
	if err != nil {
		t.Fatalf("SaveSnapshot failed tip: %v", err)
	}
	resp, err = action.Run(ctx, &GetSnapshotRequest{SessionID: out1.SessionID}, nil)
	if err != nil {
		t.Fatalf("getSnapshot by sessionId (failed tip): %v", err)
	}
	if resp.SnapshotID != failed.SnapshotID || resp.Status != SnapshotStatusFailed {
		t.Errorf("latest = %q/%q, want failed tip %q/failed", resp.SnapshotID, resp.Status, failed.SnapshotID)
	}
}

func TestInMemorySessionStore_GetSnapshot_NotFound(t *testing.T) {
	store := newTestInMemStore[testState]()

	snap, err := store.GetSnapshot(context.Background(), "nope")
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap != nil {
		t.Errorf("expected nil for missing snapshot, got %+v", snap)
	}
}

func TestAgent_GetSnapshotAction_NoStore(t *testing.T) {
	// With no SessionStore configured, neither companion action should
	// be registered: there is no server-side snapshot to fetch or abort.
	reg := newTestRegistry(t)

	DefineCustomAgent(reg, "noStoreFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, nil
		},
	)

	getAction := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
		reg, action.TypeAgentSnapshot, "noStoreFlow")
	if getAction != nil {
		t.Error("getSnapshot action should NOT be registered without a store")
	}
	waitAction := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
		reg, action.TypeAgentWait, "noStoreFlow")
	if waitAction != nil {
		t.Error("waitForSnapshot action should NOT be registered without a store")
	}
	abortAction := resolveTestAction[*AgentAbortRequest, *AgentAbortResponse, struct{}](
		reg, action.TypeAgentAbort, "noStoreFlow")
	if abortAction != nil {
		t.Error("abort action should NOT be registered without a store")
	}
}

func TestLoadSession_AgentInitValidation(t *testing.T) {
	// loadSession enforces the AgentInit invariants:
	//   - state is mutually exclusive with sessionId and snapshotId (a
	//     client-managed conversation's identity rides inside the state),
	//   - sessionId and snapshotId require a store (server-managed state),
	//   - state requires the absence of a store (client-managed state),
	//   - sessionId composes with snapshotId as an integrity assertion on
	//     the loaded snapshot.
	ctx := context.Background()
	store := newTestInMemStore[testState]()
	state := &SessionState[testState]{Custom: testState{Counter: 1}}

	// A persisted snapshot belonging to session "sess-1", for the
	// sessionId+snapshotId match and mismatch cases.
	saved, err := store.SaveSnapshot(ctx, "", func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{
			SessionID: "sess-1",
			State:     state,
		}, nil
	})
	if err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}

	errCases := []struct {
		name    string
		init    *AgentInit[testState]
		store   SessionStore[testState]
		wantErr string
	}{
		{
			name:    "both snapshotId and state set",
			init:    &AgentInit[testState]{SnapshotID: saved.SnapshotID, State: state},
			store:   store,
			wantErr: "mutually exclusive",
		},
		{
			name:    "both set, no store",
			init:    &AgentInit[testState]{SnapshotID: "snap-1", State: state},
			store:   nil,
			wantErr: "mutually exclusive",
		},
		{
			name:    "sessionId and state set",
			init:    &AgentInit[testState]{SessionID: "sess-1", State: state},
			store:   nil,
			wantErr: "mutually exclusive",
		},
		{
			name:    "all three set",
			init:    &AgentInit[testState]{SessionID: "sess-1", SnapshotID: saved.SnapshotID, State: state},
			store:   store,
			wantErr: "mutually exclusive",
		},
		{
			name:    "state with server-managed agent",
			init:    &AgentInit[testState]{State: state},
			store:   store,
			wantErr: "server-managed state",
		},
		{
			name:    "snapshotId with client-managed agent",
			init:    &AgentInit[testState]{SnapshotID: "snap-1"},
			store:   nil,
			wantErr: "client-managed state",
		},
		{
			name:    "sessionId with client-managed agent",
			init:    &AgentInit[testState]{SessionID: "sess-1"},
			store:   nil,
			wantErr: "client-managed state",
		},
		{
			name:    "sessionId mismatching the loaded snapshot",
			init:    &AgentInit[testState]{SessionID: "sess-other", SnapshotID: saved.SnapshotID},
			store:   store,
			wantErr: "does not belong to session",
		},
	}

	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := loadSession(ctx, tc.init, tc.store)
			if err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("error %q does not contain %q", err.Error(), tc.wantErr)
			}
		})
	}

	okCases := []struct {
		name     string
		init     *AgentInit[testState]
		store    SessionStore[testState]
		wantSnap bool
	}{
		{
			name:  "empty init with server store",
			init:  &AgentInit[testState]{},
			store: store,
		},
		{
			name: "empty init with no store",
			init: &AgentInit[testState]{},
		},
		{
			name: "state carrying its session ID with client-managed agent",
			init: &AgentInit[testState]{State: &SessionState[testState]{SessionID: "client-sess", Custom: testState{Counter: 1}}},
		},
		{
			name:     "sessionId matching the loaded snapshot",
			init:     &AgentInit[testState]{SessionID: "sess-1", SnapshotID: saved.SnapshotID},
			store:    store,
			wantSnap: true,
		},
		{
			// A session ID with no persisted snapshots is not an error: the
			// caller is starting a brand-new conversation under an ID of its
			// own choosing. loadSession returns a fresh session and no parent
			// snapshot; the runtime stamps the chosen ID.
			name:     "sessionId with no matching snapshots starts fresh",
			init:     &AgentInit[testState]{SessionID: "sess-unknown"},
			store:    store,
			wantSnap: false,
		},
	}

	for _, tc := range okCases {
		t.Run(tc.name, func(t *testing.T) {
			sess, snap, err := loadSession(ctx, tc.init, tc.store)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if sess == nil {
				t.Fatal("expected session, got nil")
			}
			if tc.wantSnap != (snap != nil) {
				t.Errorf("snapshot presence = %v, want %v (snap: %+v)", snap != nil, tc.wantSnap, snap)
			}
			if tc.init.State != nil && sess.State().Custom.Counter != tc.init.State.Custom.Counter {
				t.Errorf("state not loaded: got %+v", sess.State())
			}
		})
	}

	t.Run("latest-snapshot lookup validates the store's answer", func(t *testing.T) {
		// A non-conforming store that resolves a session to a snapshot from
		// a different session must be caught rather than silently resuming
		// the wrong conversation.
		_, _, err := loadSession(ctx, &AgentInit[testState]{SessionID: "sess-lied-about"},
			wrongSessionStore[testState]{SessionStore: store, snapshotID: saved.SnapshotID})
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "violates the GetLatestSnapshot contract") {
			t.Errorf("error %q does not mention the contract violation", err.Error())
		}
	})
}

// wrongSessionStore wraps a SessionStore but resolves every
// GetLatestSnapshot call to a fixed snapshot, regardless of the requested
// session: a deliberately non-conforming implementation.
type wrongSessionStore[State any] struct {
	SessionStore[State]
	snapshotID string
}

// minimalStore is a SessionStore that does NOT implement SnapshotSubscriber.
// Used to verify the abort action stays unregistered for stores that
// lack the capability.
type minimalStore[State any] struct{}

func TestAgent_StateTransform_ClientManagedState(t *testing.T) {
	reg := newTestRegistry(t)

	// Client-managed state: transform should be applied to AgentOutput.State.
	transform := func(_ context.Context, s *SessionState[testState]) (*SessionState[testState], error) {
		// Zero out the counter to demonstrate the transform is applied.
		s.Custom.Counter = -1
		return s, nil
	}

	af := DefineCustomAgent(reg, "clientXformFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.UpdateCustom(func(s testState) testState {
					s.Counter = 7
					return s
				})
				return nil, nil
			})
		},
		WithStateTransform[testState](transform),
	)

	out, err := af.RunText(context.Background(), "go")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.State == nil {
		t.Fatal("expected client-managed state in output")
	}
	if out.State.Custom.Counter != -1 {
		t.Errorf("expected transformed counter=-1, got %d", out.State.Custom.Counter)
	}
}

// TestAgent_StateTransform_ErrorFailsClientManagedOutputClosed verifies a state
// transform that returns an error fails the invocation closed: rather than
// handing back unshaped state, the otherwise-successful client-managed
// invocation resolves as a failed output, with the transform's status preserved
// and no state attached.
func TestAgent_StateTransform_ErrorFailsClientManagedOutputClosed(t *testing.T) {
	reg := newTestRegistry(t)

	transform := func(_ context.Context, s *SessionState[testState]) (*SessionState[testState], error) {
		return nil, status.Errorf(status.ErrPermissionDenied, "cannot shape state")
	}

	af := DefineCustomAgent(reg, "clientXformErr",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("done"))
				return nil, nil
			})
		},
		WithStateTransform[testState](transform),
	)

	out, err := af.RunText(context.Background(), "go")
	if err != nil {
		t.Fatalf("expected a graceful failed output, got error: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
	}
	if out.Error == nil || out.Error.Status != status.PermissionDenied {
		t.Errorf("Error = %+v, want status %q from the transform", out.Error, status.PermissionDenied)
	}
	if !errors.Is(out.Error, status.ErrPermissionDenied) {
		t.Errorf("Error = %+v, want it to match status.ErrPermissionDenied", out.Error)
	}
	// failedOutput shapes the last-good state through the same transform, which
	// errors again here; the runtime omits state rather than leaking it.
	if out.State != nil {
		t.Errorf("expected no state on the failed output (transform failed closed), got %+v", out.State)
	}
}

// TestAgent_StateTransform_ErrorFailsSnapshotReadClosed verifies a state
// transform that errors fails a snapshot read closed: both the typed
// Agent.GetSnapshot facade and the getSnapshot companion action surface the
// transform's error (status preserved) instead of returning unshaped state.
func TestAgent_StateTransform_ErrorFailsSnapshotReadClosed(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	transform := func(_ context.Context, s *SessionState[testState]) (*SessionState[testState], error) {
		return nil, status.Errorf(status.ErrPermissionDenied, "cannot shape state")
	}

	af := DefineCustomAgent(reg, "snapXformErr",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("done"))
				return nil, nil
			})
		},
		WithSessionStore(store),
		WithStateTransform[testState](transform),
	)

	// A successful run persists a snapshot (the run itself does not read state
	// back through the transform, so it is unaffected).
	out, err := af.RunText(ctx, "go")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected a persisted snapshot ID")
	}

	// The typed facade fails closed with the transform's status.
	if _, err := af.GetSnapshot(ctx, out.SnapshotID); err == nil {
		t.Error("Agent.GetSnapshot: expected the transform error, got nil")
	} else if status.Convert(err).Status != status.PermissionDenied {
		t.Errorf("Agent.GetSnapshot error status = %q, want %q", status.Convert(err).Status, status.PermissionDenied)
	}

	// The getSnapshot companion action fails the same way for non-Go clients.
	action := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
		reg, action.TypeAgentSnapshot, "snapXformErr")
	if action == nil {
		t.Fatal("getSnapshot action not registered")
	}
	if _, err := action.Run(ctx, &GetSnapshotRequest{SnapshotID: out.SnapshotID}, nil); err == nil {
		t.Error("getSnapshot action: expected the transform error, got nil")
	} else if status.Convert(err).Status != status.PermissionDenied {
		t.Errorf("getSnapshot action error status = %q, want %q", status.Convert(err).Status, status.PermissionDenied)
	}

	// The stored snapshot itself is untouched: the failure is read-time shaping,
	// not corruption, so the row is still resumable.
	if snap, err := store.GetSnapshot(ctx, out.SnapshotID); err != nil || snap == nil {
		t.Errorf("stored GetSnapshot = (%v, %v), want the intact snapshot", snap, err)
	}
}

func TestAgent_ResumeFromFinalizedDetachedSnapshot(t *testing.T) {
	// End-to-end: run a flow that the client detaches from, let it
	// finalize, then resume from its snapshot as if reconnecting later.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineCounterAgent(reg, "resumeDetachedFlow", WithSessionStore(store))

	ctx := context.Background()

	// First invocation: detach to write a pending snapshot, then wait
	// for finalize.
	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	drainInBackground(conn)
	sendText(t, conn, "turn 1")
	if err := conn.Detach(); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	first, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	finalSnap := waitForSnapshot(t, store, first.SnapshotID, 2*time.Second, func(s *SessionSnapshot[testState]) bool {
		return s.Status == SnapshotStatusCompleted
	})
	if finalSnap.State.Custom.Counter != 1 {
		t.Fatalf("expected counter=1 in finalized snapshot, got %d", finalSnap.State.Custom.Counter)
	}

	// Resume from the finalized snapshot.
	second, err := af.RunText(ctx, "turn 2", WithSnapshotID(first.SnapshotID))
	if err != nil {
		t.Fatalf("resume RunText: %v", err)
	}

	snap, err := store.GetSnapshot(ctx, second.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.State.Custom.Counter != 2 {
		t.Errorf("expected counter=2 after resume, got %d", snap.State.Custom.Counter)
	}
}

func TestInMemorySessionStore_OnSnapshotStatusChange(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	store := newTestInMemStore[testState]()

	// Subscribe to a missing snapshot: channel returns immediately closed
	// without yielding a value.
	missing := store.OnSnapshotStatusChange(ctx, "nope")
	if _, ok := <-missing; ok {
		t.Errorf("expected channel for missing snapshot to be closed without a value")
	}

	// Persist a pending snapshot so subsequent subscribers get an initial
	// value plus updates on each status flip.
	if _, err := store.SaveSnapshot(ctx, "snap-sub",
		func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				Status: SnapshotStatusPending,
			}, nil
		}); err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}

	subCtx, subCancel := context.WithCancel(ctx)
	defer subCancel()
	statusCh := store.OnSnapshotStatusChange(subCtx, "snap-sub")

	// Initial value reflects current status.
	select {
	case status, ok := <-statusCh:
		if !ok {
			t.Fatal("channel closed before initial status")
		}
		if status != SnapshotStatusPending {
			t.Errorf("initial status = %q, want pending", status)
		}
	case <-time.After(time.Second):
		t.Fatal("did not receive initial status")
	}

	// Abort flips status; subscriber observes aborting.
	if _, err := abortPendingSnapshot(ctx, store, "snap-sub"); err != nil {
		t.Fatalf("abortPendingSnapshot: %v", err)
	}
	select {
	case status, ok := <-statusCh:
		if !ok {
			t.Fatal("channel closed before abort notification")
		}
		if status != SnapshotStatusAborting {
			t.Errorf("status notification = %q, want aborting", status)
		}
	case <-time.After(time.Second):
		t.Fatal("did not receive abort notification")
	}

	// Cancelling the subscription closes the channel.
	subCancel()
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		_, ok := <-statusCh
		if !ok {
			return
		}
	}
	t.Fatal("channel did not close after subscription ctx cancel")
}

func TestAgent_SessionID_AssignedAndStable(t *testing.T) {
	// The runtime assigns the session ID when the invocation starts; every
	// snapshot the invocation persists carries it and the output reports it.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionAssignFlow", WithSessionStore(store))

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	var snapshotIDs []string
	for _, text := range []string{"turn one", "turn two"} {
		te := sendTurn(t, conn, text)
		if te.SnapshotID != "" {
			snapshotIDs = append(snapshotIDs, te.SnapshotID)
		}
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.SessionID == "" {
		t.Fatal("expected session ID on output")
	}
	if len(snapshotIDs) != 2 {
		t.Fatalf("expected 2 turn-end snapshots, got %d", len(snapshotIDs))
	}

	for _, id := range append(snapshotIDs, out.SnapshotID) {
		snap, err := store.GetSnapshot(ctx, id)
		if err != nil {
			t.Fatalf("GetSnapshot(%q): %v", id, err)
		}
		if snap.SessionID != out.SessionID {
			t.Errorf("snapshot %q SessionID = %q, want %q", id, snap.SessionID, out.SessionID)
		}
		// The persisted state blob is self-describing: it mirrors the
		// row's session ID.
		if snap.State == nil || snap.State.SessionID != out.SessionID {
			t.Errorf("snapshot %q state-carried session ID = %v, want %q", id, snap.State, out.SessionID)
		}
	}
}

func TestAgent_SessionID_AssignedBeforeFirstSnapshot(t *testing.T) {
	// The session ID exists from invocation start, not from the first
	// snapshot write: an invocation that commits no turn (and so writes no
	// snapshot) still reports the session it belongs to and exposes it to
	// the agent fn, with no snapshot to show for it yet.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	var fnSawSessionID, ctxSawSessionID string
	af := DefineCustomAgent(reg, "sessionAlwaysAssigned",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			fnSawSessionID = sess.SessionID()
			// The ID lives on the session itself, so code holding only the
			// context-carried session (e.g. a tool) can read it too.
			if s := SessionFromContext[testState](ctx); s != nil {
				ctxSawSessionID = s.SessionID()
			}
			// Return without running a turn: nothing is committed, so no
			// snapshot is written, yet the session ID is already settled.
			return nil, nil
		},
		WithSessionStore(store),
	)

	out, err := af.RunText(ctx, "hi")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("invocation failed: %+v", out.Error)
	}
	if out.SessionID == "" {
		t.Fatal("expected session ID assigned at invocation start")
	}
	if fnSawSessionID != out.SessionID {
		t.Errorf("fn saw session ID %q, output reports %q", fnSawSessionID, out.SessionID)
	}
	if ctxSawSessionID != out.SessionID {
		t.Errorf("context-carried session saw ID %q, output reports %q", ctxSawSessionID, out.SessionID)
	}
	if out.SnapshotID != "" {
		t.Errorf("expected no snapshot (no turn committed), got %q", out.SnapshotID)
	}

	// A session with no persisted snapshots is not resumable, but supplying
	// its ID is not an error: it starts a brand-new conversation under that
	// caller-chosen ID rather than failing. The supplied ID carries through
	// to the output (see also TestAgent_ResumeFromSessionID_NewConversation).
	out2, err := af.RunText(ctx, "again", WithSessionID(out.SessionID))
	if err != nil {
		t.Fatalf("RunText with session ID for a snapshot-less session: %v", err)
	}
	if out2.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("second invocation failed: %+v", out2.Error)
	}
	if out2.SessionID != out.SessionID {
		t.Errorf("second invocation session ID = %q, want the caller-supplied %q", out2.SessionID, out.SessionID)
	}
}

func TestAgent_SessionID_StableAcrossSnapshotResume(t *testing.T) {
	// Resuming from a snapshot keeps extending the same session: rows
	// written by the resumed invocation inherit the chain's session ID.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionStableFlow", WithSessionStore(store))

	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out1.SessionID == "" {
		t.Fatal("expected session ID from first invocation")
	}

	out2, err := af.RunText(ctx, "second", WithSnapshotID(out1.SnapshotID))
	if err != nil {
		t.Fatalf("RunText resume: %v", err)
	}
	if out2.SessionID != out1.SessionID {
		t.Errorf("resumed invocation SessionID = %q, want %q", out2.SessionID, out1.SessionID)
	}
	snap2, err := store.GetSnapshot(ctx, out2.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap2.SessionID != out1.SessionID {
		t.Errorf("resumed snapshot SessionID = %q, want %q", snap2.SessionID, out1.SessionID)
	}
}

func TestAgent_ResumeFromSessionID(t *testing.T) {
	// WithSessionID resolves the session's latest snapshot and continues
	// the conversation from it.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionResumeFlow", WithSessionStore(store))

	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}

	out2, err := af.RunText(ctx, "second", WithSessionID(out1.SessionID))
	if err != nil {
		t.Fatalf("RunText session resume: %v", err)
	}
	if out2.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("session resume failed: %+v", out2.Error)
	}
	if out2.SessionID != out1.SessionID {
		t.Errorf("SessionID = %q, want %q", out2.SessionID, out1.SessionID)
	}

	snap2, err := store.GetSnapshot(ctx, out2.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	// Continued the conversation: both invocations' messages and both
	// counter increments, chained off the first invocation's snapshot.
	if got := len(snap2.State.Messages); got != 4 {
		t.Errorf("expected 4 messages after session resume, got %d", got)
	}
	if got := snap2.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2 after session resume, got %d", got)
	}
	if snap2.ParentID != out1.SnapshotID {
		t.Errorf("resumed snapshot ParentID = %q, want %q", snap2.ParentID, out1.SnapshotID)
	}
}

func TestAgent_ResumeFromSessionID_ForkContinuesLatestBranch(t *testing.T) {
	// Re-invoking the agent from a non-tip snapshot forks the session.
	// Session-ID init does not care: the most recently updated branch
	// wins, so the conversation continues where activity last happened.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionForkFlow", WithSessionStore(store))

	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	// Two sibling branches off the same parent: a fork.
	var branches []*AgentOutput[testState]
	for _, text := range []string{"branch b", "branch c"} {
		time.Sleep(2 * time.Millisecond) // order branches unambiguously by UpdatedAt
		out, err := af.RunText(ctx, text, WithSnapshotID(out1.SnapshotID))
		if err != nil {
			t.Fatalf("RunText branch: %v", err)
		}
		if out.SessionID != out1.SessionID {
			t.Fatalf("branch SessionID = %q, want %q", out.SessionID, out1.SessionID)
		}
		branches = append(branches, out)
	}

	out, err := af.RunText(ctx, "which branch?", WithSessionID(out1.SessionID))
	if err != nil {
		t.Fatalf("RunText session resume: %v", err)
	}
	if out.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("session resume failed: %+v", out.Error)
	}
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if want := branches[1].SnapshotID; snap.ParentID != want {
		t.Errorf("resumed snapshot ParentID = %q, want most recent branch %q", snap.ParentID, want)
	}
}

func TestAgent_ResumeFromSessionID_FailedTipResumes(t *testing.T) {
	// GetLatestSnapshot returns the session's literal latest row. A failed tip
	// is a resume point, so resuming the session by ID continues from it; to
	// go back further the caller names an earlier snapshot via WithSnapshotID,
	// which is how a failed turn's state is rolled back rather than continued.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionDeadEndFlow", WithSessionStore(store))

	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	// A failed detach-style row chained off the tip, as a background
	// invocation that failed would leave behind. Created after out1, so it is
	// the session's latest by CreatedAt.
	failedAt := time.Now()
	if _, err := store.SaveSnapshot(ctx, "", func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{
			SessionID:    out1.SessionID,
			ParentID:     out1.SnapshotID,
			Status:       SnapshotStatusFailed,
			FinishReason: AgentFinishReasonFailed,
			CreatedAt:    failedAt,
			UpdatedAt:    failedAt,
		}, nil
	}); err != nil {
		t.Fatalf("SaveSnapshot failed row: %v", err)
	}

	// Resuming by session ID continues from the failed tip.
	out2, err := af.RunText(ctx, "second", WithSessionID(out1.SessionID))
	if err != nil {
		t.Fatalf("resume from the failed tip: %v", err)
	}
	if out2.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("resume from the failed tip failed: %+v", out2.Error)
	}

	// Naming the earlier snapshot explicitly rewinds past the failed tip.
	out3, err := af.RunText(ctx, "third", WithSnapshotID(out1.SnapshotID))
	if err != nil {
		t.Fatalf("RunText resume from good snapshot: %v", err)
	}
	if out3.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("snapshot resume failed: %+v", out3.Error)
	}
	snap3, err := store.GetSnapshot(ctx, out3.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if got := snap3.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2 (resumed from last good state), got %d", got)
	}
}

func TestAgent_ResumeFromSessionID_NewConversation(t *testing.T) {
	// A caller may name a brand-new session: with no snapshot yet under that
	// ID, the invocation starts a fresh conversation and adopts the ID for
	// the whole session lifecycle (every snapshot carries it) rather than
	// failing with NOT_FOUND or minting a server ID.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionNewConvoFlow", WithSessionStore(store))

	const sessID = "client-chosen-session"
	out, err := af.RunText(ctx, "hello", WithSessionID(sessID))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("invocation failed: %+v", out.Error)
	}
	if out.SessionID != sessID {
		t.Errorf("output session ID = %q, want caller-supplied %q", out.SessionID, sessID)
	}
	// The persisted snapshot carries the caller-chosen session ID.
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.SessionID != sessID {
		t.Errorf("snapshot session ID = %q, want %q", snap.SessionID, sessID)
	}

	// A second invocation under the same ID now resumes the conversation it
	// just created (that snapshot is the session's resumable tip).
	out2, err := af.RunText(ctx, "again", WithSessionID(sessID))
	if err != nil {
		t.Fatalf("RunText resume: %v", err)
	}
	if out2.SessionID != sessID {
		t.Errorf("resumed session ID = %q, want %q", out2.SessionID, sessID)
	}
	snap2, err := store.GetSnapshot(ctx, out2.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap2.ParentID != out.SnapshotID {
		t.Errorf("resumed snapshot ParentID = %q, want first snapshot %q", snap2.ParentID, out.SnapshotID)
	}
	if got := snap2.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2 after resuming the new conversation, got %d", got)
	}
}

func TestAgent_ResumeFromSessionID_AfterFailureResumesLastTurn(t *testing.T) {
	// After an invocation fails, the session's newest row is the last
	// successful turn's snapshot (a failed turn writes none), holding the
	// last-good state. Resuming by session ID continues from it like any
	// other snapshot.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionRecoveryFlow", WithSessionStore[testState](store))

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
		t.Fatalf("expected failed invocation, got %q", out.FinishReason)
	}
	// The failed output points at the last successful turn's snapshot (turn
	// "two", counter=2), not the failed "boom" turn.
	lastGood, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil || lastGood == nil {
		t.Fatalf("GetSnapshot(%q): %v, %v", out.SnapshotID, lastGood, err)
	}
	if got := lastGood.State.Custom.Counter; got != 2 {
		t.Fatalf("expected last-good snapshot counter=2, got %d", got)
	}

	out2, err := af.RunText(ctx, "three", WithSessionID(out.SessionID))
	if err != nil {
		t.Fatalf("RunText session resume: %v", err)
	}
	if out2.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("session resume failed: %+v", out2.Error)
	}
	snap2, err := store.GetSnapshot(ctx, out2.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap2.ParentID != lastGood.SnapshotID {
		t.Errorf("resumed snapshot ParentID = %q, want last-good row %q", snap2.ParentID, lastGood.SnapshotID)
	}
	// Last-good state (two successful turns, counter=2) plus the resumed
	// turn: the failed turn's partial mutations never made it in.
	if got := snap2.State.Custom.Counter; got != 3 {
		t.Errorf("expected counter=3 after resuming last-good state, got %d", got)
	}
	if got := len(snap2.State.Messages); got != 6 {
		t.Errorf("expected 6 messages after resuming last-good state, got %d", got)
	}
}

func TestAgent_ResumeFromSessionID_PendingTipRejected(t *testing.T) {
	// A pending tip means a detached invocation is still running; resuming
	// the session would race the background writer, so it is rejected
	// until the row finalizes.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionPendingFlow", WithSessionStore(store))

	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	// Chained off the tip and created later, so it is the session's latest.
	pendingAt := time.Now()
	if _, err := store.SaveSnapshot(ctx, "", func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{
			SessionID: out1.SessionID,
			ParentID:  out1.SnapshotID,
			Status:    SnapshotStatusPending,
			CreatedAt: pendingAt,
			UpdatedAt: pendingAt,
		}, nil
	}); err != nil {
		t.Fatalf("SaveSnapshot pending row: %v", err)
	}

	out, err := af.RunText(ctx, "second", WithSessionID(out1.SessionID))
	if err == nil {
		t.Fatalf("expected error for pending tip, got output: %+v", out)
	}
	ge := status.Convert(err)
	if ge.Status != status.FailedPrecondition {
		t.Fatalf("expected FAILED_PRECONDITION, got %q (err: %v)", ge.Status, err)
	}
	if !strings.Contains(ge.Message, "still pending") {
		t.Errorf("expected error message to mention pending, got %q", ge.Message)
	}
}

func TestAgent_ResumeFromSnapshotID_StalePendingReportsDeadWorker(t *testing.T) {
	// A pending row whose heartbeat went stale belongs to a worker that is
	// presumed dead: no finalize is coming, so "wait for it" would be a lie.
	// The rejection stays FAILED_PRECONDITION but names the dead worker and
	// points at abort-then-resume-from-an-earlier-snapshot instead.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "stalePendingFlow", WithSessionStore(store))

	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	stale := time.Now().Add(-2 * defaultHeartbeatTimeout)
	pending, err := store.SaveSnapshot(ctx, "", func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{
			SessionID:   out1.SessionID,
			ParentID:    out1.SnapshotID,
			Status:      SnapshotStatusPending,
			CreatedAt:   stale,
			UpdatedAt:   stale,
			HeartbeatAt: &stale,
		}, nil
	})
	if err != nil {
		t.Fatalf("SaveSnapshot pending row: %v", err)
	}

	out, err := af.RunText(ctx, "second", WithSnapshotID(pending.SnapshotID))
	if err == nil {
		t.Fatalf("expected error for stale pending row, got output: %+v", out)
	}
	ge := status.Convert(err)
	if ge.Status != status.FailedPrecondition {
		t.Fatalf("expected FAILED_PRECONDITION, got %q (err: %v)", ge.Status, err)
	}
	if !strings.Contains(ge.Message, "presumed dead") {
		t.Errorf("expected error message to name the dead worker, got %q", ge.Message)
	}
	if !strings.Contains(ge.Message, out1.SnapshotID) {
		t.Errorf("expected error message to name the parent snapshot %q, got %q", out1.SnapshotID, ge.Message)
	}

	// A live heartbeat on the same row keeps the still-running story.
	now := time.Now()
	if _, err := store.SaveSnapshot(ctx, pending.SnapshotID, func(snap *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		snap.HeartbeatAt = &now
		return snap, nil
	}); err != nil {
		t.Fatalf("SaveSnapshot refresh heartbeat: %v", err)
	}
	_, err = af.RunText(ctx, "second", WithSnapshotID(pending.SnapshotID))
	if err == nil {
		t.Fatal("expected error for live pending row")
	}
	if ge := status.Convert(err); !strings.Contains(ge.Message, "still running") {
		t.Errorf("expected error message to say still running, got %q", ge.Message)
	}
}

func TestAgent_GetSnapshot_AbortingShaping(t *testing.T) {
	// The abort protocol writes twice: the flip lands aborting (no state),
	// and the finalize lands aborted with the state stamped on. An aborting
	// row is honest as long as its worker is alive, and the heartbeat says
	// whether it is: a live beat reads as aborting (the finalize is coming),
	// a stale one as expired (dead worker; the parent is the resume point).
	// A finalized row reads as aborted whatever its beat, and so does a
	// stateless aborted row, which only a foreign writer can leave behind:
	// shaping keys on status and heartbeat alone, never on the state.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "abortingShaping", WithSessionStore(store))

	save := func(st SnapshotStatus, state *SessionState[testState], beat time.Time) string {
		t.Helper()
		snap, err := store.SaveSnapshot(ctx, "", func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				SessionID:   "sess-window",
				Status:      st,
				State:       state,
				CreatedAt:   time.Now(),
				UpdatedAt:   time.Now(),
				HeartbeatAt: &beat,
			}, nil
		})
		if err != nil {
			t.Fatalf("SaveSnapshot: %v", err)
		}
		return snap.SnapshotID
	}
	read := func(id string) SnapshotStatus {
		t.Helper()
		snap, err := af.GetSnapshot(ctx, id)
		if err != nil {
			t.Fatalf("GetSnapshot(%q): %v", id, err)
		}
		return snap.Status
	}

	live, stale := time.Now(), time.Now().Add(-2*defaultHeartbeatTimeout)
	finalized := &SessionState[testState]{Messages: []*genkit.Message{genkit.NewUserTextMessage("kept")}}
	for _, tc := range []struct {
		name  string
		st    SnapshotStatus
		state *SessionState[testState]
		beat  time.Time
		want  SnapshotStatus
	}{
		{"aborting with a live beat", SnapshotStatusAborting, nil, live, SnapshotStatusAborting},
		{"aborting with a stale beat", SnapshotStatusAborting, nil, stale, SnapshotStatusExpired},
		{"finalized aborted with a stale beat", SnapshotStatusAborted, finalized, stale, SnapshotStatusAborted},
		{"stateless aborted with a stale beat", SnapshotStatusAborted, nil, stale, SnapshotStatusAborted},
	} {
		if got := read(save(tc.st, tc.state, tc.beat)); got != tc.want {
			t.Errorf("%s reads as %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestAgent_WaitForSnapshot_RidesAbortFinalizeWindow(t *testing.T) {
	// The abort flip notifies a subscribed wait, but the row it finds then is
	// aborting, which is not terminal, so the wait keeps waiting and settles
	// on the finalized, resumable row rather than the mid-window one.
	ctx := context.Background()
	restore := snapshotWaitPollInterval
	snapshotWaitPollInterval = 10 * time.Millisecond
	t.Cleanup(func() { snapshotWaitPollInterval = restore })

	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "abortWindowWait", WithSessionStore(store))

	now := time.Now()
	pending, err := store.SaveSnapshot(ctx, "", func(_ *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		return &SessionSnapshot[testState]{
			SessionID:   "sess-wait",
			Status:      SnapshotStatusPending,
			CreatedAt:   now,
			UpdatedAt:   now,
			HeartbeatAt: &now,
		}, nil
	})
	if err != nil {
		t.Fatalf("SaveSnapshot pending row: %v", err)
	}

	type result struct {
		snap *SessionSnapshot[testState]
		err  error
	}
	done := make(chan result, 1)
	go func() {
		snap, err := af.WaitForSnapshot(ctx, pending.SnapshotID)
		done <- result{snap, err}
	}()

	// The flip: aborting, no state, heartbeat still live (the worker is
	// between the two writes).
	beat := time.Now()
	if _, err := store.SaveSnapshot(ctx, pending.SnapshotID, func(snap *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		snap.Status = SnapshotStatusAborting
		snap.HeartbeatAt = &beat
		return snap, nil
	}); err != nil {
		t.Fatalf("SaveSnapshot flip: %v", err)
	}

	select {
	case res := <-done:
		t.Fatalf("wait settled on the aborting mid-window row: snap=%+v err=%v", res.snap, res.err)
	case <-time.After(150 * time.Millisecond):
	}

	// The finalize: aborted, state stamped on, heartbeat cleared.
	if _, err := store.SaveSnapshot(ctx, pending.SnapshotID, func(snap *SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
		snap.Status = SnapshotStatusAborted
		snap.State = &SessionState[testState]{Messages: []*genkit.Message{genkit.NewUserTextMessage("kept")}}
		snap.HeartbeatAt = nil
		return snap, nil
	}); err != nil {
		t.Fatalf("SaveSnapshot finalize: %v", err)
	}

	select {
	case res := <-done:
		if res.err != nil {
			t.Fatalf("WaitForSnapshot: %v", res.err)
		}
		if res.snap.Status != SnapshotStatusAborted || res.snap.State == nil {
			t.Fatalf("wait returned status=%q state=%v, want the finalized aborted row", res.snap.Status, res.snap.State)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("wait did not settle after the finalize landed")
	}
}

func TestAgent_ResumeFromSnapshotID_WithSessionID(t *testing.T) {
	// A session ID sent alongside a snapshot ID asserts which conversation
	// the snapshot belongs to: a match resumes normally, a mismatch is
	// rejected before the invocation starts.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "snapshotWithSessionFlow", WithSessionStore(store))

	out1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}

	out2, err := af.RunText(ctx, "second",
		WithSnapshotID(out1.SnapshotID),
		WithSessionID(out1.SessionID))
	if err != nil {
		t.Fatalf("RunText resume with matching session ID: %v", err)
	}
	if out2.SessionID != out1.SessionID {
		t.Errorf("SessionID = %q, want %q", out2.SessionID, out1.SessionID)
	}

	out3, err := af.RunText(ctx, "third",
		WithSnapshotID(out2.SnapshotID),
		WithSessionID("not-the-right-session"))
	if err == nil {
		t.Fatalf("expected mismatch error, got output: %+v", out3)
	}
	ge := status.Convert(err)
	if ge.Status != status.InvalidArgument {
		t.Errorf("expected status %q, got %q (err: %v)", status.InvalidArgument, ge.Status, err)
	}
	if !strings.Contains(ge.Message, "does not belong to session") {
		t.Errorf("expected mismatch message, got %q", ge.Message)
	}
}

func TestAgent_ResumeFromLegacySnapshot_MintsFreshSessionID(t *testing.T) {
	// Snapshots written before session IDs existed have none; resuming one
	// starts a fresh session, assigned at invocation start and stamped on
	// every new row.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "legacySessionFlow", WithSessionStore(store))

	legacy := &SessionSnapshot[testState]{
		SnapshotID: "legacy-1",
		Status:     SnapshotStatusCompleted,
		CreatedAt:  time.Now(),
		UpdatedAt:  time.Now(),
		State:      &SessionState[testState]{Custom: testState{Counter: 5}},
	}
	store.mu.Lock()
	store.snapshots[legacy.SnapshotID] = legacy
	store.mu.Unlock()

	out, err := af.RunText(ctx, "continue", WithSnapshotID("legacy-1"))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("resume failed: %+v", out.Error)
	}
	if out.SessionID == "" {
		t.Fatal("expected freshly minted session ID after legacy resume")
	}
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.SessionID != out.SessionID {
		t.Errorf("snapshot SessionID = %q, want %q", snap.SessionID, out.SessionID)
	}
	if got := snap.State.Custom.Counter; got != 6 {
		t.Errorf("expected counter=6 (legacy state + 1), got %d", got)
	}
}

func TestAgent_WithSessionID_OptionValidation(t *testing.T) {
	// The invocation-option layer rejects empty session IDs, duplicate
	// options, and conflicting state sources before the action is ever
	// invoked. WithSessionID composes with either state source, so those
	// combinations pass the option layer and the init-level checks take
	// over from there.
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionOptFlow", WithSessionStore(store))

	if _, err := af.Connect(ctx, WithState(&SessionState[testState]{}), WithSnapshotID("x")); !errors.Is(err, status.ErrInvalidArgument) ||
		!strings.Contains(err.Error(), "mutually exclusive") {
		t.Errorf("WithState+WithSnapshotID: expected INVALID_ARGUMENT mutual-exclusion error, got %v", err)
	}
	if _, err := af.Connect(ctx, WithState(&SessionState[testState]{}), WithSessionID("s")); !errors.Is(err, status.ErrInvalidArgument) ||
		!strings.Contains(err.Error(), "mutually exclusive") {
		t.Errorf("WithState+WithSessionID: expected INVALID_ARGUMENT mutual-exclusion error, got %v", err)
	}
	// A repeated option replaces the earlier one, as in the ai package.
	if init, err := resolveInvocationInit[testState]("sessionOptFlow", []InvocationOption{
		WithSessionID("s"), WithSessionID("s2"),
	}); err != nil || init == nil || init.SessionID != "s2" {
		t.Errorf("WithSessionID twice: got init %+v, err %v; want SessionID \"s2\"", init, err)
	}
	// An empty session ID is an explicit error, not a silent no-op: a
	// pipelined AgentOutput.SessionID from a storeless invocation must not
	// quietly start a fresh conversation.
	if _, err := af.Connect(ctx, WithSessionID("")); !errors.Is(err, status.ErrInvalidArgument) ||
		!strings.Contains(err.Error(), "session ID is empty") {
		t.Errorf("WithSessionID(\"\"): expected INVALID_ARGUMENT empty-ID error, got %v", err)
	}
	// WithState validates that the passed state type matches the agent's State
	// type, rejecting both distinct structs, any, and typed nils.
	type wrongState struct{ X int }
	for _, tc := range []struct {
		name string
		opt  InvocationOption
	}{
		{"wrong struct", WithState(&SessionState[wrongState]{})},
		{"any on typed agent", WithState(&SessionState[any]{})},
		{"nil wrong struct", WithState[wrongState](nil)},
	} {
		if _, err := af.Connect(ctx, tc.opt); !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "WithState") {
			t.Errorf("Connect(%s): err = %v, want INVALID_ARGUMENT naming WithState", tc.name, err)
		}
	}
	if _, err := af.Connect(ctx, WithState(&SessionState[wrongState]{}), WithState(&SessionState[testState]{})); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("Connect(wrong then right WithState): err = %v, want INVALID_ARGUMENT", err)
	}
	// WithSessionID composes with WithSnapshotID: the option layer accepts
	// the pair and the init-level checks (here: unknown snapshot) decide.
	conn, err := af.Connect(ctx, WithSessionID("s"), WithSnapshotID("x"))
	if err != nil {
		t.Fatalf("WithSessionID+WithSnapshotID: expected option layer to accept, got %v", err)
	}
	if _, err := conn.Output(); err == nil {
		t.Error("expected init-level error for unknown snapshot, got nil")
	}
}

func TestAgent_GetSnapshotAction_ReturnsSessionID(t *testing.T) {
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "sessionActionFlow", WithSessionStore(store))

	ctx := context.Background()
	out, err := af.RunText(ctx, "hi")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.SessionID == "" {
		t.Fatal("expected session ID on output")
	}

	action := resolveTestAction[*GetSnapshotRequest, *SessionSnapshot[testState], struct{}](
		reg, action.TypeAgentSnapshot, "sessionActionFlow")
	if action == nil {
		t.Fatal("getSnapshot action not registered")
	}
	resp, err := action.Run(ctx, &GetSnapshotRequest{SnapshotID: out.SnapshotID}, nil)
	if err != nil {
		t.Fatalf("getSnapshot action: %v", err)
	}
	if resp.SessionID != out.SessionID {
		t.Errorf("getSnapshot SessionID = %q, want %q", resp.SessionID, out.SessionID)
	}
}

// TestAgent_ResumeRejectsAbortedRowWithNoState covers an aborted row that
// carries no state. The runtime's finalize lands the state with the status,
// so only a foreign writer leaves one, but it holds no conversation either
// way: resuming it must fail rather than hand back an empty session in place
// of the one the caller asked to continue.
func TestAgent_ResumeRejectsAbortedRowWithNoState(t *testing.T) {
	ctx := context.Background()
	store := newTestInMemStore[testState]()
	af := DefineCustomAgent(newTestRegistry(t), "abortedNoState",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				return nil, nil
			})
		},
		WithSessionStore(store))

	// The runtime's finalize lands an aborted row together with its state,
	// so a stateless one is a foreign writer's; it must still be refused
	// rather than resumed as an empty session.
	snap, err := store.SaveSnapshot(ctx, "",
		func(*SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
			return &SessionSnapshot[testState]{
				SessionID: "sess-no-state",
				Status:    SnapshotStatusAborted,
			}, nil
		})
	if err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}

	if _, err := af.RunText(ctx, "continue", WithSnapshotID(snap.SnapshotID)); err == nil {
		t.Fatal("resume from a stateless aborted snapshot succeeded, want FAILED_PRECONDITION")
	} else if !errors.Is(err, status.ErrFailedPrecondition) {
		t.Errorf("resume error = %v, want FAILED_PRECONDITION", err)
	}
}

func TestAgent_ResumeRejectsAbortingRow(t *testing.T) {
	// An aborting row sits between the flip that stopped its work and the
	// finalize that stamps the state on, so it is never a resume point. The
	// heartbeat decides what the caller is told: a live beat means the
	// finalize is coming and this same ID is the thing to retry; a stale one
	// means the worker died, and the parent is the resume point.
	ctx := context.Background()
	store := newTestInMemStore[testState]()
	af := DefineCustomAgent(newTestRegistry(t), "abortingRow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				return nil, nil
			})
		},
		WithSessionStore(store))

	for _, tc := range []struct {
		name string
		beat time.Time
		want string
	}{
		{"live beat", time.Now(), "retry this same snapshot ID"},
		{"stale beat", time.Now().Add(-2 * defaultHeartbeatTimeout), "resume from its parent snapshot \"parent-1\""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			beat := tc.beat
			snap, err := store.SaveSnapshot(ctx, "",
				func(*SessionSnapshot[testState]) (*SessionSnapshot[testState], error) {
					return &SessionSnapshot[testState]{
						SessionID:   "sess-aborting",
						ParentID:    "parent-1",
						Status:      SnapshotStatusAborting,
						HeartbeatAt: &beat,
					}, nil
				})
			if err != nil {
				t.Fatalf("SaveSnapshot: %v", err)
			}
			_, err = af.RunText(ctx, "continue", WithSnapshotID(snap.SnapshotID))
			if err == nil {
				t.Fatal("resume from an aborting snapshot succeeded, want FAILED_PRECONDITION")
			}
			if !errors.Is(err, status.ErrFailedPrecondition) {
				t.Errorf("resume error = %v, want FAILED_PRECONDITION", err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("resume error = %q, want it to say %q", err.Error(), tc.want)
			}
		})
	}
}

func TestAgent_GetSnapshotMetadataOnly(t *testing.T) {
	// The read option is the typed owner's too: every typed read surface
	// drops the state and nothing else, exactly as the handle's does.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	af := defineLastGoodTestAgent(reg, "typedMetaRead", WithSessionStore(store))

	out, err := af.RunText(context.Background(), "first")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	full, err := af.GetSnapshot(context.Background(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if full.State == nil {
		t.Fatal("full read returned no state")
	}

	for name, read := range map[string]func() (*SessionSnapshot[testState], error){
		"GetSnapshot": func() (*SessionSnapshot[testState], error) {
			return af.GetSnapshot(context.Background(), out.SnapshotID, WithMetadataOnly())
		},
		"GetLatestSnapshot": func() (*SessionSnapshot[testState], error) {
			return af.GetLatestSnapshot(context.Background(), out.SessionID, WithMetadataOnly())
		},
		"DetachedTask.Poll": func() (*SessionSnapshot[testState], error) {
			return af.Task(out.SnapshotID).Poll(context.Background(), WithMetadataOnly())
		},
	} {
		meta, err := read()
		if err != nil {
			t.Fatalf("%s(WithMetadataOnly): %v", name, err)
		}
		if meta.State != nil {
			t.Errorf("%s: meta read returned state: %+v", name, meta.State)
		}
		if meta.Status != full.Status || meta.SessionID != full.SessionID || meta.FinishReason != full.FinishReason {
			t.Errorf("%s: meta read shaped differently from the full read: meta=%+v full=%+v", name, meta, full)
		}
	}
}
