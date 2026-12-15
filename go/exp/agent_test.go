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
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	actionx "genkit.dev/genkit/v2/action/exp"
	"genkit.dev/genkit/v2/internal/tracingtest"
	"genkit.dev/genkit/v2/internal/wire"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

type testState struct {
	Counter int      `json:"counter"`
	Topics  []string `json:"topics,omitempty"`
}

func newTestRegistry(t *testing.T) *genkit.Genkit {
	t.Helper()
	return genkit.MustInit(context.Background(), genkit.WithExperimental())
}

// sendText sends a user text message, failing the test if the send is
// rejected. The few sites that expect the send to race invocation completion
// (e.g. a send after a failing turn) check the error themselves instead.
func sendText[State any](t *testing.T, conn *AgentConnection[State], text string) {
	t.Helper()
	if err := conn.SendText(text); err != nil {
		t.Fatalf("SendText(%q): %v", text, err)
	}
}

// sendTurn sends a user text message and advances the stream to that turn's
// TurnEnd, returning it. It is the send-one-turn-and-wait pattern most
// multi-turn tests share; tests that must inspect intermediate chunks should
// drive Receive directly (see nextTurnEnd).
func sendTurn[State any](t *testing.T, conn *AgentConnection[State], text string) *TurnEnd {
	t.Helper()
	sendText(t, conn, text)
	return nextTurnEnd(t, conn)
}

// drainInBackground consumes conn's stream in a goroutine so the agent's
// responder never blocks on a full stream buffer while the test orchestrates
// a detach or cancellation. The goroutine exits when the stream ends or
// errors. Used by tests that don't inspect the streamed chunks.
func drainInBackground[State any](conn *AgentConnection[State]) {
	go func() {
		for _, err := range conn.Receive() {
			if err != nil {
				return
			}
		}
	}()
}

func TestAgent_BasicMultiTurn(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "basicFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				// Echo back the user's message.
				if input.Message != nil {
					reply := genkit.NewModelTextMessage("echo: " + input.Message.Content[0].Text)
					sess.AddMessages(reply)
				}
				// Mutating custom state streams a customPatch chunk.
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	// Turn 1.
	sendText(t, conn, "hello")
	var turn1Chunks int
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive error: %v", err)
		}
		turn1Chunks++
		if chunk.TurnEnd != nil {
			break
		}
	}
	if turn1Chunks < 2 { // at least customPatch + TurnEnd
		t.Errorf("expected at least 2 chunks in turn 1, got %d", turn1Chunks)
	}

	// Turn 2.
	sendTurn(t, conn, "world")

	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// 2 user messages + 2 echo replies = 4.
	if got := len(response.State.Messages); got != 4 {
		t.Errorf("expected 4 messages, got %d", got)
	}
	if got := response.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2, got %d", got)
	}
}

// TestAgentConnection_Custom_TracksStreamedPatches verifies the client-side
// live custom-state tracking: as Receive yields chunks, AgentConnection applies
// each CustomPatch to an internal copy that Custom() returns. It exercises the
// per-turn whole-document replace (the first patch of a turn re-bases the
// client) followed by an incremental diff within the same turn, and that the
// tracking carries across turns. The server-side patch emission is covered by
// TestAgent_CustomPatchWholeDocumentReplace; this is its client-side complement.
func TestAgentConnection_Custom_TracksStreamedPatches(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "liveCustomFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				// Two mutations per turn: the first emits a whole-document
				// replace, the second an incremental diff.
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				sess.UpdateCustom(func(s testState) testState {
					s.Topics = append(s.Topics, input.Message.Text())
					return s
				})
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// Before any patch arrives, Custom() is the zero value.
	if got, err := conn.Custom(); err != nil || got.Counter != 0 || len(got.Topics) != 0 {
		t.Errorf("Custom() before any turn = %+v (err %v), want zero value", got, err)
	}

	// Turn 1: draining the turn applies the streamed patches (replace + diff).
	sendTurn(t, conn, "alpha")
	got, err := conn.Custom()
	if err != nil {
		t.Fatalf("Custom() after turn 1: %v", err)
	}
	if got.Counter != 1 || !slices.Equal(got.Topics, []string{"alpha"}) {
		t.Errorf("tracked custom after turn 1 = %+v, want {Counter:1 Topics:[alpha]}", got)
	}

	// Turn 2: its first patch is a whole-document replace that re-bases the
	// client; the cumulative tracked state must still be correct.
	sendTurn(t, conn, "beta")
	got, err = conn.Custom()
	if err != nil {
		t.Fatalf("Custom() after turn 2: %v", err)
	}
	if got.Counter != 2 || !slices.Equal(got.Topics, []string{"alpha", "beta"}) {
		t.Errorf("tracked custom after turn 2 = %+v, want {Counter:2 Topics:[alpha beta]}", got)
	}

	conn.Close()
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	// The authoritative final state agrees with what the streamed patches tracked.
	if out.State.Custom.Counter != 2 || !slices.Equal(out.State.Custom.Topics, []string{"alpha", "beta"}) {
		t.Errorf("final state custom = %+v, want {Counter:2 Topics:[alpha beta]}", out.State.Custom)
	}
}

func TestAgent_WithSessionStore(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineCounterAgent(reg, "snapshotFlow", WithSessionStore(store))

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendText(t, conn, "turn1")

	var snapshotIDs []string
	if te := nextTurnEnd(t, conn); te.SnapshotID != "" {
		snapshotIDs = append(snapshotIDs, te.SnapshotID)
	}

	if len(snapshotIDs) != 1 {
		t.Fatalf("expected 1 snapshot from turn, got %d", len(snapshotIDs))
	}

	// Verify the snapshot was persisted.
	snap, err := store.GetSnapshot(ctx, snapshotIDs[0])
	if err != nil {
		t.Fatalf("GetSnapshot failed: %v", err)
	}
	if snap == nil {
		t.Fatal("expected snapshot, got nil")
	}
	if snap.State.Custom.Counter != 1 {
		t.Errorf("expected counter=1 in snapshot, got %d", snap.State.Custom.Counter)
	}

	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// Final snapshot at invocation end.
	if response.SnapshotID == "" {
		t.Error("expected final snapshot ID")
	}
}

// The full span-attribute keys agent identifiers land under: agent.go records
// them as custom metadata (agent:sessionId / agent:snapshotId), which the
// instrumentation stores with the genkit:metadata: prefix.
const (
	sessionIDSpanAttrKey  = "genkit:metadata:" + sessionIDMetaKey
	snapshotIDSpanAttrKey = "genkit:metadata:" + snapshotIDMetaKey
)

// TestAgent_RootSpanCarriesSessionID verifies the agent's root action span is
// stamped with the invocation's session ID under
// "genkit:metadata:agent:sessionId", and that the per-turn spans are left
// untagged. This matches the JS agent, which tags the action span once via
// setCustomMetadataAttributes({'agent:sessionId': ...}) rather than each turn.
func TestAgent_RootSpanCarriesSessionID(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	spans := tracingtest.Capture(t)

	const agentName = "tracedCounterFlow"
	af := defineCounterAgent(reg, agentName)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	sendTurn(t, conn, "turn1")
	sendTurn(t, conn, "turn2")
	conn.Close()

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}
	if out.SessionID == "" {
		t.Fatal("expected a non-empty session ID on the output")
	}

	const attrKey = "genkit:metadata:agent:sessionId"

	// The root action span (named for the agent) carries the session ID.
	root := spans.First(agentName)
	if root == nil {
		t.Fatalf("missing root action span %q", agentName)
	}
	got, ok := tracingtest.Attr(root, attrKey)
	if !ok {
		t.Fatalf("root span %q: missing attribute %q", agentName, attrKey)
	}
	if got != out.SessionID {
		t.Errorf("root span %q: %s = %q, want %q", agentName, attrKey, got, out.SessionID)
	}

	// The per-turn spans are named "runTurn-N" (1-indexed) with type flowStep
	// and no subtype, matching JS's run(); the session ID lives on the root
	// span only.
	for _, turn := range []string{"runTurn-1", "runTurn-2"} {
		span := spans.First(turn)
		if span == nil {
			t.Fatalf("missing span %q", turn)
		}
		if v, ok := tracingtest.Attr(span, attrKey); ok {
			t.Errorf("turn span %q: unexpected attribute %q = %q (want it on the root span only)", turn, attrKey, v)
		}
		if v, _ := tracingtest.Attr(span, "genkit:type"); v != "flowStep" {
			t.Errorf("turn span %q: genkit:type = %q, want %q", turn, v, "flowStep")
		}
		if v, ok := tracingtest.Attr(span, "genkit:metadata:subtype"); ok {
			t.Errorf("turn span %q: unexpected genkit:metadata:subtype = %q (JS's run() sets no subtype)", turn, v)
		}
	}
}

func TestAgent_ClientManagedState(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := defineCounterAgent(reg, "clientStateFlow")

	// Start with client-provided state.
	clientState := &SessionState[testState]{
		Messages: []*genkit.Message{
			genkit.NewUserTextMessage("previous message"),
			genkit.NewModelTextMessage("previous reply"),
		},
		Custom: testState{Counter: 5},
	}

	conn, err := af.Connect(ctx, WithState(clientState))
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendTurn(t, conn, "new message")
	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// 2 previous + 1 new user + 1 reply = 4.
	if got := len(response.State.Messages); got != 4 {
		t.Errorf("expected 4 messages, got %d", got)
	}
	// Counter should be 6 (started at 5, incremented once).
	if got := response.State.Custom.Counter; got != 6 {
		t.Errorf("expected counter=6, got %d", got)
	}
	// No snapshot since no store was configured.
	if response.SnapshotID != "" {
		t.Errorf("expected no snapshot ID without store, got %q", response.SnapshotID)
	}
}

func TestAgent_Artifacts(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "artifactFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {

				resp.SendArtifact(&Artifact{
					Name:  "code.go",
					Parts: []*genkit.Part{genkit.NewTextPart("package main")},
				})

				// Replace artifact with same name.
				resp.SendArtifact(&Artifact{
					Name:  "code.go",
					Parts: []*genkit.Part{genkit.NewTextPart("package main\nfunc main() {}")},
				})

				// Add another artifact.
				resp.SendArtifact(&Artifact{
					Name:  "readme.md",
					Parts: []*genkit.Part{genkit.NewTextPart("# README")},
				})

				sess.AddMessages(genkit.NewModelTextMessage("done"))
				return nil, nil
			})
			if err != nil {
				return nil, err
			}
			return &AgentResult{Artifacts: sess.Artifacts()}, nil
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendText(t, conn, "generate code")
	var receivedArtifacts []*Artifact
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive error: %v", err)
		}
		if chunk.Artifact != nil {
			receivedArtifacts = append(receivedArtifacts, chunk.Artifact)
		}
		if chunk.TurnEnd != nil {
			break
		}
	}
	conn.Close()

	if len(receivedArtifacts) != 3 { // all 3 sends are streamed
		t.Errorf("expected 3 streamed artifacts, got %d", len(receivedArtifacts))
	}

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// Output should have 2 unique artifacts (code.go was replaced).
	if got := len(response.Artifacts); got != 2 {
		t.Errorf("expected 2 artifacts, got %d", got)
	}
}

// TestAgent_ClientManagedState_CallerStateIsolated verifies that the
// framework deep-copies client-managed state at the entry boundary: the
// invocation must not write into the caller's state object (e.g. via
// AddArtifacts' in-place replace), and two invocations given the same
// state object must not share memory.
func TestAgent_ClientManagedState_CallerStateIsolated(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "stateIsolationFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				// Replace the artifact the caller's state carried (the
				// in-place replace path) and extend history.
				resp.SendArtifact(&Artifact{
					Name:  "code.go",
					Parts: []*genkit.Part{genkit.NewTextPart("v2")},
				})
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				return nil, nil
			})
		},
	)

	callerArtifact := &Artifact{
		Name:  "code.go",
		Parts: []*genkit.Part{genkit.NewTextPart("v1")},
	}
	prev := &SessionState[testState]{
		Artifacts: []*Artifact{callerArtifact},
		Messages:  []*genkit.Message{genkit.NewUserTextMessage("previous")},
	}

	out, err := af.RunText(ctx, "turn 1", WithState(prev))
	if err != nil {
		t.Fatalf("RunText failed: %v", err)
	}

	// The caller's state object must be untouched: same artifact pointer
	// and content, no appended messages.
	if prev.Artifacts[0] != callerArtifact {
		t.Error("invocation replaced the artifact inside the caller's state object")
	}
	if got := callerArtifact.Parts[0].Text; got != "v1" {
		t.Errorf("caller's artifact content changed to %q, want %q", got, "v1")
	}
	if got := len(prev.Messages); got != 1 {
		t.Errorf("caller's message slice grew to %d entries, want 1", got)
	}

	// The output reflects the replace: one artifact with the new content.
	if got := len(out.State.Artifacts); got != 1 {
		t.Fatalf("expected 1 artifact in output state, got %d", got)
	}
	if got := out.State.Artifacts[0].Parts[0].Text; got != "v2" {
		t.Errorf("output artifact content = %q, want %q", got, "v2")
	}
}

// TestAgent_InputMessageCloned verifies the session stores a private copy
// of the input message: a caller mutating the message it sent after the
// turn must not change conversation history.
func TestAgent_InputMessageCloned(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "inputCloneFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sent := genkit.NewUserTextMessage("original")
	if err := conn.SendMessage(sent); err != nil {
		t.Fatalf("SendMessage failed: %v", err)
	}
	nextTurnEnd(t, conn)

	// The turn is over, so the message is in session history. Mutating
	// the caller's copy must not reach it.
	sent.Content[0].Text = "mutated"

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}
	if got := len(out.State.Messages); got != 1 {
		t.Fatalf("expected 1 message, got %d", got)
	}
	if got := out.State.Messages[0].Content[0].Text; got != "original" {
		t.Errorf("session history reflects caller's mutation: got %q, want %q", got, "original")
	}
}

// TestAgent_SendArtifact_SynchronousAndCloned verifies SendArtifact's two
// guarantees: the artifact is visible to session reads by the time the
// call returns (Result right after SendArtifact must include it), and the
// session holds a private copy, so the sender's retained pointer cannot
// mutate session state.
func TestAgent_SendArtifact_SynchronousAndCloned(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	var (
		resultArtifacts int
		sessionContent  string
	)
	af := DefineCustomAgent(reg, "syncArtifactFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				a := &Artifact{Name: "out.txt", Parts: []*genkit.Part{genkit.NewTextPart("original")}}
				resp.SendArtifact(a)
				// Visible as soon as SendArtifact returns.
				resultArtifacts = len(sess.Result().Artifacts)
				// The session holds its own copy.
				a.Parts[0] = genkit.NewTextPart("mutated")
				if arts := sess.Artifacts(); len(arts) == 1 {
					sessionContent = arts[0].Parts[0].Text
				}
				return nil, nil
			})
		},
	)

	if _, err := af.RunText(ctx, "go"); err != nil {
		t.Fatalf("RunText failed: %v", err)
	}
	if resultArtifacts != 1 {
		t.Errorf("Result() right after SendArtifact saw %d artifacts, want 1", resultArtifacts)
	}
	if sessionContent != "original" {
		t.Errorf("session artifact content = %q, want %q (sender's mutation must not reach session state)", sessionContent, "original")
	}
}

// TestAgent_TurnEndSnapshot_IncludesSameTurnArtifact verifies that a
// turn-end snapshot captures artifacts sent during that turn: the Send
// side effect applies before the call returns, so the snapshot taken at
// turn end cannot miss it. Turn end is the agent's only snapshot point, so
// the invocation output reuses the turn-end row, which therefore must hold
// the artifact for a later resume.
func TestAgent_TurnEndSnapshot_IncludesSameTurnArtifact(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "turnEndArtifactFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				resp.SendArtifact(&Artifact{
					Name:  "report.md",
					Parts: []*genkit.Part{genkit.NewTextPart("# Report")},
				})
				return nil, nil
			})
		},
		WithSessionStore[testState](store),
	)

	out, err := af.RunText(ctx, "produce the report")
	if err != nil {
		t.Fatalf("RunText failed: %v", err)
	}
	if out.SnapshotID == "" {
		t.Fatal("expected a snapshot ID on the output")
	}
	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot failed: %v", err)
	}
	if snap == nil {
		t.Fatalf("snapshot %q not found", out.SnapshotID)
	}
	if snap.State == nil || len(snap.State.Artifacts) != 1 {
		t.Fatalf("turn-end snapshot missing the artifact sent during the turn: %+v", snap.State)
	}
	if got := snap.State.Artifacts[0].Name; got != "report.md" {
		t.Errorf("snapshot artifact name = %q, want %q", got, "report.md")
	}
}

func TestAgent_SendMessage(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "sendMsgFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	// Send a message via SendMessage.
	err = conn.SendMessage(genkit.NewUserTextMessage("msg1"))
	if err != nil {
		t.Fatalf("SendMessage failed: %v", err)
	}
	nextTurnEnd(t, conn)
	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// The message should have been added.
	if got := len(response.State.Messages); got != 1 {
		t.Errorf("expected 1 message, got %d", got)
	}
}

func TestAgent_SessionContext(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	var retrievedCounter int
	af := DefineCustomAgent(reg, "contextFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				// Session should be retrievable from context.
				ctxSess := SessionFromContext[testState](ctx)
				if ctxSess == nil {
					t.Error("expected session from context")
					return nil, nil
				}
				ctxSess.UpdateCustom(func(s testState) testState {
					s.Counter = 42
					return s
				})
				retrievedCounter = ctxSess.Custom().Counter
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendTurn(t, conn, "test")
	conn.Close()
	conn.Output()

	if retrievedCounter != 42 {
		t.Errorf("expected counter=42 from context, got %d", retrievedCounter)
	}
}

// defineCounterAgent defines a custom agent whose every turn appends a model
// "reply" message and increments the custom counter: the minimal stateful
// turn body shared by the snapshot and state-management tests. opts pass
// through to DefineCustomAgent (e.g. WithSessionStore).
func TestAgent_TurnContext(t *testing.T) {
	ctx := context.Background()

	t.Run("server-managed reserves the ID and persists under it", func(t *testing.T) {
		reg := newTestRegistry(t)
		store := newTestInMemStore[testState]()

		var mu sync.Mutex
		var seen []TurnContext
		af := DefineCustomAgent(reg, "turnCtxServer",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					tc := TurnContextFromContext(ctx)
					if tc == nil {
						return nil, fmt.Errorf("TurnContextFromContext returned nil inside the turn")
					}
					mu.Lock()
					seen = append(seen, *tc)
					mu.Unlock()
					sess.AddMessages(genkit.NewModelTextMessage("reply"))
					return nil, nil
				})
			},
			WithSessionStore(store),
		)

		conn, err := af.Connect(ctx)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		te1 := sendTurn(t, conn, "one")
		te2 := sendTurn(t, conn, "two")
		if _, err := conn.Output(); err != nil {
			t.Fatalf("Output: %v", err)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(seen) != 2 {
			t.Fatalf("got %d turn contexts, want 2", len(seen))
		}

		// Turn 0: fresh session, a reserved ID, no parent.
		if seen[0].TurnIndex != 0 {
			t.Errorf("turn 0 TurnIndex = %d, want 0", seen[0].TurnIndex)
		}
		if seen[0].SnapshotID == "" {
			t.Fatal("turn 0 reserved SnapshotID is empty; want a reserved ID")
		}
		if seen[0].ParentSnapshotID != "" {
			t.Errorf("turn 0 ParentSnapshotID = %q, want empty", seen[0].ParentSnapshotID)
		}
		// The whole point: the ID the handler saw up front is the ID the
		// snapshot persisted under (and the one the TurnEnd chunk reports).
		if seen[0].SnapshotID != te1.SnapshotID {
			t.Errorf("turn 0 reserved ID %q != persisted TurnEnd ID %q", seen[0].SnapshotID, te1.SnapshotID)
		}
		if snap, err := store.GetSnapshot(ctx, seen[0].SnapshotID); err != nil || snap == nil {
			t.Errorf("GetSnapshot(reserved %q) = (%v, %v); want a stored row", seen[0].SnapshotID, snap, err)
		}

		// Turn 1: index advances, parent is turn 0's snapshot, ID is fresh.
		if seen[1].TurnIndex != 1 {
			t.Errorf("turn 1 TurnIndex = %d, want 1", seen[1].TurnIndex)
		}
		if seen[1].SnapshotID != te2.SnapshotID {
			t.Errorf("turn 1 reserved ID %q != persisted TurnEnd ID %q", seen[1].SnapshotID, te2.SnapshotID)
		}
		if seen[1].ParentSnapshotID != seen[0].SnapshotID {
			t.Errorf("turn 1 ParentSnapshotID = %q, want turn 0's %q", seen[1].ParentSnapshotID, seen[0].SnapshotID)
		}
		if seen[1].SnapshotID == seen[0].SnapshotID {
			t.Error("turn 1 reused turn 0's reserved ID; each turn must reserve a fresh one")
		}
	})

	t.Run("client-managed reserves no ID", func(t *testing.T) {
		reg := newTestRegistry(t)

		var mu sync.Mutex
		var seen *TurnContext
		af := DefineCustomAgent(reg, "turnCtxClient",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					tc := TurnContextFromContext(ctx)
					mu.Lock()
					seen = tc
					mu.Unlock()
					return nil, nil
				})
			},
		)

		if _, err := af.RunText(ctx, "hi"); err != nil {
			t.Fatalf("RunText: %v", err)
		}

		mu.Lock()
		defer mu.Unlock()
		if seen == nil {
			t.Fatal("TurnContextFromContext returned nil for a client-managed agent")
		}
		if seen.SnapshotID != "" {
			t.Errorf("client-managed reserved SnapshotID = %q, want empty", seen.SnapshotID)
		}
		if seen.ParentSnapshotID != "" {
			t.Errorf("client-managed ParentSnapshotID = %q, want empty", seen.ParentSnapshotID)
		}
	})
}

func defineCounterAgent(reg *genkit.Genkit, name string, opts ...AgentOption) *Agent[testState] {
	return DefineCustomAgent(reg, name,
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				return nil, nil
			})
		},
		opts...,
	)
}

func (s *cancelAwareStore[State]) GetSnapshot(ctx context.Context, snapshotID string) (*SessionSnapshot[State], error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return s.testInMemStore.GetSnapshot(ctx, snapshotID)
}

// TestAgent_JSONInitRejectsUnknownFields verifies that the agent's JSON init
// paths reject a payload carrying a field the inferred AgentInit schema does not
// declare, surfacing INVALID_ARGUMENT rather than silently dropping it and
// starting a fresh session as if nothing were wrong. This exercises the real
// inferred init schema end to end (the core mechanism is covered by
// TestBidiJSONInitRejectsUnknownFields).
func TestAgent_JSONInitRejectsUnknownFields(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	echo := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
			return nil, nil
		})
	}
	af := DefineCustomAgent(reg, "jsonInitUnknownFields", echo)

	assertRejected := func(t *testing.T, err error) {
		t.Helper()
		if err == nil {
			t.Fatal("expected INVALID_ARGUMENT for unknown init field, got nil")
		}
		if ge := status.Convert(err); ge.Status != status.InvalidArgument {
			t.Errorf("status = %q, want %q (err: %v)", ge.Status, status.InvalidArgument, err)
		}
	}

	badInit := json.RawMessage(`{"bogus":true}`)

	t.Run("ConnectJSON", func(t *testing.T) {
		_, err := af.ConnectJSON(ctx, &actionx.BidiJSONOptions{Init: badInit})
		assertRejected(t, err)
	})

	t.Run("RunBidiJSON", func(t *testing.T) {
		input, err := json.Marshal(&AgentInput{Message: genkit.NewUserTextMessage("hi")})
		if err != nil {
			t.Fatalf("marshal input: %v", err)
		}
		_, err = af.RunBidiJSON(ctx, input, nil, &actionx.BidiJSONOptions{Init: badInit})
		assertRejected(t, err)
	})

	// An empty init object declares no fields, so it passes validation and
	// starts a fresh session.
	t.Run("empty init accepted", func(t *testing.T) {
		conn, err := af.ConnectJSON(ctx, &actionx.BidiJSONOptions{Init: json.RawMessage(`{}`)})
		if err != nil {
			t.Fatalf("ConnectJSON with empty init: %v", err)
		}
		conn.Close()
		if _, err := conn.Output(); err != nil {
			t.Fatalf("Output: %v", err)
		}
	})
}

func TestAgent_SetMessages(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "setMsgsFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				// Replace all messages with just one.
				sess.SetMessages([]*genkit.Message{genkit.NewModelTextMessage("replaced")})
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendTurn(t, conn, "original")
	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// SetMessages replaced everything with 1 message.
	if got := len(response.State.Messages); got != 1 {
		t.Errorf("expected 1 message after SetMessages, got %d", got)
	}
}

// turnSpanState parses a turn span's genkit:output attribute, which the agent
// records as {"state": <session state>} (see turnSpanOutput), and returns the
// embedded state.
func turnSpanState(t *testing.T, span *tracing.SpanData) *SessionState[testState] {
	t.Helper()
	raw, ok := tracingtest.Attr(span, "genkit:output")
	if !ok {
		t.Fatalf("span %q: missing genkit:output attribute", span.DisplayName)
	}
	var out turnSpanOutput[testState]
	if err := json.Unmarshal([]byte(raw), &out); err != nil {
		t.Fatalf("span %q: genkit:output %q is not valid turn output: %v", span.DisplayName, raw, err)
	}
	if out.State == nil {
		t.Fatalf("span %q: genkit:output %q carries no state", span.DisplayName, raw)
	}
	return out.State
}

// TestAgent_TurnSpanOutput verifies each turn span's output is the committed
// session state at turn end, wrapped as {state: ...}. The agent is
// client-managed (no store), so no turn-end snapshot is written and the
// per-turn snapshot-ID attribute is absent.
func TestAgent_TurnSpanOutput(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	spans := tracingtest.Capture(t)

	af := DefineCustomAgent(reg, "turnOutputFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				resp.SendModelChunk(&genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("reply")},
				})
				resp.SendArtifact(&Artifact{
					Name:  "out.txt",
					Parts: []*genkit.Part{genkit.NewTextPart("content")},
				})
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	// Two turns.
	for turn := range 2 {
		sendTurn(t, conn, fmt.Sprintf("turn %d", turn))
	}

	conn.Close()
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// Each turn span's output carries the cumulative state through that turn:
	// the running counter and one user message plus one reply per turn.
	for turn := range 2 {
		name := fmt.Sprintf("runTurn-%d", turn+1)
		span := spans.First(name)
		if span == nil {
			t.Fatalf("missing span %q", name)
		}
		state := turnSpanState(t, span)
		if state.SessionID != out.SessionID {
			t.Errorf("%s: state.sessionId = %q, want %q", name, state.SessionID, out.SessionID)
		}
		if want := turn + 1; state.Custom.Counter != want {
			t.Errorf("%s: state.custom.counter = %d, want %d", name, state.Custom.Counter, want)
		}
		if got, want := len(state.Messages), 2*(turn+1); got != want {
			t.Errorf("%s: len(state.messages) = %d, want %d", name, got, want)
		}
		// An artifact added during the turn rides the committed state too.
		if got := len(state.Artifacts); got != 1 {
			t.Errorf("%s: len(state.artifacts) = %d, want 1", name, got)
		}
		// Client-managed: no snapshot, so no snapshot-ID attribute.
		if v, ok := tracingtest.Attr(span, snapshotIDSpanAttrKey); ok {
			t.Errorf("%s: unexpected %s = %q (client-managed writes no snapshot)", name, snapshotIDSpanAttrKey, v)
		}
	}
}

// TestAgent_TurnSpanOutput_WithSnapshots verifies that for a server-managed
// agent the turn span both carries the persisted snapshot's ID under
// genkit:metadata:agent:snapshotId and records the committed state as its
// {state: ...} output, agreeing with the snapshot the ID points to.
func TestAgent_TurnSpanOutput_WithSnapshots(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	spans := tracingtest.Capture(t)

	af := defineCounterAgent(reg, "turnOutputSnapshotFlow", WithSessionStore(store))

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendText(t, conn, "hello")
	te := nextTurnEnd(t, conn)
	if te.SnapshotID == "" {
		t.Fatal("expected a snapshot ID on the turn-end chunk")
	}
	conn.Close()
	if _, err := conn.Output(); err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	span := spans.First("runTurn-1")
	if span == nil {
		t.Fatal("missing span runTurn-1")
	}

	// The turn span is tagged with the turn-end snapshot's ID.
	got, ok := tracingtest.Attr(span, snapshotIDSpanAttrKey)
	if !ok {
		t.Fatalf("turn span: missing %s", snapshotIDSpanAttrKey)
	}
	if got != te.SnapshotID {
		t.Errorf("turn span %s = %q, want %q (the turn-end snapshot)", snapshotIDSpanAttrKey, got, te.SnapshotID)
	}

	// Its output is the committed state, matching the persisted snapshot.
	state := turnSpanState(t, span)
	if state.Custom.Counter != 1 {
		t.Errorf("turn span state.custom.counter = %d, want 1", state.Custom.Counter)
	}
	snap, err := store.GetSnapshot(ctx, te.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if state.SessionID != snap.SessionID {
		t.Errorf("turn span state.sessionId = %q, want %q (snapshot's session)", state.SessionID, snap.SessionID)
	}
	if got, want := state.Custom.Counter, snap.State.Custom.Counter; got != want {
		t.Errorf("turn span state.custom.counter = %d, want %d (snapshot's counter)", got, want)
	}
}

// TestAgent_CustomPatchWholeDocumentReplace verifies the server emits the first
// custom-state mutation of a turn as a whole-document replace: a single RFC 6902
// replace at the root pointer, which re-bases a client that may not share the
// server's baseline. The client-side effect of this re-basing across turns is
// covered by TestAgentConnection_Custom_TracksStreamedPatches.
func TestAgent_CustomPatchWholeDocumentReplace(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := defineCounterAgent(reg, "wholeDocReplaceFlow")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	sendText(t, conn, "hello")

	var patch JSONPatch
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive: %v", err)
		}
		if chunk.CustomPatch != nil {
			patch = chunk.CustomPatch
			break
		}
		if chunk.TurnEnd != nil {
			break
		}
	}
	conn.Close()

	if len(patch) != 1 || patch[0].Op != JSONPatchOpReplace || patch[0].Path != "" {
		t.Errorf("first customPatch = %+v, want a single whole-document replace at root", patch)
	}
}

// waitForSnapshot polls the store for a snapshot matching the predicate,
// failing the test if it doesn't show up within the timeout.
func waitForSnapshot[State any](
	t *testing.T,
	store SessionStore[State],
	id string,
	timeout time.Duration,
	predicate func(*SessionSnapshot[State]) bool,
) *SessionSnapshot[State] {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		snap, err := store.GetSnapshot(context.Background(), id)
		if err != nil {
			t.Fatalf("GetSnapshot(%q): %v", id, err)
		}
		if snap != nil && predicate(snap) {
			return snap
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("snapshot %q did not satisfy predicate within %s", id, timeout)
	return nil
}

// nextTurnEnd consumes conn's stream until the next TurnEnd chunk and returns
// a copy of it, failing the test if the stream errors or ends first. Use it
// in tests that only need to advance to a turn boundary; tests that must
// inspect intermediate chunks should range over Receive directly.
func nextTurnEnd[State any](t *testing.T, conn *AgentConnection[State]) *TurnEnd {
	t.Helper()
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive: %v", err)
		}
		if chunk.TurnEnd != nil {
			te := *chunk.TurnEnd
			return &te
		}
	}
	t.Fatal("no TurnEnd chunk observed")
	return nil
}

// outputWithin finalizes conn and returns its output, failing the test if
// finalization does not complete within d. Use it in tests where a
// regression would make Output hang rather than fail.
func outputWithin[State any](t *testing.T, conn *AgentConnection[State], d time.Duration) (*AgentOutput[State], error) {
	t.Helper()
	type outcome struct {
		out *AgentOutput[State]
		err error
	}
	done := make(chan outcome, 1)
	go func() {
		out, err := conn.Output()
		done <- outcome{out, err}
	}()
	select {
	case oc := <-done:
		return oc.out, oc.err
	case <-time.After(d):
		t.Fatal("Output did not complete in time; the runtime likely hung")
		return nil, nil
	}
}

// assertGenkitStatus fails the test unless err is a *status.Error with the
// given status.
func assertGenkitStatus(t *testing.T, err error, want status.Name, label string) {
	t.Helper()
	var ge *status.Error
	if !errors.As(err, &ge) {
		t.Errorf("%s: expected *status.Error, got %v", label, err)
		return
	}
	if ge.Status != want {
		t.Errorf("%s: status = %q, want %q", label, ge.Status, want)
	}
}

func (s wrongSessionStore[State]) GetLatestSnapshot(ctx context.Context, sessionID string) (*SessionSnapshot[State], error) {
	return s.SessionStore.GetSnapshot(ctx, s.snapshotID)
}

func (minimalStore[State]) GetSnapshot(context.Context, string) (*SessionSnapshot[State], error) {
	return nil, nil
}

func (minimalStore[State]) GetLatestSnapshot(context.Context, string) (*SessionSnapshot[State], error) {
	return nil, nil
}

func (minimalStore[State]) SaveSnapshot(
	context.Context, string,
	func(*SessionSnapshot[State]) (*SessionSnapshot[State], error),
) (*SessionSnapshot[State], error) {
	return nil, nil
}

func TestAgent_AgentMetadata(t *testing.T) {
	// Verify the metadata["agent"] payload on the agent's action descriptor
	// correctly reports stateManagement and abortable for each combination
	// of store capabilities.
	noopFn := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, nil
	}

	cases := []struct {
		name        string
		define      func(reg *genkit.Genkit, flowName string)
		wantMgmt    AgentStateManagement
		wantAbortab bool
	}{
		{
			name: "no store → client-managed, not abortable",
			define: func(reg *genkit.Genkit, flowName string) {
				DefineCustomAgent(reg, flowName, noopFn)
			},
			wantMgmt:    AgentStateManagementClient,
			wantAbortab: false,
		},
		{
			name: "store missing abort capabilities → server-managed, not abortable",
			define: func(reg *genkit.Genkit, flowName string) {
				DefineCustomAgent(reg, flowName, noopFn,
					WithSessionStore[testState](minimalStore[testState]{}))
			},
			wantMgmt:    AgentStateManagementServer,
			wantAbortab: false,
		},
		{
			name: "store with full capabilities → server-managed, abortable",
			define: func(reg *genkit.Genkit, flowName string) {
				DefineCustomAgent(reg, flowName, noopFn,
					WithSessionStore(newTestInMemStore[testState]()))
			},
			wantMgmt:    AgentStateManagementServer,
			wantAbortab: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newTestRegistry(t)
			flowName := "metaFlow"
			tc.define(reg, flowName)

			// The registry holds the agent's bidi action under the agent key
			// (see Agent.Register); resolve it as a plain action.Any and read
			// its descriptor.
			act := reg.LookupAction(action.NewKey(action.TypeAgent, "", flowName))
			if act == nil {
				t.Fatal("agent action not registered")
			}
			desc := act.Desc()
			raw, ok := desc.Metadata["agent"]
			if !ok {
				t.Fatalf("metadata[\"agent\"] missing; got metadata = %+v", desc.Metadata)
			}
			meta, ok := raw.(AgentMetadata)
			if !ok {
				t.Fatalf("metadata[\"agent\"] type = %T, want AgentMetadata", raw)
			}
			if meta.StateManagement != tc.wantMgmt {
				t.Errorf("stateManagement = %q, want %q", meta.StateManagement, tc.wantMgmt)
			}
			if meta.Abortable != tc.wantAbortab {
				t.Errorf("abortable = %v, want %v", meta.Abortable, tc.wantAbortab)
			}
		})
	}
}

func TestAgent_AgentMetadata_StateSchema(t *testing.T) {
	// metadata["agent"].stateSchema advertises a JSON schema for the agent's
	// custom state type, inferred the same way action input/output schemas
	// are: a struct state yields an object schema with its fields; an
	// unstructured `any` state yields none (omitted).
	readMeta := func(t *testing.T, reg *genkit.Genkit, flowName string) AgentMetadata {
		t.Helper()
		act := reg.LookupAction(action.NewKey(action.TypeAgent, "", flowName))
		if act == nil {
			t.Fatal("agent action not registered")
		}
		meta, ok := act.Desc().Metadata["agent"].(AgentMetadata)
		if !ok {
			t.Fatalf("metadata[\"agent\"] missing or wrong type: %+v", act.Desc().Metadata["agent"])
		}
		return meta
	}

	t.Run("struct state yields an object schema with its fields", func(t *testing.T) {
		reg := newTestRegistry(t)
		DefineCustomAgent(reg, "structStateFlow",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, nil
			})
		meta := readMeta(t, reg, "structStateFlow")
		if meta.StateSchema == nil {
			t.Fatal("expected a state schema for a struct state type")
		}
		if got := meta.StateSchema["type"]; got != "object" {
			t.Errorf("state schema type = %v, want object", got)
		}
		props, ok := meta.StateSchema["properties"].(map[string]any)
		if !ok {
			t.Fatalf("state schema properties = %T, want map", meta.StateSchema["properties"])
		}
		if _, ok := props["counter"]; !ok {
			t.Errorf("state schema missing the 'counter' field: %+v", props)
		}
	})

	t.Run("any state yields no schema", func(t *testing.T) {
		reg := newTestRegistry(t)
		DefineCustomAgent[any](reg, "anyStateFlow",
			func(ctx context.Context, resp Responder, sess *SessionRunner[any]) (*AgentResult, error) {
				return nil, nil
			})
		meta := readMeta(t, reg, "anyStateFlow")
		if meta.StateSchema != nil {
			t.Errorf("expected no state schema for an any state type, got %+v", meta.StateSchema)
		}
	})
}

// TestAgent_CompanionActionAccessors verifies the agent ref hands out the
// same companion actions the registry holds, so transports can mount them
// on custom routes without registry lookups, and that the accessors mirror
// the store's capabilities by returning nil for actions that were not
// registered.
func TestAgent_CompanionActionAccessors(t *testing.T) {
	noopFn := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, nil
	}

	t.Run("no store → no companions", func(t *testing.T) {
		reg := newTestRegistry(t)
		af := DefineCustomAgent(reg, "noCompanions", noopFn)
		if got := af.GetSnapshotAction(); got != nil {
			t.Errorf("GetSnapshotAction() = %v, want nil", got)
		}
		if got := af.WaitForSnapshotAction(); got != nil {
			t.Errorf("WaitForSnapshotAction() = %v, want nil", got)
		}
		if got := af.AbortAction(); got != nil {
			t.Errorf("AbortAction() = %v, want nil", got)
		}
	})

	t.Run("store without aborter → reads and waits, no abort", func(t *testing.T) {
		reg := newTestRegistry(t)
		af := DefineCustomAgent(reg, "getOnly", noopFn,
			WithSessionStore[testState](minimalStore[testState]{}))
		if af.GetSnapshotAction() == nil {
			t.Error("GetSnapshotAction() = nil, want action")
		}
		if af.WaitForSnapshotAction() == nil {
			t.Error("WaitForSnapshotAction() = nil, want action")
		}
		if got := af.AbortAction(); got != nil {
			t.Errorf("AbortAction() = %v, want nil", got)
		}
	})

	t.Run("aborter store → all, identical to the registered actions", func(t *testing.T) {
		reg := newTestRegistry(t)
		af := DefineCustomAgent(reg, "bothCompanions", noopFn,
			WithSessionStore(newTestInMemStore[testState]()))
		if got, want := af.GetSnapshotAction(), reg.LookupAction("/agent-snapshot/bothCompanions"); got == nil || got != want {
			t.Errorf("GetSnapshotAction() = %v, want registered action %v", got, want)
		}
		if got, want := af.WaitForSnapshotAction(), reg.LookupAction("/agent-wait/bothCompanions"); got == nil || got != want {
			t.Errorf("WaitForSnapshotAction() = %v, want registered action %v", got, want)
		}
		if got, want := af.AbortAction(), reg.LookupAction("/agent-abort/bothCompanions"); got == nil || got != want {
			t.Errorf("AbortAction() = %v, want registered action %v", got, want)
		}
	})
}

// TestAgent_Store verifies the agent hands back the store it was
// configured with (so local Go code need not thread a separate reference),
// and nil when the agent is client-managed.
func TestAgent_Store(t *testing.T) {
	noopFn := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, nil
	}

	t.Run("returns the configured store", func(t *testing.T) {
		reg := newTestRegistry(t)
		store := newTestInMemStore[testState]()
		af := DefineCustomAgent(reg, "withStore", noopFn, WithSessionStore[testState](store))
		if got := af.Store(); got != SessionStore[testState](store) {
			t.Errorf("Store() = %v, want the configured store %v", got, store)
		}
		// The returned store is usable directly, and store-specific
		// capabilities are reachable by type assertion.
		if _, ok := af.Store().(SnapshotSubscriber); !ok {
			t.Error("expected the configured store to satisfy SnapshotSubscriber")
		}
	})

	t.Run("nil for a client-managed agent", func(t *testing.T) {
		reg := newTestRegistry(t)
		af := DefineCustomAgent(reg, "noStore", noopFn)
		if got := af.Store(); got != nil {
			t.Errorf("Store() = %v, want nil for a client-managed agent", got)
		}
	})
}

// TestAgent_Description verifies that WithDescription lands on the agent
// action's descriptor as the standard top-level Description (lifted from
// metadata["description"] by core), so reflective tooling and local
// callers read it the same way they read any other action's description.
func TestAgent_Description(t *testing.T) {
	noopFn := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, nil
	}

	t.Run("set via WithDescription", func(t *testing.T) {
		reg := newTestRegistry(t)
		const want = "A concise test agent."
		af := DefineCustomAgent(reg, "described", noopFn, WithDescription(want))
		if got := af.Desc().Description; got != want {
			t.Errorf("Desc().Description = %q, want %q", got, want)
		}
		// It must also be in the metadata map, the place core lifts it
		// from and where the wire descriptor carries it.
		if got, _ := af.Desc().Metadata["description"].(string); got != want {
			t.Errorf("Desc().Metadata[\"description\"] = %q, want %q", got, want)
		}
	})

	t.Run("empty when unset", func(t *testing.T) {
		reg := newTestRegistry(t)
		af := DefineCustomAgent(reg, "undescribed", noopFn)
		if got := af.Desc().Description; got != "" {
			t.Errorf("Desc().Description = %q, want empty", got)
		}
		if _, ok := af.Desc().Metadata["description"]; ok {
			t.Error("expected no description key in metadata when unset")
		}
	})

	t.Run("later WithDescription wins", func(t *testing.T) {
		reg := newTestRegistry(t)
		af := DefineCustomAgent(reg, "twice", noopFn,
			WithDescription("first"), WithDescription("second"))
		if got := af.Desc().Description; got != "second" {
			t.Errorf("Desc().Description = %q, want %q", got, "second")
		}
	})
}

func TestAgent_Metadata(t *testing.T) {
	noopFn := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, nil
	}

	t.Run("DefineCustomAgent applies metadata and preserves framework keys", func(t *testing.T) {
		reg := newTestRegistry(t)
		meta := map[string]any{
			"owner":       "team-a",
			"agent":       "spoofed",
			"bidi":        false,
			"description": "from-meta",
		}
		af := DefineCustomAgent(reg, "meta-agent", noopFn,
			WithMetadata(map[string]any{"old": true}),
			WithMetadata(meta),
			WithMetadata(nil),
			WithDescription("explicit desc"),
		)
		meta["owner"] = "mutated"

		desc := af.Desc()
		if desc.Description != "explicit desc" {
			t.Errorf("Description = %q, want %q", desc.Description, "explicit desc")
		}
		if desc.Metadata["owner"] != "team-a" {
			t.Errorf("Metadata[owner] = %v, want %q", desc.Metadata["owner"], "team-a")
		}
		if _, hasOld := desc.Metadata["old"]; hasOld {
			t.Errorf("Metadata = %v, want later WithMetadata to replace earlier map", desc.Metadata)
		}
		if _, ok := desc.Metadata["agent"].(AgentMetadata); !ok {
			t.Errorf("Metadata[agent] = %T, want AgentMetadata", desc.Metadata["agent"])
		}
		if desc.Metadata["bidi"] != true {
			t.Errorf("Metadata[bidi] = %v, want true", desc.Metadata["bidi"])
		}
		if desc.Metadata["description"] != "explicit desc" {
			t.Errorf("Metadata[description] = %v, want %q", desc.Metadata["description"], "explicit desc")
		}
	})

	t.Run("WithMetadata cannot forge description or remoteAgent when omitted", func(t *testing.T) {
		reg := newTestRegistry(t)
		af := DefineCustomAgent(reg, "no-desc", noopFn,
			WithMetadata(map[string]any{
				"description":               "spoofed",
				wire.RemoteAgentMetadataKey: true,
				"owner":                     "team-b",
			}),
		)
		desc := af.Desc()
		if desc.Description != "" {
			t.Errorf("Description = %q, want empty", desc.Description)
		}
		if _, hasDesc := desc.Metadata["description"]; hasDesc {
			t.Errorf("Metadata[description] = %v, want stripped", desc.Metadata["description"])
		}
		if _, hasRemote := desc.Metadata[wire.RemoteAgentMetadataKey]; hasRemote {
			t.Errorf("Metadata[%s] = %v, want stripped", wire.RemoteAgentMetadataKey, desc.Metadata[wire.RemoteAgentMetadataKey])
		}
		if desc.Metadata["owner"] != "team-b" {
			t.Errorf("Metadata[owner] = %v, want %q", desc.Metadata["owner"], "team-b")
		}
	})

	t.Run("DefinePromptAgent accepts WithMetadata", func(t *testing.T) {
		reg := newTestRegistry(t)
		reg.DefinePrompt[any]("chef", genkit.WithPrompt("cook"))
		af := DefinePromptAgent[testState](reg, "chef",
			WithDescription("cooks"),
			WithMetadata(map[string]any{"cuisine": "french"}),
		)
		desc := af.Desc()
		if desc.Description != "cooks" || desc.Metadata["cuisine"] != "french" {
			t.Errorf("Desc = {Description:%q Metadata:%v}, want cooks and cuisine=french", desc.Description, desc.Metadata)
		}
	})
}

func TestAgent_OptionStateTypeValidation(t *testing.T) {
	type otherState struct{ Name string }

	noopFn := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, nil
	}
	wrongTransform := func(ctx context.Context, s *SessionState[otherState]) (*SessionState[otherState], error) {
		return s, nil
	}
	anyTransform := func(ctx context.Context, s *SessionState[any]) (*SessionState[any], error) {
		return s, nil
	}

	expectPanic := func(t *testing.T, want string, fn func()) {
		t.Helper()
		defer func() {
			r := recover()
			if r == nil || !strings.Contains(fmt.Sprint(r), want) {
				t.Errorf("panic = %v, want one containing %q", r, want)
			}
		}()
		fn()
	}

	t.Run("DefineCustomAgent rejects mismatched WithSessionStore", func(t *testing.T) {
		expectPanic(t, "WithSessionStore", func() {
			DefineCustomAgent(newTestRegistry(t), "badStore", noopFn,
				WithSessionStore(newTestInMemStore[otherState]()))
		})
	})

	t.Run("DefineCustomAgent rejects any store on typed agent", func(t *testing.T) {
		expectPanic(t, "WithSessionStore", func() {
			DefineCustomAgent(newTestRegistry(t), "anyStore", noopFn,
				WithSessionStore(newTestInMemStore[any]()))
		})
	})

	t.Run("DefineCustomAgent rejects nil store with wrong state type", func(t *testing.T) {
		expectPanic(t, "WithSessionStore", func() {
			DefineCustomAgent(newTestRegistry(t), "nilWrongStore", noopFn,
				WithSessionStore[otherState](nil))
		})
	})

	t.Run("DefineCustomAgent rejects mismatched store even when followed by matching store", func(t *testing.T) {
		expectPanic(t, "WithSessionStore", func() {
			DefineCustomAgent(newTestRegistry(t), "badThenGood", noopFn,
				WithSessionStore(newTestInMemStore[otherState]()),
				WithSessionStore(newTestInMemStore[testState]()))
		})
	})

	t.Run("NewCustomAgent rejects mismatched WithStateTransform", func(t *testing.T) {
		expectPanic(t, "WithStateTransform", func() {
			NewCustomAgent("badTransform", noopFn, WithStateTransform(wrongTransform))
		})
	})

	t.Run("NewCustomAgent rejects any transform on typed agent", func(t *testing.T) {
		expectPanic(t, "WithStateTransform", func() {
			NewCustomAgent("anyTransform", noopFn, WithStateTransform(anyTransform))
		})
	})

	t.Run("NewCustomAgent rejects nil transform with wrong state type", func(t *testing.T) {
		expectPanic(t, "WithStateTransform", func() {
			NewCustomAgent("nilWrongTransform", noopFn, WithStateTransform[otherState](nil))
		})
	})

	t.Run("DefineAgent rejects mismatched store before registering prompt", func(t *testing.T) {
		reg := newTestRegistry(t)
		expectPanic(t, "WithSessionStore", func() {
			DefineAgent[testState](reg, "inlineBad", InlinePrompt{genkit.WithPrompt("hi")},
				WithSessionStore(newTestInMemStore[any]()))
		})
		if reg.LookupPrompt("inlineBad") != nil {
			t.Error("DefineAgent registered prompt before validating options")
		}
	})

	t.Run("DefinePromptAgent rejects mismatched store", func(t *testing.T) {
		reg := newTestRegistry(t)
		reg.DefinePrompt[any]("p", genkit.WithPrompt("hi"))
		expectPanic(t, "WithSessionStore", func() {
			DefinePromptAgent[testState](reg, "p", WithSessionStore(newTestInMemStore[otherState]()))
		})
	})
}

// TestWithMaxSnapshotWait_Rejects pins the option's validation: the limit must
// be positive.
func TestWithMaxSnapshotWait_Rejects(t *testing.T) {
	noopFn := func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
		return nil, nil
	}
	tests := []struct {
		name string
		opts []AgentOption
		want string
	}{
		{"zero", []AgentOption{WithMaxSnapshotWait(0)}, "must be positive"},
		{"negative", []AgentOption{WithMaxSnapshotWait(-time.Second)}, "must be positive"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				r := recover()
				if r == nil || !strings.Contains(fmt.Sprint(r), tt.want) {
					t.Errorf("panic = %v, want one containing %q", r, tt.want)
				}
			}()
			DefineCustomAgent(newTestRegistry(t), "capped", noopFn,
				append(tt.opts, WithSessionStore(newTestInMemStore[testState]()))...)
		})
	}
}

// TestAgent_RegisterCarriesCompanions verifies that registering an agent
// ref into another registry brings the companion actions along, so the
// agent travels as a unit (see Agent.Register).
func TestAgent_RegisterCarriesCompanions(t *testing.T) {
	reg := newTestRegistry(t)
	af := DefineCustomAgent(reg, "mover",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, nil
		},
		WithSessionStore(newTestInMemStore[testState]()),
	)

	reg2 := newTestRegistry(t)
	reg2.RegisterActions(af)
	for _, key := range []string{"/agent/mover", "/agent-snapshot/mover", "/agent-abort/mover"} {
		if reg2.LookupAction(key) == nil {
			t.Errorf("action %q missing from the registry after Register", key)
		}
	}

	// The agent key resolves to the bidi run action, not a companion-bearing
	// facade: consumers recover the companions by their own keys (as the loop
	// above and the route builders do), not by asserting an interface on the
	// agent action.
	runAction := reg2.LookupAction("/agent/mover")
	if _, ok := runAction.(actionx.AnyBidi); !ok {
		t.Errorf("registered agent action = %T, want an actionx.AnyBidi", runAction)
	}
	if _, ok := runAction.(interface{ GetSnapshotAction() action.Any }); ok {
		t.Error("registered agent action should be the bidi run action, not the Agent facade")
	}
}

// TestNewCustomAgent_UnregisteredUntilRegister verifies the non-registering
// constructor: the agent is fully usable before it touches a registry, and
// registering it later (the RegisterActions path) surfaces the run
// action and its companions together.
func TestNewCustomAgent_UnregisteredUntilRegister(t *testing.T) {
	ctx := context.Background()
	store := newTestInMemStore[testState]()

	af := NewCustomAgent("standalone",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("hi"))
				return &TurnResult{FinishReason: AgentFinishReasonStop}, nil
			})
		},
		WithSessionStore(store),
	)

	// Companion refs are wired at construction, before any registry.
	if af.GetSnapshotAction() == nil || af.AbortAction() == nil {
		t.Fatal("companion actions should be built by NewCustomAgent before registration")
	}

	// The agent runs without ever being registered: the runtime never
	// consults a registry for a custom agent.
	out, err := af.RunText(ctx, "hello")
	if err != nil {
		t.Fatalf("RunText on unregistered agent: %v", err)
	}
	if out.FinishReason != AgentFinishReasonStop {
		t.Errorf("finishReason = %q, want %q", out.FinishReason, AgentFinishReasonStop)
	}

	// Registering later brings the whole unit into the registry.
	reg := newTestRegistry(t)
	reg.RegisterActions(af)
	for _, key := range []string{"/agent/standalone", "/agent-snapshot/standalone", "/agent-abort/standalone"} {
		if reg.LookupAction(key) == nil {
			t.Errorf("action %q missing after Register", key)
		}
	}
}

func (s *declinedSaveStore[State]) SaveSnapshot(ctx context.Context, id string, fn func(existing *SessionSnapshot[State]) (*SessionSnapshot[State], error)) (*SessionSnapshot[State], error) {
	snap, err := s.testInMemStore.SaveSnapshot(ctx, id, fn)
	if snap == nil && err == nil {
		s.once.Do(func() { close(s.declined) })
	}
	return snap, err
}

func TestAgent_ResultAndOutput_IsolatedFromSession(t *testing.T) {
	// Result() and AgentOutput must contain deep copies of session state so
	// neither the fn (after calling Result) nor the caller (after receiving
	// Output) can mutate session contents through them. Both layers
	// deep-copy: Result for fn-side ergonomics, handleFnDone for defense
	// in depth in case fn returns AgentResult built with raw session
	// pointers instead of going through Result().
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	var (
		sessionMsgAfterMutation string
		sessionArtAfterMutation string
		fnReturnedMessage       *genkit.Message
		fnReturnedArtifact      *Artifact
	)

	af := DefineCustomAgent(reg, "isolation",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("session-msg"))
				sess.AddArtifacts(&Artifact{
					Name:  "orig",
					Parts: []*genkit.Part{genkit.NewTextPart("orig-part")},
				})
				return nil, nil
			}); err != nil {
				return nil, err
			}

			result := sess.Result()
			// Mutate the returned result; must not touch session state.
			result.Message.Content[0].Text = "fn-tainted-msg"
			result.Artifacts[0].Name = "fn-tainted-art"

			// Capture the session view AFTER mutation so the outer test
			// can verify the mutation didn't bleed through.
			msgs := sess.Messages()
			sessionMsgAfterMutation = msgs[len(msgs)-1].Content[0].Text
			arts := sess.Artifacts()
			sessionArtAfterMutation = arts[0].Name

			// Capture the pointers fn is returning so the outer test
			// can verify handleFnDone copied them (i.e., out.Message
			// is not the same pointer as what fn handed back).
			fnReturnedMessage = result.Message
			fnReturnedArtifact = result.Artifacts[0]
			return result, nil
		},
		WithSessionStore(store),
	)

	out, err := af.RunText(context.Background(), "go")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}

	// Result() must have given fn an isolated copy.
	if sessionMsgAfterMutation != "session-msg" {
		t.Errorf("session message tainted by fn mutation of Result(): got %q, want %q",
			sessionMsgAfterMutation, "session-msg")
	}
	if sessionArtAfterMutation != "orig" {
		t.Errorf("session artifact tainted by fn mutation of Result(): got %q, want %q",
			sessionArtAfterMutation, "orig")
	}

	// handleFnDone must have copied fn's returned pointers at the framework
	// boundary, so caller-side mutations cannot reach what fn handed back.
	if out.Message == fnReturnedMessage {
		t.Error("AgentOutput.Message shares pointer with fn's returned message; handleFnDone defensive copy missing")
	}
	if len(out.Artifacts) > 0 && out.Artifacts[0] == fnReturnedArtifact {
		t.Error("AgentOutput.Artifacts[0] shares pointer with fn's returned artifact; handleFnDone defensive copy missing")
	}

	// The persisted snapshot must reflect the un-tainted session state.
	snap, err := store.GetSnapshot(context.Background(), out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if got := snap.State.Messages[len(snap.State.Messages)-1].Content[0].Text; got != "session-msg" {
		t.Errorf("snapshot message tainted: got %q, want %q", got, "session-msg")
	}
	if snap.State.Artifacts[0].Name != "orig" {
		t.Errorf("snapshot artifact tainted: got %q, want %q", snap.State.Artifacts[0].Name, "orig")
	}
}

func TestAgent_ClientManagedState_MintsSessionID(t *testing.T) {
	// With no store configured and a state object that carries no session
	// ID, the framework mints one and stamps it inside the output state,
	// so the client's opaque round-trip picks up a stable conversation
	// identity without tracking a separate field.
	ctx := context.Background()
	reg := newTestRegistry(t)
	af := defineLastGoodTestAgent(reg, "clientSessionFlow")

	out, err := af.RunText(ctx, "hi", WithState(&SessionState[testState]{Custom: testState{Counter: 1}}))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.SessionID == "" {
		t.Fatal("expected minted SessionID for client-managed agent")
	}
	if out.State == nil || out.State.Custom.Counter != 2 {
		t.Fatalf("expected state passthrough with counter=2, got %+v", out.State)
	}
	if out.State.SessionID != out.SessionID {
		t.Errorf("state-carried session ID %q, want output's %q", out.State.SessionID, out.SessionID)
	}
}

func TestAgent_ClientManagedState_SessionIDRoundTrip(t *testing.T) {
	// With no store, the conversation's identity rides inside the state
	// object: an ID carried on SessionState is kept, the fn can read it,
	// and the output echoes it both top-level and inside the state, so
	// resending the state object preserves it across invocations.
	ctx := context.Background()
	reg := newTestRegistry(t)

	var fnSawSessionID string
	af := DefineCustomAgent(reg, "clientPassthroughFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			fnSawSessionID = sess.SessionID()
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				return nil, nil
			})
		},
	)

	out, err := af.RunText(ctx, "hi",
		WithState(&SessionState[testState]{SessionID: "client-chosen-id", Custom: testState{Counter: 1}}))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.SessionID != "client-chosen-id" {
		t.Errorf("output SessionID = %q, want %q", out.SessionID, "client-chosen-id")
	}
	if fnSawSessionID != "client-chosen-id" {
		t.Errorf("fn saw session ID %q, want %q", fnSawSessionID, "client-chosen-id")
	}
	if out.State == nil || out.State.Custom.Counter != 2 {
		t.Fatalf("expected state passthrough with counter=2, got %+v", out.State)
	}
	if out.State.SessionID != "client-chosen-id" {
		t.Errorf("state-carried session ID = %q, want %q", out.State.SessionID, "client-chosen-id")
	}

	// Resending the output state opaquely keeps the identity.
	out2, err := af.RunText(ctx, "again", WithState(out.State))
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out2.SessionID != "client-chosen-id" {
		t.Errorf("round-tripped SessionID = %q, want %q", out2.SessionID, "client-chosen-id")
	}
	if out2.State == nil || out2.State.Custom.Counter != 3 {
		t.Errorf("expected continued state with counter=3, got %+v", out2.State)
	}
}

func TestAgent_ClientManagedState_WithSessionIDRejected(t *testing.T) {
	// WithSessionID is a store lookup; a client-managed agent has no store
	// and carries the conversation's identity inside the state object, so
	// the option is rejected up front.
	ctx := context.Background()
	reg := newTestRegistry(t)
	af := defineLastGoodTestAgent(reg, "clientNoSessionLookupFlow")

	_, err := af.RunText(ctx, "hi", WithSessionID("some-id"))
	if err == nil {
		t.Fatal("expected error for WithSessionID on a client-managed agent")
	}
	if !strings.Contains(err.Error(), "SessionState.SessionID") {
		t.Errorf("expected error to point at SessionState.SessionID, got %q", err.Error())
	}
}

func (s *blockingSaveStore[State]) SaveSnapshot(
	ctx context.Context,
	id string,
	fn func(existing *SessionSnapshot[State]) (*SessionSnapshot[State], error),
) (*SessionSnapshot[State], error) {
	blocked := false
	s.once.Do(func() { blocked = true })
	if blocked {
		close(s.entered)
		<-s.release
	}
	return s.testInMemStore.SaveSnapshot(ctx, id, fn)
}

func TestAgent_SendNilInput_Rejected(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "nilInputFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				if input.Message != nil {
					sess.AddMessages(genkit.NewModelTextMessage("echo: " + input.Message.Text()))
				}
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	if err := conn.Send(nil); err == nil {
		t.Error("expected Send(nil) to fail")
	}

	// The connection must remain usable after the rejected input.
	sendTurn(t, conn, "hello")
	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}
	if got := len(response.State.Messages); got != 2 {
		t.Errorf("expected 2 messages, got %d", got)
	}
}

// TestAgent_Usage pins who counts which model calls: a turn its own, the
// invocation all of its turns, the session state the turns it keeps, and a
// subagent none of its parent's.
func TestAgent_Usage(t *testing.T) {
	// setup defines a model that reports 10 input tokens per call and an
	// agent whose turns call it as many times as the user message says.
	// A turn sent "fail" calls it once and then fails without committing.
	setup := func(t *testing.T, opts ...AgentOption) (*genkit.Genkit, *Agent[testState]) {
		t.Helper()
		reg := newTestRegistry(t)
		defineTestModel(reg, "test/usage", nil, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message: genkit.NewModelTextMessage("ok"),
				Usage:   &genkit.GenerationUsage{InputTokens: 10},
			}, nil
		})
		af := DefineCustomAgent(reg, "counter",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					text := input.Message.Content[0].Text
					calls, _ := strconv.Atoi(text)
					if text == "fail" {
						calls = 1
					}
					for range calls {
						if _, err := reg.Generate(ctx, genkit.WithModelName("test/usage"), genkit.WithPrompt("go")); err != nil {
							return nil, err
						}
					}
					if text == "fail" {
						return nil, errors.New("turn failed")
					}
					return nil, nil
				})
			},
			opts...,
		)
		return reg, af
	}
	inputTokens := func(u *genkit.GenerationUsage) int {
		if u == nil {
			return 0
		}
		return u.InputTokens
	}

	t.Run("turns, invocations, and the session each total their own calls", func(t *testing.T) {
		_, af := setup(t)
		conn, err := af.Connect(t.Context())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		var turns []int
		for _, text := range []string{"2", "1"} {
			sendText(t, conn, text)
			for chunk, err := range conn.Receive() {
				if err != nil {
					t.Fatalf("Receive: %v", err)
				}
				if chunk.TurnEnd != nil {
					turns = append(turns, inputTokens(chunk.TurnEnd.Usage))
					break
				}
			}
		}
		conn.Close()
		out, err := conn.Output()
		if err != nil || out.Error != nil {
			t.Fatalf("Output = (%+v, %v), want success", out.Error, err)
		}
		if !slices.Equal(turns, []int{20, 10}) {
			t.Errorf("TurnEnd input tokens = %v, want [20 10]", turns)
		}
		if got := inputTokens(out.Usage); got != 30 {
			t.Errorf("output input tokens = %d, want 30", got)
		}

		// The next invocation counts only its own calls; the session state
		// carries on from the one it resumed.
		next, err := af.RunText(t.Context(), "1", WithState(out.State))
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		if got := inputTokens(next.Usage); got != 10 {
			t.Errorf("next output input tokens = %d, want 10", got)
		}
		if got := inputTokens(next.State.Usage); got != 40 {
			t.Errorf("next state input tokens = %d, want 40", got)
		}
	})

	t.Run("a failed turn's spend stays in the ledger", func(t *testing.T) {
		_, af := setup(t)
		conn, err := af.Connect(t.Context())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		sendText(t, conn, "1")
		sendText(t, conn, "fail")
		conn.Close()
		out, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		if out.FinishReason != AgentFinishReasonFailed {
			t.Fatalf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
		}
		// The failed turn's messages roll back, but its call was billed, so
		// both the invocation and the resume state count it.
		if got := inputTokens(out.Usage); got != 20 {
			t.Errorf("output input tokens = %d, want 20", got)
		}
		if got := inputTokens(out.State.Usage); got != 20 {
			t.Errorf("state input tokens = %d, want 20", got)
		}
	})

	t.Run("a server-managed failed turn's spend stays in its row", func(t *testing.T) {
		store := newTestInMemStore[testState]()
		_, af := setup(t, WithSessionStore[testState](store))
		conn, err := af.Connect(t.Context())
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		sendText(t, conn, "1")
		sendText(t, conn, "fail")
		conn.Close()
		out, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		// The turn returned no TurnResult, so its messages roll back; the
		// row it still writes is where the next invocation resumes.
		row, err := store.GetSnapshot(t.Context(), out.SnapshotID)
		if err != nil {
			t.Fatalf("GetSnapshot: %v", err)
		}
		if got := inputTokens(row.State.Usage); got != 20 {
			t.Errorf("row input tokens = %d, want 20", got)
		}
	})

	t.Run("a subagent's calls stay out of its parent's usage", func(t *testing.T) {
		reg, child := setup(t)
		parent := DefineCustomAgent(reg, "parent",
			func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
				return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
					out, err := child.RunText(ctx, "2")
					if err != nil {
						return nil, err
					}
					if got := inputTokens(out.Usage); got != 20 {
						t.Errorf("child output input tokens = %d, want 20", got)
					}
					_, err = reg.Generate(ctx, genkit.WithModelName("test/usage"), genkit.WithPrompt("go"))
					return nil, err
				})
			},
		)
		out, err := parent.RunText(t.Context(), "go")
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		if got := inputTokens(out.Usage); got != 10 {
			t.Errorf("parent output input tokens = %d, want 10 (its own call only)", got)
		}
		if got := inputTokens(out.State.Usage); got != 10 {
			t.Errorf("parent state input tokens = %d, want 10", got)
		}
	})
}

// defineQuickDeleteAgent registers a trivial agent that completes each turn at once.
func defineQuickDeleteAgent(t *testing.T, name string, store SessionStore[testState]) *Agent[testState] {
	t.Helper()
	opts := []AgentOption{}
	if store != nil {
		opts = append(opts, WithSessionStore(store))
	}
	return DefineCustomAgent(newTestRegistry(t), name,
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("done"))
				return nil, nil
			})
		},
		opts...,
	)
}

func TestAgent_DeleteSession_CompletedSession(t *testing.T) {
	ctx := context.Background()
	store := newTestInMemStore[testState]()
	agent := defineQuickDeleteAgent(t, "deleteCompleted", store)

	out, err := agent.Run(ctx, &AgentInput{Message: genkit.NewUserTextMessage("hi")})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if out.SessionID == "" || out.SnapshotID == "" {
		t.Fatalf("output has no session/snapshot ID: %+v", out)
	}

	removed, err := agent.DeleteSession(ctx, out.SessionID)
	if err != nil || !removed {
		t.Fatalf("DeleteSession = %v, %v; want true, nil", removed, err)
	}
	if got, err := store.GetSnapshot(ctx, out.SnapshotID); err != nil || got != nil {
		t.Errorf("snapshot survived the delete: %v, %v", got, err)
	}
	// Idempotent.
	if removed, err := agent.DeleteSession(ctx, out.SessionID); err != nil || removed {
		t.Errorf("second DeleteSession = %v, %v; want false, nil", removed, err)
	}
	// Resuming by snapshot ID now fails; by session ID it starts fresh.
	if _, err := agent.Run(ctx, &AgentInput{Message: genkit.NewUserTextMessage("again")}, WithSnapshotID(out.SnapshotID)); err == nil {
		t.Error("resume by snapshot ID after delete succeeded, want an error")
	}
	fresh, err := agent.Run(ctx, &AgentInput{Message: genkit.NewUserTextMessage("again")}, WithSessionID(out.SessionID))
	if err != nil {
		t.Fatalf("resume by session ID: %v", err)
	}
	row, err := store.GetSnapshot(ctx, fresh.SnapshotID)
	if err != nil || row == nil || row.ParentID != "" {
		t.Errorf("resumed session row = %+v, %v; want a fresh root", row, err)
	}
}

func TestAgent_DeleteSession_AbortsPendingRunAndDoesNotResurrect(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	store.saved = make(chan string, 64)
	agent, entered, release := defineGatedAgent(t, reg, "deletePending", store)

	task, err := agent.RunDetached(ctx, &AgentInput{Message: genkit.NewUserTextMessage("go")})
	if err != nil {
		t.Fatalf("RunDetached: %v", err)
	}
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("background work did not start")
	}
	pending, err := store.GetSnapshot(ctx, task.SnapshotID())
	if err != nil || pending == nil || pending.Status != SnapshotStatusPending {
		t.Fatalf("pending row = %+v, %v", pending, err)
	}

	if removed, err := agent.DeleteSession(ctx, pending.SessionID); err != nil || !removed {
		t.Fatalf("DeleteSession = %v, %v; want true, nil", removed, err)
	}

	// Let the worker finish whichever way it will. Its last write is the
	// finalize of the pending row, so wait for that attempt rather than sleeping;
	// nothing may be written back.
	for len(store.saved) > 0 {
		<-store.saved
	}
	close(release)
	deadline := time.After(5 * time.Second)
settled:
	for {
		select {
		case id := <-store.saved:
			if id == task.SnapshotID() {
				break settled
			}
		case <-deadline:
			t.Fatal("worker never finalized the deleted pending row")
		}
	}
	if n := store.snapshotCount(); n != 0 {
		t.Errorf("store holds %d rows after the delete, want 0 (session came back)", n)
	}
}

func TestAgent_DeleteSession_Errors(t *testing.T) {
	ctx := context.Background()

	t.Run("client-managed agent", func(t *testing.T) {
		agent := defineQuickDeleteAgent(t, "deleteNoStore", nil)
		if _, err := agent.DeleteSession(ctx, "s"); !errors.Is(err, ErrSessionStoreNotConfigured) {
			t.Errorf("error = %v, want ErrSessionStoreNotConfigured", err)
		}
	})

	t.Run("store without the capability", func(t *testing.T) {
		// Embedding the interface hides DeleteSession.
		agent := defineQuickDeleteAgent(t, "deleteUnsupported", struct{ SessionStore[testState] }{newTestInMemStore[testState]()})
		if _, err := agent.DeleteSession(ctx, "s"); !errors.Is(err, status.ErrFailedPrecondition) {
			t.Errorf("error = %v, want FAILED_PRECONDITION", err)
		}
	})

	t.Run("empty session ID", func(t *testing.T) {
		agent := defineQuickDeleteAgent(t, "deleteEmptyID", newTestInMemStore[testState]())
		if _, err := agent.DeleteSession(ctx, ""); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("error = %v, want INVALID_ARGUMENT", err)
		}
	})
}

func TestAgent_DeleteSession_ProceedsWhenAbortFails(t *testing.T) {
	ctx := context.Background()
	inner := newTestInMemStore[testState]()
	// A transient failure looking up the latest snapshot must not stop the
	// delete: the store still removes the rows and rejects late writers.
	store := &failingLatestStore{testInMemStore: inner}
	agent := defineQuickDeleteAgent(t, "deleteLookupFails", store)

	out, err := agent.Run(ctx, &AgentInput{Message: genkit.NewUserTextMessage("hi")})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	store.fail = true
	removed, err := agent.DeleteSession(ctx, out.SessionID)
	if err != nil || !removed {
		t.Fatalf("DeleteSession = %v, %v; want true, nil", removed, err)
	}
	if n := inner.snapshotCount(); n != 0 {
		t.Errorf("store holds %d rows, want 0", n)
	}
}

// failingLatestStore fails GetLatestSnapshot once fail is set.
type failingLatestStore struct {
	*testInMemStore[testState]
	fail bool
}

func (s *failingLatestStore) GetLatestSnapshot(ctx context.Context, sessionID string) (*SessionSnapshot[testState], error) {
	if s.fail {
		return nil, errors.New("transient store failure")
	}
	return s.testInMemStore.GetLatestSnapshot(ctx, sessionID)
}

// constructors holds one closure per exported Define* entry point in this
// package. Each calls its constructor with throwaway arguments: the
// experimental guard runs before anything else, so the nil prompt/func is never
// dereferenced.
var constructors = map[string]func(g *genkit.Genkit){
	"DefineAgent":       func(g *genkit.Genkit) { DefineAgent[any](g, "a", nil) },
	"DefinePromptAgent": func(g *genkit.Genkit) { DefinePromptAgent[any](g, "a") },
	"DefineCustomAgent": func(g *genkit.Genkit) { DefineCustomAgent[any](g, "a", nil) },
}

// TestExperimentalGate pins the contract that the experimental surface is
// unreachable unless the Genkit instance opted in via genkit.WithExperimental.
func TestExperimentalGate(t *testing.T) {
	t.Run("panics without WithExperimental", func(t *testing.T) {
		for name, call := range constructors {
			t.Run(name, func(t *testing.T) {
				g := genkit.MustInit(context.Background())
				defer func() {
					r := recover()
					if r == nil {
						t.Fatalf("%s did not panic without genkit.WithExperimental()", name)
					}
					if msg := fmt.Sprint(r); !strings.Contains(msg, "WithExperimental") {
						t.Errorf("%s panic does not point at the fix: %q", name, msg)
					}
				}()
				call(g)
			})
		}
	})

	t.Run("opens the gate with WithExperimental", func(t *testing.T) {
		g := genkit.MustInit(context.Background(), genkit.WithExperimental())
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("guard panicked with genkit.WithExperimental() set: %v", r)
			}
		}()
		requireExperimental(g, "test")
	})
}

func TestAgent_DescStateSchemaIsolated(t *testing.T) {
	reg := newTestRegistry(t)
	af := DefineCustomAgent(reg, "schemaAgent",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return sess.Result(), nil
		},
	)

	d1 := af.Desc()
	meta1, ok := d1.Metadata["agent"].(AgentMetadata)
	if !ok || meta1.StateSchema == nil {
		t.Fatalf("Desc().Metadata[agent] = %T (%+v), want AgentMetadata with StateSchema", d1.Metadata["agent"], d1.Metadata["agent"])
	}
	meta1.StateSchema["type"] = "mutated"

	d2 := af.Desc()
	meta2 := d2.Metadata["agent"].(AgentMetadata)
	if got := meta2.StateSchema["type"]; got == "mutated" {
		t.Errorf("AgentMetadata.StateSchema mutation leaked across Desc() calls")
	}
}
