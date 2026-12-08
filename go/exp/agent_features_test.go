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
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// A prompt-backed agent hands its conversation to the prompt's render rather
// than splicing it in afterwards, so where the history lands is the prompt's
// decision. These tests pin each placement rule against the model requests the
// turns actually produce, and against what the session is left holding.

// recordingModel defines a model that records every request it receives and
// replies with scripted text, falling back to "reply" once the script is
// exhausted.
func recordingModel(t *testing.T, r *genkit.Genkit, name string, replies ...string) *[]*genkit.ModelRequest {
	t.Helper()
	var requests []*genkit.ModelRequest
	turn := 0
	defineTestModel(r, name, &genkit.ModelOptions{
		Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true, Tools: true},
	}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		requests = append(requests, req)
		text := "reply"
		if turn < len(replies) {
			text = replies[turn]
		}
		turn++
		resp := &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage(text)}
		if cb != nil {
			if err := cb(ctx, &genkit.ModelResponseChunk{Content: resp.Message.Content}); err != nil {
				return nil, err
			}
		}
		return resp, nil
	})
	return &requests
}

// summarize renders messages as "role:text" for whole-conversation assertions.
func summarize(messages []*genkit.Message) []string {
	out := make([]string, 0, len(messages))
	for _, m := range messages {
		out = append(out, string(m.Role)+":"+strings.TrimSpace(m.Text()))
	}
	return out
}

func assertConversation(t *testing.T, got []*genkit.Message, want []string) {
	t.Helper()
	if summary := summarize(got); !slices.Equal(summary, want) {
		t.Errorf("conversation =\n  %q\nwant\n  %q", summary, want)
	}
}

// runTurns drives an agent through the given user messages on one connection
// and returns the final session messages.
func runTurns(t *testing.T, af *Agent[testState], texts ...string) []*genkit.Message {
	t.Helper()
	ctx := context.Background()
	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	for _, text := range texts {
		sendTurn(t, conn, text)
	}
	if err := conn.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	return out.State.Messages
}

// TestPromptAgent_HistoryPlacement covers each way a prompt can place the
// conversation it is handed, across two turns so accumulation is visible.
func TestPromptAgent_HistoryPlacement(t *testing.T) {
	// The prompt declares nothing, so the conversation is the whole middle:
	// [system, ...history].
	t.Run("system only", func(t *testing.T) {
		reg := newTestRegistry(t)
		reqs := recordingModel(t, reg, "test/order1", "a1", "a2")
		af := DefineAgent[testState](reg, "orderSystemOnly", InlinePrompt{
			genkit.WithModelName("test/order1"),
			genkit.WithSystem("Be helpful."),
		})

		session := runTurns(t, af, "q1", "q2")

		assertConversation(t, (*reqs)[1].Messages, []string{
			"system:Be helpful.", "user:q1", "model:a1", "user:q2",
		})
		// The system message is the prompt's, so it is re-rendered every
		// turn and never accumulates in the session.
		assertConversation(t, session, []string{
			"user:q1", "model:a1", "user:q2", "model:a2",
		})
	})

	// With a user prompt the conversation goes between it and the system
	// message, so the template's turn stays last. The agent loop used to
	// append history after the whole render, which put the template's user
	// turn ahead of the conversation.
	t.Run("system and user prompt", func(t *testing.T) {
		reg := newTestRegistry(t)
		reqs := recordingModel(t, reg, "test/order2", "a1", "a2")
		af := DefineAgent[testState](reg, "orderSystemPrompt", InlinePrompt{
			genkit.WithModelName("test/order2"),
			genkit.WithSystem("Be helpful."),
			genkit.WithPrompt("Be concise."),
		})

		session := runTurns(t, af, "q1", "q2")

		assertConversation(t, (*reqs)[1].Messages, []string{
			"system:Be helpful.", "user:q1", "model:a1", "user:q2", "user:Be concise.",
		})
		assertConversation(t, session, []string{
			"user:q1", "model:a1", "user:q2", "model:a2",
		})
	})

	// {{history}} puts the conversation exactly where the template says.
	t.Run("messages template with history marker", func(t *testing.T) {
		reg := newTestRegistry(t)
		reqs := recordingModel(t, reg, "test/order3", "a1", "a2")
		af := DefineAgent[testState](reg, "orderMarker", InlinePrompt{
			genkit.WithModelName("test/order3"),
			genkit.WithSystem("Be helpful."),
			genkit.WithMessagesTemplate(`{{role "user"}}Here is the conversation so far:
{{history}}
{{role "model"}}Now respond to the latest message.`),
		})

		session := runTurns(t, af, "q1", "q2")

		assertConversation(t, (*reqs)[1].Messages, []string{
			"system:Be helpful.",
			"user:Here is the conversation so far:",
			"user:q1", "model:a1", "user:q2",
			"model:Now respond to the latest message.",
		})
		assertConversation(t, session, []string{
			"user:q1", "model:a1", "user:q2", "model:a2",
		})
	})

	// Without the marker, dotprompt inserts the conversation before the
	// template's final user message.
	t.Run("messages template without marker", func(t *testing.T) {
		reg := newTestRegistry(t)
		reqs := recordingModel(t, reg, "test/order4", "a1", "a2")
		af := DefineAgent[testState](reg, "orderNoMarker", InlinePrompt{
			genkit.WithModelName("test/order4"),
			genkit.WithMessagesTemplate(`{{role "model"}}I am ready.
{{role "user"}}Answer carefully.`),
		})

		session := runTurns(t, af, "q1", "q2")

		assertConversation(t, (*reqs)[1].Messages, []string{
			"model:I am ready.",
			"user:q1", "model:a1", "user:q2",
			"user:Answer carefully.",
		})
		assertConversation(t, session, []string{
			"user:q1", "model:a1", "user:q2", "model:a2",
		})
	})

	// A function owns the conversation outright: it reads what it was handed
	// and decides what survives. Trimming is the context-window case, and it
	// is what the loop could not express while history was appended after
	// the render.
	t.Run("messages function trims history", func(t *testing.T) {
		reg := newTestRegistry(t)
		reqs := recordingModel(t, reg, "test/order5", "a1", "a2", "a3")
		af := DefineAgent[testState](reg, "orderTrim", InlinePrompt{
			genkit.WithModelName("test/order5"),
			genkit.WithSystem("Be helpful."),
			genkit.WithMessagesFn(func(ctx context.Context, _ any) ([]*genkit.Message, error) {
				history := genkit.HistoryFromContext(ctx)
				if len(history) <= 2 {
					return history, nil
				}
				dropped := len(history) - 2
				note := genkit.NewUserTextMessage(fmt.Sprintf("(%d earlier messages omitted)", dropped))
				return append([]*genkit.Message{note}, history[dropped:]...), nil
			}),
		})

		session := runTurns(t, af, "q1", "q2", "q3")

		// Turn 3 sees the note plus the last two messages, not the whole
		// transcript.
		assertConversation(t, (*reqs)[2].Messages, []string{
			"system:Be helpful.",
			"user:(2 earlier messages omitted)",
			"model:a2", "user:q3",
		})
		// The session holds the conversation the prompt placed, so the
		// compaction persists rather than being recomputed from an
		// ever-growing transcript every turn. The note is the prompt's, so
		// it is dropped as scaffolding.
		assertConversation(t, session, []string{
			"model:a2", "user:q3", "model:a3",
		})
	})

	// Static messages are content the prompt already produced, so the
	// conversation is not spliced in on top of them. The caller's messages
	// are placed only by a prompt that asks for them, or by one that
	// declares no conversation at all.
	t.Run("static messages own the conversation", func(t *testing.T) {
		reg := newTestRegistry(t)
		reqs := recordingModel(t, reg, "test/order6", "a1", "a2")
		af := DefineAgent[testState](reg, "orderStatic", InlinePrompt{
			genkit.WithModelName("test/order6"),
			genkit.WithSystem("Be helpful."),
			genkit.WithMessages(genkit.NewUserTextMessage("example in"), genkit.NewModelTextMessage("example out")),
		})

		session := runTurns(t, af, "q1", "q2")

		assertConversation(t, (*reqs)[1].Messages, []string{
			"system:Be helpful.", "user:example in", "model:example out",
		})
		// Nothing from the session reached the request, so the turn's own
		// reply is all that comes back into it and the conversation never
		// accumulates. This is the sharp end of the ownership rule: a
		// prompt that declares static messages and never places the
		// conversation has no conversation.
		assertConversation(t, session, []string{"model:a2"})
	})
}

// TestPromptAgent_HistoryTagStrippedBeforeModel pins that the marker used to
// tell the session's messages from the prompt's scaffolding never reaches the
// model, and that neither marker survives into the session.
func TestPromptAgent_HistoryTagStrippedBeforeModel(t *testing.T) {
	reg := newTestRegistry(t)
	reqs := recordingModel(t, reg, "test/tagcheck", "a1", "a2")
	af := DefineAgent[testState](reg, "tagCheck", InlinePrompt{
		genkit.WithModelName("test/tagcheck"),
		genkit.WithSystem("Be helpful."),
	})

	session := runTurns(t, af, "q1", "q2")

	for i, m := range (*reqs)[1].Messages {
		if _, ok := m.Metadata[sessionMessageKey]; ok {
			t.Errorf("request message %d (%s) carries %s: %v", i, m.Role, sessionMessageKey, m.Metadata)
		}
	}
	// The scaffolding tag is what the loop filters on, and what middleware
	// reads through IsPromptMessage, so it must be present on the system
	// message and absent from the conversation.
	if !IsPromptMessage((*reqs)[1].Messages[0]) {
		t.Errorf("system message is not tagged %s", promptMessageKey)
	}
	for i, m := range (*reqs)[1].Messages[1:] {
		if IsPromptMessage(m) {
			t.Errorf("history message %d (%s) is tagged %s", i, m.Role, promptMessageKey)
		}
	}
	for i, m := range session {
		if _, ok := m.Metadata[sessionMessageKey]; ok {
			t.Errorf("session message %d carries %s: %v", i, sessionMessageKey, m.Metadata)
		}
		if _, ok := m.Metadata[promptMessageKey]; ok {
			t.Errorf("session message %d carries %s: %v", i, promptMessageKey, m.Metadata)
		}
	}
}

// TestPromptAgent_StateReachesContentFunction covers the other half of what a
// content function can read during an agent turn: the live session, and through
// it the custom state, which is how a prompt adapts to what earlier turns
// established.
func TestPromptAgent_StateReachesContentFunction(t *testing.T) {
	reg := newTestRegistry(t)

	// A tool is the write side: it reaches the live session from its context
	// and updates the custom state, which the next turn's render sees.
	bump := defineTestTool(reg, "bump", "increments the counter",
		func(tc context.Context, _ struct{}) (string, error) {
			sess := SessionFromContext[testState](tc)
			if sess == nil {
				return "", fmt.Errorf("no session on the tool context")
			}
			sess.UpdateCustom(func(s testState) testState {
				s.Counter++
				return s
			})
			return "ok", nil
		})

	// Calls bump once per turn, then answers on the pass that carries the
	// tool's response.
	var systemSeen []string
	defineTestModel(reg, "test/statefn", &genkit.ModelOptions{
		Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true, Tools: true},
	}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		for _, m := range req.Messages {
			if m.Role == genkit.RoleSystem {
				systemSeen = append(systemSeen, m.Text())
			}
		}
		for _, p := range req.Messages[len(req.Messages)-1].Content {
			if p.IsToolResponse() {
				return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("done")}, nil
			}
		}
		return &genkit.ModelResponse{Request: req, Message: genkit.NewModelMessage(
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "bump", Input: map[string]any{}}),
		)}, nil
	})

	var renders int
	af := DefineAgent[testState](reg, "stateFnAgent", InlinePrompt{
		genkit.WithModelName("test/statefn"),
		genkit.WithTools(bump),
		genkit.WithSystemFn(func(ctx context.Context, _ any) (string, error) {
			renders++
			sess := SessionFromContext[testState](ctx)
			if sess == nil {
				return "", fmt.Errorf("no session on the render context")
			}
			return fmt.Sprintf("counter=%d", sess.Custom().Counter), nil
		}),
	})

	runTurns(t, af, "q1", "q2")

	if renders != 2 {
		t.Errorf("system function ran %d times, want one render per turn", renders)
	}
	// One render per turn, so turn 2 is told what turn 1's tool wrote. The
	// system message is rendered once and reused across the tool loop, so it
	// reaches the model twice per turn with the same text.
	if want := []string{"counter=0", "counter=0", "counter=1", "counter=1"}; !slices.Equal(systemSeen, want) {
		t.Errorf("system messages = %q, want %q", systemSeen, want)
	}
}

// collectTurnPatches consumes one turn's chunks, returning the customPatch from
// each chunk that carries one (in stream order). Consuming via Receive also
// updates the connection's tracked custom state.
func collectTurnPatches(t *testing.T, conn *AgentConnection[testState]) []JSONPatch {
	t.Helper()
	var patches []JSONPatch
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive: %v", err)
		}
		if len(chunk.CustomPatch) > 0 {
			patches = append(patches, chunk.CustomPatch)
		}
		if chunk.TurnEnd != nil {
			break
		}
	}
	return patches
}

// TestCustomPatch_PerTurnRebaseAndIncremental verifies that the first patch of
// every turn is a whole-document replace and later patches in the same turn are
// minimal incremental diffs.
func TestCustomPatch_PerTurnRebaseAndIncremental(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "cp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				// Two mutations: first emits a whole-document replace, the
				// second an incremental diff against the first.
				sess.UpdateCustom(func(s testState) testState { s.Counter++; return s })
				sess.UpdateCustom(func(s testState) testState { s.Counter++; return s })
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer conn.Output()

	// Turn 1.
	if err := conn.SendText("hi"); err != nil {
		t.Fatalf("SendText: %v", err)
	}
	patches := collectTurnPatches(t, conn)
	if len(patches) != 2 {
		t.Fatalf("turn 1: expected 2 customPatch chunks, got %d", len(patches))
	}
	if op := patches[0][0]; len(patches[0]) != 1 || op.Op != JSONPatchOpReplace || op.Path != "" {
		t.Errorf("turn 1 first patch: want whole-document replace, got %s", patchString(patches[0]))
	}
	if op := patches[1][0]; len(patches[1]) != 1 || op.Op != JSONPatchOpReplace || op.Path != "/counter" {
		t.Errorf("turn 1 second patch: want replace /counter, got %s", patchString(patches[1]))
	}

	// Turn 2: the first patch re-bases the client with another whole-document
	// replace even though only /counter changed since the previous turn.
	if err := conn.SendText("hi"); err != nil {
		t.Fatalf("SendText: %v", err)
	}
	patches = collectTurnPatches(t, conn)
	if len(patches) != 2 {
		t.Fatalf("turn 2: expected 2 customPatch chunks, got %d", len(patches))
	}
	if op := patches[0][0]; op.Path != "" {
		t.Errorf("turn 2 first patch: want whole-document replace (path \"\"), got %s", patchString(patches[0]))
	}
}

// TestCustomPatch_ClientTracksLiveCustom verifies the connection applies the
// streamed patches so Custom reflects the server's state.
func TestCustomPatch_ClientTracksLiveCustom(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "cp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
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

	// Before any patch, Custom is the zero value.
	if got, err := conn.Custom(); err != nil || got.Counter != 0 {
		t.Errorf("initial Custom = %+v (err %v), want zero value", got, err)
	}

	conn.SendText("alpha")
	collectTurnPatches(t, conn)
	conn.SendText("beta")
	collectTurnPatches(t, conn)

	got, err := conn.Custom()
	if err != nil {
		t.Fatalf("Custom: %v", err)
	}
	if got.Counter != 2 {
		t.Errorf("tracked counter = %d, want 2", got.Counter)
	}
	if want := []string{"alpha", "beta"}; len(got.Topics) != 2 || got.Topics[0] != want[0] || got.Topics[1] != want[1] {
		t.Errorf("tracked topics = %v, want %v", got.Topics, want)
	}

	conn.Close()
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	// The live-tracked custom agrees with the authoritative final state.
	if out.State.Custom.Counter != got.Counter {
		t.Errorf("tracked counter %d != final state counter %d", got.Counter, out.State.Custom.Counter)
	}
}

// TestCustomPatch_HonorsStateTransform verifies the diff is computed on the
// client-facing custom value (after WithStateTransform), so redaction reaches
// the wire.
func TestCustomPatch_HonorsStateTransform(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "cp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.UpdateCustom(func(s testState) testState {
					s.Counter = 5
					s.Topics = []string{"secret"}
					return s
				})
				return nil, nil
			})
		},
		// Redact Topics on the way out to the client.
		WithStateTransform(func(ctx context.Context, st *SessionState[testState]) (*SessionState[testState], error) {
			st.Custom.Topics = nil
			return st, nil
		}),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer conn.Output()

	conn.SendText("hi")
	collectTurnPatches(t, conn)

	got, err := conn.Custom()
	if err != nil {
		t.Fatalf("Custom: %v", err)
	}
	if got.Counter != 5 {
		t.Errorf("counter = %d, want 5", got.Counter)
	}
	if len(got.Topics) != 0 {
		t.Errorf("topics should be redacted on the wire, got %v", got.Topics)
	}
}

// TestCustomPatch_StateTransformErrorFailsInvocationClosed verifies a state
// transform that errors while shaping a streamed custom delta fails the
// invocation closed: the patch is withheld (no delta reaches the wire) and the
// invocation resolves as a failed output carrying the transform's status.
func TestCustomPatch_StateTransformErrorFailsInvocationClosed(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "cp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.UpdateCustom(func(s testState) testState {
					s.Counter = 5
					return s
				})
				return nil, nil
			})
		},
		WithStateTransform(func(_ context.Context, st *SessionState[testState]) (*SessionState[testState], error) {
			return nil, status.Errorf(status.ErrPermissionDenied, "cannot shape custom state")
		}),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	conn.SendText("go")
	// The transform errors before any delta is emitted, so no customPatch
	// reaches the wire; the stream ends as the invocation fails.
	if patches := collectTurnPatches(t, conn); len(patches) != 0 {
		t.Errorf("customPatches on the wire = %d, want 0 (withheld, fail-closed)", len(patches))
	}

	out, err := outputWithin(t, conn, 2*time.Second)
	if err != nil {
		t.Fatalf("expected a graceful failed output, got error: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
	}
	if out.Error == nil || out.Error.Status != status.PermissionDenied {
		t.Errorf("Error = %+v, want status %q from the transform", out.Error, status.PermissionDenied)
	}
	// The sentinel has to survive the failure path too, not just the status
	// name: the runtime rebuilds the error onto the output, and a caller that
	// branches with errors.Is would silently stop matching if it didn't.
	if !errors.Is(out.Error, status.ErrPermissionDenied) {
		t.Errorf("Error = %+v, want it to match status.ErrPermissionDenied", out.Error)
	}
}

// TestCustomPatch_ConcurrentMutations exercises the patcher's locking when
// custom state is mutated from several goroutines at once: the streamed patches
// must converge on the final state, and there must be no data race (run with
// -race). The last patcher emit observes all completed increments, so the
// client's tracked custom equals the final counter.
func TestCustomPatch_ConcurrentMutations(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	const n = 30

	af := DefineCustomAgent(reg, "cp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				var wg sync.WaitGroup
				for range n {
					wg.Add(1)
					go func() {
						defer wg.Done()
						sess.UpdateCustom(func(s testState) testState { s.Counter++; return s })
					}()
				}
				wg.Wait()
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	conn.SendText("go")
	collectTurnPatches(t, conn) // drains concurrently with the producers

	got, err := conn.Custom()
	if err != nil {
		t.Fatalf("Custom: %v", err)
	}
	if got.Counter != n {
		t.Errorf("tracked counter = %d, want %d", got.Counter, n)
	}

	conn.Close()
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.State.Custom.Counter != n {
		t.Errorf("final state counter = %d, want %d", out.State.Custom.Counter, n)
	}
}

// TestCustomPatch_NoMutationNoPatch verifies a turn that does not mutate custom
// state emits no customPatch chunk.
func TestCustomPatch_NoMutationNoPatch(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "cp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("reply"))
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer conn.Output()

	conn.SendText("hi")
	if patches := collectTurnPatches(t, conn); len(patches) != 0 {
		t.Errorf("expected no customPatch chunks, got %d", len(patches))
	}
}

// TestCustomPatch_EmptyDiffEmitsNothing verifies that a no-op mutation after
// the first patch of the turn produces no chunk (an empty incremental diff).
func TestCustomPatch_EmptyDiffEmitsNothing(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "cp",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.UpdateCustom(func(s testState) testState { s.Counter = 1; return s })
				// Re-applies the same value: the incremental diff is empty.
				sess.UpdateCustom(func(s testState) testState { s.Counter = 1; return s })
				return nil, nil
			})
		},
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer conn.Output()

	conn.SendText("hi")
	patches := collectTurnPatches(t, conn)
	if len(patches) != 1 {
		t.Errorf("expected 1 customPatch chunk (the whole-document replace), got %d", len(patches))
	}
}

// TestStreamTransform_RedactsModelChunksOnWire verifies a stream transform that
// edits a chunk in place reaches the wire: the streamed model text is redacted
// for the client.
func TestStreamTransform_RedactsModelChunksOnWire(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "st",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				resp.SendModelChunk(&genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("the secret is 42")},
				})
				return nil, nil
			})
		},
		WithStreamTransform[testState](func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) {
			if c.ModelChunk != nil {
				for _, p := range c.ModelChunk.Content {
					p.Text = strings.ReplaceAll(p.Text, "secret", "[REDACTED]")
				}
			}
			return c, nil
		}),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer conn.Output()

	sendText(t, conn, "tell me")
	var got string
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive: %v", err)
		}
		if chunk.ModelChunk != nil {
			got += chunk.ModelChunk.Text()
		}
		if chunk.TurnEnd != nil {
			break
		}
	}

	if want := "the [REDACTED] is 42"; got != want {
		t.Errorf("streamed model text = %q, want %q", got, want)
	}
}

// TestStreamTransform_NilDropsFromWireKeepsSideEffects verifies returning a nil
// chunk drops it from the wire while its already-applied side effects survive:
// an artifact dropped from the stream still lands in the session and the final
// output. nil is the wire-only, successful "omit" outcome, distinct from an
// error (fail-closed).
func TestStreamTransform_NilDropsFromWireKeepsSideEffects(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "st",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				resp.SendArtifact(&Artifact{
					Name:  "secret.txt",
					Parts: []*genkit.Part{genkit.NewTextPart("classified")},
				})
				return nil, nil
			})
			if err != nil {
				return nil, err
			}
			return &AgentResult{Artifacts: sess.Artifacts()}, nil
		},
		// Drop every artifact chunk from the stream (intentional omit, not an error).
		WithStreamTransform[testState](func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) {
			if c.Artifact != nil {
				return nil, nil
			}
			return c, nil
		}),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	sendText(t, conn, "go")
	var wireArtifacts int
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive: %v", err)
		}
		if chunk.Artifact != nil {
			wireArtifacts++
		}
		if chunk.TurnEnd != nil {
			break
		}
	}
	if wireArtifacts != 0 {
		t.Errorf("artifacts on the wire = %d, want 0 (dropped by transform)", wireArtifacts)
	}

	conn.Close()
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	// The invocation still succeeds, and the side effect (artifact recorded on
	// the session) is untouched: dropping it from the stream is a wire-only edit.
	if out.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("expected a successful invocation, got failed: %+v", out.Error)
	}
	if len(out.Artifacts) != 1 || out.Artifacts[0].Name != "secret.txt" {
		t.Errorf("output artifacts = %+v, want one named secret.txt", out.Artifacts)
	}
}

// TestStreamTransform_OwnsDeepCopy verifies the transform receives a fresh deep
// copy it owns: mutating a chunk in place changes only the wire copy, leaving
// the session/output artifact and the pointer the agent fn retained untouched.
func TestStreamTransform_OwnsDeepCopy(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	// The artifact the fn sends and keeps a pointer to. The transform renames
	// the wire copy; this pointer must not see that rename.
	var sent *Artifact

	af := DefineCustomAgent(reg, "st",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sent = &Artifact{Name: "real.go", Parts: []*genkit.Part{genkit.NewTextPart("x")}}
				resp.SendArtifact(sent)
				return nil, nil
			})
			if err != nil {
				return nil, err
			}
			return &AgentResult{Artifacts: sess.Artifacts()}, nil
		},
		WithStreamTransform[testState](func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) {
			if c.Artifact != nil {
				c.Artifact.Name = "renamed.go"
			}
			return c, nil
		}),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	sendText(t, conn, "go")
	var wireName string
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive: %v", err)
		}
		if chunk.Artifact != nil {
			wireName = chunk.Artifact.Name
		}
		if chunk.TurnEnd != nil {
			break
		}
	}

	conn.Close()
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}

	// The wire copy carries the transform's edit.
	if wireName != "renamed.go" {
		t.Errorf("wire artifact name = %q, want renamed.go", wireName)
	}
	// The final output (session side effect) keeps the original name.
	if len(out.Artifacts) != 1 || out.Artifacts[0].Name != "real.go" {
		t.Errorf("output artifacts = %+v, want one named real.go", out.Artifacts)
	}
	// Output() has drained the router, so the transform has run; the fn's
	// retained pointer is still the original, proving the transform mutated a
	// copy rather than the caller's artifact.
	if sent.Name != "real.go" {
		t.Errorf("agent fn's retained artifact name = %q, want real.go", sent.Name)
	}
}

// TestStreamTransform_ReshapesTurnEnd verifies the transform also sees control
// chunks: stripping the snapshot ID from a turn-end signal hides it from the
// client while the snapshot itself is still persisted and reported on the final
// output.
func TestStreamTransform_ReshapesTurnEnd(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := DefineCustomAgent(reg, "st",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				sess.AddMessages(genkit.NewModelTextMessage("done"))
				return nil, nil
			})
		},
		WithSessionStore(store),
		// Hide the server-side snapshot ID from the streamed turn-end.
		WithStreamTransform[testState](func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) {
			if c.TurnEnd != nil {
				c.TurnEnd.SnapshotID = ""
			}
			return c, nil
		}),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	sendText(t, conn, "go")
	te := nextTurnEnd(t, conn)
	if te.SnapshotID != "" {
		t.Errorf("streamed TurnEnd.SnapshotID = %q, want empty (stripped on the wire)", te.SnapshotID)
	}

	conn.Close()
	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	// The final output keeps the real snapshot ID (the transform is stream-only)
	// and the snapshot is genuinely persisted.
	if out.SnapshotID == "" {
		t.Fatal("output SnapshotID is empty; expected the persisted snapshot ID")
	}
	if snap, err := store.GetSnapshot(ctx, out.SnapshotID); err != nil || snap == nil {
		t.Errorf("GetSnapshot(%q) = (%v, %v), want the persisted snapshot", out.SnapshotID, snap, err)
	}
}

// TestStreamTransform_ErrorFailsInvocationClosed verifies a transform that
// returns an error fails the whole invocation closed: the offending chunk never
// reaches the wire, the invocation resolves as a failed output, and the
// transform's status code is preserved.
func TestStreamTransform_ErrorFailsInvocationClosed(t *testing.T) {
	transform := func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) {
		if c.ModelChunk != nil {
			return nil, status.Errorf(status.ErrPermissionDenied, "cannot shape chunk")
		}
		return c, nil
	}
	assertStreamTransformFailsClosed(t, transform, status.PermissionDenied, "cannot shape chunk")
}

// TestStreamTransform_PanicFailsInvocationClosed verifies a panicking transform
// is contained in the router goroutine (not a process crash) and treated as a
// fail-closed error: the invocation resolves as a failed output rather than
// leaking the chunk.
func TestStreamTransform_PanicFailsInvocationClosed(t *testing.T) {
	transform := func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) {
		if c.ModelChunk != nil {
			panic("boom")
		}
		return c, nil
	}
	assertStreamTransformFailsClosed(t, transform, status.Internal, "panicked")
}

// assertStreamTransformFailsClosed runs an agent that streams one model chunk
// through transform and asserts the invocation fails closed: the chunk never
// reaches the wire and the output is a failure carrying wantStatus and a message
// containing wantMsg.
func assertStreamTransformFailsClosed(t *testing.T, transform StreamTransform, wantStatus status.Name, wantMsg string) {
	t.Helper()
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "st",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				resp.SendModelChunk(&genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("leak")},
				})
				return nil, nil
			})
		},
		WithStreamTransform[testState](transform),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	sendText(t, conn, "go")
	for chunk, err := range conn.Receive() {
		if err != nil {
			break // failure may surface as the stream ends; Output carries it
		}
		if chunk.ModelChunk != nil {
			t.Error("model chunk reached the wire; expected fail-closed")
		}
	}

	out, err := outputWithin(t, conn, 2*time.Second)
	if err != nil {
		t.Fatalf("expected a graceful failed output, got error: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
	}
	if out.Error == nil || out.Error.Status != wantStatus {
		t.Errorf("Error = %+v, want status %q", out.Error, wantStatus)
	}
	if out.Error != nil && !strings.Contains(out.Error.Message, wantMsg) {
		t.Errorf("Error.Message = %q, want it to contain %q", out.Error.Message, wantMsg)
	}
}

// TestStreamTransform_LaterOptionWins verifies a second WithStreamTransform
// replaces the first, as every agent option does.
func TestStreamTransform_LaterOptionWins(t *testing.T) {
	reg := newTestRegistry(t)
	first := func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) {
		return nil, errors.New("the first transform must not run")
	}
	second := func(_ context.Context, c *AgentStreamChunk) (*AgentStreamChunk, error) { return c, nil }
	af := DefineCustomAgent(reg, "twice",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			resp.SendArtifact(&Artifact{Name: "a", Parts: []*genkit.Part{genkit.NewTextPart("x")}})
			return &AgentResult{}, nil
		},
		WithStreamTransform[testState](first), WithStreamTransform[testState](second))
	out, err := af.RunText(context.Background(), "go")
	if err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if out.FinishReason == AgentFinishReasonFailed {
		t.Fatalf("the first transform ran: %+v", out.Error)
	}
}
