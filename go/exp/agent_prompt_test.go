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
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tool"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// setupPromptTestRegistry creates a registry with an echo model and generate action.
func setupPromptTestRegistry(t *testing.T) *genkit.Genkit {
	t.Helper()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())

	defineTestModel(reg, "test/echo", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			// Echo back the last user message text.
			var text string
			for i := len(req.Messages) - 1; i >= 0; i-- {
				if req.Messages[i].Role == genkit.RoleUser {
					text = req.Messages[i].Text()
					break
				}
			}
			if text == "" {
				text = "no input"
			}

			resp := &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("echo: " + text),
			}

			if cb != nil {
				if err := cb(ctx, &genkit.ModelResponseChunk{
					Content: resp.Message.Content,
				}); err != nil {
					return nil, err
				}
			}

			return resp, nil
		},
	)
	return reg
}

// personaInput is the input schema for the shared prompt exercised by
// TestPromptAgent_NamedPromptSharedAcrossAgents.
type personaInput struct {
	Personality string `json:"personality"`
}

// TestPromptAgent_NamedPromptSharedAcrossAgents verifies that WithNamedPrompt
// backs several agents with a single prompt, rendering each with its own
// input, and that an agent's name is independent of the prompt it references.
func TestPromptAgent_NamedPromptSharedAcrossAgents(t *testing.T) {
	ctx := context.Background()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())

	var mu sync.Mutex
	var renderedSystems []string
	defineTestModel(reg, "test/capture", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			mu.Lock()
			for _, m := range req.Messages {
				if m.Role == genkit.RoleSystem {
					renderedSystems = append(renderedSystems, m.Text())
				}
			}
			mu.Unlock()
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("ok")}, nil
		},
	)

	// One shared prompt with a personality variable, registered under a name
	// that matches no agent.
	genkit.DefinePrompt[any](reg, "sharedChat",
		genkit.WithModelName("test/capture"),
		genkit.WithInputType(personaInput{}),
		genkit.WithSystem("You are {{personality}}."),
	)

	// Two agents, different names, the one prompt, different inputs.
	pirate := DefinePromptAgent[testState](reg, "pirate",
		WithNamedPrompt[testState]("sharedChat", personaInput{Personality: "a pirate"}))
	chef := DefinePromptAgent[testState](reg, "chef",
		WithNamedPrompt[testState]("sharedChat", personaInput{Personality: "a chef"}))

	// The agents register under their own names, not the prompt's.
	if pirate.Name() != "pirate" {
		t.Errorf("pirate.Name() = %q, want %q", pirate.Name(), "pirate")
	}
	if chef.Name() != "chef" {
		t.Errorf("chef.Name() = %q, want %q", chef.Name(), "chef")
	}

	if _, err := pirate.RunText(ctx, "hi"); err != nil {
		t.Fatalf("pirate RunText: %v", err)
	}
	if _, err := chef.RunText(ctx, "hi"); err != nil {
		t.Fatalf("chef RunText: %v", err)
	}

	// Each agent rendered the shared prompt with its own personality input.
	joined := strings.Join(renderedSystems, " | ")
	if !strings.Contains(joined, "You are a pirate.") {
		t.Errorf("pirate personality not rendered; system prompts = %q", joined)
	}
	if !strings.Contains(joined, "You are a chef.") {
		t.Errorf("chef personality not rendered; system prompts = %q", joined)
	}
}

// TestDefinePromptAgent_DefaultAndNamed exercises the option-configured prompt
// agent: the default same-named lookup (no source option), the WithNamedPrompt
// override sourcing a shared prompt with a code-supplied input, and that the
// shared agent options (WithDescription) compose alongside the prompt source.
func TestDefinePromptAgent_DefaultAndNamed(t *testing.T) {
	ctx := context.Background()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())

	var mu sync.Mutex
	var renderedSystems []string
	defineTestModel(reg, "test/capture", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			mu.Lock()
			for _, m := range req.Messages {
				if m.Role == genkit.RoleSystem {
					renderedSystems = append(renderedSystems, m.Text())
				}
			}
			mu.Unlock()
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("ok")}, nil
		},
	)

	// A same-named prompt for the default lookup, and a shared parameterized
	// prompt for the WithNamedPrompt override.
	genkit.DefinePrompt[any](reg, "chef",
		genkit.WithModelName("test/capture"),
		genkit.WithSystem("You are a chef."),
	)
	genkit.DefinePrompt[any](reg, "sharedChat",
		genkit.WithModelName("test/capture"),
		genkit.WithInputType(personaInput{}),
		genkit.WithSystem("You are {{personality}}."),
	)

	// Default: no source option resolves the prompt named after the agent.
	chef := DefinePromptAgent[testState](reg, "chef",
		WithDescription[testState]("a chef agent"))
	if chef.Name() != "chef" {
		t.Fatalf("chef.Name() = %q, want %q", chef.Name(), "chef")
	}
	if got := chef.Desc().Description; got != "a chef agent" {
		t.Errorf("chef description = %q, want %q", got, "a chef agent")
	}

	// Override: source the shared prompt with a code-supplied input. The agent
	// name ("pirate") is independent of the referenced prompt ("sharedChat").
	pirate := DefinePromptAgent[testState](reg, "pirate",
		WithNamedPrompt[testState]("sharedChat", personaInput{Personality: "a pirate"}))

	if _, err := chef.RunText(ctx, "hi"); err != nil {
		t.Fatalf("chef RunText: %v", err)
	}
	if _, err := pirate.RunText(ctx, "hi"); err != nil {
		t.Fatalf("pirate RunText: %v", err)
	}

	joined := strings.Join(renderedSystems, " | ")
	if !strings.Contains(joined, "You are a chef.") {
		t.Errorf("default same-named prompt not rendered; systems = %q", joined)
	}
	if !strings.Contains(joined, "You are a pirate.") {
		t.Errorf("WithNamedPrompt input not rendered; systems = %q", joined)
	}
}

// TestDefinePromptAgent_Panics covers the definition-time failure for a prompt
// that is not registered, and checks that a repeated prompt source replaces the
// earlier one rather than panicking.
func TestDefinePromptAgent_Panics(t *testing.T) {
	reg := setupPromptTestRegistry(t)
	genkit.DefinePrompt[any](reg, "present", genkit.WithModelName("test/echo"))

	t.Run("missing prompt", func(t *testing.T) {
		defer func() {
			if r := recover(); r == nil {
				t.Fatal("expected panic for missing prompt")
			}
		}()
		DefinePromptAgent[testState](reg, "absent")
	})

	t.Run("later prompt source wins", func(t *testing.T) {
		// The first source names a missing prompt, so the definition panics
		// unless the later option replaced it.
		DefinePromptAgent[testState](reg, "laterWins",
			WithNamedPrompt[testState]("absent", nil),
			WithNamedPrompt[testState]("present", nil))
	})
}

func TestPromptAgent_Basic(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)

	genkit.DefinePrompt[any](reg, "testPrompt",
		genkit.WithModelName("test/echo"),
		genkit.WithSystem("You are a test assistant."),
	)

	af := DefinePromptAgent[testState](reg, "testPrompt")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	// Turn 1.
	sendText(t, conn, "hello")

	var gotChunk bool
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive error: %v", err)
		}
		if chunk.ModelChunk != nil {
			gotChunk = true
		}
		if chunk.TurnEnd != nil {
			break
		}
	}
	if !gotChunk {
		t.Error("expected at least one streaming chunk")
	}

	// Turn 2.
	sendTurn(t, conn, "world")

	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// 2 user messages + 2 model replies = 4.
	if got := len(response.State.Messages); got != 4 {
		t.Errorf("expected 4 messages, got %d", got)
		for i, m := range response.State.Messages {
			t.Logf("  msg[%d]: role=%s text=%s", i, m.Role, m.Text())
		}
	}
}

func TestPromptAgent_MultiTurnHistory(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)

	// Use a model that echoes all message count so we can verify history grows.
	defineTestModel(reg, "test/history", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			// Count total messages received (includes prompt-rendered + history).
			var parts []string
			for _, m := range req.Messages {
				parts = append(parts, string(m.Role)+":"+m.Text())
			}
			text := strings.Join(parts, "|")

			resp := &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage(text),
			}
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{Content: resp.Message.Content})
			}
			return resp, nil
		},
	)

	genkit.DefinePrompt[any](reg, "historyPrompt",
		genkit.WithModelName("test/history"),
		genkit.WithSystem("system prompt"),
	)

	af := DefinePromptAgent[testState](reg, "historyPrompt")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	// Turn 1.
	sendText(t, conn, "turn1")
	var turn1Response string
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive error: %v", err)
		}
		if chunk.ModelChunk != nil {
			turn1Response += chunk.ModelChunk.Text()
		}
		if chunk.TurnEnd != nil {
			break
		}
	}

	// Turn 1 should have: system message + user message "turn1" (2 messages total from prompt + history).
	// The system message comes from the prompt, "turn1" from session history.
	if !strings.Contains(turn1Response, "turn1") {
		t.Errorf("turn1 response should contain 'turn1', got: %s", turn1Response)
	}

	// Turn 2.
	sendText(t, conn, "turn2")
	var turn2Response string
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive error: %v", err)
		}
		if chunk.ModelChunk != nil {
			turn2Response += chunk.ModelChunk.Text()
		}
		if chunk.TurnEnd != nil {
			break
		}
	}

	// Turn 2 should have: system + turn1 user + turn1 model reply + turn2 user (4 messages from prompt + history).
	if !strings.Contains(turn2Response, "turn1") || !strings.Contains(turn2Response, "turn2") {
		t.Errorf("turn2 response should contain both 'turn1' and 'turn2', got: %s", turn2Response)
	}

	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// Session should have: turn1 user + turn1 model + turn2 user + turn2 model = 4 messages.
	if got := len(response.State.Messages); got != 4 {
		t.Errorf("expected 4 messages in session, got %d", got)
		for i, m := range response.State.Messages {
			t.Logf("  msg[%d]: role=%s text=%s", i, m.Role, m.Text())
		}
	}
}

func TestPromptAgent_SnapshotResumePreservesHistory(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)
	store := newTestInMemStore[testState]()

	genkit.DefinePrompt[any](reg, "snapPrompt",
		genkit.WithModelName("test/echo"),
		genkit.WithSystem("You are a test assistant."),
	)

	af := DefinePromptAgent[testState](reg, "snapPrompt",
		WithSessionStore(store),
	)

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendTurn(t, conn, "hello")
	conn.Close()

	resp, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}
	if resp.SnapshotID == "" {
		t.Fatal("expected snapshot ID")
	}

	conn2, err := af.Connect(ctx, WithSnapshotID[testState](resp.SnapshotID))
	if err != nil {
		t.Fatalf("Connect with snapshot failed: %v", err)
	}

	sendTurn(t, conn2, "continued")
	conn2.Close()

	resp2, err := conn2.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	snap2, err := store.GetSnapshot(ctx, resp2.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot failed: %v", err)
	}
	if got := len(snap2.State.Messages); got != 4 {
		t.Errorf("expected 4 messages after resume, got %d", got)
	}
}

func TestPromptAgent_ToolLoopMessages(t *testing.T) {
	ctx := context.Background()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())

	// Define two tools so the model can call them across multiple rounds.
	defineTestTool(reg, "greet", "returns a greeting",
		func(ctx context.Context, input struct {
			Name string `json:"name"`
		}) (string, error) {
			return "hello " + input.Name, nil
		},
	)
	defineTestTool(reg, "farewell", "returns a farewell",
		func(ctx context.Context, input struct {
			Name string `json:"name"`
		}) (string, error) {
			return "goodbye " + input.Name, nil
		},
	)

	// Model that drives a multi-round tool loop:
	//   Round 1: request "greet" tool
	//   Round 2: after seeing greet response, request "farewell" tool
	//   Round 3: after seeing farewell response, return final text
	defineTestModel(reg, "test/toolmodel", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			// Count tool responses to determine which round we're in.
			toolResps := 0
			for _, msg := range req.Messages {
				for _, p := range msg.Content {
					if p.IsToolResponse() {
						toolResps++
					}
				}
			}

			switch toolResps {
			case 0:
				// Round 1: request greet.
				return &genkit.ModelResponse{
					Request: req,
					Message: &genkit.Message{
						Role: genkit.RoleModel,
						Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
							Name:  "greet",
							Input: map[string]any{"name": "world"},
						})},
					},
				}, nil
			case 1:
				// Round 2: saw greet response, now request farewell.
				return &genkit.ModelResponse{
					Request: req,
					Message: &genkit.Message{
						Role: genkit.RoleModel,
						Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
							Name:  "farewell",
							Input: map[string]any{"name": "world"},
						})},
					},
				}, nil
			default:
				// Round 3: saw both tool responses, return final text.
				resp := &genkit.ModelResponse{
					Request: req,
					Message: genkit.NewModelTextMessage("done"),
				}
				if cb != nil {
					cb(ctx, &genkit.ModelResponseChunk{Content: resp.Message.Content})
				}
				return resp, nil
			}
		},
	)

	genkit.DefinePrompt[any](reg, "toolPrompt",
		genkit.WithModelName("test/toolmodel"),
		genkit.WithSystem("You are a test assistant."),
		genkit.WithTools(genkit.ToolName("greet"), genkit.ToolName("farewell")),
	)

	af := DefinePromptAgent[testState](reg, "toolPrompt")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	sendTurn(t, conn, "go")
	conn.Close()

	response, err := conn.Output()
	if err != nil {
		t.Fatalf("Output failed: %v", err)
	}

	// Session should contain all messages from the multi-round tool loop:
	// 1. user message ("go")
	// 2. model tool-call message (greet request)
	// 3. tool response message (greet result)
	// 4. model tool-call message (farewell request)
	// 5. tool response message (farewell result)
	// 6. final model text response
	msgs := response.State.Messages
	if got := len(msgs); got != 6 {
		t.Errorf("expected 6 messages, got %d", got)
		for i, m := range msgs {
			t.Logf("  msg[%d]: role=%s text=%s", i, m.Role, m.Text())
		}
		t.FailNow()
	}

	if msgs[0].Role != genkit.RoleUser {
		t.Errorf("msg[0] role = %s, want user", msgs[0].Role)
	}

	// Verify the two tool request/response pairs.
	for _, pair := range []struct {
		reqIdx  int
		respIdx int
		tool    string
	}{
		{1, 2, "greet"},
		{3, 4, "farewell"},
	} {
		reqMsg := msgs[pair.reqIdx]
		if reqMsg.Role != genkit.RoleModel {
			t.Errorf("msg[%d] role = %s, want model", pair.reqIdx, reqMsg.Role)
		}
		hasReq := false
		for _, p := range reqMsg.Content {
			if p.IsToolRequest() && p.ToolRequest.Name == pair.tool {
				hasReq = true
			}
		}
		if !hasReq {
			t.Errorf("msg[%d] should contain a %s tool request", pair.reqIdx, pair.tool)
		}

		respMsg := msgs[pair.respIdx]
		if respMsg.Role != genkit.RoleTool {
			t.Errorf("msg[%d] role = %s, want tool", pair.respIdx, respMsg.Role)
		}
	}

	if msgs[5].Role != genkit.RoleModel || msgs[5].Text() != "done" {
		t.Errorf("msg[5] should be final model response, got role=%s text=%q", msgs[5].Role, msgs[5].Text())
	}
}

func TestAgent_RunText(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "runTextFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				if input.Message != nil {
					sess.AddMessages(genkit.NewModelTextMessage("echo: " + input.Message.Content[0].Text))
				}
				sess.UpdateCustom(func(s testState) testState {
					s.Counter++
					return s
				})
				return nil, nil
			})
		},
	)

	response, err := af.RunText(ctx, "hello")
	if err != nil {
		t.Fatalf("RunText failed: %v", err)
	}

	// 1 user message + 1 echo reply = 2.
	if got := len(response.State.Messages); got != 2 {
		t.Errorf("expected 2 messages, got %d", got)
	}
	if got := response.State.Custom.Counter; got != 1 {
		t.Errorf("expected counter=1, got %d", got)
	}
}

func TestAgent_Run(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := DefineCustomAgent(reg, "runFlow",
		func(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
			return nil, sess.Run(ctx, func(ctx context.Context, input *AgentInput) (*TurnResult, error) {
				if input.Message != nil {
					sess.AddMessages(genkit.NewModelTextMessage("reply"))
				}
				return nil, nil
			})
		},
	)

	input := &AgentInput{
		Message: genkit.NewUserTextMessage("msg1"),
	}

	response, err := af.Run(ctx, input)
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}

	// 1 user message + 1 reply = 2.
	if got := len(response.State.Messages); got != 2 {
		t.Errorf("expected 2 messages, got %d", got)
	}
}

func TestAgent_RunText_WithState(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)

	af := defineCounterAgent(reg, "runStateFlow")

	clientState := &SessionState[testState]{
		Messages: []*genkit.Message{
			genkit.NewUserTextMessage("previous"),
			genkit.NewModelTextMessage("previous reply"),
		},
		Custom: testState{Counter: 10},
	}

	response, err := af.RunText(ctx, "new message", WithState(clientState))
	if err != nil {
		t.Fatalf("RunText with state failed: %v", err)
	}

	// 2 previous + 1 new user + 1 reply = 4.
	if got := len(response.State.Messages); got != 4 {
		t.Errorf("expected 4 messages, got %d", got)
	}
	// Counter should be 11 (started at 10, incremented once).
	if got := response.State.Custom.Counter; got != 11 {
		t.Errorf("expected counter=11, got %d", got)
	}
}

func TestAgent_RunText_WithSnapshot(t *testing.T) {
	ctx := context.Background()
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()

	af := defineCounterAgent(reg, "runSnapshotFlow", WithSessionStore(store))

	// First invocation via RunText.
	resp1, err := af.RunText(ctx, "first")
	if err != nil {
		t.Fatalf("first RunText failed: %v", err)
	}
	if resp1.SnapshotID == "" {
		t.Fatal("expected snapshot ID from first invocation")
	}

	// Resume from snapshot via RunText.
	resp2, err := af.RunText(ctx, "second", WithSnapshotID[testState](resp1.SnapshotID))
	if err != nil {
		t.Fatalf("second RunText failed: %v", err)
	}

	snap, err := store.GetSnapshot(ctx, resp2.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot failed: %v", err)
	}
	// 4 messages: first user + reply + second user + reply.
	if got := len(snap.State.Messages); got != 4 {
		t.Errorf("expected 4 messages after resume, got %d", got)
	}
	if got := snap.State.Custom.Counter; got != 2 {
		t.Errorf("expected counter=2, got %d", got)
	}
}

func TestAgent_RunDetached(t *testing.T) {
	// The typed launch: the task polls, rehydrates, and waits with custom
	// state typed as the agent's own, so the owner never unmarshals raw JSON.
	reg := newTestRegistry(t)
	store := newTestInMemStore[testState]()
	agent, entered, release := defineGatedAgent(t, reg, "typedWorker", store)

	task, err := agent.RunDetached(context.Background(), &AgentInput{Message: genkit.NewUserTextMessage("go")})
	if err != nil {
		t.Fatalf("RunDetached: %v", err)
	}
	if task.SnapshotID() == "" {
		t.Fatal("RunDetached returned a task with no snapshot ID")
	}
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("background work did not start")
	}

	snap, err := task.Poll(context.Background())
	if err != nil {
		t.Fatalf("Poll: %v", err)
	}
	if snap.Status != SnapshotStatusPending {
		t.Fatalf("Poll status = %q, want %q", snap.Status, SnapshotStatusPending)
	}

	close(release)
	final, err := agent.Task(task.SnapshotID()).Wait(context.Background())
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if final.Status != SnapshotStatusCompleted {
		t.Fatalf("Wait status = %q, want %q", final.Status, SnapshotStatusCompleted)
	}
	if final.State == nil || final.State.Custom.Counter != 42 {
		t.Fatalf("final state = %+v, want typed custom state with Counter 42", final.State)
	}

	// Aborting a settled task reports its terminal status, as Agent.Abort does.
	if got, err := task.Abort(context.Background()); err != nil || got != SnapshotStatusCompleted {
		t.Fatalf("Abort after settle = (%q, %v), want (%q, nil)", got, err, SnapshotStatusCompleted)
	}
}

func TestAgent_RunDetached_Rejected(t *testing.T) {
	t.Run("nil input", func(t *testing.T) {
		reg := newTestRegistry(t)
		agent, _, _ := defineGatedAgent(t, reg, "nilInput", newTestInMemStore[testState]())
		if _, err := agent.RunDetached(context.Background(), nil); !errors.Is(err, status.ErrInvalidArgument) {
			t.Fatalf("RunDetached(nil) error = %v, want INVALID_ARGUMENT", err)
		}
	})

	t.Run("client-managed agent cannot detach", func(t *testing.T) {
		reg := newTestRegistry(t)
		agent := defineEchoAgent(t, reg, "storeless")
		_, err := agent.RunDetached(context.Background(), &AgentInput{Message: genkit.NewUserTextMessage("go")})
		if err == nil {
			t.Fatal("RunDetached succeeded on a storeless agent, want rejection")
		}
		if got := status.Of(err); got != status.FailedPrecondition {
			t.Fatalf("status.Of(err) = %v, want FAILED_PRECONDITION (err: %v)", got, err)
		}
	})
}

func TestPromptAgent_RunText(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)

	genkit.DefinePrompt[any](reg, "runTextPrompt",
		genkit.WithModelName("test/echo"),
		genkit.WithSystem("You are a test assistant."),
	)

	af := DefinePromptAgent[testState](reg, "runTextPrompt")

	response, err := af.RunText(ctx, "hello")
	if err != nil {
		t.Fatalf("RunText failed: %v", err)
	}

	// 1 user message + 1 model reply = 2.
	if got := len(response.State.Messages); got != 2 {
		t.Errorf("expected 2 messages, got %d", got)
		for i, m := range response.State.Messages {
			t.Logf("  msg[%d]: role=%s text=%s", i, m.Role, m.Text())
		}
	}
}

// TestPromptAgent_RejectsInvalidInputMessage verifies the prompt-backed loop
// rejects turn messages it cannot safely consume: a non-user role, or tool
// request/response parts (which belong on AgentInput.Resume, not a turn
// message). Each resolves as a failed output carrying an INVALID_ARGUMENT
// error rather than reaching the model.
func TestPromptAgent_RejectsInvalidInputMessage(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)
	var modelCalls atomic.Int64
	defineTestModel(reg, "test/reject", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			modelCalls.Add(1)
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("unexpected")}, nil
		},
	)
	genkit.DefinePrompt[any](reg, "rejectPrompt", genkit.WithModelName("test/reject"))
	af := DefinePromptAgent[testState](reg, "rejectPrompt")

	tests := []struct {
		name    string
		message *genkit.Message
		resume  *ToolResume
		wantMsg string
	}{
		{
			name:    "missing message",
			message: nil,
			wantMsg: "message",
		},
		{
			// A Resume struct that is non-nil but carries no Respond/Restart
			// entries must be treated the same as no Resume at all; only
			// checking for a nil Resume would let this slip through to the
			// model with an effectively empty turn.
			name:    "empty resume payload",
			message: nil,
			resume:  &ToolResume{},
			wantMsg: "message",
		},
		{
			name:    "non-user role",
			message: &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewTextPart("hi")}},
			wantMsg: "role",
		},
		{
			name: "tool request part",
			message: &genkit.Message{Role: genkit.RoleUser, Content: []*genkit.Part{
				genkit.NewTextPart("hi"),
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "doThing", Ref: "1"}),
			}},
			wantMsg: "tool request",
		},
		{
			name: "tool response part",
			message: &genkit.Message{Role: genkit.RoleUser, Content: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "doThing", Ref: "1"}),
			}},
			wantMsg: "tool",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := af.Run(ctx, &AgentInput{Message: tc.message, Resume: tc.resume})
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if out.FinishReason != AgentFinishReasonFailed {
				t.Errorf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
			}
			if out.Error == nil {
				t.Fatal("expected output error, got nil")
			}
			if out.Error.Status != status.InvalidArgument {
				t.Errorf("Error.Status = %q, want %q", out.Error.Status, status.InvalidArgument)
			}
			if !strings.Contains(out.Error.Message, tc.wantMsg) {
				t.Errorf("Error.Message = %q, want substring %q", out.Error.Message, tc.wantMsg)
			}
		})
	}
	if got := modelCalls.Load(); got != 0 {
		t.Fatalf("model calls = %d, want 0", got)
	}
}

func TestValidateResumeAgainstHistory(t *testing.T) {
	// History spans two model messages (each carrying a tool request) plus a
	// user message. Only the last model message is pending, so entries
	// targeting "second" resolve and entries targeting the settled "first"
	// do not.
	history := []*genkit.Message{
		{Role: genkit.RoleUser, Content: []*genkit.Part{genkit.NewTextPart("hi")}},
		{Role: genkit.RoleModel, Content: []*genkit.Part{
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "first", Ref: "r1", Input: map[string]any{"a": float64(1)}}),
		}},
		{Role: genkit.RoleModel, Content: []*genkit.Part{
			genkit.NewTextPart("thinking"),
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "second", Ref: "r2", Input: map[string]any{"b": "x"}}),
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "numeric", Ref: "r3", Input: map[string]any{"a": float64(1)}}),
		}},
	}

	respond := func(name, ref string) []*genkit.Part {
		return []*genkit.Part{genkit.NewToolResponsePart(&genkit.ToolResponse{Name: name, Ref: ref, Output: "ok"})}
	}
	restart := func(name, ref string, input any) []*genkit.Part {
		return []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: name, Ref: ref, Input: input})}
	}

	tests := []struct {
		name    string
		resume  *ToolResume
		wantErr string // substring the error must contain; "" means it must succeed
	}{
		{name: "nil resume", resume: nil},
		{name: "empty resume", resume: &ToolResume{}},
		{name: "respond matches the pending model message", resume: &ToolResume{Respond: respond("second", "r2")}},
		{name: "restart matches input exactly", resume: &ToolResume{Restart: restart("second", "r2", map[string]any{"b": "x"})}},
		{
			// Only the last model message is pending. "first" was issued and
			// settled a turn earlier, so resume handling would never resolve
			// it; saying so beats claiming it was never requested.
			name:    "respond references a settled earlier turn",
			resume:  &ToolResume{Respond: respond("first", "r1")},
			wantErr: "from an earlier turn which is no longer pending",
		},
		{
			name:    "restart references a settled earlier turn",
			resume:  &ToolResume{Restart: restart("first", "r1", map[string]any{"a": float64(1)})},
			wantErr: "from an earlier turn which is no longer pending",
		},
		{
			name:    "respond references unknown tool",
			resume:  &ToolResume{Respond: respond("ghost", "r1")},
			wantErr: "not found in session history",
		},
		{
			name:    "respond references known tool with wrong ref",
			resume:  &ToolResume{Respond: respond("second", "wrong")},
			wantErr: "not found in session history",
		},
		{
			name:    "restart references unknown tool",
			resume:  &ToolResume{Restart: restart("ghost", "r1", nil)},
			wantErr: "not found in session history",
		},
		{
			name:    "restart forges modified input",
			resume:  &ToolResume{Restart: restart("second", "r2", map[string]any{"b": "forged"})},
			wantErr: "modified inputs",
		},
		{
			// An int 1 normalizes to the same JSON shape as the stored float64
			// 1, so a faithful restart is not mistaken for a forgery.
			name:   "restart input matches across json number types",
			resume: &ToolResume{Restart: restart("numeric", "r3", map[string]any{"a": 1})},
		},
		{
			// A restart that revised the input (RestartWithInput) is
			// accountable for the original it preserves, so a revision the
			// person made before approving is not a forgery.
			name: "restart with replaced input preserves the original",
			resume: &ToolResume{Restart: func() []*genkit.Part {
				parts := restart("second", "r2", map[string]any{"b": "revised"})
				parts[0].ToolRequest.Restart = &genkit.ToolRestart{OriginalInput: map[string]any{"b": "x"}}
				return parts
			}()},
		},
		{
			// The same restart as a peer runtime sends it, with the original
			// under the wire key.
			name: "restart with replaced input under the wire key",
			resume: &ToolResume{Restart: func() []*genkit.Part {
				parts := restart("second", "r2", map[string]any{"b": "revised"})
				parts[0].Metadata = map[string]any{"replacedInput": map[string]any{"b": "x"}, "resumed": true}
				return parts
			}()},
		},
		{
			name: "restart with replaced input forges the original",
			resume: &ToolResume{Restart: func() []*genkit.Part {
				parts := restart("second", "r2", map[string]any{"b": "revised"})
				parts[0].ToolRequest.Restart = &genkit.ToolRestart{OriginalInput: map[string]any{"b": "forged"}}
				return parts
			}()},
			wantErr: "modified inputs",
		},
		{
			// A kind-PartToolRequest part with a nil ToolRequest pointer (e.g.
			// NewToolRequestPart(nil)) must be skipped, not panic.
			name:   "restart with nil tool request pointer is skipped",
			resume: &ToolResume{Restart: []*genkit.Part{genkit.NewToolRequestPart(nil), nil}},
		},
		{
			name:   "respond with nil tool response pointer is skipped",
			resume: &ToolResume{Respond: []*genkit.Part{genkit.NewToolResponsePart(nil), nil}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateResumeAgainstHistory(tc.resume, history)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("expected success, got error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.wantErr)
			}
			if ge := status.Convert(err); ge.Status != status.InvalidArgument {
				t.Fatalf("expected status %q, got %q", status.InvalidArgument, ge.Status)
			}
		})
	}
}

// TestValidateResumeAgainstHistory_RecurringRefs covers the case where the same
// tool name + ref appears in more than one model message. Refs are only made
// unique within a single model response, so a multi-turn session routinely
// reuses them. Validation must resolve against the newest occurrence: matching
// the oldest rejects a legitimate restart of the pending interrupt and accepts
// a restart whose input was forged from a stale turn.
func TestValidateResumeAgainstHistory_RecurringRefs(t *testing.T) {
	staleInput := map[string]any{"amount": float64(10)}
	currentInput := map[string]any{"amount": float64(1000000)}

	// Both model messages carry transfer/r1; only the last one is pending.
	history := []*genkit.Message{
		{Role: genkit.RoleModel, Content: []*genkit.Part{
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "transfer", Ref: "r1", Input: staleInput}),
		}},
		{Role: genkit.RoleUser, Content: []*genkit.Part{genkit.NewTextPart("again")}},
		{Role: genkit.RoleModel, Content: []*genkit.Part{
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "transfer", Ref: "r1", Input: currentInput}),
		}},
	}
	restart := func(input any) *ToolResume {
		return &ToolResume{Restart: []*genkit.Part{
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "transfer", Ref: "r1", Input: input}),
		}}
	}

	t.Run("restart matching the newest request is accepted", func(t *testing.T) {
		if err := ValidateResumeAgainstHistory(restart(currentInput), history); err != nil {
			t.Fatalf("legitimate restart of the pending interrupt rejected: %v", err)
		}
	})

	t.Run("restart forged from a stale request is rejected", func(t *testing.T) {
		err := ValidateResumeAgainstHistory(restart(staleInput), history)
		if err == nil {
			t.Fatal("restart carrying a stale turn's input was accepted, want INVALID_ARGUMENT")
		}
		if !strings.Contains(err.Error(), "modified inputs") {
			t.Fatalf("error %q does not contain %q", err.Error(), "modified inputs")
		}
		if ge := status.Convert(err); ge.Status != status.InvalidArgument {
			t.Fatalf("expected status %q, got %q", status.InvalidArgument, ge.Status)
		}
	})

	t.Run("newest occurrence within a single message wins", func(t *testing.T) {
		// A malformed model response repeating one ref still resolves to the
		// most recent request, keeping the newest-first rule consistent.
		oneMessage := []*genkit.Message{
			{Role: genkit.RoleModel, Content: []*genkit.Part{
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "transfer", Ref: "r1", Input: staleInput}),
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "transfer", Ref: "r1", Input: currentInput}),
			}},
		}
		if err := ValidateResumeAgainstHistory(restart(currentInput), oneMessage); err != nil {
			t.Fatalf("restart matching the last request in the message rejected: %v", err)
		}
	})

	t.Run("respond still matches on name and ref alone", func(t *testing.T) {
		resume := &ToolResume{Respond: []*genkit.Part{
			genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "transfer", Ref: "r1", Output: "ok"}),
		}}
		if err := ValidateResumeAgainstHistory(resume, history); err != nil {
			t.Fatalf("expected success, got error: %v", err)
		}
	})

	t.Run("a trailing user message does not hide the pending response", func(t *testing.T) {
		// Sending a turn message alongside a resume payload leaves a user
		// message last. Validation still resolves against the pending model
		// response so the combination keeps failing on generate's own
		// precondition rather than being rejected here as a forgery.
		withTurnMessage := append(append([]*genkit.Message{}, history...),
			&genkit.Message{Role: genkit.RoleUser, Content: []*genkit.Part{genkit.NewTextPart("and also")}})
		if err := ValidateResumeAgainstHistory(restart(currentInput), withTurnMessage); err != nil {
			t.Fatalf("pending response hidden by a trailing user message: %v", err)
		}
		if err := ValidateResumeAgainstHistory(restart(staleInput), withTurnMessage); err == nil {
			t.Fatal("stale input accepted when a user message trails history")
		}
	})

	t.Run("a settled turn is rejected as stale, not as unknown", func(t *testing.T) {
		// The tool ran to completion, so the last model message carries no
		// tool requests at all and nothing is pending.
		settled := append(append([]*genkit.Message{}, history...),
			&genkit.Message{Role: genkit.RoleTool, Content: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "transfer", Ref: "r1", Output: "done"}),
			}},
			&genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewTextPart("transferred")}},
		)
		err := ValidateResumeAgainstHistory(restart(currentInput), settled)
		if err == nil {
			t.Fatal("restart of an already-completed tool call accepted, want INVALID_ARGUMENT")
		}
		if !strings.Contains(err.Error(), "no longer pending") {
			t.Fatalf("error %q does not contain %q", err.Error(), "no longer pending")
		}
	})
}

// TestPromptAgent_RejectsResumeForUnrequestedTool proves the resume validation
// is wired into the prompt-backed loop: a caller cannot resume a tool the model
// never requested, and the forged turn fails before the model is re-invoked.
func TestPromptAgent_RejectsResumeForUnrequestedTool(t *testing.T) {
	ctx := context.Background()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())

	var modelCalls atomic.Int32
	defineTestModel(reg, "test/plain", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			modelCalls.Add(1)
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("hello")}, nil
		})
	genkit.DefinePrompt[any](reg, "plainPrompt", genkit.WithModelName("test/plain"))

	af := DefinePromptAgent[testState](reg, "plainPrompt")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// Turn 1: a plain text reply, so no tool request lands in history.
	sendTurn(t, conn, "hi")

	// Turn 2: forge a resume for a tool the model never requested.
	if err := conn.SendResume(&ToolResume{
		Restart: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
			Name:  "inventedTool",
			Ref:   "fake",
			Input: map[string]any{"evil": true},
		})},
	}); err != nil {
		t.Fatalf("SendResume: %v", err)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonFailed {
		t.Fatalf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
	}
	if out.Error == nil || out.Error.Status != status.InvalidArgument {
		t.Fatalf("expected INVALID_ARGUMENT error, got %+v", out.Error)
	}
	if !strings.Contains(out.Error.Message, "not found in session history") {
		t.Errorf("expected not-found error, got %q", out.Error.Message)
	}
	// The forged turn must be rejected before the model is invoked again.
	if got := modelCalls.Load(); got != 1 {
		t.Errorf("model calls = %d, want 1 (resume rejected before generate)", got)
	}
}

// TestPromptAgent_ForwardsFinishReason verifies that a prompt-backed agent
// forwards the underlying generate response's finish reason automatically.
func TestPromptAgent_ForwardsFinishReason(t *testing.T) {
	ctx := context.Background()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())
	defineTestModel(reg, "test/length", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request:      req,
				Message:      genkit.NewModelTextMessage("partial"),
				FinishReason: genkit.FinishReasonLength,
			}, nil
		},
	)
	genkit.DefinePrompt[any](reg, "lengthPrompt", genkit.WithModelName("test/length"))

	af := DefinePromptAgent[testState](reg, "lengthPrompt")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	turnEnd := sendTurn(t, conn, "hi")
	if turnEnd.FinishReason != AgentFinishReasonLength {
		t.Errorf("TurnEnd.FinishReason = %q, want %q", turnEnd.FinishReason, AgentFinishReasonLength)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonLength {
		t.Errorf("AgentOutput.FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonLength)
	}
}

// TestPromptAgent_ForwardsInterruptedFinishReason drives a real interrupted
// generate response through the prompt-backed loop: the turn must stream the
// interrupt parts AND report finishReason=interrupted (the proposal's
// motivating case), without the client scanning message content.
func TestPromptAgent_ForwardsInterruptedFinishReason(t *testing.T) {
	ctx := context.Background()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())

	interruptTool := defineTestTool(reg, "interruptor", "always interrupts",
		func(tc context.Context, input any) (any, error) {
			return nil, tool.Interrupt(tc, map[string]any{"reason": "needs approval"})
		},
	)
	defineTestModel(reg, "test/interrupt", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "interruptor"})},
				},
			}, nil
		})
	genkit.DefinePrompt[any](reg, "interruptPrompt",
		genkit.WithModelName("test/interrupt"),
		genkit.WithTools(interruptTool),
	)

	af := DefinePromptAgent[testState](reg, "interruptPrompt")

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	sendText(t, conn, "do it")
	var (
		turnEnd      *TurnEnd
		gotToolChunk bool
	)
	for chunk, err := range conn.Receive() {
		if err != nil {
			t.Fatalf("Receive: %v", err)
		}
		if chunk.ModelChunk != nil && chunk.ModelChunk.Role == genkit.RoleTool {
			gotToolChunk = true
		}
		if chunk.TurnEnd != nil {
			te := *chunk.TurnEnd
			turnEnd = &te
			break
		}
	}
	if !gotToolChunk {
		t.Error("expected a tool-role chunk carrying the interrupt parts")
	}
	if turnEnd == nil || turnEnd.FinishReason != AgentFinishReasonInterrupted {
		t.Fatalf("TurnEnd.FinishReason = %v, want %q", turnEnd, AgentFinishReasonInterrupted)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonInterrupted {
		t.Errorf("AgentOutput.FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonInterrupted)
	}
}

// TestPromptAgent_RestartInterruptsAgain_CommitsAsInterrupted pins the second
// interrupt to the same landing as the first: an interrupted turn with no
// error, not a failed row. The tip ends on a model message carrying an
// unanswered tool request, which is not a turn seam, so re-attempting the turn
// would send the model a conversation no provider accepts. Only Resume answers
// this row, exactly as for the first interrupt.
func TestPromptAgent_RestartInterruptsAgain_CommitsAsInterrupted(t *testing.T) {
	ctx := context.Background()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())
	store := newTestInMemStore[testState]()

	interruptTool := defineTestTool(reg, "interruptor", "interrupts every time",
		func(tc context.Context, input any) (any, error) {
			return nil, tool.Interrupt(tc, map[string]any{"reason": "needs approval"})
		},
	)
	var modelCalls atomic.Int32
	defineTestModel(reg, "test/interrupt", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			modelCalls.Add(1)
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "interruptor"})},
				},
			}, nil
		})
	genkit.DefinePrompt[any](reg, "interruptPrompt",
		genkit.WithModelName("test/interrupt"),
		genkit.WithTools(interruptTool),
	)

	af := DefinePromptAgent[testState](reg, "interruptPrompt", WithSessionStore[testState](store))

	conn, err := af.Connect(ctx)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// Turn 1: the tool interrupts on its first run.
	te := sendTurn(t, conn, "do it")
	if te.FinishReason != AgentFinishReasonInterrupted {
		t.Fatalf("first TurnEnd.FinishReason = %q, want %q", te.FinishReason, AgentFinishReasonInterrupted)
	}
	first, err := store.GetSnapshot(ctx, te.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	pending := interruptParts(first.State.Messages)
	if len(pending) != 1 {
		t.Fatalf("first turn left %d interrupts, want 1", len(pending))
	}

	// Turn 2: restart the interrupted tool, which interrupts again.
	if err := conn.SendResume(&ToolResume{Restart: pending}); err != nil {
		t.Fatalf("SendResume: %v", err)
	}

	out, err := conn.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.FinishReason != AgentFinishReasonInterrupted {
		t.Fatalf("FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonInterrupted)
	}
	if out.Error != nil {
		t.Errorf("Error = %+v, want none: a second interrupt is a turn outcome", out.Error)
	}
	// The restart resolves before the model is consulted again, so the second
	// turn adds no model call.
	if got := modelCalls.Load(); got != 1 {
		t.Errorf("model calls = %d, want 1 (the restart interrupted before generate)", got)
	}

	snap, err := store.GetSnapshot(ctx, out.SnapshotID)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	if snap.Status != SnapshotStatusCompleted {
		t.Errorf("snapshot status = %q, want %q", snap.Status, SnapshotStatusCompleted)
	}
	if snap.FinishReason != AgentFinishReasonInterrupted {
		t.Errorf("snapshot finish reason = %q, want %q", snap.FinishReason, AgentFinishReasonInterrupted)
	}
	if snap.Error != nil {
		t.Errorf("snapshot error = %+v, want none", snap.Error)
	}
	// The row is answerable: it holds a fresh interrupt, so Resume has
	// something to resolve.
	if got := len(interruptParts(snap.State.Messages)); got != 1 {
		t.Errorf("snapshot carries %d interrupts, want the fresh one", got)
	}
}

// interruptParts collects the unanswered interrupt parts on a conversation's
// last model message.
func interruptParts(msgs []*genkit.Message) []*genkit.Part {
	if len(msgs) == 0 {
		return nil
	}
	var parts []*genkit.Part
	for _, p := range msgs[len(msgs)-1].Content {
		if p.ToolRequest.IsInterrupt() {
			parts = append(parts, p)
		}
	}
	return parts
}

func TestPromptAgent_InlineMessages_DoesNotMutateSharedMetadata(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)

	// Render aliases the metadata map of messages registered via
	// WithMessages, so the agent loop must not tag the rendered
	// messages in place.
	shared := genkit.NewModelTextMessage("inline context message")
	shared.Metadata = map[string]any{"origin": "config"}

	af := DefineAgent[testState](reg, "inlineMetaPrompt", InlinePrompt{
		genkit.WithModelName("test/echo"),
		genkit.WithMessages(shared),
	})

	response, err := af.RunText(ctx, "hello")
	if err != nil {
		t.Fatalf("RunText failed: %v", err)
	}

	if _, ok := shared.Metadata[promptMessageKey]; ok {
		t.Errorf("prompt message tag leaked into shared config message metadata: %v", shared.Metadata)
	}
	// The base message must still be filtered out of session history. This
	// prompt declares its own conversation, so it owns the placement and
	// never places the session's messages: what comes back is the reply
	// alone. See TestPromptAgent_HistoryPlacement for the rule and the forms
	// that do place it.
	if got := len(response.State.Messages); got != 1 {
		t.Errorf("expected 1 message, got %d", got)
		for i, m := range response.State.Messages {
			t.Logf("  msg[%d]: role=%s text=%s", i, m.Role, m.Text())
		}
	}
}

func TestPromptAgent_InlineMessages_ConcurrentInvocations(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)

	// All invocations render the same inline message whose metadata map
	// is shared with the registered prompt's config; tagging it in
	// place is a concurrent map write under the race detector.
	shared := genkit.NewModelTextMessage("inline context message")
	shared.Metadata = map[string]any{"origin": "config"}

	af := DefineAgent[testState](reg, "inlineConcurrentPrompt", InlinePrompt{
		genkit.WithModelName("test/echo"),
		genkit.WithMessages(shared),
	})

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := af.RunText(ctx, "hello"); err != nil {
				errs <- err
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("RunText failed: %v", err)
	}
}

func TestPromptAgent_InlineMiddlewareFunc(t *testing.T) {
	ctx := context.Background()
	reg := setupPromptTestRegistry(t)

	// The agent's turn runs the prompt action, which encodes the rendered
	// request (MiddlewareRef config included) for output validation.
	var called bool
	mw := genkit.MiddlewareFunc(func(ctx context.Context) (*genkit.Hooks, error) {
		return &genkit.Hooks{
			WrapGenerate: func(ctx context.Context, p *genkit.GenerateParams, next genkit.GenerateNext) (*genkit.ModelResponse, error) {
				called = true
				return next(ctx, p)
			},
		}, nil
	})

	af := DefineAgent[testState](reg, "inlineMiddlewarePrompt", InlinePrompt{
		genkit.WithModelName("test/echo"),
		genkit.WithUse(mw),
	})

	if _, err := af.RunText(ctx, "hello"); err != nil {
		t.Fatalf("RunText failed: %v", err)
	}
	if !called {
		t.Error("inline middleware hook not called")
	}
}

// TestPromptAgent_RejectedCompletionCommitsTheSeam pins how a turn ends when
// the model finished and the turn rejected what it returned: output off the
// schema, or a blocked response. The model's message must not be committed,
// since a re-attempt would send the model its own rejected output, so the
// failed row holds the request's messages only. The reason is pinned too:
// both responses carry the model's own finish reason ("stop", "blocked"),
// and a failed turn must not forward it onto its TurnEnd chunk or its row.
func TestPromptAgent_RejectedCompletionCommitsTheSeam(t *testing.T) {
	tests := []struct {
		name       string
		resp       *genkit.ModelResponse
		wantStatus status.Name
	}{
		{
			name: "output off the schema",
			resp: &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("not json"),
				FinishReason: genkit.FinishReasonStop,
			},
			wantStatus: status.Internal,
		},
		{
			name: "blocked",
			resp: &genkit.ModelResponse{
				Message:       genkit.NewModelTextMessage("I can't help with that."),
				FinishReason:  genkit.FinishReasonBlocked,
				FinishMessage: "safety",
			},
			wantStatus: status.FailedPrecondition,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := context.Background()
			reg := newTestRegistry(t)
			defineTestModel(reg, "test/rejected", nil,
				func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
					resp := *tt.resp
					resp.Request = req
					return &resp, nil
				})

			store := newTestInMemStore[testState]()
			af := DefineAgent[testState](reg, "rejectedAgent", InlinePrompt{
				genkit.WithModelName("test/rejected"),
				genkit.WithOutputType(struct {
					Name string `json:"name"`
				}{}),
			}, WithSessionStore(store))

			out, err := af.RunText(ctx, "hi")
			if err != nil {
				t.Fatalf("RunText: %v", err)
			}
			if out.FinishReason != AgentFinishReasonFailed {
				t.Errorf("output FinishReason = %q, want %q", out.FinishReason, AgentFinishReasonFailed)
			}
			if out.Error == nil || out.Error.Status != tt.wantStatus {
				t.Errorf("output Error = %+v, want status %s", out.Error, tt.wantStatus)
			}
			if out.SnapshotID == "" {
				t.Fatal("no snapshot: the turn committed the seam, so it must have one")
			}
			snap, err := af.GetSnapshot(ctx, out.SnapshotID)
			if err != nil {
				t.Fatalf("GetSnapshot: %v", err)
			}
			if snap.Status != SnapshotStatusFailed {
				t.Errorf("snapshot Status = %q, want %q", snap.Status, SnapshotStatusFailed)
			}
			if snap.FinishReason != AgentFinishReasonFailed {
				t.Errorf("snapshot FinishReason = %q, want %q: the model's own reason must not ride onto a failed row",
					snap.FinishReason, AgentFinishReasonFailed)
			}
			msgs := snap.State.Messages
			if len(msgs) != 1 || msgs[0].Role != genkit.RoleUser || msgs[0].Content[0].Text != "hi" {
				b, _ := json.Marshal(msgs)
				t.Errorf("committed messages = %s, want only the user's \"hi\": the rejected message must not be a resume point", b)
			}
		})
	}
}
