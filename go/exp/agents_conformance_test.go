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

// Agent conformance test runner (Go harness).
//
// Reads the shared spec from tests/specs/agent.yaml and executes each test
// case against harness-provided agent implementations. The spec is shared
// across language implementations (JS, Go, ...) to ensure cross-language
// compatibility of the Agent abstraction at the wire-protocol level. See
// docs/agents-conformance-testing.md for the full spec format reference and
// harness requirements, and js/genkit/tests/ai/agents_spec_test.ts for the
// reference (JS) harness this one mirrors.
//
// The harness lives in the external package genkitx_test (not package aix) so
// it exercises only the public API and the production in-memory store
// (localstore.InMemorySessionStore), matching what the JS harness does.
package genkitx_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/goccy/go-yaml"

	genkit "github.com/genkit-ai/genkit-go/v2"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/exp/localstore"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tool"
)

// specPath is relative to this package directory (go/ai/exp).
const specPath = "../../tests/specs/agent.yaml"

// supportedRequires lists the gated spec capabilities this runtime
// implements. A test whose `requires` names anything absent here is
// skipped, so the shared spec can carry cases for features an SDK has not
// adopted yet. A name absent from the spec's own `capabilities` list is a
// typo instead, and fails.
var supportedRequires = map[string]bool{
	"resumable-failures": true,
	"resumable-aborts":   true,
}

// customState is the single session-state type used by every conformance
// agent. A free-form map lets the custom-state agents manipulate arbitrary
// JSON ({counter, status, ...}) while the prompt agents simply ignore it,
// so one concrete Agent[State] type serves the whole (dynamically-typed)
// spec — mirroring the JS harness's use of a single dynamic agent type.
type customState = map[string]any

// ---------------------------------------------------------------------------
// Spec types
// ---------------------------------------------------------------------------

type specSuite struct {
	// Capabilities is every name a test may put in `requires`. It is the
	// spec's own registry, so a misspelled capability fails here rather than
	// skipping the test in every SDK at once.
	Capabilities []string   `yaml:"capabilities"`
	Tests        []specTest `yaml:"tests"`
}

type specTest struct {
	Name        string           `yaml:"name"`
	Description string           `yaml:"description"`
	Agent       string           `yaml:"agent"`
	Requires    []string         `yaml:"requires"`
	Steps       []map[string]any `yaml:"steps"`
}

// ---------------------------------------------------------------------------
// Tool input/output schemas
// ---------------------------------------------------------------------------

type interruptIn struct {
	Query string `json:"query"`
}
type interruptOut struct {
	Answer string `json:"answer"`
}
type restartIn struct {
	Action string `json:"action"`
}
type restartOut struct {
	Result string `json:"result"`
}

// ---------------------------------------------------------------------------
// Programmable model
// ---------------------------------------------------------------------------

// programmableModel is a model whose per-call response behavior is set per
// `send` step via setHandler. It mirrors the JS defineProgrammableModel
// helper: modelResponses[i] is returned for the i-th generate call and
// streamChunks[i] (if present) is emitted before it.
type programmableModel struct {
	mu      sync.Mutex
	handler func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error)
}

// untypedModelFunc is a test model function that reads its config from the
// request rather than taking it as a parameter.
type untypedModelFunc = func(context.Context, *genkit.ModelRequest, genkit.ModelStreamCallback) (*genkit.ModelResponse, error)

// withAnyConfig adapts fn to an [genkit.ModelFunc] that accepts any config.
func withAnyConfig(fn untypedModelFunc) genkit.ModelFunc[any] {
	return func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return fn(ctx, req, cb)
	}
}

func (pm *programmableModel) setHandler(h func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error)) {
	pm.mu.Lock()
	defer pm.mu.Unlock()
	pm.handler = h
}

func (pm *programmableModel) generate(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
	pm.mu.Lock()
	h := pm.handler
	pm.mu.Unlock()
	if h == nil {
		return nil, fmt.Errorf("programmableModel: no handler set for this step")
	}
	return h(ctx, req, cb)
}

// ---------------------------------------------------------------------------
// Harness setup
// ---------------------------------------------------------------------------

type harness struct {
	pm     *programmableModel
	agents map[string]*genkitx.Agent[customState]
	// stores holds the in-memory store for each server-managed agent, keyed
	// by agent name, so the getSnapshotData/abort/waitUntilCompleted steps can
	// resolve snapshots directly (the public, local-caller path).
	stores map[string]*localstore.InMemorySessionStore[customState]
	// blocked holds, for each agent whose fixture blocks a turn until it is
	// aborted, a channel the fixture signals on entering that turn. The abort
	// step waits on it, so the abort lands with the blocked turn in flight and
	// every turn sent ahead of it committed, as the spec's cases assume.
	// Without it the abort can land before Run starts a queued turn, which
	// Run then drops.
	blocked map[string]chan struct{}
}

func setupHarness(t *testing.T) *harness {
	t.Helper()
	reg := genkit.MustInit(context.Background(), genkit.WithExperimental())

	pm := &programmableModel{}
	defineTestModel(reg, "programmableModel",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true, Tools: true}},
		pm.generate)

	// --- Tools ---

	testTool := defineTestTool(reg, "testTool", "A simple test tool",
		func(tc context.Context, _ struct{}) (string, error) {
			return "tool called", nil
		})

	// interruptTool always pauses the turn, returning the tool request to the
	// client for external resolution (resume.respond).
	interruptTool := defineTestTool(reg, "interruptTool", "An interrupt tool",
		func(tc context.Context, _ interruptIn) (interruptOut, error) {
			return interruptOut{}, tool.Interrupt(tc, nil)
		})

	// restartTool interrupts on first call and succeeds when restarted with
	// resumed metadata (resume.restart).
	restartTool := defineTestTool(reg, "restartTool", "A tool that requires confirmation before executing",
		func(tc context.Context, in restartIn) (restartOut, error) {
			if _, resumed := tool.ResumeData[map[string]any](tc); !resumed {
				return restartOut{}, tool.Interrupt(tc, map[string]any{"requiresConfirmation": true})
			}
			return restartOut{Result: "confirmed: " + in.Action}, nil
		})

	// flakyTool fails its first call and succeeds after, so a spec case can
	// fail a turn mid tool round and re-attempt it. The counter is per
	// harness, and setupHarness runs per test, so each test's first call
	// fails.
	var flakyCalls atomic.Int32
	flakyTool := defineTestTool(reg, "flakyTool", "A tool that fails its first call",
		func(tc context.Context, _ struct{}) (string, error) {
			if flakyCalls.Add(1) == 1 {
				return "", status.Errorf(status.ErrUnavailable, "flaky tool failed")
			}
			return "tool recovered", nil
		})

	h := &harness{
		pm:     pm,
		agents: map[string]*genkitx.Agent[customState]{},
		stores: map[string]*localstore.InMemorySessionStore[customState]{},
		blocked: map[string]chan struct{}{
			"customAgentAbortable": make(chan struct{}, 1),
		},
	}

	// newStore makes a fresh store for a server-managed agent and records it.
	newStore := func(name string) genkitx.AgentOption[customState] {
		s := localstore.NewInMemorySessionStore[customState]()
		h.stores[name] = s
		return genkitx.WithSessionStore[customState](s)
	}

	cfg := map[string]any{"temperature": 1}
	model := genkit.WithModelName("programmableModel")

	// --- Prompt-backed agents ---

	h.agents["promptAgent"] = genkitx.DefineAgent[customState](reg, "promptAgent",
		genkitx.InlinePrompt{model, genkit.WithConfig(cfg)})

	h.agents["promptAgentWithStore"] = genkitx.DefineAgent[customState](reg, "promptAgentWithStore",
		genkitx.InlinePrompt{model, genkit.WithConfig(cfg)}, newStore("promptAgentWithStore"))

	h.agents["promptAgentWithTools"] = genkitx.DefineAgent[customState](reg, "promptAgentWithTools",
		genkitx.InlinePrompt{model, genkit.WithConfig(cfg), genkit.WithTools(testTool)})

	h.agents["promptAgentWithInterrupt"] = genkitx.DefineAgent[customState](reg, "promptAgentWithInterrupt",
		genkitx.InlinePrompt{model, genkit.WithConfig(cfg), genkit.WithTools(interruptTool)},
		newStore("promptAgentWithInterrupt"))

	h.agents["promptAgentWithRestartTool"] = genkitx.DefineAgent[customState](reg, "promptAgentWithRestartTool",
		genkitx.InlinePrompt{model, genkit.WithConfig(cfg), genkit.WithTools(restartTool)},
		newStore("promptAgentWithRestartTool"))

	h.agents["promptAgentWithToolsAndStore"] = genkitx.DefineAgent[customState](reg, "promptAgentWithToolsAndStore",
		genkitx.InlinePrompt{model, genkit.WithConfig(cfg), genkit.WithTools(testTool, flakyTool), genkit.WithFailOnToolError(true)},
		newStore("promptAgentWithToolsAndStore"))

	// --- Custom agents ---

	// customAgentBlocking: server-managed, blocks until its context is
	// cancelled (abort). Used for abort-while-pending tests.
	h.agents["customAgentBlocking"] = genkitx.DefineCustomAgent(reg, "customAgentBlocking",
		func(ctx context.Context, _ genkitx.Responder, sess *genkitx.SessionRunner[customState]) (*genkitx.AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, _ *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			}); err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{Message: genkit.NewModelTextMessage("unblocked")}, nil
		}, newStore("customAgentBlocking"))

	// customAgentAbortable: server-managed, records the turn and blocks until
	// its context is cancelled on the turn whose message is "block". Used for
	// the resumable-abort cases, where the abort has to land with a committed
	// turn behind it and an unfinished one in front of it.
	h.agents["customAgentAbortable"] = genkitx.DefineCustomAgent(reg, "customAgentAbortable",
		func(ctx context.Context, _ genkitx.Responder, sess *genkitx.SessionRunner[customState]) (*genkitx.AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, in *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				sess.AddMessages(in.Message)
				if in.Message != nil && in.Message.Text() == "block" {
					select {
					case h.blocked["customAgentAbortable"] <- struct{}{}:
					default:
					}
					<-ctx.Done()
					// No TurnResult: the turn commits nothing, so the message
					// it just added rolls back with it.
					return nil, ctx.Err()
				}
				sess.AddMessages(genkit.NewModelTextMessage("ack"))
				return nil, nil
			}); err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{Message: genkit.NewModelTextMessage("done")}, nil
		}, newStore("customAgentAbortable"))

	// customAgentFailing: server-managed, fails during processing. Used for
	// detach + background failure tests.
	h.agents["customAgentFailing"] = genkitx.DefineCustomAgent(reg, "customAgentFailing",
		func(ctx context.Context, _ genkitx.Responder, sess *genkitx.SessionRunner[customState]) (*genkitx.AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, _ *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				return nil, errors.New("intentional failure")
			}); err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{Message: genkit.NewModelTextMessage("unreachable")}, nil
		}, newStore("customAgentFailing"))

	// customAgentWithArtifacts: client-managed, streams and dedupes artifacts.
	h.agents["customAgentWithArtifacts"] = genkitx.DefineCustomAgent(reg, "customAgentWithArtifacts",
		func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[customState]) (*genkitx.AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, _ *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				resp.SendArtifact(&genkitx.Artifact{Name: "doc1", Parts: []*genkit.Part{genkit.NewTextPart("v1")}})
				resp.SendArtifact(&genkitx.Artifact{Name: "doc1", Parts: []*genkit.Part{genkit.NewTextPart("v2")}})
				resp.SendArtifact(&genkitx.Artifact{Name: "doc2", Parts: []*genkit.Part{genkit.NewTextPart("other")}})
				return nil, nil
			}); err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{
				Artifacts: sess.Artifacts(),
				Message:   genkit.NewModelTextMessage("done"),
			}, nil
		})

	// customAgentWithCustomState: client-managed, increments custom.counter.
	h.agents["customAgentWithCustomState"] = genkitx.DefineCustomAgent(reg, "customAgentWithCustomState",
		counterAgentFunc())

	// customAgentWithMultiCustomState: client-managed, three sequential
	// custom-state updates in one turn (to exercise the customPatch contract).
	h.agents["customAgentWithMultiCustomState"] = genkitx.DefineCustomAgent(reg, "customAgentWithMultiCustomState",
		func(ctx context.Context, _ genkitx.Responder, sess *genkitx.SessionRunner[customState]) (*genkitx.AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, _ *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				sess.UpdateCustom(func(customState) customState {
					return customState{"counter": float64(1), "status": "working"}
				})
				sess.UpdateCustom(func(s customState) customState {
					out := cloneCustom(s)
					out["counter"] = float64(2)
					return out
				})
				sess.UpdateCustom(func(s customState) customState {
					out := cloneCustom(s)
					out["status"] = "done"
					return out
				})
				return nil, nil
			}); err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{Message: genkit.NewModelTextMessage("done")}, nil
		})

	// customAgentWithArtifactsStore: server-managed, adds a numbered artifact
	// per invocation based on existing count.
	h.agents["customAgentWithArtifactsStore"] = genkitx.DefineCustomAgent(reg, "customAgentWithArtifactsStore",
		func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[customState]) (*genkitx.AgentResult, error) {
			if err := sess.Run(ctx, func(ctx context.Context, _ *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				count := len(sess.Artifacts()) + 1
				resp.SendArtifact(&genkitx.Artifact{
					Name:  fmt.Sprintf("doc%d", count),
					Parts: []*genkit.Part{genkit.NewTextPart(fmt.Sprintf("content%d", count))},
				})
				return nil, nil
			}); err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{
				Artifacts: sess.Artifacts(),
				Message:   genkit.NewModelTextMessage("done"),
			}, nil
		}, newStore("customAgentWithArtifactsStore"))

	// customAgentWithCustomStateStore: server-managed counter agent.
	h.agents["customAgentWithCustomStateStore"] = genkitx.DefineCustomAgent(reg, "customAgentWithCustomStateStore",
		counterAgentFunc(), newStore("customAgentWithCustomStateStore"))

	return h
}

// counterAgentFunc returns an agent func that increments custom.counter by 1
// each turn (default 0 -> 1), used by both the client- and server-managed
// custom-state agents.
func counterAgentFunc() genkitx.AgentFunc[customState] {
	return func(ctx context.Context, _ genkitx.Responder, sess *genkitx.SessionRunner[customState]) (*genkitx.AgentResult, error) {
		if err := sess.Run(ctx, func(ctx context.Context, _ *genkitx.AgentInput) (*genkitx.TurnResult, error) {
			sess.UpdateCustom(func(s customState) customState {
				counter := float64(0)
				if s != nil {
					if c, ok := s["counter"].(float64); ok {
						counter = c
					}
				}
				return customState{"counter": counter + 1}
			})
			return nil, nil
		}); err != nil {
			return nil, err
		}
		return &genkitx.AgentResult{Message: genkit.NewModelTextMessage("done")}, nil
	}
}

func cloneCustom(s customState) customState {
	out := make(customState, len(s)+1)
	for k, v := range s {
		out[k] = v
	}
	return out
}

// ---------------------------------------------------------------------------
// Test runner
// ---------------------------------------------------------------------------

func TestAgentConformance(t *testing.T) {
	data, err := os.ReadFile(specPath)
	if err != nil {
		t.Fatalf("read spec %s: %v", specPath, err)
	}
	var suite specSuite
	if err := yaml.Unmarshal(data, &suite); err != nil {
		t.Fatalf("parse spec: %v", err)
	}
	if len(suite.Tests) == 0 {
		t.Fatal("spec contains no tests")
	}

	known := map[string]bool{}
	for _, c := range suite.Capabilities {
		known[c] = true
	}

	for _, tc := range suite.Tests {
		t.Run(tc.Name, func(t *testing.T) {
			for _, req := range tc.Requires {
				if !known[req] {
					t.Fatalf("unknown capability %q; add it to the spec's capabilities list or fix the spelling", req)
				}
				if !supportedRequires[req] {
					t.Skipf("requires unsupported capability %q", req)
				}
			}
			h := setupHarness(t)
			agent, ok := h.agents[tc.Agent]
			if !ok {
				t.Fatalf("unknown agent %q in test %q", tc.Agent, tc.Name)
			}
			store := h.stores[tc.Agent] // nil for client-managed agents

			captures := map[string]any{}
			for i, step := range tc.Steps {
				stepType, _ := step["type"].(string)
				label := fmt.Sprintf("step[%d] (%s)", i, stepType)
				switch stepType {
				case "send":
					h.executeSend(t, label, agent, step, captures)
				case "getSnapshotData":
					executeGetSnapshotData(t, label, store, step, captures)
				case "abort":
					if ch := h.blocked[tc.Agent]; ch != nil {
						select {
						case <-ch:
						case <-time.After(10 * time.Second):
							t.Fatalf("%s: the agent never reached its blocking turn", label)
						}
					}
					executeAbort(t, label, agent, store, step, captures)
				case "waitUntilCompleted":
					executeWaitUntilCompleted(t, label, store, step, captures)
				default:
					t.Fatalf("%s: unknown step type %q", label, stepType)
				}
				if t.Failed() {
					// Stop at the first failing step: later steps usually
					// depend on captures the failed step would have produced.
					return
				}
			}
		})
	}
}

// ---------------------------------------------------------------------------
// send
// ---------------------------------------------------------------------------

func (h *harness) executeSend(t *testing.T, label string, agent *genkitx.Agent[customState], step map[string]any, captures map[string]any) {
	t.Helper()
	resolved := resolveTemplates(t, label, step, captures)

	// Program the model for this step. An entry may be a response, or
	// `error: {status, message}` to fail that call with a classified error
	// (how a spec case makes a turn fail mid loop).
	if raw, hasResp := resolved["modelResponses"]; hasResp {
		rawTurns, ok := raw.([]any)
		if !ok {
			t.Fatalf("%s: modelResponses is not a list", label)
		}
		type modelTurn struct {
			resp *genkit.ModelResponse
			err  error
		}
		turns := make([]modelTurn, len(rawTurns))
		for i, raw := range rawTurns {
			if m, ok := raw.(map[string]any); ok {
				if e, ok := m["error"].(map[string]any); ok {
					msg := asString(e["message"])
					if name := asString(e["status"]); name != "" {
						turns[i].err = status.Errorf(status.Base(status.Name(name)), "%s", msg)
					} else {
						turns[i].err = errors.New(msg)
					}
					continue
				}
			}
			jsonConvert(t, label, raw, &turns[i].resp)
		}
		var streamChunks [][]*genkit.ModelResponseChunk
		if sc, ok := resolved["streamChunks"]; ok {
			jsonConvert(t, label, sc, &streamChunks)
		}
		counter := 0
		h.pm.setHandler(func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			i := counter
			counter++
			if cb != nil && i < len(streamChunks) {
				for _, chunk := range streamChunks[i] {
					if err := cb(ctx, chunk); err != nil {
						return nil, err
					}
				}
			}
			if i < len(turns) {
				if turns[i].err != nil {
					return nil, turns[i].err
				}
				// Echo the request back on the response, as every real model
				// does. The prompt agent's tool loop relies on response.Request
				// to thread intermediate tool-request/response messages into
				// session history (modelResp.History()); without it the loop
				// falls back to recording only the final message.
				resp := turns[i].resp
				resp.Request = req
				return resp, nil
			}
			return nil, fmt.Errorf("programmableModel: no response for generate call %d", i)
		})
	} else {
		h.pm.setHandler(nil)
	}

	// Build invocation options from init.
	var opts []genkitx.InvocationOption[customState]
	if initRaw, ok := resolved["init"].(map[string]any); ok {
		if sid := asString(initRaw["snapshotId"]); sid != "" {
			opts = append(opts, genkitx.WithSnapshotID[customState](sid))
		}
		if sess := asString(initRaw["sessionId"]); sess != "" {
			opts = append(opts, genkitx.WithSessionID[customState](sess))
		}
		if st, ok := initRaw["state"]; ok {
			var state genkitx.SessionState[customState]
			jsonConvert(t, label, st, &state)
			opts = append(opts, genkitx.WithState(&state))
		}
	}

	// Parse inputs.
	var inputs []*genkitx.AgentInput
	if in, ok := resolved["inputs"]; ok {
		jsonConvert(t, label, in, &inputs)
	}

	// Guard against a hung invocation (a regression could leave a turn
	// blocked forever): a real conformance run completes in milliseconds.
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	var (
		output        *genkitx.AgentOutput[customState]
		invocationErr error
		chunks        []*genkitx.AgentStreamChunk
	)

	conn, err := agent.Connect(ctx, opts...)
	if err != nil {
		invocationErr = err
	} else {
		// Drain the stream concurrently with sending so the agent's responder
		// never blocks on a full stream buffer while inputs are still being
		// sent (matches the JS harness's concurrent send/stream).
		done := make(chan struct{})
		go func() {
			defer close(done)
			for chunk, rerr := range conn.Receive() {
				if rerr != nil {
					return
				}
				chunks = append(chunks, chunk)
			}
		}()
		for _, input := range inputs {
			// Send errors are not fatal: once an invocation resolves (e.g. a
			// failed turn) further sends race it; the outcome is on Output.
			_ = conn.Send(input)
		}
		_ = conn.Close()
		<-done
		output, invocationErr = conn.Output()
	}

	// expectError: the turn is expected to throw (API misuse) rather than
	// resolve with a graceful finishReason:'failed' output. Assert the error's
	// status (exactly) and message (substring), then stop.
	if ee, ok := resolved["expectError"].(map[string]any); ok {
		assertThrownError(t, label, invocationErr, ee)
		return
	}

	// --- Assertions ---
	assertChunks(t, label, chunks, resolved["expectChunks"])
	if eo, ok := resolved["expectOutput"].(map[string]any); ok {
		assertOutput(t, label, output, invocationErr, eo)
	} else if invocationErr != nil {
		t.Fatalf("%s: invocation failed: %v", label, invocationErr)
	}

	// --- Captures (read from the raw step; these are plain names) ---
	if output != nil {
		if name, ok := step["captureSnapshotId"].(string); ok {
			if output.SnapshotID == "" {
				t.Fatalf("%s: captureSnapshotId %q requested but output has no snapshotId", label, name)
			}
			captures[name] = output.SnapshotID
		}
		if name, ok := step["captureState"].(string); ok {
			if output.State == nil {
				t.Fatalf("%s: captureState %q requested but output has no state", label, name)
			}
			captures[name] = canon(t, output.State)
		}
		if name, ok := step["captureSessionId"].(string); ok {
			if output.State == nil || output.State.SessionID == "" {
				t.Fatalf("%s: captureSessionId %q requested but output has no state.sessionId", label, name)
			}
			captures[name] = output.State.SessionID
		}
	} else {
		for _, key := range []string{"captureSnapshotId", "captureState", "captureSessionId"} {
			if name, ok := step[key].(string); ok {
				t.Fatalf("%s: %s %q requested but invocation produced no output (err: %v)", label, key, name, invocationErr)
			}
		}
	}
}

// assertChunks performs the semi-strict ordered chunk comparison: same length
// and order, with type-aware matching per chunk (turnEnd asserts presence and,
// when specified, finishReason; modelChunk/artifact/customPatch use contains).
func assertChunks(t *testing.T, label string, actual []*genkitx.AgentStreamChunk, expectRaw any) {
	t.Helper()
	if expectRaw == nil {
		return
	}
	expected, ok := canon(t, expectRaw).([]any)
	if !ok {
		t.Fatalf("%s: expectChunks is not a list", label)
	}
	actualCanon := make([]any, len(actual))
	for i, c := range actual {
		actualCanon[i] = canon(t, c)
	}
	if len(actualCanon) != len(expected) {
		t.Errorf("%s: expected %d chunks, got %d.\n  expected: %s\n  actual:   %s",
			label, len(expected), len(actualCanon), mustJSON(expected), mustJSON(actualCanon))
		return
	}
	for i := range expected {
		if err := matchChunk(actualCanon[i], expected[i]); err != nil {
			t.Errorf("%s: chunk[%d]: %v\n  expected: %s\n  actual:   %s",
				label, i, err, mustJSON(expected[i]), mustJSON(actualCanon[i]))
		}
	}
}

func matchChunk(actual, expected any) error {
	em, ok := expected.(map[string]any)
	if !ok {
		return matchContains(actual, expected, "chunk")
	}
	am, _ := actual.(map[string]any)
	switch {
	case hasKey(em, "turnEnd"):
		te, ok := am["turnEnd"].(map[string]any)
		if !ok {
			return fmt.Errorf("expected turnEnd chunk")
		}
		// snapshotId is dynamic; only finishReason is asserted when specified.
		if exTE, _ := em["turnEnd"].(map[string]any); exTE != nil {
			if fr, ok := exTE["finishReason"]; ok {
				if !reflect.DeepEqual(te["finishReason"], fr) {
					return fmt.Errorf("turnEnd.finishReason: want %v, got %v", fr, te["finishReason"])
				}
			}
		}
		return nil
	case hasKey(em, "modelChunk"):
		return matchContains(am["modelChunk"], em["modelChunk"], "modelChunk")
	case hasKey(em, "artifact"):
		return matchContains(am["artifact"], em["artifact"], "artifact")
	case hasKey(em, "customPatch"):
		return matchContains(am["customPatch"], em["customPatch"], "customPatch")
	default:
		return matchContains(actual, expected, "chunk")
	}
}

func assertOutput(t *testing.T, label string, output *genkitx.AgentOutput[customState], invocationErr error, expect map[string]any) {
	t.Helper()

	wantsFailure := false
	if fr, ok := expect["finishReason"].(string); ok && fr == "failed" {
		wantsFailure = true
	}
	if _, ok := expect["errorContains"]; ok {
		wantsFailure = true
	}

	if invocationErr != nil {
		// The implementation returned a transport-level error instead of a
		// graceful AgentOutput. Surface this explicitly: a spec that expects a
		// graceful failure (finishReason=failed) is not satisfied by a thrown
		// error, so this fails — and the message makes the mismatch obvious.
		errStatus := "<none>"
		var ge *status.Error
		if errors.As(invocationErr, &ge) {
			errStatus = string(ge.Status)
		}
		if wantsFailure {
			t.Errorf("%s: expected a graceful failed AgentOutput, but the invocation returned a transport-level error "+
				"(status=%s): %v", label, errStatus, invocationErr)
		} else {
			t.Fatalf("%s: invocation failed: %v", label, invocationErr)
		}
		return
	}
	if output == nil {
		t.Fatalf("%s: no output and no error", label)
	}

	out := canon(t, output).(map[string]any)

	if msg, ok := expect["message"]; ok {
		if err := matchContains(out["message"], canon(t, msg), "output.message"); err != nil {
			t.Errorf("%s: %v", label, err)
		}
	}
	if b, _ := expect["hasSnapshotId"].(bool); b {
		if s, _ := out["snapshotId"].(string); s == "" {
			t.Errorf("%s: expected output.snapshotId to be a non-empty string", label)
		}
	}
	if b, _ := expect["hasSessionId"].(bool); b {
		if !hasNonEmptySessionID(out["state"]) {
			t.Errorf("%s: expected output.state.sessionId to be a non-empty string, got: %s", label, mustJSON(out["state"]))
		}
	}
	if sc, ok := expect["stateContains"]; ok {
		if err := matchContains(out["state"], canon(t, sc), "output.state"); err != nil {
			t.Errorf("%s: %v", label, err)
		}
	}
	if ac, ok := expect["artifactsContain"]; ok {
		assertArtifactsContain(t, label, out["artifacts"], canon(t, ac))
	}
	if fr, ok := expect["finishReason"]; ok {
		if !reflect.DeepEqual(out["finishReason"], fr) {
			t.Errorf("%s: output.finishReason: want %v, got %v", label, fr, out["finishReason"])
		}
	}
	if ec, ok := expect["errorContains"].(map[string]any); ok {
		assertErrorContains(t, label, "output.error", out["error"], ec)
	}
}

func assertArtifactsContain(t *testing.T, label string, actual any, expected any) {
	t.Helper()
	arts, ok := actual.([]any)
	if !ok {
		t.Errorf("%s: expected output.artifacts to be a list, got %s", label, mustJSON(actual))
		return
	}
	expArts, _ := expected.([]any)
	for _, ea := range expArts {
		em, _ := ea.(map[string]any)
		name, _ := em["name"].(string)
		var found map[string]any
		for _, a := range arts {
			if am, ok := a.(map[string]any); ok {
				if n, _ := am["name"].(string); n == name {
					found = am
					break
				}
			}
		}
		if found == nil {
			t.Errorf("%s: expected artifact %q not found in output.artifacts %s", label, name, mustJSON(actual))
			continue
		}
		if err := matchContains(found, ea, fmt.Sprintf("artifact(%s)", name)); err != nil {
			t.Errorf("%s: %v", label, err)
		}
	}
}

// assertErrorContains matches a structured error: its presence and its status
// (exactly). The error message is intentionally NOT asserted — wording is
// implementation-specific and need not match across language harnesses; the
// cross-language contract is the error status (category).
func assertErrorContains(t *testing.T, label, path string, actual any, expect map[string]any) {
	t.Helper()
	errObj, ok := actual.(map[string]any)
	if !ok || errObj == nil {
		t.Errorf("%s: expected %s to be present, got %s", label, path, mustJSON(actual))
		return
	}
	if st, ok := expect["status"]; ok {
		if !reflect.DeepEqual(errObj["status"], st) {
			t.Errorf("%s: %s.status: want %v, got %v", label, path, st, errObj["status"])
		}
	}
}

// assertThrownError checks that an API-misuse send threw a transport-level
// error (rather than resolving with a graceful output) and that its status
// matches exactly. The error message is intentionally NOT asserted — wording
// is implementation-specific and need not match across language harnesses.
func assertThrownError(t *testing.T, label string, err error, expect map[string]any) {
	t.Helper()
	if err == nil {
		t.Errorf("%s: expected the turn to throw an error, but it resolved successfully", label)
		return
	}
	if st, ok := expect["status"].(string); ok {
		got := ""
		var ge *status.Error
		if errors.As(err, &ge) {
			got = string(ge.Status)
		}
		if got != st {
			t.Errorf("%s: expectError.status: want %q, got %q (error: %v)", label, st, got, err)
		}
	}
}

// ---------------------------------------------------------------------------
// getSnapshotData
// ---------------------------------------------------------------------------

func executeGetSnapshotData(t *testing.T, label string, store *localstore.InMemorySessionStore[customState], step map[string]any, captures map[string]any) {
	t.Helper()
	if store == nil {
		t.Fatalf("%s: agent is client-managed (no store) — getSnapshotData not applicable", label)
	}
	resolved := resolveTemplates(t, label, step, captures)
	snapID := asString(resolved["snapshotId"])
	sessID := asString(resolved["sessionId"])
	if (snapID == "") == (sessID == "") {
		t.Fatalf("%s: getSnapshotData requires exactly one of snapshotId / sessionId", label)
	}

	ctx := context.Background()
	var (
		snap *genkitx.SessionSnapshot[customState]
		err  error
	)
	if snapID != "" {
		snap, err = store.GetSnapshot(ctx, snapID)
	} else {
		snap, err = store.GetLatestSnapshot(ctx, sessID)
	}

	if ee, ok := resolved["expectError"].(string); ok {
		if err == nil {
			t.Errorf("%s: expected error containing %q, but getSnapshotData succeeded", label, ee)
		} else if !strings.Contains(err.Error(), ee) {
			t.Errorf("%s: expected error containing %q, got: %v", label, ee, err)
		}
		return
	}
	if err != nil {
		t.Fatalf("%s: getSnapshotData: %v", label, err)
	}
	if snap == nil {
		t.Fatalf("%s: snapshot not found", label)
	}
	if es, ok := resolved["expectSnapshot"].(map[string]any); ok {
		assertSnapshot(t, label, snap, es)
	}
}

// ---------------------------------------------------------------------------
// abort
// ---------------------------------------------------------------------------

func executeAbort(t *testing.T, label string, agent *genkitx.Agent[customState], store *localstore.InMemorySessionStore[customState], step map[string]any, captures map[string]any) {
	t.Helper()
	if store == nil {
		t.Fatalf("%s: agent is client-managed (no store) — abort not applicable", label)
	}
	resolved := resolveTemplates(t, label, step, captures)
	snapID := asString(resolved["snapshotId"])
	if snapID == "" {
		t.Fatalf("%s: abort requires snapshotId", label)
	}

	ctx := context.Background()

	// Capture the status before aborting so we can assert expectPreviousStatus.
	// (Agent.Abort returns the status *after* the attempt, while the spec
	// asserts the *previous* status — semantically what JS's agent.abort()
	// returns — so the harness reads it directly first.)
	var previous genkitx.SnapshotStatus
	if snap, _ := store.GetSnapshot(ctx, snapID); snap != nil {
		previous = normalizeStatus(snap.Status)
	}
	if _, err := agent.Abort(ctx, snapID); err != nil {
		t.Fatalf("%s: abort: %v", label, err)
	}

	if raw, present := step["expectPreviousStatus"]; present {
		want := ""
		if raw != nil { // YAML `~` means "expect absent/empty".
			want = asString(resolved["expectPreviousStatus"])
		}
		if string(previous) != want {
			t.Errorf("%s: expectPreviousStatus: want %q, got %q", label, want, previous)
		}
	}
}

// ---------------------------------------------------------------------------
// waitUntilCompleted
// ---------------------------------------------------------------------------

func executeWaitUntilCompleted(t *testing.T, label string, store *localstore.InMemorySessionStore[customState], step map[string]any, captures map[string]any) {
	t.Helper()
	if store == nil {
		t.Fatalf("%s: agent is client-managed (no store) — waitUntilCompleted not applicable", label)
	}
	resolved := resolveTemplates(t, label, step, captures)
	snapID := asString(resolved["snapshotId"])
	if snapID == "" {
		t.Fatalf("%s: waitUntilCompleted requires snapshotId", label)
	}
	timeout := 5 * time.Second
	if tm, ok := resolved["timeoutMs"]; ok {
		timeout = time.Duration(toFloat(tm)) * time.Millisecond
	}

	terminal := map[genkitx.SnapshotStatus]bool{
		genkitx.SnapshotStatusCompleted: true,
		genkitx.SnapshotStatusFailed:    true,
		genkitx.SnapshotStatusAborted:   true,
	}

	ctx := context.Background()
	deadline := time.Now().Add(timeout)
	var snap *genkitx.SessionSnapshot[customState]
	for time.Now().Before(deadline) {
		s, err := store.GetSnapshot(ctx, snapID)
		if err != nil {
			t.Fatalf("%s: getSnapshot while polling: %v", label, err)
		}
		// An aborted row reaches its status in two writes: the abort flips it,
		// and the finalize that follows stamps the reason and the state. The
		// reason is the marker that the second write landed, so a wait that
		// stopped at the status alone would read a row still being written.
		if s != nil {
			st := normalizeStatus(s.Status)
			if terminal[st] && (st != genkitx.SnapshotStatusAborted || s.FinishReason != "") {
				snap = s
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if snap == nil {
		t.Fatalf("%s: snapshot %s did not reach a terminal status within %v", label, snapID, timeout)
	}
	if es, ok := resolved["expectSnapshot"].(map[string]any); ok {
		assertSnapshot(t, label, snap, es)
	}
}

// ---------------------------------------------------------------------------
// Snapshot assertions
// ---------------------------------------------------------------------------

func assertSnapshot(t *testing.T, label string, snap *genkitx.SessionSnapshot[customState], expect map[string]any) {
	t.Helper()
	snap.Status = normalizeStatus(snap.Status)
	actual := canon(t, snap).(map[string]any)

	if pid, ok := expect["parentId"]; ok {
		if !reflect.DeepEqual(actual["parentId"], pid) {
			t.Errorf("%s: snapshot.parentId: want %v, got %v", label, pid, actual["parentId"])
		}
	}
	if st, ok := expect["status"]; ok {
		if !reflect.DeepEqual(actual["status"], st) {
			t.Errorf("%s: snapshot.status: want %v, got %v", label, st, actual["status"])
		}
	}
	if fr, ok := expect["finishReason"]; ok {
		if !reflect.DeepEqual(actual["finishReason"], fr) {
			t.Errorf("%s: snapshot.finishReason: want %v, got %v", label, fr, actual["finishReason"])
		}
	}
	if b, _ := expect["hasSessionId"].(bool); b {
		if !hasNonEmptySessionID(actual["state"]) {
			t.Errorf("%s: expected snapshot.state.sessionId to be a non-empty string, got: %s", label, mustJSON(actual["state"]))
		}
	}
	if sc, ok := expect["stateContains"]; ok {
		if err := matchContains(actual["state"], canon(t, sc), "snapshot.state"); err != nil {
			t.Errorf("%s: %v", label, err)
		}
	}
	if want, ok := expect["messageCount"]; ok {
		got := 0
		if snap.State != nil {
			got = len(snap.State.Messages)
		}
		if canon(t, got) != canon(t, want) {
			t.Errorf("%s: snapshot.state.messages: want %v messages, got %d: %s", label, want, got, mustJSON(actual["state"]))
		}
	}
	if ec, ok := expect["errorContains"].(map[string]any); ok {
		assertErrorContains(t, label, "snapshot.error", actual["error"], ec)
	}
}

// ---------------------------------------------------------------------------
// "Contains" matchers
// ---------------------------------------------------------------------------

// matchContains asserts that actual contains all fields specified in expected.
// Objects are matched key-by-key (extra actual keys ignored); arrays are
// matched as an ordered subsequence (each expected item appears in order, not
// necessarily contiguously); scalars must be deep-equal. All values must be in
// canonical JSON form (string keys, float64 numbers).
func matchContains(actual, expected any, path string) error {
	if expected == nil {
		return nil
	}
	switch exp := expected.(type) {
	case []any:
		act, ok := actual.([]any)
		if !ok {
			return fmt.Errorf("%s: expected array, got %T", path, actual)
		}
		return matchSubsequence(act, exp, path)
	case map[string]any:
		act, ok := actual.(map[string]any)
		if !ok {
			return fmt.Errorf("%s: expected object, got %T", path, actual)
		}
		for k, v := range exp {
			if err := matchContains(act[k], v, path+"."+k); err != nil {
				return err
			}
		}
		return nil
	default:
		if !reflect.DeepEqual(actual, expected) {
			return fmt.Errorf("%s: want %v (%T), got %v (%T)", path, expected, expected, actual, actual)
		}
		return nil
	}
}

func matchSubsequence(actual, expected []any, path string) error {
	idx := 0
	for i, want := range expected {
		found := false
		for idx < len(actual) {
			if matchContains(actual[idx], want, fmt.Sprintf("%s[%d]", path, idx)) == nil {
				found = true
				idx++
				break
			}
			idx++
		}
		if !found {
			return fmt.Errorf("%s: expected item %d not found in order: %s", path, i, mustJSON(want))
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Template resolution
// ---------------------------------------------------------------------------

var (
	fullTemplateRe   = regexp.MustCompile(`^\{\{(\w+)\}\}$`)
	inlineTemplateRe = regexp.MustCompile(`\{\{(\w+)\}\}`)
)

// resolveTemplates recursively replaces `{{name}}` references with previously
// captured values. A value that is exactly `{{name}}` is replaced by the
// captured value (which may be a non-string, e.g. a captured state object);
// inline occurrences are string-substituted.
func resolveTemplates(t *testing.T, label string, v any, captures map[string]any) map[string]any {
	t.Helper()
	resolved, err := resolveValue(v, captures)
	if err != nil {
		t.Fatalf("%s: %v", label, err)
	}
	m, _ := resolved.(map[string]any)
	return m
}

func resolveValue(v any, captures map[string]any) (any, error) {
	switch x := v.(type) {
	case string:
		if m := fullTemplateRe.FindStringSubmatch(x); m != nil {
			val, ok := captures[m[1]]
			if !ok {
				return nil, fmt.Errorf("template reference {{%s}} not found in captures", m[1])
			}
			return val, nil
		}
		var missing string
		out := inlineTemplateRe.ReplaceAllStringFunc(x, func(s string) string {
			name := inlineTemplateRe.FindStringSubmatch(s)[1]
			val, ok := captures[name]
			if !ok {
				missing = name
				return s
			}
			if str, ok := val.(string); ok {
				return str
			}
			return string(mustJSON(val))
		})
		if missing != "" {
			return nil, fmt.Errorf("template reference {{%s}} not found in captures", missing)
		}
		return out, nil
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			r, err := resolveValue(val, captures)
			if err != nil {
				return nil, err
			}
			out[k] = r
		}
		return out, nil
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			r, err := resolveValue(e, captures)
			if err != nil {
				return nil, err
			}
			out[i] = r
		}
		return out, nil
	default:
		return v, nil
	}
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// canon converts any Go value (struct or yaml-decoded) into canonical JSON
// form (string-keyed maps, float64 numbers) via a JSON round-trip, so the
// expected (yaml) and actual (Go struct) sides compare apples-to-apples.
func canon(t *testing.T, v any) any {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("canon: marshal: %v", err)
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("canon: unmarshal: %v", err)
	}
	return out
}

func jsonConvert(t *testing.T, label string, src, dst any) {
	t.Helper()
	b, err := json.Marshal(src)
	if err != nil {
		t.Fatalf("%s: marshal %T: %v", label, src, err)
	}
	if err := json.Unmarshal(b, dst); err != nil {
		t.Fatalf("%s: unmarshal into %T: %v", label, dst, err)
	}
}

func mustJSON(v any) []byte {
	b, err := json.Marshal(v)
	if err != nil {
		return []byte(fmt.Sprintf("%v", v))
	}
	return b
}

func hasKey(m map[string]any, k string) bool {
	_, ok := m[k]
	return ok
}

func hasNonEmptySessionID(state any) bool {
	m, ok := state.(map[string]any)
	if !ok {
		return false
	}
	s, _ := m["sessionId"].(string)
	return s != ""
}

func normalizeStatus(s genkitx.SnapshotStatus) genkitx.SnapshotStatus {
	if s == "" {
		return genkitx.SnapshotStatusCompleted
	}
	return s
}

func asString(v any) string {
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	default:
		return fmt.Sprint(x)
	}
}

func toFloat(v any) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case int:
		return float64(x)
	case int64:
		return float64(x)
	case uint64:
		return float64(x)
	default:
		return 0
	}
}

// defineTestModel and defineTestTool register actions in one call, mirroring
// the removed registry-taking genkit.Define* helpers.
func defineTestModel(r *genkit.Genkit, name string, opts *genkit.ModelOptions, fn untypedModelFunc) *genkit.Model {
	m := genkit.NewModel(name, opts, withAnyConfig(fn))
	genkit.RegisterAction(r, m)
	return m
}

func defineTestTool[In, Out any](r *genkit.Genkit, name, description string, fn genkit.ToolFunc[In, Out], opts ...genkit.ToolOption) *genkit.Tool[In, Out] {
	t := genkit.NewTool(name, description, fn, opts...)
	genkit.RegisterAction(r, t)
	return t
}
