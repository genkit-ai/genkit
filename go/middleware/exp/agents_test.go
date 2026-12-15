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
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"
	"testing/fstest"

	"genkit.dev/genkit/v2"
	genkitx "genkit.dev/genkit/v2/exp"
	"genkit.dev/genkit/v2/exp/localstore"
	"genkit.dev/genkit/v2/status"
)

// toolModel defines a model with full tool/multiturn support backed by fn.

// untypedModelFunc is a test model function that reads its config from the
// request rather than taking it as a parameter.
type untypedModelFunc = func(context.Context, *genkit.ModelRequest, genkit.ModelStreamCallback) (*genkit.ModelResponse, error)

// withAnyConfig adapts fn to an [genkit.ModelFunc] that accepts any config.
func withAnyConfig(fn untypedModelFunc) genkit.ModelFunc[any] {
	return func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return fn(ctx, req, cb)
	}
}

func toolModel(t *testing.T, g *genkit.Genkit, name string, fn untypedModelFunc) *genkit.Model {
	t.Helper()
	return g.DefineModel(name, &genkit.ModelOptions{
		Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true, Tools: true},
	}, withAnyConfig(fn))
}

// textResp is a model response carrying a single model text message.
func textResp(req *genkit.ModelRequest, text string) *genkit.ModelResponse {
	return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage(text)}
}

// toolReqResp is a model response that issues the given tool calls.
func toolReqResp(req *genkit.ModelRequest, calls ...*genkit.ToolRequest) *genkit.ModelResponse {
	parts := make([]*genkit.Part, 0, len(calls))
	for _, c := range calls {
		parts = append(parts, genkit.NewToolRequestPart(c))
	}
	return &genkit.ModelResponse{Request: req, Message: &genkit.Message{Role: genkit.RoleModel, Content: parts}}
}

// systemText concatenates the text parts of a system message.
func systemText(m *genkit.Message) string {
	var b strings.Builder
	for _, p := range m.Content {
		if p != nil && p.IsText() {
			b.WriteString(p.Text)
			b.WriteByte('\n')
		}
	}
	return b.String()
}

// hasToolResponse reports whether any message carries a tool response.
func hasToolResponse(msgs []*genkit.Message) bool {
	for _, m := range msgs {
		for _, p := range m.Content {
			if p.IsToolResponse() {
				return true
			}
		}
	}
	return false
}

// launchMessages is a conversation in which a delegation earlier on returned
// each of taskIDs ("<agent>:<snapshotId>", under the default tool prefix). The
// background-task and continue tools accept only handles the conversation
// launched, so a test that makes its task outside the middleware seeds the
// generate call with these messages.
func launchMessages(taskIDs ...string) []*genkit.Message {
	req := &genkit.Message{Role: genkit.RoleModel}
	resp := &genkit.Message{Role: genkit.RoleTool}
	for i, id := range taskIDs {
		agent, _, _ := strings.Cut(id, ":")
		tool := makeToolName(defaultToolPrefix, agent)
		ref := fmt.Sprintf("launch-%d", i)
		req.Content = append(req.Content, genkit.NewToolRequestPart(&genkit.ToolRequest{Name: tool, Ref: ref, Input: map[string]any{"task": "earlier work"}}))
		resp.Content = append(resp.Content, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: tool, Ref: ref, Output: map[string]any{"taskId": id}}))
	}
	return []*genkit.Message{genkit.NewUserTextMessage("earlier"), req, resp}
}

// delegateOnceModel calls toolName once with the given task, then returns
// "done" after it sees any tool response.
func delegateOnceModel(t *testing.T, g *genkit.Genkit, name, toolName, task string) *genkit.Model {
	return toolModel(t, g, name, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		if hasToolResponse(req.Messages) {
			return textResp(req, "done"), nil
		}
		return toolReqResp(req, &genkit.ToolRequest{Name: toolName, Input: map[string]any{"task": task}}), nil
	})
}

// toolOutputs collects the raw outputs of every tool response for toolName.
func toolOutputs(msgs []*genkit.Message, toolName string) []any {
	var out []any
	for _, m := range msgs {
		for _, p := range m.Content {
			if p.IsToolResponse() && p.ToolResponse != nil && p.ToolResponse.Name == toolName {
				out = append(out, p.ToolResponse.Output)
			}
		}
	}
	return out
}

// decodeToolOutput re-decodes a tool response output into T, tolerating either
// the raw struct or a JSON-normalized map.
func decodeToolOutput[T any](t *testing.T, v any) T {
	t.Helper()
	var decoded T
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal tool output: %v", err)
	}
	if err := json.Unmarshal(b, &decoded); err != nil {
		t.Fatalf("unmarshal %T: %v", decoded, err)
	}
	return decoded
}

// delegationResponses collects every delegation tool response for toolName.
func delegationResponses(t *testing.T, msgs []*genkit.Message, toolName string) []delegationResult {
	t.Helper()
	var out []delegationResult
	for _, v := range toolOutputs(msgs, toolName) {
		out = append(out, decodeToolOutput[delegationResult](t, v))
	}
	return out
}

func TestAgentsValidation(t *testing.T) {
	if _, err := (&Agents{}).New(ctx); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("expected an INVALID_ARGUMENT error when no agents are configured, got %v", err)
	}
	if _, err := (&Agents{Agents: []genkitx.AgentRef{{Name: ""}}}).New(ctx); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("expected an INVALID_ARGUMENT error when an agent reference has no name, got %v", err)
	}
	if _, err := (&Agents{Agents: []genkitx.AgentRef{{Name: "ok"}}}).New(ctx); err != nil {
		t.Errorf("unexpected error for a valid config: %v", err)
	}

	// Generated tool names are validated as a set at New time, so collisions
	// surface as a config error instead of a generate-time duplicate-tool
	// rejection of the whole request.
	if _, err := (&Agents{Agents: []genkitx.AgentRef{{Name: "dup"}, {Name: "dup"}}}).New(ctx); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("expected an INVALID_ARGUMENT error for duplicate agent names, got %v", err)
	}
	// With a bare prefix, a delegation tool can land exactly on a shared
	// background-task tool's name.
	bare := ""
	collide := &Agents{
		Agents:     []genkitx.AgentRef{{Name: "check_background_tasks"}},
		ToolPrefix: &bare,
		Async:      true,
	}
	if _, err := collide.New(ctx); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("expected an INVALID_ARGUMENT error when a delegation tool collides with a background-task tool, got %v", err)
	}
}

func TestAgentsBackgroundToolNames(t *testing.T) {
	// Default and empty prefixes keep the well-known bare names; an explicit
	// non-empty prefix namespaces all three so two Async instances can coexist.
	bare := []string{"check_background_tasks", "wait_for_background_tasks", "abort_background_tasks"}
	cases := []struct {
		name   string
		prefix *string
		want   []string
	}{
		{name: "nil prefix", prefix: nil, want: bare},
		{name: "empty prefix", prefix: ptr(""), want: bare},
		{name: "custom prefix", prefix: ptr("research"), want: []string{
			"research_check_background_tasks",
			"research_wait_for_background_tasks",
			"research_abort_background_tasks",
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a := &Agents{ToolPrefix: tc.prefix}
			if got := a.backgroundToolNames().all(); !slices.Equal(got, tc.want) {
				t.Errorf("backgroundToolNames().all() = %q; want %q", got, tc.want)
			}
		})
	}
}

func ptr[T any](v T) *T { return &v }

func TestAgentsInjectsSystemPrompt(t *testing.T) {
	g := newTestGenkit(t)

	// researcher's description is auto-discovered from its action descriptor.
	genkitx.DefineAgent[any](g, "researcher",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/researcher", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "researched"), nil
		}))},
		genkitx.WithDescription("Searches the web and summarizes findings."),
	)

	var captured []*genkit.Message
	orch := toolModel(t, g, "test/orch", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		captured = req.Messages
		return textResp(req, "ok"), nil
	})

	mw := &Agents{Agents: []genkitx.AgentRef{
		{Name: "researcher"},                            // discovered description
		{Name: "coder", Description: "Writes Go code."}, // explicit override (agent need not exist for the listing)
	}}
	if _, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("hi"), genkit.WithUse(mw)); err != nil {
		t.Fatal(err)
	}

	if got := discoverDescription(g, "/agent/researcher"); got != "Searches the web and summarizes findings." {
		t.Errorf("discoverDescription(/agent/researcher) = %q, want %q", got, "Searches the web and summarizes findings.")
	}
	g.DefinePrompt[any]("promptOnlyAgent", genkit.WithDescription("From backing prompt."), genkit.WithPrompt("hi"))
	genkitx.DefinePromptAgent[any](g, "promptOnlyAgent")
	if got := discoverDescription(g, "/agent/promptOnlyAgent"); got != "From backing prompt." {
		t.Errorf("discoverDescription(/agent/promptOnlyAgent) = %q, want %q", got, "From backing prompt.")
	}

	sys := findSystem(captured)
	if sys == nil {
		t.Fatalf("expected a system message; got %v", captured)
	}
	text := systemText(sys)
	for _, want := range []string{
		"delegate_to_researcher: Searches the web and summarizes findings.",
		"delegate_to_coder: Writes Go code.",
		"<sub-agents>",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("system prompt missing %q; got:\n%s", want, text)
		}
	}
}

func TestAgentsDelegationRunsSubAgent(t *testing.T) {
	g := newTestGenkit(t)

	genkitx.DefineAgent[any](g, "researcher",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/researcher", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			// A reply split across text parts (as Gemini sends them) reads
			// back as its Message.Text, not with separators between parts.
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelMessage(
				genkit.NewTextPart("research"), genkit.NewTextPart(" complete"),
			)}, nil
		}))},
	)

	orch := delegateOnceModel(t, g, "test/orch", "delegate_to_researcher", "look into X")
	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "researcher"}}}

	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("research X"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}

	got := delegationResponses(t, resp.History(), "delegate_to_researcher")
	if len(got) != 1 {
		t.Fatalf("expected 1 delegation response, got %d", len(got))
	}
	if got[0].Response != "research complete" {
		t.Errorf("delegation response = %q, want %q", got[0].Response, "research complete")
	}
}

func TestAgentsUnknownAgentReportsError(t *testing.T) {
	g := newTestGenkit(t)

	orch := delegateOnceModel(t, g, "test/orch", "delegate_to_ghost", "do it")
	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "ghost"}}} // never defined

	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("go"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}
	// The refusal names the agent and says it is not registered, which is the
	// deployment mistake it actually is: the name was configured on this
	// middleware, so an empty lookup means nothing defined it in this process.
	got := delegationResponses(t, resp.History(), "delegate_to_ghost")
	if len(got) != 1 ||
		!strings.Contains(got[0].Response, `"ghost"`) ||
		!strings.Contains(got[0].Response, "not registered") {
		t.Fatalf("expected a refusal naming the unregistered agent, got %+v", got)
	}
}

func TestAgentsToolPrefix(t *testing.T) {
	bare := ""
	custom := "ask"
	cases := []struct {
		name   string
		prefix *string
		want   string
	}{
		{"default", nil, "delegate_to_researcher"},
		{"custom", &custom, "ask_researcher"},
		{"bare", &bare, "researcher"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := newTestGenkit(t)
			genkitx.DefineAgent[any](g, "researcher",
				genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/sub-"+tc.name, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
					return textResp(req, "ok"), nil
				}))},
			)
			orch := delegateOnceModel(t, g, "test/orch-"+tc.name, tc.want, "task")
			mw := &Agents{Agents: []genkitx.AgentRef{{Name: "researcher"}}, ToolPrefix: tc.prefix}

			resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("go"), genkit.WithUse(mw))
			if err != nil {
				t.Fatal(err)
			}
			if got := delegationResponses(t, resp.History(), tc.want); len(got) != 1 {
				t.Fatalf("expected delegation via tool %q, got %d responses", tc.want, len(got))
			}
		})
	}
}

func TestAgentsMaxDelegations(t *testing.T) {
	g := newTestGenkit(t)

	genkitx.DefineAgent[any](g, "researcher",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/researcher", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "did work"), nil
		}))},
	)

	// Issue two delegations in a single turn; with MaxDelegations=1 exactly one
	// must be refused.
	orch := toolModel(t, g, "test/orch", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		if hasToolResponse(req.Messages) {
			return textResp(req, "done"), nil
		}
		return toolReqResp(req,
			&genkit.ToolRequest{Name: "delegate_to_researcher", Input: map[string]any{"task": "a"}},
			&genkit.ToolRequest{Name: "delegate_to_researcher", Input: map[string]any{"task": "b"}},
		), nil
	})

	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "researcher"}}, MaxDelegations: 1}
	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("go"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}

	got := delegationResponses(t, resp.History(), "delegate_to_researcher")
	if len(got) != 2 {
		t.Fatalf("expected 2 delegation responses, got %d", len(got))
	}
	var real, limited int
	for _, r := range got {
		switch {
		case r.Response == "did work":
			real++
		case strings.Contains(r.Response, "Delegation limit reached"):
			limited++
		default:
			t.Errorf("unexpected delegation response: %q", r.Response)
		}
	}
	if real != 1 || limited != 1 {
		t.Errorf("got real=%d limited=%d, want 1 and 1", real, limited)
	}
}

func TestAgentsForwardsHistory(t *testing.T) {
	g := newTestGenkit(t)

	// The sub-agent records the messages its model receives.
	var subMessages []*genkit.Message
	genkitx.DefineAgent[any](g, "researcher",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/researcher", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			subMessages = req.Messages
			return textResp(req, "noted"), nil
		}))},
	)

	orch := delegateOnceModel(t, g, "test/orch", "delegate_to_researcher", "summarize the discussion")
	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "researcher"}}, HistoryLength: 4}

	_, err := g.Generate(ctx, genkit.WithModel(orch),
		genkit.WithMessages(
			genkit.NewUserTextMessage("the secret code is platypus"),
			genkit.NewModelTextMessage("understood"),
		),
		genkit.WithPrompt("now delegate"),
		genkit.WithUse(mw),
	)
	if err != nil {
		t.Fatal(err)
	}

	var joined strings.Builder
	for _, m := range subMessages {
		joined.WriteString(m.Text())
		joined.WriteByte('\n')
	}
	if !strings.Contains(joined.String(), "platypus") {
		t.Errorf("sub-agent did not receive forwarded history; saw:\n%s", joined.String())
	}
}

func TestAgentsSubAgentFailureReported(t *testing.T) {
	g := newTestGenkit(t)

	// A custom sub-agent whose turn fails.
	genkitx.DefineCustomAgent[any](g, "researcher",
		func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				return nil, errors.New("kaboom")
			})
			if err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{}, nil
		},
	)

	orch := delegateOnceModel(t, g, "test/orch", "delegate_to_researcher", "go")
	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "researcher"}}}

	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("go"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}
	got := delegationResponses(t, resp.History(), "delegate_to_researcher")
	if len(got) != 1 || !strings.Contains(got[0].Response, "Error calling agent") {
		t.Fatalf("expected an error delegation response, got %+v", got)
	}
}

func TestAgentsSyncDelegationCarriesTaskHandle(t *testing.T) {
	// A synchronous delegation to a server-managed sub-agent settles with the
	// run's last committed snapshot on the output, and the result stamps it as
	// the same "<agent>:<snapshotId>" handle background delegations mint, plus
	// the outcome. The handle is what lets the orchestrator address the run
	// after the fact (check it, resume it) instead of only reading its text.
	g := newTestGenkit(t)

	genkitx.DefineAgent[any](g, "keeper",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/keeper", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "kept"), nil
		}))},
		genkitx.WithSessionStore[any](localstore.NewInMemorySessionStore[any]()),
	)

	orch := delegateOnceModel(t, g, "test/orch", "delegate_to_keeper", "keep X")
	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "keeper"}}}

	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("go"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}
	got := delegationResponses(t, resp.History(), "delegate_to_keeper")
	if len(got) != 1 {
		t.Fatalf("expected 1 delegation response, got %d", len(got))
	}
	if got[0].Response != "kept" {
		t.Errorf("Response = %q, want %q", got[0].Response, "kept")
	}
	if !strings.HasPrefix(got[0].TaskID, "keeper:") || len(got[0].TaskID) <= len("keeper:") {
		t.Errorf("TaskID = %q, want \"keeper:<snapshotId>\"", got[0].TaskID)
	}
	if got[0].Status != string(genkitx.SnapshotStatusCompleted) {
		t.Errorf("Status = %q, want %q", got[0].Status, genkitx.SnapshotStatusCompleted)
	}
}

func TestAgentsSyncFailureCarriesTaskHandle(t *testing.T) {
	// A server-managed sub-agent that fails still committed what it could, and
	// the failed run's last snapshot is its resume point. The failure result
	// carries that handle and the "failed" outcome next to the explanatory
	// text, so the orchestrator holds something actionable, not only prose.
	g := newTestGenkit(t)

	genkitx.DefineAgent[any](g, "flaky",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/flaky", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return nil, errors.New("model melted")
		}))},
		genkitx.WithSessionStore[any](localstore.NewInMemorySessionStore[any]()),
	)

	orch := delegateOnceModel(t, g, "test/orch", "delegate_to_flaky", "try X")
	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "flaky"}}}

	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("go"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}
	got := delegationResponses(t, resp.History(), "delegate_to_flaky")
	if len(got) != 1 {
		t.Fatalf("expected 1 delegation response, got %d", len(got))
	}
	if !strings.Contains(got[0].Response, "model melted") {
		t.Errorf("Response = %q, want the failure text", got[0].Response)
	}
	if !strings.HasPrefix(got[0].TaskID, "flaky:") || len(got[0].TaskID) <= len("flaky:") {
		t.Errorf("TaskID = %q, want \"flaky:<snapshotId>\"", got[0].TaskID)
	}
	if got[0].Status != string(genkitx.SnapshotStatusFailed) {
		t.Errorf("Status = %q, want %q", got[0].Status, genkitx.SnapshotStatusFailed)
	}
}

// TestLaunchedHere pins which task handles count as this conversation's: one
// this generate call minted, or one a delegation or continue tool's result in
// the history carries, in either form the result takes there. The same handle
// carried by any other tool's response (a sub-agent's text relayed back, a
// retrieved document) is not one.
func TestLaunchedHere(t *testing.T) {
	const id = "researcher:snap-1"
	launchTools := map[string]bool{"delegate_to_researcher": true, "continue_task": true}
	toolMsg := func(name string, output any) []*genkit.Message {
		return []*genkit.Message{{Role: genkit.RoleTool, Content: []*genkit.Part{
			genkit.NewToolResponsePart(&genkit.ToolResponse{Name: name, Output: output}),
		}}}
	}
	tests := []struct {
		name         string
		launched     map[string]struct{}
		conversation []*genkit.Message
		want         bool
	}{
		{"minted in this call", map[string]struct{}{id: {}}, nil, true},
		{"delegation result from history", nil, toolMsg("delegate_to_researcher", map[string]any{"taskId": id}), true},
		{"delegation result in process", nil, toolMsg("delegate_to_researcher", delegationResult{TaskID: id}), true},
		{"continue result", nil, toolMsg("continue_task", &delegationResult{TaskID: id}), true},
		{"another tool's response", nil, toolMsg("search_web", map[string]any{"taskId": id}), false},
		{"another handle", nil, toolMsg("delegate_to_researcher", map[string]any{"taskId": "researcher:snap-2"}), false},
		{"nothing", nil, nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// What the generate hook does with each request.
			st := &agentsState{launched: map[string]struct{}{}, launchTools: launchTools}
			maps.Copy(st.launched, tt.launched)
			for _, seen := range launchedTaskIDs(tt.conversation, launchTools) {
				st.launched[seen] = struct{}{}
			}
			if got := launchedHere(st, id); got != tt.want {
				t.Errorf("launchedHere = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAgentsClientManagedDelegationNotContinuable(t *testing.T) {
	// A client-managed sub-agent persists nothing, so its settled result
	// carries no task handle, and the continue tool refuses a handle naming it:
	// only server-managed sub-agents leave resume points behind.
	g := newTestGenkit(t)

	genkitx.DefineAgent[any](g, "ephemeral",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/ephemeral", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "done here"), nil
		}))},
	)

	// The history carries a handle naming the agent, as a delegation from a
	// time it kept a store would have left (the continue tool accepts only
	// handles the conversation launched), so the continue reaches the
	// client-managed refusal. That seeded launch is the first delegation
	// response the model sees; its own delegation is the second.
	orch := toolModel(t, g, "test/orch", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		delegations := toolOutputs(req.Messages, "delegate_to_ephemeral")
		resumes := toolOutputs(req.Messages, "continue_task")
		switch {
		case len(delegations) < 2:
			return toolReqResp(req, &genkit.ToolRequest{Name: "delegate_to_ephemeral", Input: map[string]any{"task": "do X"}}), nil
		case len(resumes) == 0:
			return toolReqResp(req, &genkit.ToolRequest{Name: "continue_task",
				Input: map[string]any{"taskId": "ephemeral:whatever"}}), nil
		default:
			return textResp(req, "done"), nil
		}
	})
	// A server-managed sibling keeps the continue tool registered, so the
	// refusal (and not a missing tool) is what answers the model.
	genkitx.DefineAgent[any](g, "keeper",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/keeper", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "kept"), nil
		}))},
		genkitx.WithSessionStore[any](localstore.NewInMemorySessionStore[any]()),
	)
	mw := &Agents{Agents: []genkitx.AgentRef{{Name: "ephemeral"}, {Name: "keeper"}}}

	resp, err := g.Generate(ctx, genkit.WithModel(orch),
		genkit.WithMessages(launchMessages("ephemeral:whatever")...), genkit.WithPrompt("go"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}
	got := delegationResponses(t, resp.History(), "delegate_to_ephemeral")
	if len(got) != 2 {
		t.Fatalf("expected the seeded and 1 new delegation response, got %d", len(got))
	}
	if got[1].TaskID != "" || got[1].Status != "" {
		t.Errorf("client-managed result carries a handle: taskId=%q status=%q", got[1].TaskID, got[1].Status)
	}
	resumes := delegationResponses(t, resp.History(), "continue_task")
	if len(resumes) != 1 || !strings.Contains(resumes[0].Response, "cannot be continued") {
		t.Fatalf("expected the client-managed continue refusal, got %+v", resumes)
	}
}

func TestAgentsTwoClientManagedInstancesCoexist(t *testing.T) {
	// The shared resume tool is registered only when a configured sub-agent
	// can leave a handle behind, so two default-configured instances whose
	// sub-agents are all client-managed register no shared names, coexist on
	// one generate call, and omit the resume guidance from the prompt.
	g := newTestGenkit(t)
	for _, name := range []string{"alpha", "beta"} {
		genkitx.DefineAgent[any](g, name,
			genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/"+name, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				return textResp(req, "ok"), nil
			}))},
		)
	}

	var capturedSystem string
	orch := toolModel(t, g, "test/orch-two", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		if sys := findSystem(req.Messages); sys != nil {
			capturedSystem = sys.Text()
		}
		if len(toolOutputs(req.Messages, "delegate_to_alpha")) == 0 {
			return toolReqResp(req, &genkit.ToolRequest{Name: "delegate_to_alpha", Input: map[string]any{"task": "go"}}), nil
		}
		return textResp(req, "done"), nil
	})

	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("go"),
		genkit.WithUse(
			&Agents{Agents: []genkitx.AgentRef{{Name: "alpha"}}},
			&Agents{Agents: []genkitx.AgentRef{{Name: "beta"}}},
		))
	if err != nil {
		t.Fatalf("two client-managed instances on one call: %v", err)
	}
	got := delegationResponses(t, resp.History(), "delegate_to_alpha")
	if len(got) != 1 || got[0].Response != "ok" {
		t.Fatalf("delegation through the first instance failed: %+v", got)
	}
	if strings.Contains(capturedSystem, continueTaskToolName) {
		t.Errorf("system prompt advertises the unregistered resume tool: %q", capturedSystem)
	}
}

// TestAgentsArtifactStrategies verifies that, run inside an orchestrator agent
// (so a session exists), sub-agent artifacts are merged into the parent session
// under both strategies and that inline includes content while session does not.
func TestAgentsArtifactStrategies(t *testing.T) {
	for _, strategy := range []ArtifactStrategy{ArtifactStrategyInline, ArtifactStrategySession} {
		t.Run(string(strategy), func(t *testing.T) {
			g := newTestGenkit(t)

			// A custom sub-agent that produces an artifact.
			genkitx.DefineCustomAgent[any](g, "writer",
				func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
					err := sess.Run(ctx, func(ctx context.Context, input *genkitx.AgentInput) (*genkitx.TurnResult, error) {
						resp.SendArtifact(&genkitx.Artifact{
							Name:  "report.md",
							Parts: []*genkit.Part{genkit.NewTextPart("the report body")},
						})
						sess.AddMessages(genkit.NewModelTextMessage("wrote the report"))
						return &genkitx.TurnResult{FinishReason: genkitx.AgentFinishReasonStop}, nil
					})
					if err != nil {
						return nil, err
					}
					return &genkitx.AgentResult{
						Message:   genkit.NewModelTextMessage("wrote the report"),
						Artifacts: sess.Artifacts(),
					}, nil
				},
			)

			delegating := delegateOnceModel(t, g, "test/orch-model-"+string(strategy), "delegate_to_writer", "write a report")

			// The orchestrator is itself an agent, so the delegation runs within
			// a session that artifacts can merge into. Capture the inner generate
			// history to inspect the delegation tool response.
			var innerHistory []*genkit.Message
			orchestrator := genkitx.DefineCustomAgent[any](g, "orchestrator",
				func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
					var last *genkit.Message
					err := sess.Run(ctx, func(ctx context.Context, input *genkitx.AgentInput) (*genkitx.TurnResult, error) {
						r, err := g.Generate(ctx, genkit.WithModel(delegating),
							genkit.WithMessages(input.Message),
							genkit.WithUse(&Agents{
								Agents:           []genkitx.AgentRef{{Name: "writer"}},
								ArtifactStrategy: strategy,
							}),
						)
						if err != nil {
							return nil, err
						}
						innerHistory = r.History()
						last = r.Message
						return &genkitx.TurnResult{FinishReason: genkitx.AgentFinishReasonStop}, nil
					})
					if err != nil {
						return nil, err
					}
					return &genkitx.AgentResult{Message: last, Artifacts: sess.Artifacts()}, nil
				},
			)

			out, err := orchestrator.RunText(ctx, "please produce a report")
			if err != nil {
				t.Fatal(err)
			}

			// The sub-agent artifact is merged into the parent session, namespaced.
			if !hasArtifactNamed(out.Artifacts, "writer_1/report.md") {
				t.Errorf("expected merged artifact %q in parent session; got %v", "writer_1/report.md", artifactNames(out.Artifacts))
			}

			// Inline carries content in the tool result; session does not.
			got := delegationResponses(t, innerHistory, "delegate_to_writer")
			if len(got) != 1 || len(got[0].Artifacts) != 1 {
				t.Fatalf("expected 1 delegation response with 1 artifact, got %+v", got)
			}
			content := got[0].Artifacts[0].Content
			if strategy == ArtifactStrategyInline && !strings.Contains(content, "the report body") {
				t.Errorf("inline strategy should include artifact content, got %q", content)
			}
			if strategy == ArtifactStrategySession && content != "" {
				t.Errorf("session strategy should omit artifact content, got %q", content)
			}
		})
	}
}

func TestAgentRefCapturesNameAndDescription(t *testing.T) {
	g := newTestGenkit(t)
	a := genkitx.DefineAgent[any](g, "writer",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/writer", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "x"), nil
		}))},
		genkitx.WithDescription("Writes things."),
	)

	ref := a.Ref()
	if ref.Name != "writer" {
		t.Errorf("Name = %q, want %q", ref.Name, "writer")
	}
	if ref.Description != "Writes things." {
		t.Errorf("Description = %q, want %q", ref.Description, "Writes things.")
	}
}

func TestAgentsDelegatesViaRef(t *testing.T) {
	g := newTestGenkit(t)
	researcher := genkitx.DefineAgent[any](g, "researcher",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/researcher", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "ref result"), nil
		}))},
	)

	orch := delegateOnceModel(t, g, "test/orch", "delegate_to_researcher", "go")
	mw := &Agents{Agents: []genkitx.AgentRef{researcher.Ref()}}

	resp, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("research"), genkit.WithUse(mw))
	if err != nil {
		t.Fatal(err)
	}
	got := delegationResponses(t, resp.History(), "delegate_to_researcher")
	if len(got) != 1 || got[0].Response != "ref result" {
		t.Fatalf("delegation via Ref failed: %+v", got)
	}
}

func TestAgentsRefDescriptionTakesPrecedence(t *testing.T) {
	g := newTestGenkit(t)
	a := genkitx.DefineAgent[any](g, "writer",
		genkitx.InlinePrompt{genkit.WithModel(toolModel(t, g, "test/writer", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return textResp(req, "x"), nil
		}))},
		genkitx.WithDescription("Original description."),
	)

	ref := a.Ref()
	ref.Description = "Overridden in config." // user override on top of the instance

	var captured []*genkit.Message
	orch := toolModel(t, g, "test/orch", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		captured = req.Messages
		return textResp(req, "ok"), nil
	})

	if _, err := g.Generate(ctx, genkit.WithModel(orch), genkit.WithPrompt("hi"), genkit.WithUse(&Agents{Agents: []genkitx.AgentRef{ref}})); err != nil {
		t.Fatal(err)
	}
	text := systemText(findSystem(captured))
	if !strings.Contains(text, "Overridden in config.") {
		t.Errorf("system prompt missing the override; got:\n%s", text)
	}
	if strings.Contains(text, "Original description.") {
		t.Errorf("override should replace the instance description; got:\n%s", text)
	}
}

// TestAgentsConfigSerialization guards the JSON-dispatch path used by the Dev
// UI: schema inference must not panic, and the config must round-trip.
func TestAgentsConfigSerialization(t *testing.T) {
	_ = genkit.NewMiddlewareDesc(&Agents{}, genkit.WithDescription("agents")) // must not panic on schema inference

	prefix := "ask"
	cfg := &Agents{
		Agents:           []genkitx.AgentRef{{Name: "researcher"}, {Name: "coder", Description: "Writes Go."}},
		ToolPrefix:       &prefix,
		MaxDelegations:   3,
		HistoryLength:    2,
		ArtifactStrategy: ArtifactStrategySession,
		Async:            true,
	}
	b, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	var got Agents
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Agents) != 2 || got.Agents[0].Name != "researcher" || got.Agents[1].Description != "Writes Go." {
		t.Errorf("agents lost in round trip: %+v", got.Agents)
	}
	if got.ToolPrefix == nil || *got.ToolPrefix != "ask" {
		t.Errorf("toolPrefix lost in round trip: %v", got.ToolPrefix)
	}
	if got.ArtifactStrategy != ArtifactStrategySession {
		t.Errorf("artifactStrategy lost in round trip: %q", got.ArtifactStrategy)
	}
	if !got.Async {
		t.Error("async lost in round trip")
	}
}

// statemessages returns the conversation messages from a client-managed agent
// output's state.
func statemessages(out *genkitx.AgentOutput[any]) []*genkit.Message {
	if out == nil || out.State == nil {
		return nil
	}
	return out.State.Messages
}

func hasArtifactNamed(arts []*genkitx.Artifact, name string) bool {
	for _, a := range arts {
		if a != nil && a.Name == name {
			return true
		}
	}
	return false
}

func artifactNames(arts []*genkitx.Artifact) []string {
	names := make([]string, 0, len(arts))
	for _, a := range arts {
		if a != nil {
			names = append(names, a.Name)
		}
	}
	return names
}

func TestDiscoverDescription_PromptFile(t *testing.T) {
	// A prompt agent named "triage" finds support/triage.prompt by its file name,
	// so the roster must find its description the same way.
	g := genkit.MustInit(context.Background(), genkit.WithPromptFS(fstest.MapFS{
		"prompts/support/triage.prompt": &fstest.MapFile{Data: []byte("---\ndescription: Routes support requests.\n---\nHi")},
	}))

	for _, name := range []string{"support/triage", "triage"} {
		if got, want := discoverDescription(g, name), "Routes support requests."; got != want {
			t.Errorf("discoverDescription(%q) = %q, want %q", name, got, want)
		}
	}
}
