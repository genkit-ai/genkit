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

package genkitx_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	actionx "github.com/genkit-ai/genkit-go/v2/action/exp"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/exp/localstore"
	genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
	"github.com/genkit-ai/genkit-go/v2/status"
)

func TestLookupAgent(t *testing.T) {
	t.Run("resolves and runs a defined agent", func(t *testing.T) {
		g := genkit.MustInit(context.Background(), genkit.WithExperimental())
		genkitx.DefineCustomAgent(g, "echo",
			func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
				if err := sess.Run(ctx, func(ctx context.Context, input *genkitx.AgentInput) (*genkitx.TurnResult, error) {
					sess.AddMessages(genkit.NewModelTextMessage("echo: " + input.Message.Text()))
					return nil, nil
				}); err != nil {
					return nil, err
				}
				return sess.Result(), nil
			})

		h := genkitx.LookupAgent(g, "echo")
		if got := h.Name(); got != "echo" {
			t.Errorf("Name() = %q, want %q", got, "echo")
		}
		out, err := h.Run(context.Background(), &genkitx.AgentInput{Message: genkit.NewUserTextMessage("hi")})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if got, want := out.Message.Text(), "echo: hi"; got != want {
			t.Errorf("Message.Text() = %q, want %q", got, want)
		}
	})

	t.Run("unknown agent is nil", func(t *testing.T) {
		g := genkit.MustInit(context.Background(), genkit.WithExperimental())
		if h := genkitx.LookupAgent(g, "ghost"); h != nil {
			t.Fatalf("genkitx.LookupAgent(unregistered) = %+v, want nil", h)
		}
	})

	t.Run("does not require the experimental gate", func(t *testing.T) {
		// LookupAgent only reads the registry, so unlike the constructors it
		// must not panic without genkit.WithExperimental; with no agents
		// registered it simply reports nil.
		g := genkit.MustInit(context.Background())
		if h := genkitx.LookupAgent(g, "anything"); h != nil {
			t.Fatalf("genkitx.LookupAgent(unregistered) = %+v, want nil", h)
		}
	})
}

// An agent built without a registry and registered later reaches the Genkit
// instance through its context, as one from DefineCustomAgent does.
func TestRegisterActionSeedsAgentContext(t *testing.T) {
	g := genkit.MustInit(context.Background())
	var seeded bool
	a := genkitx.NewCustomAgent("seeded",
		func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
			seeded = genkit.FromContext(ctx) != nil
			return sess.Result(), nil
		})
	genkit.RegisterAction(g, a)
	if _, err := a.RunText(context.Background(), "hi"); err != nil {
		t.Fatalf("RunText: %v", err)
	}
	if !seeded {
		t.Error("genkit.FromContext() = nil in the agent, want the instance it is registered with")
	}
}

// serveAgents mounts agents under /agents and returns the test server's base URL.
func serveAgents[S any](t *testing.T, agents ...*genkitx.Agent[S]) string {
	t.Helper()
	mux := http.NewServeMux()
	for _, a := range agents {
		for _, rt := range genkithttpx.AgentRoutes("/agents/"+a.Name(), a) {
			mux.Handle(rt.Pattern(), rt.Handler)
		}
	}
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv.URL
}

// countingEcho answers each turn with the input text and the number of
// messages the session held when the turn began, so a test can tell whether a
// turn saw the conversation before it.
func countingEcho(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
	if err := sess.Run(ctx, func(ctx context.Context, input *genkitx.AgentInput) (*genkitx.TurnResult, error) {
		n := len(sess.Messages())
		sess.AddMessages(genkit.NewModelTextMessage(fmt.Sprintf("%s after %d", input.Message.Text(), n)))
		return nil, nil
	}); err != nil {
		return nil, err
	}
	return sess.Result(), nil
}

func TestDefineRemoteAgent(t *testing.T) {
	// The redaction case depends on the environment: dev shows full text.
	t.Setenv("GENKIT_ENV", "prod")
	ctx := context.Background()

	server := genkit.MustInit(ctx, genkit.WithExperimental())
	echoAgent := genkitx.DefineCustomAgent(server, "echo", countingEcho,
		genkitx.WithSessionStore[any](localstore.NewInMemorySessionStore[any]()))
	brokenAgent := genkitx.DefineCustomAgent(server, "broken",
		func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				return nil, errors.New("dial 10.0.0.7:5432: password rejected")
			})
			return nil, err
		},
		genkitx.WithSessionStore[any](localstore.NewInMemorySessionStore[any]()))
	base := serveAgents(t, echoAgent, brokenAgent)

	client := genkit.MustInit(ctx, genkit.WithExperimental())
	meta := &genkitx.AgentMetadata{StateManagement: genkitx.AgentStateManagementServer, Abortable: true}
	genkitx.DefineRemoteAgent(client, "echo", base+"/agents/echo",
		genkitx.WithAgentMetadata(meta), genkitx.WithDescription[any]("Echoes with a count."))
	genkitx.DefineRemoteAgent(client, "broken", base+"/agents/broken", genkitx.WithAgentMetadata(meta))

	echo := genkitx.LookupAgent(client, "echo")
	if echo == nil {
		t.Fatal("LookupAgent did not find the remote agent")
	}

	t.Run("resolves by name with what was declared", func(t *testing.T) {
		if got := echo.Ref(); got.Description != "Echoes with a count." {
			t.Errorf("Ref() = %+v, want the declared description", got)
		}
		if m := echo.Metadata(); m == nil || m.StateManagement != genkitx.AgentStateManagementServer || !m.Abortable {
			t.Errorf("Metadata() = %+v, want the declared metadata", m)
		}
	})

	t.Run("runs turns and resumes the session", func(t *testing.T) {
		first, err := echo.RunText(ctx, "hi")
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		if got := first.Message.Text(); got != "hi after 1" || first.SnapshotID == "" {
			t.Fatalf("first turn = %q (snapshot %q), want \"hi after 1\" with a snapshot", got, first.SnapshotID)
		}
		second, err := echo.RunText(ctx, "again", genkitx.WithSessionID[json.RawMessage](first.SessionID))
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		if got := second.Message.Text(); got != "again after 3" {
			t.Errorf("second turn = %q, want \"again after 3\": the session did not carry over", got)
		}
		snap, err := echo.GetSnapshot(ctx, second.SnapshotID)
		if err != nil {
			t.Fatalf("GetSnapshot: %v", err)
		}
		if snap.Status != genkitx.SnapshotStatusCompleted || len(snap.State.Messages) != 4 {
			t.Errorf("snapshot = %s with %d messages, want completed with 4", snap.Status, len(snap.State.Messages))
		}
	})

	t.Run("carries the session across the inputs of one invocation", func(t *testing.T) {
		// The registered agent action, as the Dev UI drives it: two inputs
		// on one connection, each its own request to the server.
		act := genkit.LookupAction(client, action.KeyFromName(action.TypeAgent, "echo")).(actionx.AnyBidiAction)
		conn, err := act.ConnectJSON(ctx, nil)
		if err != nil {
			t.Fatalf("ConnectJSON: %v", err)
		}
		drained := make(chan struct{})
		go func() {
			defer close(drained)
			for range conn.Receive() {
			}
		}()
		for _, text := range []string{"one", "two"} {
			in, _ := json.Marshal(&genkitx.AgentInput{Message: genkit.NewUserTextMessage(text)})
			if err := conn.Send(in); err != nil {
				t.Fatalf("Send(%q): %v", text, err)
			}
		}
		conn.Close()
		<-drained
		raw, err := conn.Output()
		if err != nil {
			t.Fatalf("Output: %v", err)
		}
		var out genkitx.AgentOutput[json.RawMessage]
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatal(err)
		}
		if got := out.Message.Text(); got != "two after 3" {
			t.Errorf("last turn = %q, want \"two after 3\": the second input did not see the first", got)
		}
	})

	t.Run("follows a detached run to its end", func(t *testing.T) {
		task, err := echo.RunDetached(ctx, &genkitx.AgentInput{Message: genkit.NewUserTextMessage("later")})
		if err != nil {
			t.Fatalf("RunDetached: %v", err)
		}
		snap, err := task.Wait(ctx)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if snap.Status != genkitx.SnapshotStatusCompleted {
			t.Errorf("settled status = %s, want completed", snap.Status)
		}
	})

	t.Run("keeps the status of a server error", func(t *testing.T) {
		_, err := echo.GetSnapshot(ctx, "no-such-snapshot")
		if s, _ := status.Classified(err); s != status.NotFound {
			t.Errorf("GetSnapshot(missing) error = %v, want NOT_FOUND", err)
		}
	})

	t.Run("hides internal error text from a remote caller", func(t *testing.T) {
		out, err := genkitx.LookupAgent(client, "broken").RunText(ctx, "go")
		if err != nil {
			t.Fatalf("RunText: %v", err)
		}
		if out.FinishReason != genkitx.AgentFinishReasonFailed || out.Error == nil {
			t.Fatalf("output = %+v, want a failed output with an error", out)
		}
		if strings.Contains(out.Error.Message, "10.0.0.7") {
			t.Errorf("remote output error = %q, leaks the internal text", out.Error.Message)
		}
		snap, err := genkitx.LookupAgent(client, "broken").GetSnapshot(ctx, out.SnapshotID)
		if err != nil {
			t.Fatalf("GetSnapshot: %v", err)
		}
		if snap.Error == nil || strings.Contains(snap.Error.Message, "10.0.0.7") {
			t.Errorf("remote snapshot error = %+v, want it present and redacted", snap.Error)
		}
		// The redaction is the wire's: a caller in the server's process
		// keeps the full text.
		local, err := genkitx.LookupAgent(server, "broken").RunText(ctx, "go")
		if err != nil {
			t.Fatalf("local RunText: %v", err)
		}
		if local.Error == nil || !strings.Contains(local.Error.Message, "10.0.0.7") {
			t.Errorf("in-process output error = %+v, want the full text", local.Error)
		}
	})
}

func TestReflectionServerV2_PromptAgentRejectsEmptyStreamInput(t *testing.T) {
	connCh := make(chan *websocket.Conn, 1)
	doneCh := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		connCh <- c
		<-doneCh
		_ = c.CloseNow()
	}))
	defer func() {
		close(doneCh)
		srv.Close()
	}()

	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")
	t.Setenv("GENKIT_REFLECTION_ENABLED", "true")
	t.Setenv("GENKIT_REFLECTION_V2_SERVER", wsURL)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	g := genkit.MustInit(ctx, genkit.WithExperimental())
	defer g.Close()

	var modelCalls atomic.Int64
	genkit.DefineModel(g, "test/agent-empty-guard", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			modelCalls.Add(1)
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("unexpected")}, nil
		},
	)
	genkitx.DefineAgent[any](g, "promptAgent", genkitx.InlinePrompt{genkit.WithModelName("test/agent-empty-guard")})

	var conn *websocket.Conn
	select {
	case conn = <-connCh:
	case <-ctx.Done():
		t.Fatal("timed out waiting for reflection v2 connection")
	}

	// Acknowledge the register request from the runtime.
	var regReq map[string]any
	if err := wsjson.Read(ctx, conn, &regReq); err != nil {
		t.Fatalf("read register: %v", err)
	}
	if err := wsjson.Write(ctx, conn, map[string]any{
		"jsonrpc": "2.0",
		"result":  map[string]any{"reflectionApiSpecVersion": 2},
		"id":      regReq["id"],
	}); err != nil {
		t.Fatalf("write register ack: %v", err)
	}

	for _, msg := range []map[string]any{
		{
			"jsonrpc": "2.0",
			"method":  "runAction",
			"params": map[string]any{
				"key":         "/agent/promptAgent",
				"streamInput": true,
			},
			"id": "agent-empty-1",
		},
		{
			"jsonrpc": "2.0",
			"method":  "sendInputStreamChunk",
			"params":  map[string]any{"requestId": "agent-empty-1", "chunk": map[string]any{}},
		},
		{
			"jsonrpc": "2.0",
			"method":  "endInputStream",
			"params":  map[string]any{"requestId": "agent-empty-1"},
		},
	} {
		if err := wsjson.Write(ctx, conn, msg); err != nil {
			t.Fatalf("write %v: %v", msg["method"], err)
		}
	}

	for {
		var msg map[string]any
		if err := wsjson.Read(ctx, conn, &msg); err != nil {
			t.Fatalf("read response: %v", err)
		}
		if msg["method"] == "runActionState" {
			continue
		}
		if errObj, ok := msg["error"].(map[string]any); ok {
			t.Fatalf("expected failed agent output, got error: %v", errObj)
		}
		result, ok := msg["result"].(map[string]any)
		if !ok {
			t.Fatalf("expected result object, got %v", msg)
		}
		output, ok := result["result"].(map[string]any)
		if !ok {
			t.Fatalf("expected agent output object, got %v", result["result"])
		}
		if output["finishReason"] != "failed" {
			t.Errorf("finishReason = %v, want failed", output["finishReason"])
		}
		errObj, ok := output["error"].(map[string]any)
		if !ok {
			t.Fatalf("expected agent output error, got %v", output["error"])
		}
		if errObj["status"] != string(status.InvalidArgument) {
			t.Errorf("error status = %v, want %s", errObj["status"], status.InvalidArgument)
		}
		if !strings.Contains(errObj["message"].(string), "message") {
			t.Errorf("error message = %q, want substring %q", errObj["message"], "message")
		}
		if got := modelCalls.Load(); got != 0 {
			t.Fatalf("model calls = %d, want 0", got)
		}
		return
	}
}
