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
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
	genkit "github.com/genkit-ai/genkit-go/v2"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/status"
)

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
