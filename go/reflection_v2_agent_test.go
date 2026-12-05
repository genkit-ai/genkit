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

package genkit_test

import (
	"context"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
)

func TestReflectionServerV2_PromptAgentRejectsEmptyStreamInput(t *testing.T) {
	g := genkit.MustInit(context.Background(), genkit.WithExperimental())
	var modelCalls atomic.Int64
	genkit.DefineModel(g, "test/agent-empty-guard", &ai.ModelOptions{Supports: &ai.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *ai.ModelRequest, _ any, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			modelCalls.Add(1)
			return &ai.ModelResponse{Message: ai.NewModelTextMessage("unexpected")}, nil
		},
	)
	genkitx.DefineAgent[any](g, "promptAgent", genkitx.InlinePrompt{ai.WithModelName("test/agent-empty-guard")})

	h := genkit.StartReflectionV2Harness(t, g)

	h.Write(t, map[string]any{
		"jsonrpc": "2.0",
		"method":  "runAction",
		"params": map[string]any{
			"key":         "/agent/promptAgent",
			"streamInput": true,
		},
		"id": "agent-empty-1",
	})
	h.Write(t, map[string]any{
		"jsonrpc": "2.0",
		"method":  "sendInputStreamChunk",
		"params":  map[string]any{"requestId": "agent-empty-1", "chunk": map[string]any{}},
	})
	h.Write(t, map[string]any{
		"jsonrpc": "2.0",
		"method":  "endInputStream",
		"params":  map[string]any{"requestId": "agent-empty-1"},
	})

	deadline := time.After(5 * time.Second)
	for {
		select {
		case <-deadline:
			t.Fatal("timed out waiting for response")
		default:
		}
		msg := h.Read(t)
		if msg["method"] == "runActionState" {
			continue // ignore notifications (e.g., runActionState)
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
