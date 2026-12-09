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
	"fmt"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/exp/localstore"
	"github.com/genkit-ai/genkit-go/v2/internal/genkittest"
)

// TestAgentConcurrentSessionsAndToolLoops runs multiple independent multi-turn
// sessions in parallel against one shared Agent, SessionStore, model, and tool,
// verifying snapshot isolation and race safety.
func TestAgentConcurrentSessionsAndToolLoops(t *testing.T) {
	t.Parallel()
	g := genkittest.MustInit(t, genkit.WithExperimental())

	type sessionState struct {
		Turns int `json:"turns"`
	}

	tl := genkit.DefineTool(g, "reverseTag", "prefixes a session token",
		func(ctx context.Context, in struct {
			Token string `json:"token"`
		}) (string, error) {
			return "ok:" + in.Token, nil
		},
	)

	model := genkittest.DefineModelFunc(t, g, "test/concurrent-agent-model",
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			// If the latest message is a tool response, finish the turn with its output.
			last := req.Messages[len(req.Messages)-1]
			for _, p := range last.Content {
				if p.IsToolResponse() {
					out := fmt.Sprint(p.ToolResponse.Output)
					if cb != nil {
						_ = cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(out)}})
					}
					return &genkit.ModelResponse{
						Request: req,
						Message: genkit.NewModelTextMessage(out),
					}, nil
				}
			}
			// Otherwise request the tool with the latest user message text.
			token := strings.TrimSpace(last.Text())
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
						Name:  "reverseTag",
						Input: map[string]any{"token": token},
						Ref:   token,
					})},
				},
			}, nil
		},
	)

	store := localstore.NewInMemorySessionStore[sessionState]()
	agent := genkitx.DefineCustomAgent(g, "concurrent-agent",
		func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[sessionState]) (*genkitx.AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, in *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				out, err := genkit.Generate(ctx, g,
					genkit.WithModel(model),
					genkit.WithTools(tl),
					genkit.WithMessages(sess.Messages()...),
				)
				if err != nil {
					return nil, err
				}
				sess.AddMessages(out.Message)
				sess.UpdateCustom(func(s sessionState) sessionState {
					s.Turns++
					return s
				})
				return nil, nil
			})
			if err != nil {
				return nil, err
			}
			return sess.Result(), nil
		},
		genkitx.WithSessionStore(store),
	)

	const sessions = 16
	const turnsPerSession = 3
	genkittest.Parallel(t, sessions, func(id int) error {
		conn, err := agent.Connect(t.Context())
		if err != nil {
			return err
		}
		for turn := range turnsPerSession {
			tok := fmt.Sprintf("s%d-t%d", id, turn)
			if err := conn.SendText(tok); err != nil {
				return err
			}
			var gotTurnEnd bool
			for chunk, err := range conn.Receive() {
				if err != nil {
					return err
				}
				if chunk.TurnEnd != nil {
					gotTurnEnd = true
					break
				}
			}
			if !gotTurnEnd {
				return fmt.Errorf("missing TurnEnd on turn %d", turn)
			}
		}
		conn.Close()

		out, err := conn.Output()
		if err != nil {
			return fmt.Errorf("Output: %w", err)
		}
		snap, err := store.GetSnapshot(t.Context(), out.SnapshotID)
		if err != nil {
			return fmt.Errorf("GetSnapshot(%s): %w", out.SnapshotID, err)
		}
		if snap.State.Custom.Turns != turnsPerSession {
			return fmt.Errorf("Turns = %d, want %d", snap.State.Custom.Turns, turnsPerSession)
		}
		if got, want := len(snap.State.Messages), turnsPerSession*2; got != want {
			return fmt.Errorf("len(Messages) = %d, want %d", got, want)
		}
		wantLast := fmt.Sprintf("ok:s%d-t%d", id, turnsPerSession-1)
		if got := out.Message.Text(); got != wantLast {
			return fmt.Errorf("final message = %q, want %q", got, wantLast)
		}

		// Resume from the completed snapshot and verify one more isolated turn.
		resumed, err := agent.Connect(t.Context(), genkitx.WithSnapshotID[sessionState](out.SnapshotID))
		if err != nil {
			return fmt.Errorf("resume Connect: %w", err)
		}
		finalTok := fmt.Sprintf("s%d-resumed", id)
		if err := resumed.SendText(finalTok); err != nil {
			return err
		}
		for chunk, err := range resumed.Receive() {
			if err != nil {
				return err
			}
			if chunk.TurnEnd != nil {
				break
			}
		}
		resumed.Close()
		out2, err := resumed.Output()
		if err != nil {
			return fmt.Errorf("resumed Output: %w", err)
		}
		snap2, err := store.GetSnapshot(t.Context(), out2.SnapshotID)
		if err != nil {
			return fmt.Errorf("resumed GetSnapshot(%s): %w", out2.SnapshotID, err)
		}
		if snap2.State.Custom.Turns != turnsPerSession+1 {
			return fmt.Errorf("resumed Turns = %d, want %d", snap2.State.Custom.Turns, turnsPerSession+1)
		}
		if got, want := out2.Message.Text(), "ok:"+finalTok; got != want {
			return fmt.Errorf("resumed final message = %q, want %q", got, want)
		}
		return nil
	})
}
