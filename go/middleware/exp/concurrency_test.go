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

package middlewarex_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/internal/genkittest"
	middlewarex "github.com/genkit-ai/genkit-go/v2/middleware/exp"
)

// TestBudgetAndCompressionConcurrentIsolation verifies that shared Budget and
// ContextCompression middleware configs isolate per-run accounting and never
// mutate a caller-shared history slice under parallel requests.
func TestBudgetAndCompressionConcurrentIsolation(t *testing.T) {
	t.Parallel()

	t.Run("Budget counts per run independently", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)

		tl := genkit.DefineTool(g, "step", "returns a step tag",
			func(ctx context.Context, in struct {
				N int `json:"n"`
			}) (string, error) {
				return fmt.Sprintf("step-%d", in.N), nil
			},
		)

		// Each call does 1 tool turn (40 output tokens) then finishes (40 output tokens).
		// With a run limit of 100 output tokens, every concurrent run must succeed;
		// if budget state leaked across runs, 16 parallel runs would exceed 100 immediately.
		model := genkittest.DefineModelFunc(t, g, "test/budget-model",
			func(ctx context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				for _, m := range req.Messages {
					for _, p := range m.Content {
						if p.IsToolResponse() {
							return &genkit.ModelResponse{
								Request: req,
								Message: genkit.NewModelTextMessage("done:" + fmt.Sprint(p.ToolResponse.Output)),
								Usage:   &genkit.GenerationUsage{InputTokens: 10, OutputTokens: 40, TotalTokens: 50},
							}, nil
						}
					}
				}
				return &genkit.ModelResponse{
					Request: req,
					Message: &genkit.Message{
						Role: genkit.RoleModel,
						Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
							Name:  "step",
							Input: map[string]any{"n": 1},
							Ref:   "c1",
						})},
					},
					Usage: &genkit.GenerationUsage{InputTokens: 10, OutputTokens: 40, TotalTokens: 50},
				}, nil
			},
		)

		sharedBudget := &middlewarex.Budget{
			Limit: genkit.GenerationUsage{OutputTokens: 100},
		}

		genkittest.Parallel(t, 16, func(id int) error {
			resp, err := genkit.Generate(t.Context(), g,
				genkit.WithModel(model),
				genkit.WithTools(tl),
				genkit.WithPrompt(fmt.Sprintf("run-%d", id)),
				genkit.WithUse(sharedBudget),
			)
			if err != nil {
				if errors.Is(err, genkit.ErrBudgetExceeded) {
					return fmt.Errorf("unexpected budget exhaustion (cross-run leakage): %w", err)
				}
				return err
			}
			if resp.Text() != "done:step-1" {
				return fmt.Errorf("got %q, want done:step-1", resp.Text())
			}
			return nil
		})
	})

	t.Run("ContextCompression shares history safely across concurrent calls", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)

		// The uncompressed request holds the 7 history messages plus the prompt.
		const uncompressed = 8
		var largest atomic.Int64
		model := genkittest.DefineModelFunc(t, g, "test/compress-model",
			func(ctx context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				for n := int64(len(req.Messages)); ; {
					cur := largest.Load()
					if n <= cur || largest.CompareAndSwap(cur, n) {
						break
					}
				}
				last := req.Messages[len(req.Messages)-1].Text()
				return &genkit.ModelResponse{
					Request: req,
					Message: genkit.NewModelTextMessage("reply:" + last),
					Usage:   &genkit.GenerationUsage{InputTokens: 500, OutputTokens: 20, TotalTokens: 520},
				}, nil
			},
		)

		// One shared conversation history passed to 16 parallel Generate calls.
		// ContextCompression documents that it never mutates input messages.
		sharedHistory := []*genkit.Message{
			genkit.NewSystemTextMessage("system instructions"),
			genkit.NewUserTextMessage("turn 1 " + strings.Repeat("x", 400)),
			genkit.NewModelTextMessage("answer 1 " + strings.Repeat("y", 400)),
			genkit.NewUserTextMessage("turn 2 " + strings.Repeat("z", 400)),
			genkit.NewModelTextMessage("answer 2 " + strings.Repeat("w", 400)),
			genkit.NewUserTextMessage("turn 3"),
			genkit.NewModelTextMessage("answer 3"),
		}
		before, err := json.Marshal(sharedHistory)
		if err != nil {
			t.Fatal(err)
		}
		sharedCompression := &middlewarex.ContextCompression{
			MaxMessages:    4,
			PreserveRecent: 2,
		}

		genkittest.Parallel(t, 16, func(id int) error {
			prompt := fmt.Sprintf("ask-%d", id)
			resp, err := genkit.Generate(t.Context(), g,
				genkit.WithModel(model),
				genkit.WithMessages(sharedHistory...),
				genkit.WithPrompt(prompt),
				genkit.WithUse(sharedCompression),
			)
			if err != nil {
				return err
			}
			if got, want := resp.Text(), "reply:"+prompt; got != want {
				return fmt.Errorf("got %q, want %q", got, want)
			}
			return nil
		})

		if got := largest.Load(); got >= uncompressed {
			t.Errorf("largest model request held %d messages, want fewer than %d (compression never ran)", got, uncompressed)
		}
		after, err := json.Marshal(sharedHistory)
		if err != nil {
			t.Fatal(err)
		}
		if string(before) != string(after) {
			t.Errorf("shared history mutated:\nbefore %s\nafter  %s", before, after)
		}
	})
}
