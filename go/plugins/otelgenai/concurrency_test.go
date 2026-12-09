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

package otelgenai

import (
	"context"
	"fmt"
	"sync"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

func TestInstrumentation_ConcurrentGenerate(t *testing.T) {
	sr := setup(t, &Options{EmitToolSpans: true, ContentCapturingMode: SpanOnly})
	ctx := t.Context()
	g := genkit.MustInit(ctx)
	t.Cleanup(func() { _ = g.Close() })

	echoTool := genkit.DefineTool(g, "echo", "echoes input",
		func(ctx context.Context, s string) (string, error) {
			return "tool:" + s, nil
		})
	model := genkit.DefineModel(g, "test/concurrent-bot",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Tools: true, Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			last := req.Messages[len(req.Messages)-1]
			if last.Role != genkit.RoleTool {
				return &genkit.ModelResponse{
					Message: genkit.NewMessage(genkit.RoleModel, nil,
						genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "echo", Input: last.Text()})),
					FinishReason: genkit.FinishReasonStop,
				}, nil
			}
			var out string
			if tr := last.Content[0].ToolResponse; tr != nil {
				out = fmt.Sprint(tr.Output)
			}
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("final:" + out),
				FinishReason: genkit.FinishReasonStop,
				Usage:        &genkit.GenerationUsage{InputTokens: 5, OutputTokens: 3},
			}, nil
		})

	const workers = 16
	start := make(chan struct{})
	errCh := make(chan error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			tag := fmt.Sprintf("w-%d", id)
			resp, err := genkit.Generate(ctx, g,
				genkit.WithModel(model),
				genkit.WithPrompt(tag),
				genkit.WithTools(echoTool),
			)
			if err != nil {
				errCh <- fmt.Errorf("worker %d: %w", id, err)
				return
			}
			if got, want := resp.Text(), "final:tool:"+tag; got != want {
				errCh <- fmt.Errorf("worker %d: text = %q, want %q", id, got, want)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}

	var toolSpans, chatSpans int
	for _, s := range sr.Ended() {
		switch s.Name() {
		case "execute_tool echo":
			toolSpans++
		case "chat concurrent-bot":
			chatSpans++
		}
	}
	if toolSpans != workers {
		t.Errorf("execute_tool spans = %d, want %d", toolSpans, workers)
	}
	if chatSpans != workers*2 {
		t.Errorf("chat spans = %d, want %d", chatSpans, workers*2)
	}
}
