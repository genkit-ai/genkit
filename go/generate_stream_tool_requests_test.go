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

package genkit

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// streamedChunk is what a test compares of a chunk the caller received.
type streamedChunk struct {
	Role  Role
	Index int
	Parts []string
}

// summarizeChunk reduces a chunk to its role, index and a label per part.
func summarizeChunk(chunk *ModelResponseChunk) streamedChunk {
	s := streamedChunk{Role: chunk.Role, Index: chunk.Index}
	for _, p := range chunk.Content {
		switch {
		case p.IsToolRequest():
			s.Parts = append(s.Parts, fmt.Sprintf("request %s ref=%q", p.ToolRequest.Name, p.ToolRequest.Ref))
		case p.IsToolResponse():
			s.Parts = append(s.Parts, fmt.Sprintf("response %s ref=%q", p.ToolResponse.Name, p.ToolResponse.Ref))
		default:
			s.Parts = append(s.Parts, "text "+p.Text)
		}
	}
	return s
}

func testToolRequest(name, ref string) *Part {
	return NewToolRequestPart(&ToolRequest{Name: name, Ref: ref, Input: map[string]any{}})
}

func TestGenerateStreamsUnstreamedToolRequests(t *testing.T) {
	t.Parallel()

	// modelTurn is one scripted model call: the chunks it streams (when it
	// is given a callback) and the final message it returns.
	type modelTurn struct {
		chunks [][]*Part
		final  []*Part
	}
	done := modelTurn{final: []*Part{NewTextPart("done")}}

	tests := []struct {
		name               string
		turns              []modelTurn
		returnToolRequests bool
		want               []streamedChunk
	}{
		{
			name: "request the model did not stream is sent before its response",
			turns: []modelTurn{
				{final: []*Part{testToolRequest("alpha", "a1")}},
				done,
			},
			want: []streamedChunk{
				{Role: RoleModel, Index: 0, Parts: []string{`request alpha ref="a1"`}},
				{Role: RoleTool, Index: 1, Parts: []string{`response alpha ref="a1"`}},
			},
		},
		{
			name: "request the model streamed is not repeated",
			turns: []modelTurn{
				{
					chunks: [][]*Part{{testToolRequest("alpha", "a1")}},
					final:  []*Part{testToolRequest("alpha", "a1")},
				},
				done,
			},
			want: []streamedChunk{
				{Role: RoleModel, Index: 0, Parts: []string{`request alpha ref="a1"`}},
				{Role: RoleTool, Index: 1, Parts: []string{`response alpha ref="a1"`}},
			},
		},
		{
			name: "request streamed without the ref of the final message is not repeated",
			turns: []modelTurn{
				{
					chunks: [][]*Part{{testToolRequest("alpha", "")}},
					final:  []*Part{testToolRequest("alpha", "a1")},
				},
				done,
			},
			want: []streamedChunk{
				{Role: RoleModel, Index: 0, Parts: []string{`request alpha ref=""`}},
				{Role: RoleTool, Index: 1, Parts: []string{`response alpha ref="a1"`}},
			},
		},
		{
			name: "only the request that was not streamed is sent",
			turns: []modelTurn{
				{
					chunks: [][]*Part{{NewTextPart("thinking")}, {testToolRequest("alpha", "a1")}},
					final: []*Part{
						NewTextPart("thinking"),
						testToolRequest("alpha", "a1"),
						testToolRequest("beta", "b1"),
					},
				},
				done,
			},
			want: []streamedChunk{
				{Role: RoleModel, Index: 0, Parts: []string{"text thinking"}},
				{Role: RoleModel, Index: 0, Parts: []string{`request alpha ref="a1"`}},
				{Role: RoleModel, Index: 0, Parts: []string{`request beta ref="b1"`}},
				{Role: RoleTool, Index: 1, Parts: []string{`response alpha ref="a1"`, `response beta ref="b1"`}},
			},
		},
		{
			name: "several requests that were not streamed share one chunk in message order",
			turns: []modelTurn{
				{final: []*Part{testToolRequest("beta", "b1"), testToolRequest("alpha", "a1")}},
				done,
			},
			want: []streamedChunk{
				{Role: RoleModel, Index: 0, Parts: []string{`request beta ref="b1"`, `request alpha ref="a1"`}},
				{Role: RoleTool, Index: 1, Parts: []string{`response beta ref="b1"`, `response alpha ref="a1"`}},
			},
		},
		{
			// The first turn streams its request without a ref, which would
			// cover any request of that name if the record outlived the turn.
			name: "what one turn streamed does not cover the next turn",
			turns: []modelTurn{
				{
					chunks: [][]*Part{{testToolRequest("alpha", "")}},
					final:  []*Part{testToolRequest("alpha", "a1")},
				},
				{final: []*Part{testToolRequest("alpha", "a2")}},
				done,
			},
			want: []streamedChunk{
				{Role: RoleModel, Index: 0, Parts: []string{`request alpha ref=""`}},
				{Role: RoleTool, Index: 1, Parts: []string{`response alpha ref="a1"`}},
				{Role: RoleModel, Index: 2, Parts: []string{`request alpha ref="a2"`}},
				{Role: RoleTool, Index: 3, Parts: []string{`response alpha ref="a2"`}},
			},
		},
		{
			name:               "request returned to the caller is sent too",
			returnToolRequests: true,
			turns: []modelTurn{
				{final: []*Part{testToolRequest("alpha", "a1")}},
			},
			want: []streamedChunk{
				{Role: RoleModel, Index: 0, Parts: []string{`request alpha ref="a1"`}},
			},
		},
		{
			name:  "nothing is sent for a turn without tool requests",
			turns: []modelTurn{done},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			r := childRegistry(t)
			tool := func(name string) *Tool[struct{}, string] {
				return defineTool(r, name, "test tool "+name,
					func(ctx context.Context, input struct{}) (string, error) {
						return name + " called", nil
					})
			}
			alpha, beta := tool("alpha"), tool("beta")

			model := defineModel(r, "test/scripted", &metadata, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				// Each tool round adds one tool message, so their count is
				// the turn.
				turnIndex := 0
				for _, msg := range req.Messages {
					if msg.Role == RoleTool {
						turnIndex++
					}
				}
				if turnIndex >= len(tc.turns) {
					return nil, fmt.Errorf("unexpected model call for turn %d", turnIndex)
				}
				turn := tc.turns[turnIndex]
				if cb != nil {
					for _, content := range turn.chunks {
						if err := cb(ctx, &ModelResponseChunk{Content: content}); err != nil {
							return nil, err
						}
					}
				}
				return &ModelResponse{
					Request: req,
					Message: &Message{Role: RoleModel, Content: turn.final},
				}, nil
			})

			var got []streamedChunk
			_, err := r.Generate(context.Background(),
				WithModel(model),
				WithPrompt("go"),
				WithTools(alpha, beta),
				WithReturnToolRequests(tc.returnToolRequests),
				WithStreaming(func(ctx context.Context, chunk *ModelResponseChunk) error {
					got = append(got, summarizeChunk(chunk))
					return nil
				}),
			)
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("streamed chunks mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestGenerateStreamsUnstreamedToolRequestOfInterrupt(t *testing.T) {
	t.Parallel()

	r := childRegistry(t)
	ask := defineTool(r, "ask", "asks the user",
		func(ctx context.Context, input struct{}) (string, error) {
			return "", interruptErr(nil)
		})
	model := defineModel(r, "test/interrupting", &metadata, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: req,
			Message: &Message{Role: RoleModel, Content: []*Part{testToolRequest("ask", "q1")}},
		}, nil
	})

	var got []streamedChunk
	resp, err := r.Generate(context.Background(),
		WithModel(model),
		WithPrompt("go"),
		WithTools(ask),
		WithStreaming(func(ctx context.Context, chunk *ModelResponseChunk) error {
			got = append(got, summarizeChunk(chunk))
			return nil
		}),
	)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if resp.FinishReason != FinishReasonInterrupted {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonInterrupted)
	}
	want := []streamedChunk{
		{Role: RoleModel, Index: 0, Parts: []string{`request ask ref="q1"`}},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("streamed chunks mismatch (-want +got):\n%s", diff)
	}
}

func TestGenerateKeepsModelResponseWhenToolRequestChunkCallbackFails(t *testing.T) {
	t.Parallel()

	r := childRegistry(t)
	ran := false
	lookup := defineTool(r, "lookup", "looks something up",
		func(ctx context.Context, input struct{}) (string, error) {
			ran = true
			return "found", nil
		})
	model := defineModel(r, "test/unstreamed", &metadata, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: req,
			Message: &Message{Role: RoleModel, Content: []*Part{testToolRequest("lookup", "r1")}},
			Usage:   &GenerationUsage{InputTokens: 3, OutputTokens: 4},
		}, nil
	})

	errCallback := errors.New("callback failed")
	resp, err := r.Generate(context.Background(),
		WithModel(model),
		WithPrompt("go"),
		WithTools(lookup),
		WithStreaming(func(ctx context.Context, chunk *ModelResponseChunk) error {
			return errCallback
		}),
	)

	if !errors.Is(err, errCallback) {
		t.Fatalf("Generate() error = %v, want it to wrap %v", err, errCallback)
	}
	if ran {
		t.Error("tool ran after the stream callback failed")
	}
	if resp == nil {
		t.Fatal("Generate() returned no partial response")
	}
	if resp.FinishReason != FinishReasonFailed {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonFailed)
	}
	// The unfinished turn's message is dropped, the model call's accounting kept.
	if resp.Message != nil {
		t.Errorf("Message = %v, want nil", resp.Message)
	}
	if resp.Usage == nil || resp.Usage.InputTokens != 3 || resp.Usage.OutputTokens != 4 {
		t.Errorf("Usage = %+v, want input 3, output 4", resp.Usage)
	}
}

func TestGenerateWithoutStreamingSendsNoToolRequestChunk(t *testing.T) {
	t.Parallel()

	r := childRegistry(t)
	alpha := defineTool(r, "alpha", "test tool alpha",
		func(ctx context.Context, input struct{}) (string, error) {
			return "alpha called", nil
		})
	calls := 0
	model := defineModel(r, "test/unstreamed", &metadata, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		calls++
		if cb != nil {
			t.Errorf("model call %d got a stream callback, want none", calls)
		}
		content := []*Part{testToolRequest("alpha", "a1")}
		if req.Messages[len(req.Messages)-1].Role == RoleTool {
			content = []*Part{NewTextPart("done")}
		}
		return &ModelResponse{
			Request: req,
			Message: &Message{Role: RoleModel, Content: content},
		}, nil
	})

	resp, err := r.Generate(context.Background(),
		WithModel(model),
		WithPrompt("go"),
		WithTools(alpha),
	)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if got, want := resp.Text(), "done"; got != want {
		t.Errorf("Text() = %q, want %q", got, want)
	}
	if got, want := calls, 2; got != want {
		t.Errorf("model calls = %d, want %d", got, want)
	}

	var gotHistory []streamedChunk
	for i, msg := range resp.History() {
		gotHistory = append(gotHistory, summarizeChunk(&ModelResponseChunk{Role: msg.Role, Index: i, Content: msg.Content}))
	}
	wantHistory := []streamedChunk{
		{Role: RoleUser, Index: 0, Parts: []string{"text go"}},
		{Role: RoleModel, Index: 1, Parts: []string{`request alpha ref="a1"`}},
		{Role: RoleTool, Index: 2, Parts: []string{`response alpha ref="a1"`}},
		{Role: RoleModel, Index: 3, Parts: []string{"text done"}},
	}
	if diff := cmp.Diff(wantHistory, gotHistory); diff != "" {
		t.Errorf("history mismatch (-want +got):\n%s", diff)
	}
}
