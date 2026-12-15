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

package middleware

import (
	"context"
	"testing"

	"genkit.dev/genkit/v2"
	"github.com/google/go-cmp/cmp"
)

const foldPNG = "data:image/png;base64,iVBORw0KGgo="

func toolMessage(responses ...*genkit.ToolResponse) *genkit.Message {
	parts := make([]*genkit.Part, len(responses))
	for i, r := range responses {
		parts[i] = genkit.NewToolResponsePart(r)
	}
	return genkit.NewMessage(genkit.RoleTool, nil, parts...)
}

func TestFoldToolResponseContent(t *testing.T) {
	tests := []struct {
		name    string
		noMedia bool
		in      *genkit.Message
		want    []*genkit.Message
	}{
		{
			name: "text and resources go to the output, media to a user message",
			in: toolMessage(&genkit.ToolResponse{Name: "shot", Ref: "1", Output: "ok", Content: []*genkit.Part{
				genkit.NewTextPart("caption"),
				genkit.NewResourcePart("my://res"),
				genkit.NewMediaPart("image/png", foldPNG),
			}}),
			want: []*genkit.Message{
				toolMessage(&genkit.ToolResponse{Name: "shot", Ref: "1",
					Output: "ok\n\ncaption\nResource: my://res\n[1 media part(s) follow in the next message]"}),
				genkit.NewUserMessage(genkit.NewTextPart(`Media returned by tool "shot":`), genkit.NewMediaPart("image/png", foldPNG)),
			},
		},
		{
			name: "empty content is dropped and an empty output replaced",
			in: toolMessage(
				&genkit.ToolResponse{Name: "a", Output: "ok", Content: []*genkit.Part{}},
				&genkit.ToolResponse{Name: "b", Output: "", Content: []*genkit.Part{genkit.NewTextPart("hi")}},
			),
			want: []*genkit.Message{toolMessage(
				&genkit.ToolResponse{Name: "a", Output: "ok"},
				&genkit.ToolResponse{Name: "b", Output: "hi"},
			)},
		},
		{
			name: "structured output is kept next to the text",
			in:   toolMessage(&genkit.ToolResponse{Name: "t", Output: map[string]any{"title": "x"}, Content: []*genkit.Part{genkit.NewTextPart("caption")}}),
			want: []*genkit.Message{toolMessage(&genkit.ToolResponse{Name: "t", Output: map[string]any{"output": map[string]any{"title": "x"}, "text": "caption"}})},
		},
		{
			name:    "media becomes a note without media support",
			noMedia: true,
			in:      toolMessage(&genkit.ToolResponse{Name: "shot", Content: []*genkit.Part{genkit.NewMediaPart("image/png", foldPNG)}}),
			want:    []*genkit.Message{toolMessage(&genkit.ToolResponse{Name: "shot", Output: "[image/png omitted: the model does not accept media]"})},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			hooks, err := FoldToolResponseContent{NoMedia: tc.noMedia}.New(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			user := genkit.NewUserTextMessage("hi")
			req := &genkit.ModelRequest{Messages: []*genkit.Message{user, tc.in}}
			before := genkit.NewMessage(tc.in.Role, nil, tc.in.Content...)
			beforeResp := *tc.in.Content[0].ToolResponse
			var seen *genkit.ModelRequest
			_, err = hooks.WrapModel(context.Background(), &genkit.ModelParams{Request: req},
				func(_ context.Context, p *genkit.ModelParams) (*genkit.ModelResponse, error) {
					seen = p.Request
					return &genkit.ModelResponse{}, nil
				})
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(append([]*genkit.Message{user}, tc.want...), seen.Messages); diff != "" {
				t.Errorf("messages (-want +got):\n%s", diff)
			}
			// The history the request came from keeps its content.
			if diff := cmp.Diff(before, req.Messages[1]); diff != "" {
				t.Errorf("history changed (-before +after):\n%s", diff)
			}
			if diff := cmp.Diff(beforeResp, *req.Messages[1].Content[0].ToolResponse); diff != "" {
				t.Errorf("history tool response changed (-before +after):\n%s", diff)
			}
		})
	}

	t.Run("requests without content pass through", func(t *testing.T) {
		hooks, _ := FoldToolResponseContent{}.New(context.Background())
		params := &genkit.ModelParams{Request: &genkit.ModelRequest{Messages: []*genkit.Message{toolMessage(&genkit.ToolResponse{Name: "t", Output: "ok"})}}}
		hooks.WrapModel(context.Background(), params, func(_ context.Context, p *genkit.ModelParams) (*genkit.ModelResponse, error) {
			if p != params {
				t.Error("params were copied for a request with nothing to fold")
			}
			return &genkit.ModelResponse{}, nil
		})
	})

	t.Run("restores original messages on resp.Request so resp.History() stays unfolded", func(t *testing.T) {
		hooks, err := FoldToolResponseContent{}.New(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		user := genkit.NewUserTextMessage("hi")
		origTool := toolMessage(&genkit.ToolResponse{
			Name:    "shot",
			Ref:     "1",
			Output:  "ok",
			Content: []*genkit.Part{genkit.NewMediaPart("image/png", foldPNG)},
		})
		req := &genkit.ModelRequest{Messages: []*genkit.Message{user, origTool}}
		resp, err := hooks.WrapModel(context.Background(), &genkit.ModelParams{Request: req},
			func(_ context.Context, p *genkit.ModelParams) (*genkit.ModelResponse, error) {
				if len(p.Request.Messages) != 3 {
					t.Errorf("model saw %d messages, want 3 (with synthetic media user msg)", len(p.Request.Messages))
				}
				return &genkit.ModelResponse{
					Request: p.Request,
					Message: genkit.NewModelTextMessage("saw image"),
				}, nil
			})
		if err != nil {
			t.Fatal(err)
		}
		hist := resp.History()
		if len(hist) != 3 {
			t.Fatalf("len(resp.History()) = %d, want 3 (user, tool, model)", len(hist))
		}
		if diff := cmp.Diff(origTool, hist[1]); diff != "" {
			t.Errorf("resp.History()[1] was corrupted (-want +got):\n%s", diff)
		}
	})
}
