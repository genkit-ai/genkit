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

	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/google/go-cmp/cmp"
)

const foldPNG = "data:image/png;base64,iVBORw0KGgo="

func toolMessage(responses ...*ai.ToolResponse) *ai.Message {
	parts := make([]*ai.Part, len(responses))
	for i, r := range responses {
		parts[i] = ai.NewToolResponsePart(r)
	}
	return ai.NewMessage(ai.RoleTool, nil, parts...)
}

func TestFoldToolResponseContent(t *testing.T) {
	tests := []struct {
		name    string
		noMedia bool
		in      *ai.Message
		want    []*ai.Message
	}{
		{
			name: "text and resources go to the output, media to a user message",
			in: toolMessage(&ai.ToolResponse{Name: "shot", Ref: "1", Output: "ok", Content: []*ai.Part{
				ai.NewTextPart("caption"),
				ai.NewResourcePart("my://res"),
				ai.NewMediaPart("image/png", foldPNG),
			}}),
			want: []*ai.Message{
				toolMessage(&ai.ToolResponse{Name: "shot", Ref: "1",
					Output: "ok\n\ncaption\nResource: my://res\n[1 media part(s) follow in the next message]"}),
				ai.NewUserMessage(ai.NewTextPart(`Media returned by tool "shot":`), ai.NewMediaPart("image/png", foldPNG)),
			},
		},
		{
			name: "empty content is dropped and an empty output replaced",
			in: toolMessage(
				&ai.ToolResponse{Name: "a", Output: "ok", Content: []*ai.Part{}},
				&ai.ToolResponse{Name: "b", Output: "", Content: []*ai.Part{ai.NewTextPart("hi")}},
			),
			want: []*ai.Message{toolMessage(
				&ai.ToolResponse{Name: "a", Output: "ok"},
				&ai.ToolResponse{Name: "b", Output: "hi"},
			)},
		},
		{
			name: "structured output is kept next to the text",
			in:   toolMessage(&ai.ToolResponse{Name: "t", Output: map[string]any{"title": "x"}, Content: []*ai.Part{ai.NewTextPart("caption")}}),
			want: []*ai.Message{toolMessage(&ai.ToolResponse{Name: "t", Output: map[string]any{"output": map[string]any{"title": "x"}, "text": "caption"}})},
		},
		{
			name:    "media becomes a note without media support",
			noMedia: true,
			in:      toolMessage(&ai.ToolResponse{Name: "shot", Content: []*ai.Part{ai.NewMediaPart("image/png", foldPNG)}}),
			want:    []*ai.Message{toolMessage(&ai.ToolResponse{Name: "shot", Output: "[image/png omitted: the model does not accept media]"})},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			hooks, err := FoldToolResponseContent{NoMedia: tc.noMedia}.New(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			user := ai.NewUserTextMessage("hi")
			req := &ai.ModelRequest{Messages: []*ai.Message{user, tc.in}}
			before := ai.NewMessage(tc.in.Role, nil, tc.in.Content...)
			beforeResp := *tc.in.Content[0].ToolResponse
			var seen *ai.ModelRequest
			_, err = hooks.WrapModel(context.Background(), &ai.ModelParams{Request: req},
				func(_ context.Context, p *ai.ModelParams) (*ai.ModelResponse, error) {
					seen = p.Request
					return &ai.ModelResponse{}, nil
				})
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(append([]*ai.Message{user}, tc.want...), seen.Messages); diff != "" {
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
		params := &ai.ModelParams{Request: &ai.ModelRequest{Messages: []*ai.Message{toolMessage(&ai.ToolResponse{Name: "t", Output: "ok"})}}}
		hooks.WrapModel(context.Background(), params, func(_ context.Context, p *ai.ModelParams) (*ai.ModelResponse, error) {
			if p != params {
				t.Error("params were copied for a request with nothing to fold")
			}
			return &ai.ModelResponse{}, nil
		})
	})
}
