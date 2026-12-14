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

package responses

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"genkit.dev/genkit/v2"
	"github.com/openai/openai-go/responses"
)

func TestStrictStructuredOutputOnlyWhenCompatible(t *testing.T) {
	tests := []struct {
		name   string
		schema map[string]any
		strict bool
	}{
		{"all required", map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}, "required": []any{"a"}}, true},
		{"optional field", map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}, "b": map[string]any{"type": "string"}}, "required": []any{"a"}}, false},
		{"nested optional", map[string]any{"type": "object", "properties": map[string]any{"o": map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "string"}}}}, "required": []any{"o"}}, false},
		{"array root, wrapped", map[string]any{"type": "array", "items": map[string]any{"type": "string"}}, true},
		{"open map", map[string]any{"type": "object", "properties": map[string]any{"m": map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "string"}}}, "required": []any{"m"}}, false},
		{"anyOf", map[string]any{"type": "object", "properties": map[string]any{"u": map[string]any{"anyOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "number"}}}}, "required": []any{"u"}}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, err := toOpenAIRequest(&genkit.ModelRequest{Output: &genkit.ModelOutputConfig{Format: "json", Schema: tt.schema, Constrained: true}})
			if err != nil {
				t.Fatal(err)
			}
			if got := req.Text.Format.OfJSONSchema.Strict.Value; got != tt.strict {
				t.Errorf("strict = %v, want %v", got, tt.strict)
			}
		})
	}
}

func TestNonObjectRootIsWrappedAndUnwrapped(t *testing.T) {
	in := &genkit.ModelRequest{Output: &genkit.ModelOutputConfig{
		Format: "json", Constrained: true,
		Schema: map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
	}}
	req, err := toOpenAIRequest(in)
	if err != nil {
		t.Fatal(err)
	}
	if req.Text.Format.OfJSONSchema.Schema["type"] != "object" {
		t.Fatalf("sent schema %v, want an object root", req.Text.Format.OfJSONSchema.Schema)
	}
	var resp responses.Response
	if err := json.Unmarshal([]byte(`{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"{\"value\":[\"a\",\"b\"]}"}]}]}`), &resp); err != nil {
		t.Fatal(err)
	}
	out, err := finishResponse(&resp, in)
	if err != nil {
		t.Fatal(err)
	}
	if got := out.Text(); got != `["a","b"]` {
		t.Fatalf("unwrapped text = %q", got)
	}
}

func TestStrictRejectsOpenObjects(t *testing.T) {
	obj := func(props map[string]any) map[string]any {
		req := []any{}
		for k := range props {
			req = append(req, k)
		}
		return map[string]any{"type": "object", "properties": props, "required": req}
	}
	tests := []struct {
		name   string
		schema map[string]any
		want   bool
	}{
		{"closed struct", obj(map[string]any{"x": map[string]any{"type": "integer"}}), true},
		{"map field", obj(map[string]any{"m": map[string]any{"type": "object"}}), false},
		{"any field", obj(map[string]any{"a": true}), false},
		{"untyped field", obj(map[string]any{"a": map[string]any{}}), false},
		{"map root", map[string]any{"type": "object"}, false},
		{"array of maps", obj(map[string]any{"l": map[string]any{"type": "array", "items": map[string]any{"type": "object"}}}), false},
		{"field named anyOf", obj(map[string]any{"anyOf": map[string]any{"type": "string"}}), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := strictCompatible(tt.schema); got != tt.want {
				t.Errorf("strictCompatible = %v, want %v", got, tt.want)
			}
		})
	}
}

// streamEvents runs events through handleStreamEvent and returns the chunks'
// text, with "<tool>" for a tool request.
func streamEvents(t *testing.T, state *streamState, events ...string) []string {
	t.Helper()
	var out []string
	cb := func(_ context.Context, c *genkit.ModelResponseChunk) error {
		for _, p := range c.Content {
			if p.IsToolRequest() {
				out = append(out, "<tool>")
			} else {
				out = append(out, p.Text)
			}
		}
		return nil
	}
	for _, e := range events {
		var ev responses.ResponseStreamEventUnion
		if err := json.Unmarshal([]byte(e), &ev); err != nil {
			t.Fatal(err)
		}
		if err := handleStreamEvent(context.Background(), state, ev, cb); err != nil {
			t.Fatal(err)
		}
	}
	if err := state.flushUnwrappers(context.Background(), cb, false); err != nil {
		t.Fatal(err)
	}
	return out
}

func delta(item, text string) string {
	b, _ := json.Marshal(map[string]any{"type": "response.output_text.delta", "item_id": item, "content_index": 0, "output_index": 0, "sequence_number": 1, "delta": text})
	return string(b)
}

func TestWrappedStreamWithToolCallKeepsOrder(t *testing.T) {
	state := newStreamState()
	state.wrapped = true
	got := streamEvents(t, state,
		delta("msg_1", "Checking {x} "),
		`{"type":"response.output_item.added","output_index":1,"sequence_number":2,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":""}}`,
		`{"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":1,"sequence_number":3,"arguments":"{}"}`,
	)
	if strings.Join(got, "|") != "Checking {x|} |<tool>" {
		t.Fatalf("chunks = %q", got)
	}
}

func TestWrappedStreamWithTwoTextItems(t *testing.T) {
	state := newStreamState()
	state.wrapped = true
	got := strings.Join(streamEvents(t, state,
		delta("msg_1", `{"value": [1`), delta("msg_1", `]}`),
		delta("msg_2", `{"value": [3`), delta("msg_2", `]}`),
	), "")
	if got != "[1][3]" {
		t.Fatalf("streamed %q, want each item unwrapped", got)
	}
}
