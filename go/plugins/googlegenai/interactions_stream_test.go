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

package googlegenai

import (
	"encoding/json"
	"errors"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/google/go-cmp/cmp"
	gi "google.golang.org/genai/interactions/models/interactions"
)

// applyEvents feeds stream events to an accumulator and returns the parts
// each event streamed, flattened.
func applyEvents(t *testing.T, acc *streamAccumulator, events ...string) []*genkit.Part {
	t.Helper()
	var streamed []*genkit.Part
	for _, e := range events {
		var event map[string]any
		if err := json.Unmarshal([]byte(e), &event); err != nil {
			t.Fatalf("bad test event %s: %v", e, err)
		}
		parts, err := acc.apply(event)
		if err != nil {
			t.Fatalf("apply(%s) error = %v", e, err)
		}
		streamed = append(streamed, parts...)
	}
	return streamed
}

// Event shapes follow a gemini-3.8-flash stream captured in Dec 2026. The
// stream spans two continuation hops, as the SDK yields them.
func TestStreamAccumulator(t *testing.T) {
	acc := newStreamAccumulator()
	streamed := applyEvents(t, acc,
		// Hop 1: a thought, the start of a text reply, a server-side search.
		`{"event_type": "interaction.created", "interaction": {"model": "gemini-3.8-flash"}}`,
		`{"event_type": "step.start", "index": 0, "step": {"type": "thought"}}`,
		`{"event_type": "step.delta", "index": 0, "delta": {"type": "thought_summary", "content": {"type": "text", "text": "Plan"}}}`,
		`{"event_type": "step.delta", "index": 0, "delta": {"type": "thought_signature", "signature": "c2ln"}}`,
		`{"event_type": "step.stop", "index": 0}`,
		`{"event_type": "step.start", "index": 1, "step": {"type": "google_search_call", "id": "s1"}}`,
		`{"event_type": "step.delta", "index": 1, "delta": {"type": "google_search_call", "arguments": {"queries": ["paris"]}, "signature": "c2lnMg=="}}`,
		`{"event_type": "step.stop", "index": 1}`,
		`{"event_type": "step.start", "index": 2, "step": {"type": "model_output"}}`,
		`{"event_type": "step.delta", "index": 2, "delta": {"type": "text", "text": "Hello"}}`,
		`{"event_type": "step.stop", "index": 2}`,
		`{"event_type": "interaction.completed", "interaction": {"status": "requires_continuation", "usage": {"total_input_tokens": 10, "total_output_tokens": 5, "total_tokens": 15}}}`,
		// Hop 2: numbering restarts; more text, then a function call.
		`{"event_type": "interaction.created", "interaction": {"model": "gemini-3.8-flash"}}`,
		`{"event_type": "step.start", "index": 0, "step": {"type": "model_output"}}`,
		`{"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": ", world"}}`,
		`{"event_type": "step.stop", "index": 0}`,
		`{"event_type": "step.start", "index": 1, "step": {"type": "function_call", "id": "call_1", "name": "get_weather", "arguments": {}}}`,
		`{"event_type": "step.delta", "index": 1, "delta": {"type": "arguments_delta", "arguments": "{\"city\":"}}`,
		`{"event_type": "step.delta", "index": 1, "delta": {"type": "arguments_delta", "arguments": "\"Paris\"}"}}`,
		`{"event_type": "step.stop", "index": 1}`,
		`{"event_type": "interaction.completed", "interaction": {"status": "requires_action", "usage": {"total_input_tokens": 12, "total_output_tokens": 7, "total_tokens": 19}}}`,
	)

	// Text and thoughts stream as they arrive, the search step when it
	// ends; the function call waits for the end of the interaction.
	var kinds []string
	for _, p := range streamed {
		switch {
		case p.IsReasoning():
			kinds = append(kinds, "reasoning:"+p.Reasoning)
		case p.IsText():
			kinds = append(kinds, "text:"+p.Text)
		case p.ToolRequest.IsProviderExecuted():
			kinds = append(kinds, "server_tool:"+p.ToolRequest.Name)
		case p.IsCustom():
			kinds = append(kinds, "custom")
		default:
			kinds = append(kinds, "other")
		}
	}
	if diff := cmp.Diff([]string{"reasoning:Plan", "server_tool:google_search", "text:Hello", "text:, world"}, kinds); diff != "" {
		t.Errorf("streamed parts mismatch (-want +got):\n%s", diff)
	}

	r, functionParts, err := acc.finish()
	if err != nil {
		t.Fatalf("finish() error = %v", err)
	}
	if len(functionParts) != 1 || functionParts[0].ToolRequest == nil {
		t.Fatalf("function parts = %v, want one tool request", functionParts)
	}
	if diff := cmp.Diff(map[string]any{"city": "Paris"}, functionParts[0].ToolRequest.Input); diff != "" {
		t.Errorf("tool request input mismatch (-want +got):\n%s", diff)
	}

	c := r.Message.Content
	if len(c) != 4 {
		t.Fatalf("len(content) = %d, want 4: %v", len(c), c)
	}
	if c[0].Signature != "c2ln" {
		t.Errorf("thought signature = %q, want c2ln", c[0].Signature)
	}
	step, _ := c[1].Metadata[interactionStepKey].(map[string]any)
	if step["signature"] != "c2lnMg==" || step["arguments"] == nil {
		t.Errorf("search step = %v, want its delta merged in", step)
	}
	if c[2].Text != "Hello, world" {
		t.Errorf("reply = %q, want the hops' text merged", c[2].Text)
	}
	if r.Usage.InputTokens != 22 || r.Usage.OutputTokens != 12 || r.Usage.TotalTokens != 34 {
		t.Errorf("usage = %+v, want the hops summed", r.Usage)
	}
}

func TestStreamAccumulatorPreservesTextAnnotations(t *testing.T) {
	acc := newStreamAccumulator()
	applyEvents(t, acc,
		`{"event_type": "interaction.created", "interaction": {"id": "int_ann"}}`,
		`{"event_type": "step.start", "index": 0, "step": {"type": "model_output"}}`,
		`{"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Genkit is open source."}}`,
		`{"event_type": "step.delta", "index": 0, "delta": {"type": "text_annotation_delta", "annotations": [{"type": "url_citation", "url": "https://genkit.dev", "title": "Genkit", "start_index": 0, "end_index": 6}]}}`,
		`{"event_type": "interaction.completed", "interaction": {"id": "int_ann", "status": "completed"}}`)

	r, _, err := acc.finish()
	if err != nil {
		t.Fatalf("finish() error = %v", err)
	}
	if len(r.Message.Content) != 1 {
		t.Fatalf("len(content) = %d, want 1", len(r.Message.Content))
	}
	anns, ok := r.Message.Content[0].Metadata["annotations"].([]gi.Annotation)
	if !ok || len(anns) != 1 || anns[0].URLCitation == nil || anns[0].URLCitation.URL == nil || *anns[0].URLCitation.URL != "https://genkit.dev" {
		t.Errorf("annotations = %#v, want url_citation for https://genkit.dev", r.Message.Content[0].Metadata["annotations"])
	}
}

func TestStreamAccumulatorErrors(t *testing.T) {
	acc := newStreamAccumulator()
	var event map[string]any
	_ = json.Unmarshal([]byte(`{"event_type": "error", "error": {"code": "service_unavailable", "message": "overloaded"}}`), &event)
	if _, err := acc.apply(event); !errors.Is(err, status.ErrUnavailable) {
		t.Errorf("error event: error = %v, want UNAVAILABLE", err)
	}

	// Blocked content ends the stream as a blocked response, as it does
	// without streaming.
	acc = newStreamAccumulator()
	applyEvents(t, acc,
		`{"event_type": "interaction.created", "interaction": {"id": "int_1"}}`,
		`{"event_type": "error", "error": {"code": "safety", "message": "blocked for safety"}}`)
	r, _, err := acc.finish()
	if err != nil {
		t.Fatalf("blocked stream: error = %v, want a blocked response", err)
	}
	if r.FinishReason != genkit.FinishReasonBlocked || r.FinishMessage != "blocked for safety" {
		t.Errorf("blocked stream: finish = %q %q, want blocked with the server's message", r.FinishReason, r.FinishMessage)
	}

	// A stream that stops before the interaction completes is retryable.
	acc = newStreamAccumulator()
	applyEvents(t, acc, `{"event_type": "step.start", "index": 0, "step": {"type": "model_output"}}`)
	if _, _, err := acc.finish(); !errors.Is(err, status.ErrUnavailable) {
		t.Errorf("truncated stream: error = %v, want UNAVAILABLE", err)
	}
}
