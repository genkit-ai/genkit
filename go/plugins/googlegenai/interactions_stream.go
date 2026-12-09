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
	"context"
	"encoding/json"
	"fmt"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
	gi "google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/types/stream"
)

// readInteractionStream reads an Interactions event stream to its end. It
// streams text, thought summaries and media as their deltas arrive, the
// steps of server-side tools when each step ends, and function calls when
// the interaction ends, since only then is it known which calls are Genkit's
// to run. The final response is built from the steps the events assembled.
//
// The stream is read from each event's JSON rather than the SDK's typed
// events, so a step the plugin sends back verbatim keeps every field the
// server sent.
func readInteractionStream(ctx context.Context, es *stream.EventStream[gi.InteractionSSEStreamEvent], cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
	defer es.Close()
	acc := newStreamAccumulator()
	for es.Next() {
		var frame struct {
			Data json.RawMessage `json:"data"`
		}
		if err := json.Unmarshal(es.RawValue(), &frame); err != nil {
			return nil, status.Errorf(status.ErrInternal, "decoding an Interactions stream event: %v", err)
		}
		if len(frame.Data) == 0 {
			continue
		}
		var event map[string]any
		if err := json.Unmarshal(frame.Data, &event); err != nil {
			// The stream ends with a "[DONE]" sentinel that is not JSON.
			continue
		}
		parts, err := acc.apply(event)
		if err != nil {
			return nil, err
		}
		if len(parts) > 0 {
			if err := cb(ctx, &genkit.ModelResponseChunk{Role: genkit.RoleModel, Content: parts}); err != nil {
				return nil, err
			}
		}
		// Blocked content ends the interaction. What the server sends
		// after it, or how it closes the stream, changes nothing.
		if len(acc.blocked) > 0 {
			break
		}
	}
	if err := es.Err(); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("model stream: %w", err)
	}

	r, functionParts, err := acc.finish()
	if err != nil {
		return nil, err
	}
	if len(functionParts) > 0 {
		if err := cb(ctx, &genkit.ModelResponseChunk{Role: genkit.RoleModel, Content: functionParts}); err != nil {
			return nil, err
		}
	}
	return r, nil
}

// streamStep is a step being assembled from stream events.
type streamStep struct {
	raw  map[string]any
	args strings.Builder // function call arguments, which arrive as JSON text
}

// streamAccumulator assembles the steps and the final state of an
// interaction from its stream events. With automatic continuation, the SDK
// yields the events of every continuation hop in turn; each hop numbers its
// steps from zero and ends with its own completion event.
type streamAccumulator struct {
	steps    []*streamStep
	open     map[int]*streamStep // the current hop's steps by index
	final    map[string]any      // the last interaction.completed interaction
	blocked  []gi.Error          // the error event that reported blocked content
	usage    gi.Usage            // summed across hops
	sawUsage bool
	id       string
}

func newStreamAccumulator() *streamAccumulator {
	return &streamAccumulator{open: map[int]*streamStep{}}
}

// apply folds one event into the accumulated state and returns the parts to
// stream for it.
func (a *streamAccumulator) apply(event map[string]any) ([]*genkit.Part, error) {
	switch event["event_type"] {
	case "interaction.created":
		a.open = map[int]*streamStep{}
		a.noteID(event["interaction"])

	case "interaction.status_update":
		if id, _ := event["interaction_id"].(string); id != "" {
			a.id = id
		}

	case "step.start":
		raw, _ := event["step"].(map[string]any)
		if raw == nil {
			raw = map[string]any{}
		}
		s := &streamStep{raw: raw}
		a.steps = append(a.steps, s)
		a.open[eventIndex(event)] = s
		return startParts(raw), nil

	case "step.delta":
		s := a.open[eventIndex(event)]
		delta, _ := event["delta"].(map[string]any)
		if s == nil || delta == nil {
			return nil, nil
		}
		return s.applyDelta(delta), nil

	case "step.stop":
		s := a.open[eventIndex(event)]
		if s == nil {
			return nil, nil
		}
		if err := s.finishArgs(); err != nil {
			return nil, err
		}
		switch s.raw["type"] {
		case "model_output", "thought", "user_input", "function_call", "function_result":
			// Content streamed with its deltas; function steps wait for
			// the end of the interaction.
			return nil, nil
		}
		st, err := s.step()
		if err != nil {
			return nil, err
		}
		return stepParts(st, nil)

	case "interaction.completed":
		in, _ := event["interaction"].(map[string]any)
		if in == nil {
			return nil, nil
		}
		a.noteID(in)
		if err := a.addUsage(in["usage"]); err != nil {
			return nil, err
		}
		a.final = in

	case "error":
		e, _ := event["error"].(map[string]any)
		code, _ := e["code"].(string)
		msg, _ := e["message"].(string)
		// Blocked content is a blocked response, as it is without
		// streaming, not an error.
		if interactionBlockedCodes[normalizeInteractionCode(code)] {
			a.blocked = append(a.blocked, gi.Error{Code: &code, Message: &msg})
			return nil, nil
		}
		name := statusForInteractionCode(code)
		if name == "" {
			name = status.Unknown
		}
		return nil, status.Errorf(status.Base(name), "Interactions stream error: [%s] %s", code, msg)
	}
	return nil, nil
}

func (a *streamAccumulator) noteID(v any) {
	in, _ := v.(map[string]any)
	if id, _ := in["id"].(string); id != "" {
		a.id = id
	}
}

// addUsage adds one hop's usage to the total.
func (a *streamAccumulator) addUsage(v any) error {
	if v == nil {
		return nil
	}
	var u gi.Usage
	if err := remarshal(v, &u); err != nil {
		return status.Errorf(status.ErrInternal, "decoding Interactions usage: %v", err)
	}
	a.sawUsage = true
	for _, f := range []struct{ dst, src **int }{
		{&a.usage.TotalInputTokens, &u.TotalInputTokens},
		{&a.usage.TotalOutputTokens, &u.TotalOutputTokens},
		{&a.usage.TotalThoughtTokens, &u.TotalThoughtTokens},
		{&a.usage.TotalCachedTokens, &u.TotalCachedTokens},
		{&a.usage.TotalToolUseTokens, &u.TotalToolUseTokens},
		{&a.usage.TotalTokens, &u.TotalTokens},
	} {
		if *f.src != nil {
			n := derefInt(*f.dst) + **f.src
			*f.dst = &n
		}
	}
	return nil
}

// finish builds the final response, and returns separately the parts of the
// function steps, which stream only now.
func (a *streamAccumulator) finish() (*genkit.ModelResponse, []*genkit.Part, error) {
	if a.final == nil {
		if len(a.blocked) > 0 {
			in := gi.Interaction{Status: gi.InteractionStatusFailed, Errors: a.blocked}
			if a.id != "" {
				in.ID = &a.id
			}
			if a.sawUsage {
				in.Usage = &a.usage
			}
			r, err := fromInteraction(&in, nil)
			return r, nil, err
		}
		return nil, nil, status.Errorf(status.ErrUnavailable, "the Interactions stream ended before the interaction completed")
	}
	var in gi.Interaction
	if err := remarshal(a.final, &in); err != nil {
		return nil, nil, status.Errorf(status.ErrInternal, "decoding the completed interaction: %v", err)
	}
	if a.id != "" {
		in.ID = &a.id
	}
	if a.sawUsage {
		in.Usage = &a.usage
	}
	steps := make([]step, 0, len(a.steps))
	for _, s := range a.steps {
		if err := s.finishArgs(); err != nil {
			return nil, nil, err
		}
		st, err := s.step()
		if err != nil {
			return nil, nil, err
		}
		steps = append(steps, st)
		in.Steps = append(in.Steps, st.typed)
	}

	r, err := fromInteraction(&in, steps)
	if err != nil {
		return nil, nil, err
	}
	pending := pendingFunctionCalls(steps, in.Status)
	var functionParts []*genkit.Part
	for _, s := range steps {
		if s.typed.FunctionCallStep == nil && s.typed.FunctionResultStep == nil {
			continue
		}
		parts, err := stepParts(s, pending)
		if err != nil {
			return nil, nil, err
		}
		functionParts = append(functionParts, parts...)
	}
	return r, functionParts, nil
}

// step decodes the assembled step.
func (s *streamStep) step() (step, error) {
	var t gi.Step
	if err := remarshal(s.raw, &t); err != nil {
		return step{}, status.Errorf(status.ErrInternal, "decoding a streamed %v step: %v", s.raw["type"], err)
	}
	return step{typed: t, raw: s.raw}, nil
}

// finishArgs parses the function call arguments the deltas spelled out.
func (s *streamStep) finishArgs() error {
	if s.args.Len() == 0 {
		return nil
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(s.args.String()), &args); err != nil {
		return status.Errorf(status.ErrInternal, "decoding streamed arguments of function %v: %v", s.raw["name"], err)
	}
	s.raw["arguments"] = args
	s.args.Reset()
	return nil
}

// applyDelta folds a delta into the step and returns the parts to stream.
func (s *streamStep) applyDelta(delta map[string]any) []*genkit.Part {
	kind, _ := delta["type"].(string)
	switch kind {
	case "text":
		text, _ := delta["text"].(string)
		s.appendText(text)
		if text == "" {
			return nil
		}
		return []*genkit.Part{genkit.NewTextPart(text)}

	case "image", "audio", "video", "document":
		c := withoutType(delta)
		c["type"] = kind
		s.raw["content"] = append(contentList(s.raw["content"]), c)
		var content gi.Content
		if err := remarshal(c, &content); err != nil {
			return nil
		}
		if p := fromInteractionContent(content); p != nil {
			return []*genkit.Part{p}
		}

	case "text_annotation_delta":
		items := contentList(s.raw["content"])
		if n := len(items); n > 0 && items[n-1]["type"] == "text" {
			anns, _ := items[n-1]["annotations"].([]any)
			more, _ := delta["annotations"].([]any)
			items[n-1]["annotations"] = append(anns, more...)
		}

	case "thought_summary":
		c, _ := delta["content"].(map[string]any)
		if c == nil {
			return nil
		}
		summary := contentList(s.raw["summary"])
		text, isText := c["text"].(string)
		if n := len(summary); isText && n > 0 && summary[n-1]["type"] == "text" {
			prev, _ := summary[n-1]["text"].(string)
			summary[n-1]["text"] = prev + text
		} else {
			summary = append(summary, c)
		}
		s.raw["summary"] = summary
		if isText && text != "" {
			return []*genkit.Part{genkit.NewReasoningPart(text, nil)}
		}

	case "thought_signature":
		if sig, _ := delta["signature"].(string); sig != "" {
			s.raw["signature"] = sig
		}

	case "arguments_delta":
		if args, _ := delta["arguments"].(string); args != "" {
			s.args.WriteString(args)
		}

	default:
		// Server-side tool steps send their ids at the start and the rest
		// of their fields in a delta of their own type.
		for k, v := range withoutType(delta) {
			s.raw[k] = v
		}
	}
	return nil
}

// appendText adds streamed text to the step's last text block, or starts one.
func (s *streamStep) appendText(text string) {
	items := contentList(s.raw["content"])
	if n := len(items); n > 0 && items[n-1]["type"] == "text" {
		prev, _ := items[n-1]["text"].(string)
		items[n-1]["text"] = prev + text
	} else {
		items = append(items, map[string]any{"type": "text", "text": text})
	}
	s.raw["content"] = items
}

// startParts returns the parts to stream for content a step starts with.
func startParts(raw map[string]any) []*genkit.Part {
	if raw["type"] != "model_output" {
		return nil
	}
	var parts []*genkit.Part
	for _, c := range contentList(raw["content"]) {
		var content gi.Content
		if err := remarshal(c, &content); err != nil {
			continue
		}
		if p := fromInteractionContent(content); p != nil {
			parts = append(parts, p)
		}
	}
	return parts
}

// contentList normalizes a JSON array of objects, as decoded into any or
// built up by the accumulator, into a slice of maps.
func contentList(v any) []map[string]any {
	switch v := v.(type) {
	case []map[string]any:
		return v
	case []any:
		out := make([]map[string]any, 0, len(v))
		for _, e := range v {
			if m, ok := e.(map[string]any); ok {
				out = append(out, m)
			}
		}
		return out
	}
	return nil
}

func withoutType(m map[string]any) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		if k != "type" {
			out[k] = v
		}
	}
	return out
}

func eventIndex(event map[string]any) int {
	n, _ := event["index"].(float64)
	return int(n)
}

// remarshal decodes v, a value decoded from JSON, into dst.
func remarshal(v any, dst any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, dst)
}
