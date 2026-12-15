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

package compat_oai

import (
	"context"
	"encoding/json"
	"strings"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/responses"
)

// streamResponse sends params as a streaming request and passes the caller a
// chunk for each event with content: text, reasoning summaries, and tool
// requests, marked partial, when a call starts and once its arguments are
// complete. The response comes from the terminal event (completed,
// incomplete or failed); a stream that ends without one fails as
// Unavailable, or with the context's error if the context ended it.
func streamResponse(ctx context.Context, o *OpenAICompatible, params responses.ResponseNewParams, wrapped bool, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
	// Marked as streaming so the SSE filter drops keep-alives whatever the
	// response's Content-Type, as the chat stream does.
	stream := o.client.Responses.NewStreaming(withStreamingRequest(ctx), params)
	defer stream.Close()

	s := &responsesStream{calls: map[int64]*streamedCall{}, wrapped: wrapped}
	var terminal *responses.Response
	for stream.Next() {
		event := stream.Current()
		if err := streamErrorEvent(event); err != nil {
			return nil, err
		}
		switch event.Type {
		case "response.completed", "response.incomplete", "response.failed":
			resp := event.Response
			terminal = &resp
		}
		if parts := s.parts(event); len(parts) > 0 {
			if err := cb(ctx, &genkit.ModelResponseChunk{Role: genkit.RoleModel, Content: parts}); err != nil {
				return nil, err
			}
		}
		if terminal != nil {
			// Nothing follows the terminal event; a server that held the
			// connection open would otherwise block the reply.
			break
		}
	}
	if err := stream.Err(); err != nil {
		return nil, responsesStreamError(err, o.ClassifyError)
	}
	if terminal == nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return nil, status.Errorf(status.ErrUnavailable, "the OpenAI Responses API stream ended before the response completed")
	}
	// The terminal response is converted before held text is let go, so a
	// failed response sends none of it.
	out, err := fromResponse(terminal, wrapped, params.Store.Value)
	if err != nil {
		return nil, err
	}
	if s.unwrapper != nil {
		if rest := s.unwrapper.flush(out.FinishReason == genkit.FinishReasonLength); rest != "" {
			if err := cb(ctx, &genkit.ModelResponseChunk{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewTextPart(rest)}}); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// responsesStreamError classifies an error that ended a Responses stream.
// The SDK turns an event whose data holds an "error" object into a stream
// error carrying that object, whose code is a Responses error code such as
// rate_limit_exceeded rather than a status name, so it is mapped as a failed
// response's code is.
func responsesStreamError(err error, classify func(*openai.Error) status.Name) error {
	wrapped := wrapStreamError(err, classify)
	if _, classified := status.Classified(wrapped); classified {
		return wrapped
	}
	message := err.Error()
	if brace := strings.IndexByte(message, '{'); brace >= 0 {
		obj := extractErrorObject(message[brace:])
		if nested, ok := obj["error"].(map[string]any); ok {
			obj = nested
		}
		_, hasCode := obj["code"]
		_, hasMessage := obj["message"]
		if hasCode || hasMessage {
			// An unknown or null code is Unknown, as on a flat error event.
			code, _ := obj["code"].(string)
			return status.Errorf(failureStatus(code), "stream error: %w", err)
		}
	}
	return wrapped
}

// streamErrorEvent is the error an error event reports, or nil for any other
// event. The SDK decodes an SSE event named "error" as {"event", "data"}, so
// its fields arrive under data rather than on the event itself.
func streamErrorEvent(event responses.ResponseStreamEventUnion) error {
	var e struct {
		Type  string `json:"type"`
		Event string `json:"event"`
		Data  struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"data"`
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	if event.Type != "error" && event.Type != "" {
		return nil
	}
	if err := json.Unmarshal([]byte(event.RawJSON()), &e); err != nil || (e.Type != "error" && e.Event != "error") {
		return nil
	}
	if e.Event == "error" {
		e.Code, e.Message = e.Data.Code, e.Data.Message
	}
	if e.Code == "" {
		return status.Errorf(status.ErrUnknown, "OpenAI Responses API stream failed: %s", e.Message)
	}
	return status.Errorf(failureStatus(e.Code), "OpenAI Responses API request failed (%s): %s", e.Code, e.Message)
}

// responsesStream is the state of one Responses stream.
type responsesStream struct {
	// calls are the function calls streamed so far, by output index.
	calls map[int64]*streamedCall
	// wrapped reports whether the schema root went out wrapped in an object.
	wrapped bool
	// unwrapper unwraps the text deltas of the current output text item, one
	// per item: a model may send a commentary message before the answer.
	// It is nil before the first text item, and once a tool call starts.
	unwrapper *streamUnwrapper
	// textIndex is the output index of the text item unwrapper serves.
	textIndex int64
	// toolCalled reports whether a tool call has started: text beside one is
	// a preamble, and is not unwrapped.
	toolCalled bool
}

// streamedCall is a function call being streamed.
type streamedCall struct {
	name, ref string
	// sent reports whether the complete call has gone out.
	sent bool
}

// parts converts one stream event into the parts of a chunk. Refusals,
// annotations and other progress events give none: the terminal response
// carries them.
func (s *responsesStream) parts(event responses.ResponseStreamEventUnion) []*genkit.Part {
	switch event.Type {
	case "response.output_text.delta":
		e := event.AsResponseOutputTextDelta()
		text := e.Delta
		var parts []*genkit.Part
		if s.wrapped && !s.toolCalled && (s.unwrapper == nil || e.OutputIndex != s.textIndex) {
			// A new text item: the last one is complete.
			if s.unwrapper != nil {
				if rest := s.unwrapper.flush(false); rest != "" {
					parts = append(parts, genkit.NewTextPart(rest))
				}
			}
			s.unwrapper, s.textIndex = &streamUnwrapper{}, e.OutputIndex
		}
		if s.unwrapper != nil {
			text = s.unwrapper.push(text)
		}
		if text != "" {
			parts = append(parts, genkit.NewTextPart(text))
		}
		return parts
	case "response.reasoning_summary_text.delta":
		if delta := event.AsResponseReasoningSummaryTextDelta().Delta; delta != "" {
			return []*genkit.Part{genkit.NewReasoningPart(delta, nil)}
		}
	case "response.output_item.added":
		e := event.AsResponseOutputItemAdded()
		if e.Item.Type != "function_call" {
			return nil
		}
		call := &streamedCall{name: e.Item.Name, ref: e.Item.CallID}
		s.calls[e.OutputIndex] = call
		var parts []*genkit.Part
		// Text beside a tool call is a preamble, so held text goes out as
		// it was sent, and the rest of the reply is not unwrapped.
		s.toolCalled = true
		if s.unwrapper != nil {
			if rest := s.unwrapper.passThrough(); rest != "" {
				parts = append(parts, genkit.NewTextPart(rest))
			}
			s.unwrapper = nil
		}
		return append(parts, partialToolRequest(call, e.Item.Arguments))
	case "response.output_item.done":
		e := event.AsResponseOutputItemDone()
		if e.Item.Type == "image_generation_call" && e.Item.Result != "" {
			if item, err := rawItem(e.Item.RawJSON()); err == nil {
				return []*genkit.Part{imagePart(item)}
			}
			return nil
		}
		call := s.calls[e.OutputIndex]
		// A call cut off by the token cap has incomplete arguments, and the
		// final response turns it into a custom part, not a tool request.
		if e.Item.Type != "function_call" || call == nil || call.sent ||
			(e.Item.Status != "" && e.Item.Status != "completed") {
			return nil
		}
		call.sent = true
		return []*genkit.Part{partialToolRequest(call, e.Item.Arguments)}
	}
	return nil
}

// partialToolRequest is a partial tool request for call with the arguments
// received so far: their value once they are complete JSON, else an empty
// object.
func partialToolRequest(call *streamedCall, args string) *genkit.Part {
	var input any = map[string]any{}
	if args != "" {
		var v any
		if err := json.Unmarshal([]byte(args), &v); err == nil && v != nil {
			input = v
		}
	}
	return genkit.NewToolRequestPart(&genkit.ToolRequest{Name: call.name, Ref: call.ref, Input: input, Partial: true})
}
