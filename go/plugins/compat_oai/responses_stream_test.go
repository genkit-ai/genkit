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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
)

func TestResponsesTools(t *testing.T) {
	tool := &genkit.ToolDefinition{Name: "getWeather", Description: "Gets the weather.", InputSchema: map[string]any{"type": "object"}}
	toolTurn := []*genkit.Message{
		genkit.NewUserTextMessage("Weather in Paris?"),
		genkit.NewModelMessage(
			genkit.NewTextPart("Let me check."),
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "getWeather", Ref: "call_1", Input: map[string]any{"city": "Paris"}}),
		),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{
			Name: "getWeather", Ref: "call_1", Output: map[string]any{"sky": "sunny"},
			Content: []*genkit.Part{
				genkit.NewTextPart("Source: met office."),
				genkit.NewMediaPart("image/png", "data:image/png;base64,iVBOR"),
				genkit.NewMediaPart("audio/wav", "data:audio/wav;base64,UklG"),
			},
		})),
	}

	body, _ := requestBody(t, &genkit.ModelRequest{Messages: toolTurn, Tools: []*genkit.ToolDefinition{tool}, ToolChoice: genkit.ToolChoiceRequired}, responses.ResponseNewParams{})
	if got, want := asJSON(t, body["tools"]), `[{"description":"Gets the weather.","name":"getWeather","parameters":{"type":"object"},"strict":false,"type":"function"}]`; got != want {
		t.Errorf("tools =\n%s\nwant\n%s", got, want)
	}
	if body["tool_choice"] != "auto" {
		t.Errorf("tool_choice = %v, want required relaxed to auto after the tool response", body["tool_choice"])
	}
	want := `[` +
		`{"content":[{"text":"Weather in Paris?","type":"input_text"}],"role":"user"},` +
		`{"content":[{"annotations":[],"text":"Let me check.","type":"output_text"}],"role":"assistant","status":"completed","type":"message"},` +
		`{"arguments":"{\"city\":\"Paris\"}","call_id":"call_1","name":"getWeather","type":"function_call"},` +
		`{"call_id":"call_1","output":"{\"sky\":\"sunny\"}\n\nSource: met office.\n\n[audio/wav content omitted: not supported by the model]\n\n[1 media part(s) follow in the next message]","type":"function_call_output"},` +
		`{"content":[{"text":"Media returned by tool \"getWeather\":","type":"input_text"},{"detail":"auto","image_url":"data:image/png;base64,iVBOR","type":"input_image"}],"role":"user"}]`
	if got := asJSON(t, body["input"]); got != want {
		t.Errorf("input =\n%s\nwant\n%s", got, want)
	}

	for _, tt := range []struct {
		name   string
		req    *genkit.ModelRequest
		choice any
	}{
		{"required on the first turn", &genkit.ModelRequest{Messages: toolTurn[:1], Tools: []*genkit.ToolDefinition{tool}, ToolChoice: genkit.ToolChoiceRequired}, "required"},
		{"none", &genkit.ModelRequest{Messages: toolTurn, Tools: []*genkit.ToolDefinition{tool}, ToolChoice: genkit.ToolChoiceNone}, "none"},
		{"unset", &genkit.ModelRequest{Messages: toolTurn[:1], Tools: []*genkit.ToolDefinition{tool}}, nil},
		{"without tools", &genkit.ModelRequest{Messages: toolTurn[:1], ToolChoice: genkit.ToolChoiceRequired}, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body, _ := requestBody(t, tt.req, responses.ResponseNewParams{})
			if got := body["tool_choice"]; got != tt.choice {
				t.Errorf("tool_choice = %v, want %v", got, tt.choice)
			}
		})
	}
}

func TestFromResponseFunctionCalls(t *testing.T) {
	call := `{"type":"function_call","id":"fc_1","call_id":"call_1","name":"getWeather","arguments":"{\"city\":\"Paris\"}","status":"completed"}`
	out, err := fromResponse(decodeResponse(t, `{"status":"completed","output":[
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{\"value\":","annotations":[]}]},`+call+`]}`), true, false)
	if err != nil {
		t.Fatal(err)
	}
	reqs := out.ToolRequests()
	if len(reqs) != 1 || reqs[0].ToolRequest.Name != "getWeather" || reqs[0].ToolRequest.Ref != "call_1" || asJSON(t, reqs[0].ToolRequest.Input) != `{"city":"Paris"}` {
		t.Errorf("ToolRequests() = %+v, want the call", reqs)
	}
	if got := out.Text(); got != `{"value":` {
		t.Errorf("Text() = %q, want the preamble beside a tool call left as sent", got)
	}

	for _, tt := range []struct{ name, raw string }{
		{"cut off by the token cap", `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"getWeather","arguments":"{\"ci","status":"incomplete"}]}`},
		{"arguments not JSON", `{"status":"completed","output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"getWeather","arguments":"not json","status":"completed"}]}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out, err := fromResponse(decodeResponse(t, tt.raw), false, false)
			if err != nil {
				t.Fatal(err)
			}
			if reqs := out.ToolRequests(); len(reqs) != 0 {
				t.Fatalf("ToolRequests() = %+v, want none: Genkit would run a broken call", reqs)
			}
			p := out.Message.Content[0]
			if !p.IsCustom() || asJSON(t, p.Custom) != `{"openai":{"type":"function_call"}}` {
				t.Errorf("part = %+v, want a custom function_call part", p)
			}
			item, _ := p.Metadata["openai"].(map[string]any)["item"].(map[string]any)
			if item["call_id"] != "call_1" || item["type"] != "function_call" {
				t.Errorf("metadata.openai.item = %v, want the item kept", item)
			}
		})
	}
}

// sse formats events as a server-sent event stream.
func sse(events ...string) string {
	var b strings.Builder
	for _, e := range events {
		var head struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal([]byte(e), &head)
		var compact bytes.Buffer
		_ = json.Compact(&compact, []byte(e))
		fmt.Fprintf(&b, "event: %s\ndata: %s\n\n", head.Type, compact.String())
	}
	return b.String()
}

// streamServer starts a Responses model whose server answers every request
// with body, and returns the model and the last request's JSON body.
func streamServer(t *testing.T, body string, streams bool) (*genkit.Model, *map[string]any) {
	t.Helper()
	var last map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &last)
		if streams {
			w.Header().Set("Content-Type", "text/event-stream")
		} else {
			w.Header().Set("Content-Type", "application/json")
		}
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(server.Close)
	o := &OpenAICompatible{Provider: "test", APIKey: "k", BaseURL: server.URL, Opts: []option.RequestOption{option.WithMaxRetries(0)}}
	o.objectSchemaRoot = true // as the openai plugin sets it
	if _, err := o.Init(context.Background()); err != nil {
		t.Fatal(err)
	}
	return newResponsesModel(o, "gpt-5.3-codex", genkit.ModelOptions{}, hooks.ResponsesOptions{NoStreaming: !streams}), &last
}

const completedResponse = `{"type":"response.completed","sequence_number":9,"response":{"id":"resp_1","object":"response","status":"completed","output":[
	{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Thinking."}]},
	{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello there.","annotations":[]}]},
	{"type":"function_call","id":"fc_1","call_id":"call_1","name":"getWeather","arguments":"{\"city\":\"Paris\"}","status":"completed"}],
	"usage":{"input_tokens":3,"output_tokens":5,"total_tokens":8,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":1}}}}`

func TestResponsesStreaming(t *testing.T) {
	m, last := streamServer(t, sse(
		`{"type":"response.created","sequence_number":0,"response":{"id":"resp_1","status":"in_progress","output":[]}}`,
		`{"type":"response.reasoning_summary_text.delta","sequence_number":1,"item_id":"rs_1","output_index":0,"summary_index":0,"delta":"Thinking."}`,
		`{"type":"response.output_text.delta","sequence_number":2,"item_id":"msg_1","output_index":1,"content_index":0,"delta":"Hello "}`,
		`{"type":"response.output_text.delta","sequence_number":3,"item_id":"msg_1","output_index":1,"content_index":0,"delta":"there."}`,
		`{"type":"response.output_item.added","sequence_number":4,"output_index":2,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"getWeather","arguments":"","status":"in_progress"}}`,
		`{"type":"response.function_call_arguments.delta","sequence_number":5,"item_id":"fc_1","output_index":2,"delta":"{\"city\":"}`,
		`{"type":"response.function_call_arguments.delta","sequence_number":6,"item_id":"fc_1","output_index":2,"delta":"\"Paris\"}"}`,
		`{"type":"response.output_item.done","sequence_number":7,"output_index":2,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"getWeather","arguments":"{\"city\":\"Paris\"}","status":"completed"}}`,
		completedResponse,
	), true)

	var chunks []string
	resp, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
		func(_ context.Context, c *genkit.ModelResponseChunk) error {
			for _, p := range c.Content {
				switch {
				case p.IsReasoning():
					chunks = append(chunks, "reasoning:"+p.Text)
				case p.IsToolRequest():
					chunks = append(chunks, fmt.Sprintf("tool:%s:%s:partial=%v", p.ToolRequest.Name, asJSON(t, p.ToolRequest.Input), p.ToolRequest.Partial))
				default:
					chunks = append(chunks, "text:"+p.Text)
				}
			}
			return nil
		})
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if (*last)["stream"] != true {
		t.Errorf("request stream = %v, want true", (*last)["stream"])
	}
	want := []string{
		"reasoning:Thinking.", "text:Hello ", "text:there.",
		`tool:getWeather:{}:partial=true`, `tool:getWeather:{"city":"Paris"}:partial=true`,
	}
	if got := strings.Join(chunks, " | "); got != strings.Join(want, " | ") {
		t.Errorf("chunks =\n%s\nwant\n%s", got, strings.Join(want, " | "))
	}
	if resp.Text() != "Hello there." || len(resp.ToolRequests()) != 1 || resp.ToolRequests()[0].ToolRequest.Partial {
		t.Errorf("response = %q %+v, want the terminal response", resp.Text(), resp.ToolRequests())
	}
	if resp.Usage.OutputTokens != 4 || resp.Usage.ThoughtsTokens != 1 {
		t.Errorf("usage = %+v, want it from the terminal response", resp.Usage)
	}
}

func TestResponsesStreamingWrappedRoot(t *testing.T) {
	events := []string{
		`{"type":"response.output_text.delta","sequence_number":1,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"{\"value\":[\"a\","}`,
		`{"type":"response.output_text.delta","sequence_number":2,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"\"b\"]}"}`,
	}
	output := map[string]any{"type": "array", "items": map[string]any{"type": "string"}}
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}, Output: &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Schema: output}}

	m, _ := streamServer(t, sse(append(events, `{"type":"response.completed","sequence_number":3,"response":{"id":"resp_1","status":"completed","output":[
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{\"value\":[\"a\",\"b\"]}","annotations":[]}]}]}}`)...), true)
	var text strings.Builder
	resp, err := m.Generate(context.Background(), req, func(_ context.Context, c *genkit.ModelResponseChunk) error {
		text.WriteString(c.Text())
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if text.String() != `["a","b"]` || resp.Text() != `["a","b"]` {
		t.Errorf("streamed %q, final %q; want the unwrapped value in both", text.String(), resp.Text())
	}

	// A failed response sends none of the held text before its error: here
	// the start of the reply, which might still be the wrapper.
	held := `{"type":"response.output_text.delta","sequence_number":1,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"{\"va"}`
	m, _ = streamServer(t, sse(append([]string{held}, `{"type":"response.failed","sequence_number":3,"response":{"id":"resp_1","status":"failed","error":{"code":"server_error","message":"oops"},"output":[]}}`)...), true)
	text.Reset()
	_, err = m.Generate(context.Background(), req, func(_ context.Context, c *genkit.ModelResponseChunk) error {
		text.WriteString(c.Text())
		return nil
	})
	if !errors.Is(err, status.ErrInternal) {
		t.Errorf("error = %v, want %v", err, status.ErrInternal)
	}
	if text.String() != "" {
		t.Errorf("streamed %q, want the held text kept back on failure", text.String())
	}
}

// TestResponsesStreamingCommentaryThenAnswer pins that a commentary message
// before the JSON answer leaves the answer's unwrapping on: each output text
// item has its own unwrapper.
func TestResponsesStreamingCommentaryThenAnswer(t *testing.T) {
	output := map[string]any{"type": "array", "items": map[string]any{"type": "string"}}
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}, Output: &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Schema: output}}
	m, _ := streamServer(t, sse(
		`{"type":"response.output_text.delta","sequence_number":1,"item_id":"msg_0","output_index":0,"content_index":0,"delta":"Checking the list."}`,
		`{"type":"response.output_text.delta","sequence_number":2,"item_id":"msg_1","output_index":1,"content_index":0,"delta":"{\"value\":[\"a\","}`,
		`{"type":"response.output_text.delta","sequence_number":3,"item_id":"msg_1","output_index":1,"content_index":0,"delta":"\"b\"]}"}`,
		`{"type":"response.completed","sequence_number":4,"response":{"id":"resp_1","status":"completed","output":[
		{"type":"message","id":"msg_0","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"Checking the list.","annotations":[]}]},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{\"value\":[\"a\",\"b\"]}","annotations":[]}]}]}}`,
	), true)
	var text strings.Builder
	resp, err := m.Generate(context.Background(), req, func(_ context.Context, c *genkit.ModelResponseChunk) error {
		text.WriteString(c.Text())
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if want := `Checking the list.["a","b"]`; text.String() != want || resp.Text() != want {
		t.Errorf("streamed %q, final %q; want %q in both", text.String(), resp.Text(), want)
	}
}

func TestResponsesStreamingErrors(t *testing.T) {
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}
	noop := func(context.Context, *genkit.ModelResponseChunk) error { return nil }
	for _, tt := range []struct {
		name string
		body string
		want *status.Sentinel
	}{
		{"no terminal event", sse(`{"type":"response.output_text.delta","sequence_number":1,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"Hel"}`), status.ErrUnavailable},
		{"error event", sse(`{"type":"error","sequence_number":1,"code":"rate_limit_exceeded","message":"slow down","param":null}`), status.ErrResourceExhausted},
		{"failed response", sse(`{"type":"response.failed","sequence_number":1,"response":{"id":"resp_1","status":"failed","error":{"code":"invalid_prompt","message":"no"},"output":[]}}`), status.ErrInvalidArgument},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m, _ := streamServer(t, tt.body, true)
			if _, err := m.Generate(context.Background(), req, noop); !errors.Is(err, tt.want) {
				t.Errorf("error = %v, want %v", err, tt.want)
			}
		})
	}
}

// TestResponsesNonStreamingModel pins that a model that rejects streaming is
// asked without it and hands a streaming caller the reply as one chunk.
func TestResponsesNonStreamingModel(t *testing.T) {
	m, last := streamServer(t, `{"id":"resp_1","object":"response","status":"completed","output":[
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello.","annotations":[]}]}]}`, false)
	var chunks int
	resp, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
		func(context.Context, *genkit.ModelResponseChunk) error { chunks++; return nil })
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := (*last)["stream"]; ok {
		t.Errorf("request stream = %v, want none", (*last)["stream"])
	}
	if chunks != 1 || resp.Text() != "Hello." {
		t.Errorf("chunks = %d, text = %q; want the reply as one chunk", chunks, resp.Text())
	}
}

// TestResponsesStreamingTextAfterToolCall pins that once a tool call starts,
// later text streams as sent, matching the final response, which leaves text
// beside a tool request unwrapped.
func TestResponsesStreamingTextAfterToolCall(t *testing.T) {
	m, _ := streamServer(t, sse(
		`{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"t","arguments":"","status":"in_progress"}}`,
		`{"type":"response.output_item.done","sequence_number":2,"output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"t","arguments":"{}","status":"completed"}}`,
		`{"type":"response.output_text.delta","sequence_number":3,"item_id":"msg_1","output_index":1,"content_index":0,"delta":"{\"value\":[\"a\"]}"}`,
		`{"type":"response.completed","sequence_number":4,"response":{"id":"resp_1","status":"completed","output":[
			{"type":"function_call","id":"fc_1","call_id":"call_1","name":"t","arguments":"{}","status":"completed"},
			{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{\"value\":[\"a\"]}","annotations":[]}]}]}}`,
	), true)
	req := &genkit.ModelRequest{
		Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")},
		Tools:    []*genkit.ToolDefinition{{Name: "t"}},
		Output:   &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Schema: map[string]any{"type": "array", "items": map[string]any{"type": "string"}}},
	}
	var text strings.Builder
	resp, err := m.Generate(context.Background(), req, func(_ context.Context, c *genkit.ModelResponseChunk) error {
		text.WriteString(c.Text())
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if text.String() != resp.Text() {
		t.Errorf("streamed %q, final %q; want them equal", text.String(), resp.Text())
	}
}

// TestResponsesStreamingTwoCalls pins that parallel calls are tracked apart.
func TestResponsesStreamingTwoCalls(t *testing.T) {
	m, _ := streamServer(t, sse(
		`{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"a","arguments":"","status":"in_progress"}}`,
		`{"type":"response.output_item.added","sequence_number":2,"output_index":1,"item":{"type":"function_call","id":"fc_2","call_id":"call_2","name":"b","arguments":"","status":"in_progress"}}`,
		`{"type":"response.output_item.done","sequence_number":3,"output_index":1,"item":{"type":"function_call","id":"fc_2","call_id":"call_2","name":"b","arguments":"{\"y\":2}","status":"completed"}}`,
		`{"type":"response.output_item.done","sequence_number":4,"output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"a","arguments":"{\"x\":1}","status":"completed"}}`,
		`{"type":"response.completed","sequence_number":5,"response":{"id":"resp_1","status":"completed","output":[
			{"type":"function_call","id":"fc_1","call_id":"call_1","name":"a","arguments":"{\"x\":1}","status":"completed"},
			{"type":"function_call","id":"fc_2","call_id":"call_2","name":"b","arguments":"{\"y\":2}","status":"completed"}]}}`,
	), true)
	var got []string
	resp, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
		func(_ context.Context, c *genkit.ModelResponseChunk) error {
			for _, p := range c.Content {
				got = append(got, p.ToolRequest.Ref+":"+asJSON(t, p.ToolRequest.Input))
			}
			return nil
		})
	if err != nil {
		t.Fatal(err)
	}
	want := `call_1:{} | call_2:{} | call_2:{"y":2} | call_1:{"x":1}`
	if strings.Join(got, " | ") != want {
		t.Errorf("chunks = %s, want %s", strings.Join(got, " | "), want)
	}
	if n := len(resp.ToolRequests()); n != 2 {
		t.Errorf("ToolRequests() = %d, want 2", n)
	}
}

// TestResponsesStreamingNestedErrorEvent pins the status of an error event
// whose fields sit under "error", which the SDK turns into a stream error. An
// unknown or null code is Unknown, as on a flat error event.
func TestResponsesStreamingNestedErrorEvent(t *testing.T) {
	for _, tt := range []struct {
		code string
		want *status.Sentinel
	}{
		{`"rate_limit_exceeded"`, status.ErrResourceExhausted},
		{`"something_new"`, status.ErrUnknown},
		{`null`, status.ErrUnknown},
	} {
		t.Run(tt.code, func(t *testing.T) {
			m, _ := streamServer(t, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"tokens\",\"code\":"+tt.code+",\"message\":\"slow down\"}}\n\n", true)
			_, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
				func(context.Context, *genkit.ModelResponseChunk) error { return nil })
			if !errors.Is(err, tt.want) {
				t.Errorf("error = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestResponsesToolEdgeCases(t *testing.T) {
	strictTool := &genkit.ToolDefinition{Name: "strict", InputSchema: map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}, "required": []any{"a"}}, Metadata: map[string]any{"strict": true}}
	bare := &genkit.ToolDefinition{Name: "bare"}
	msgs := []*genkit.Message{
		genkit.NewUserTextMessage("go"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "bare"})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "bare", Output: "done"})),
	}
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: msgs, Tools: []*genkit.ToolDefinition{strictTool, bare}}, responses.ResponseNewParams{})
	wantTools := `[{"name":"strict","parameters":{"additionalProperties":false,"properties":{"a":{"type":"string"}},"required":["a"],"type":"object"},"strict":true,"type":"function"},` +
		`{"name":"bare","parameters":{"properties":{},"type":"object"},"strict":false,"type":"function"}]`
	if got := asJSON(t, body["tools"]); got != wantTools {
		t.Errorf("tools =\n%s\nwant\n%s", got, wantTools)
	}
	input := asJSON(t, body["input"])
	if !strings.Contains(input, `"arguments":"{}","call_id":"bare"`) || !strings.Contains(input, `"call_id":"bare","output":"done"`) {
		t.Errorf("input = %s, want a missing ref to fall back to the tool name on both sides", input)
	}

	out, err := fromResponse(decodeResponse(t, `{"status":"completed","output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"bare","arguments":"null","status":"completed"}]}`), false, false)
	if err != nil {
		t.Fatal(err)
	}
	if reqs := out.ToolRequests(); len(reqs) != 1 {
		t.Errorf("ToolRequests() = %+v, want arguments of null read as no arguments", reqs)
	}
}

// TestResponsesParallelToolMedia pins that media from parallel tools, in
// consecutive tool messages, follows all their outputs in one user message.
func TestResponsesParallelToolMedia(t *testing.T) {
	tool := &genkit.ToolDefinition{Name: "snap", InputSchema: map[string]any{"type": "object"}}
	img := genkit.NewMediaPart("image/png", "data:image/png;base64,iVBOR")
	msgs := []*genkit.Message{
		genkit.NewUserTextMessage("Two snaps."),
		genkit.NewModelMessage(
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "snap", Ref: "c1"}),
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "snap", Ref: "c2"})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "snap", Ref: "c1", Output: "a", Content: []*genkit.Part{img}})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "snap", Ref: "c2", Output: "b", Content: []*genkit.Part{img}})),
	}
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: msgs, Tools: []*genkit.ToolDefinition{tool}}, responses.ResponseNewParams{})
	var types []string
	for _, item := range body["input"].([]any) {
		m := item.(map[string]any)
		types = append(types, fmt.Sprint(m["type"], m["role"]))
	}
	if got := strings.Join(types, ","); got != "<nil>user,function_call<nil>,function_call<nil>,function_call_output<nil>,function_call_output<nil>,<nil>user" {
		t.Errorf("input items = %s, want both outputs, then one user message with the media", got)
	}
}

func TestResponsesToolEdgeErrors(t *testing.T) {
	tool := &genkit.ToolDefinition{Name: "t", InputSchema: map[string]any{"type": "object"}}
	bad := []*genkit.Message{
		genkit.NewUserTextMessage("go"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "t", Ref: "c1", Input: map[string]any{"f": func() {}}})),
	}
	if _, _, err := toResponsesRequest("gpt-5.3-codex", &genkit.ModelRequest{Messages: bad}, responses.ResponseNewParams{}, requestOptions{objectSchemaRoot: true, media: true}); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("unmarshalable tool input: error = %v, want %v", err, status.ErrInvalidArgument)
	}
	_, _, err := toResponsesRequest("gpt-5.3-codex", &genkit.ModelRequest{Messages: bad[:1], Tools: []*genkit.ToolDefinition{tool}, ToolChoice: "sometimes"}, responses.ResponseNewParams{}, requestOptions{objectSchemaRoot: true, media: true})
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("unknown tool choice: error = %v, want %v", err, status.ErrInvalidArgument)
	}
	_, _, err = toResponsesRequest("gpt-5.3-codex", &genkit.ModelRequest{Messages: bad[:1], ToolChoice: "sometimes"}, responses.ResponseNewParams{}, requestOptions{objectSchemaRoot: true, media: true})
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("unknown tool choice without tools: error = %v, want %v", err, status.ErrInvalidArgument)
	}
}

// TestResponsesToolMediaForTextOnlyModel pins that a model that reads no
// media gets a note in place of the media a tool returns.
func TestResponsesToolMediaForTextOnlyModel(t *testing.T) {
	msgs := []*genkit.Message{
		genkit.NewUserTextMessage("snap"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "snap", Ref: "c1"})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "snap", Ref: "c1", Output: "a",
			Content: []*genkit.Part{genkit.NewMediaPart("image/png", "data:image/png;base64,iVBOR")}})),
	}
	params, _, err := toResponsesRequest("gpt-5.3-codex", &genkit.ModelRequest{Messages: msgs}, responses.ResponseNewParams{}, requestOptions{objectSchemaRoot: true})
	if err != nil {
		t.Fatal(err)
	}
	got := asJSON(t, params.Input)
	if strings.Contains(got, "input_image") || !strings.Contains(got, "content omitted") {
		t.Errorf("input = %s, want a note instead of the image", got)
	}
}

// TestResponsesStreamingCutOffCall pins that a call cut off by the token cap
// streams no second partial request with arguments it never finished.
func TestResponsesStreamingCutOffCall(t *testing.T) {
	m, _ := streamServer(t, sse(
		`{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"t","arguments":"","status":"in_progress"}}`,
		`{"type":"response.output_item.done","sequence_number":2,"output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"t","arguments":"{\"a\":","status":"incomplete"}}`,
		`{"type":"response.incomplete","sequence_number":3,"response":{"id":"resp_1","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[
			{"type":"function_call","id":"fc_1","call_id":"call_1","name":"t","arguments":"{\"a\":","status":"incomplete"}]}}`,
	), true)
	var chunks int
	resp, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
		func(context.Context, *genkit.ModelResponseChunk) error { chunks++; return nil })
	if err != nil {
		t.Fatal(err)
	}
	if chunks != 1 || resp.FinishReason != genkit.FinishReasonLength || len(resp.ToolRequests()) != 0 {
		t.Errorf("chunks = %d, finish = %v, tool requests = %d; want only the start streamed and no request run", chunks, resp.FinishReason, len(resp.ToolRequests()))
	}
}

func TestPartialToolRequestNullArguments(t *testing.T) {
	p := partialToolRequest(&streamedCall{name: "t", ref: "c1"}, "null")
	if got := asJSON(t, p.ToolRequest.Input); got != "{}" {
		t.Errorf("input = %s, want {}", got)
	}
}

// TestResponsesStreamingLargeImage pins that a generated image larger than
// the 1 MiB event cap of openai-go before v1.9.0 streams: the image arrives
// base64-encoded in a single event.
func TestResponsesStreamingLargeImage(t *testing.T) {
	result := strings.Repeat("A", 3<<20)
	item := `{"type":"image_generation_call","id":"ig_1","status":"completed","output_format":"png","result":"` + result + `"}`
	m, _ := streamServer(t, sse(
		`{"type":"response.output_item.done","sequence_number":1,"output_index":0,"item":`+item+`}`,
		`{"type":"response.completed","sequence_number":2,"response":{"id":"resp_1","status":"completed","output":[`+item+`]}}`,
	), true)
	var images int
	resp, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("draw")}},
		func(_ context.Context, c *genkit.ModelResponseChunk) error {
			for _, p := range c.Content {
				if p.IsMedia() {
					images++
				}
			}
			return nil
		})
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if images != 1 || len(resp.Message.Content) != 1 || !resp.Message.Content[0].IsMedia() {
		t.Errorf("streamed %d images, final %v; want the image in both", images, resp.Message.Content)
	}
}

// TestNonStreamingChunkIsACopy pins that changing the one chunk a model that
// does not stream sends leaves the final message alone.
func TestNonStreamingChunkIsACopy(t *testing.T) {
	m, _ := streamServer(t, `{"id":"resp_1","object":"response","status":"completed","output":[
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello.","annotations":[]}]}]}`, false)
	resp, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
		func(_ context.Context, c *genkit.ModelResponseChunk) error {
			c.Content[0].Text = "changed"
			return nil
		})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "Hello." {
		t.Errorf("Text() = %q, want the final message unchanged by the chunk's consumer", resp.Text())
	}
}
