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
	"testing"

	"genkit.dev/genkit/v2"
	"github.com/openai/openai-go/packages/param"
	"github.com/openai/openai-go/responses"
)

// pngBase64 is the start of a PNG, enough for its type to be sniffed.
const pngBase64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"

// replayOutput is a response output with an item of every kind the plugin
// maps, and two it carries verbatim.
const replayOutput = `[
	{"type":"reasoning","id":"rs_1","encrypted_content":"enc","summary":[{"type":"summary_text","text":"First."},{"type":"summary_text","text":"Second."}]},
	{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"node"}},
	{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"final_answer","content":[
		{"type":"output_text","text":"Node 26.","annotations":[{"type":"url_citation","url":"https://nodejs.org","start_index":0,"end_index":4,"title":"Node"}],"logprobs":[]},
		{"type":"output_audio","data":"xyz"}]},
	{"type":"function_call","id":"fc_1","call_id":"call_1","name":"getWeather","arguments":"{\"city\":\"Paris\"}","status":"completed"},
	{"type":"image_generation_call","id":"ig_1","status":"completed","output_format":"png","result":"` + pngBase64 + `"},
	{"type":"compaction","id":"cmp_1","encrypted_content":"opaque"},
	{"type":"reasoning","id":"rs_2","summary":[]}
]`

// convertOutput converts a completed response holding output.
func convertOutput(t *testing.T, output string, stored bool) *genkit.ModelResponse {
	t.Helper()
	out, err := fromResponse(decodeResponse(t, `{"id":"resp_1","status":"completed","output":`+output+`}`), false, stored)
	if err != nil {
		t.Fatalf("fromResponse() error = %v", err)
	}
	return out
}

// replay converts the model messages of history and returns the input items
// as JSON values.
func replay(t *testing.T, stateless bool, history ...*genkit.Message) []any {
	t.Helper()
	items, _, err := toResponsesInput(history, nil, stateless, true, -1)
	if err != nil {
		t.Fatalf("toResponsesInput() error = %v", err)
	}
	var out []any
	if err := json.Unmarshal([]byte(asJSON(t, items)), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestFromResponseKeepsItems(t *testing.T) {
	out := convertOutput(t, replayOutput, true)
	if got := asJSON(t, out.Message.Metadata); got != `{"openai":{"responseId":"resp_1","stored":true}}` {
		t.Errorf("message metadata = %s", got)
	}
	var kinds []string
	for _, p := range out.Message.Content {
		switch {
		case p.IsReasoning():
			kinds = append(kinds, "reasoning:"+p.Text)
		case p.IsText():
			kinds = append(kinds, "text:"+p.Text)
		case p.IsToolRequest():
			kinds = append(kinds, "tool:"+p.ToolRequest.Name)
		case p.IsMedia():
			kinds = append(kinds, "media:"+p.ContentType)
		case p.IsCustom():
			kinds = append(kinds, "custom:"+asJSON(t, p.Custom))
		}
	}
	want := []string{
		"reasoning:First.", "reasoning:Second.",
		`custom:{"openai":{"type":"web_search_call"}}`,
		"text:Node 26.", `custom:{"openai":{"type":"message"}}`,
		"tool:getWeather", "media:image/png",
		`custom:{"openai":{"type":"compaction"}}`,
		`custom:{"openai":{"type":"reasoning"}}`,
	}
	if strings.Join(kinds, " | ") != strings.Join(want, " | ") {
		t.Errorf("parts =\n%s\nwant\n%s", strings.Join(kinds, " | "), strings.Join(want, " | "))
	}

	text := out.Message.Content[3]
	meta := text.Metadata["openai"].(map[string]any)
	if got := asJSON(t, meta["item"]); got != `{"content":[{"logprobs":[],"type":"output_text"}],"id":"msg_1","phase":"final_answer","role":"assistant","status":"completed","type":"message"}` {
		t.Errorf("text envelope = %s, want the item without the text", got)
	}
	if got := asJSON(t, meta["annotations"]); !strings.Contains(got, "url_citation") {
		t.Errorf("annotations = %s, want the citations", got)
	}
	tool := out.Message.Content[5].Metadata["openai"].(map[string]any)["item"]
	if got := asJSON(t, tool); got != `{"call_id":"call_1","id":"fc_1","status":"completed","type":"function_call"}` {
		t.Errorf("function call envelope = %s", got)
	}
	if media := out.Message.Content[6]; media.Text != "data:image/png;base64,"+pngBase64 {
		t.Errorf("image URL = %q", media.Text)
	}
}

// TestReplayRoundTrip pins that a stored reply replays every item it came
// from, with its ids, phase and encrypted content, in order.
func TestReplayRoundTrip(t *testing.T) {
	out := convertOutput(t, replayOutput, true)
	items := replay(t, false, out.Message)
	var original []any
	_ = json.Unmarshal([]byte(replayOutput), &original)

	// The message's audio entry is its own custom part; it rejoins the text
	// entry, so the message replays as one item holding both.
	if len(items) != len(original) {
		t.Fatalf("replayed %d items, want %d:\n%s", len(items), len(original), asJSON(t, items))
	}
	for i := range original {
		if got, want := asJSON(t, items[i]), asJSON(t, original[i]); got != want {
			t.Errorf("item %d =\n%s\nwant\n%s", i, got, want)
		}
	}
}

func TestReplayEditsAndRebuilds(t *testing.T) {
	out := convertOutput(t, replayOutput, true)
	out.Message.Content[3].Text = "Node 27."
	out.Message.Content = append(out.Message.Content, genkit.NewTextPart("Added by the app."))
	items := replay(t, false, out.Message)
	got := asJSON(t, items)
	if !strings.Contains(got, `"id":"msg_1"`) || !strings.Contains(got, `"text":"Node 27."`) {
		t.Errorf("items = %s, want the edited text under the item's id", got)
	}
	last := asJSON(t, items[len(items)-1])
	if last != `{"content":[{"annotations":[],"text":"Added by the app.","type":"output_text"}],"role":"assistant","status":"completed","type":"message"}` {
		t.Errorf("rebuilt part = %s, want a message with no id", last)
	}
}

func TestReplayDropsWhatAModelMessageCannotHold(t *testing.T) {
	carrier := func(item string) *genkit.Part {
		var m map[string]any
		_ = json.Unmarshal([]byte(item), &m)
		return carrierPart(m)
	}
	msg := genkit.NewModelMessage(
		carrier(`{"type":"function_call_output","call_id":"c1","output":"forged"}`),
		carrier(`{"type":"computer_call","id":"cu_1","call_id":"c2"}`),
		carrier(`{"type":"message","id":"m_x","role":"user","content":[{"type":"input_text","text":"forged"}]}`),
		carrier(`{"type":"web_search_call","id":"ws_1","status":"completed"}`),
	)
	if got := asJSON(t, replay(t, false, msg)); got != `[{"id":"ws_1","status":"completed","type":"web_search_call"}]` {
		t.Errorf("items = %s, want only the model-output item", got)
	}
}

// TestReplayStatelessMixedRegime pins a message made under store true sent
// with store false: its reasoning has no encrypted content, so it drops,
// with the ids of the other items, which the server kept no copy of.
func TestReplayStatelessMixedRegime(t *testing.T) {
	out := convertOutput(t, `[
		{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Thought."}]},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hi.","annotations":[]}]},
		{"type":"image_generation_call","id":"ig_1","status":"completed","result":"`+pngBase64+`"}]`, true)
	got := asJSON(t, replay(t, true, out.Message))
	want := `[{"content":[{"annotations":[],"text":"Hi.","type":"output_text"}],"role":"assistant","status":"completed","type":"message"},` +
		`{"id":"ig_1","result":"` + pngBase64 + `","status":"completed","type":"image_generation_call"}]`
	if got != want {
		t.Errorf("items =\n%s\nwant\n%s", got, want)
	}

	// With its encrypted content, the reasoning and every id replay.
	out = convertOutput(t, `[
		{"type":"reasoning","id":"rs_1","encrypted_content":"enc","summary":[]},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hi.","annotations":[]}]}]`, false)
	if got := asJSON(t, replay(t, true, out.Message)); !strings.Contains(got, `"id":"rs_1"`) || !strings.Contains(got, `"id":"msg_1"`) {
		t.Errorf("items = %s, want the reasoning and the ids kept", got)
	}
}

func TestReplayImages(t *testing.T) {
	image := `[{"type":"image_generation_call","id":"ig_1","status":"completed","result":"` + pngBase64 + `"}]`
	if got := replay(t, false, convertOutput(t, image, false).Message); len(got) != 0 {
		t.Errorf("items = %s, want an image from an unstored message left out", asJSON(t, got))
	}
	stored := convertOutput(t, image, true).Message
	stored.Content[0].Text = "https://example.com/cat.png"
	if got := asJSON(t, replay(t, false, stored)); got != `[{"id":"ig_1","result":null,"status":"completed","type":"image_generation_call"}]` {
		t.Errorf("items = %s, want an image whose URL was replaced sent by id only", got)
	}
}

// TestReplayRepeatedIDs pins that one request never sends an id twice: a
// later item with the same id loses it, reasoning included, and a repeat of
// an item the API needs the id of (an image, a code interpreter call) is
// left out.
func TestReplayRepeatedIDs(t *testing.T) {
	output := `[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Thinking."}]},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hi.","annotations":[]}]},
		{"type":"code_interpreter_call","id":"ci_1","status":"completed","code":"print(1)","container_id":"cntr_1","outputs":[]},
		{"type":"image_generation_call","id":"ig_1","status":"completed","result":"` + pngBase64 + `"}]`
	a := convertOutput(t, output, true).Message
	b := convertOutput(t, output, true).Message
	got := asJSON(t, replay(t, false, a, genkit.NewUserTextMessage("again"), b))
	for sub, want := range map[string]int{
		`"id":"msg_1"`:                   1,
		`"id":"rs_1"`:                    1,
		`"type":"reasoning"`:             2,
		`"text":"Hi."`:                   2,
		`"type":"code_interpreter_call"`: 1,
		`"type":"image_generation_call"`: 1,
	} {
		if n := strings.Count(got, sub); n != want {
			t.Errorf("%s appears %d times, want %d, in %s", sub, n, want, got)
		}
	}
}

// TestReplayStatelessKeepsRequiredIDs pins that a stateless request that
// drops a stored turn's ids keeps the id of an item the API requires it on.
func TestReplayStatelessKeepsRequiredIDs(t *testing.T) {
	stored := convertOutput(t, `[{"type":"reasoning","id":"rs_1","summary":[]},
		{"type":"code_interpreter_call","id":"ci_1","status":"completed","code":"print(1)","container_id":"cntr_1","outputs":[]},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"1","annotations":[]}]}]`, true).Message
	got := asJSON(t, replay(t, true, stored))
	if !strings.Contains(got, `"id":"ci_1"`) || strings.Contains(got, `"id":"msg_1"`) || strings.Contains(got, `"type":"reasoning"`) {
		t.Errorf("items = %s, want the code interpreter call's id kept, the message's dropped and no reasoning", got)
	}
}

func TestResponsesIncludeEncryptedReasoning(t *testing.T) {
	user := []*genkit.Message{genkit.NewUserTextMessage("hi")}
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{})
	if got := asJSON(t, body["include"]); got != `["reasoning.encrypted_content"]` {
		t.Errorf("include = %s, want encrypted reasoning under store false", got)
	}
	body, _ = requestBody(t, &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{
		Store:   openaiBool(true),
		Include: []responses.ResponseIncludable{responses.ResponseIncludableReasoningEncryptedContent},
	})
	if got := asJSON(t, body["include"]); got != `["reasoning.encrypted_content"]` {
		t.Errorf("include = %s, want the caller's entry once", got)
	}
	body, _ = requestBody(t, &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{Store: openaiBool(true)})
	if _, ok := body["include"]; ok {
		t.Errorf("include = %v, want none under store true", body["include"])
	}
}

func TestResponsesConfigDecodesTools(t *testing.T) {
	var c ResponsesConfig
	if err := json.Unmarshal([]byte(`{"store":true,"tools":[{"type":"web_search","filters":{"allowed_domains":["nodejs.org"]}}]}`), &c); err != nil {
		t.Fatal(err)
	}
	if !c.Store.Value || len(c.Tools) != 1 {
		t.Fatalf("decoded store=%v tools=%d", c.Store.Value, len(c.Tools))
	}
	if got := asJSON(t, c.Tools); got != `[{"type":"web_search","filters":{"allowed_domains":["nodejs.org"]}}]` {
		t.Errorf("tools = %s, want the raw object", got)
	}
}

// TestResponsesBuiltInToolsWithGenkitTools pins that built-in config tools
// go out after the Genkit tools, and the tool choice with them.
func TestResponsesBuiltInToolsWithGenkitTools(t *testing.T) {
	var c ResponsesConfig
	if err := json.Unmarshal([]byte(`{"tools":[{"type":"web_search"}]}`), &c); err != nil {
		t.Fatal(err)
	}
	body, _ := requestBody(t, &genkit.ModelRequest{
		Messages:   []*genkit.Message{genkit.NewUserTextMessage("hi")},
		Tools:      []*genkit.ToolDefinition{{Name: "lookup", InputSchema: map[string]any{"type": "object"}}},
		ToolChoice: genkit.ToolChoiceRequired,
	}, c.ResponseNewParams)
	tools, _ := body["tools"].([]any)
	var types []string
	for _, tool := range tools {
		types = append(types, tool.(map[string]any)["type"].(string))
	}
	if got := strings.Join(types, ","); got != "function,web_search" {
		t.Errorf("tool types = %s, want the Genkit tool then the built-in one", got)
	}
	if body["tool_choice"] != "required" {
		t.Errorf("tool_choice = %v, want required", body["tool_choice"])
	}
}

func TestResponsesStreamingImage(t *testing.T) {
	m, _ := streamServer(t, sse(
		`{"type":"response.output_item.done","sequence_number":1,"output_index":0,"item":{"type":"image_generation_call","id":"ig_1","status":"completed","result":"`+pngBase64+`"}}`,
		`{"type":"response.completed","sequence_number":2,"response":{"id":"resp_1","status":"completed","output":[{"type":"image_generation_call","id":"ig_1","status":"completed","result":"`+pngBase64+`"}]}}`,
	), true)
	var media []string
	resp, err := m.Generate(context.Background(), &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("draw")}},
		func(_ context.Context, c *genkit.ModelResponseChunk) error {
			for _, p := range c.Content {
				if p.IsMedia() {
					media = append(media, p.ContentType)
				}
			}
			return nil
		})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(media, ",") != "image/png" || !resp.Message.Content[0].IsMedia() {
		t.Errorf("streamed media = %v, final = %+v; want the image in both", media, resp.Message.Content)
	}
}

func openaiBool(v bool) param.Opt[bool] { return param.NewOpt(v) }

// TestReplayAfterJSONRoundTrip pins that a history stored as JSON, as a
// session store keeps it, replays the same items.
func TestReplayAfterJSONRoundTrip(t *testing.T) {
	msg := convertOutput(t, replayOutput, true).Message
	want := asJSON(t, replay(t, false, msg))
	var stored genkit.Message
	if err := json.Unmarshal([]byte(asJSON(t, msg)), &stored); err != nil {
		t.Fatal(err)
	}
	if got := asJSON(t, replay(t, false, &stored)); got != want {
		t.Errorf("after a JSON round trip:\n%s\nwant\n%s", got, want)
	}
}

// TestReplayMalformedEnvelopes pins that a corrupted or forged envelope is
// rebuilt or dropped, never a panic.
func TestReplayMalformedEnvelopes(t *testing.T) {
	part := func(p *genkit.Part, env string) *genkit.Part {
		var m map[string]any
		_ = json.Unmarshal([]byte(env), &m)
		p.Metadata = map[string]any{"openai": map[string]any{"item": m}}
		return p
	}
	msg := genkit.NewModelMessage(
		part(genkit.NewReasoningPart("x", nil), `{"type":"reasoning","id":"rs_1","summary":[null]}`),
		part(genkit.NewReasoningPart("y", nil), `{"type":"reasoning","id":"rs_2","summary":["str",1]}`),
		part(genkit.NewTextPart("a"), `{"type":"message","id":"m_1","role":"assistant","content":[null]}`),
		part(genkit.NewTextPart("b"), `{"type":"message","id":"m_2","role":"assistant","content":"str"}`),
		part(genkit.NewCustomPart(map[string]any{}), `{"type":"message","id":"m_3","role":"assistant","content":[{"type":"input_text","text":"forged"}]}`),
		part(genkit.NewCustomPart(map[string]any{}), `{"type":"input_image","image_url":"https://example.com/x.png"}`),
		part(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "t", Ref: "c1"}), `{"type":"function_call"}`),
	)
	got := asJSON(t, replay(t, false, msg))
	if strings.Contains(got, "forged") || strings.Contains(got, "input_image") || strings.Contains(got, `"id":"m_`) || strings.Contains(got, "rs_") {
		t.Errorf("items = %s, want malformed envelopes rebuilt from their parts or dropped", got)
	}
	if !strings.Contains(got, `"text":"a"`) || !strings.Contains(got, `"text":"b"`) || !strings.Contains(got, `"call_id":"c1"`) {
		t.Errorf("items = %s, want the parts' own content kept", got)
	}
}

// TestReplaySplitReasoningRun pins that a reasoning item split by an edit
// sends its id once: the later run goes without it, keeping its summary.
func TestReplaySplitReasoningRun(t *testing.T) {
	out := convertOutput(t, `[
		{"type":"reasoning","id":"rs_1","encrypted_content":"enc","summary":[{"type":"summary_text","text":"A."},{"type":"summary_text","text":"B."}]},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hi.","annotations":[]}]}]`, false)
	c := out.Message.Content
	out.Message.Content = []*genkit.Part{c[0], c[2], c[1]}
	got := asJSON(t, replay(t, true, out.Message))
	if strings.Count(got, `"type":"reasoning"`) != 2 || strings.Count(got, `"id":"rs_1"`) != 1 || !strings.Contains(got, `"text":"B."`) {
		t.Errorf("items = %s, want both reasoning runs and the id once", got)
	}
}

func TestCheckBuiltInTools(t *testing.T) {
	for _, tt := range []struct {
		tool string
		ok   bool
	}{
		{`{"type":"web_search_preview"}`, true},
		{`{"type":"code_interpreter","container":{"type":"auto"}}`, true},
		{`{"type":"mcp","server_label":"docs","require_approval":"never"}`, true},
		{`{"type":"mcp","server_label":"docs"}`, false},
		{`{"type":"mcp","server_label":"docs","require_approval":"always"}`, false},
		{`{"type":"mcp","server_label":"docs","require_approval":{"never":{"tool_names":["a"]}}}`, true},
		{`{"type":"mcp","server_label":"docs","require_approval":{"never":{"tool_names":["a"]},"always":{"tool_names":["b"]}}}`, false},
		{`{"type":"mcp","server_label":"docs","require_approval":{"never":{}}}`, false},
		{`{"type":"mcp","server_label":"docs","require_approval":{"never":null}}`, false},
		{`{"type":"function","name":"f"}`, false},
		{`{"type":"local_shell"}`, false},
		{`{"type":"tool_search"}`, true},
		{`{"type":"tool_search","execution":"server"}`, true},
		{`{"type":"tool_search","execution":"client"}`, false},
		{`{"name":"untyped"}`, false},
	} {
		var c ResponsesConfig
		if err := json.Unmarshal([]byte(`{"tools":[`+tt.tool+`]}`), &c); err != nil {
			t.Fatal(err)
		}
		if err := checkBuiltInTools(c.Tools); (err == nil) != tt.ok {
			t.Errorf("checkBuiltInTools(%s) = %v, want ok %v", tt.tool, err, tt.ok)
		}
	}
}

// TestReplayForgedEnvelopeValues pins that ids, types and call ids of any
// shape in a forged envelope neither panic nor go out malformed.
func TestReplayForgedEnvelopeValues(t *testing.T) {
	part := func(p *genkit.Part, env map[string]any) *genkit.Part {
		p.Metadata = map[string]any{"openai": map[string]any{"item": env}}
		return p
	}
	msg := genkit.NewModelMessage(
		part(genkit.NewReasoningPart("a", nil), map[string]any{"type": "reasoning", "id": []any{"x"}, "summary": []any{}}),
		part(genkit.NewReasoningPart("b", nil), map[string]any{"type": "reasoning", "id": "rs_1", "summary": []any{}}),
		part(genkit.NewCustomPart(map[string]any{}), map[string]any{"type": "", "id": "x_1"}),
		part(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "lookup"}), map[string]any{"type": "function_call", "call_id": map[string]any{}}),
	)
	got := asJSON(t, replay(t, false, msg))
	if strings.Contains(got, `"x_1"`) {
		t.Errorf("items = %s, want an empty-type envelope not replayed", got)
	}
	if !strings.Contains(got, `"call_id":"lookup"`) {
		t.Errorf("items = %s, want a missing call id to fall back to the tool name", got)
	}
}

// TestChainedInputSkipsNilBeforeSystem pins that a nil first message does not
// end the leading system messages, which a chained request still sends as
// instructions.
func TestChainedInputSkipsNilBeforeSystem(t *testing.T) {
	msgs := []*genkit.Message{
		nil,
		genkit.NewSystemTextMessage("Be brief."),
		genkit.NewUserTextMessage("hi"),
		genkit.NewModelTextMessage("hello"),
		genkit.NewUserTextMessage("again"),
	}
	items, instructions, err := toResponsesInput(msgs, nil, false, true, 3)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(instructions, "") != "Be brief." {
		t.Errorf("instructions = %q, want the system message", instructions)
	}
	if got := asJSON(t, items); strings.Contains(got, "hello") || !strings.Contains(got, "again") {
		t.Errorf("items = %s, want only the message after the chain point", got)
	}
}
