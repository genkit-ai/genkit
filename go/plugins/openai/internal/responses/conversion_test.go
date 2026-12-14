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
	oa "github.com/openai/openai-go"
	"github.com/openai/openai-go/responses"
)

func TestModelHistoryDataPartKeepsPayload(t *testing.T) {
	req, err := toOpenAIRequest(&genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewModelMessage(genkit.NewDataPart(map[string]any{"k": "v"})),
	}})
	if err != nil {
		t.Fatal(err)
	}
	text := req.Input.OfInputItemList[0].OfOutputMessage.Content[0].GetText()
	if text == nil || *text != `{"k":"v"}` {
		t.Fatalf("history data part text = %v, want its JSON", text)
	}
}

func TestReasoningWithoutIDIsNotReplayed(t *testing.T) {
	req, err := toOpenAIRequest(&genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewModelMessage(genkit.NewReasoningPart("from another provider", nil), genkit.NewTextPart("hi")),
	}})
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range req.Input.OfInputItemList {
		if item.OfReasoning != nil {
			t.Fatal("a reasoning part without an id was sent")
		}
	}
}

func TestToolOutputStringIsNotQuoted(t *testing.T) {
	got, err := toolOutput(&genkit.ToolResponse{Output: "sunny"})
	if err != nil || got != "sunny" {
		t.Fatalf("toolOutput(string) = %q, %v; want sunny", got, err)
	}
	got, _ = toolOutput(&genkit.ToolResponse{Output: map[string]any{"ok": true}})
	if got != `{"ok":true}` {
		t.Fatalf("toolOutput(map) = %q", got)
	}
}

func TestNonImageMediaIsSentAsFile(t *testing.T) {
	req, err := toOpenAIRequest(&genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserMessage(genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBERi0=")),
	}})
	if err != nil {
		t.Fatal(err)
	}
	file := req.Input.OfInputItemList[0].OfInputMessage.Content[0].OfInputFile
	if file == nil || file.Filename.Value != "input.pdf" || !strings.HasPrefix(file.FileData.Value, "data:application/pdf") {
		t.Fatalf("PDF media part = %+v, want an input_file", req.Input.OfInputItemList[0].OfInputMessage.Content[0])
	}
}

func TestToGenkitResponseFailureAndRefusal(t *testing.T) {
	var failed responses.Response
	if err := json.Unmarshal([]byte(`{"status":"failed","error":{"code":"server_error","message":"boom"},"output":[]}`), &failed); err != nil {
		t.Fatal(err)
	}
	r, err := toGenkitResponse(&failed)
	if err != nil {
		t.Fatal(err)
	}
	if r.FinishReason != genkit.FinishReasonFailed || r.FinishMessage != "boom" {
		t.Errorf("failed response = %q %q", r.FinishReason, r.FinishMessage)
	}

	var refused responses.Response
	if err := json.Unmarshal([]byte(`{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"no"}]}]}`), &refused); err != nil {
		t.Fatal(err)
	}
	r, _ = toGenkitResponse(&refused)
	if r.FinishReason != genkit.FinishReasonBlocked || r.FinishMessage != "no" {
		t.Errorf("refusal = %q %q", r.FinishReason, r.FinishMessage)
	}
}

func TestReasoningItemWithEmptySummaryIsKept(t *testing.T) {
	var resp responses.Response
	if err := json.Unmarshal([]byte(`{"status":"completed","output":[{"type":"reasoning","id":"rs_9","summary":[],"encrypted_content":"enc"}]}`), &resp); err != nil {
		t.Fatal(err)
	}
	r, err := toGenkitResponse(&resp)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Message.Content) != 1 || r.Message.Content[0].Metadata["id"] != "rs_9" || r.Message.Content[0].Metadata["encrypted_content"] != "enc" {
		t.Fatalf("reasoning content = %+v", r.Message.Content)
	}
}

func TestUsageCountsReasoningApart(t *testing.T) {
	var resp responses.Response
	json.Unmarshal([]byte(`{"status":"completed","output":[],"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,"output_tokens_details":{"reasoning_tokens":2}}}`), &resp)
	r, _ := toGenkitResponse(&resp)
	if r.Usage.OutputTokens != 3 || r.Usage.ThoughtsTokens != 2 {
		t.Fatalf("usage = %+v, want output 3, thoughts 2", r.Usage)
	}
}

func TestReasoningSummaryIsStreamedOnce(t *testing.T) {
	state := newStreamState()
	n := 0
	cb := func(context.Context, *genkit.ModelResponseChunk) error { n++; return nil }
	for _, e := range []string{
		`{"type":"response.reasoning_summary_text.done","item_id":"rs_1","output_index":0,"sequence_number":1,"summary_index":0,"text":"think"}`,
		`{"type":"response.reasoning_summary.done","item_id":"rs_1","output_index":0,"sequence_number":2,"summary_index":0,"text":"think"}`,
	} {
		var ev responses.ResponseStreamEventUnion
		if err := json.Unmarshal([]byte(e), &ev); err != nil {
			t.Fatal(err)
		}
		if err := handleStreamEvent(context.Background(), state, ev, cb); err != nil {
			t.Fatal(err)
		}
	}
	if n != 1 {
		t.Fatalf("summary streamed %d times", n)
	}
}

func TestHistoryEdgeCases(t *testing.T) {
	req, err := toOpenAIRequest(&genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewModelMessage(nil,
			genkit.NewToolRequestPart(&genkit.ToolRequest{Ref: "c1", Name: "noargs"}),
			func() *genkit.Part {
				p := genkit.NewReasoningPart("", nil)
				p.Metadata = map[string]any{"id": "rs_1"}
				return p
			}()),
	}})
	if err != nil {
		t.Fatal(err)
	}
	items := req.Input.OfInputItemList
	if items[0].OfFunctionCall.Arguments != "{}" {
		t.Errorf("no-arg tool call arguments = %q, want {}", items[0].OfFunctionCall.Arguments)
	}
	if n := len(items[1].OfReasoning.Summary); n != 0 {
		t.Errorf("empty reasoning replayed with %d summary entries", n)
	}
}

func TestMediaContentTypeIsNormalized(t *testing.T) {
	if got := mediaContentType(&genkit.Part{ContentType: "IMAGE/PNG"}); got != "image/png" {
		t.Errorf("got %q", got)
	}
	if got := mediaContentType(&genkit.Part{ContentType: "text/plain; charset=utf-8"}); got != "text/plain" {
		t.Errorf("got %q", got)
	}
}

func TestReasoningReplayWithStoreFalse(t *testing.T) {
	reasoning := func(id, enc string) *genkit.Part {
		p := genkit.NewReasoningPart("", nil)
		p.Metadata = map[string]any{"id": id}
		if enc != "" {
			p.Metadata["encrypted_content"] = enc
		}
		return p
	}
	call := genkit.NewToolRequestPart(&genkit.ToolRequest{Ref: "call_1", Name: "weather", Input: map[string]any{}})
	call.Metadata = map[string]any{"id": "fc_1"}
	msgs := []*genkit.Message{genkit.NewModelMessage(reasoning("rs_1", ""), reasoning("rs_2", "enc"), call)}

	for _, store := range []bool{true, false} {
		req, err := toOpenAIRequest(&genkit.ModelRequest{Messages: msgs, Config: responses.ResponseNewParams{Store: oa.Bool(store)}})
		if err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, it := range req.Input.OfInputItemList {
			switch {
			case it.OfReasoning != nil:
				ids = append(ids, it.OfReasoning.ID)
			case it.OfFunctionCall != nil:
				ids = append(ids, it.OfFunctionCall.ID.Value)
			}
		}
		want := "rs_1,rs_2,fc_1"
		if !store {
			want = "rs_2,fc_1" // no encrypted content: the API kept nothing to resolve rs_1 by
		}
		if got := strings.Join(ids, ","); got != want {
			t.Errorf("store=%v: replayed %s, want %s", store, got, want)
		}
	}
}

func TestOutputItemIDsRoundTrip(t *testing.T) {
	var resp responses.Response
	if err := json.Unmarshal([]byte(`{"status":"completed","output":[
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a"},{"type":"output_text","text":"b"}]},
		{"type":"message","id":"msg_2","role":"assistant","status":"completed","content":[{"type":"output_text","text":"c"}]},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"}]}`), &resp); err != nil {
		t.Fatal(err)
	}
	r, err := toGenkitResponse(&resp)
	if err != nil {
		t.Fatal(err)
	}
	req, err := toOpenAIRequest(&genkit.ModelRequest{Messages: []*genkit.Message{r.Message}})
	if err != nil {
		t.Fatal(err)
	}
	items := req.Input.OfInputItemList
	if len(items) != 3 || items[0].OfOutputMessage.ID != "msg_1" || len(items[0].OfOutputMessage.Content) != 2 ||
		items[1].OfOutputMessage.ID != "msg_2" || items[2].OfFunctionCall.ID.Value != "fc_1" {
		b, _ := json.Marshal(items)
		t.Fatalf("replayed %s", b)
	}
}
