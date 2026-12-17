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
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"reflect"
	"strings"
	"testing"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
)

// requestBody builds the Responses request for input and config and returns
// it as the JSON the API receives.
func requestBody(t *testing.T, input *genkit.ModelRequest, config responses.ResponseNewParams) (map[string]any, bool) {
	t.Helper()
	params, wrapped, err := toResponsesRequest("gpt-5.3-codex", input, config, requestOptions{objectSchemaRoot: true, encryptedReasoning: true, media: true})
	if err != nil {
		t.Fatalf("toResponsesRequest() error = %v", err)
	}
	raw, err := json.Marshal(params)
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	return body, wrapped
}

func asJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestResponsesRequestDefaults(t *testing.T) {
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}, responses.ResponseNewParams{})
	if body["model"] != "gpt-5.3-codex" {
		t.Errorf("model = %v, want the action's model", body["model"])
	}
	if body["store"] != false {
		t.Errorf("store = %v, want false by default", body["store"])
	}
	if _, ok := body["text"]; ok {
		t.Errorf("text = %v, want none for a text request", body["text"])
	}

	body, _ = requestBody(t, &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}, responses.ResponseNewParams{
		Model:       "gpt-5.3-codex-2026-01-01",
		Store:       openai.Bool(true),
		TopLogprobs: openai.Int(2),
		Include:     []responses.ResponseIncludable{responses.ResponseIncludableReasoningEncryptedContent},
	})
	if body["model"] != "gpt-5.3-codex-2026-01-01" || body["store"] != true {
		t.Errorf("model, store = %v, %v; want the config's", body["model"], body["store"])
	}
	if got := asJSON(t, body["include"]); got != `["reasoning.encrypted_content","message.output_text.logprobs"]` {
		t.Errorf("include = %s, want the caller's entry and the logprobs one", got)
	}
}

func TestResponsesInput(t *testing.T) {
	input := &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewSystemTextMessage("Be brief."),
		genkit.NewUserMessage(
			genkit.NewTextPart("Look:"),
			genkit.NewMediaPart("image/png", "data:image/png;base64,iVBOR"),
			genkit.NewMediaPart("", "https://example.com/cat.jpg"),
			genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBER"),
			genkit.NewDataPart(`{"left":"out"}`),
		),
		genkit.NewModelMessage(
			genkit.NewReasoningPart("thinking", nil),
			genkit.NewTextPart("A cat."),
			genkit.NewMediaPart("image/png", "data:image/png;base64,iVBOR"),
		),
		genkit.NewSystemTextMessage("Now in French."),
		genkit.NewUserTextMessage("Again?"),
	}}
	body, _ := requestBody(t, input, responses.ResponseNewParams{Instructions: openai.String("Answer in prose.")})

	if got := body["instructions"]; got != "Be brief.\n\nAnswer in prose." {
		t.Errorf("instructions = %q, want the leading system message, then the config's", got)
	}
	want := `[` +
		`{"content":[{"text":"Look:","type":"input_text"},` +
		`{"detail":"auto","image_url":"data:image/png;base64,iVBOR","type":"input_image"},` +
		`{"detail":"auto","image_url":"https://example.com/cat.jpg","type":"input_image"},` +
		`{"file_data":"data:application/pdf;base64,JVBER","filename":"file.pdf","type":"input_file"}],"role":"user"},` +
		`{"content":[{"annotations":[],"text":"A cat.","type":"output_text"}],"role":"assistant","status":"completed","type":"message"},` +
		`{"content":"Now in French.","role":"developer"},` +
		`{"content":[{"text":"Again?","type":"input_text"}],"role":"user"}]`
	if got := asJSON(t, body["input"]); got != want {
		t.Errorf("input =\n%s\nwant\n%s", got, want)
	}
}

func TestResponsesRequestRejects(t *testing.T) {
	user := []*genkit.Message{genkit.NewUserTextMessage("hi")}
	for _, tt := range []struct {
		name   string
		input  *genkit.ModelRequest
		config responses.ResponseNewParams
		want   *status.Sentinel
	}{
		{"input in config", &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{Input: responses.ResponseNewParamsInputUnion{OfString: openai.String("x")}}, status.ErrInvalidArgument},
		{"app-run tool in config", &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{Tools: []responses.ToolUnionParam{{OfFunction: &responses.FunctionToolParam{Name: "f"}}}}, status.ErrInvalidArgument},
		{"tool choice in config", &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{ToolChoice: responses.ResponseNewParamsToolChoiceUnion{OfToolChoiceMode: openai.Opt(responses.ToolChoiceOptionsAuto)}}, status.ErrInvalidArgument},
		{"text format in config", &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{Text: responses.ResponseTextConfigParam{Format: responses.ResponseFormatTextConfigUnionParam{OfText: &openai.ResponseFormatTextParam{}}}}, status.ErrInvalidArgument},
		{"background", &genkit.ModelRequest{Messages: user}, responses.ResponseNewParams{Background: openai.Bool(true)}, status.ErrInvalidArgument},
		{"audio", &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("audio/wav", "data:audio/wav;base64,UklG"))}}, responses.ResponseNewParams{}, status.ErrInvalidArgument},
		{"video", &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("video/mp4", "https://example.com/a.mp4"))}}, responses.ResponseNewParams{}, status.ErrInvalidArgument},
		{"file by URL", &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("application/pdf", "https://example.com/a.pdf"))}}, responses.ResponseNewParams{}, status.ErrInvalidArgument},
		{"system media", &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewMessage(genkit.RoleSystem, nil, genkit.NewMediaPart("image/png", "data:image/png;base64,iVBOR"))}}, responses.ResponseNewParams{}, status.ErrInvalidArgument},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := toResponsesRequest("gpt-5.3-codex", tt.input, tt.config, requestOptions{objectSchemaRoot: true, encryptedReasoning: true, media: true})
			if !errors.Is(err, tt.want) {
				t.Errorf("error = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestResponsesOutputFormat(t *testing.T) {
	user := []*genkit.Message{genkit.NewUserTextMessage("hi")}
	closed := map[string]any{
		"type":       "object",
		"properties": map[string]any{"name": map[string]any{"type": "string"}},
		"required":   []any{"name"},
	}
	open := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name":  map[string]any{"type": "string"},
			"attrs": map[string]any{"type": "object", "additionalProperties": true},
		},
		"required": []any{"name"},
	}
	for _, tt := range []struct {
		name        string
		output      *genkit.ModelOutputConfig
		wantFormat  string
		wantWrapped bool
	}{
		{"json without schema", &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON}, `{"type":"json_object"}`, false},
		{"strict-compatible schema", &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Schema: closed, Constrained: true},
			`{"name":"output","schema":{"additionalProperties":false,"properties":{"name":{"type":"string"}},"required":["name"],"type":"object"},"strict":true,"type":"json_schema"}`, false},
		{"schema with an open map", &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Schema: open, Constrained: true},
			`{"name":"output","schema":{"properties":{"attrs":{"additionalProperties":true,"type":"object"},"name":{"type":"string"}},"required":["name"],"type":"object"},"strict":false,"type":"json_schema"}`, false},
		{"nullable nested object", &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Constrained: true, Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{"a": map[string]any{
				"type":       []any{"object", "null"},
				"properties": map[string]any{"b": map[string]any{"type": "string"}},
				"required":   []any{"b"},
			}},
			"required": []any{"a"},
		}}, `{"name":"output","schema":{"properties":{"a":{"properties":{"b":{"type":"string"}},"required":["b"],"type":["object","null"]}},"required":["a"],"type":"object"},"strict":false,"type":"json_schema"}`, false},
		{"unique items", &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Constrained: true, Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"tags": map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "uniqueItems": true}},
			"required":   []any{"tags"},
		}}, `{"name":"output","schema":{"properties":{"tags":{"items":{"type":"string"},"type":"array","uniqueItems":true}},"required":["tags"],"type":"object"},"strict":false,"type":"json_schema"}`, false},
		{"optional field", &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Constrained: true, Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"name": map[string]any{"type": "string"}, "note": map[string]any{"type": "string"}},
			"required":   []any{"name"},
		}}, `{"name":"output","schema":{"properties":{"name":{"type":"string"},"note":{"type":"string"}},"required":["name"],"type":"object"},"strict":false,"type":"json_schema"}`, false},
		{"scalar root", &genkit.ModelOutputConfig{Format: genkit.OutputFormatJSON, Schema: map[string]any{"type": "array", "items": map[string]any{"type": "string"}}},
			`{"name":"output","schema":{"additionalProperties":false,"properties":{"value":{"items":{"type":"string"},"type":"array"}},"required":["value"],"type":"object"},"strict":true,"type":"json_schema"}`, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body, wrapped := requestBody(t, &genkit.ModelRequest{Messages: user, Output: tt.output}, responses.ResponseNewParams{})
			text, _ := body["text"].(map[string]any)
			if got := asJSON(t, text["format"]); got != tt.wantFormat {
				t.Errorf("text.format =\n%s\nwant\n%s", got, tt.wantFormat)
			}
			if wrapped != tt.wantWrapped {
				t.Errorf("wrapped = %v, want %v", wrapped, tt.wantWrapped)
			}
		})
	}
}

// decodeResponse decodes a Response from the API's JSON.
func decodeResponse(t *testing.T, raw string) *responses.Response {
	t.Helper()
	var resp responses.Response
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		t.Fatal(err)
	}
	return &resp
}

func TestFromResponse(t *testing.T) {
	resp := decodeResponse(t, `{"id":"resp_1","object":"response","status":"completed","output":[
		{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Thought about it."}]},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello.","annotations":[]}]}],
		"usage":{"input_tokens":10,"output_tokens":30,"total_tokens":40,"input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":20}}}`)
	out, err := fromResponse(resp, false, false)
	if err != nil {
		t.Fatal(err)
	}
	if out.FinishReason != genkit.FinishReasonStop {
		t.Errorf("FinishReason = %v, want stop", out.FinishReason)
	}
	if got := out.Reasoning(); got != "Thought about it." {
		t.Errorf("Reasoning() = %q", got)
	}
	if got := out.Text(); got != "Hello." {
		t.Errorf("Text() = %q", got)
	}
	want := &genkit.GenerationUsage{InputTokens: 10, OutputTokens: 10, ThoughtsTokens: 20, TotalTokens: 40, CachedContentTokens: 4}
	if !reflect.DeepEqual(out.Usage, want) {
		t.Errorf("Usage = %+v, want %+v: reasoning counted apart from output", out.Usage, want)
	}
}

func TestFromResponseFinish(t *testing.T) {
	text := `[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{\"value\":[\"a\",","annotations":[]}]}]`
	for _, tt := range []struct {
		name, raw   string
		wantReason  genkit.FinishReason
		wantMessage string
	}{
		{"token cap", `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":` + text + `}`, genkit.FinishReasonLength, ""},
		{"content filter", `{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]}`, genkit.FinishReasonBlocked, ""},
		{"other incomplete", `{"status":"incomplete","incomplete_details":{"reason":"something_new"},"output":[]}`, genkit.FinishReasonOther, "Response incomplete: something_new."},
		{"cancelled", `{"status":"cancelled","output":[]}`, genkit.FinishReasonAborted, "Response cancelled."},
		{"refusal", `{"status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"refusal","refusal":"I can't help with that."}]}]}`, genkit.FinishReasonBlocked, "I can't help with that."},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out, err := fromResponse(decodeResponse(t, tt.raw), true, false)
			if err != nil {
				t.Fatal(err)
			}
			if out.FinishReason != tt.wantReason || out.FinishMessage != tt.wantMessage {
				t.Errorf("finish = %v %q, want %v %q", out.FinishReason, out.FinishMessage, tt.wantReason, tt.wantMessage)
			}
		})
	}

	// A wrapped root is unwrapped, partial JSON included when the cap cut it.
	out, err := fromResponse(decodeResponse(t, `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":`+text+`}`), true, false)
	if err != nil {
		t.Fatal(err)
	}
	if got := out.Text(); got != `["a",` {
		t.Errorf("Text() = %q, want the wrapped value", got)
	}

	// A complete wrapped reply comes back as the whole value.
	out, err = fromResponse(decodeResponse(t, `{"status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{\"value\":[\"a\",\"b\"]}","annotations":[]}]}]}`), true, false)
	if err != nil {
		t.Fatal(err)
	}
	if got := out.Text(); got != `["a","b"]` {
		t.Errorf("Text() = %q, want the complete wrapped value", got)
	}
}

func TestFromResponseErrors(t *testing.T) {
	for _, tt := range []struct {
		name, raw string
		want      *status.Sentinel
	}{
		{"rate limit", `{"status":"failed","error":{"code":"rate_limit_exceeded","message":"slow down"}}`, status.ErrResourceExhausted},
		{"server error", `{"status":"failed","error":{"code":"server_error","message":"oops"}}`, status.ErrInternal},
		{"invalid prompt", `{"status":"failed","error":{"code":"invalid_prompt","message":"no"}}`, status.ErrInvalidArgument},
		{"image error", `{"status":"failed","error":{"code":"invalid_image_url","message":"bad"}}`, status.ErrInvalidArgument},
		{"vector store timeout", `{"status":"failed","error":{"code":"vector_store_timeout","message":"slow"}}`, status.ErrDeadlineExceeded},
		{"no payload", `{"status":"failed"}`, status.ErrUnknown},
		{"caller action item", `{"status":"completed","output":[{"type":"computer_call","id":"cu_1","call_id":"c1","status":"completed","action":{"type":"screenshot"}}]}`, status.ErrUnimplemented},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := fromResponse(decodeResponse(t, tt.raw), false, false)
			if !errors.Is(err, tt.want) {
				t.Errorf("error = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestIsOpenAIHost(t *testing.T) {
	for raw, want := range map[string]bool{
		"https://api.openai.com/v1/":        true,
		"https://us.api.openai.com/v1/":     true,
		"https://API.OpenAI.com/v1":         true,
		"http://api.openai.com/v1/":         false,
		"https://api.openai.com:8443/v1/":   false,
		"https://openai.com/v1/":            false,
		"https://api.openai.com.evil.test/": false,
		"https://gateway.example.com/v1/":   false,
	} {
		u, _ := url.Parse(raw)
		if got := isOpenAIHost(u); got != want {
			t.Errorf("isOpenAIHost(%s) = %v, want %v", raw, got, want)
		}
	}
	if isOpenAIHost(nil) {
		t.Error("isOpenAIHost(nil) = true")
	}
}

// TestResolveBaseURL pins that the base URL is read from the options without
// a request reaching the network or any middleware in them.
func TestResolveBaseURL(t *testing.T) {
	if prev, ok := os.LookupEnv("OPENAI_BASE_URL"); ok {
		os.Unsetenv("OPENAI_BASE_URL")
		t.Cleanup(func() { os.Setenv("OPENAI_BASE_URL", prev) })
	}
	called := false
	spy := option.WithMiddleware(func(r *http.Request, next option.MiddlewareNext) (*http.Response, error) {
		called = true
		return next(r)
	})
	if got := resolveBaseURL(context.Background(), []option.RequestOption{spy}); got == nil || got.String() != "https://api.openai.com/v1/" {
		t.Errorf("resolveBaseURL() = %v, want OpenAI's default", got)
	}
	got := resolveBaseURL(context.Background(), []option.RequestOption{spy, option.WithBaseURL("https://gateway.example.com/openai")})
	if got == nil || got.Host != "gateway.example.com" {
		t.Errorf("resolveBaseURL() = %v, want the configured gateway", got)
	}
	if called {
		t.Error("a middleware in the options saw the probe request")
	}
}

// TestResponsesModelOverHTTP drives a Responses model end to end against a
// local server: the request goes to /responses, a streaming caller gets the
// reply as one chunk, and an HTTP error carries its status.
func TestResponsesModelOverHTTP(t *testing.T) {
	var path string
	fail := false
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		_, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		if fail {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = io.WriteString(w, `{"error":{"message":"slow down","type":"requests","code":"rate_limit_exceeded"}}`)
			return
		}
		_, _ = io.WriteString(w, `{"id":"resp_1","object":"response","status":"completed","output":[
			{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello.","annotations":[]}]}]}`)
	}))
	defer server.Close()

	ctx := context.Background()
	o := &OpenAICompatible{Provider: "test", APIKey: "k", BaseURL: server.URL, Opts: []option.RequestOption{option.WithMaxRetries(0)}}
	if _, err := o.Init(ctx); err != nil {
		t.Fatal(err)
	}
	m := newResponsesModel(o, "gpt-5.3-codex", genkit.ModelOptions{}, hooks.ResponsesOptions{NoStreaming: true})
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}

	var chunks []string
	resp, err := m.Generate(ctx, req, func(_ context.Context, c *genkit.ModelResponseChunk) error {
		chunks = append(chunks, c.Text())
		return nil
	})
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if path != "/responses" {
		t.Errorf("path = %q, want /responses", path)
	}
	if resp.Text() != "Hello." || strings.Join(chunks, "|") != "Hello." {
		t.Errorf("text = %q, chunks = %q; want the reply once each", resp.Text(), chunks)
	}

	fail = true
	if _, err := m.Generate(ctx, req, nil); !errors.Is(err, status.ErrResourceExhausted) {
		t.Errorf("Generate() error = %v, want %v", err, status.ErrResourceExhausted)
	}
}

func TestResponsesMediaTypes(t *testing.T) {
	input := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("application/zip", "data:application/zip;base64,UEsDB"))}}
	if _, _, err := toResponsesRequest("gpt-5.3-codex", input, responses.ResponseNewParams{}, requestOptions{objectSchemaRoot: true, media: true, mediaTypes: []string{"image/*", "application/pdf"}}); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("error = %v, want %v for a type outside MediaTypes", err, status.ErrInvalidArgument)
	}
	input.Messages[0].Content[0] = genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBER")
	if _, _, err := toResponsesRequest("gpt-5.3-codex", input, responses.ResponseNewParams{}, requestOptions{objectSchemaRoot: true, media: true, mediaTypes: []string{"image/*", "application/pdf"}}); err != nil {
		t.Errorf("error = %v, want nil for a listed type", err)
	}
}

// TestResponsesFileTypes pins that the Responses API takes the file types its
// file inputs guide lists, not only the PDFs Chat Completions reads.
func TestResponsesFileTypes(t *testing.T) {
	for _, ct := range []string{
		"text/plain", "text/csv", "application/json",
		"application/vnd.openxmlformats-officedocument.wordprocessingml.document",
		"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
		"application/vnd.ms-excel", "application/pdf",
	} {
		part := genkit.NewMediaPart(ct, "data:"+ct+";base64,AAAA")
		if c, err := toResponsesMedia(part, responsesMediaTypes); err != nil || c.OfInputFile == nil {
			t.Errorf("%s: error = %v, want an input_file", ct, err)
		}
	}
	if _, err := toResponsesMedia(genkit.NewMediaPart("application/zip", "data:application/zip;base64,UEsDB"), responsesMediaTypes); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("zip: error = %v, want %v", err, status.ErrInvalidArgument)
	}
}

func TestResponsesSupportsIsFresh(t *testing.T) {
	a := responsesSupports()
	a.Output[0] = "changed"
	if b := responsesSupports(); b.Output[0] != "text" {
		t.Errorf("responsesSupports().Output[0] = %q after a caller changed a copy, want %q", b.Output[0], "text")
	}
}

// chainHistory is a conversation of two stored replies, the second chained
// onto the first, with a system message after the first.
func chainHistory() []*genkit.Message {
	reply := func(id, prev, text string, stored bool) *genkit.Message {
		meta := map[string]any{"responseId": id, "stored": stored}
		if prev != "" {
			meta["previousResponseId"] = prev
		}
		return genkit.NewMessage(genkit.RoleModel, map[string]any{"openai": meta}, genkit.NewTextPart(text))
	}
	return []*genkit.Message{
		genkit.NewSystemTextMessage("Be brief."),
		genkit.NewUserTextMessage("One?"),
		reply("resp_1", "", "1", true),
		genkit.NewSystemTextMessage("Now in French."),
		genkit.NewUserTextMessage("Two?"),
		reply("resp_2", "resp_1", "2", true),
		genkit.NewUserTextMessage("Three?"),
	}
}

func TestResponsesChaining(t *testing.T) {
	for _, tt := range []struct {
		name, prev, wantPrev string
		store                *bool
		wantInput            string
		wantStore            bool
	}{
		{"history holds the response: chain onto the newest stored one", "resp_1", "resp_2", nil,
			`[{"content":[{"text":"Three?","type":"input_text"}],"role":"user"}]`, true},
		{"id not in history: send it all", "resp_0", "resp_0", nil, "", true},
		{"store false kept", "resp_1", "resp_2", ptr(false),
			`[{"content":[{"text":"Three?","type":"input_text"}],"role":"user"}]`, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			config := responses.ResponseNewParams{PreviousResponseID: openai.String(tt.prev)}
			if tt.store != nil {
				config.Store = openai.Bool(*tt.store)
			}
			body, _ := requestBody(t, &genkit.ModelRequest{Messages: chainHistory()}, config)
			if body["previous_response_id"] != tt.wantPrev {
				t.Errorf("previous_response_id = %v, want %v", body["previous_response_id"], tt.wantPrev)
			}
			if body["store"] != tt.wantStore {
				t.Errorf("store = %v, want %v", body["store"], tt.wantStore)
			}
			if tt.wantInput != "" {
				if got := asJSON(t, body["input"]); got != tt.wantInput {
					t.Errorf("input = %s, want %s", got, tt.wantInput)
				}
			}
		})
	}

	// Store true with no id chains onto the newest stored reply; with none
	// stored, the whole history goes and nothing is chained.
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: chainHistory()}, responses.ResponseNewParams{Store: openai.Bool(true)})
	if body["previous_response_id"] != "resp_2" {
		t.Errorf("store only: previous_response_id = %v, want resp_2", body["previous_response_id"])
	}
	if got := asJSON(t, body["input"]); got != `[{"content":[{"text":"Three?","type":"input_text"}],"role":"user"}]` {
		t.Errorf("store only: input = %s", got)
	}
	plain := []*genkit.Message{genkit.NewUserTextMessage("One?")}
	body, _ = requestBody(t, &genkit.ModelRequest{Messages: plain}, responses.ResponseNewParams{Store: openai.Bool(true)})
	if v, ok := body["previous_response_id"]; ok {
		t.Errorf("store only, nothing stored: previous_response_id = %v, want none", v)
	}
	body, _ = requestBody(t, &genkit.ModelRequest{Messages: chainHistory()}, responses.ResponseNewParams{})
	if v, ok := body["previous_response_id"]; ok {
		t.Errorf("store unset: previous_response_id = %v, want none", v)
	}
	// An empty id is no id: the API rejects an empty previous_response_id.
	body, _ = requestBody(t, &genkit.ModelRequest{Messages: chainHistory()}, responses.ResponseNewParams{PreviousResponseID: openai.String("")})
	if v, ok := body["previous_response_id"]; ok {
		t.Errorf("empty id: previous_response_id = %v, want none", v)
	}

	// The server keeps no instructions, so a chained request still sends the
	// leading system messages as instructions; a system message after the
	// chain point goes in place.
	history := chainHistory()[:5]
	body, _ = requestBody(t, &genkit.ModelRequest{Messages: history}, responses.ResponseNewParams{PreviousResponseID: openai.String("resp_1")})
	if body["instructions"] != "Be brief." {
		t.Errorf("instructions = %v, want the leading system message", body["instructions"])
	}
	if got := asJSON(t, body["input"]); got != `[{"content":"Now in French.","role":"developer"},{"content":[{"text":"Two?","type":"input_text"}],"role":"user"}]` {
		t.Errorf("input = %s", got)
	}

	// A configured id held only as what an unstored reply chained onto is no
	// chain point: the whole history goes.
	unstored := []*genkit.Message{
		genkit.NewUserTextMessage("One?"),
		genkit.NewMessage(genkit.RoleModel, map[string]any{"openai": map[string]any{"responseId": "resp_1", "previousResponseId": "resp_0", "stored": false}}, genkit.NewTextPart("1")),
		genkit.NewUserTextMessage("Two?"),
	}
	body, _ = requestBody(t, &genkit.ModelRequest{Messages: unstored}, responses.ResponseNewParams{PreviousResponseID: openai.String("resp_0"), Store: openai.Bool(false)})
	if got := asJSON(t, body["input"]); !strings.Contains(got, "One?") || !strings.Contains(got, "Two?") {
		t.Errorf("input = %s, want the whole history", got)
	}
}

// TestResponsesChainingToolLoop pins that a tool loop from a prompt-only
// previous_response_id advances: the reply records what it chained onto, so
// the next request chains onto the reply and sends only the tool response.
func TestResponsesChainingToolLoop(t *testing.T) {
	out, err := fromResponse(decodeResponse(t, `{"id":"resp_9","status":"completed","previous_response_id":"resp_0","output":[
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"t","arguments":"{}","status":"completed"}]}`), false, true)
	if err != nil {
		t.Fatal(err)
	}
	if got := asJSON(t, out.Message.Metadata); got != `{"openai":{"previousResponseId":"resp_0","responseId":"resp_9","stored":true}}` {
		t.Errorf("message metadata = %s", got)
	}
	history := []*genkit.Message{
		genkit.NewUserTextMessage("go"),
		out.Message,
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "t", Ref: "call_1", Output: "ok"})),
	}
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: history, Tools: []*genkit.ToolDefinition{{Name: "t"}}}, responses.ResponseNewParams{PreviousResponseID: openai.String("resp_0")})
	if body["previous_response_id"] != "resp_9" {
		t.Errorf("previous_response_id = %v, want the reply's", body["previous_response_id"])
	}
	if got := asJSON(t, body["input"]); got != `[{"call_id":"call_1","output":"ok","type":"function_call_output"}]` {
		t.Errorf("input = %s, want only the tool response", got)
	}
}

func TestResponsesNoEncryptedReasoningForOtherModels(t *testing.T) {
	params, _, err := toResponsesRequest("gpt-4o", &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}, responses.ResponseNewParams{}, requestOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(params.Include) != 0 {
		t.Errorf("include = %v, want none for a model that takes no encrypted reasoning", params.Include)
	}
}

func ptr[T any](v T) *T { return &v }

// TestResponsesChainedAtLastMessage pins that a request chained at the last
// message sends no input, which the API allows with previous_response_id
// and rejects as an empty list.
func TestResponsesChainedAtLastMessage(t *testing.T) {
	history := chainHistory()[:6]
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: history}, responses.ResponseNewParams{PreviousResponseID: openai.String("resp_2")})
	if _, ok := body["input"]; ok {
		t.Errorf("input = %v, want none", body["input"])
	}
	if body["previous_response_id"] != "resp_2" || body["instructions"] != "Be brief." {
		t.Errorf("previous_response_id = %v, instructions = %v", body["previous_response_id"], body["instructions"])
	}
}
