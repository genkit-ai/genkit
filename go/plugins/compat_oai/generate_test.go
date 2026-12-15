// Copyright 2025 Google LLC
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
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/shared"
)

// TestConvertChatCompletionToModelResponseReasoning covers the non-standard
// fields a provider may carry reasoning in: DeepSeek and Kimi send
// reasoning_content, OpenRouter sends reasoning. A provider sending both must
// still yield one reasoning part rather than two.
func TestConvertChatCompletionToModelResponseReasoning(t *testing.T) {
	for name, field := range map[string]string{
		"reasoning_content": `"reasoning_content": "Let me think...",`,
		"reasoning":         `"reasoning": "Let me think...",`,
		"both":              `"reasoning_content": "Let me think...", "reasoning": "Let me think...",`,
	} {
		t.Run(name, func(t *testing.T) {
			var completion openai.ChatCompletion
			if err := json.Unmarshal([]byte(`{
				"id": "chatcmpl-1",
				"object": "chat.completion",
				"created": 1,
				"model": "reasoning-model",
				"choices": [{
					"index": 0,
					"message": {
						"role": "assistant",
						`+field+`
						"content": "Final answer"
					},
					"finish_reason": "stop"
				}]
			}`), &completion); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}

			resp, err := convertChatCompletionToModelResponse(&completion, false)
			if err != nil {
				t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
			}
			if got := resp.Reasoning(); got != "Let me think..." {
				t.Errorf("Reasoning() = %q, want %q", got, "Let me think...")
			}
			if got := resp.Text(); got != "Final answer" {
				t.Errorf("Text() = %q, want %q", got, "Final answer")
			}
			if len(resp.Message.Content) != 2 ||
				!resp.Message.Content[0].IsReasoning() ||
				!resp.Message.Content[1].IsText() {
				t.Fatalf("content = %#v, want reasoning followed by text", resp.Message.Content)
			}
		})
	}
}

// TestConvertChatCompletionToModelResponseContentChunks pins a content array,
// the shape Mistral answers with when a response carries reasoning: its
// thinking chunks become a reasoning part and its text chunks the text,
// rather than the raw JSON the SDK reads into the content string. A string
// that merely looks like an array is text and stays as it is.
func TestConvertChatCompletionToModelResponseContentChunks(t *testing.T) {
	for name, tc := range map[string]struct {
		content       string
		wantReasoning string
		wantText      string
		wantParts     int
		wantSignature string
	}{
		"thinking and text": {
			content:       `[{"type":"thinking","thinking":[{"type":"text","text":"Let me "},{"type":"text","text":"think..."}]},{"type":"text","text":"Final "},{"type":"text","text":"answer"}]`,
			wantReasoning: "Let me think...",
			wantText:      "Final answer",
			wantParts:     2,
		},
		"text chunks only": {
			content:   `[{"type":"text","text":"Final answer"},{"type":"reference","reference_ids":[1]}]`,
			wantText:  "Final answer",
			wantParts: 1,
		},
		"string that looks like an array": {
			content:   `"[1, 2, 3]"`,
			wantText:  "[1, 2, 3]",
			wantParts: 1,
		},
		"thinking as a string": {
			content:       `[{"type":"thinking","thinking":"Let me think..."},{"type":"text","text":"Final answer"}]`,
			wantReasoning: "Let me think...",
			wantText:      "Final answer",
			wantParts:     2,
		},
		// One chunk of an unexpected shape is skipped, not allowed to fail
		// the decode of the others.
		"unexpected chunks beside good ones": {
			content:       `[42,{"type":"text","text":7},{"type":"thinking","thinking":{"odd":true}},{"type":"thinking","thinking":[{"type":"text","text":"Let me think..."}]},{"type":"text","text":"Final answer"}]`,
			wantReasoning: "Let me think...",
			wantText:      "Final answer",
			wantParts:     2,
		},
		// Nothing readable: the content is kept as the SDK read it rather
		// than silently dropped.
		"no text or thinking chunk": {
			content:   `[{"type":"reference","reference_ids":[1]}]`,
			wantText:  `[{"type":"reference","reference_ids":[1]}]`,
			wantParts: 1,
		},
		// A chunk the plugin has no part for is not dropped: the content is
		// kept as the SDK read it.
		"chunk of another type": {
			content:   `[{"type":"text","text":"Final answer"},{"type":"image_url","image_url":"https://example.com/a.png"}]`,
			wantText:  `[{"type":"text","text":"Final answer"},{"type":"image_url","image_url":"https://example.com/a.png"}]`,
			wantParts: 1,
		},
		// Each thinking chunk becomes a reasoning part of its own.
		"two thinking chunks": {
			content:       `[{"type":"thinking","thinking":"First.","signature":"sig-1"},{"type":"text","text":"Final answer"},{"type":"thinking","thinking":"Second.","signature":"sig-2"}]`,
			wantReasoning: "First.Second.",
			wantText:      "Final answer",
			wantParts:     3,
			wantSignature: "sig-1",
		},
		// The signature Mistral replays reasoning with rides on the
		// reasoning part's metadata.
		"thinking with a signature": {
			content:       `[{"type":"thinking","thinking":[{"type":"text","text":"Let me think..."}],"signature":"sig-1"},{"type":"text","text":"Final answer"}]`,
			wantReasoning: "Let me think...",
			wantText:      "Final answer",
			wantParts:     2,
			wantSignature: "sig-1",
		},
	} {
		t.Run(name, func(t *testing.T) {
			var completion openai.ChatCompletion
			if err := json.Unmarshal([]byte(`{
				"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
				"choices": [{"index": 0, "message": {"role": "assistant", "content": `+tc.content+`}, "finish_reason": "stop"}]
			}`), &completion); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}
			resp, err := convertChatCompletionToModelResponse(&completion, false)
			if err != nil {
				t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
			}
			if got := resp.Reasoning(); got != tc.wantReasoning {
				t.Errorf("Reasoning() = %q, want %q", got, tc.wantReasoning)
			}
			if got := resp.Text(); got != tc.wantText {
				t.Errorf("Text() = %q, want %q", got, tc.wantText)
			}
			if len(resp.Message.Content) != tc.wantParts {
				t.Errorf("content = %#v, want %d parts", resp.Message.Content, tc.wantParts)
			}
			if got := string(metadataSignature(resp.Message.Content[0].Metadata)); got != tc.wantSignature {
				t.Errorf("signature = %q, want %q", got, tc.wantSignature)
			}
			if name == "two thinking chunks" {
				second := resp.Message.Content[1]
				if !second.IsReasoning() || second.Text != "Second." || string(metadataSignature(second.Metadata)) != "sig-2" {
					t.Errorf("second part = %#v, want reasoning %q signed %q", second, "Second.", "sig-2")
				}
			}
		})
	}
}

// TestWithMessagesSendsThinkingChunks pins the model turn a provider that
// reads reasoning as thinking chunks is sent: the reasoning as a leading
// thinking chunk of the content array, the text after it, and no
// reasoning_content field. A turn whose reasoning is empty goes back as plain
// text, since an empty thinking chunk says nothing. Only reasoning tagged as
// the provider's own goes back; the cases tag every reasoning part as the
// provider's unless they set untagged.
func TestWithMessagesSendsThinkingChunks(t *testing.T) {
	mine := func(p *genkit.Part) *genkit.Part {
		if p.Metadata == nil {
			p.Metadata = map[string]any{}
		}
		p.Metadata[reasoningSourceKey] = "mistral"
		return p
	}
	for name, tc := range map[string]struct {
		parts    []*genkit.Part
		untagged bool
		want     any
	}{
		"reasoning and text": {
			parts: []*genkit.Part{genkit.NewReasoningPart("Think carefully.", nil), genkit.NewTextPart("Final answer")},
			want: []any{
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "Think carefully."}}},
				map[string]any{"type": "text", "text": "Final answer"},
			},
		},
		"reasoning alone": {
			parts: []*genkit.Part{genkit.NewReasoningPart("Think carefully.", nil)},
			want: []any{
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "Think carefully."}}},
			},
		},
		"reasoning with a signature": {
			parts: []*genkit.Part{genkit.NewReasoningPart("Think carefully.", []byte("sig-1")), genkit.NewTextPart("Final answer")},
			want: []any{
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "Think carefully."}}, "signature": "sig-1"},
				map[string]any{"type": "text", "text": "Final answer"},
			},
		},
		// History persisted as JSON carries the signature as base64.
		"signature after a JSON round trip": {
			parts: []*genkit.Part{{
				Kind:     genkit.PartReasoning,
				Text:     "Think carefully.",
				Metadata: map[string]any{"signature": base64.StdEncoding.EncodeToString([]byte("sig-1"))},
			}},
			want: []any{
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "Think carefully."}}, "signature": "sig-1"},
			},
		},
		// Each reasoning part goes back as its own thinking chunk, so each
		// signature stays with the reasoning it signs.
		"two reasoning parts": {
			parts: []*genkit.Part{genkit.NewReasoningPart("First.", []byte("sig-1")), genkit.NewReasoningPart("Second.", []byte("sig-2")), genkit.NewTextPart("Final answer")},
			want: []any{
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "First."}}, "signature": "sig-1"},
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "Second."}}, "signature": "sig-2"},
				map[string]any{"type": "text", "text": "Final answer"},
			},
		},
		"empty reasoning": {
			parts: []*genkit.Part{genkit.NewReasoningPart("", nil), genkit.NewTextPart("Final answer")},
			want:  "Final answer",
		},
		// Another model's reasoning in a mixed history, signed or not, stays
		// out; the provider's own goes back.
		"mixed history": {
			parts: []*genkit.Part{
				{Kind: genkit.PartReasoning, Text: "Gemini thought.", Metadata: map[string]any{"signature": []byte("gemini-sig"), reasoningSourceKey: "googleai"}},
				genkit.NewReasoningPart("Claude thought.", []byte("claude-sig")),
				mine(genkit.NewReasoningPart("Mistral thought.", []byte("sig-1"))),
				genkit.NewTextPart("Final answer"),
			},
			untagged: true,
			want: []any{
				map[string]any{"type": "thinking", "thinking": []any{map[string]any{"type": "text", "text": "Mistral thought."}}, "signature": "sig-1"},
				map[string]any{"type": "text", "text": "Final answer"},
			},
		},
		// Reasoning with no tag, such as history saved before parts were
		// tagged, goes back as plain text.
		"untagged reasoning": {
			parts:    []*genkit.Part{genkit.NewReasoningPart("Think carefully.", []byte("sig-1")), genkit.NewTextPart("Final answer")},
			untagged: true,
			want:     "Final answer",
		},
	} {
		t.Run(name, func(t *testing.T) {
			if !tc.untagged {
				for _, p := range tc.parts {
					if p.IsReasoning() {
						mine(p)
					}
				}
			}
			g := newGen().withReasoningAsThinkingChunks("mistral").WithMessages([]*genkit.Message{{Role: genkit.RoleModel, Content: tc.parts}})
			if g.err != nil {
				t.Fatalf("WithMessages() error = %v", g.err)
			}
			data, err := json.Marshal(g.messages[0])
			if err != nil {
				t.Fatalf("json.Marshal() error = %v", err)
			}
			var message map[string]any
			if err := json.Unmarshal(data, &message); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}
			if got, ok := message["reasoning_content"]; ok {
				t.Errorf("reasoning_content = %v, want none", got)
			}
			if got := message["content"]; !reflect.DeepEqual(got, tc.want) {
				t.Errorf("content = %#v, want %#v", got, tc.want)
			}
		})
	}
}

// TestGenerateStreamContentChunks pins the streamed side of content arrays:
// each delta that arrives as an array is split into its reasoning and text
// before the accumulator sees it, so the chunks handed to the callback and the
// final message carry neither the raw JSON nor each other's content, and
// string deltas interleave with array ones in order.
func TestGenerateStreamContentChunks(t *testing.T) {
	events := []string{
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Think "}]}]},"finish_reason":null}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":"carefully.","signature":"sig-1"},{"type":"text","text":"Hello"}]},"finish_reason":null}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":" there"},"finish_reason":null}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":[{"type":"text","text":"!"}]},"finish_reason":"stop"}]}`,
	}
	var body strings.Builder
	for _, e := range events {
		body.WriteString("data: " + e + "\n\n")
	}
	body.WriteString("data: [DONE]\n\n")

	var reasoning, text strings.Builder
	resp, err := newStubGen(t, "text/event-stream", body.String()).
		WithMessages([]*genkit.Message{genkit.NewUserTextMessage("hi")}).
		Generate(context.Background(), &genkit.ModelRequest{}, func(_ context.Context, chunk *genkit.ModelResponseChunk) error {
			reasoning.WriteString(chunk.Reasoning())
			text.WriteString(chunk.Text())
			return nil
		})
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if got := reasoning.String(); got != "Think carefully." {
		t.Errorf("streamed reasoning = %q, want %q", got, "Think carefully.")
	}
	if got := text.String(); got != "Hello there!" {
		t.Errorf("streamed text = %q, want %q", got, "Hello there!")
	}
	if got := resp.Reasoning(); got != "Think carefully." {
		t.Errorf("Reasoning() = %q, want %q", got, "Think carefully.")
	}
	if got := string(metadataSignature(resp.Message.Content[0].Metadata)); got != "sig-1" {
		t.Errorf("final signature = %q, want the streamed %q", got, "sig-1")
	}
	if got := resp.Text(); got != "Hello there!" {
		t.Errorf("Text() = %q, want %q", got, "Hello there!")
	}
}

// TestGenerateStreamOmitStreamOptions pins both sides of
// [OpenAICompatible.OmitStreamOptions]: a stream asks for usage through
// stream_options unless the provider rejects the field, in which case the
// field is left out entirely.
func TestGenerateStreamOmitStreamOptions(t *testing.T) {
	for _, omit := range []bool{false, true} {
		var body map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode request: %v", err)
			}
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: "+`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
		}))
		client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("stub"))
		_, err := NewModelGenerator(&client, "m").
			withOmitStreamOptions(omit).
			WithMessages([]*genkit.Message{genkit.NewUserTextMessage("hi")}).
			Generate(context.Background(), &genkit.ModelRequest{}, func(context.Context, *genkit.ModelResponseChunk) error { return nil })
		srv.Close()
		if err != nil {
			t.Fatalf("omit=%v: Generate() error = %v", omit, err)
		}
		_, sent := body["stream_options"]
		if sent == omit {
			t.Errorf("omit=%v: stream_options sent = %v, want %v", omit, sent, !omit)
		}
	}
}

// newGen returns a ModelGenerator with a nil client; only local tool-shaping
// logic is exercised, so no network call is made.
func newGen() *ModelGenerator {
	return NewModelGenerator((*openai.Client)(nil), "test-model")
}

// newStubGen returns a ModelGenerator pointed at a stub OpenAI-compatible
// endpoint that replies with body, so both generate paths can be exercised
// without a live API key.
func newStubGen(t *testing.T, contentType, body string) *ModelGenerator {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("stub"))
	return NewModelGenerator(&client, "test-model")
}

// Regression test for #4683: the streaming path used to leave Request as an
// empty &genkit.ModelRequest{}, so History() dropped every input message.
func TestGeneratePreservesRequest(t *testing.T) {
	messages := []*genkit.Message{
		genkit.NewUserTextMessage("first user turn"),
		genkit.NewModelTextMessage("first model turn"),
		genkit.NewUserTextMessage("second user turn"),
	}

	const streamBody = `data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{"role":"assistant","content":"answer"},"finish_reason":null}]}

data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

`
	const completeBody = `{"id":"1","object":"chat.completion","created":1,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"answer"},"finish_reason":"stop"}]}`

	for _, tc := range []struct {
		name        string
		contentType string
		body        string
		handleChunk func(context.Context, *genkit.ModelResponseChunk) error
	}{
		{"streaming", "text/event-stream", streamBody, func(context.Context, *genkit.ModelResponseChunk) error { return nil }},
		{"complete", "application/json", completeBody, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &genkit.ModelRequest{Messages: messages}
			resp, err := newStubGen(t, tc.contentType, tc.body).
				WithMessages(messages).
				Generate(context.Background(), req, tc.handleChunk)
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if resp.Request != req {
				t.Fatalf("Request = %#v, want the originating request", resp.Request)
			}
			if got := len(resp.History()); got != len(messages)+1 {
				t.Errorf("len(History()) = %d, want %d (inputs plus model reply)", got, len(messages)+1)
			}
		})
	}
}

func TestConvertChatCompletionToModelResponseProviderFinishReasons(t *testing.T) {
	for finishReason, want := range map[string]genkit.FinishReason{
		"sensitive":                     genkit.FinishReasonBlocked,
		"model_context_window_exceeded": genkit.FinishReasonLength,
		"network_error":                 genkit.FinishReasonOther,
		"insufficient_system_resource":  genkit.FinishReasonOther,
		// A gateway reports an upstream provider failure this way, on a 200.
		"error": genkit.FinishReasonOther,
		// xAI documents three finish reasons and this is one of them, so an
		// unmapped end_turn would report ordinary answers as unknown.
		"end_turn": genkit.FinishReasonStop,
		// Mistral's name for a generation cut off by the context length.
		"model_length": genkit.FinishReasonLength,
	} {
		t.Run(finishReason, func(t *testing.T) {
			completion := &openai.ChatCompletion{
				Choices: []openai.ChatCompletionChoice{{
					FinishReason: finishReason,
					Message: openai.ChatCompletionMessage{
						Role: "assistant",
					},
				}},
			}
			resp, err := convertChatCompletionToModelResponse(completion, false)
			if err != nil {
				t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
			}
			if resp.FinishReason != want {
				t.Errorf("FinishReason = %q, want %q", resp.FinishReason, want)
			}
		})
	}
}

// TestConvertUsage pins how each provider's usage maps onto the
// [genkit.GenerationUsage] convention. The OpenAI, xAI, and DeepSeek reasoning
// rows are usage those providers returned live. OpenAI and DeepSeek count reasoning inside completion_tokens, so passing
// that through beside ThoughtsTokens counted reasoning twice; xAI counts it
// beside completion_tokens, so subtracting it there would count it never.
func TestConvertUsage(t *testing.T) {
	for _, tc := range []struct {
		name     string
		usage    string
		separate bool
		want     genkit.GenerationUsage
	}{
		{
			name:  "openai reasoning inside completion",
			usage: `{"prompt_tokens":4806,"completion_tokens":76,"total_tokens":4882,"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":64,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}}`,
			want:  genkit.GenerationUsage{InputTokens: 4806, OutputTokens: 12, ThoughtsTokens: 64, TotalTokens: 4882},
		},
		{
			name:  "xai reasoning beside completion",
			usage: `{"prompt_tokens":5294,"completion_tokens":3,"total_tokens":5508,"prompt_tokens_details":{"text_tokens":5294,"audio_tokens":0,"image_tokens":0,"cached_tokens":5248},"completion_tokens_details":{"reasoning_tokens":211,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0},"num_sources_used":0}`,
			want:  genkit.GenerationUsage{InputTokens: 5294, OutputTokens: 3, ThoughtsTokens: 211, CachedContentTokens: 5248, TotalTokens: 5508},
		},
		{
			// A stream's final chunk may leave total_tokens out, which takes
			// away the total the undeclared case decides by.
			name:     "xai declared, no total",
			usage:    `{"prompt_tokens":5294,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":5248},"completion_tokens_details":{"reasoning_tokens":211}}`,
			separate: true,
			want:     genkit.GenerationUsage{InputTokens: 5294, OutputTokens: 3, ThoughtsTokens: 211, CachedContentTokens: 5248, TotalTokens: 5508},
		},
		{
			name:  "deepseek cache hit",
			usage: `{"prompt_tokens":4826,"completion_tokens":71,"total_tokens":4897,"prompt_tokens_details":{"cached_tokens":4608},"completion_tokens_details":{"reasoning_tokens":67},"prompt_cache_hit_tokens":4608,"prompt_cache_miss_tokens":218}`,
			want:  genkit.GenerationUsage{InputTokens: 4826, OutputTokens: 4, ThoughtsTokens: 67, CachedContentTokens: 4608, TotalTokens: 4897},
		},
		{
			name:  "deepseek cache hit without details",
			usage: `{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_cache_hit_tokens":6,"prompt_cache_miss_tokens":4}`,
			want:  genkit.GenerationUsage{InputTokens: 10, OutputTokens: 2, CachedContentTokens: 6, TotalTokens: 12},
		},
		{
			name:  "openrouter cache write",
			usage: `{"prompt_tokens":194,"completion_tokens":2,"total_tokens":196,"prompt_tokens_details":{"cached_tokens":0,"cache_write_tokens":100,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}}`,
			want:  genkit.GenerationUsage{InputTokens: 194, OutputTokens: 2, CacheWriteTokens: 100, TotalTokens: 196},
		},
		{
			name:  "no total reported",
			usage: `{"prompt_tokens":10,"completion_tokens":7,"completion_tokens_details":{"reasoning_tokens":5}}`,
			want:  genkit.GenerationUsage{InputTokens: 10, OutputTokens: 2, ThoughtsTokens: 5, TotalTokens: 17},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var u openai.CompletionUsage
			if err := json.Unmarshal([]byte(tc.usage), &u); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}
			got := convertUsage(u, tc.separate)
			got.Custom = nil
			if !reflect.DeepEqual(*got, tc.want) {
				t.Errorf("convertUsage() = %+v, want %+v", *got, tc.want)
			}
		})
	}
}

// TestConvertChatCompletionToModelResponseCitations pins that the sources
// behind a live-search answer survive the conversion. They arrive in a
// response field of xAI's own that the SDK does not model, and a caller who
// asked for citations has no other way to read them back.
func TestConvertChatCompletionToModelResponseCitations(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want []any
	}{
		{
			name: "citations alongside a system fingerprint",
			body: `"system_fingerprint":"fp_1","citations":["https://x.com/xai","https://x.ai"]`,
			want: []any{"https://x.com/xai", "https://x.ai"},
		},
		{
			// The fingerprint is nullable, and gating the metadata on it would
			// drop the citations of every response that omits it.
			name: "citations without a system fingerprint",
			body: `"citations":["https://x.ai"]`,
			want: []any{"https://x.ai"},
		},
		{
			name: "no citations",
			body: `"system_fingerprint":"fp_1"`,
			want: nil,
		},
		{
			name: "null citations",
			body: `"citations":null`,
			want: nil,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var completion openai.ChatCompletion
			if err := json.Unmarshal([]byte(`{
				"id":"1","object":"chat.completion","created":1,"model":"grok-4.6",`+tc.body+`,
				"choices":[{"index":0,"message":{"role":"assistant","content":"answer"},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
			}`), &completion); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}

			resp, err := convertChatCompletionToModelResponse(&completion, false)
			if err != nil {
				t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
			}
			raw, _ := resp.Raw.(map[string]any)
			got, _ := raw["citations"].([]any)
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("raw[citations] = %#v, want %#v", got, tc.want)
			}
		})
	}
}

// TestConvertChatCompletionToModelResponseSearchUsage pins the usage counts
// xAI reports that OpenAI's shape has no field for.
func TestConvertChatCompletionToModelResponseSearchUsage(t *testing.T) {
	var completion openai.ChatCompletion
	if err := json.Unmarshal([]byte(`{
		"id":"1","object":"chat.completion","created":1,"model":"grok-4.6",
		"choices":[{"index":0,"message":{"role":"assistant","content":"answer"},"finish_reason":"end_turn"}],
		"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"num_sources_used":3,
			"prompt_tokens_details":{"image_tokens":7}}
	}`), &completion); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}

	resp, err := convertChatCompletionToModelResponse(&completion, false)
	if err != nil {
		t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
	}
	for name, want := range map[string]float64{"numSourcesUsed": 3, "imageTokens": 7} {
		if got := resp.Usage.Custom[name]; got != want {
			t.Errorf("Usage.Custom[%q] = %v, want %v", name, got, want)
		}
	}
}

// TestConvertChatCompletionToModelResponseCost pins that the price a gateway
// charged for a request survives, as the fraction it arrived as. Knowing what
// a request cost is a main reason to route through a gateway, and the value is
// a usage field the OpenAI SDK does not model.
// TestConvertChatCompletionToModelResponseCost pins that the price a gateway
// reports reaches the usage on presence rather than value: a free-tier request
// is priced at an explicit zero, which is an answer, while a provider that
// does not price requests has no cost field and must not gain one.
func TestConvertChatCompletionToModelResponseCost(t *testing.T) {
	for name, tc := range map[string]struct {
		usage string
		want  float64
		keyed bool
	}{
		"fraction kept":       {`{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cost":0.00042}`, 0.00042, true},
		"explicit zero kept":  {`{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cost":0}`, 0, true},
		"absent stays absent": {`{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}`, 0, false},
	} {
		t.Run(name, func(t *testing.T) {
			var completion openai.ChatCompletion
			if err := json.Unmarshal([]byte(`{
				"id":"1","object":"chat.completion","created":1,"model":"openai/gpt-5",
				"choices":[{"index":0,"message":{"role":"assistant","content":"answer"},"finish_reason":"stop"}],
				"usage":`+tc.usage+`
			}`), &completion); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}

			resp, err := convertChatCompletionToModelResponse(&completion, false)
			if err != nil {
				t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
			}
			got, keyed := resp.Usage.Custom["cost"]
			if keyed != tc.keyed {
				t.Errorf("Usage.Custom has \"cost\" = %t, want %t", keyed, tc.keyed)
			}
			if got != tc.want {
				t.Errorf("Usage.Custom[\"cost\"] = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestConvertChatCompletionToModelResponseProviderFailure pins that a provider
// failing part-way through a generation is not read as a complete answer. The
// gateway has already committed a 200 by then, so the response is well-formed
// and carries the text produced before the failure; the reason it stopped is
// only in the error object beside the choice.
func TestConvertChatCompletionToModelResponseProviderFailure(t *testing.T) {
	var completion openai.ChatCompletion
	if err := json.Unmarshal([]byte(`{
		"id":"1","object":"chat.completion","created":1,"model":"openai/gpt-5",
		"choices":[{"index":0,"message":{"role":"assistant","content":"partial out"},
			"finish_reason":"error","native_finish_reason":"provider_error",
			"error":{"code":502,"message":"Provider returned error","metadata":{"error_type":"provider_unavailable"}}}],
		"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}
	}`), &completion); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}

	resp, err := convertChatCompletionToModelResponse(&completion, false)
	if err != nil {
		t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
	}
	if resp.FinishReason != genkit.FinishReasonOther {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, genkit.FinishReasonOther)
	}
	if want := "Provider returned error"; resp.FinishMessage != want {
		t.Errorf("FinishMessage = %q, want %q so the caller can tell a failure from an answer",
			resp.FinishMessage, want)
	}
	// The partial output is what the gateway returns the 200 for, so it stays.
	if want := "partial out"; resp.Text() != want {
		t.Errorf("Text() = %q, want %q", resp.Text(), want)
	}
	// The code and the typed error_type ride whole on the response metadata:
	// telling a rate limit from a dead upstream needs them, and the finish
	// message carries only the prose.
	raw, _ := resp.Raw.(map[string]any)
	failure, _ := raw["error"].(map[string]any)
	if got, _ := failure["code"].(float64); got != 502 {
		t.Errorf("raw[error][code] = %v, want 502", failure["code"])
	}
	metadata, _ := failure["metadata"].(map[string]any)
	if want := "provider_unavailable"; metadata["error_type"] != want {
		t.Errorf("raw[error][metadata][error_type] = %v, want %q", metadata["error_type"], want)
	}
}

// TestConvertChatCompletionToModelResponseErrorBesideStop pins that a choice
// that finished cleanly keeps an empty FinishMessage even when an error-shaped
// extra rides beside it: a finish message on a stop reads as the reason
// generation ended, which a warning is not. The object itself still reaches
// the response metadata.
func TestConvertChatCompletionToModelResponseErrorBesideStop(t *testing.T) {
	var completion openai.ChatCompletion
	if err := json.Unmarshal([]byte(`{
		"id":"1","object":"chat.completion","created":1,"model":"openai/gpt-5",
		"choices":[{"index":0,"message":{"role":"assistant","content":"answer"},
			"finish_reason":"stop",
			"error":{"code":299,"message":"deprecation warning"}}],
		"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}
	}`), &completion); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}

	resp, err := convertChatCompletionToModelResponse(&completion, false)
	if err != nil {
		t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
	}
	if resp.FinishReason != genkit.FinishReasonStop {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, genkit.FinishReasonStop)
	}
	if resp.FinishMessage != "" {
		t.Errorf("FinishMessage = %q, want empty on a choice that finished cleanly", resp.FinishMessage)
	}
	raw, _ := resp.Raw.(map[string]any)
	if _, ok := raw["error"].(map[string]any); !ok {
		t.Errorf("raw[error] = %#v, want the object kept on the metadata", raw["error"])
	}
}

// TestConvertChatCompletionToModelResponseNoErrorObject pins that an ordinary
// answer reports no finish message, so the failure path above cannot report
// one where there was no failure.
func TestConvertChatCompletionToModelResponseNoErrorObject(t *testing.T) {
	var completion openai.ChatCompletion
	if err := json.Unmarshal([]byte(`{
		"id":"1","object":"chat.completion","created":1,"model":"openai/gpt-5",
		"choices":[{"index":0,"message":{"role":"assistant","content":"answer"},"finish_reason":"stop"}],
		"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}
	}`), &completion); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}

	resp, err := convertChatCompletionToModelResponse(&completion, false)
	if err != nil {
		t.Fatalf("convertChatCompletionToModelResponse() error = %v", err)
	}
	if resp.FinishMessage != "" {
		t.Errorf("FinishMessage = %q, want empty on a response carrying no error", resp.FinishMessage)
	}
}

// TestGenerateStreamReportsUsage pins that a stream asks for its token usage
// and reports every part of it. The usage rides on a final chunk the request
// has to opt into, and [openai.ChatCompletionAccumulator] sums only the three
// top-level counts, so without both halves a streamed response reports zero
// tokens or loses the reasoning and cache breakdowns.
func TestGenerateStreamReportsUsage(t *testing.T) {
	var includeUsage bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			StreamOptions struct {
				IncludeUsage bool `json:"include_usage"`
			} `json:"stream_options"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		includeUsage = body.StreamOptions.IncludeUsage

		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range []string{
			`{"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{"role":"assistant","content":"answer"},"finish_reason":null},{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}`,
			`{"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"prompt_cache_hit_tokens":6,"prompt_cache_miss_tokens":4,"completion_tokens_details":{"reasoning_tokens":5},"cost":0.00042}}`,
		} {
			_, _ = io.WriteString(w, "data: "+event+"\n\n")
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)

	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("stub"))
	messages := []*genkit.Message{genkit.NewUserTextMessage("hi")}
	resp, err := NewModelGenerator(&client, "test-model").
		WithMessages(messages).
		Generate(context.Background(), &genkit.ModelRequest{Messages: messages},
			func(context.Context, *genkit.ModelResponseChunk) error { return nil })
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}

	if !includeUsage {
		t.Error("stream_options.include_usage = false, want the stream to ask for its usage")
	}
	for _, tc := range []struct {
		field string
		got   int
		want  int
	}{
		{"InputTokens", resp.Usage.InputTokens, 10},
		{"OutputTokens", resp.Usage.OutputTokens, 2},
		{"TotalTokens", resp.Usage.TotalTokens, 17},
		{"ThoughtsTokens", resp.Usage.ThoughtsTokens, 5},
		{"CachedContentTokens", resp.Usage.CachedContentTokens, 6},
	} {
		if tc.got != tc.want {
			t.Errorf("%s = %d, want %d", tc.field, tc.got, tc.want)
		}
	}
	// The price rides on the same final chunk and is a fraction, so it is
	// checked apart from the counts.
	if got := resp.Usage.Custom["cost"]; got != 0.00042 {
		t.Errorf("Usage.Custom[\"cost\"] = %v, want 0.00042 carried out of the stream", got)
	}
}

// TestGenerateStreamReportsCitations pins that a streamed live search reports
// its sources too. [openai.ChatCompletionAccumulator] rebuilds the completion
// from the fields it models, so citations that arrive on a chunk are lost
// unless they are carried out of the stream directly.
func TestGenerateStreamReportsCitations(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range []string{
			`{"id":"1","object":"chat.completion.chunk","created":1,"model":"grok-4.6","choices":[{"index":0,"delta":{"role":"assistant","content":"answer"},"finish_reason":null}]}`,
			`{"id":"1","object":"chat.completion.chunk","created":1,"model":"grok-4.6","choices":[{"index":0,"delta":{},"finish_reason":"end_turn"}],"citations":["https://x.ai"]}`,
		} {
			_, _ = io.WriteString(w, "data: "+event+"\n\n")
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)

	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("stub"))
	messages := []*genkit.Message{genkit.NewUserTextMessage("what is new?")}
	resp, err := NewModelGenerator(&client, "grok-4.6").
		WithMessages(messages).
		Generate(context.Background(), &genkit.ModelRequest{Messages: messages},
			func(context.Context, *genkit.ModelResponseChunk) error { return nil })
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}

	raw, _ := resp.Raw.(map[string]any)
	got, _ := raw["citations"].([]any)
	if want := []any{"https://x.ai"}; !reflect.DeepEqual(got, want) {
		t.Errorf("raw[citations] = %#v, want %#v", got, want)
	}
	if resp.FinishReason != genkit.FinishReasonStop {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, genkit.FinishReasonStop)
	}
}

// TestGenerateStreamReportsProviderFailure covers a stream whose failing choice
// carries the error object, the shape a gateway reports a failure on the
// response as a whole with. It is told apart from a complete answer the same
// way a non-streamed one is: the object rides on a chunk's raw choice, which
// [openai.ChatCompletionAccumulator] rebuilds from the fields it models, so the
// failure is lost unless it is carried out of the stream directly. A failure
// reported at the top level of a chunk takes the other path, covered by
// [TestGenerateStreamTopLevelFailureEndsStream].
func TestGenerateStreamReportsProviderFailure(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range []string{
			`{"id":"1","object":"chat.completion.chunk","created":1,"model":"openai/gpt-5","choices":[{"index":0,"delta":{"role":"assistant","content":"partial out"},"finish_reason":null}]}`,
			`{"id":"1","object":"chat.completion.chunk","created":1,"model":"openai/gpt-5","choices":[{"index":0,"delta":{},"finish_reason":"error","native_finish_reason":"provider_error","error":{"code":502,"message":"Provider returned error","metadata":{"error_type":"provider_unavailable"}}}]}`,
		} {
			_, _ = io.WriteString(w, "data: "+event+"\n\n")
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)

	client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("stub"))
	messages := []*genkit.Message{genkit.NewUserTextMessage("hi")}
	resp, err := NewModelGenerator(&client, "openai/gpt-5").
		WithMessages(messages).
		Generate(context.Background(), &genkit.ModelRequest{Messages: messages},
			func(context.Context, *genkit.ModelResponseChunk) error { return nil })
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}

	if resp.FinishReason != genkit.FinishReasonOther {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, genkit.FinishReasonOther)
	}
	if want := "Provider returned error"; resp.FinishMessage != want {
		t.Errorf("FinishMessage = %q, want %q carried out of the stream", resp.FinishMessage, want)
	}
	// The partial output is what the gateway returns the 200 for, so it stays.
	if want := "partial out"; resp.Text() != want {
		t.Errorf("Text() = %q, want %q", resp.Text(), want)
	}
	raw, _ := resp.Raw.(map[string]any)
	failure, _ := raw["error"].(map[string]any)
	if got, _ := failure["code"].(float64); got != 502 {
		t.Errorf("raw[error][code] = %v, want 502", failure["code"])
	}
}

// TestGenerateStreamTopLevelFailureEndsStream covers the other shape: a gateway
// whose upstream dies part-way through a stream reports it at the top level of
// a chunk rather than on the choice. The SDK looks for that field before it
// unmarshals and ends the stream when it finds one, so the chunk never reaches
// the loop and no response is assembled.
//
// What the model generated first has already reached the callback, so the test
// pins that too: the failure costs the aggregate response, not the output. That
// is what keeps the failure retryable, since retry and fallback middleware read
// the error rather than the finish reason, and a truncated answer returned as a
// success would reach neither.
func TestGenerateStreamTopLevelFailureEndsStream(t *testing.T) {
	// The code the gateway reports decides the status the failure carries,
	// as an HTTP status or a status name in any case and dash style. A code
	// that maps to nothing stays unclassified rather than becoming Unknown,
	// which the retry middleware would give up on, and so does a provider's
	// own numbering.
	for name, tc := range map[string]struct {
		code string // the code's JSON value
		want status.Name
	}{
		"rate limited upstream": {code: `429`, want: status.ResourceExhausted},
		"dead upstream":         {code: `502`, want: status.Internal},
		"unmapped code":         {code: `402`, want: ""},
		"status name":           {code: `"resource-exhausted"`, want: status.ResourceExhausted},
		"unknown name":          {code: `"model_overloaded"`, want: ""},
		"provider numbering":    {code: `1302`, want: ""},
	} {
		t.Run(name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				for _, event := range []string{
					`{"id":"1","object":"chat.completion.chunk","created":1,"model":"openai/gpt-5","choices":[{"index":0,"delta":{"role":"assistant","content":"partial out"},"finish_reason":null}]}`,
					fmt.Sprintf(`{"id":"1","object":"chat.completion.chunk","created":1,"model":"openai/gpt-5","provider":"Together","error":{"code":%s,"message":"Provider disconnected","metadata":{"error_type":"provider_unavailable"}},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error","native_finish_reason":"provider_error"}]}`, tc.code),
				} {
					_, _ = io.WriteString(w, "data: "+event+"\n\n")
				}
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
			}))
			t.Cleanup(srv.Close)

			client := openai.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("stub"))
			messages := []*genkit.Message{genkit.NewUserTextMessage("hi")}
			var streamed strings.Builder
			resp, err := NewModelGenerator(&client, "openai/gpt-5").
				WithMessages(messages).
				Generate(context.Background(), &genkit.ModelRequest{Messages: messages},
					func(_ context.Context, chunk *genkit.ModelResponseChunk) error {
						streamed.WriteString(chunk.Text())
						return nil
					})
			if err == nil {
				t.Fatal("Generate() error = nil, want the stream failure reported")
			}
			if resp != nil {
				t.Errorf("Generate() response = %v, want nil", resp)
			}
			// The generated text is not lost with the response: a streaming
			// caller was handed it as it arrived.
			if want := "partial out"; streamed.String() != want {
				t.Errorf("streamed text = %q, want %q", streamed.String(), want)
			}
			// The gateway's own wording is what says which upstream failed and
			// why, so it has to survive the wrapping.
			if want := "Provider disconnected"; !strings.Contains(err.Error(), want) {
				t.Errorf("error = %q, want it to carry %q", err, want)
			}
			got, classified := status.Classified(err)
			if tc.want == "" {
				if classified {
					t.Errorf("status = %q, want the error left unclassified", got)
				}
				return
			}
			if !classified || got != tc.want {
				t.Errorf("status = %q (classified %v), want %q", got, classified, tc.want)
			}
		})
	}
}

func TestWithMessagesPreservesReasoningContent(t *testing.T) {
	g := newGen().WithMessages([]*genkit.Message{{
		Role: genkit.RoleModel,
		Content: []*genkit.Part{
			genkit.NewReasoningPart("Think carefully.", nil),
			genkit.NewTextPart("Final answer"),
		},
	}})
	if g.err != nil {
		t.Fatalf("WithMessages() error = %v", g.err)
	}

	data, err := json.Marshal(g.messages[0])
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	var message map[string]any
	if err := json.Unmarshal(data, &message); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	if got := message["reasoning_content"]; got != "Think carefully." {
		t.Errorf("reasoning_content = %v, want %q", got, "Think carefully.")
	}
	if got := message["content"]; got != "Final answer" {
		t.Errorf("content = %v, want %q", got, "Final answer")
	}
}

// TestReasoningContentRoundTrip covers #6761: DeepSeek often answers a tool
// call with an empty reasoning_content, and rejects a replayed tool call it
// cannot match to its own reply unless the turn carries that field. An empty
// field has to come back as an empty reasoning part and go out again, while a
// reply with no reasoning field must not gain one, since not every provider
// accepts it.
func TestReasoningContentRoundTrip(t *testing.T) {
	const toolCall = `"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"filePath\":\"notes.txt\"}"}}]`
	streamBody := func(reasoning string) string {
		return `data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{"role":"assistant","content":null,"reasoning_content":` + reasoning + `},"finish_reason":null}]}

data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{"content":"Reading it.","reasoning_content":null},"finish_reason":null}]}

data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{` + toolCall + `},"finish_reason":null}]}

data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

`
	}
	completeBody := func(reasoning string) string {
		return `{"id":"1","object":"chat.completion","created":1,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"Reading it.","reasoning_content":` + reasoning + `,` + toolCall + `},"finish_reason":"tool_calls"}]}`
	}

	for _, tc := range []struct {
		name          string
		contentType   string
		body          string
		stream        bool
		wantReasoning bool
	}{
		{"streaming empty", "text/event-stream", streamBody(`""`), true, true},
		{"complete empty", "application/json", completeBody(`""`), false, true},
		{"streaming null", "text/event-stream", streamBody(`null`), true, false},
		{"complete null", "application/json", completeBody(`null`), false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var handleChunk func(context.Context, *genkit.ModelResponseChunk) error
			if tc.stream {
				handleChunk = func(context.Context, *genkit.ModelResponseChunk) error { return nil }
			}
			user := genkit.NewUserTextMessage("Read notes.txt")
			req := &genkit.ModelRequest{Messages: []*genkit.Message{user}}
			resp, err := newStubGen(t, tc.contentType, tc.body).
				WithMessages(req.Messages).
				Generate(context.Background(), req, handleChunk)
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if got := slices.ContainsFunc(resp.Message.Content, (*genkit.Part).IsReasoning); got != tc.wantReasoning {
				t.Fatalf("response has a reasoning part = %v, want %v (content %#v)", got, tc.wantReasoning, resp.Message.Content)
			}

			g := newGen().WithMessages([]*genkit.Message{user, resp.Message})
			if g.err != nil {
				t.Fatalf("WithMessages() error = %v", g.err)
			}
			data, err := json.Marshal(g.messages[1])
			if err != nil {
				t.Fatalf("json.Marshal() error = %v", err)
			}
			var message map[string]any
			if err := json.Unmarshal(data, &message); err != nil {
				t.Fatalf("json.Unmarshal() error = %v", err)
			}
			got, ok := message["reasoning_content"]
			if ok != tc.wantReasoning || (ok && got != "") {
				t.Errorf("replayed assistant turn = %s, want reasoning_content present = %v and empty", data, tc.wantReasoning)
			}
		})
	}
}

func TestWithMessagesSkipsNilMessagesAndParts(t *testing.T) {
	g := newGen().WithMessages([]*genkit.Message{
		nil,
		{
			Role:    genkit.RoleSystem,
			Content: []*genkit.Part{nil, genkit.NewTextPart("System prompt")},
		},
		{
			Role: genkit.RoleModel,
			Content: []*genkit.Part{
				nil,
				genkit.NewReasoningPart("Reasoning", nil),
				genkit.NewTextPart("Answer"),
			},
		},
		{
			Role:    genkit.RoleTool,
			Content: []*genkit.Part{nil},
		},
		{
			Role:    genkit.RoleUser,
			Content: []*genkit.Part{nil, genkit.NewTextPart("Question")},
		},
	})
	if g.err != nil {
		t.Fatalf("WithMessages() error = %v", g.err)
	}
	if got := len(g.messages); got != 3 {
		t.Fatalf("messages = %d, want 3 non-empty messages", got)
	}
}

// TestWithMessagesMediaParts pins the content part each media type is sent
// as. Audio and PDFs once went out as image_url, which providers reject or
// misread.
func TestWithMessagesMediaParts(t *testing.T) {
	const pdf = "data:application/pdf;base64,JVBERi0xLjQ="
	tests := []struct {
		name       string
		mediaTypes []string
		part       *genkit.Part
		want       string
	}{
		{
			name: "image data URI",
			part: genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="),
			want: `{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}`,
		},
		{
			name: "remote media of no type stays an image",
			part: genkit.NewMediaPart("", "https://example.com/cat"),
			want: `{"type":"image_url","image_url":{"url":"https://example.com/cat"}}`,
		},
		{
			name: "wav",
			part: genkit.NewMediaPart("audio/x-wav", "data:audio/x-wav;base64,UklGRg=="),
			want: `{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}}`,
		},
		{
			name: "mpeg",
			part: genkit.NewMediaPart("audio/mpeg", "data:audio/mpeg;base64,SUQz"),
			want: `{"type":"input_audio","input_audio":{"data":"SUQz","format":"mp3"}}`,
		},
		{
			name: "pdf typed by its data URI",
			part: genkit.NewMediaPart("", pdf),
			want: `{"type":"file","file":{"file_data":"` + pdf + `","filename":"file.pdf"}}`,
		},
		{
			name: "plain data URI is sent as base64",
			part: genkit.NewMediaPart("text/plain", "data:text/plain,hi"),
			want: `{"type":"file","file":{"file_data":"data:text/plain;base64,aGk=","filename":"file.txt"}}`,
		},
		{
			name:       "empty media types accept every type",
			mediaTypes: []string{},
			part:       genkit.NewMediaPart("audio/mpeg", "data:audio/mpeg;base64,SUQz"),
			want:       `{"type":"input_audio","input_audio":{"data":"SUQz","format":"mp3"}}`,
		},
		{
			name:       "accepted by a wildcard",
			mediaTypes: []string{"image/*", "application/pdf"},
			part:       genkit.NewMediaPart("application/pdf", pdf),
			want:       `{"type":"file","file":{"file_data":"` + pdf + `","filename":"file.pdf"}}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newGen().withMediaTypes(tt.mediaTypes).WithMessages([]*genkit.Message{
				genkit.NewUserMessage(tt.part),
			})
			if g.err != nil {
				t.Fatalf("WithMessages() error = %v", g.err)
			}
			raw, err := json.Marshal(g.messages[0].OfUser.Content.OfArrayOfContentParts[0])
			if err != nil {
				t.Fatal(err)
			}
			var got, want any
			if err := json.Unmarshal(raw, &got); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal([]byte(tt.want), &want); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("content part = %s, want %s", raw, tt.want)
			}
		})
	}
}

// TestWithMessagesRejectsUnsendableMedia pins that media no content part can
// carry fails the request instead of reaching the provider, which may strip
// it and answer as if it was never sent.
func TestWithMessagesRejectsUnsendableMedia(t *testing.T) {
	tests := []struct {
		name       string
		mediaTypes []string
		part       *genkit.Part
	}{
		{
			name: "remote pdf",
			part: genkit.NewMediaPart("application/pdf", "https://example.com/doc.pdf"),
		},
		{
			name: "video",
			part: genkit.NewMediaPart("video/mp4", "data:video/mp4;base64,AAAA"),
		},
		{
			name:       "type the provider does not read",
			mediaTypes: []string{"image/*"},
			part:       genkit.NewMediaPart("audio/wav", "data:audio/wav;base64,UklGRg=="),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newGen().withMediaTypes(tt.mediaTypes).WithMessages([]*genkit.Message{
				genkit.NewUserMessage(tt.part),
			})
			if got := status.Of(g.err); got != status.InvalidArgument {
				t.Errorf("WithMessages() error = %v, want INVALID_ARGUMENT", g.err)
			}
		})
	}
}

// jsonEqual reports whether got marshals to the same JSON value as want.
func jsonEqual(t *testing.T, got any, want string) (string, bool) {
	t.Helper()
	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var g, w any
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("bad want JSON: %v", err)
	}
	return string(raw), reflect.DeepEqual(g, w)
}

// TestWithMessagesToolResponseContent pins how a tool response's content
// reaches the model: text in the tool message after the output, media in a
// user message after it, and a note for media the model cannot take. Content
// was once dropped, so a tool that answers in content alone, as MCP tools
// do, reached the model as "null".
func TestWithMessagesToolResponseContent(t *testing.T) {
	const png = "data:image/png;base64,AAA"
	const pdf = "data:application/pdf;base64,JVBERi0xLjQ="
	tests := []struct {
		name       string
		noMedia    bool
		mediaTypes []string
		resp       *genkit.ToolResponse
		want       string
	}{
		{
			name: "output, text, image, unsupported media, and resource",
			resp: &genkit.ToolResponse{
				Ref:    "call_1",
				Name:   "screenshot",
				Output: map[string]any{"title": "Home"},
				Content: []*genkit.Part{
					genkit.NewTextPart("caption"),
					genkit.NewMediaPart("image/png", png),
					genkit.NewMediaPart("application/gzip", "data:application/gzip;base64,H4sI"),
					genkit.NewResourcePart("demo://resource/1"),
				},
			},
			want: `[
				{"role":"tool","tool_call_id":"call_1","content":"{\"title\":\"Home\"}\n\ncaption\n\n[application/gzip content omitted: not supported by the model]\n\nResource: demo://resource/1\n\n[1 media part(s) follow in the next message]"},
				{"role":"user","content":[
					{"type":"text","text":"Media returned by tool \"screenshot\":"},
					{"type":"image_url","image_url":{"url":"` + png + `"}}
				]}
			]`,
		},
		{
			name: "content only sends no null output",
			resp: &genkit.ToolResponse{Ref: "call_1", Name: "search", Content: []*genkit.Part{genkit.NewTextPart("first"), genkit.NewTextPart("second")}},
			want: `[{"role":"tool","tool_call_id":"call_1","content":"first\n\nsecond"}]`,
		},
		{
			name: "string output is sent as it is",
			resp: &genkit.ToolResponse{Ref: "call_1", Name: "weather", Output: "sunny", Content: []*genkit.Part{genkit.NewTextPart("mild")}},
			want: `[{"role":"tool","tool_call_id":"call_1","content":"sunny\n\nmild"}]`,
		},
		{
			name: "no output and no content still answers the call",
			resp: &genkit.ToolResponse{Ref: "call_1", Name: "noop"},
			want: `[{"role":"tool","tool_call_id":"call_1","content":"null"}]`,
		},
		{
			name: "data part and inline text media",
			resp: &genkit.ToolResponse{Ref: "call_1", Name: "read", Content: []*genkit.Part{
				genkit.NewDataPart(map[string]any{"rows": 2}),
				genkit.NewMediaPart("text/csv", "data:text/csv;base64,YSxiCjEsMg=="),
			}},
			want: `[{"role":"tool","tool_call_id":"call_1","content":"{\"rows\":2}\n\na,b\n1,2"}]`,
		},
		{
			name:    "model without media gets a note for an image",
			noMedia: true,
			resp: &genkit.ToolResponse{Ref: "call_1", Name: "screenshot", Output: map[string]any{"ok": true}, Content: []*genkit.Part{
				genkit.NewMediaPart("image/png", png),
			}},
			want: `[{"role":"tool","tool_call_id":"call_1","content":"{\"ok\":true}\n\n[image/png content omitted: not supported by the model]"}]`,
		},
		{
			name:       "type the provider does not read gets a note",
			mediaTypes: []string{"image/*"},
			resp: &genkit.ToolResponse{Ref: "call_1", Name: "report", Content: []*genkit.Part{
				genkit.NewMediaPart("application/pdf", pdf),
			}},
			want: `[{"role":"tool","tool_call_id":"call_1","content":"[application/pdf content omitted: not supported by the model]"}]`,
		},
		{
			name: "inline pdf and wav are sent, other audio, video, and remote pdf are not",
			resp: &genkit.ToolResponse{Ref: "call_1", Name: "files", Content: []*genkit.Part{
				genkit.NewMediaPart("", pdf),
				genkit.NewMediaPart("audio/x-wav", "data:audio/x-wav;base64,UklGRg=="),
				genkit.NewMediaPart("audio/ogg", "data:audio/ogg;base64,T2dnUw=="),
				genkit.NewMediaPart("video/mp4", "data:video/mp4;base64,AAAA"),
				genkit.NewMediaPart("application/pdf", "https://example.com/doc.pdf"),
			}},
			want: `[
				{"role":"tool","tool_call_id":"call_1","content":"[audio/ogg content omitted: not supported by the model]\n\n[video/mp4 content omitted: not supported by the model]\n\n[application/pdf content omitted: not supported by the model]\n\n[2 media part(s) follow in the next message]"},
				{"role":"user","content":[
					{"type":"text","text":"Media returned by tool \"files\":"},
					{"type":"file","file":{"file_data":"` + pdf + `","filename":"file.pdf"}},
					{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}}
				]}
			]`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := newGen().withMedia(!tt.noMedia).withMediaTypes(tt.mediaTypes).WithMessages([]*genkit.Message{
				genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(tt.resp)),
			})
			if g.err != nil {
				t.Fatalf("WithMessages() error = %v", g.err)
			}
			if got, ok := jsonEqual(t, g.messages, tt.want); !ok {
				t.Errorf("messages = %s\nwant %s", got, tt.want)
			}
		})
	}
}

// TestWithMessagesToolMediaFollowsToolMessages pins where tool media goes
// when several calls answer at once: OpenAI requires the tool messages to
// follow the assistant message that made the calls with nothing in between,
// so the media of every response goes into one user message after the last
// of them, even when the responses come in separate tool messages.
func TestWithMessagesToolMediaFollowsToolMessages(t *testing.T) {
	shot := func(ref, name, url string) *genkit.Part {
		return genkit.NewToolResponsePart(&genkit.ToolResponse{
			Ref: ref, Name: name, Output: map[string]any{"ok": true},
			Content: []*genkit.Part{genkit.NewMediaPart("", url)},
		})
	}
	call := func(ref, name string) *genkit.Part {
		return genkit.NewToolRequestPart(&genkit.ToolRequest{Ref: ref, Name: name, Input: map[string]any{}})
	}
	const wantMedia = `{"role":"user","content":[
		{"type":"text","text":"Media returned by tool \"firstShot\":"},
		{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}},
		{"type":"text","text":"Media returned by tool \"secondShot\":"},
		{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BBB"}}
	]}`
	const toolContent = `{\"ok\":true}\n\n[1 media part(s) follow in the next message]`
	for name, tools := range map[string][]*genkit.Message{
		"one tool message": {
			genkit.NewMessage(genkit.RoleTool, nil, shot("call_1", "firstShot", "data:image/png;base64,AAA"), shot("call_2", "secondShot", "data:image/jpeg;base64,BBB")),
		},
		"a tool message per call": {
			genkit.NewMessage(genkit.RoleTool, nil, shot("call_1", "firstShot", "data:image/png;base64,AAA")),
			genkit.NewMessage(genkit.RoleTool, nil, shot("call_2", "secondShot", "data:image/jpeg;base64,BBB")),
		},
	} {
		t.Run(name, func(t *testing.T) {
			msgs := []*genkit.Message{genkit.NewModelMessage(call("call_1", "firstShot"), call("call_2", "secondShot"))}
			msgs = append(msgs, tools...)
			msgs = append(msgs, genkit.NewUserTextMessage("what changed?"))
			g := newGen().WithMessages(msgs)
			if g.err != nil {
				t.Fatalf("WithMessages() error = %v", g.err)
			}
			if got := len(g.messages); got != 5 {
				t.Fatalf("len(messages) = %d, want 5", got)
			}
			if g.messages[0].OfAssistant == nil {
				t.Errorf("messages[0] is not the assistant message")
			}
			want := `[
				{"role":"tool","tool_call_id":"call_1","content":"` + toolContent + `"},
				{"role":"tool","tool_call_id":"call_2","content":"` + toolContent + `"},
				` + wantMedia + `,
				{"role":"user","content":[{"type":"text","text":"what changed?"}]}
			]`
			if got, ok := jsonEqual(t, g.messages[1:], want); !ok {
				t.Errorf("messages[1:] = %s\nwant %s", got, want)
			}
		})
	}
}

// TestWithParams pins how a request is built on top of the config's params:
// a model the params carry pins the served model while an empty one falls
// back to the generator's, SDK-modeled fields land on their wire names, and
// provider-specific extra fields ride along.
func TestWithParams(t *testing.T) {
	if got := newGen().WithParams(openai.ChatCompletionNewParams{}).GetRequest().Model; got != "test-model" {
		t.Errorf("model = %q for empty params, want the generator's %q", got, "test-model")
	}

	params := openai.ChatCompletionNewParams{
		Model:       "test-model-2026-01-01",
		Temperature: openai.Float(0.3),
		TopP:        openai.Float(0.8),
	}
	params.SetExtraFields(map[string]any{
		"thinking": map[string]any{
			"type":           "enabled",
			"clear_thinking": false,
		},
	})

	g := newGen().WithParams(params)
	if g.err != nil {
		t.Fatalf("WithParams() error = %v", g.err)
	}

	request := marshalParams(t, *g.GetRequest())
	if got := request["model"]; got != "test-model-2026-01-01" {
		t.Errorf("model = %v, want the pinned %q", got, "test-model-2026-01-01")
	}
	if got := request["temperature"]; got != 0.3 {
		t.Errorf("temperature = %v, want 0.3", got)
	}
	if got := request["top_p"]; got != 0.8 {
		t.Errorf("top_p = %v, want 0.8", got)
	}
	thinking, ok := request["thinking"].(map[string]any)
	if !ok {
		t.Fatalf("thinking = %#v, want object", request["thinking"])
	}
	if got := thinking["type"]; got != "enabled" {
		t.Errorf("thinking.type = %v, want %q", got, "enabled")
	}
	if got := thinking["clear_thinking"]; got != false {
		t.Errorf("thinking.clear_thinking = %v, want false", got)
	}
}

// Only text parts become message content. A data part carries a blob, so
// concatenating it would put base64 on the wire; this matches [genkit.Message.Text].
func TestConcatenateContentSkipsNonTextParts(t *testing.T) {
	parts := []*genkit.Part{
		nil,
		genkit.NewTextPart("visible"),
		genkit.NewReasoningPart("thought", nil),
		nil,
		// Data and media parts carry their payload on Data (not Text) and must
		// not contribute to concatenated text.
		genkit.NewDataPart(map[string]any{"some": "data"}),
		genkit.NewMediaPart("image/png", "data:image/png;base64,AAAA"),
	}
	if got := concatenateTextContent(parts); got != "visible" {
		t.Errorf("concatenateTextContent() = %q, want %q", got, "visible")
	}
	if got := concatenateReasoningContent(parts); got != "thought" {
		t.Errorf("concatenateReasoningContent() = %q, want %q", got, "thought")
	}
}

func TestWithToolChoice(t *testing.T) {
	for _, toolChoice := range []genkit.ToolChoice{
		genkit.ToolChoiceAuto,
		genkit.ToolChoiceNone,
		genkit.ToolChoiceRequired,
	} {
		t.Run(string(toolChoice), func(t *testing.T) {
			g := newGen().WithToolChoice(toolChoice)
			if g.err != nil {
				t.Fatalf("WithToolChoice() error = %v", g.err)
			}
			if !g.request.ToolChoice.OfAuto.Valid() {
				t.Fatal("tool choice was not set")
			}
			if got := g.request.ToolChoice.OfAuto.Value; got != string(toolChoice) {
				t.Errorf("tool choice = %q, want %q", got, toolChoice)
			}
		})
	}
}

// TestToolChoiceOnTheWire pins what tool_choice the request carries: none
// without tools, the caller's choice with them, and "auto" in place of
// "required" once a tool response follows the last model message, so a forced
// tool call does not repeat until the turn limit.
func TestToolChoiceOnTheWire(t *testing.T) {
	tool := &genkit.ToolDefinition{Name: "getWeather", InputSchema: map[string]any{"type": "object"}}
	toolTurn := []*genkit.Message{
		genkit.NewUserTextMessage("Weather in Paris?"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "getWeather", Ref: "call_1", Input: map[string]any{}})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "getWeather", Ref: "call_1", Output: "sunny"})),
	}
	tests := []struct {
		name     string
		messages []*genkit.Message
		tools    []*genkit.ToolDefinition
		choice   genkit.ToolChoice
		want     any // nil: tool_choice omitted
	}{
		{"required first turn", []*genkit.Message{genkit.NewUserTextMessage("Weather in Paris?")}, []*genkit.ToolDefinition{tool}, genkit.ToolChoiceRequired, "required"},
		{"required after tool response", toolTurn, []*genkit.ToolDefinition{tool}, genkit.ToolChoiceRequired, "auto"},
		{"none after tool response", toolTurn, []*genkit.ToolDefinition{tool}, genkit.ToolChoiceNone, "none"},
		{"auto with tools", []*genkit.Message{genkit.NewUserTextMessage("hi")}, []*genkit.ToolDefinition{tool}, genkit.ToolChoiceAuto, "auto"},
		{"required without tools", []*genkit.Message{genkit.NewUserTextMessage("hi")}, nil, genkit.ToolChoiceRequired, nil},
		{"unset with tools", []*genkit.Message{genkit.NewUserTextMessage("hi")}, []*genkit.ToolDefinition{tool}, "", nil},
		// Middleware such as the filesystem one adds a user message after
		// the tool response; the call is still answered.
		{"required with a user message after the tool response", append(slices.Clone(toolTurn), genkit.NewUserTextMessage("Contents of a.txt: hello")), []*genkit.ToolDefinition{tool}, genkit.ToolChoiceRequired, "auto"},
		{"required after two tool responses", []*genkit.Message{
			genkit.NewUserTextMessage("Weather in Paris and Rome?"),
			genkit.NewModelMessage(
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "getWeather", Ref: "call_1", Input: map[string]any{}}),
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "getWeather", Ref: "call_2", Input: map[string]any{}})),
			genkit.NewMessage(genkit.RoleTool, nil,
				genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "getWeather", Ref: "call_1", Output: "sunny"}),
				genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "getWeather", Ref: "call_2", Output: "rain"})),
		}, []*genkit.ToolDefinition{tool}, genkit.ToolChoiceRequired, "auto"},
		{"required after a tool response and a trailing nil", append(slices.Clone(toolTurn), nil), []*genkit.ToolDefinition{tool}, genkit.ToolChoiceRequired, "auto"},
		// A model reply after the tool response closes that call; the next
		// user turn is a new request and is forced again.
		{"required on a new user turn", append(slices.Clone(toolTurn),
			genkit.NewModelTextMessage("It is sunny."), genkit.NewUserTextMessage("And tomorrow?")), []*genkit.ToolDefinition{tool}, genkit.ToolChoiceRequired, "required"},
	}
	for _, tt := range tests {
		for _, stream := range []bool{false, true} {
			name := tt.name
			if stream {
				name += " streaming"
			}
			t.Run(name, func(t *testing.T) {
				var body map[string]any
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					raw, _ := io.ReadAll(r.Body)
					if err := json.Unmarshal(raw, &body); err != nil {
						t.Errorf("unmarshal request: %v (%s)", err, raw)
					}
					if stream {
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = io.WriteString(w, "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
						return
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","model":"test-model",
					"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],
					"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
				}))
				defer server.Close()

				var cb func(context.Context, *genkit.ModelResponseChunk) error
				if stream {
					cb = func(context.Context, *genkit.ModelResponseChunk) error { return nil }
				}
				client := openai.NewClient(option.WithBaseURL(server.URL), option.WithAPIKey("test-key"))
				_, err := NewModelGenerator(&client, "test-model").
					WithMessages(tt.messages).
					WithTools(tt.tools).
					WithToolChoice(tt.choice).
					Generate(context.Background(), &genkit.ModelRequest{Messages: tt.messages, Tools: tt.tools, ToolChoice: tt.choice}, cb)
				if err != nil {
					t.Fatalf("Generate() error = %v", err)
				}
				got, ok := body["tool_choice"]
				if tt.want == nil {
					if ok {
						t.Errorf("tool_choice = %v, want it omitted", got)
					}
					return
				}
				if got != tt.want {
					t.Errorf("tool_choice = %v, want %v", got, tt.want)
				}
			})
		}
	}
}

func TestWithToolChoiceRejectsUnsupportedValue(t *testing.T) {
	g := newGen().WithToolChoice(genkit.ToolChoice("sometimes"))
	if g.err == nil {
		t.Fatal("WithToolChoice() error = nil, want unsupported tool choice error")
	}
}

// TestWithTools_StrictDefaultsOff verifies the default behavior of sending
// strict: false to OpenAI when the tool has no strict metadata.
func TestWithTools_StrictDefaultsOff(t *testing.T) {
	g := newGen().WithTools([]*genkit.ToolDefinition{
		{
			Name:        "ping",
			Description: "ping",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"msg": map[string]any{"type": "string"}},
			},
		},
	})
	if len(g.tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(g.tools))
	}
	fn := g.tools[0].Function
	if !fn.Strict.Valid() || fn.Strict.Value {
		t.Errorf("expected Strict=false by default, got valid=%v value=%v", fn.Strict.Valid(), fn.Strict.Value)
	}
	if _, present := fn.Parameters["additionalProperties"]; present {
		t.Errorf("expected no additionalProperties when strict is off, got %v", fn.Parameters["additionalProperties"])
	}
}

// TestWithTools_StrictOptIn verifies a tool with Metadata["strict"]=true is
// sent with Strict=true and additionalProperties: false applied recursively.
func TestWithTools_StrictOptIn(t *testing.T) {
	g := newGen().WithTools([]*genkit.ToolDefinition{
		{
			Name:        "weather",
			Description: "get weather",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"location": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"city": map[string]any{"type": "string"},
						},
					},
				},
			},
			Metadata: map[string]any{"strict": true},
		},
	})
	if len(g.tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(g.tools))
	}
	fn := g.tools[0].Function
	if !fn.Strict.Valid() || !fn.Strict.Value {
		t.Errorf("expected Strict=true, got valid=%v value=%v", fn.Strict.Valid(), fn.Strict.Value)
	}
	if fn.Parameters["additionalProperties"] != false {
		t.Errorf("expected top-level additionalProperties: false, got %v", fn.Parameters["additionalProperties"])
	}
	props, _ := fn.Parameters["properties"].(map[string]any)
	loc, _ := props["location"].(map[string]any)
	if loc["additionalProperties"] != false {
		t.Errorf("expected nested additionalProperties: false on location, got %v", loc["additionalProperties"])
	}
}

// TestWithTools_StrictExplicitFalse verifies an explicit opt-out matches the
// default: Strict=false and the schema is not enforced.
func TestWithTools_StrictExplicitFalse(t *testing.T) {
	g := newGen().WithTools([]*genkit.ToolDefinition{
		{
			Name:        "ping",
			Description: "ping",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"msg": map[string]any{"type": "string"}},
			},
			Metadata: map[string]any{"strict": false},
		},
	})
	fn := g.tools[0].Function
	if !fn.Strict.Valid() || fn.Strict.Value {
		t.Errorf("expected Strict=false, got valid=%v value=%v", fn.Strict.Valid(), fn.Strict.Value)
	}
	if _, present := fn.Parameters["additionalProperties"]; present {
		t.Errorf("expected no additionalProperties when strict is off, got %v", fn.Parameters["additionalProperties"])
	}
}

// TestWithTools_StrictDoesNotMutateCallerSchema guards against the caller's
// input schema being mutated in place by strict-mode enforcement.
func TestWithTools_StrictDoesNotMutateCallerSchema(t *testing.T) {
	original := map[string]any{
		"type":       "object",
		"properties": map[string]any{"msg": map[string]any{"type": "string"}},
	}
	def := &genkit.ToolDefinition{
		Name:        "ping",
		Description: "ping",
		InputSchema: original,
		Metadata:    map[string]any{"strict": true},
	}
	newGen().WithTools([]*genkit.ToolDefinition{def})
	if _, present := original["additionalProperties"]; present {
		t.Errorf("caller schema was mutated: additionalProperties leaked into original input schema")
	}
}

// managedFieldParams is a config setting every request field Genkit owns,
// including the deprecated function pair OpenAI used before tools.
func managedFieldParams() openai.ChatCompletionNewParams {
	params := openai.ChatCompletionNewParams{
		Temperature: openai.Float(0.5),
		Messages:    []openai.ChatCompletionMessageParamUnion{openai.UserMessage("smuggled")},
		Tools: []openai.ChatCompletionToolParam{{
			Function: shared.FunctionDefinitionParam{Name: "smuggled_tool"},
		}},
		ToolChoice:   openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: openai.String("required")},
		Functions:    []openai.ChatCompletionNewParamsFunction{{Name: "smuggled_function"}},
		FunctionCall: openai.ChatCompletionNewParamsFunctionCallUnion{OfFunctionCallMode: openai.String("auto")},
	}
	// A managed name among the extra fields would override the struct field
	// at marshal time, so the clearing has to sweep the extras too; the
	// benign neighbor proves the sweep is surgical.
	params.SetExtraFields(map[string]any{"messages": "smuggled", "safe_mode": true})
	return params
}

// assertManagedFieldsCleared checks that nothing a config set in a
// Genkit-managed field survived onto the request.
func assertManagedFieldsCleared(t *testing.T, gen *ModelGenerator) {
	t.Helper()
	if gen.err != nil {
		t.Fatalf("builder error = %v", gen.err)
	}
	if len(gen.request.Messages) != 0 {
		t.Errorf("messages = %v, want cleared: Genkit builds them from the request", gen.request.Messages)
	}
	if len(gen.request.Tools) != 0 {
		t.Errorf("tools = %v, want cleared: a config must not offer a tool the framework cannot dispatch", gen.request.Tools)
	}
	if !reflect.DeepEqual(gen.request.ToolChoice, openai.ChatCompletionToolChoiceOptionUnionParam{}) {
		t.Errorf("tool_choice = %v, want cleared", gen.request.ToolChoice)
	}
	if len(gen.request.Functions) != 0 {
		t.Errorf("functions = %v, want cleared", gen.request.Functions)
	}
	if !reflect.DeepEqual(gen.request.FunctionCall, openai.ChatCompletionNewParamsFunctionCallUnion{}) {
		t.Errorf("function_call = %v, want cleared", gen.request.FunctionCall)
	}
	extras := gen.request.ExtraFields()
	if _, ok := extras["messages"]; ok {
		t.Error(`extra field "messages" survived, want managed names swept from the extras too`)
	}
	// Clearing is scoped to the managed fields; the rest of the config rides.
	if got := gen.request.Temperature.Or(0); got != 0.5 {
		t.Errorf("temperature = %v, want the config's 0.5 preserved", got)
	}
	if extras["safe_mode"] != true {
		t.Error(`extra field "safe_mode" swept, want the sweep scoped to managed names`)
	}
}

// TestWithParamsClearsManagedFields pins that a config cannot smuggle a tool,
// a message, or the deprecated function pair onto the wire. The model schema
// rejects those keys before a request reaches the generator, so this is the
// layer that holds for callers driving the generator directly, where nothing
// validates the params first.
func TestWithParamsClearsManagedFields(t *testing.T) {
	client := openai.NewClient()
	gen := NewModelGenerator(&client, "test-model").WithParams(managedFieldParams())
	assertManagedFieldsCleared(t, gen)

	if got := gen.request.Model; got != "test-model" {
		t.Errorf("model = %q, want the generator's %q", got, "test-model")
	}
}

// TestGenerateOmitsManagedFieldsOnTheWire is the end-to-end form: a request
// whose config carried tools, with no Genkit tools to replace them, must send
// none.
func TestGenerateOmitsManagedFieldsOnTheWire(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("unmarshal request: %v (%s)", err, raw)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","model":"test-model",
			"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	defer server.Close()

	client := openai.NewClient(option.WithBaseURL(server.URL), option.WithAPIKey("test-key"))
	_, err := NewModelGenerator(&client, "test-model").
		WithParams(managedFieldParams()).
		WithMessages([]*genkit.Message{genkit.NewUserTextMessage("hello")}).
		WithTools(nil).
		WithToolChoice("").
		Generate(context.Background(), &genkit.ModelRequest{}, nil)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}

	for _, field := range []string{"tools", "tool_choice", "functions", "function_call"} {
		if got, ok := body[field]; ok {
			t.Errorf("request sent %q = %v, want the field omitted", field, got)
		}
	}
	msgs, ok := body["messages"].([]any)
	if !ok || len(msgs) != 1 {
		t.Fatalf("messages = %v, want only the one Genkit built", body["messages"])
	}
	if raw, _ := json.Marshal(msgs[0]); strings.Contains(string(raw), "smuggled") {
		t.Errorf("messages carried the config's own message: %s", raw)
	}
}

// TestApplyResponseFormatHonorsDeclaredOutputs pins the response_format
// policy: a schema keeps its json_schema form no matter what the model
// declares, a schema-less JSON request only sends json_object to a model
// whose declared output formats include "json" (none declared permits every
// format), and the text format never sends anything since it would only
// restate the default and some compatible endpoints reject the parameter.
func TestApplyResponseFormatHonorsDeclaredOutputs(t *testing.T) {
	client := openai.NewClient()
	jsonOutput := &genkit.ModelOutputConfig{Format: "json"}
	schemaOutput := &genkit.ModelOutputConfig{
		Format: "json",
		Schema: map[string]any{"type": "object"},
	}

	g := NewModelGenerator(&client, "m")
	g.applyResponseFormat(jsonOutput)
	if g.request.ResponseFormat.OfJSONObject == nil {
		t.Error("no declaration: json_object should be sent")
	}

	g = NewModelGenerator(&client, "m").WithOutputFormats([]string{"text", "json"})
	g.applyResponseFormat(jsonOutput)
	if g.request.ResponseFormat.OfJSONObject == nil {
		t.Error("declared json: json_object should be sent")
	}

	g = NewModelGenerator(&client, "m").WithOutputFormats([]string{"text"})
	g.applyResponseFormat(jsonOutput)
	if g.request.ResponseFormat.OfJSONObject != nil {
		t.Error("declared without json: json_object should be dropped")
	}

	g = NewModelGenerator(&client, "m").WithOutputFormats([]string{"text"})
	g.applyResponseFormat(schemaOutput)
	if g.request.ResponseFormat.OfJSONSchema == nil {
		t.Error("a schema keeps its json_schema form regardless of the declaration")
	}

	// OpenAI accepts only an object at the schema root, so an array or enum
	// schema goes out only to a model that declares the format.
	enumOutput := &genkit.ModelOutputConfig{
		Format:      "enum",
		Constrained: true,
		Schema:      map[string]any{"type": "string", "enum": []any{"red", "green"}},
	}
	g = NewModelGenerator(&client, "m").WithOutputFormats([]string{"text", "json"})
	g.applyResponseFormat(enumOutput)
	if g.request.ResponseFormat.OfJSONSchema != nil {
		t.Error("enum not declared: no json_schema should be sent")
	}
	g = NewModelGenerator(&client, "m").WithOutputFormats([]string{"text", "json", "enum"})
	g.applyResponseFormat(enumOutput)
	if g.request.ResponseFormat.OfJSONSchema == nil {
		t.Error("enum declared: its schema should be sent as json_schema")
	}

	// A model that constrains output only without tools answers in JSON at
	// once under JSON mode and never calls the tools.
	tools := []*genkit.ToolDefinition{{Name: "t", InputSchema: map[string]any{"type": "object"}}}
	g = NewModelGenerator(&client, "m").WithOutputFormats([]string{"text", "json"}).WithTools(tools)
	g.constrained = genkit.ConstrainedSupportNoTools
	g.applyResponseFormat(jsonOutput)
	if g.request.ResponseFormat.OfJSONObject != nil {
		t.Error("no-tools model with tools: json_object should be dropped")
	}
	g = NewModelGenerator(&client, "m").WithOutputFormats([]string{"text", "json"}).WithTools(tools)
	g.constrained = genkit.ConstrainedSupportAll
	g.applyResponseFormat(jsonOutput)
	if g.request.ResponseFormat.OfJSONObject == nil {
		t.Error("model constrained alongside tools: json_object should be sent")
	}

	g = NewModelGenerator(&client, "m")
	g.applyResponseFormat(&genkit.ModelOutputConfig{Format: "text"})
	if g.request.ResponseFormat.OfText != nil {
		t.Error("the text format should send nothing")
	}
}

// TestToolChoiceFollowsBuiltMessages pins that the relaxation reads the
// messages the request is built from, not a request passed apart.
func TestToolChoiceFollowsBuiltMessages(t *testing.T) {
	tool := &genkit.ToolDefinition{Name: "t", InputSchema: map[string]any{"type": "object"}}
	built := []*genkit.Message{
		genkit.NewUserTextMessage("go"),
		genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "t", Ref: "c1"})),
		genkit.NewMessage(genkit.RoleTool, nil, genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "t", Ref: "c1", Output: "ok"})),
	}
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"1","object":"chat.completion","model":"test-model",
			"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	defer server.Close()

	client := openai.NewClient(option.WithBaseURL(server.URL), option.WithAPIKey("test-key"))
	// The request passed to Generate carries no messages: only the built
	// ones hold the tool response.
	_, err := NewModelGenerator(&client, "test-model").
		WithMessages(built).
		WithTools([]*genkit.ToolDefinition{tool}).
		WithToolChoice(genkit.ToolChoiceRequired).
		Generate(context.Background(), &genkit.ModelRequest{}, nil)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if got := body["tool_choice"]; got != "auto" {
		t.Errorf("tool_choice = %v, want auto from the built messages", got)
	}
}
