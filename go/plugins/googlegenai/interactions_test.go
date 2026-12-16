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
	"errors"
	"net/http"
	"strings"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
	"google.golang.org/genai/interactions/models/apierrors"
	"google.golang.org/genai/interactions/models/components"
	gi "google.golang.org/genai/interactions/models/interactions"
)

// decodeInteraction decodes an interaction as the server sends it.
func decodeInteraction(t *testing.T, body string) *gi.Interaction {
	t.Helper()
	var in gi.Interaction
	if err := json.Unmarshal([]byte(body), &in); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	return &in
}

func TestFromInteractionToolCall(t *testing.T) {
	// Shape captured from gemini-3.8-flash, Dec 2026.
	in := decodeInteraction(t, `{
		"id": "int_1",
		"status": "requires_action",
		"usage": {"total_tokens": 121, "total_input_tokens": 54, "total_output_tokens": 16, "total_thought_tokens": 51, "total_cached_tokens": 4},
		"steps": [
			{"type": "thought", "signature": "c2ln", "summary": [{"type": "text", "text": "Use the tool."}]},
			{"type": "google_search_call", "id": "s1", "arguments": {"queries": ["paris"]}, "signature": "c2lnMg=="},
			{"type": "function_call", "id": "call_1", "name": "get_weather", "arguments": {"city": "Paris"}}
		]
	}`)
	r, err := fromInteraction(in, typedSteps(in.Steps))
	if err != nil {
		t.Fatalf("fromInteraction() error = %v", err)
	}
	if r.FinishReason != genkit.FinishReasonStop {
		t.Errorf("FinishReason = %q, want stop", r.FinishReason)
	}
	if got := r.Message.Metadata[interactionIDKey]; got != "int_1" {
		t.Errorf("metadata[%s] = %v, want int_1", interactionIDKey, got)
	}
	wantUsage := &genkit.GenerationUsage{InputTokens: 54, OutputTokens: 16, ThoughtsTokens: 51, CachedContentTokens: 4, TotalTokens: 121}
	if diff := cmp.Diff(wantUsage, r.Usage); diff != "" {
		t.Errorf("usage mismatch (-want +got):\n%s", diff)
	}

	content := r.Message.Content
	if len(content) != 3 {
		t.Fatalf("len(content) = %d, want 3: %v", len(content), content)
	}
	if !content[0].IsReasoning() || content[0].Reasoning != "Use the tool." || content[0].Signature != "c2ln" {
		t.Errorf("content[0] = %+v, want reasoning with its signature", content[0])
	}
	if !content[1].ToolRequest.IsProviderExecuted() || content[1].ToolRequest.Name != "google_search" {
		t.Errorf("content[1] = %+v, want provider-executed google_search tool request", content[1])
	}
	step, _ := content[1].Metadata[interactionStepKey].(map[string]any)
	if step["type"] != "google_search_call" || step["signature"] != "c2lnMg==" {
		t.Errorf("content[1].Metadata = %v, want the google_search_call step", content[1].Metadata)
	}
	tr := content[2].ToolRequest
	if tr == nil || tr.Name != "get_weather" || tr.Ref != "call_1" {
		t.Errorf("content[2] = %+v, want a tool request for call_1", content[2])
	}

	// The parts go back as the same steps on the next turn.
	steps, err := toInteractionSteps([]*genkit.Message{r.Message})
	if err != nil {
		t.Fatalf("toInteractionSteps() error = %v", err)
	}
	var types []string
	for _, s := range steps {
		b, err := json.Marshal(s)
		if err != nil {
			t.Fatalf("json.Marshal() error = %v", err)
		}
		var wire struct{ Type string }
		_ = json.Unmarshal(b, &wire)
		types = append(types, wire.Type)
	}
	wantTypes := []string{"thought", "google_search_call", "function_call"}
	if diff := cmp.Diff(wantTypes, types); diff != "" {
		t.Errorf("resent step types mismatch (-want +got):\n%s", diff)
	}
}

func TestFromInteractionCodeExecution(t *testing.T) {
	in := decodeInteraction(t, `{
		"status": "completed",
		"steps": [
			{"type": "code_execution_call", "id": "c1", "arguments": {"code": "print(1)", "language": "python"}},
			{"type": "code_execution_result", "call_id": "c1", "result": "1\n"},
			{"type": "model_output", "content": [{"type": "text", "text": "It prints 1."}]}
		]
	}`)
	r, err := fromInteraction(in, typedSteps(in.Steps))
	if err != nil {
		t.Fatalf("fromInteraction() error = %v", err)
	}
	if _, ok := r.Message.Metadata[interactionIDKey]; ok {
		t.Error("an unstored interaction must not carry an ID")
	}
	c := r.Message.Content
	if len(c) != 3 {
		t.Fatalf("len(content) = %d, want 3", len(c))
	}
	if ec := ToExecutableCode(c[0]); ec == nil || ec.Code != "print(1)" {
		t.Errorf("ToExecutableCode(content[0]) = %+v, want print(1)", ec)
	}
	if cr := ToCodeExecutionResult(c[1]); cr == nil || cr.Output != "1\n" || cr.Outcome != "OUTCOME_OK" {
		t.Errorf("ToCodeExecutionResult(content[1]) = %+v, want OUTCOME_OK 1", cr)
	}
	if c[2].Text != "It prints 1." {
		t.Errorf("content[2].Text = %q", c[2].Text)
	}
}

func TestFromInteractionStatuses(t *testing.T) {
	tests := []struct {
		body       string
		wantReason genkit.FinishReason
		wantErr    error
	}{
		{`{"status": "incomplete", "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Hal"}]}]}`, genkit.FinishReasonLength, nil},
		{`{"status": "cancelled"}`, genkit.FinishReasonAborted, nil},
		{`{"status": "failed", "errors": [{"code": "safety", "message": "blocked for safety"}]}`, genkit.FinishReasonBlocked, nil},
		{`{"status": "failed", "errors": [{"code": "malformed_function_call", "message": "bad call"}]}`, "", status.ErrAborted},
		{`{"status": "failed", "errors": [{"code": "something_new"}]}`, "", status.ErrUnknown},
	}
	for _, tc := range tests {
		in := decodeInteraction(t, tc.body)
		r, err := fromInteraction(in, typedSteps(in.Steps))
		if tc.wantErr != nil {
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("%s: error = %v, want %v", tc.body, err, tc.wantErr)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: error = %v", tc.body, err)
			continue
		}
		if r.FinishReason != tc.wantReason {
			t.Errorf("%s: FinishReason = %q, want %q", tc.body, r.FinishReason, tc.wantReason)
		}
	}
}

func TestWrapInteractionsError(t *testing.T) {
	code := "rate_limit_exceeded"
	clientErr := &apierrors.CreateInteractionClientError{
		Error_:   gi.Error{Code: &code},
		HTTPMeta: components.HTTPMetadata{Response: &http.Response{StatusCode: http.StatusTooManyRequests}},
	}
	if err := wrapInteractionsError(clientErr, ""); !errors.Is(err, status.ErrResourceExhausted) {
		t.Errorf("rate limit: error = %v, want RESOURCE_EXHAUSTED", err)
	}

	notFound := apierrors.NewAPIError("not found", http.StatusNotFound, "", nil)
	err := wrapInteractionsError(notFound, "https://gateway.example.com")
	if !errors.Is(err, status.ErrNotFound) || !strings.Contains(err.Error(), "UseGenerateContent") {
		t.Errorf("custom base URL 404: error = %v, want NOT_FOUND naming UseGenerateContent", err)
	}
	if err := wrapInteractionsError(notFound, "https://generativelanguage.googleapis.com/"); strings.Contains(err.Error(), "UseGenerateContent") {
		t.Errorf("default endpoint 404: error = %v, want no UseGenerateContent hint", err)
	}

	// Vertex AI refuses a model it does not serve this way, an unknown one
	// included, as an invalid request. Message captured live, Dec 2026.
	invalid, msg := "invalid_request", "Model 'no-such-model' is not supported by the Interactions API."
	unsupported := &apierrors.CreateInteractionClientError{
		Error_:   gi.Error{Code: &invalid, Message: &msg},
		HTTPMeta: components.HTTPMetadata{Response: &http.Response{StatusCode: http.StatusBadRequest}},
	}
	if err := wrapInteractionsError(unsupported, ""); !errors.Is(err, status.ErrNotFound) || !strings.Contains(err.Error(), "UseGenerateContent") {
		t.Errorf("unsupported model: error = %v, want NOT_FOUND naming UseGenerateContent", err)
	}

	// A rejected key comes back in the Google API error format, which the SDK
	// fails to parse. Body captured live, Dec 2026.
	badKey := apierrors.NewResponseValidationError("response did not match the declared error schema", http.StatusBadRequest,
		`[{"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]}}]`,
		nil, errors.New("error unmarshaling json response body"))
	if err := wrapInteractionsError(badKey, ""); !errors.Is(err, status.ErrUnauthenticated) {
		t.Errorf("bad key: error = %v, want UNAUTHENTICATED", err)
	}
}

func TestUsesInteractions(t *testing.T) {
	google := catalog{backend: genai.BackendGeminiAPI}
	vertex := catalog{backend: genai.BackendVertexAI}
	tests := []struct {
		c    catalog
		id   string
		want bool
	}{
		{google, "gemini-3.8-flash", true},
		{google, "gemini-flash-latest", true},
		{google, gemini35Flash, false},
		{google, gemini25Flash, false},
		{google, "gemini-2.5-flash-preview-09-2025", false},
		{vertex, "gemini-2.0-flash-001", false},
		{google, "gemini-3.8-flash-tts", false},
		{google, "gemma-4-31b-it", false},
		{google, "gemini-3.8-flash-image", true},
		{vertex, "gemini-3.8-flash-image", false},
		{google, "gemini-nano-banana-2.1", true},
		{vertex, "gemini-nano-banana-2.1", false},
		{vertex, "endpoints/123", false},
		{catalog{backend: genai.BackendGeminiAPI, useGenerateContent: true}, "gemini-3.8-flash", false},
	}
	for _, tc := range tests {
		if got := tc.c.usesInteractions(tc.id); got != tc.want {
			t.Errorf("%v usesInteractions(%q) = %v, want %v", tc.c.backend, tc.id, got, tc.want)
		}
	}
}

// Interactions models ask for JSON in the prompt when tools are present,
// since a JSON response format makes the model loop on its tools.
func TestNewModelInteractionsConstrainedNoTools(t *testing.T) {
	client := testClient(t)
	opts := getModelOptions("gemini-3.8-flash", genai.BackendGeminiAPI)
	supports := func(interactions bool) genkit.ConstrainedSupport {
		desc := newModel(client, "gemini-3.8-flash", opts, interactions).Desc()
		m, _ := desc.Metadata["model"].(map[string]any)
		s, _ := m["supports"].(map[string]any)
		c, _ := s["constrained"].(genkit.ConstrainedSupport)
		return c
	}
	if got := supports(true); got != genkit.ConstrainedSupportNoTools {
		t.Errorf("Interactions model constrained = %q, want no-tools", got)
	}
	if got := supports(false); got != genkit.ConstrainedSupportAll {
		t.Errorf("generateContent model constrained = %q, want all", got)
	}
	if opts.Supports.Constrained != genkit.ConstrainedSupportAll {
		t.Error("newModel changed the shared supports")
	}
}

// The Interactions API answers enum output as a JSON string; the reply reads
// as the bare value, as it does on generateContent.
func TestUnquoteEnumReply(t *testing.T) {
	msg := &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewTextPart(`"yellow"`)}}
	unquoteEnumReply(msg)
	if got := msg.Text(); got != "yellow" {
		t.Errorf("Text() = %q, want yellow", got)
	}
	plain := &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewTextPart("yellow")}}
	unquoteEnumReply(plain)
	if got := plain.Text(); got != "yellow" {
		t.Errorf("unquoted reply changed to %q", got)
	}
}

// Google AI answers labels with an unhelpful error, so the plugin rejects them
// before sending the request.
func TestGenerateInteractionLabelsOnGoogleAI(t *testing.T) {
	ctx := context.Background()
	client, err := genai.NewClient(ctx, &genai.ClientConfig{APIKey: "unused", Backend: genai.BackendGeminiAPI})
	if err != nil {
		t.Fatalf("genai.NewClient() error = %v", err)
	}
	input := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}
	_, err = generateInteraction(ctx, client, "gemini-3.8-flash", input, &genai.GenerateContentConfig{Labels: map[string]string{"team": "a"}}, nil)
	if !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "Labels") {
		t.Errorf("generateInteraction() error = %v, want INVALID_ARGUMENT naming Labels", err)
	}
}

func TestFromInteractionTextAnnotations(t *testing.T) {
	in := decodeInteraction(t, `{
		"id": "int_ann",
		"status": "completed",
		"steps": [{
			"type": "model_output",
			"content": [{
				"type": "text",
				"text": "Genkit is open source.",
				"annotations": [{"type": "url_citation", "url": "https://genkit.dev", "title": "Genkit", "start_index": 0, "end_index": 6}]
			}]
		}]
	}`)
	r, err := fromInteraction(in, typedSteps(in.Steps))
	if err != nil {
		t.Fatalf("fromInteraction() error = %v", err)
	}
	if len(r.Message.Content) != 1 {
		t.Fatalf("len(content) = %d, want 1", len(r.Message.Content))
	}
	anns, ok := r.Message.Content[0].Metadata["annotations"].([]gi.Annotation)
	if !ok || len(anns) != 1 || anns[0].URLCitation == nil || anns[0].URLCitation.URL == nil || *anns[0].URLCitation.URL != "https://genkit.dev" {
		t.Errorf("annotations = %#v, want url_citation for https://genkit.dev", r.Message.Content[0].Metadata["annotations"])
	}
}
