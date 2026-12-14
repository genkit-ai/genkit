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
	"strings"
	"testing"
	"time"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
	gi "google.golang.org/genai/interactions/models/interactions"
)

// requestJSON builds the Interactions request for input and returns its wire
// JSON, decoded for comparison.
func requestJSON(t *testing.T, input *genkit.ModelRequest, cfg *genai.GenerateContentConfig) map[string]any {
	t.Helper()
	if cfg == nil {
		cfg = &genai.GenerateContentConfig{}
	}
	req, _, err := toInteractionRequest("gemini-3.8-flash", input, cfg)
	if err != nil {
		t.Fatalf("toInteractionRequest() error = %v", err)
	}
	b, err := json.Marshal(req)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	return got
}

func TestToInteractionRequestConversation(t *testing.T) {
	input := &genkit.ModelRequest{
		Messages: []*genkit.Message{
			genkit.NewSystemTextMessage("Be brief."),
			genkit.NewUserTextMessage("Weather in Paris?"),
			nil,
			{Role: genkit.RoleModel, Content: []*genkit.Part{
				{Kind: genkit.PartReasoning}, // carries nothing, so it is dropped
				nil,
				{Kind: genkit.PartReasoning, Text: "", Metadata: map[string]any{"signature": "c2ln"}},
				genkit.NewTextPart("Checking."),
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "weather", Ref: "call_1", Input: map[string]any{"city": "Paris"}}),
			}},
			{Role: genkit.RoleTool, Content: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "weather", Ref: "call_1", Output: map[string]any{"temp": 21.0}}),
			}},
		},
		Tools: []*genkit.ToolDefinition{{
			Name:        "weather",
			Description: "Gets the weather.",
			InputSchema: map[string]any{
				"$schema":              "https://json-schema.org/draft/2020-12/schema",
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"city": map[string]any{"type": []any{"string", "null"}},
					// Shapes a schema built in Go can hold.
					"country": map[string]any{"type": []string{"string", "null"}},
					"unit":    map[string]any{"anyOf": []map[string]any{{"type": "object", "additionalProperties": false}}},
				},
			},
		}},
		ToolChoice: genkit.ToolChoiceRequired,
	}

	got := requestJSON(t, input, &genai.GenerateContentConfig{Temperature: genai.Ptr[float32](0.5)})
	want := map[string]any{
		"model":              "gemini-3.8-flash",
		"store":              false,
		"system_instruction": "Be brief.",
		"input": []any{
			map[string]any{"type": "user_input", "content": []any{map[string]any{"type": "text", "text": "Weather in Paris?"}}},
			map[string]any{"type": "thought", "signature": "c2ln"},
			map[string]any{"type": "model_output", "content": []any{map[string]any{"type": "text", "text": "Checking."}}},
			map[string]any{"type": "function_call", "id": "call_1", "name": "weather", "arguments": map[string]any{"city": "Paris"}},
			map[string]any{"type": "function_result", "call_id": "call_1", "name": "weather", "result": map[string]any{"temp": 21.0}},
		},
		"tools": []any{map[string]any{
			"type":        "function",
			"name":        "weather",
			"description": "Gets the weather.",
			"parameters": map[string]any{"type": "object", "properties": map[string]any{
				"city":    map[string]any{"type": "string"},
				"country": map[string]any{"type": "string"},
				"unit":    map[string]any{"anyOf": []any{map[string]any{"type": "object"}}},
			}},
		}},
		"generation_config": map[string]any{"temperature": 0.5, "tool_choice": "any"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("request mismatch (-want +got):\n%s", diff)
	}
}

func TestToInteractionRequestStoreContinues(t *testing.T) {
	input := &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserTextMessage("first"),
		{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewTextPart("one")}, Metadata: map[string]any{interactionIDKey: "int_1"}},
		genkit.NewUserTextMessage("second"),
	}}
	got := requestJSON(t, input, &genai.GenerateContentConfig{Store: genai.Ptr(true)})
	if got["store"] != true || got["previous_interaction_id"] != "int_1" {
		t.Errorf("store, previous_interaction_id = %v, %v; want true, int_1", got["store"], got["previous_interaction_id"])
	}
	wantInput := []any{map[string]any{"type": "user_input", "content": []any{map[string]any{"type": "text", "text": "second"}}}}
	if diff := cmp.Diff(wantInput, got["input"]); diff != "" {
		t.Errorf("input mismatch (-want +got):\n%s", diff)
	}

	// Without Store the ID is ignored and the whole history goes out.
	got = requestJSON(t, input, nil)
	if _, ok := got["previous_interaction_id"]; ok {
		t.Errorf("previous_interaction_id sent without Store")
	}
	if n := len(got["input"].([]any)); n != 3 {
		t.Errorf("len(input) = %d, want 3", n)
	}
}

func TestToInteractionRequestOutputAndTools(t *testing.T) {
	schema := map[string]any{"type": "object", "properties": map[string]any{"name": map[string]any{"type": "string"}}}
	input := &genkit.ModelRequest{
		Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")},
		Output:   &genkit.ModelOutputConfig{Format: "json", Constrained: true, Schema: schema},
	}
	cfg := &genai.GenerateContentConfig{
		Tools: []*genai.Tool{
			{GoogleSearch: &genai.GoogleSearch{}, CodeExecution: &genai.ToolCodeExecution{}},
			{GoogleMaps: &genai.GoogleMaps{}},
		},
		ToolConfig: &genai.ToolConfig{RetrievalConfig: &genai.RetrievalConfig{
			LatLng: &genai.LatLng{Latitude: genai.Ptr(48.8), Longitude: genai.Ptr(2.3)},
		}},
		ThinkingConfig:  &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow, IncludeThoughts: true},
		MaxOutputTokens: 100,
		SafetySettings: []*genai.SafetySetting{{
			Category:  genai.HarmCategoryHateSpeech,
			Threshold: genai.HarmBlockThresholdBlockOnlyHigh,
		}},
		ServiceTier: genai.ServiceTierFlex,
	}
	got := requestJSON(t, input, cfg)

	wantPart := map[string]any{
		"tools": []any{
			map[string]any{"type": "google_search"},
			map[string]any{"type": "code_execution"},
			map[string]any{"type": "google_maps", "latitude": 48.8, "longitude": 2.3},
		},
		"response_format":   map[string]any{"type": "text", "mime_type": "application/json", "schema": schema},
		"generation_config": map[string]any{"max_output_tokens": 100.0, "thinking_level": "low", "thinking_summaries": "auto"},
		"safety_settings":   []any{map[string]any{"type": "hate_speech", "threshold": "block_only_high"}},
		"service_tier":      "flex",
	}
	for k, want := range wantPart {
		if diff := cmp.Diff(want, got[k]); diff != "" {
			t.Errorf("%s mismatch (-want +got):\n%s", k, diff)
		}
	}

	xhigh := requestJSON(t, input, &genai.GenerateContentConfig{
		ThinkingConfig: &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelXhigh},
	})
	if diff := cmp.Diff(map[string]any{"thinking_level": "xhigh"}, xhigh["generation_config"]); diff != "" {
		t.Errorf("xhigh generation_config mismatch (-want +got):\n%s", diff)
	}
}

func TestToInteractionRequestMultipartToolResponse(t *testing.T) {
	input := &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserTextMessage("look"),
		{Role: genkit.RoleTool, Content: []*genkit.Part{genkit.NewToolResponsePart(&genkit.ToolResponse{
			Name:   "snap",
			Ref:    "c1",
			Output: map[string]any{"ok": true},
			Content: []*genkit.Part{
				genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw=="),
				genkit.NewTextPart("a picture"),
			},
		})}},
	}}
	got := requestJSON(t, input, nil)
	result := got["input"].([]any)[1].(map[string]any)["result"]
	want := []any{
		map[string]any{"type": "text", "text": "{\"ok\":true}\n\na picture"},
		map[string]any{"type": "image", "mime_type": "image/png", "data": "iVBORw=="},
	}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("function result mismatch (-want +got):\n%s", diff)
	}
}

func TestToInteractionRequestToolErrorFlag(t *testing.T) {
	errPart := genkit.NewToolResponsePart(&genkit.ToolResponse{
		Name:   "weather",
		Ref:    "c_err",
		Output: map[string]any{"error": "city not found"},
	})
	errPart.Metadata = map[string]any{"isError": true}
	okPart := genkit.NewToolResponsePart(&genkit.ToolResponse{
		Name:   "weather",
		Ref:    "c_ok",
		Output: map[string]any{"temp": 21.0},
	})
	input := &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserTextMessage("weather"),
		{Role: genkit.RoleTool, Content: []*genkit.Part{errPart, okPart}},
	}}
	got := requestJSON(t, input, nil)
	steps := got["input"].([]any)
	errStep := steps[1].(map[string]any)
	if errStep["is_error"] != true {
		t.Errorf("err step is_error = %v, want true (step: %v)", errStep["is_error"], errStep)
	}
	okStep := steps[2].(map[string]any)
	if _, hasErr := okStep["is_error"]; hasErr {
		t.Errorf("ok step unexpectedly carried is_error: %v", okStep)
	}
}

func TestToInteractionRequestRejects(t *testing.T) {
	user := []*genkit.Message{genkit.NewUserTextMessage("hi")}
	tests := []struct {
		name  string
		cfg   *genai.GenerateContentConfig
		input *genkit.ModelRequest
		want  string
	}{
		{"top k", &genai.GenerateContentConfig{TopK: genai.Ptr[float32](3)}, nil, "TopK"},
		{"candidates", &genai.GenerateContentConfig{CandidateCount: 2}, nil, "CandidateCount"},
		{"penalty", &genai.GenerateContentConfig{PresencePenalty: genai.Ptr[float32](1)}, nil, "PresencePenalty"},
		{"thinking budget", &genai.GenerateContentConfig{ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: genai.Ptr[int32](10)}}, nil, "ThinkingConfig.ThinkingBudget"},
		{"media resolution", &genai.GenerateContentConfig{MediaResolution: genai.MediaResolutionLow}, nil, "MediaResolution"},
		{"continuation", &genai.GenerateContentConfig{ContinuationToken: []byte("t")}, nil, "ContinuationToken"},
		{"request headers", &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Headers: map[string][]string{"X": {"y"}}}}, nil, "HTTPOptions.Headers"},
		{"enterprise search", &genai.GenerateContentConfig{Tools: []*genai.Tool{{EnterpriseWebSearch: &genai.EnterpriseWebSearch{}}}}, nil, "Tools.EnterpriseWebSearch"},
		{"search exclusions", &genai.GenerateContentConfig{Tools: []*genai.Tool{{GoogleSearch: &genai.GoogleSearch{ExcludeDomains: []string{"a.com"}}}}}, nil, "Tools.GoogleSearch.ExcludeDomains"},
		{"system instruction", &genai.GenerateContentConfig{SystemInstruction: genai.NewContentFromText("x", "")}, nil, "genkit.WithSystem"},
		{"lat lng without maps", &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{RetrievalConfig: &genai.RetrievalConfig{LatLng: &genai.LatLng{}}}}, nil, "GoogleMaps"},
		{"allowed names in auto mode", &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{FunctionCallingConfig: &genai.FunctionCallingConfig{
			Mode: genai.FunctionCallingConfigModeAuto, AllowedFunctionNames: []string{"f"},
		}}}, nil, "AllowedFunctionNames"},
		{"media system message", nil, &genkit.ModelRequest{Messages: []*genkit.Message{
			{Role: genkit.RoleSystem, Content: []*genkit.Part{genkit.NewMediaPart("image/png", "data:image/png;base64,AA==")}},
			genkit.NewUserTextMessage("hi"),
		}}, "only text"},
		{"unknown custom part", nil, &genkit.ModelRequest{Messages: []*genkit.Message{
			genkit.NewUserTextMessage("hi"),
			{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewCustomPart(map[string]any{"other": true})}},
		}}, "custom part"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, input := tc.cfg, tc.input
			if cfg == nil {
				cfg = &genai.GenerateContentConfig{}
			}
			if input == nil {
				input = &genkit.ModelRequest{Messages: user}
			}
			_, _, err := toInteractionRequest("gemini-3.8-flash", input, cfg)
			if err == nil {
				t.Fatal("toInteractionRequest() error = nil, want an error")
			}
			if !errors.Is(err, status.ErrInvalidArgument) {
				t.Errorf("error = %v, want INVALID_ARGUMENT", err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error = %q, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestToInteractionRequestTimeoutOption(t *testing.T) {
	timeout := 5 * time.Second
	_, opts, err := toInteractionRequest("gemini-3.8-flash",
		&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
		&genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Timeout: &timeout}})
	if err != nil {
		t.Fatalf("toInteractionRequest() error = %v", err)
	}
	if len(opts) != 1 {
		t.Errorf("len(opts) = %d, want 1 (the operation timeout)", len(opts))
	}
}

// Code execution from a generateContent model, which carries no IDs, goes out
// as Interactions steps whose result answers the call before it.
func TestToInteractionStepsRebuildsGenerateContentCodeExecution(t *testing.T) {
	steps, err := toInteractionSteps([]*genkit.Message{
		genkit.NewUserTextMessage("compute"),
		{Role: genkit.RoleModel, Content: []*genkit.Part{
			newExecutableCodePart("PYTHON", "print(1)"),
			newCodeExecutionResultPart(string(genai.OutcomeOK), "1"),
			newExecutableCodePart("PYTHON", "print(x)"),
			newCodeExecutionResultPart(string(genai.OutcomeFailed), "NameError"),
		}},
	})
	if err != nil {
		t.Fatalf("toInteractionSteps() error = %v", err)
	}
	b, _ := json.Marshal(steps[1:])
	var got []any
	_ = json.Unmarshal(b, &got)
	want := []any{
		map[string]any{"type": "code_execution_call", "id": "genkit_code_execution_1", "arguments": map[string]any{"code": "print(1)", "language": "python"}},
		map[string]any{"type": "code_execution_result", "call_id": "genkit_code_execution_1", "result": "1"},
		map[string]any{"type": "code_execution_call", "id": "genkit_code_execution_2", "arguments": map[string]any{"code": "print(x)", "language": "python"}},
		map[string]any{"type": "code_execution_result", "call_id": "genkit_code_execution_2", "result": "NameError", "is_error": true},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("steps mismatch (-want +got):\n%s", diff)
	}
}

// A server-side step kept from an earlier response goes back verbatim.
func TestToInteractionStepsResendsServerSteps(t *testing.T) {
	// unmodeled_field stands for a field the SDK types do not model yet.
	raw := map[string]any{"type": "google_search_call", "id": "s1", "arguments": map[string]any{"queries": []any{"q"}}, "signature": "sig", "unmodeled_field": "x"}
	steps, err := toInteractionSteps([]*genkit.Message{
		genkit.NewUserTextMessage("search"),
		{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewCustomPart(map[string]any{interactionStepKey: raw}), genkit.NewTextPart("found")}},
	})
	if err != nil {
		t.Fatalf("toInteractionSteps() error = %v", err)
	}
	if len(steps) != 3 {
		t.Fatalf("len(steps) = %d, want 3", len(steps))
	}
	b, _ := json.Marshal(steps[1])
	var got map[string]any
	_ = json.Unmarshal(b, &got)
	if diff := cmp.Diff(raw, got); diff != "" {
		t.Errorf("resent step mismatch (-want +got):\n%s", diff)
	}
}

func TestToInteractionRequestImageModelModalities(t *testing.T) {
	input := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("Draw a circle.")}}
	req, _, err := toInteractionRequest("gemini-nano-banana-2.1", input, &genai.GenerateContentConfig{})
	if err != nil {
		t.Fatalf("toInteractionRequest() error = %v", err)
	}
	var kinds []gi.ResponseFormatType
	if req.ResponseFormat != nil {
		for _, f := range req.ResponseFormat.ArrayOfResponseFormat {
			kinds = append(kinds, f.Type)
		}
	}
	want := []gi.ResponseFormatType{gi.ResponseFormatTypeTextResponseFormat, gi.ResponseFormatTypeImageResponseFormat}
	if diff := cmp.Diff(want, kinds); diff != "" {
		t.Errorf("response formats mismatch (-want +got):\n%s", diff)
	}
}
