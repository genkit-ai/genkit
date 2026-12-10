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
//
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/genkit-ai/genkit-go/plugins/internal/plugintest"
	"github.com/genkit-ai/genkit-go/v2/status"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
)

func TestAnthropic(t *testing.T) {
	t.Run("to anthropic role", func(t *testing.T) {
		tests := []struct {
			role        genkit.Role
			want        anthropic.MessageParamRole
			expectedErr string
		}{
			{genkit.RoleModel, anthropic.MessageParamRoleAssistant, ""},
			{genkit.RoleUser, anthropic.MessageParamRoleUser, ""},
			{genkit.RoleSystem, "", "unknown role given"},
			{genkit.RoleTool, anthropic.MessageParamRoleAssistant, ""},
			{"unknown", "", "unknown role given"},
		}

		for _, tt := range tests {
			got, err := toAnthropicRole(tt.role)
			if tt.expectedErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.expectedErr) {
					t.Errorf("toAnthropicRole(%q) error = %v, want error containing %q", tt.role, err, tt.expectedErr)
				}
				continue
			}
			if err != nil {
				t.Errorf("toAnthropicRole(%q) unexpected error: %v", tt.role, err)
			}
			if got != tt.want {
				t.Errorf("toAnthropicRole(%q) = %q, want %q", tt.role, got, tt.want)
			}
		}
	})
}

type modelRequestTestCase struct {
	name        string
	req         *genkit.ModelRequest
	config      anthropic.MessageNewParams
	expected    *anthropic.MessageNewParams
	expectedErr string
}

// validateConfig runs a config through the same check the action boundary
// performs: the config schema the model advertises is enforced on every call.
func validateConfig(t *testing.T, inputSchema map[string]any, config any) error {
	t.Helper()
	return plugintest.ValidateValue(&genkit.ModelRequest{
		Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewTextPart("hello"))},
		Config:   config,
	}, inputSchema)
}

// TestModelConfig pins the contract between the schema a model advertises and
// the SDK type the framework deserializes into: every config form the action
// boundary accepts must convert to [anthropic.MessageNewParams], and the
// wrapper types the SDK uses for optional primitives must survive the trip.
// The schema is enforced on every request, so a form that the two disagree on
// is either a request rejected for no reason or a value silently dropped.
func TestModelConfig(t *testing.T) {
	desc := NewModel(anthropic.Client{}, "anthropic", "claude-opus-4-5", genkit.ModelOptions{}).Desc()

	sampled := anthropic.MessageNewParams{
		Temperature: anthropic.Float(1.0),
		TopK:        anthropic.Int(1),
	}

	accepted := []struct {
		name   string
		config any
		want   anthropic.MessageNewParams
	}{
		{"struct config", sampled, sampled},
		{"pointer config", &sampled, sampled},
		{"map config", map[string]any{"temperature": 1.0, "top_k": 1}, sampled},
		{"empty map config", map[string]any{}, anthropic.MessageNewParams{}},
		{"nil config", nil, anthropic.MessageNewParams{}},
		// A typed nil marshals to JSON null, which the config slot tolerates.
		{"typed nil config", (*anthropic.MessageNewParams)(nil), anthropic.MessageNewParams{}},
		{"thinking union", map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}}, anthropic.MessageNewParams{
			Thinking: anthropic.ThinkingConfigParamOfEnabled(1024),
		}},
	}
	for _, tt := range accepted {
		t.Run("accepts "+tt.name, func(t *testing.T) {
			if err := validateConfig(t, desc.InputSchema, tt.config); err != nil {
				t.Fatalf("config rejected at the action boundary: %v", err)
			}
			got, err := plugintest.DecodeConfig[anthropic.MessageNewParams](tt.config)
			if err != nil {
				t.Fatalf("config accepted by the schema but not deserializable: %v", err)
			}
			// Compared as JSON: the SDK's param structs carry the raw
			// message they were deserialized from, so two values that send
			// the same request are not deeply equal.
			if diff := cmp.Diff(wireJSON(t, tt.want), wireJSON(t, got)); diff != "" {
				t.Errorf("deserialized config mismatch (-want +got):\n%s", diff)
			}
		})
	}

	rejected := []struct {
		name   string
		config any
	}{
		{"unknown field", map[string]any{"nope": 1}},
		// The SDK's wire names are snake_case; camelCase would deserialize to
		// nothing at all.
		{"camelCase field name", map[string]any{"maxTokens": 10}},
		{"mistyped value", map[string]any{"temperature": "hot"}},
		// The SDK's params struct decodes a bare scalar into a zero value
		// rather than failing, so the schema is what refuses one.
		{"scalar config", 123},
	}
	for _, tt := range rejected {
		t.Run("rejects "+tt.name, func(t *testing.T) {
			if err := validateConfig(t, desc.InputSchema, tt.config); err == nil {
				t.Error("expected the action boundary to reject this config")
			}
		})
	}

	// Another provider's config never reaches the model function. Its fields
	// are omitempty and the ones it sets overlap with Claude's, so it marshals
	// to an object the schema accepts; the deserialization step is what refuses
	// it, and without that the model function would run on an all-zero config.
	type otherProviderConfig struct {
		Temperature float64 `json:"temperature,omitempty"`
	}
	other := otherProviderConfig{Temperature: 1.0}
	if err := validateConfig(t, desc.InputSchema, other); err != nil {
		t.Fatalf("premise no longer holds, the schema rejects it on its own: %v", err)
	}
	if _, err := plugintest.DecodeConfig[anthropic.MessageNewParams](other); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("ConvertToExact(%T) error = %v, want one matching status.ErrInvalidArgument", other, err)
	}
}

// TestModelLabel covers the label a model advertises: the caller's when set,
// otherwise one derived from the provider and the model name.
func TestModelLabel(t *testing.T) {
	tests := []struct {
		provider string
		name     string
		opts     genkit.ModelOptions
		want     string
	}{
		{"anthropic", "claude-opus-4-5", genkit.ModelOptions{Label: "Anthropic - Claude Opus 4.5"}, "Anthropic - Claude Opus 4.5"},
		{"anthropic", "claude-something-new", genkit.ModelOptions{}, "Anthropic - claude-something-new"},
		{"vertexai", "claude-opus-4-5", genkit.ModelOptions{Label: "Claude Opus 4.5"}, "Claude Opus 4.5"},
		{"vertexai", "claude-something-new", genkit.ModelOptions{}, "Vertex AI - claude-something-new"},
	}

	for _, tt := range tests {
		t.Run(tt.provider+"/"+tt.name, func(t *testing.T) {
			desc := NewModel(anthropic.Client{}, tt.provider, tt.name, tt.opts).Desc()
			got := desc.Metadata["model"].(map[string]any)["label"]
			if got != tt.want {
				t.Errorf("label = %v, want %q", got, tt.want)
			}
		})
	}
}

func TestToAnthropicTools(t *testing.T) {
	tests := []struct {
		name        string
		tools       []*genkit.ToolDefinition
		check       func(t *testing.T, got []anthropic.ToolUnionParam)
		expectedErr string
	}{
		{
			name: "valid tool",
			tools: []*genkit.ToolDefinition{
				{
					Name:        "my-tool",
					Description: "my tool description",
				},
			},
			check: func(t *testing.T, got []anthropic.ToolUnionParam) {
				if len(got) != 1 {
					t.Fatalf("expected 1 tool, got %d", len(got))
				}
				tool := got[0].OfTool
				if tool.Name != "my-tool" {
					t.Errorf("got name %q, want %q", tool.Name, "my-tool")
				}
				if desc := tool.Description.Value; desc != "my tool description" {
					t.Errorf("got description %q, want %q", desc, "my tool description")
				}
				if !tool.Strict.Value {
					t.Error("expected Strict to be true")
				}
				if tool.InputSchema.ExtraFields["additionalProperties"] != false {
					t.Errorf("expected additionalProperties: false in ExtraFields, got %v", tool.InputSchema.ExtraFields["additionalProperties"])
				}
			},
		},
		{
			name: "valid tool with schema",
			tools: []*genkit.ToolDefinition{
				{
					Name:        "weather",
					Description: "get weather",
					InputSchema: map[string]any{
						"type": "object",
						"properties": map[string]any{
							"location": map[string]any{
								"type": "string",
							},
						},
						"required": []string{"location"},
					},
				},
			},
			check: func(t *testing.T, got []anthropic.ToolUnionParam) {
				if len(got) != 1 {
					t.Fatalf("expected 1 tool, got %d", len(got))
				}
				tool := got[0].OfTool
				if tool.Name != "weather" {
					t.Errorf("got name %q, want %q", tool.Name, "weather")
				}
				if tool.InputSchema.ExtraFields["additionalProperties"] != false {
					t.Errorf("expected additionalProperties: false in ExtraFields, got %v", tool.InputSchema.ExtraFields["additionalProperties"])
				}
			},
		},
		{
			name: "tool with strict opt-out omits the strict field",
			tools: []*genkit.ToolDefinition{
				{
					Name:        "loose-tool",
					Description: "tool that opts out of strict",
					InputSchema: map[string]any{
						"type": "object",
						"properties": map[string]any{
							"items": map[string]any{
								"type":     "array",
								"maxItems": 5,
							},
						},
					},
					Metadata: map[string]any{"strict": false},
				},
			},
			check: func(t *testing.T, got []anthropic.ToolUnionParam) {
				if len(got) != 1 {
					t.Fatalf("expected 1 tool, got %d", len(got))
				}
				tool := got[0].OfTool
				if tool.Strict.Valid() {
					t.Errorf("expected Strict to be omitted, got value=%v", tool.Strict.Value)
				}
				if _, ok := tool.InputSchema.ExtraFields["additionalProperties"]; ok {
					t.Errorf("expected additionalProperties to be absent, got %v", tool.InputSchema.ExtraFields["additionalProperties"])
				}
				// maxItems must be preserved when strict is off.
				items, _ := tool.InputSchema.Properties.(map[string]any)["items"].(map[string]any)
				if items["maxItems"] != float64(5) {
					t.Errorf("expected maxItems to be preserved, got %v", items["maxItems"])
				}
			},
		},
		{
			name: "tool with explicit strict=true still enforces additionalProperties",
			tools: []*genkit.ToolDefinition{
				{
					Name:        "explicit-strict",
					Description: "tool that opts in to strict explicitly",
					InputSchema: map[string]any{
						"type": "object",
						"properties": map[string]any{
							"nested": map[string]any{
								"type": "object",
								"properties": map[string]any{
									"x": map[string]any{"type": "string"},
								},
							},
						},
					},
					Metadata: map[string]any{"strict": true},
				},
			},
			check: func(t *testing.T, got []anthropic.ToolUnionParam) {
				if len(got) != 1 {
					t.Fatalf("expected 1 tool, got %d", len(got))
				}
				tool := got[0].OfTool
				if !tool.Strict.Valid() || !tool.Strict.Value {
					t.Errorf("expected Strict=true, got valid=%v value=%v", tool.Strict.Valid(), tool.Strict.Value)
				}
				if tool.InputSchema.ExtraFields["additionalProperties"] != false {
					t.Errorf("expected top-level additionalProperties: false, got %v", tool.InputSchema.ExtraFields["additionalProperties"])
				}
				// Nested object must also have additionalProperties: false.
				props, _ := tool.InputSchema.Properties.(map[string]any)
				nested, _ := props["nested"].(map[string]any)
				if nested["additionalProperties"] != false {
					t.Errorf("expected nested additionalProperties: false, got %v", nested["additionalProperties"])
				}
			},
		},
		{
			name: "empty tool name",
			tools: []*genkit.ToolDefinition{
				{
					Name:        "",
					Description: "my tool description",
				},
			},
			expectedErr: "tool name is required",
		},
		{
			name: "invalid tool name",
			tools: []*genkit.ToolDefinition{
				{
					Name:        "invalid tool name",
					Description: "my tool description",
				},
			},
			expectedErr: "must match regex",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := toAnthropicTools("anthropic", tt.tools)
			if checkError(t, err, tt.expectedErr) {
				return
			}
			if tt.check != nil {
				tt.check(t, got)
			}
		})
	}
}

// TestToAnthropicToolsVertex verifies the strict field is never set when the
// provider is "vertexai", regardless of the tool's strict metadata.
func TestToAnthropicToolsVertex(t *testing.T) {
	tests := []struct {
		name string
		tool *genkit.ToolDefinition
	}{
		{
			name: "default strict is downgraded on vertex",
			tool: &genkit.ToolDefinition{
				Name:        "default-tool",
				Description: "default strict behavior",
				InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
			},
		},
		{
			name: "explicit strict=true is downgraded on vertex",
			tool: &genkit.ToolDefinition{
				Name:        "explicit-strict-vertex",
				Description: "user explicitly opted into strict but vertex does not support it",
				InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
				Metadata:    map[string]any{"strict": true},
			},
		},
		{
			name: "explicit strict=false is also downgraded on vertex",
			tool: &genkit.ToolDefinition{
				Name:        "explicit-loose-vertex",
				Description: "user opted out and vertex doesn't support strict anyway",
				InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
				Metadata:    map[string]any{"strict": false},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := toAnthropicTools("vertexai", []*genkit.ToolDefinition{tt.tool})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(got) != 1 {
				t.Fatalf("expected 1 tool, got %d", len(got))
			}
			tool := got[0].OfTool
			if tool.Strict.Valid() {
				t.Errorf("expected Strict to be unset on vertex, got value=%v", tool.Strict.Value)
			}
			if _, ok := tool.InputSchema.ExtraFields["additionalProperties"]; ok {
				t.Errorf("expected additionalProperties to be absent on vertex, got %v", tool.InputSchema.ExtraFields["additionalProperties"])
			}
		})
	}
}

func TestToAnthropicParts(t *testing.T) {
	tests := []struct {
		name        string
		parts       []*genkit.Part
		expected    []anthropic.ContentBlockParamUnion
		expectedErr string
	}{
		{
			name: "text part",
			parts: []*genkit.Part{
				genkit.NewTextPart("hello"),
			},
			expected: []anthropic.ContentBlockParamUnion{
				anthropic.NewTextBlock("hello"),
			},
		},
		{
			name: "tool request part",
			parts: []*genkit.Part{
				genkit.NewToolRequestPart(&genkit.ToolRequest{
					Ref:   "ref1",
					Input: map[string]any{"arg": "value"},
					Name:  "tool1",
				}),
			},
			expected: []anthropic.ContentBlockParamUnion{
				anthropic.NewToolUseBlock("ref1", map[string]any{"arg": "value"}, "tool1"),
			},
		},
		{
			name: "tool response part",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref:    "ref1",
					Output: map[string]any{"result": "ok"},
				}),
			},
			expected: []anthropic.ContentBlockParamUnion{
				anthropic.NewToolResultBlock("ref1", `{"result":"ok"}`, false),
			},
		},
		{
			name: "tool error response sets is_error",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref:    "ref1",
					Output: map[string]any{"error": "no such city"},
					Error:  true,
				}),
			},
			expected: []anthropic.ContentBlockParamUnion{
				anthropic.NewToolResultBlock("ref1", `{"error":"no such city"}`, true),
			},
		},
		{
			name: "multipart tool response keeps output and content parts",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref:    "ref1",
					Output: map[string]any{"result": "ok"},
					Content: []*genkit.Part{
						genkit.NewTextPart("here is the chart"),
						genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="),
					},
				}),
			},
			expected: []anthropic.ContentBlockParamUnion{
				{OfToolResult: &anthropic.ToolResultBlockParam{
					ToolUseID: "ref1",
					IsError:   anthropic.Bool(false),
					Content: []anthropic.ToolResultBlockParamContentUnion{
						{OfText: &anthropic.TextBlockParam{Text: `{"result":"ok"}`}},
						{OfText: &anthropic.TextBlockParam{Text: "here is the chart"}},
						{OfImage: anthropic.NewImageBlockBase64("image/png", "iVBORw0KGgo=").OfImage},
					},
				}},
			},
		},
		{
			name: "multipart tool response without output omits the null text block",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref: "ref1",
					Content: []*genkit.Part{
						genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBERi0xLjQK"),
					},
				}),
			},
			expected: []anthropic.ContentBlockParamUnion{
				{OfToolResult: &anthropic.ToolResultBlockParam{
					ToolUseID: "ref1",
					IsError:   anthropic.Bool(false),
					Content: []anthropic.ToolResultBlockParamContentUnion{
						{OfDocument: anthropic.NewDocumentBlock(anthropic.Base64PDFSourceParam{Data: "JVBERi0xLjQK"}).OfDocument},
					},
				}},
			},
		},
		{
			name: "tool response content of every kind is delivered",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref:    "ref1",
					Output: map[string]any{"status": "ok"},
					Content: []*genkit.Part{
						genkit.NewTextPart("caption"),
						genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="),
						genkit.NewMediaPart("", "data:application/pdf;base64,JVBERi0="),
						genkit.NewMediaPart("text/plain", "data:text/plain;base64,aGVsbG8="),
						genkit.NewMediaPart("text/csv", "data:text/csv,a%2Cb"),
						genkit.NewMediaPart("audio/wav", "data:audio/wav;base64,UklG"),
						genkit.NewMediaPart("video/mp4", "https://example.com/clip.mp4"),
						genkit.NewMediaPart("image/svg+xml", "data:image/svg+xml;base64,PHN2Zz4="),
						genkit.NewResourcePart("demo://resource/1"),
						genkit.NewDataPart(map[string]any{"rows": 2}),
						genkit.NewCustomPart(map[string]any{"k": "v"}),
					},
				}),
			},
			expected: toolResult("ref1",
				toolResultText(`{"status":"ok"}`),
				toolResultText("caption"),
				anthropic.ToolResultBlockParamContentUnion{OfImage: anthropic.NewImageBlockBase64("image/png", "iVBORw0KGgo=").OfImage},
				anthropic.ToolResultBlockParamContentUnion{OfDocument: anthropic.NewDocumentBlock(anthropic.Base64PDFSourceParam{Data: "JVBERi0="}).OfDocument},
				toolResultText("hello"),
				toolResultText("a,b"),
				toolResultText("[audio/wav content omitted: not supported by the model]"),
				toolResultText("[video/mp4 content omitted: not supported by the model]"),
				toolResultText("[image/svg+xml content omitted: not supported by the model]"),
				toolResultText("Resource: demo://resource/1"),
				toolResultText(`{"rows":2}`),
				toolResultText(`{"custom":{"k":"v"}}`),
			),
		},
		{
			name: "content-only tool response with a remote image sends no output block",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref:     "ref1",
					Content: []*genkit.Part{genkit.NewMediaPart("image/png", "https://example.com/a.png")},
				}),
			},
			expected: toolResult("ref1",
				anthropic.ToolResultBlockParamContentUnion{OfImage: anthropic.NewImageBlock(anthropic.URLImageSourceParam{URL: "https://example.com/a.png"}).OfImage},
			),
		},
		{
			name: "tool response content at remote URLs and in malformed data URLs",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref: "ref1",
					Content: []*genkit.Part{
						genkit.NewMediaPart("", "https://example.com/photo.jpg"),
						genkit.NewMediaPart("application/pdf", "https://example.com/doc.pdf"),
						genkit.NewMediaPart("text/plain", "https://example.com/notes.txt"),
						genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,not base64!"),
						genkit.NewMediaPart("image/png", "data:image/png;base64,%%%"),
						{Kind: genkit.PartData, Data: "data:image/jpeg;base64,/9j/"},
					},
				}),
			},
			expected: toolResult("ref1",
				anthropic.ToolResultBlockParamContentUnion{OfImage: anthropic.NewImageBlock(anthropic.URLImageSourceParam{URL: "https://example.com/photo.jpg"}).OfImage},
				anthropic.ToolResultBlockParamContentUnion{OfDocument: anthropic.NewDocumentBlock(anthropic.URLPDFSourceParam{URL: "https://example.com/doc.pdf"}).OfDocument},
				toolResultText("[text/plain content omitted: not supported by the model]"),
				toolResultText("[application/pdf content omitted: not supported by the model]"),
				toolResultText("[image/png content omitted: not supported by the model]"),
				anthropic.ToolResultBlockParamContentUnion{OfImage: anthropic.NewImageBlockBase64("image/jpeg", "/9j/").OfImage},
			),
		},
		{
			// Only reachable by hand-constructing the part: unmarshaling never
			// sets the kind without the payload.
			name:        "tool response part without a tool response is rejected",
			parts:       []*genkit.Part{{Kind: genkit.PartToolResponse}},
			expectedErr: "tool response part carries no tool response",
		},
		{
			name: "nil part in tool response content is rejected",
			parts: []*genkit.Part{
				genkit.NewToolResponsePart(&genkit.ToolResponse{
					Ref:     "ref1",
					Content: []*genkit.Part{nil},
				}),
			},
			expectedErr: "nil part in tool response content",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := toAnthropicParts(tt.parts)
			if checkError(t, err, tt.expectedErr) {
				return
			}
			if !reflect.DeepEqual(tt.expected, got) {
				t.Errorf("toAnthropicParts() mismatch, got = %+v, want %+v", got, tt.expected)
			}
		})
	}
}

// toolResult builds the tool_result block a non-error tool response with
// content becomes.
func toolResult(ref string, content ...anthropic.ToolResultBlockParamContentUnion) []anthropic.ContentBlockParamUnion {
	return []anthropic.ContentBlockParamUnion{{OfToolResult: &anthropic.ToolResultBlockParam{
		ToolUseID: ref,
		IsError:   anthropic.Bool(false),
		Content:   content,
	}}}
}

func TestToAnthropicRequest(t *testing.T) {
	tests := []modelRequestTestCase{
		{
			name: "simple request",
			req: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role:    genkit.RoleUser,
						Content: []*genkit.Part{genkit.NewTextPart("hello")},
					},
				},
			},
			config: anthropic.MessageNewParams{MaxTokens: 10},
			expected: &anthropic.MessageNewParams{
				MaxTokens: 10,
				System:    []anthropic.TextBlockParam{},
				Messages: []anthropic.MessageParam{
					anthropic.NewUserMessage(anthropic.NewTextBlock("hello")),
				},
			},
		},
		{
			name: "with system prompt",
			req: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role:    genkit.RoleSystem,
						Content: []*genkit.Part{genkit.NewTextPart("system prompt")},
					},
					{
						Role:    genkit.RoleUser,
						Content: []*genkit.Part{genkit.NewTextPart("hello")},
					},
				},
			},
			config: anthropic.MessageNewParams{MaxTokens: 10},
			expected: &anthropic.MessageNewParams{
				MaxTokens: 10,
				System: []anthropic.TextBlockParam{
					{Text: "system prompt"},
				},
				Messages: []anthropic.MessageParam{
					anthropic.NewUserMessage(anthropic.NewTextBlock("hello")),
				},
			},
		},
		{
			// max_tokens is required by the API, so an unset value falls back to
			// DefaultMaxOutputTokens rather than failing the request.
			name: "no max tokens falls back to the default",
			req: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role:    genkit.RoleUser,
						Content: []*genkit.Part{genkit.NewTextPart("hello")},
					},
				},
			},
			expected: &anthropic.MessageNewParams{
				MaxTokens: DefaultMaxOutputTokens,
				Messages: []anthropic.MessageParam{
					anthropic.NewUserMessage(anthropic.NewTextBlock("hello")),
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := toAnthropicRequest("anthropic", tt.req, tt.config)
			if checkError(t, err, tt.expectedErr) {
				return
			}
			if got.MaxTokens != tt.expected.MaxTokens {
				t.Errorf("MaxTokens = %d, want %d", got.MaxTokens, tt.expected.MaxTokens)
			}
			if (len(tt.expected.System) > 0 || len(got.System) > 0) && !reflect.DeepEqual(tt.expected.System, got.System) {
				t.Errorf("System mismatch, got = %+v, want %+v", got.System, tt.expected.System)
			}
			if (len(tt.expected.Messages) > 0 || len(got.Messages) > 0) && !reflect.DeepEqual(tt.expected.Messages, got.Messages) {
				t.Errorf("Messages mismatch, got = %+v, want %+v", got.Messages, tt.expected.Messages)
			}
		})
	}
}

func TestToAnthropicRequest_StructuredOutput(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"answer": map[string]any{"type": "string"},
		},
		"required": []string{"answer"},
	}

	req := &genkit.ModelRequest{
		Messages: []*genkit.Message{
			{
				Role:    genkit.RoleUser,
				Content: []*genkit.Part{genkit.NewTextPart("hello")},
			},
		},
		Output: &genkit.ModelOutputConfig{
			Format:      "json",
			Schema:      schema,
			Constrained: true,
		},
	}

	got, err := toAnthropicRequest("anthropic", req, anthropic.MessageNewParams{MaxTokens: 100})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if got.OutputConfig.Format.Schema == nil {
		t.Fatal("expected OutputConfig schema to be present")
	}

	// Verify the schema has additionalProperties: false added by enforceStrictSchema
	wantSchema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"properties": map[string]any{
			"answer": map[string]any{"type": "string"},
		},
		"required": []any{"answer"},
	}

	if diff := cmp.Diff(wantSchema, got.OutputConfig.Format.Schema); diff != "" {
		t.Errorf("OutputConfig schema mismatch (-want +got):\n%s", diff)
	}
}

// The array and enum formats ask for a constraint too. Without one their
// request would reach the API with neither a constraint nor, since the model
// claims constrained output, the format instructions.
func TestToAnthropicRequest_StructuredOutputNonObjectRoot(t *testing.T) {
	for format, schema := range map[string]map[string]any{
		"array": {"type": "array", "items": map[string]any{"type": "string"}},
		"enum":  {"type": "string", "enum": []any{"red", "green"}},
	} {
		req := userRequest()
		req.Output = &genkit.ModelOutputConfig{Format: format, Schema: schema, Constrained: true}
		got, err := toAnthropicRequest("anthropic", req, anthropic.MessageNewParams{MaxTokens: 100})
		if err != nil {
			t.Fatalf("%s: unexpected error: %v", format, err)
		}
		if got.OutputConfig.Format.Schema["type"] != schema["type"] {
			t.Errorf("%s: OutputConfig schema = %v, want the %s schema", format, got.OutputConfig.Format.Schema, format)
		}
	}
}

// userRequest builds a minimal request carrying a single user message. The
// config travels beside the request now, so it is not part of it.
func userRequest() *genkit.ModelRequest {
	return &genkit.ModelRequest{
		Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewTextPart("hi"))},
	}
}

// wireJSON marshals v the way it would be sent to the Anthropic API.
func wireJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return string(b)
}

func TestToAnthropicPartsMediaTypes(t *testing.T) {
	tests := []struct {
		name        string
		part        *genkit.Part
		want        string
		expectedErr string
	}{
		{
			name: "png stays an image block",
			part: genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="),
			want: `"type":"image"`,
		},
		{
			// Anthropic only accepts images in an image block; a PDF sent as one
			// is rejected by the API.
			name: "pdf becomes a document block",
			part: genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBERi0xLjQK"),
			want: `"type":"document"`,
		},
		{
			name: "plain text becomes a document block",
			part: genkit.NewMediaPart("text/plain", "data:text/plain;base64,aGVsbG8="),
			want: `"type":"document"`,
		},
		{
			name:        "unsupported type is rejected",
			part:        genkit.NewMediaPart("audio/mpeg", "data:audio/mpeg;base64,SUQzAw=="),
			expectedErr: `unsupported media content type "audio/mpeg"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := toAnthropicParts([]*genkit.Part{tt.part})
			if checkError(t, err, tt.expectedErr) {
				return
			}
			if wire := wireJSON(t, got); !strings.Contains(wire, tt.want) {
				t.Errorf("got %s, want it to contain %s", wire, tt.want)
			}
		})
	}
}

func TestToAnthropicPartsReasoningSignature(t *testing.T) {
	part := genkit.NewReasoningPart("thinking...", "sig-abc")

	t.Run("in process", func(t *testing.T) {
		got, err := toAnthropicParts([]*genkit.Part{part})
		if err != nil {
			t.Fatalf("toAnthropicParts: %v", err)
		}
		if wire := wireJSON(t, got); !strings.Contains(wire, `"signature":"sig-abc"`) {
			t.Errorf("signature missing: %s", wire)
		}
	})

	t.Run("after a JSON roundtrip", func(t *testing.T) {
		raw, err := json.Marshal(part)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		var restored genkit.Part
		if err := json.Unmarshal(raw, &restored); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		got, err := toAnthropicParts([]*genkit.Part{&restored})
		if err != nil {
			t.Fatalf("toAnthropicParts: %v", err)
		}
		if wire := wireJSON(t, got); !strings.Contains(wire, `"signature":"sig-abc"`) {
			t.Errorf("signature lost across roundtrip: %s", wire)
		}
	})

	t.Run("cross-provider thinking blocks are dropped while same-provider blocks survive", func(t *testing.T) {
		req := &genkit.ModelRequest{
			Messages: []*genkit.Message{
				genkit.NewUserTextMessage("hi"),
				{
					Role:  genkit.RoleModel,
					Model: "googleai/gemini-4-neon",
					Content: []*genkit.Part{
						genkit.NewReasoningPart("gemini thought", "Z2VtaW5pLXNpZw=="),
						genkit.NewTextPart("from gemini"),
					},
				},
				genkit.NewUserTextMessage("next"),
				{
					Role:  genkit.RoleModel,
					Model: "anthropic/claude-opus-4-6",
					Content: []*genkit.Part{
						genkit.NewReasoningPart("claude thought", "claude-sig"),
						genkit.NewTextPart("from claude"),
					},
				},
			},
		}
		got, err := toAnthropicRequest("anthropic", req, anthropic.MessageNewParams{MaxTokens: 100})
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		if len(got.Messages) != 4 {
			t.Fatalf("got %d messages, want 4", len(got.Messages))
		}
		// Foreign Gemini message keeps only text, dropping the incompatible thinking block.
		if len(got.Messages[1].Content) != 1 || got.Messages[1].Content[0].OfText == nil {
			t.Errorf("foreign message content = %s, want only text", wireJSON(t, got.Messages[1].Content))
		}
		// Same-provider Claude message keeps both thinking block and text.
		if len(got.Messages[3].Content) != 2 || got.Messages[3].Content[0].OfThinking == nil {
			t.Errorf("same-provider message content = %s, want thinking + text", wireJSON(t, got.Messages[3].Content))
		}
	})

	t.Run("hand-assembled base64 metadata signature is preserved verbatim", func(t *testing.T) {
		const b64Sig = "EqoBCkYICxgCKkA="
		p := &genkit.Part{
			Kind:      genkit.PartReasoning,
			Reasoning: "thinking...",
			Metadata:  map[string]any{"signature": b64Sig},
		}
		got, err := toAnthropicParts([]*genkit.Part{p})
		if err != nil {
			t.Fatalf("toAnthropicParts: %v", err)
		}
		if wire := wireJSON(t, got); !strings.Contains(wire, `"signature":"`+b64Sig+`"`) {
			t.Errorf("base64 signature was altered: %s", wire)
		}
	})

	t.Run("vertexai namespace separates Gemini from Claude", func(t *testing.T) {
		req := &genkit.ModelRequest{
			Messages: []*genkit.Message{
				genkit.NewUserTextMessage("hi"),
				{
					Role:  genkit.RoleModel,
					Model: "vertexai/gemini-4-neon",
					Content: []*genkit.Part{
						genkit.NewReasoningPart("gemini thought", "Z2VtaW5pLXNpZw=="),
						genkit.NewTextPart("from vertex gemini"),
					},
				},
				genkit.NewUserTextMessage("next"),
				{
					Role:  genkit.RoleModel,
					Model: "vertexai/claude-opus-4-6",
					Content: []*genkit.Part{
						genkit.NewReasoningPart("claude thought", "claude-sig"),
						genkit.NewTextPart("from vertex claude"),
					},
				},
			},
		}
		got, err := toAnthropicRequest("vertexai", req, anthropic.MessageNewParams{MaxTokens: 100})
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		if len(got.Messages[1].Content) != 1 || got.Messages[1].Content[0].OfText == nil {
			t.Errorf("vertex gemini content = %s, want only text", wireJSON(t, got.Messages[1].Content))
		}
		if len(got.Messages[3].Content) != 2 || got.Messages[3].Content[0].OfThinking == nil {
			t.Errorf("vertex claude content = %s, want thinking + text", wireJSON(t, got.Messages[3].Content))
		}
	})
}

func TestAnthropicServerExecutedToolsRoundTrip(t *testing.T) {
	rawMsg := `{
		"id": "msg_1",
		"type": "message",
		"role": "assistant",
		"model": "claude-sonnet-4-6",
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 10, "output_tokens": 20},
		"content": [
			{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "genkit"}},
			{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{"type": "web_search_result", "url": "https://genkit.dev", "title": "Genkit", "encrypted_content": "enc123"}]},
			{"type": "text", "text": "Genkit is at genkit.dev."}
		]
	}`
	var msg anthropic.Message
	if err := json.Unmarshal([]byte(rawMsg), &msg); err != nil {
		t.Fatalf("unmarshal anthropic message: %v", err)
	}
	resp, err := toGenkitResponse(&msg, 0)
	if err != nil {
		t.Fatalf("toGenkitResponse: %v", err)
	}
	if len(resp.Message.Content) != 3 {
		t.Fatalf("len(content) = %d, want 3", len(resp.Message.Content))
	}
	if !resp.Message.Content[0].ToolRequest.IsProviderExecuted() || resp.Message.Content[0].ToolRequest.Name != "web_search" {
		t.Fatalf("content[0] = %+v, want provider-executed web_search request", resp.Message.Content[0])
	}
	if !resp.Message.Content[1].ToolResponse.IsProviderExecuted() || resp.Message.Content[1].ToolResponse.Ref != "srvtoolu_1" {
		t.Fatalf("content[1] = %+v, want provider-executed web_search response", resp.Message.Content[1])
	}
	if len(resp.ToolRequests()) != 0 {
		t.Errorf("ToolRequests() = %v, want empty for server-side tool call", resp.ToolRequests())
	}

	// Replaying the model turn back to Anthropic must keep RoleAssistant (not flip to user).
	resp.Message.Model = "anthropic/claude-sonnet-4-6"
	req, err := toAnthropicRequest("anthropic", &genkit.ModelRequest{
		Messages: []*genkit.Message{
			genkit.NewUserTextMessage("find genkit"),
			resp.Message,
			genkit.NewUserTextMessage("tell me more"),
		},
	}, anthropic.MessageNewParams{MaxTokens: 100})
	if err != nil {
		t.Fatalf("toAnthropicRequest: %v", err)
	}
	if req.Messages[1].Role != anthropic.MessageParamRoleAssistant {
		t.Errorf("replayed model message role = %q, want assistant", req.Messages[1].Role)
	}
	if len(req.Messages[1].Content) != 3 {
		t.Errorf("replayed model message content len = %d, want 3: %s", len(req.Messages[1].Content), wireJSON(t, req.Messages[1].Content))
	}
}

func TestToAnthropicRequestPreservesConfig(t *testing.T) {
	// Server-side tools can only be expressed through the config, so the
	// genkit tool list must merge with them rather than replace them. The same
	// config value is reused across both calls, which also pins that a request
	// amends its own copy rather than the caller's.
	t.Run("config tools survive", func(t *testing.T) {
		config := anthropic.MessageNewParams{
			MaxTokens: 100,
			Tools: []anthropic.ToolUnionParam{
				{OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{}},
			},
		}
		got, err := toAnthropicRequest("anthropic", userRequest(), config)
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		if len(got.Tools) != 1 {
			t.Fatalf("got %d tools, want the config tool preserved", len(got.Tools))
		}

		req := userRequest()
		req.Tools = []*genkit.ToolDefinition{{
			Name:        "my_tool",
			Description: "d",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		}}
		got, err = toAnthropicRequest("anthropic", req, config)
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		if len(got.Tools) != 2 {
			t.Errorf("got %d tools, want the config tool plus the genkit tool", len(got.Tools))
		}
	})

	// The request's config is a shallow copy, so its Tools header still points
	// at the caller's backing array. Appending in place would write the genkit
	// tools into that array's spare capacity, which concurrent requests over a
	// hoisted config race over. Length alone does not catch it: an in-place
	// append leaves the caller's length untouched while overwriting the slots
	// past it.
	t.Run("appending tools leaves the caller's array alone", func(t *testing.T) {
		configTools := make([]anthropic.ToolUnionParam, 1, 4)
		configTools[0] = anthropic.ToolUnionParam{OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{}}
		config := anthropic.MessageNewParams{MaxTokens: 100, Tools: configTools}

		req := userRequest()
		req.Tools = []*genkit.ToolDefinition{{
			Name:        "my_tool",
			Description: "d",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		}}

		got, err := toAnthropicRequest("anthropic", req, config)
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		if len(got.Tools) != 2 {
			t.Fatalf("got %d tools, want the config tool plus the genkit tool", len(got.Tools))
		}
		if &got.Tools[0] == &configTools[0] {
			t.Error("the request's tools share the caller's backing array")
		}
		for i, tool := range configTools[:cap(configTools)] {
			if i == 0 {
				continue
			}
			if tool.OfTool != nil {
				t.Errorf("the caller's spare capacity was written at index %d", i)
			}
		}
	})

	// Assigning a fresh OutputConfig would drop a config-provided effort.
	t.Run("output config effort survives structured output", func(t *testing.T) {
		config := anthropic.MessageNewParams{
			MaxTokens:    100,
			OutputConfig: anthropic.OutputConfigParam{Effort: anthropic.OutputConfigEffort("high")},
		}
		req := userRequest()
		req.Output = &genkit.ModelOutputConfig{
			Format:      "json",
			Constrained: true,
			Schema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"a": map[string]any{"type": "string"}},
			},
		}
		got, err := toAnthropicRequest("anthropic", req, config)
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		wire := wireJSON(t, got.OutputConfig)
		if !strings.Contains(wire, `"effort":"high"`) {
			t.Errorf("effort dropped: %s", wire)
		}
		if !strings.Contains(wire, `"json_schema"`) {
			t.Errorf("format missing: %s", wire)
		}
	})

	t.Run("config tool choice survives when unset", func(t *testing.T) {
		got, err := toAnthropicRequest("anthropic", userRequest(), anthropic.MessageNewParams{
			MaxTokens:  100,
			ToolChoice: anthropic.ToolChoiceUnionParam{OfTool: &anthropic.ToolChoiceToolParam{Name: "pinned"}},
		})
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		if wire := wireJSON(t, got.ToolChoice); !strings.Contains(wire, "pinned") {
			t.Errorf("config tool choice dropped: %s", wire)
		}
	})

	// Anthropic rejects an empty content array, and an empty tools array
	// conflicts with a config-provided tool_choice.
	t.Run("no empty arrays on the wire", func(t *testing.T) {
		got, err := toAnthropicRequest("anthropic", userRequest(), anthropic.MessageNewParams{})
		if err != nil {
			t.Fatalf("toAnthropicRequest: %v", err)
		}
		wire := wireJSON(t, got)
		if strings.Contains(wire, `"tools":[]`) || strings.Contains(wire, `"system":[]`) {
			t.Errorf("empty arrays present: %s", wire)
		}
	})
}

func TestToAnthropicRequestToolChoice(t *testing.T) {
	tests := []struct {
		choice genkit.ToolChoice
		want   string
	}{
		{genkit.ToolChoiceAuto, `"type":"auto"`},
		{genkit.ToolChoiceRequired, `"type":"any"`},
		{genkit.ToolChoiceNone, `"type":"none"`},
	}

	for _, tt := range tests {
		t.Run(string(tt.choice), func(t *testing.T) {
			req := userRequest()
			req.ToolChoice = tt.choice
			got, err := toAnthropicRequest("anthropic", req, anthropic.MessageNewParams{})
			if err != nil {
				t.Fatalf("toAnthropicRequest: %v", err)
			}
			if wire := wireJSON(t, got.ToolChoice); !strings.Contains(wire, tt.want) {
				t.Errorf("got %s, want it to contain %s", wire, tt.want)
			}
		})
	}
}

// A message whose content is empty must be skipped rather than indexed into.
func TestToAnthropicRequestSkipsEmptyMessages(t *testing.T) {
	got, err := toAnthropicRequest("anthropic", &genkit.ModelRequest{
		Messages: []*genkit.Message{
			{Role: genkit.RoleModel, Content: nil},
			genkit.NewUserMessage(genkit.NewTextPart("hi")),
		},
	}, anthropic.MessageNewParams{MaxTokens: 100})
	if err != nil {
		t.Fatalf("toAnthropicRequest: %v", err)
	}
	if len(got.Messages) != 1 {
		t.Errorf("got %d messages, want the empty one skipped", len(got.Messages))
	}
}

func checkError(t *testing.T, err error, expectedErr string) bool {
	t.Helper()
	if expectedErr != "" {
		if err == nil {
			t.Errorf("expecting error containing %q, got nil", expectedErr)
		} else if !strings.Contains(err.Error(), expectedErr) {
			t.Errorf("expecting error to contain %q, but got: %q", expectedErr, err.Error())
		}
		return true
	}
	if err != nil {
		t.Errorf("expected no error, got: %v", err)
		return true
	}
	return false
}

// TestGenerateReportsUsage pins how Anthropic's usage maps onto the
// [genkit.GenerationUsage] convention, from usage the API returned live.
// Anthropic's input_tokens leaves out cache reads and writes, and its
// output_tokens includes thinking, which it also reports apart. A stream's
// final counts arrive on message_delta, of which the SDK's accumulator keeps
// only output_tokens, so the stream case pins that the rest is not lost.
func TestGenerateReportsUsage(t *testing.T) {
	for _, tc := range []struct {
		name   string
		stream bool
		body   string
		want   *genkit.GenerationUsage
	}{
		{
			name: "cache write",
			body: `{"id":"msg_1","type":"message","role":"assistant","model":"claude-haiku-4-5","content":[{"type":"text","text":"0.05"}],"stop_reason":"end_turn","usage":{"input_tokens":75,"cache_creation_input_tokens":12608,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":12608,"ephemeral_1h_input_tokens":0},"output_tokens":214,"output_tokens_details":{"thinking_tokens":206},"service_tier":"standard"}}`,
			want: &genkit.GenerationUsage{
				InputTokens:      12683,
				CacheWriteTokens: 12608,
				OutputTokens:     8,
				ThoughtsTokens:   206,
				TotalTokens:      12897,
				Custom:           map[string]float64{"cacheWrite5mTokens": 12608},
			},
		},
		{
			name:   "stream cache read",
			stream: true,
			body: "event: message_start\n" +
				`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-haiku-4-5","content":[],"stop_reason":null,"usage":{"input_tokens":75,"cache_creation_input_tokens":0,"cache_read_input_tokens":12608,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":3,"service_tier":"standard"}}}` + "\n\n" +
				"event: content_block_start\n" +
				`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
				"event: content_block_delta\n" +
				`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"0.05"}}` + "\n\n" +
				"event: content_block_stop\n" +
				`data: {"type":"content_block_stop","index":0}` + "\n\n" +
				"event: message_delta\n" +
				`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":75,"cache_creation_input_tokens":0,"cache_read_input_tokens":12608,"output_tokens":256,"output_tokens_details":{"thinking_tokens":248},"server_tool_use":{"web_search_requests":1}}}` + "\n\n" +
				"event: message_stop\n" +
				`data: {"type":"message_stop"}` + "\n\n",
			want: &genkit.GenerationUsage{
				InputTokens:         12683,
				CachedContentTokens: 12608,
				OutputTokens:        8,
				ThoughtsTokens:      248,
				TotalTokens:         12939,
				Custom:              map[string]float64{"webSearchRequests": 1},
			},
		},
		{
			// A later delta that leaves the thinking breakdown out does not
			// fold the thinking back into the output.
			name:   "stream second delta without thinking",
			stream: true,
			body: "event: message_start\n" +
				`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-haiku-4-5","content":[],"stop_reason":null,"usage":{"input_tokens":75,"output_tokens":3}}}` + "\n\n" +
				"event: message_delta\n" +
				`data: {"type":"message_delta","delta":{"stop_reason":null},"usage":{"output_tokens":256,"output_tokens_details":{"thinking_tokens":248}}}` + "\n\n" +
				"event: message_delta\n" +
				`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":256}}` + "\n\n" +
				"event: message_stop\n" +
				`data: {"type":"message_stop"}` + "\n\n",
			want: &genkit.GenerationUsage{
				InputTokens:    75,
				OutputTokens:   8,
				ThoughtsTokens: 248,
				TotalTokens:    331,
			},
		},
		{
			// A delta's counts are cumulative, so a zeroed input count does
			// not lower the start's, and cache writes added after the start
			// with no split by lifetime drop the start's partial split.
			name:   "stream delta below start",
			stream: true,
			body: "event: message_start\n" +
				`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-haiku-4-5","content":[],"stop_reason":null,"usage":{"input_tokens":75,"cache_creation_input_tokens":100,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":100,"ephemeral_1h_input_tokens":0},"output_tokens":1}}}` + "\n\n" +
				"event: message_delta\n" +
				`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":0,"cache_creation_input_tokens":300,"output_tokens":50,"server_tool_use":{"web_search_requests":1}}}` + "\n\n" +
				"event: message_stop\n" +
				`data: {"type":"message_stop"}` + "\n\n",
			want: &genkit.GenerationUsage{
				InputTokens:      375,
				CacheWriteTokens: 300,
				OutputTokens:     50,
				TotalTokens:      425,
				Custom:           map[string]float64{"webSearchRequests": 1},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.stream {
					w.Header().Set("Content-Type", "text/event-stream")
				} else {
					w.Header().Set("Content-Type", "application/json")
				}
				_, _ = io.WriteString(w, tc.body)
			}))
			defer server.Close()

			client := anthropic.NewClient(option.WithBaseURL(server.URL), option.WithAPIKey("stub"))
			var cb func(context.Context, *genkit.ModelResponseChunk) error
			if tc.stream {
				cb = func(context.Context, *genkit.ModelResponseChunk) error { return nil }
			}
			resp, err := generate(t.Context(), client, "anthropic", "claude-haiku-4-5",
				&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}},
				anthropic.MessageNewParams{}, cb)
			if err != nil {
				t.Fatalf("generate() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, resp.Usage); diff != "" {
				t.Errorf("Usage mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestGenerateStreamsWhenSDKRefuses pins when a request without a stream
// callback goes out as a streaming one: exactly when the SDK would refuse it
// as non-streaming, which is a max_tokens past ten minutes of expected output,
// or past the model's non-streaming cap, with no request timeout set. Either
// way the caller gets the same response.
func TestGenerateStreamsWhenSDKRefuses(t *testing.T) {
	const (
		jsonBody = `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"Paris"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"cache_read_input_tokens":4,"output_tokens":20,"output_tokens_details":{"thinking_tokens":15}}}`
		sseBody  = "event: message_start\n" +
			`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"usage":{"input_tokens":10,"cache_read_input_tokens":4,"output_tokens":1}}}` + "\n\n" +
			"event: content_block_start\n" +
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
			"event: content_block_delta\n" +
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Paris"}}` + "\n\n" +
			"event: content_block_stop\n" +
			`data: {"type":"content_block_stop","index":0}` + "\n\n" +
			"event: message_delta\n" +
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":20,"output_tokens_details":{"thinking_tokens":15}}}` + "\n\n" +
			"event: message_stop\n" +
			`data: {"type":"message_stop"}` + "\n\n"
	)
	for _, tc := range []struct {
		name       string
		model      string
		maxTokens  int64
		opts       []option.RequestOption
		wantStream bool
	}{
		{name: "small max_tokens", model: "claude-haiku-4-5", maxTokens: 1024},
		{name: "at the ten-minute bound", model: "claude-haiku-4-5", maxTokens: 21333},
		{name: "past the ten-minute bound", model: "claude-haiku-4-5", maxTokens: 21334, wantStream: true},
		{name: "past the model's non-streaming cap", model: "claude-opus-4-0", maxTokens: 8193, wantStream: true},
		{
			name:      "request timeout set",
			model:     "claude-haiku-4-5",
			maxTokens: 64000,
			opts:      []option.RequestOption{option.WithRequestTimeout(time.Hour)},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var gotStream bool
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct {
					Stream bool `json:"stream"`
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decoding request body: %v", err)
				}
				gotStream = body.Stream
				if body.Stream {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, sseBody)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, jsonBody)
			}))
			defer server.Close()

			opts := append([]option.RequestOption{option.WithBaseURL(server.URL), option.WithAPIKey("stub")}, tc.opts...)
			client := anthropic.NewClient(opts...)
			input := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}
			resp, err := generate(t.Context(), client, "anthropic", tc.model, input,
				anthropic.MessageNewParams{MaxTokens: tc.maxTokens}, nil)
			if err != nil {
				t.Fatalf("generate() error = %v", err)
			}
			if gotStream != tc.wantStream {
				t.Errorf("request stream = %v, want %v", gotStream, tc.wantStream)
			}
			want := &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("Paris"),
				FinishReason: genkit.FinishReasonStop,
				Request:      input,
				Usage: &genkit.GenerationUsage{
					InputTokens:         14,
					CachedContentTokens: 4,
					OutputTokens:        5,
					ThoughtsTokens:      15,
					TotalTokens:         34,
				},
			}
			if diff := cmp.Diff(want, resp, cmpopts.IgnoreUnexported(genkit.ModelResponse{}), cmpopts.IgnoreFields(genkit.ModelResponse{}, "Raw")); diff != "" {
				t.Errorf("generate() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// A redacted_thinking block is thinking the API encrypted for safety reasons.
// It must not fail the response, and the next turn must send it back
// unchanged, after the history has gone through JSON as a stored session does.
func TestRedactedThinkingRoundTrip(t *testing.T) {
	var m anthropic.Message
	if err := json.Unmarshal([]byte(`{
		"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5",
		"stop_reason": "end_turn",
		"content": [
			{"type": "thinking", "thinking": "Let me think.", "signature": "sig"},
			{"type": "redacted_thinking", "data": "EmwKAhgB"},
			{"type": "text", "text": "Done."}
		],
		"usage": {"input_tokens": 1, "output_tokens": 2}
	}`), &m); err != nil {
		t.Fatalf("unmarshal message: %v", err)
	}
	resp, err := toGenkitResponse(&m, 0)
	if err != nil {
		t.Fatalf("toGenkitResponse() error = %v", err)
	}
	if got := resp.Reasoning(); got != "Let me think." {
		t.Errorf("Reasoning() = %q, want only the readable thinking", got)
	}

	var stored genkit.Message
	b, err := json.Marshal(resp.Message)
	if err != nil {
		t.Fatalf("marshal message: %v", err)
	}
	if err := json.Unmarshal(b, &stored); err != nil {
		t.Fatalf("unmarshal message: %v", err)
	}
	blocks, err := toAnthropicParts(stored.Content)
	if err != nil {
		t.Fatalf("toAnthropicParts() error = %v", err)
	}
	if got, want := wireJSON(t, blocks[1]), `{"data":"EmwKAhgB","type":"redacted_thinking"}`; got != want {
		t.Errorf("block = %s, want %s", got, want)
	}
}
