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

package genkit

import (
	"context"
	"fmt"
	"github.com/genkit-ai/genkit-go/v2/action"
	"reflect"
	"strings"
	"testing"
)

func TestValidateSupport(t *testing.T) {
	tests := []struct {
		name    string
		opts    *ModelOptions
		input   *ModelRequest
		wantErr bool
	}{
		{
			name: "valid request with no special features",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					Media:      false,
					Tools:      false,
					Multiturn:  false,
					ToolChoice: false,
					SystemRole: false,
				},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewUserTextMessage("hello"),
				},
			},
			wantErr: false,
		},
		{
			name: "media not supported but requested",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					Media: false,
				},
			},
			input: &ModelRequest{
				Messages: []*Message{
					{Content: []*Part{NewMediaPart("image/png", "data:image/png;base64,...")}},
				},
			},
			wantErr: true,
		},
		{
			name: "tools not supported but requested",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					Tools: false,
				},
			},
			input: &ModelRequest{
				Tools: []*ToolDefinition{
					{
						Name:        "test-tool",
						Description: "A test tool",
					},
				},
			},
			wantErr: true,
		},
		{
			name: "multiturn not supported but requested",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					Multiturn: false,
				},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewUserTextMessage("message 1"),
					NewUserTextMessage("message 2"),
				},
			},
			wantErr: true,
		},
		{
			name: "tool choice not supported but requested",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					ToolChoice: false,
				},
			},
			input: &ModelRequest{
				ToolChoice: ToolChoiceRequired,
			},
			wantErr: true,
		},
		{
			name: "system role not supported but requested",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					SystemRole: false,
				},
			},
			input: &ModelRequest{
				Messages: []*Message{
					{Role: RoleSystem, Content: []*Part{NewTextPart("system instruction")}},
				},
			},
			wantErr: true,
		},
		{
			name: "all features supported and used",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					Media:      true,
					Tools:      true,
					Multiturn:  true,
					ToolChoice: true,
					SystemRole: true,
				},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("be helpful"),
					NewUserTextMessage("hello! look at this image"),
					{Content: []*Part{NewMediaPart("image/png", "data:image/png;base64,...")}},
				},
				Tools: []*ToolDefinition{
					{
						Name:        "test-tool",
						Description: "A test tool",
					},
				},
				ToolChoice: ToolChoiceNone,
			},
			wantErr: false,
		},
		{
			name: "nil supports defaults to no features",
			opts: nil,
			input: &ModelRequest{
				Messages: []*Message{
					{Content: []*Part{NewMediaPart("image/png", "data:image/png;base64,...")}},
				},
			},
			wantErr: true,
		},
		{
			name: "mixed content types in message",
			opts: &ModelOptions{
				Supports: &ModelSupports{
					Media: false,
				},
			},
			input: &ModelRequest{
				Messages: []*Message{
					{Content: []*Part{
						NewTextPart("text content"),
						NewMediaPart("image/png", "data:image/png;base64,..."),
					}},
				},
			},
			wantErr: true,
		},
		{
			name: "supported version",
			opts: &ModelOptions{
				Supports: &ModelSupports{},
				Versions: []string{"v1", "v2"},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewUserTextMessage("hello"),
				},
				Config: map[string]any{"version": "v1"},
			},
			wantErr: false,
		},
		{
			name: "unsupported version",
			opts: &ModelOptions{
				Supports: &ModelSupports{},
				Versions: []string{"v1", "v2"},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewUserTextMessage("hello"),
				},
				Config: map[string]any{"version": "v3"},
			},
			wantErr: true,
		},
		{
			name: "non-string version",
			opts: &ModelOptions{
				Supports: &ModelSupports{},
				Versions: []string{"v1", "v2"},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewUserTextMessage("hello"),
				},
				Config: map[string]any{"version": 1},
			},
			wantErr: true,
		},
		{
			name: "struct with supported version",
			opts: &ModelOptions{
				Supports: &ModelSupports{},
				Versions: []string{"v1", "v2"},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewUserTextMessage("hello"),
				},
				Config: &testGenConfig{Version: "v1"},
			},
			wantErr: false,
		},
		{
			name: "struct with unsupported version",
			opts: &ModelOptions{
				Supports: &ModelSupports{},
				Versions: []string{"v1", "v2"},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewUserTextMessage("hello"),
				},
				Config: &testGenConfig{Version: "v3"},
			},
			wantErr: true,
		},
	}

	mockModelFunc := func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{}, nil
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Version validation moved from validateSupport to
			// normalizeConfig (it must see the raw, pre-conversion config),
			// so chain both here the way model construction does.
			var versions []string
			if tt.opts != nil {
				versions = tt.opts.Versions
			}
			handler := chainModelMiddleware(
				normalizeConfig[any]("test-model", versions),
				validateSupport("test-model", tt.opts),
			)(mockModelFunc)
			_, err := handler(context.Background(), tt.input, nil)

			if (err != nil) != tt.wantErr {
				t.Errorf("validateSupport() error = %v, wantErr %v", err, tt.wantErr)
				if err != nil {
					t.Logf("Error message: %v", err)
				}
			}
		})
	}
}

func TestSimulateSystemPrompt(t *testing.T) {
	testCases := []struct {
		name        string
		opts        *ModelOptions
		options     map[string]string
		input       *ModelRequest
		expected    *ModelRequest
		supportsSys bool
	}{
		{
			name: "system role not supported, system message present",
			opts: &ModelOptions{Supports: &ModelSupports{SystemRole: false}},
			input: &ModelRequest{
				Messages: []*Message{
					{Role: "system", Content: []*Part{NewTextPart("Be helpful.")}},
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					{Role: "user", Content: []*Part{NewTextPart("SYSTEM INSTRUCTIONS:\n"), NewTextPart("Be helpful.")}},
					{Role: "model", Content: []*Part{NewTextPart("Understood.")}},
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			supportsSys: true,
		},
		{
			name: "system role supported, no system message",
			opts: &ModelOptions{Supports: &ModelSupports{SystemRole: true}},
			input: &ModelRequest{
				Messages: []*Message{
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			supportsSys: true,
		},
		{
			name: "system role supported, with system message",
			opts: &ModelOptions{Supports: &ModelSupports{SystemRole: true}},
			input: &ModelRequest{
				Messages: []*Message{
					{Role: "system", Content: []*Part{NewTextPart("Be helpful.")}},
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					{Role: "system", Content: []*Part{NewTextPart("Be helpful.")}},
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			supportsSys: false,
		},
		{
			name: "custom preface and acknowledgement",
			opts: &ModelOptions{Supports: &ModelSupports{SystemRole: false}},
			options: map[string]string{
				"preface":         "CUSTOM PREFACE:\n",
				"acknowledgement": "OKAY!",
			},
			input: &ModelRequest{
				Messages: []*Message{
					{Role: "system", Content: []*Part{NewTextPart("Be helpful.")}},
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					{Role: "user", Content: []*Part{NewTextPart("CUSTOM PREFACE:\n"), NewTextPart("Be helpful.")}},
					{Role: "model", Content: []*Part{NewTextPart("OKAY!")}},
					{Role: "user", Content: []*Part{NewTextPart("Hello.")}},
				},
			},
			supportsSys: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			next := func(ctx context.Context, input *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				if !reflect.DeepEqual(input, tc.expected) {
					t.Errorf("Input messages were not modified as expected. got: %+v, want: %+v", input, tc.expected)
				}
				return &ModelResponse{}, nil
			}
			middleware := simulateSystemPrompt(tc.opts, tc.options)
			_, _ = middleware(next)(context.Background(), tc.input, nil)
		})
	}
}

func TestAugmentWithContext(t *testing.T) {
	testCases := []struct {
		name         string
		opts         *ModelOptions
		options      *augmentWithContextOptions
		input        *ModelRequest
		expected     *ModelRequest
		wantMetadata map[string]any
	}{
		{
			name: "model supports context, should bypass middleware",
			opts: &ModelOptions{Supports: &ModelSupports{Context: true}},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
				},
			},
		},
		{
			name: "no docs, should bypass middleware",
			opts: &ModelOptions{Supports: &ModelSupports{Context: false}},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
				},
			},
		},
		{
			name: "no user messages, should bypass middleware",
			opts: &ModelOptions{Supports: &ModelSupports{Context: false}},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
				},
			},
		},
		{
			name: "context already present , should bypass middleware",
			opts: &ModelOptions{Supports: &ModelSupports{Context: false}},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
					NewUserMessageWithMetadata(map[string]any{"purpose": "context"}, NewTextPart("This is the context")),
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
					NewUserMessageWithMetadata(map[string]any{"purpose": "context"}, NewTextPart("This is the context")),
				},
			},
		},
		{
			name: "context not present multiple docs present , should get augment",
			opts: &ModelOptions{Supports: &ModelSupports{Context: false}},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("My kid is 4 years old."),
					NewUserTextMessage("Poem on star."),
				},
				Docs: []*Document{
					DocumentFromText("this is test doc 1", map[string]any{"purpose": "context", "ref": "doc1"}),
					DocumentFromText("this is test doc 2", map[string]any{"purpose": "context", "ref": "doc2"}),
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("My kid is 4 years old."),
					NewUserMessage(NewTextPart("Poem on star."),
						&Part{Text: "\n\nUse the following information " +
							"to complete your task:\n\n- [doc1]: this is test doc 1\n- [doc2]: this is test doc 2\n\n",
							Metadata: map[string]any{"purpose": "context"}}),
				},
				Docs: []*Document{
					DocumentFromText("this is test doc 1", map[string]any{"purpose": "context", "ref": "doc1"}),
					DocumentFromText("this is test doc 2", map[string]any{"purpose": "context", "ref": "doc2"}),
				},
			},
		},
		{
			name: "custom preface for middleware",
			opts: &ModelOptions{Supports: &ModelSupports{Context: false}},
			options: &augmentWithContextOptions{
				Preface: func() *string {
					s := "\n\nCustom Preface : Use the following information to complete your task:\n\n"
					return &s
				}(),
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
				},
				Docs: []*Document{
					DocumentFromText("this is test doc 1", map[string]any{"purpose": "context", "ref": "doc1"}),
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserMessage(
						NewTextPart("Poem on star."),
						&Part{Text: "\n\nCustom Preface : Use the following information " +
							"to complete your task:\n\n- [doc1]: this is test doc 1\n\n",
							Metadata: map[string]any{"purpose": "context"}}),
				},
				Docs: []*Document{
					DocumentFromText("this is test doc 1", map[string]any{"purpose": "context", "ref": "doc1"}),
				},
			},
		},
		{
			name: "custom item template for middleware",
			opts: &ModelOptions{Supports: &ModelSupports{Context: false}},
			options: &augmentWithContextOptions{
				ItemTemplate: func(d Document, index int, options *augmentWithContextOptions) string {
					out := "- The new context is doc3"
					return out
				},
			},
			input: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					NewUserTextMessage("Poem on star."),
				},
				Docs: []*Document{
					DocumentFromText("this is test doc 1", map[string]any{"purpose": "context", "ref": "doc1"}),
				},
			},
			expected: &ModelRequest{
				Messages: []*Message{
					NewSystemTextMessage("You are a narrator."),
					{Role: "user", Content: []*Part{
						NewTextPart("Poem on star."),
						{Text: "\n\nUse the following information to complete your task:\n\n- The new context is doc3\n",
							Metadata: map[string]any{"purpose": "context"}}},
					},
				},
				Docs: []*Document{
					DocumentFromText("this is test doc 1", map[string]any{"purpose": "context", "ref": "doc1"}),
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			next := func(ctx context.Context, input *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				if !reflect.DeepEqual(input, tc.expected) {
					t.Errorf("Input messages were not modified as expected. got: %+v, want: %+v", input, tc.expected)
				}
				return &ModelResponse{}, nil
			}
			middleware := augmentWithContext(tc.opts, tc.options)
			_, _ = middleware(next)(context.Background(), tc.input, nil)
		})
	}
}

// TestValidateVersion pins the version-validation contract: a declared list
// enforces membership, and a model that declares no versions is unconstrained
// so pinning an arbitrary version is not rejected.
func TestValidateVersion(t *testing.T) {
	declared := []string{"m-1", "m-2"}
	if err := validateVersion("m", declared, map[string]any{"version": "m-2"}); err != nil {
		t.Errorf("declared version rejected: %v", err)
	}
	if err := validateVersion("m", declared, map[string]any{"version": "m-9"}); err == nil {
		t.Error("undeclared version accepted against a declared list")
	}
	for _, versions := range [][]string{nil, {}} {
		if err := validateVersion("m", versions, map[string]any{"version": "m-anything"}); err != nil {
			t.Errorf("version rejected on an unconstrained model (versions=%v): %v", versions, err)
		}
	}
}

// TestModelActionFillsTheCallersRequest pins that a model that leaves
// Response.Request unset gets the request the caller sent, not the one the
// model saw: a model without system role support sees the system prompt as a
// user and model pair, which must not leak into the caller's history.
func TestModelActionFillsTheCallersRequest(t *testing.T) {
	r := childRegistry(t)
	m := NewModel("test/no-system-role", &ModelOptions{Supports: &ModelSupports{Multiturn: true}}, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		if req.Messages[0].Role == RoleSystem {
			t.Errorf("model saw a system message, want it simulated")
		}
		return &ModelResponse{Message: NewModelTextMessage("hi")}, nil
	})
	registerAction(r, m)
	resp, err := Generate(t.Context(), r, WithModel(m), WithSystem("Be brief."), WithPrompt("hello"))
	if err != nil {
		t.Fatal(err)
	}
	history := resp.History()
	if len(history) != 3 || history[0].Role != RoleSystem || history[1].Role != RoleUser {
		t.Errorf("History() = %v, want the system, user, and model messages", history)
	}
}

// TestModelActionOutputOmitsRequest pins that a model action run directly, as
// the Dev UI and the reflection API run it, does not echo the request in its
// output: the trace would carry the input twice and the wire form would
// diverge from JS.
func TestModelActionOutputOmitsRequest(t *testing.T) {
	r := childRegistry(t)
	m := NewModel("test/plain", &ModelOptions{Supports: &ModelSupports{Multiturn: true}}, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage("hi")}, nil
	})
	registerAction(r, m)
	resp, err := m.Generate(t.Context(), &ModelRequest{Messages: []*Message{NewUserTextMessage("hello")}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Request != nil {
		t.Errorf("Request = %+v, want nil", resp.Request)
	}
}

// testTypedConfig is a provider-style config struct used to exercise the
// typed-config deserialization that the New* constructors wrap around user
// functions.
type testTypedConfig struct {
	Temperature float64 `json:"temperature,omitempty"`
	MaxTokens   int     `json:"maxTokens,omitempty"`
}

// otherProviderConfig stands in for a different provider's config type. Its
// JSON shape is compatible with testTypedConfig so that requests carrying it
// pass the action's input schema validation and rejection happens on the Go
// type itself.
type otherProviderConfig struct {
	Temperature float64 `json:"temperature,omitempty"`
}

func TestModelTypedConfig(t *testing.T) {
	r := &Genkit{reg: newRegistry()}

	var got testTypedConfig
	var gotReqConfig any
	m := NewModel("test/typed-config", nil, func(ctx context.Context, req *ModelRequest, cfg testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
		got = cfg
		gotReqConfig = req.Config
		return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
	})
	registerAction(r, m)

	tests := []struct {
		name    string
		config  any
		want    testTypedConfig
		wantErr string
	}{
		{name: "nil config yields zero value", config: nil, want: testTypedConfig{}},
		{name: "exact type", config: testTypedConfig{Temperature: 0.5, MaxTokens: 10}, want: testTypedConfig{Temperature: 0.5, MaxTokens: 10}},
		{name: "pointer to exact type", config: &testTypedConfig{Temperature: 0.7}, want: testTypedConfig{Temperature: 0.7}},
		{name: "map is deserialized", config: map[string]any{"temperature": 0.9, "maxTokens": 5}, want: testTypedConfig{Temperature: 0.9, MaxTokens: 5}},
		{name: "mismatched struct type is rejected", config: otherProviderConfig{Temperature: 0.2}, wantErr: "invalid config type"},
		{name: "mismatched pointer type is rejected", config: &otherProviderConfig{Temperature: 0.2}, wantErr: "invalid config type"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got = testTypedConfig{}
			req := &ModelRequest{
				Messages: []*Message{NewUserTextMessage("hi")},
				Config:   tt.config,
			}
			_, err := m.Generate(context.Background(), req, nil)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("Generate() error = %v, want error containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Generate() unexpected error: %v", err)
			}
			if got != tt.want {
				t.Errorf("config = %+v, want %+v", got, tt.want)
			}
			if gotReqConfig != any(tt.want) {
				t.Errorf("req.Config = %#v, want normalized to %#v", gotReqConfig, tt.want)
			}
		})
	}
}

// TestModelConfigNormalizedBeforeBuiltins pins the boundary ordering: config
// resolution runs outermost in the model's built-in chain, so a mismatched
// config type is reported before capability validation (which would otherwise
// reject this request for containing unsupported media).
func TestModelConfigNormalizedBeforeBuiltins(t *testing.T) {
	r := &Genkit{reg: newRegistry()}

	m := NewModel("test/config-order", &ModelOptions{
		Supports: &ModelSupports{Multiturn: true}, // no media support
	}, func(ctx context.Context, req *ModelRequest, cfg testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
	})
	registerAction(r, m)

	req := &ModelRequest{
		Messages: []*Message{NewUserMessage(NewMediaPart("image/png", "data:image/png;base64,aGk="))},
		Config:   otherProviderConfig{Temperature: 0.2},
	}
	_, err := m.Generate(context.Background(), req, nil)
	if err == nil || !strings.Contains(err.Error(), "invalid config type") {
		t.Fatalf("Generate() error = %v, want config type error before media support error", err)
	}
}

func TestModelActionMetadata(t *testing.T) {
	m := NewModel("test/model-metadata",
		&ModelOptions{
			Metadata: map[string]any{
				"custom": "value",
				"model":  "caller values must not clobber the reserved keys",
			},
		},
		func(ctx context.Context, req *ModelRequest, cfg testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})

	metadata := m.Desc().Metadata
	if got := metadata["custom"]; got != "value" {
		t.Errorf(`Metadata["custom"] = %v, want "value"`, got)
	}
	if got := metadata["type"]; got != action.TypeModel {
		t.Errorf(`Metadata["type"] = %v, want %v`, got, action.TypeModel)
	}
	if _, ok := metadata["model"].(map[string]any); !ok {
		t.Errorf(`Metadata["model"] = %v, want the built model info map`, metadata["model"])
	}
}

func TestCalculateInputOutputUsage_CountsTextOnly(t *testing.T) {
	req := &ModelRequest{
		Messages: []*Message{
			NewUserMessage(
				NewTextPart("hello"),
				NewMediaBytesPart("image/png", make([]byte, 4096)),
				NewMediaPart("image/jpeg", "data:image/jpeg;base64,AAAAAAAAAAAA"),
			),
		},
	}
	resp := &ModelResponse{
		Message: NewModelMessage(
			NewReasoningPart("long internal reasoning that should not count", "sig"),
			NewTextPart("world!"),
			NewMediaBytesPart("image/png", make([]byte, 2048)),
		),
	}
	CalculateInputOutputUsage(req, resp)

	if resp.Usage.InputCharacters != len("hello") {
		t.Errorf("InputCharacters = %d, want %d", resp.Usage.InputCharacters, len("hello"))
	}
	if resp.Usage.OutputCharacters != len("world!") {
		t.Errorf("OutputCharacters = %d, want %d", resp.Usage.OutputCharacters, len("world!"))
	}
	if resp.Usage.InputImages != 2 {
		t.Errorf("InputImages = %d, want 2", resp.Usage.InputImages)
	}
	if resp.Usage.OutputImages != 1 {
		t.Errorf("OutputImages = %d, want 1", resp.Usage.OutputImages)
	}
}

func TestGenerateSkipsProviderExecutedTools(t *testing.T) {
	r, err := Init(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	m := DefineModel(r, "test/server-tools", &ModelOptions{
		Supports: &ModelSupports{Multiturn: true, Tools: true},
	}, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
		calls++
		return &ModelResponse{
			Message: NewModelMessage(
				NewToolRequestPart(&ToolRequest{
					Name:             "google_search",
					Ref:              "srv-1",
					Input:            map[string]any{"query": "genkit"},
					ProviderExecuted: true,
				}),
				NewToolResponsePart(&ToolResponse{
					Name:             "google_search",
					Ref:              "srv-1",
					Output:           map[string]any{"results": []any{"genkit.dev"}},
					ProviderExecuted: true,
				}),
				NewTextPart("Genkit is at genkit.dev."),
			),
			FinishReason: FinishReasonStop,
		}, nil
	})

	resp, err := Generate(context.Background(), r, WithModel(m), WithPrompt("find genkit"))
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if calls != 1 {
		t.Errorf("model called %d times, want 1 (provider-executed tools must not loop)", calls)
	}
	if len(resp.ToolRequests()) != 0 {
		t.Errorf("ToolRequests() = %v, want empty (provider-executed calls excluded)", resp.ToolRequests())
	}
	if resp.Message.Model != "test/server-tools" {
		t.Errorf("Message.Model = %q, want %q", resp.Message.Model, "test/server-tools")
	}
	if resp.Text() != "Genkit is at genkit.dev." {
		t.Errorf("Text() = %q, want %q", resp.Text(), "Genkit is at genkit.dev.")
	}
}

func TestEmbedderActionMetadata(t *testing.T) {
	e := NewEmbedder("test/embedder-metadata",
		&EmbedderOptions{
			Metadata: map[string]any{
				"custom": "value",
				"info":   "caller values must not clobber the reserved keys",
			},
		},
		func(ctx context.Context, req *EmbedRequest, cfg testTypedConfig) (*EmbedResponse, error) {
			return &EmbedResponse{}, nil
		})

	metadata := e.Desc().Metadata
	if got := metadata["custom"]; got != "value" {
		t.Errorf(`Metadata["custom"] = %v, want "value"`, got)
	}
	if got := metadata["type"]; got != action.TypeEmbedder {
		t.Errorf(`Metadata["type"] = %v, want %v`, got, action.TypeEmbedder)
	}
	if _, ok := metadata["info"].(map[string]any); !ok {
		t.Errorf(`Metadata["info"] = %v, want the built embedder info map`, metadata["info"])
	}
}

func TestBackgroundModelActionMetadata(t *testing.T) {
	bm := NewBackgroundModel("test/bg-metadata",
		&BackgroundModelOptions{
			ModelOptions: ModelOptions{
				Metadata: map[string]any{"inner": "kept", "shared": "inner"},
			},
			Metadata: map[string]any{
				"custom": "value",
				"shared": "outer",
				"model":  "caller values must not clobber the reserved keys",
			},
		},
		func(ctx context.Context, req *ModelRequest, cfg testTypedConfig) (*ModelOperation, error) {
			return &ModelOperation{ID: "op1"}, nil
		},
		func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
			return op, nil
		})

	metadata := bm.Desc().Metadata
	if got := metadata["custom"]; got != "value" {
		t.Errorf(`Metadata["custom"] = %v, want "value"`, got)
	}
	if got := metadata["inner"]; got != "kept" {
		t.Errorf(`Metadata["inner"] = %v, want the embedded ModelOptions metadata carried through`, got)
	}
	if got := metadata["shared"]; got != "outer" {
		t.Errorf(`Metadata["shared"] = %v, want the top-level Metadata to win`, got)
	}
	if got := metadata["type"]; got != action.TypeBackgroundModel {
		t.Errorf(`Metadata["type"] = %v, want %v`, got, action.TypeBackgroundModel)
	}
	if _, ok := metadata["model"].(map[string]any); !ok {
		t.Errorf(`Metadata["model"] = %v, want the built model info map`, metadata["model"])
	}
}

func TestBackgroundModelConfigValidation(t *testing.T) {
	r := &Genkit{reg: newRegistry()}

	bm := NewBackgroundModel("test/bg-typed-config", nil,
		func(ctx context.Context, req *ModelRequest, cfg testTypedConfig) (*ModelOperation, error) {
			return &ModelOperation{ID: "op1", Done: false}, nil
		},
		func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
			return op, nil
		})
	registerAction(r, bm)

	// A config that violates the inferred schema is rejected by input
	// validation at the action boundary, before conversion.
	req := &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   map[string]any{"unknownOption": true},
	}
	if _, err := bm.Start(context.Background(), req); err == nil || !strings.Contains(err.Error(), "schema") {
		t.Fatalf("Start() error = %v, want schema validation error", err)
	}

	// A valid map config passes validation and is converted.
	req = &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   map[string]any{"temperature": 0.5},
	}
	if _, err := bm.Start(context.Background(), req); err != nil {
		t.Fatalf("Start() unexpected error: %v", err)
	}
}

// TestModelVersionWithTypedConfig pins that the framework-level "version" key
// stays admissible on the config slot even when the inferred Config type has
// no version field: version validation must see the key before conversion
// drops it, not have it rejected by the closed inferred schema.
func TestModelVersionWithTypedConfig(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	m := NewModel("test/versioned", &ModelOptions{Versions: []string{"v1"}},
		func(ctx context.Context, req *ModelRequest, cfg testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})
	registerAction(r, m)

	req := &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   map[string]any{"version": "v1", "temperature": 0.5},
	}
	if _, err := m.Generate(context.Background(), req, nil); err != nil {
		t.Fatalf("Generate() with a valid version: %v", err)
	}

	req = &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   map[string]any{"version": "v9"},
	}
	_, err := m.Generate(context.Background(), req, nil)
	if err == nil || !strings.Contains(err.Error(), "version") {
		t.Fatalf("Generate() error = %v, want a version validation error", err)
	}
	if strings.Contains(err.Error(), "schema") {
		t.Fatalf("Generate() error = %v, want the version error, not a schema rejection", err)
	}

	if _, ok := advertisedConfigProps(t, m)["version"]; !ok {
		t.Error("a model declaring Versions should advertise the version property")
	}
}

type nilableSub struct {
	A string `json:"a"`
}

// nilableConfig has one nilable field of each kind without omitempty, so its
// own partially filled value marshals nulls into the config slot.
type nilableConfig struct {
	Sub  *nilableSub       `json:"sub"`
	List []string          `json:"list"`
	M    map[string]string `json:"m"`
	Name *string           `json:"name"`
	T    float64           `json:"t,omitempty"`
}

// TestInferredConfigSchemaToleratesNulls pins that an inferred config schema
// accepts the config type's own partial value. A nilable field lacking
// omitempty marshals to null, so enforcing its declared type would reject
// every request that leaves it unset. Widening must not cost the checks that
// make enforcement worth having, so unknown and mistyped fields still fail.
func TestInferredConfigSchemaToleratesNulls(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	m := NewModel("test/nilable", &ModelOptions{},
		func(ctx context.Context, req *ModelRequest, cfg nilableConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})
	registerAction(r, m)

	generate := func(config any) error {
		_, err := m.Generate(context.Background(), &ModelRequest{
			Messages: []*Message{NewUserTextMessage("hi")},
			Config:   config,
		}, nil)
		return err
	}

	if err := generate(nilableConfig{T: 0.5}); err != nil {
		t.Errorf("a partial config of the action's own type was rejected: %v", err)
	}
	if err := generate(map[string]any{"sub": nil, "list": nil, "name": nil}); err != nil {
		t.Errorf("explicit nulls were rejected: %v", err)
	}
	if err := generate(map[string]any{"bogus": 1}); err == nil {
		t.Error("an unknown config field should still be rejected")
	}
	if err := generate(map[string]any{"t": "hot"}); err == nil {
		t.Error("a mistyped config value should still be rejected")
	}
	if err := generate(map[string]any{"sub": map[string]any{"nope": 1}}); err == nil {
		t.Error("an unknown nested field should still be rejected")
	}

	// The advertised schema stays clean: null tolerance is an enforcement
	// concern, and the dev UI should show the field's real type.
	props := advertisedConfigProps(t, m)
	sub, ok := props["sub"].(map[string]any)
	if !ok {
		t.Fatalf("advertised properties.sub = %v, want a schema", props["sub"])
	}
	if sub["type"] != "object" {
		t.Errorf("advertised properties.sub.type = %v, want a plain \"object\"", sub["type"])
	}
}

// TestModelWithoutVersionsHidesVersionProperty is the other half of
// [TestModelVersionWithTypedConfig]: version validation rejects every value
// when a model declares no versions, so advertising the key there would offer
// a config field that can only ever error.
func TestModelWithoutVersionsHidesVersionProperty(t *testing.T) {
	m := NewModel("test/unversioned", &ModelOptions{},
		func(ctx context.Context, req *ModelRequest, cfg testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})

	if _, ok := advertisedConfigProps(t, m)["version"]; ok {
		t.Error("a model declaring no Versions should not advertise the version property")
	}
}

// advertisedConfigProps returns the properties of the config schema a model
// advertises to the dev UI.
func advertisedConfigProps(t *testing.T, m *Model) map[string]any {
	t.Helper()
	model, ok := m.Desc().Metadata["model"].(map[string]any)
	if !ok {
		t.Fatalf("model metadata missing, got %v", m.Desc().Metadata)
	}
	schema, ok := model["customOptions"].(map[string]any)
	if !ok {
		t.Fatalf("customOptions is %T, want map[string]any", model["customOptions"])
	}
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatalf("customOptions has no properties map, got %v", schema)
	}
	return props
}

// strictFieldConfig has fields without omitempty; the inferred schema must
// not turn them into required config keys, since a config is partial by
// nature.
type strictFieldConfig struct {
	Temperature float64 `json:"temperature"`
	MaxTokens   int     `json:"maxTokens"`
}

func TestPartialConfigNotRequired(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	m := NewModel("test/partial-config", nil,
		func(ctx context.Context, req *ModelRequest, cfg strictFieldConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})
	registerAction(r, m)

	req := &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   map[string]any{"temperature": 0.5},
	}
	if _, err := m.Generate(context.Background(), req, nil); err != nil {
		t.Fatalf("Generate() with a partial config: %v", err)
	}

	// Stripping required must not open the schema: unknown keys stay rejected.
	req = &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   map[string]any{"unknownOption": true},
	}
	if _, err := m.Generate(context.Background(), req, nil); err == nil || !strings.Contains(err.Error(), "schema") {
		t.Fatalf("Generate() error = %v, want schema validation error for an unknown key", err)
	}
}

// TestPointerConfigNilStaysNil pins that a request carrying no config keeps a
// nil config slot when Config is a pointer type: boxing the typed nil would
// make req.Config compare non-nil while dereferencing it still panics.
func TestPointerConfigNilStaysNil(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	var gotCfg *testTypedConfig
	var gotReqConfig any
	m := NewModel("test/pointer-config", nil,
		func(ctx context.Context, req *ModelRequest, cfg *testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			gotCfg = cfg
			gotReqConfig = req.Config
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})
	registerAction(r, m)

	req := &ModelRequest{Messages: []*Message{NewUserTextMessage("hi")}}
	if _, err := m.Generate(context.Background(), req, nil); err != nil {
		t.Fatalf("Generate() unexpected error: %v", err)
	}
	if gotCfg != nil {
		t.Errorf("cfg = %v, want nil pointer for a request without config", gotCfg)
	}
	if gotReqConfig != nil {
		t.Errorf("req.Config = %#v, want nil for a request without config", gotReqConfig)
	}

	// A populated map still resolves and normalizes to the pointer type.
	req = &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   map[string]any{"temperature": 0.5},
	}
	if _, err := m.Generate(context.Background(), req, nil); err != nil {
		t.Fatalf("Generate() unexpected error: %v", err)
	}
	if gotCfg == nil || gotCfg.Temperature != 0.5 {
		t.Errorf("cfg = %+v, want Temperature 0.5", gotCfg)
	}
	if _, ok := gotReqConfig.(*testTypedConfig); !ok {
		t.Errorf("req.Config = %#v, want normalized to *testTypedConfig", gotReqConfig)
	}
}

// TestCallerRequestNotMutated pins that config normalization happens on the
// action's shallow copy of the request: the caller's struct keeps its raw
// config, so one request can be fanned out to actions with different Config
// types.
func TestCallerRequestNotMutated(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	m := NewModel("test/no-mutation", nil,
		func(ctx context.Context, req *ModelRequest, cfg testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})
	registerAction(r, m)

	raw := map[string]any{"temperature": 0.5}
	req := &ModelRequest{Messages: []*Message{NewUserTextMessage("hi")}, Config: raw}
	if _, err := m.Generate(context.Background(), req, nil); err != nil {
		t.Fatalf("Generate() unexpected error: %v", err)
	}
	if got, ok := req.Config.(map[string]any); !ok || got["temperature"] != 0.5 {
		t.Errorf("req.Config = %#v, want the caller's raw map left untouched", req.Config)
	}

}

func TestModelConfigSchemaInference(t *testing.T) {
	newFn := func() ModelFunc[testTypedConfig] {
		return func(ctx context.Context, req *ModelRequest, cfg testTypedConfig, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		}
	}

	configSchemaOf := func(t *testing.T, m *Model) any {
		t.Helper()
		desc := m.Desc()
		modelMeta, ok := desc.Metadata["model"].(map[string]any)
		if !ok {
			t.Fatalf("missing model metadata: %+v", desc.Metadata)
		}
		return modelMeta["customOptions"]
	}

	t.Run("inferred from Config type", func(t *testing.T) {
		m := NewModel("test/inferred-schema", nil, newFn())
		schema, ok := configSchemaOf(t, m).(map[string]any)
		if !ok {
			t.Fatalf("customOptions = %v, want inferred schema map", configSchemaOf(t, m))
		}
		props, ok := schema["properties"].(map[string]any)
		if !ok {
			t.Fatalf("schema has no properties: %v", schema)
		}
		if _, ok := props["temperature"]; !ok {
			t.Errorf("inferred schema missing temperature property: %v", props)
		}
	})

	t.Run("explicit ConfigSchema wins", func(t *testing.T) {
		override := map[string]any{"type": "object", "properties": map[string]any{"custom": map[string]any{"type": "string"}}}
		m := NewModel("test/override-schema", &ModelOptions{ConfigSchema: override}, newFn())
		schema, ok := configSchemaOf(t, m).(map[string]any)
		if !ok {
			t.Fatalf("customOptions missing")
		}
		props := schema["properties"].(map[string]any)
		if _, ok := props["custom"]; !ok {
			t.Errorf("override schema not used: %v", schema)
		}
	})

	t.Run("any config infers no schema", func(t *testing.T) {
		m := NewModel("test/any-schema", nil, func(ctx context.Context, req *ModelRequest, cfg any, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})
		if s, _ := configSchemaOf(t, m).(map[string]any); len(s) != 0 {
			t.Errorf("customOptions = %v, want no inferred schema for any config", s)
		}
	})
}

// TestAnyConfigPassesThrough pins that a model whose Config is any receives
// any config value, including another provider's struct, unconverted.
func TestAnyConfigPassesThrough(t *testing.T) {
	r := &Genkit{reg: newRegistry()}

	var gotConfig any
	m := defineModel(r, "test/legacy-config", nil, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		gotConfig = req.Config
		return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
	})

	cfg := otherProviderConfig{Temperature: 0.4}
	req := &ModelRequest{
		Messages: []*Message{NewUserTextMessage("hi")},
		Config:   cfg,
	}
	if _, err := m.Generate(context.Background(), req, nil); err != nil {
		t.Fatalf("Generate() unexpected error: %v", err)
	}
	if gotConfig != any(cfg) {
		t.Errorf("req.Config = %#v, want passed through as %#v", gotConfig, cfg)
	}
}

func TestEmbedderTypedConfig(t *testing.T) {
	r := &Genkit{reg: newRegistry()}

	var got testTypedConfig
	var gotReqOptions any
	e := NewEmbedder("test/typed-config-embedder", nil, func(ctx context.Context, req *EmbedRequest, cfg testTypedConfig) (*EmbedResponse, error) {
		got = cfg
		gotReqOptions = req.Options
		return &EmbedResponse{}, nil
	})
	registerAction(r, e)

	req := &EmbedRequest{Options: map[string]any{"maxTokens": 7}}
	if _, err := e.Embed(context.Background(), req); err != nil {
		t.Fatalf("Embed() unexpected error: %v", err)
	}
	if got.MaxTokens != 7 {
		t.Errorf("config = %+v, want MaxTokens 7", got)
	}
	if gotReqOptions != any(got) {
		t.Errorf("req.Options = %#v, want normalized to %#v", gotReqOptions, got)
	}

	req = &EmbedRequest{Options: otherProviderConfig{Temperature: 0.1}}
	if _, err := e.Embed(context.Background(), req); err == nil || !strings.Contains(err.Error(), "invalid config type") {
		t.Fatalf("Embed() error = %v, want invalid config type error", err)
	}
}

// TestConstructorsDoNotMutateOptions pins that a constructor owns its copy of
// the options it is handed. Plugins reuse one options value across a whole
// model table, and point every entry at one shared *ModelSupports, so a
// constructor that wrote back through either would change models it was never
// asked about.
func TestConstructorsDoNotMutateOptions(t *testing.T) {
	t.Run("model", func(t *testing.T) {
		supports := &ModelSupports{Multiturn: true, Output: []string{"text"}}
		opts := &ModelOptions{Supports: supports}
		NewModel("first", opts, func(context.Context, *ModelRequest, any, ModelStreamCallback) (*ModelResponse, error) {
			return nil, nil
		})
		if opts.Label != "" {
			t.Errorf("constructor wrote Label %q back into the caller's options", opts.Label)
		}
		if opts.Supports != supports {
			t.Error("constructor replaced the caller's Supports pointer")
		}
	})

	t.Run("embedder", func(t *testing.T) {
		opts := &EmbedderOptions{}
		NewEmbedder("first", opts, func(context.Context, *EmbedRequest, any) (*EmbedResponse, error) {
			return nil, nil
		})
		if opts.Label != "" || opts.Supports != nil {
			t.Errorf("constructor mutated the caller's options: %+v", opts)
		}
	})

	t.Run("background model", func(t *testing.T) {
		opts := &BackgroundModelOptions{}
		NewBackgroundModel("first", opts,
			func(context.Context, *ModelRequest, any) (*ModelOperation, error) { return nil, nil },
			func(context.Context, *ModelOperation) (*ModelOperation, error) { return nil, nil })
		if opts.Label != "" || opts.Supports != nil {
			t.Errorf("constructor mutated the caller's options: %+v", opts)
		}
	})

	// The capability struct a table shares must not be reachable through the
	// action either: two models built from one *ModelSupports get their own.
	t.Run("shared supports is copied", func(t *testing.T) {
		shared := &ModelSupports{Tools: true, Output: []string{"text"}}
		first := NewModel("first", &ModelOptions{Supports: shared}, nilModelFn)
		second := NewModel("second", &ModelOptions{Supports: shared}, nilModelFn)

		firstSupports := first.Desc().Metadata["model"].(map[string]any)["supports"].(map[string]any)
		secondSupports := second.Desc().Metadata["model"].(map[string]any)["supports"].(map[string]any)
		if firstSupports["tools"] != true || secondSupports["tools"] != true {
			t.Fatal("shared capabilities did not reach both models")
		}
		shared.Tools = false
		if firstSupports["tools"] != true {
			t.Error("changing the shared struct reached a model built earlier")
		}
	})
}

// TestConstructorsDefaultLabelToName pins that every primitive labels an
// unlabelled action with its name, whether or not options were supplied. The
// dev UI lists actions by label, so a blank one is a blank row.
func TestConstructorsDefaultLabelToName(t *testing.T) {
	label := func(desc map[string]any, key string) any {
		return desc[key].(map[string]any)["label"]
	}
	for _, tt := range []struct {
		name  string
		build func(string) map[string]any
		key   string
	}{
		{"model", func(n string) map[string]any {
			return NewModel(n, &ModelOptions{Versions: []string{"v1"}}, nilModelFn).Desc().Metadata
		}, "model"},
		{"embedder", func(n string) map[string]any {
			return NewEmbedder(n, &EmbedderOptions{Dimensions: 3}, func(context.Context, *EmbedRequest, any) (*EmbedResponse, error) {
				return nil, nil
			}).Desc().Metadata
		}, "info"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := label(tt.build("acme/thing"), tt.key); got != "acme/thing" {
				t.Errorf("label = %v, want the action name; a non-nil options value must not lose the default", got)
			}
		})
	}
}

func nilModelFn(context.Context, *ModelRequest, any, ModelStreamCallback) (*ModelResponse, error) {
	return nil, nil
}

// TestOverlayCoversEveryField is the guard that keeps the hand-written Overlay
// methods honest. A field added to either options struct and forgotten in
// Overlay would silently drop a caller's value; here it fails the build's tests
// instead, naming the field.
//
// It also holds both structs to the invariant Overlay is built on: every field
// must distinguish its zero value from a meaningful one, so a bool field (whose
// false is both "unset" and "off") is rejected outright rather than merged
// wrongly.
func TestOverlayCoversEveryField(t *testing.T) {
	t.Run("ModelOptions", func(t *testing.T) {
		checkOverlay(t, func(base, override ModelOptions) ModelOptions { return base.Overlay(override) })
	})
	t.Run("EmbedderOptions", func(t *testing.T) {
		checkOverlay(t, func(base, override EmbedderOptions) EmbedderOptions { return base.Overlay(override) })
	})
}

// checkOverlay exercises overlay once per field of T: the override's value must
// win when set, and the base's must survive when the override leaves it zero.
func checkOverlay[T any](t *testing.T, overlay func(base, override T) T) {
	t.Helper()
	typ := reflect.TypeFor[T]()
	for i := range typ.NumField() {
		field := typ.Field(i)
		if !field.IsExported() {
			continue
		}
		if field.Type.Kind() == reflect.Bool {
			t.Errorf("%s.%s is a bool, whose zero value cannot mean 'not specified'; Overlay cannot merge it",
				typ.Name(), field.Name)
			continue
		}
		baseVal, err := nonZeroValue(field.Type, 1)
		if err != nil {
			t.Errorf("%s.%s: %v", typ.Name(), field.Name, err)
			continue
		}
		overrideVal, _ := nonZeroValue(field.Type, 2)

		var base, override T
		reflect.ValueOf(&base).Elem().Field(i).Set(baseVal)
		reflect.ValueOf(&override).Elem().Field(i).Set(overrideVal)

		if got := reflect.ValueOf(overlay(base, override)).Field(i); !reflect.DeepEqual(got.Interface(), overrideVal.Interface()) {
			t.Errorf("%s.%s: Overlay kept %v, want the override's %v; the field is missing from Overlay",
				typ.Name(), field.Name, got.Interface(), overrideVal.Interface())
		}
		var zero T
		if got := reflect.ValueOf(overlay(base, zero)).Field(i); !reflect.DeepEqual(got.Interface(), baseVal.Interface()) {
			t.Errorf("%s.%s: an unset override replaced the base's %v with %v",
				typ.Name(), field.Name, baseVal.Interface(), got.Interface())
		}
	}
}

// nonZeroValue builds a distinguishable non-zero value of type t. seed makes
// two calls for the same type differ, so a field Overlay ignores shows up as
// the base's value surviving where the override's was expected.
func nonZeroValue(t reflect.Type, seed int) (reflect.Value, error) {
	v := reflect.New(t).Elem()
	switch t.Kind() {
	case reflect.String:
		v.SetString(fmt.Sprintf("value-%d", seed))
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		v.SetInt(int64(seed))
	case reflect.Float32, reflect.Float64:
		v.SetFloat(float64(seed))
	case reflect.Pointer:
		v.Set(reflect.New(t.Elem()))
	case reflect.Slice:
		elem, err := nonZeroValue(t.Elem(), seed)
		if err != nil {
			return v, err
		}
		v.Set(reflect.Append(v, elem))
	case reflect.Map:
		key, err := nonZeroValue(t.Key(), seed)
		if err != nil {
			return v, err
		}
		v.Set(reflect.MakeMap(t))
		v.SetMapIndex(key, reflect.ValueOf(any(seed)))
	default:
		return v, fmt.Errorf("no non-zero value for kind %s; teach nonZeroValue about it", t.Kind())
	}
	return v, nil
}

// TestCloneSupportsDetachesEveryField is the same guard for the clone helpers:
// a slice or map field added to a supports struct and not cloned would leave
// two models built from one shared value aliasing each other's memory.
func TestCloneSupportsDetachesEveryField(t *testing.T) {
	t.Run("ModelSupports", func(t *testing.T) {
		checkCloneDetaches(t, cloneModelSupports)
	})
	t.Run("EmbedderSupports", func(t *testing.T) {
		checkCloneDetaches(t, cloneEmbedderSupports)
	})
}

// checkCloneDetaches fills every field of T with a non-zero value, clones, and
// checks the clone is equal but shares no reference-typed field with the
// original.
func checkCloneDetaches[T any](t *testing.T, clone func(*T) *T) {
	t.Helper()
	typ := reflect.TypeFor[T]()
	orig := reflect.New(typ)
	for i := range typ.NumField() {
		field := typ.Field(i)
		if !field.IsExported() || field.Type.Kind() == reflect.Bool {
			continue
		}
		val, err := nonZeroValue(field.Type, 1)
		if err != nil {
			t.Fatalf("%s.%s: %v", typ.Name(), field.Name, err)
		}
		orig.Elem().Field(i).Set(val)
	}
	got := reflect.ValueOf(clone(orig.Interface().(*T))).Elem()
	for i := range typ.NumField() {
		field := typ.Field(i)
		want := orig.Elem().Field(i)
		if !reflect.DeepEqual(got.Field(i).Interface(), want.Interface()) {
			t.Errorf("%s.%s: clone changed the value: got %v, want %v",
				typ.Name(), field.Name, got.Field(i).Interface(), want.Interface())
		}
		switch field.Type.Kind() {
		case reflect.Slice, reflect.Map, reflect.Pointer:
			if got.Field(i).Pointer() == want.Pointer() {
				t.Errorf("%s.%s: clone aliases the original's %s; the field is missing from the clone helper",
					typ.Name(), field.Name, field.Type.Kind())
			}
		}
	}
}
