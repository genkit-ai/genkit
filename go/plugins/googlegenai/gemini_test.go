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

package googlegenai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/core/status"
	"github.com/firebase/genkit/go/internal/base"
	"google.golang.org/genai"
)

// toGeminiRequestFromRaw runs the two steps a real request goes through: the
// framework deserializes the type-erased config into the model's config type,
// then the plugin folds the request into it. The tests below set
// [ai.ModelRequest.Config] the way callers do, so going through both keeps
// them honest about what the model function actually receives.
func toGeminiRequestFromRaw(input *ai.ModelRequest, cache *genai.CachedContent, modelName ...string) (*genai.GenerateContentConfig, error) {
	config, err := base.ConvertToExact[genai.GenerateContentConfig](input.Config)
	if err != nil {
		return nil, err
	}
	return toGeminiRequest(input, &config, cache, modelName...)
}

func TestConvertRequest(t *testing.T) {
	text := "hello"
	tool := &ai.ToolDefinition{
		Description: "this is a dummy tool",
		Name:        "myTool",
		InputSchema: map[string]any{
			"additionalProperties": bool(false),
			"properties":           map[string]any{"Test": map[string]any{"type": string("string")}},
			"required":             []any{string("Test")},
			"type":                 string("object"),
		},
		OutputSchema: map[string]any{"type": string("string")},
	}

	req := &ai.ModelRequest{
		Config: genai.GenerateContentConfig{
			MaxOutputTokens: 10,
			StopSequences:   []string{"stop"},
			Temperature:     genai.Ptr[float32](0.4),
			TopK:            genai.Ptr[float32](0.1),
			TopP:            genai.Ptr[float32](1.0),
			Tools: []*genai.Tool{
				{GoogleSearch: &genai.GoogleSearch{}},
			},
			ThinkingConfig: &genai.ThinkingConfig{
				IncludeThoughts: false,
				ThinkingBudget:  genai.Ptr[int32](0),
			},
		},
		Tools:      []*ai.ToolDefinition{tool},
		ToolChoice: ai.ToolChoiceAuto,
		Output: &ai.ModelOutputConfig{
			Constrained: true,
			Format:      "json",
			Schema: map[string]any{
				"type": string("object"),
				"properties": map[string]any{
					"string": map[string]any{
						"type": string("string"),
					},
					"boolean": map[string]any{
						"type": string("boolean"),
					},
					"float": map[string]any{
						"type": string("float64"),
					},
					"number": map[string]any{
						"type": string("number"),
					},
					"array": map[string]any{
						"type": string("array"),
					},
					"object": map[string]any{
						"type": string("object"),
					},
					"domain": map[string]any{
						"anyOf": []map[string]any{
							{
								"type": string("string"),
							},
							{
								"type": string("null"),
							},
						},
						"default": "null",
						"title":   string("Domain"),
					},
				},
			},
		},
		Messages: []*ai.Message{
			{
				Role: ai.RoleUser,
				Content: []*ai.Part{
					{Text: text},
				},
			},
			{
				Role: ai.RoleSystem,
				Content: []*ai.Part{
					{Text: text},
				},
			},
			{
				Role: ai.RoleUser,
				Content: []*ai.Part{
					{Text: text},
				},
			},
			{
				Role: ai.RoleSystem,
				Content: []*ai.Part{
					{Text: text},
				},
			},
		},
	}
	t.Run("convert request", func(t *testing.T) {
		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatal(err)
		}
		if gcc.SystemInstruction == nil {
			t.Error("expecting system instructions to be populated")
		}
		if len(gcc.SystemInstruction.Parts) != 2 {
			t.Errorf("got: %d, want: 2", len(gcc.SystemInstruction.Parts))
		}
		if gcc.SystemInstruction.Role != string(ai.RoleSystem) {
			t.Errorf(" system instruction role: got: %q, want: %q", gcc.SystemInstruction.Role, string(ai.RoleSystem))
		}
		// this is explicitly set to 1 in source
		if gcc.CandidateCount == 0 {
			t.Error("candidate count: got: 0, want: 1")
		}
		ogCfg, ok := req.Config.(genai.GenerateContentConfig)
		if !ok {
			t.Fatalf("request config should have been of type: genai.GenerateContentConfig, got: %T", req.Config)
		}
		if gcc.MaxOutputTokens == 0 {
			t.Errorf("max output tokens: got: 0, want %d", ogCfg.MaxOutputTokens)
		}
		if len(gcc.StopSequences) == 0 {
			t.Errorf("stop sequences: got: 0, want: %d", len(ogCfg.StopSequences))
		}
		if gcc.Temperature == nil {
			t.Errorf("temperature: got: nil, want %f", *ogCfg.Temperature)
		}
		if gcc.TopP == nil {
			t.Errorf("topP: got: nil, want %f", *ogCfg.TopP)
		}
		if gcc.TopK == nil {
			t.Errorf("topK: got: nil, want %d", ogCfg.TopK)
		}
		// Constrained JSON output is now compatible with tools: the request sets
		// Output.Format "json" and Constrained, so we expect both the JSON MIME
		// type and the response schema to be populated even though tools are present.
		if gcc.ResponseMIMEType != "application/json" {
			t.Errorf("ResponseMIMEType: got %q, want %q", gcc.ResponseMIMEType, "application/json")
		}
		if gcc.ResponseSchema == nil {
			t.Error("ResponseSchema should be set for constrained JSON output, even when tools are present")
		}
		if gcc.ThinkingConfig == nil {
			t.Errorf("ThinkingConfig should not be empty")
		}
		// With the merge fix, we should have 2 tools:
		// - GoogleSearch from config.Tools (preserved)
		// - FunctionDeclarations from input.Tools (merged)
		if len(gcc.Tools) != 2 {
			t.Errorf("tools should have been: 2, got: %d", len(gcc.Tools))
		}
		// Verify GoogleSearch was preserved
		hasGoogleSearch := false
		hasFunctionDecl := false
		for _, tool := range gcc.Tools {
			if tool.GoogleSearch != nil {
				hasGoogleSearch = true
			}
			if tool.FunctionDeclarations != nil {
				hasFunctionDecl = true
			}
		}
		if !hasGoogleSearch {
			t.Error("GoogleSearch tool was dropped during merge")
		}
		if !hasFunctionDecl {
			t.Error("FunctionDeclarations were not added")
		}
	})
	t.Run("use valid tools outside genkit", func(t *testing.T) {
		badCfg := genai.GenerateContentConfig{
			Temperature: genai.Ptr[float32](1.0),
			Tools: []*genai.Tool{
				{
					CodeExecution: &genai.ToolCodeExecution{},
					GoogleSearch:  &genai.GoogleSearch{},
				},
			},
		}
		req := ai.ModelRequest{
			Config: badCfg,
		}
		_, err := toGeminiRequestFromRaw(&req, nil)
		if err != nil {
			t.Fatalf("expected nil, got: %v", err)
		}
	})
	t.Run("forbidden primitives outside genkit", func(t *testing.T) {
		type testCase struct {
			name string
			cfg  genai.GenerateContentConfig
			err  error
		}
		tests := []testCase{
			{
				name: "use system instruction outside genkit",
				cfg: genai.GenerateContentConfig{
					Temperature:       genai.Ptr[float32](1.0),
					SystemInstruction: &genai.Content{Parts: []*genai.Part{{Text: "talk like a pirate"}}},
				},
				err: errors.New("system instruction should be set using Genkit features"),
			},
			{
				name: "use custom function tools outside genkit",
				cfg: genai.GenerateContentConfig{
					Tools: []*genai.Tool{
						{
							FunctionDeclarations: []*genai.FunctionDeclaration{
								{Name: "myCustomTool", Description: "x"},
							},
						},
					},
				},
				err: errors.New("custom function tools should be set using Genkit features"),
			},
			{
				name: "use cache outside genkit",
				cfg: genai.GenerateContentConfig{
					CachedContent: "some cache uuid",
				},
				err: errors.New("cache contents should be set using Genkit features"),
			},
			{
				name: "use response schema outside genkit",
				cfg: genai.GenerateContentConfig{
					ResponseSchema: &genai.Schema{
						Description: "some schema",
					},
				},
				err: errors.New("response schema should be set using Genkit features"),
			},
			{
				name: "use response MIME type outside genkit",
				cfg: genai.GenerateContentConfig{
					ResponseMIMEType: "image/png",
				},
				err: errors.New("response schema should be set using Genkit features"),
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				req := ai.ModelRequest{
					Config: tc.cfg,
				}
				_, err := toGeminiRequestFromRaw(&req, nil)
				if err == nil {
					t.Fatalf("expected an error: '%v' but got nil", tc.err)
				}
			})
		}
	})
	t.Run("invalid config map", func(t *testing.T) {
		req := ai.ModelRequest{
			Config: map[string]any{
				"temperature": "not a number", // This should fail map->struct conversion
			},
		}
		_, err := toGeminiRequestFromRaw(&req, nil)
		if err == nil {
			t.Fatal("expected error for invalid config map")
		}
	})
	t.Run("convert request for TTS model", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					VoiceConfig: &genai.VoiceConfig{
						PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{
							VoiceName: "Algenib",
						},
					},
				},
			},
			Messages: []*ai.Message{
				ai.NewUserMessage(ai.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil, "googleai/gemini-3.1-flash-tts-preview")
		if err != nil {
			t.Fatal(err)
		}
		if gcc.CandidateCount != 0 {
			t.Errorf("CandidateCount = %d, want 0 for TTS models", gcc.CandidateCount)
		}
		if got := gcc.ResponseModalities; len(got) != 1 || got[0] != "AUDIO" {
			t.Errorf("ResponseModalities = %v, want [AUDIO]", got)
		}
		if gcc.SpeechConfig == nil {
			t.Fatal("SpeechConfig = nil, want configured voice")
		}
		if got := gcc.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName; got != "Algenib" {
			t.Errorf("VoiceName = %q, want the caller-provided %q", got, "Algenib")
		}
	})
	t.Run("convert request for TTS model defaults voice when unset", func(t *testing.T) {
		// TTS generateContent requires a speechConfig with a voice; without a
		// default a bare prompt (e.g. from the dev UI) would be rejected by the
		// API with INVALID_ARGUMENT.
		req := &ai.ModelRequest{
			Messages: []*ai.Message{
				ai.NewUserMessage(ai.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil, "googleai/gemini-3.1-flash-tts-preview")
		if err != nil {
			t.Fatal(err)
		}
		if gcc.SpeechConfig == nil ||
			gcc.SpeechConfig.VoiceConfig == nil ||
			gcc.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig == nil {
			t.Fatal("SpeechConfig voice not populated, want a default voice")
		}
		if got := gcc.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName; got != defaultTTSVoice {
			t.Errorf("VoiceName = %q, want default %q", got, defaultTTSVoice)
		}
	})
	t.Run("convert request for TTS model defaults voice when speech config has no voice", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					LanguageCode: "en-US",
				},
			},
			Messages: []*ai.Message{
				ai.NewUserMessage(ai.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil, "googleai/gemini-3.1-flash-tts-preview")
		if err != nil {
			t.Fatal(err)
		}
		if got := gcc.SpeechConfig.LanguageCode; got != "en-US" {
			t.Errorf("LanguageCode = %q, want caller-provided %q", got, "en-US")
		}
		if gcc.SpeechConfig.VoiceConfig == nil ||
			gcc.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig == nil {
			t.Fatal("SpeechConfig voice not populated, want a default voice")
		}
		if got := gcc.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName; got != defaultTTSVoice {
			t.Errorf("VoiceName = %q, want default %q", got, defaultTTSVoice)
		}
	})
	t.Run("convert request for TTS model defaults voice when voice config has no voice", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					VoiceConfig: &genai.VoiceConfig{},
				},
			},
			Messages: []*ai.Message{
				ai.NewUserMessage(ai.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil, "googleai/gemini-3.1-flash-tts-preview")
		if err != nil {
			t.Fatal(err)
		}
		if gcc.SpeechConfig.VoiceConfig == nil ||
			gcc.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig == nil {
			t.Fatal("SpeechConfig voice not populated, want a default voice")
		}
		if got := gcc.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName; got != defaultTTSVoice {
			t.Errorf("VoiceName = %q, want default %q", got, defaultTTSVoice)
		}
	})
	t.Run("convert request for TTS model preserves multi-speaker speech config", func(t *testing.T) {
		msvc := &genai.MultiSpeakerVoiceConfig{
			SpeakerVoiceConfigs: []*genai.SpeakerVoiceConfig{
				{
					Speaker: "Alice",
					VoiceConfig: &genai.VoiceConfig{
						PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: "Kore"},
					},
				},
				{
					Speaker: "Bob",
					VoiceConfig: &genai.VoiceConfig{
						PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: "Puck"},
					},
				},
			},
		}
		req := &ai.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					MultiSpeakerVoiceConfig: msvc,
				},
			},
			Messages: []*ai.Message{
				ai.NewUserMessage(ai.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil, "googleai/gemini-3.1-flash-tts-preview")
		if err != nil {
			t.Fatal(err)
		}
		if gcc.SpeechConfig.MultiSpeakerVoiceConfig != msvc {
			t.Errorf("MultiSpeakerVoiceConfig = %v, want caller-provided %v", gcc.SpeechConfig.MultiSpeakerVoiceConfig, msvc)
		}
		if gcc.SpeechConfig.VoiceConfig != nil {
			t.Errorf("VoiceConfig = %v, want nil", gcc.SpeechConfig.VoiceConfig)
		}
	})
	t.Run("convert request leaves non-TTS speech config untouched", func(t *testing.T) {
		// Non-TTS models must not get a synthesized speechConfig.
		req := &ai.ModelRequest{
			Messages: []*ai.Message{
				ai.NewUserMessage(ai.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil, "googleai/gemini-2.5-flash")
		if err != nil {
			t.Fatal(err)
		}
		if gcc.SpeechConfig != nil {
			t.Errorf("SpeechConfig = %v, want nil for non-TTS models", gcc.SpeechConfig)
		}
	})
	t.Run("convert tools with valid tool", func(t *testing.T) {
		tools := []*ai.ToolDefinition{tool}
		gt, err := toGeminiTools(tools)
		if err != nil {
			t.Fatalf("expected tool convertion but got error: %v", err)
		}
		for _, tt := range gt {
			for _, fd := range tt.FunctionDeclarations {
				if fd.Description == "" {
					t.Error("expecting tool description, got empty")
				}
				if fd.Name == "" {
					t.Error("expecting tool name, got empty")
				}
				if fd.Parameters == nil {
					t.Error("expecting parameters, got empty")
				}
			}
		}
	})
	t.Run("convert tools with empty tools", func(t *testing.T) {
		tools := []*ai.ToolDefinition{}
		gt, err := toGeminiTools(tools)
		if err != nil {
			t.Fatal("should not expect errors")
		}
		if gt != nil {
			t.Fatalf("should expect an empty tool list, got %#v", gt)
		}
	})
	t.Run("convert tools with invalid name", func(t *testing.T) {
		tools := []*ai.ToolDefinition{{
			Description:  tool.Description,
			InputSchema:  tool.InputSchema,
			OutputSchema: tool.OutputSchema,
			Name:         "something/myTool", // '/' is not a valid character for a Gemini tool name
		}}
		_, err := toGeminiTools(tools)
		if err == nil {
			t.Fatalf("expected error, got nil")
		}
	})
}

// TestToolMerging tests that ai.WithTools() merges with existing Gemini-specific tools
// instead of replacing them. This enables using Genkit tools alongside FileSearch,
// GoogleSearch, and CodeExecution.
func TestToolMerging(t *testing.T) {
	genkitTool := &ai.ToolDefinition{
		Name:        "my_function",
		Description: "A test function for tool merging",
		InputSchema: map[string]any{"type": "object"},
	}

	t.Run("preserves Retrieval when adding Genkit tools", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{
						Retrieval: &genai.Retrieval{
							VertexAISearch: &genai.VertexAISearch{
								Datastore: "test-datastore",
							},
						},
					},
				},
			},
			Tools: []*ai.ToolDefinition{genkitTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatalf("toGeminiRequest failed: %v", err)
		}

		hasRetrieval := false
		hasFunctionDecl := false

		for _, tool := range gcc.Tools {
			if tool.Retrieval != nil {
				hasRetrieval = true
				// Verify Retrieval content was preserved
				if tool.Retrieval.VertexAISearch == nil ||
					tool.Retrieval.VertexAISearch.Datastore != "test-datastore" {
					t.Error("Retrieval datastore was modified")
				}
			}
			if tool.FunctionDeclarations != nil {
				hasFunctionDecl = true
			}
		}

		if !hasRetrieval {
			t.Error("Retrieval tool was dropped during merge")
		}
		if !hasFunctionDecl {
			t.Error("Function declarations were not added")
		}
	})

	t.Run("preserves GoogleSearch when adding Genkit tools", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{GoogleSearch: &genai.GoogleSearch{}},
				},
			},
			Tools: []*ai.ToolDefinition{genkitTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatalf("toGeminiRequest failed: %v", err)
		}

		hasGoogleSearch := false
		for _, tool := range gcc.Tools {
			if tool.GoogleSearch != nil {
				hasGoogleSearch = true
				break
			}
		}

		if !hasGoogleSearch {
			t.Error("GoogleSearch tool was dropped during merge")
		}
	})

	t.Run("preserves CodeExecution when adding Genkit tools", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{CodeExecution: &genai.ToolCodeExecution{}},
				},
			},
			Tools: []*ai.ToolDefinition{genkitTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatalf("toGeminiRequest failed: %v", err)
		}

		hasCodeExec := false
		for _, tool := range gcc.Tools {
			if tool.CodeExecution != nil {
				hasCodeExec = true
				break
			}
		}

		if !hasCodeExec {
			t.Error("CodeExecution tool was dropped during merge")
		}
	})

	t.Run("preserves multiple Gemini tools when adding Genkit tools", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{
						Retrieval: &genai.Retrieval{
							VertexAISearch: &genai.VertexAISearch{
								Datastore: "test-datastore",
							},
						},
					},
					{GoogleSearch: &genai.GoogleSearch{}},
					{CodeExecution: &genai.ToolCodeExecution{}},
				},
			},
			Tools: []*ai.ToolDefinition{genkitTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatalf("toGeminiRequest failed: %v", err)
		}

		hasRetrieval := false
		hasGoogleSearch := false
		hasCodeExec := false
		hasFunctionDecl := false

		for _, tool := range gcc.Tools {
			if tool.Retrieval != nil {
				hasRetrieval = true
			}
			if tool.GoogleSearch != nil {
				hasGoogleSearch = true
			}
			if tool.CodeExecution != nil {
				hasCodeExec = true
			}
			if tool.FunctionDeclarations != nil {
				hasFunctionDecl = true
			}
		}

		if !hasRetrieval {
			t.Error("Retrieval tool was dropped during merge")
		}
		if !hasGoogleSearch {
			t.Error("GoogleSearch tool was dropped during merge")
		}
		if !hasCodeExec {
			t.Error("CodeExecution tool was dropped during merge")
		}
		if !hasFunctionDecl {
			t.Error("Function declarations were not added")
		}
	})

	t.Run("works when no existing tools in config", func(t *testing.T) {
		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
			},
			Tools: []*ai.ToolDefinition{genkitTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatalf("toGeminiRequest failed: %v", err)
		}

		if len(gcc.Tools) != 1 {
			t.Errorf("expected 1 tool, got %d", len(gcc.Tools))
		}

		hasFunctionDecl := false
		for _, tool := range gcc.Tools {
			if tool.FunctionDeclarations != nil {
				hasFunctionDecl = true
			}
		}

		if !hasFunctionDecl {
			t.Error("Function declarations were not added")
		}
	})

	t.Run("merges multiple Genkit tools correctly", func(t *testing.T) {
		anotherTool := &ai.ToolDefinition{
			Name:        "another_function",
			Description: "Another test function",
			InputSchema: map[string]any{"type": "object"},
		}

		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{
						Retrieval: &genai.Retrieval{
							VertexAISearch: &genai.VertexAISearch{
								Datastore: "test-datastore",
							},
						},
					},
				},
			},
			Tools: []*ai.ToolDefinition{genkitTool, anotherTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatalf("toGeminiRequest failed: %v", err)
		}

		hasRetrieval := false
		funcDeclCount := 0

		for _, tool := range gcc.Tools {
			if tool.Retrieval != nil {
				hasRetrieval = true
			}
			if tool.FunctionDeclarations != nil {
				funcDeclCount += len(tool.FunctionDeclarations)
			}
		}

		if !hasRetrieval {
			t.Error("Retrieval tool was dropped during merge")
		}
		if funcDeclCount != 2 {
			t.Errorf("expected 2 function declarations, got %d", funcDeclCount)
		}
	})

	t.Run("rejects FunctionDeclarations in config tools", func(t *testing.T) {
		// Custom function tools must go through ai.WithTools() so they are
		// registered with the Genkit tool registry. Passing them via config
		// would skip registration and the model would call something with no
		// handler attached.
		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{
						FunctionDeclarations: []*genai.FunctionDeclaration{
							{Name: "config_function", Description: "A function from config"},
						},
						GoogleSearch: &genai.GoogleSearch{},
					},
				},
			},
			Tools: []*ai.ToolDefinition{genkitTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		if _, err := toGeminiRequestFromRaw(req, nil); err == nil {
			t.Fatal("expected error rejecting FunctionDeclarations in config tools, got nil")
		}
	})

	t.Run("preserves user ToolConfig when no ToolChoice is set", func(t *testing.T) {
		// Regression: passing ai.WithTools() without ai.WithToolChoice() used
		// to clobber gcc.ToolConfig to nil, dropping any RetrievalConfig or
		// IncludeServerSideToolInvocations the user supplied.
		userToolConfig := &genai.ToolConfig{
			RetrievalConfig: &genai.RetrievalConfig{
				LanguageCode: "en-US",
			},
			IncludeServerSideToolInvocations: genai.Ptr(true),
		}
		req := &ai.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				ToolConfig:  userToolConfig,
			},
			Tools: []*ai.ToolDefinition{genkitTool},
			Messages: []*ai.Message{
				{Role: ai.RoleUser, Content: []*ai.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatalf("toGeminiRequest failed: %v", err)
		}
		if gcc.ToolConfig == nil {
			t.Fatal("ToolConfig was dropped; expected user-supplied fields to be preserved")
		}
		if gcc.ToolConfig.RetrievalConfig == nil || gcc.ToolConfig.RetrievalConfig.LanguageCode != "en-US" {
			t.Errorf("RetrievalConfig not preserved: %#v", gcc.ToolConfig.RetrievalConfig)
		}
		if gcc.ToolConfig.IncludeServerSideToolInvocations == nil || !*gcc.ToolConfig.IncludeServerSideToolInvocations {
			t.Errorf("IncludeServerSideToolInvocations not preserved: %#v", gcc.ToolConfig.IncludeServerSideToolInvocations)
		}
	})
}

func TestValidToolName(t *testing.T) {
	testCases := []struct {
		name     string
		input    string
		expected bool
	}{
		{
			name:     "Valid single letter",
			input:    "a",
			expected: true,
		},
		{
			name:     "Valid single underscore",
			input:    "_",
			expected: true,
		},
		{
			name:     "Valid alphanumeric with underscore",
			input:    "my_tool",
			expected: true,
		},
		{
			name:     "Valid alphanumeric with dot and hyphen",
			input:    "user.name-id",
			expected: true,
		},
		{
			name:     "Valid max length",
			input:    "a" + genToolName(63, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"),
			expected: true,
		},
		{
			name:     "Invalid starts with digit",
			input:    "1tool",
			expected: false,
		},
		{
			name:     "Invalid starts with hyphen",
			input:    "-tool",
			expected: false,
		},
		{
			name:     "Invalid starts with dot",
			input:    ".tool",
			expected: false,
		},
		{
			name:     "Invalid contains space",
			input:    "my tool",
			expected: false,
		},
		{
			name:     "Invalid contains special character",
			input:    "my$tool",
			expected: false,
		},
		{
			name:     "Invalid empty string",
			input:    "",
			expected: false,
		},
		{
			name:     "Invalid too long",
			input:    "a" + genToolName(64, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"),
			expected: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := validToolName(tc.input)
			if got != tc.expected {
				t.Errorf("Test %q failed: expected: %v, got: %v", tc.name, tc.expected, got)
			}
		})
	}
}

func TestToGeminiParts_MultipartToolResponse(t *testing.T) {
	t.Run("ValidPartType", func(t *testing.T) {
		// Create a tool response with both output and additional content (media)
		toolResp := &ai.ToolResponse{
			Name:   "generateImage",
			Output: map[string]any{"status": "success"},
			Content: []*ai.Part{
				ai.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="),
			},
		}

		// create a mock ToolResponsePart, setting "multipart" to true is required
		part := ai.NewToolResponsePart(toolResp)
		part.Metadata = map[string]any{"multipart": true}

		geminiParts, err := toGeminiParts([]*ai.Part{part})
		if err != nil {
			t.Fatalf("toGeminiParts failed: %v", err)
		}

		// Expecting 1 part which contains the function response with internal parts
		if len(geminiParts) != 1 {
			t.Fatalf("expected 1 Gemini part, got %d", len(geminiParts))
		}

		if geminiParts[0].FunctionResponse == nil {
			t.Error("expected first part to be FunctionResponse")
		}
		if geminiParts[0].FunctionResponse.Name != "generateImage" {
			t.Errorf("expected function name 'generateImage', got %q", geminiParts[0].FunctionResponse.Name)
		}
	})

	t.Run("UnsupportedPartType", func(t *testing.T) {
		// Create a tool response with text content (unsupported for multipart)
		toolResp := &ai.ToolResponse{
			Name:   "generateText",
			Output: map[string]any{"status": "success"},
			Content: []*ai.Part{
				ai.NewTextPart("Generated text"),
			},
		}

		part := ai.NewToolResponsePart(toolResp)
		part.Metadata = map[string]any{"multipart": true}

		_, err := toGeminiParts([]*ai.Part{part})
		if err == nil {
			t.Fatal("expected error for unsupported text part in multipart response, got nil")
		}
	})
}

func TestToGeminiParts_SimpleToolResponse(t *testing.T) {
	// Create a simple tool response (no content)
	toolResp := &ai.ToolResponse{
		Name:   "search",
		Output: map[string]any{"result": "foo"},
	}

	part := ai.NewToolResponsePart(toolResp)

	geminiParts, err := toGeminiParts([]*ai.Part{part})
	if err != nil {
		t.Fatalf("toGeminiParts failed: %v", err)
	}

	if len(geminiParts) != 1 {
		t.Fatalf("expected 1 Gemini part, got %d", len(geminiParts))
	}

	if geminiParts[0].FunctionResponse == nil {
		t.Error("expected part to be FunctionResponse")
	}
}

// genToolName generates a string of a specified length using only
// the valid characters for a Gemini Tool name
func genToolName(length int, chars string) string {
	r := make([]byte, length)

	for i := range length {
		r[i] = chars[i%len(chars)]
	}
	return string(r)
}

// Code execution answers come back as custom parts, and the next turn sends
// them back in its history.
func TestToGeminiPartCodeExecution(t *testing.T) {
	sig := []byte("sig")
	code := newExecutableCodePart("PYTHON", "print(1)")
	code.Metadata = map[string]any{"signature": sig}
	gp, err := toGeminiPart(code)
	if err != nil {
		t.Fatalf("toGeminiPart(executableCode) error = %v", err)
	}
	if gp.ExecutableCode == nil || gp.ExecutableCode.Code != "print(1)" || gp.ExecutableCode.Language != genai.LanguagePython {
		t.Errorf("ExecutableCode = %+v, want the code and its language", gp.ExecutableCode)
	}
	if string(gp.ThoughtSignature) != "sig" {
		t.Errorf("ThoughtSignature = %q, want %q", gp.ThoughtSignature, "sig")
	}

	gp, err = toGeminiPart(newCodeExecutionResultPart("OUTCOME_OK", "1\n"))
	if err != nil {
		t.Fatalf("toGeminiPart(codeExecutionResult) error = %v", err)
	}
	if gp.CodeExecutionResult == nil || gp.CodeExecutionResult.Outcome != genai.OutcomeOK || gp.CodeExecutionResult.Output != "1\n" {
		t.Errorf("CodeExecutionResult = %+v, want the outcome and output", gp.CodeExecutionResult)
	}

	if _, err := toGeminiPart(ai.NewCustomPart(map[string]any{"other": 1})); err == nil {
		t.Error("toGeminiPart(unknown custom part) error = nil, want it rejected")
	}
}

// TestThoughtSignatureRoundTrip tests that thought signatures are properly preserved
// when converting between Genkit and Gemini part formats.
func TestThoughtSignatureRoundTrip(t *testing.T) {
	testSignature := []byte("test-thought-signature-abc123")

	t.Run("text part preserves signature", func(t *testing.T) {
		// Create a Genkit text part with a signature
		genkitPart := ai.NewTextPart("Hello world")
		genkitPart.Metadata = map[string]any{"signature": testSignature}

		// Convert to Gemini part
		geminiPart, err := toGeminiPart(genkitPart)
		if err != nil {
			t.Fatalf("toGeminiPart failed: %v", err)
		}

		// Verify signature was restored
		if geminiPart.ThoughtSignature == nil {
			t.Error("expected ThoughtSignature to be set on Gemini part")
		}
		if string(geminiPart.ThoughtSignature) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", geminiPart.ThoughtSignature, testSignature)
		}
	})

	t.Run("reasoning part preserves signature", func(t *testing.T) {
		// Create a Genkit reasoning part (signature is embedded via NewReasoningPart)
		genkitPart := ai.NewReasoningPart("I'm thinking about this...", testSignature)

		// Convert to Gemini part
		geminiPart, err := toGeminiPart(genkitPart)
		if err != nil {
			t.Fatalf("toGeminiPart failed: %v", err)
		}

		// Verify it's marked as a thought
		if !geminiPart.Thought {
			t.Error("expected Thought to be true on Gemini part")
		}

		// Verify signature was restored
		if geminiPart.ThoughtSignature == nil {
			t.Error("expected ThoughtSignature to be set on Gemini part")
		}
		if string(geminiPart.ThoughtSignature) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", geminiPart.ThoughtSignature, testSignature)
		}
	})

	t.Run("tool request part preserves signature", func(t *testing.T) {
		// Create a Genkit tool request part with a signature
		genkitPart := ai.NewToolRequestPart(&ai.ToolRequest{
			Name:  "myTool",
			Input: map[string]any{"arg": "value"},
		})
		genkitPart.Metadata = map[string]any{"signature": testSignature}

		// Convert to Gemini part
		geminiPart, err := toGeminiPart(genkitPart)
		if err != nil {
			t.Fatalf("toGeminiPart failed: %v", err)
		}

		// Verify it's a function call
		if geminiPart.FunctionCall == nil {
			t.Fatal("expected FunctionCall to be set on Gemini part")
		}

		// Verify signature was restored
		if geminiPart.ThoughtSignature == nil {
			t.Error("expected ThoughtSignature to be set on Gemini part")
		}
		if string(geminiPart.ThoughtSignature) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", geminiPart.ThoughtSignature, testSignature)
		}
	})

	t.Run("tool response part preserves signature", func(t *testing.T) {
		// Create a Genkit tool response part with a signature
		genkitPart := ai.NewToolResponsePart(&ai.ToolResponse{
			Name:   "myTool",
			Output: map[string]any{"result": "success"},
		})
		genkitPart.Metadata = map[string]any{"signature": testSignature}

		// Convert to Gemini part
		geminiPart, err := toGeminiPart(genkitPart)
		if err != nil {
			t.Fatalf("toGeminiPart failed: %v", err)
		}

		// Verify it's a function response
		if geminiPart.FunctionResponse == nil {
			t.Fatal("expected FunctionResponse to be set on Gemini part")
		}

		// Verify signature was restored
		if geminiPart.ThoughtSignature == nil {
			t.Error("expected ThoughtSignature to be set on Gemini part")
		}
		if string(geminiPart.ThoughtSignature) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", geminiPart.ThoughtSignature, testSignature)
		}
	})

	t.Run("multipart tool response preserves signature", func(t *testing.T) {
		// Create a multipart tool response with media content
		genkitPart := ai.NewToolResponsePart(&ai.ToolResponse{
			Name:   "generateImage",
			Output: map[string]any{"status": "success"},
			Content: []*ai.Part{
				ai.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="),
			},
		})
		genkitPart.Metadata = map[string]any{
			"multipart": true,
			"signature": testSignature,
		}

		// Convert to Gemini part
		geminiPart, err := toGeminiPart(genkitPart)
		if err != nil {
			t.Fatalf("toGeminiPart failed: %v", err)
		}

		// Verify it's a function response
		if geminiPart.FunctionResponse == nil {
			t.Fatal("expected FunctionResponse to be set on Gemini part")
		}

		// Verify signature was restored
		if geminiPart.ThoughtSignature == nil {
			t.Error("expected ThoughtSignature to be set on Gemini part")
		}
		if string(geminiPart.ThoughtSignature) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", geminiPart.ThoughtSignature, testSignature)
		}
	})
}

// TestTranslateCandidateThoughtSignature tests that thought signatures from Gemini
// responses are properly extracted and stored in Genkit parts.
func TestTranslateCandidateThoughtSignature(t *testing.T) {
	testSignature := []byte("response-thought-signature-xyz789")

	t.Run("extracts signature from text part", func(t *testing.T) {
		candidate := &genai.Candidate{
			FinishReason: genai.FinishReasonStop,
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						Text:             "Hello world",
						ThoughtSignature: testSignature,
					},
				},
			},
		}

		resp, err := translateCandidate(candidate)
		if err != nil {
			t.Fatalf("translateCandidate failed: %v", err)
		}

		if len(resp.Message.Content) != 1 {
			t.Fatalf("expected 1 part, got %d", len(resp.Message.Content))
		}

		part := resp.Message.Content[0]
		if part.Metadata == nil {
			t.Fatal("expected Metadata to be set")
		}

		sig, ok := part.Metadata["signature"].([]byte)
		if !ok {
			t.Fatal("expected signature in metadata")
		}
		if string(sig) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", sig, testSignature)
		}
	})

	t.Run("extracts signature from thought part", func(t *testing.T) {
		candidate := &genai.Candidate{
			FinishReason: genai.FinishReasonStop,
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						Text:             "Let me think about this...",
						Thought:          true,
						ThoughtSignature: testSignature,
					},
				},
			},
		}

		resp, err := translateCandidate(candidate)
		if err != nil {
			t.Fatalf("translateCandidate failed: %v", err)
		}

		if len(resp.Message.Content) != 1 {
			t.Fatalf("expected 1 part, got %d", len(resp.Message.Content))
		}

		part := resp.Message.Content[0]
		if !part.IsReasoning() {
			t.Error("expected part to be reasoning")
		}
		if part.Metadata == nil {
			t.Fatal("expected Metadata to be set")
		}

		sig, ok := part.Metadata["signature"].([]byte)
		if !ok {
			t.Fatal("expected signature in metadata")
		}
		if string(sig) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", sig, testSignature)
		}
	})

	t.Run("extracts signature from function call part", func(t *testing.T) {
		candidate := &genai.Candidate{
			FinishReason: genai.FinishReasonStop,
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						FunctionCall: &genai.FunctionCall{
							Name: "myTool",
							Args: map[string]any{"arg": "value"},
						},
						ThoughtSignature: testSignature,
					},
				},
			},
		}

		resp, err := translateCandidate(candidate)
		if err != nil {
			t.Fatalf("translateCandidate failed: %v", err)
		}

		if len(resp.Message.Content) != 1 {
			t.Fatalf("expected 1 part, got %d", len(resp.Message.Content))
		}

		part := resp.Message.Content[0]
		if !part.IsToolRequest() {
			t.Error("expected part to be tool request")
		}
		if part.Metadata == nil {
			t.Fatal("expected Metadata to be set")
		}

		sig, ok := part.Metadata["signature"].([]byte)
		if !ok {
			t.Fatal("expected signature in metadata")
		}
		if string(sig) != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", sig, testSignature)
		}
	})
}

// TestTranslateCandidateMultiFieldPart verifies that a single genai.Part with
// multiple populated fields (e.g. text alongside InlineData, as returned by
// image-generation models like Nano Banana 2) is split into separate ai.Parts
// instead of panicking. Regression test for issue #5195.
func TestTranslateCandidateMultiFieldPart(t *testing.T) {
	t.Run("text and inline data in the same part", func(t *testing.T) {
		imageBytes := []byte{0x89, 0x50, 0x4e, 0x47}
		candidate := &genai.Candidate{
			FinishReason: genai.FinishReasonStop,
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						Text: "Here is the restored photo.",
						InlineData: &genai.Blob{
							MIMEType: "image/png",
							Data:     imageBytes,
						},
					},
				},
			},
		}

		resp, err := translateCandidate(candidate)
		if err != nil {
			t.Fatalf("translateCandidate failed: %v", err)
		}

		if got, want := len(resp.Message.Content), 2; got != want {
			t.Fatalf("expected %d parts, got %d", want, got)
		}
		if !resp.Message.Content[0].IsText() || resp.Message.Content[0].Text != "Here is the restored photo." {
			t.Errorf("expected first part to be the text, got %#v", resp.Message.Content[0])
		}
		if !resp.Message.Content[1].IsMedia() {
			t.Errorf("expected second part to be media, got %#v", resp.Message.Content[1])
		}
	})

	t.Run("signature attaches to the first emitted part only", func(t *testing.T) {
		testSignature := []byte("multi-part-signature")
		candidate := &genai.Candidate{
			FinishReason: genai.FinishReasonStop,
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						Text: "caption",
						InlineData: &genai.Blob{
							MIMEType: "image/png",
							Data:     []byte{0x00},
						},
						ThoughtSignature: testSignature,
					},
				},
			},
		}

		resp, err := translateCandidate(candidate)
		if err != nil {
			t.Fatalf("translateCandidate failed: %v", err)
		}

		if got, want := len(resp.Message.Content), 2; got != want {
			t.Fatalf("expected %d parts, got %d", want, got)
		}
		sig, ok := resp.Message.Content[0].Metadata["signature"].([]byte)
		if !ok || string(sig) != string(testSignature) {
			t.Errorf("expected signature on first part, got metadata %#v", resp.Message.Content[0].Metadata)
		}
		if _, ok := resp.Message.Content[1].Metadata["signature"]; ok {
			t.Errorf("did not expect signature on second part, got metadata %#v", resp.Message.Content[1].Metadata)
		}
	})
}

// TestFinishReasonMapping tests the mapping of Gemini finish reasons to Genkit finish reasons.
func TestFinishReasonMapping(t *testing.T) {
	testCases := []struct {
		name           string
		geminiReason   genai.FinishReason
		expectedReason ai.FinishReason
	}{
		{"stop", genai.FinishReasonStop, ai.FinishReasonStop},
		{"max tokens", genai.FinishReasonMaxTokens, ai.FinishReasonLength},
		{"safety", genai.FinishReasonSafety, ai.FinishReasonBlocked},
		{"recitation", genai.FinishReasonRecitation, ai.FinishReasonBlocked},
		{"language", genai.FinishReasonLanguage, ai.FinishReasonBlocked},
		{"blocklist", genai.FinishReasonBlocklist, ai.FinishReasonBlocked},
		{"prohibited content", genai.FinishReasonProhibitedContent, ai.FinishReasonBlocked},
		{"spii", genai.FinishReasonSPII, ai.FinishReasonBlocked},
		{"image safety", genai.FinishReasonImageSafety, ai.FinishReasonBlocked},
		{"image prohibited content", genai.FinishReasonImageProhibitedContent, ai.FinishReasonBlocked},
		{"image recitation", genai.FinishReasonImageRecitation, ai.FinishReasonBlocked},
		{"malformed function call", genai.FinishReasonMalformedFunctionCall, ai.FinishReasonOther},
		{"unexpected tool call", genai.FinishReasonUnexpectedToolCall, ai.FinishReasonOther},
		{"no image", genai.FinishReasonNoImage, ai.FinishReasonOther},
		{"image other", genai.FinishReasonImageOther, ai.FinishReasonOther},
		{"other", genai.FinishReasonOther, ai.FinishReasonOther},
		{"missing thought signature", "MISSING_THOUGHT_SIGNATURE", ai.FinishReasonOther},
		{"unknown reason", "SOME_FUTURE_REASON", ai.FinishReasonUnknown},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			candidate := &genai.Candidate{
				FinishReason: tc.geminiReason,
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "test"}},
				},
			}

			resp, err := translateCandidate(candidate)
			if err != nil {
				t.Fatalf("translateCandidate failed: %v", err)
			}

			if resp.FinishReason != tc.expectedReason {
				t.Errorf("finish reason mismatch: got %q, want %q", resp.FinishReason, tc.expectedReason)
			}
		})
	}
}

// TestToGeminiRole verifies that Genkit roles map to Gemini content roles.
// The Gemini Content API only accepts "user" or "model"; tool responses must
// be sent under the "user" role.
func TestToGeminiRole(t *testing.T) {
	testCases := []struct {
		name string
		role ai.Role
		want string
	}{
		{"user", ai.RoleUser, "user"},
		{"model", ai.RoleModel, "model"},
		{"tool maps to user", ai.RoleTool, "user"},
		{"unknown defaults to user", ai.Role("something"), "user"},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := toGeminiRole(tc.role); got != tc.want {
				t.Errorf("toGeminiRole(%q) = %q, want %q", tc.role, got, tc.want)
			}
		})
	}
}

// TestToGeminiContents verifies that messages are converted to Gemini contents,
// that system messages are dropped, and that tool messages are sent as "user".
func TestToGeminiContents(t *testing.T) {
	input := &ai.ModelRequest{
		Messages: []*ai.Message{
			{Role: ai.RoleSystem, Content: []*ai.Part{ai.NewTextPart("you are helpful")}},
			{Role: ai.RoleUser, Content: []*ai.Part{ai.NewTextPart("hello")}},
			{Role: ai.RoleModel, Content: []*ai.Part{ai.NewToolRequestPart(&ai.ToolRequest{Name: "myTool", Input: map[string]any{"Test": "x"}})}},
			{Role: ai.RoleTool, Content: []*ai.Part{ai.NewToolResponsePart(&ai.ToolResponse{Name: "myTool", Output: "result"})}},
		},
	}

	contents, err := toGeminiContents(input.Messages)
	if err != nil {
		t.Fatalf("toGeminiContents failed: %v", err)
	}

	// System message should be dropped.
	if len(contents) != 3 {
		t.Fatalf("len(contents) = %d, want 3", len(contents))
	}

	wantRoles := []string{"user", "model", "user"}
	for i, want := range wantRoles {
		if contents[i].Role != want {
			t.Errorf("contents[%d].Role = %q, want %q", i, contents[i].Role, want)
		}
	}
}

// TestCallerConfigNotMutated pins that folding a request into the config
// leaves the caller's own config untouched. The framework hands the plugin a
// shallow copy, so the two amendments that reach through it, the TTS default
// voice and the built-in tools merge, have to clone before writing.
func TestCallerConfigNotMutated(t *testing.T) {
	t.Parallel()

	t.Run("tts default voice", func(t *testing.T) {
		caller := &genai.GenerateContentConfig{
			SpeechConfig: &genai.SpeechConfig{LanguageCode: "en-US"},
		}
		req := &ai.ModelRequest{
			Config:   caller,
			Messages: []*ai.Message{ai.NewUserMessage(ai.NewTextPart("hi"))},
		}
		if _, err := toGeminiRequestFromRaw(req, nil, "googleai/gemini-3.1-flash-tts-preview"); err != nil {
			t.Fatal(err)
		}
		if caller.SpeechConfig.VoiceConfig != nil {
			t.Error("the plugin's default voice was written into the caller's SpeechConfig")
		}
	})

	t.Run("tools merge", func(t *testing.T) {
		// Spare capacity is what an append would scribble into.
		tools := make([]*genai.Tool, 1, 4)
		tools[0] = &genai.Tool{GoogleSearch: &genai.GoogleSearch{}}
		caller := &genai.GenerateContentConfig{Tools: tools}
		req := &ai.ModelRequest{
			Config:   caller,
			Messages: []*ai.Message{ai.NewUserMessage(ai.NewTextPart("hi"))},
			Tools: []*ai.ToolDefinition{{
				Name:        "myTool",
				Description: "this is a dummy tool",
				InputSchema: map[string]any{"type": "object"},
			}},
		}
		if _, err := toGeminiRequestFromRaw(req, nil); err != nil {
			t.Fatal(err)
		}
		if len(caller.Tools) != 1 {
			t.Errorf("caller's Tools length = %d, want 1", len(caller.Tools))
		}
		if spare := tools[:cap(tools)]; spare[1] != nil {
			t.Error("the converted tools were appended into the caller's backing array")
		}
	})

	// A config hoisted into a package var or a ModelRef is shared by every
	// request, so writing the tool-calling mode through it would leak one
	// request's allowed function names into the next and race between two in
	// flight at once.
	t.Run("tool choice", func(t *testing.T) {
		caller := &genai.GenerateContentConfig{
			ToolConfig: &genai.ToolConfig{
				RetrievalConfig: &genai.RetrievalConfig{LanguageCode: "en-US"},
			},
		}
		req := &ai.ModelRequest{
			Config:     caller,
			Messages:   []*ai.Message{ai.NewUserMessage(ai.NewTextPart("hi"))},
			ToolChoice: ai.ToolChoiceRequired,
			Tools: []*ai.ToolDefinition{{
				Name:        "myTool",
				Description: "this is a dummy tool",
				InputSchema: map[string]any{"type": "object"},
			}},
		}
		got, err := toGeminiRequestFromRaw(req, nil)
		if err != nil {
			t.Fatal(err)
		}
		if caller.ToolConfig.FunctionCallingConfig != nil {
			t.Errorf("the request's tool choice was written into the caller's ToolConfig: %+v",
				caller.ToolConfig.FunctionCallingConfig)
		}
		// The clone still has to carry the caller's own settings forward.
		if got.ToolConfig == nil || got.ToolConfig.FunctionCallingConfig == nil {
			t.Fatalf("request ToolConfig lost the tool choice, got %+v", got.ToolConfig)
		}
		if got.ToolConfig.RetrievalConfig != caller.ToolConfig.RetrievalConfig {
			t.Error("cloning the ToolConfig dropped the caller's RetrievalConfig")
		}
	})
}

func TestTranslateCandidateBlockedWithoutContent(t *testing.T) {
	// Safety-blocked candidates arrive with a finish reason but no Content.
	// They must come back as a contentless blocked response, not an error.
	cand := &genai.Candidate{
		FinishReason:  genai.FinishReasonSafety,
		FinishMessage: "blocked for safety",
	}
	r, err := translateCandidate(cand)
	if err != nil {
		t.Fatalf("translateCandidate: %v", err)
	}
	if r.FinishReason != ai.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, ai.FinishReasonBlocked)
	}
	if r.FinishMessage != "blocked for safety" {
		t.Errorf("FinishMessage = %q, want %q", r.FinishMessage, "blocked for safety")
	}
	if r.Message == nil {
		t.Fatal("Message = nil, want an empty model message")
	}
	if len(r.Message.Content) != 0 {
		t.Errorf("Message.Content = %v, want empty", r.Message.Content)
	}
	if r.Message.Role != ai.RoleModel {
		t.Errorf("Message.Role = %q, want %q", r.Message.Role, ai.RoleModel)
	}
}

func TestTranslateCandidateNoContentNoFinishReason(t *testing.T) {
	// A candidate with neither content nor a finish reason is malformed.
	if _, err := translateCandidate(&genai.Candidate{}); err == nil {
		t.Fatal("translateCandidate = nil error, want error for malformed candidate")
	}
}

func TestTranslateResponsePromptBlocked(t *testing.T) {
	resp := &genai.GenerateContentResponse{
		PromptFeedback: &genai.GenerateContentResponsePromptFeedback{
			BlockReason: genai.BlockedReasonSafety,
		},
	}
	r, err := translateResponse(resp)
	if err != nil {
		t.Fatalf("translateResponse: %v", err)
	}
	if r.FinishReason != ai.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, ai.FinishReasonBlocked)
	}
	if r.FinishMessage == "" {
		t.Error("FinishMessage is empty, want a block explanation")
	}
	if r.Message == nil {
		t.Fatal("Message = nil, want an empty model message")
	}
	if _, ok := r.Custom.(map[string]any)["promptFeedback"]; !ok {
		t.Error("Custom[promptFeedback] missing")
	}
}

func TestTranslateResponsePromptBlockedMessagePreferred(t *testing.T) {
	resp := &genai.GenerateContentResponse{
		PromptFeedback: &genai.GenerateContentResponsePromptFeedback{
			BlockReason:        genai.BlockedReasonBlocklist,
			BlockReasonMessage: "term is on a blocklist",
		},
	}
	r, err := translateResponse(resp)
	if err != nil {
		t.Fatalf("translateResponse: %v", err)
	}
	if r.FinishMessage != "term is on a blocklist" {
		t.Errorf("FinishMessage = %q, want the service-provided message", r.FinishMessage)
	}
}

func TestTranslateResponseNoCandidates(t *testing.T) {
	if _, err := translateResponse(&genai.GenerateContentResponse{}); err == nil {
		t.Fatal("translateResponse = nil error, want error when no candidates and no prompt feedback")
	}
}

func TestMergeCandidateMetadata(t *testing.T) {
	dst := &genai.Candidate{}

	mergeCandidateMetadata(dst, &genai.Candidate{
		SafetyRatings: []*genai.SafetyRating{{Category: genai.HarmCategoryHateSpeech}},
		CitationMetadata: &genai.CitationMetadata{
			Citations: []*genai.Citation{{URI: "https://one.example"}},
		},
	})
	mergeCandidateMetadata(dst, &genai.Candidate{
		FinishReason: genai.FinishReasonStop,
		GroundingMetadata: &genai.GroundingMetadata{
			WebSearchQueries: []string{"genkit"},
		},
		SafetyRatings: []*genai.SafetyRating{{Category: genai.HarmCategoryDangerousContent}},
		CitationMetadata: &genai.CitationMetadata{
			Citations: []*genai.Citation{{URI: "https://two.example"}},
		},
	})

	if dst.FinishReason != genai.FinishReasonStop {
		t.Errorf("FinishReason = %q, want STOP", dst.FinishReason)
	}
	if dst.GroundingMetadata == nil || len(dst.GroundingMetadata.WebSearchQueries) != 1 {
		t.Errorf("GroundingMetadata = %+v, want web search queries preserved", dst.GroundingMetadata)
	}
	// Citations accumulate; safety ratings take the latest chunk's values.
	if got := len(dst.CitationMetadata.Citations); got != 2 {
		t.Errorf("Citations count = %d, want 2", got)
	}
	if len(dst.SafetyRatings) != 1 || dst.SafetyRatings[0].Category != genai.HarmCategoryDangerousContent {
		t.Errorf("SafetyRatings = %+v, want only the latest ratings", dst.SafetyRatings)
	}
}

// newTestClient returns a Gemini API genai client. A non-empty baseURL
// points it at a fake server instead of the real API; with "" the client is
// only good for constructing actions, never for requests.
func newTestClient(t *testing.T, baseURL string) *genai.Client {
	t.Helper()
	client, err := genai.NewClient(context.Background(), &genai.ClientConfig{
		Backend: genai.BackendGeminiAPI,
		APIKey:  "test-api-key",
		HTTPOptions: genai.HTTPOptions{
			BaseURL: baseURL,
		},
	})
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	return client
}

func sseHandler(lines ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, l := range lines {
			fmt.Fprintf(w, "data: %s\n\n", l)
		}
	}
}

func streamInput() *ai.ModelRequest {
	return &ai.ModelRequest{
		Messages: []*ai.Message{
			{Role: ai.RoleUser, Content: []*ai.Part{ai.NewTextPart("hi")}},
		},
	}
}

// TestTranslateResponseUsage pins how Gemini's usage maps onto the
// [ai.GenerationUsage] convention. Gemini counts thinking apart from the
// candidates, as the convention does, but it also counts tool results fed
// back to the model apart from the prompt, which left InputTokens short of
// the input Gemini bills. Gemini's own total stands, so a bucket the mapping
// does not cover still reaches TotalTokens.
func TestTranslateResponseUsage(t *testing.T) {
	for _, tc := range []struct {
		name  string
		total int32
		want  int
	}{
		{name: "gemini total", total: 160, want: 160},
		{name: "no total", total: 0, want: 155},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := translateResponse(&genai.GenerateContentResponse{
				Candidates: []*genai.Candidate{{
					Content:      genai.NewContentFromText("4", genai.RoleModel),
					FinishReason: genai.FinishReasonStop,
				}},
				UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
					PromptTokenCount:        100,
					CachedContentTokenCount: 60,
					ToolUsePromptTokenCount: 20,
					CandidatesTokenCount:    5,
					ThoughtsTokenCount:      30,
					TotalTokenCount:         tc.total,
				},
			})
			if err != nil {
				t.Fatalf("translateResponse() error = %v", err)
			}
			want := ai.GenerationUsage{
				InputTokens:         120,
				CachedContentTokens: 60,
				OutputTokens:        5,
				ThoughtsTokens:      30,
				TotalTokens:         tc.want,
			}
			if got := *r.Usage; !reflect.DeepEqual(got, want) {
				t.Errorf("Usage = %+v, want %+v", got, want)
			}
		})
	}
}

func TestGenerateStreamPreservesCandidateMetadata(t *testing.T) {
	srv := httptest.NewServer(sseHandler(
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"hello "}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"world"}]},"finishReason":"STOP","groundingMetadata":{"webSearchQueries":["genkit"]},"safetyRatings":[{"category":"HARM_CATEGORY_HATE_SPEECH","probability":"NEGLIGIBLE"}]}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}`,
	))
	defer srv.Close()
	client := newTestClient(t, srv.URL)

	var streamed []*ai.Part
	cb := func(ctx context.Context, c *ai.ModelResponseChunk) error {
		streamed = append(streamed, c.Content...)
		return nil
	}
	r, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}

	if got := r.Text(); got != "hello world" {
		t.Errorf("Text() = %q, want %q", got, "hello world")
	}
	if len(streamed) != 2 {
		t.Errorf("streamed %d parts, want 2", len(streamed))
	}
	if r.FinishReason != ai.FinishReasonStop {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, ai.FinishReasonStop)
	}
	if r.Usage == nil || r.Usage.TotalTokens != 3 {
		t.Errorf("Usage = %+v, want total tokens 3", r.Usage)
	}

	cands, ok := r.Custom.(map[string]any)["candidates"].([]*genai.Candidate)
	if !ok || len(cands) != 1 {
		t.Fatalf("Custom[candidates] = %#v, want one candidate", r.Custom)
	}
	if cands[0].GroundingMetadata == nil || len(cands[0].GroundingMetadata.WebSearchQueries) != 1 {
		t.Errorf("GroundingMetadata = %+v, want web search queries preserved across the stream", cands[0].GroundingMetadata)
	}
	if len(cands[0].SafetyRatings) != 1 {
		t.Errorf("SafetyRatings = %+v, want ratings preserved across the stream", cands[0].SafetyRatings)
	}
}

// A stream splits a reply mid-sentence and ends it with an empty text part
// that carries the thought signature (the chunks below have the shape of a
// live gemini-3.8-flash stream). The final message must merge the text and
// keep the signature on its own part.
func TestGenerateStreamMergesTextParts(t *testing.T) {
	srv := httptest.NewServer(sseHandler(
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"plan","thought":true}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":" more","thought":true}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"In Go"}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":", type parameters use []."}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"","thoughtSignature":"c2lnMQ=="}]},"finishReason":"STOP"}]}`,
	))
	defer srv.Close()
	client := newTestClient(t, srv.URL)

	cb := func(ctx context.Context, c *ai.ModelResponseChunk) error { return nil }
	r, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}

	type part struct {
		Kind      ai.PartKind
		Text      string
		Signature string
	}
	var got []part
	for _, p := range r.Message.Content {
		got = append(got, part{p.Kind, p.Text, string(metadataSignature(p.Metadata))})
	}
	want := []part{
		{ai.PartReasoning, "plan more", ""},
		{ai.PartText, "In Go, type parameters use [].", ""},
		{ai.PartText, "", "sig1"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Message.Content = %+v, want %+v", got, want)
	}
}

func TestGenerateStreamEmptyStream(t *testing.T) {
	srv := httptest.NewServer(sseHandler())
	defer srv.Close()
	client := newTestClient(t, srv.URL)

	cb := func(ctx context.Context, c *ai.ModelResponseChunk) error { return nil }
	_, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err == nil {
		t.Fatal("generate = nil error, want error for an empty stream")
	}
}

// A cancel mid-stream must fail the call. The SDK only logs the failed read,
// so without a check the stream would end as if the model had finished.
func TestGenerateStreamCancelled(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\n", `{"candidates":[{"content":{"role":"model","parts":[{"text":"1 2 3"}]}}]}`)
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer srv.Close()
	defer close(release)
	client := newTestClient(t, srv.URL)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cb := func(context.Context, *ai.ModelResponseChunk) error {
		cancel()
		return nil
	}
	_, err := generate(ctx, client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("generate error = %v, want one wrapping context.Canceled", err)
	}
}

func TestGenerateStreamPromptBlocked(t *testing.T) {
	srv := httptest.NewServer(sseHandler(
		`{"promptFeedback":{"blockReason":"SAFETY"}}`,
	))
	defer srv.Close()
	client := newTestClient(t, srv.URL)

	var streamed int
	cb := func(ctx context.Context, c *ai.ModelResponseChunk) error {
		streamed++
		return nil
	}
	r, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if r.FinishReason != ai.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, ai.FinishReasonBlocked)
	}
	if streamed != 0 {
		t.Errorf("streamed %d chunks, want 0", streamed)
	}
}

func TestGenerateStreamBlockedCandidateMidStream(t *testing.T) {
	// A candidate that terminates on safety mid-stream has a finish reason
	// but no content in its final chunk.
	srv := httptest.NewServer(sseHandler(
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"so far"}]}}]}`,
		`{"candidates":[{"finishReason":"SAFETY"}]}`,
	))
	defer srv.Close()
	client := newTestClient(t, srv.URL)

	cb := func(ctx context.Context, c *ai.ModelResponseChunk) error { return nil }
	r, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if r.FinishReason != ai.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, ai.FinishReasonBlocked)
	}
	if got := r.Text(); got != "so far" {
		t.Errorf("Text() = %q, want %q", got, "so far")
	}
}

// cacheServer stands in for the Gemini backend on the calls a cached request
// makes: scanning for a reusable cache, creating one, and generating. The scan
// comes back empty, so every test on it takes the create path. It records the
// generateContent body so a test can assert what actually went on the wire.
func cacheServer(t *testing.T, cacheName string, gotBody *map[string]any) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.Contains(r.URL.Path, "cachedContents") && r.Method == http.MethodGet:
			fmt.Fprint(w, `{"cachedContents":[]}`)
		case strings.Contains(r.URL.Path, "cachedContents"):
			var req map[string]any
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode cachedContents body: %v", err)
			}
			fmt.Fprintf(w, `{"name":%q,"displayName":%q}`, cacheName, req["displayName"])
		default:
			if err := json.NewDecoder(r.Body).Decode(gotBody); err != nil {
				t.Errorf("decode generateContent body: %v", err)
			}
			fmt.Fprint(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`)
		}
	}))
}

// contentTexts flattens the text of every content in a decoded
// generateContent body.
func contentTexts(t *testing.T, body map[string]any) []string {
	t.Helper()
	var texts []string
	contents, _ := body["contents"].([]any)
	for _, c := range contents {
		parts, _ := c.(map[string]any)["parts"].([]any)
		for _, p := range parts {
			if s, ok := p.(map[string]any)["text"].(string); ok {
				texts = append(texts, s)
			}
		}
	}
	return texts
}

// TestGenerateDropsCachedPrefix is the regression test for #6137: the prefix
// folded into the cache resource must not also travel inline, or it is billed
// twice and the model sees it twice. It drives generate end to end because the
// bug was in the wiring, not in either helper on its own.
func TestGenerateDropsCachedPrefix(t *testing.T) {
	const (
		prefix   = "a large stable prefix that should only live in the cache"
		followUp = "what did I just say?"
		name     = "cachedContents/abc123"
	)
	var body map[string]any
	srv := cacheServer(t, name, &body)
	defer srv.Close()

	input := &ai.ModelRequest{Messages: []*ai.Message{
		ai.NewUserTextMessage(prefix).WithCacheTTL(3600),
		ai.NewUserTextMessage(followUp),
	}}
	r, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", input, &genai.GenerateContentConfig{}, nil)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}

	if got := contentTexts(t, body); len(got) != 1 || got[0] != followUp {
		t.Errorf("inline contents = %q, want only %q; the cached prefix was sent again", got, followUp)
	}
	if got := body["cachedContent"]; got != name {
		t.Errorf("cachedContent = %v, want %q", got, name)
	}
	// The cache name rides back on the response so the next turn can reuse it.
	cache, _ := r.Message.Metadata["cache"].(map[string]any)
	if cache["name"] != name {
		t.Errorf("response cache metadata = %v, want name %q", r.Message.Metadata["cache"], name)
	}
	// The full history stays on the request, so resp.History() can still find
	// the marker on the next turn.
	if len(r.Request.Messages) != 2 {
		t.Errorf("r.Request.Messages = %d, want 2", len(r.Request.Messages))
	}
}

// TestGenerateCachedPrefixCoversEveryMessage covers the boundary that leaves
// nothing to send inline, e.g. one message carrying both a document and the
// question. Dropping the prefix must not turn a request that worked into an
// "at least one message is required" rejection.
func TestGenerateCachedPrefixCoversEveryMessage(t *testing.T) {
	var body map[string]any
	srv := cacheServer(t, "cachedContents/only", &body)
	defer srv.Close()

	input := &ai.ModelRequest{Messages: []*ai.Message{
		ai.NewUserTextMessage("a large document, and: summarize it").WithCacheTTL(3600),
	}}
	if _, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", input, &genai.GenerateContentConfig{}, nil); err != nil {
		t.Fatalf("generate: %v", err)
	}

	if got := body["cachedContent"]; got != "cachedContents/only" {
		t.Errorf("cachedContent = %v, want the cache to carry the prefix", got)
	}
	if got := contentTexts(t, body); len(got) != 1 || strings.TrimSpace(got[0]) != "" {
		t.Errorf("inline contents = %q, want a single placeholder turn", got)
	}
}

// TestGenerateNoMessages keeps the plain empty-request rejection, which the
// cache placeholder above must not swallow.
func TestGenerateNoMessages(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("generate should have failed before reaching the API")
	}))
	defer srv.Close()

	_, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", &ai.ModelRequest{}, &genai.GenerateContentConfig{}, nil)
	if err == nil {
		t.Fatal("generate = nil error, want an error for a request with no messages")
	}
}

// TestGenerateRemakesUnusableCache covers the two ways a cache name carried
// over from an earlier turn stops being usable: the resource is gone, or it no
// longer holds what this request holds. Both build a fresh cache instead of
// failing, because the name came from Genkit's own response metadata and the
// caller has no way to act on the failure.
func TestGenerateRemakesUnusableCache(t *testing.T) {
	tests := []struct {
		name   string
		lookup func(w http.ResponseWriter)
	}{
		{
			name: "resource expired",
			lookup: func(w http.ResponseWriter) {
				w.WriteHeader(http.StatusNotFound)
				fmt.Fprint(w, `{"error":{"code":404,"message":"cache not found","status":"NOT_FOUND"}}`)
			},
		},
		{
			name: "contents no longer match",
			lookup: func(w http.ResponseWriter) {
				fmt.Fprint(w, `{"name":"cachedContents/stale","displayName":"the-hash-of-another-request"}`)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var created bool
			var body map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				switch {
				case strings.HasSuffix(r.URL.Path, "cachedContents") && r.Method == http.MethodGet:
					// The scan for a reusable cache finds nothing.
					fmt.Fprint(w, `{"cachedContents":[]}`)
				case strings.Contains(r.URL.Path, "cachedContents") && r.Method == http.MethodGet:
					tt.lookup(w)
				case strings.Contains(r.URL.Path, "cachedContents"):
					created = true
					fmt.Fprint(w, `{"name":"cachedContents/fresh","displayName":"fresh"}`)
				default:
					if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
						t.Errorf("decode generateContent body: %v", err)
					}
					fmt.Fprint(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`)
				}
			}))
			defer srv.Close()

			// The ttl marker and the name from the previous turn ride on
			// different messages, the way resp.History() replays them.
			input := &ai.ModelRequest{Messages: []*ai.Message{
				ai.NewUserTextMessage("a large stable prefix").WithCacheTTL(3600),
				ai.NewModelTextMessage("an earlier answer").WithCacheName("cachedContents/stale"),
				ai.NewUserTextMessage("follow up"),
			}}
			if _, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", input, &genai.GenerateContentConfig{}, nil); err != nil {
				t.Fatalf("generate: %v", err)
			}

			if !created {
				t.Error("no fresh cache was created for an unusable cache name")
			}
			if got := body["cachedContent"]; got != "cachedContents/fresh" {
				t.Errorf("cachedContent = %v, want the fresh cache", got)
			}
			if got := contentTexts(t, body); len(got) != 2 {
				t.Errorf("inline contents = %q, want the two messages after the cache boundary", got)
			}
		})
	}
}

// TestGenerateReusesCacheWithSameContents covers the caller who rebuilds the
// same prefix rather than replaying resp.History(). The cache name only ever
// travels back through the response metadata, so that caller arrives with no
// name and used to mint, and pay to store, a fresh copy on every single call.
func TestGenerateReusesCacheWithSameContents(t *testing.T) {
	var created bool
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasSuffix(r.URL.Path, "cachedContents") && r.Method == http.MethodGet:
			// A cache holding this exact prefix already exists. Its display
			// name is the hash the plugin is about to compute.
			contents, err := messagesToCache(cachedPrefixRequest().Messages, 0)
			if err != nil {
				t.Fatalf("messagesToCache: %v", err)
			}
			hash, err := calculateCacheHash(contents, "gemini-2.5-flash")
			if err != nil {
				t.Fatalf("calculateCacheHash: %v", err)
			}
			fmt.Fprintf(w, `{"cachedContents":[{"name":"cachedContents/other","displayName":"nope"},{"name":"cachedContents/existing","displayName":%q}]}`, hash)
		case strings.Contains(r.URL.Path, "cachedContents"):
			created = true
			fmt.Fprint(w, `{"name":"cachedContents/wasteful","displayName":"x"}`)
		default:
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode generateContent body: %v", err)
			}
			fmt.Fprint(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`)
		}
	}))
	defer srv.Close()

	if _, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", cachedPrefixRequest(), &genai.GenerateContentConfig{}, nil); err != nil {
		t.Fatalf("generate: %v", err)
	}

	if created {
		t.Error("a second cache was created for contents already cached")
	}
	if got := body["cachedContent"]; got != "cachedContents/existing" {
		t.Errorf("cachedContent = %v, want the cache that already held the prefix", got)
	}
}

// cachedPrefixRequest is the canonical shape from the README: a large stable
// message marked for caching, then the question.
func cachedPrefixRequest() *ai.ModelRequest {
	return &ai.ModelRequest{Messages: []*ai.Message{
		ai.NewUserTextMessage("a large stable prefix").WithCacheTTL(3600),
		ai.NewUserTextMessage("what did I just say?"),
	}}
}

// TestGenerateWithCacheNameOnly covers ai.Message.WithCacheName used on its
// own, which the README offers alongside WithCacheTTL. It used to be a silent
// no-op: the whole prefix went inline at full price with no cache and no
// error, which is bug #6137 by another route.
func TestGenerateWithCacheNameOnly(t *testing.T) {
	prefix := ai.NewUserTextMessage("a large stable prefix")
	request := func() *ai.ModelRequest {
		return &ai.ModelRequest{Messages: []*ai.Message{
			ai.NewUserTextMessage("a large stable prefix").WithCacheName("cachedContents/known"),
			ai.NewUserTextMessage("what did I just say?"),
		}}
	}
	contents, err := messagesToCache([]*ai.Message{prefix}, 0)
	if err != nil {
		t.Fatalf("messagesToCache: %v", err)
	}
	hash, err := calculateCacheHash(contents, "gemini-2.5-flash")
	if err != nil {
		t.Fatalf("calculateCacheHash: %v", err)
	}

	t.Run("named cache holds the prefix", func(t *testing.T) {
		var body map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case strings.Contains(r.URL.Path, "cachedContents"):
				fmt.Fprintf(w, `{"name":"cachedContents/known","displayName":%q}`, hash)
			default:
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decode generateContent body: %v", err)
				}
				fmt.Fprint(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`)
			}
		}))
		defer srv.Close()

		if _, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", request(), &genai.GenerateContentConfig{}, nil); err != nil {
			t.Fatalf("generate: %v", err)
		}
		if got := body["cachedContent"]; got != "cachedContents/known" {
			t.Errorf("cachedContent = %v, want the named cache to be used", got)
		}
		if got := contentTexts(t, body); len(got) != 1 || got[0] != "what did I just say?" {
			t.Errorf("inline contents = %q, want only the question", got)
		}
	})

	t.Run("named cache is gone", func(t *testing.T) {
		// No ttl means there is nothing to build a replacement with, so the
		// request goes out whole rather than failing or losing the prefix.
		var body map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case strings.HasSuffix(r.URL.Path, "cachedContents") && r.Method == http.MethodGet:
				fmt.Fprint(w, `{"cachedContents":[]}`)
			case strings.Contains(r.URL.Path, "cachedContents") && r.Method == http.MethodGet:
				w.WriteHeader(http.StatusNotFound)
				fmt.Fprint(w, `{"error":{"code":404,"message":"cache not found","status":"NOT_FOUND"}}`)
			case strings.Contains(r.URL.Path, "cachedContents"):
				t.Error("no cache should be created without a ttl")
			default:
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decode generateContent body: %v", err)
				}
				fmt.Fprint(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`)
			}
		}))
		defer srv.Close()

		if _, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", request(), &genai.GenerateContentConfig{}, nil); err != nil {
			t.Fatalf("generate: %v", err)
		}
		if _, ok := body["cachedContent"]; ok {
			t.Errorf("cachedContent = %v, want no cache on the request", body["cachedContent"])
		}
		if got := contentTexts(t, body); len(got) != 2 {
			t.Errorf("inline contents = %q, want the whole request", got)
		}
	})
}

func TestToGeminiRequestResponseModalities(t *testing.T) {
	req := func(config any) *ai.ModelRequest {
		return &ai.ModelRequest{
			Config:   config,
			Messages: []*ai.Message{ai.NewUserMessage(ai.NewTextPart("draw a cat"))},
		}
	}
	textImage := []string{"TEXT", "IMAGE"}
	tests := []struct {
		name   string
		model  string
		config any
		want   []string
	}{
		{"image model defaults", "gemini-3.1-flash-image", nil, textImage},
		{"vertex resource path defaults", "projects/p/locations/global/gemini-3-pro-image", nil, textImage},
		{"caller modalities win", "gemini-2.5-flash-image", &genai.GenerateContentConfig{ResponseModalities: []string{"IMAGE"}}, []string{"IMAGE"}},
		{"text model untouched", "gemini-2.5-flash", nil, nil},
		{"project ID does not classify model", "projects/my-tts-app/locations/us-central1/gemini-2.5-flash", nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gcc, err := toGeminiRequestFromRaw(req(tt.config), nil, tt.model)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(gcc.ResponseModalities, tt.want) {
				t.Errorf("ResponseModalities = %v, want %v", gcc.ResponseModalities, tt.want)
			}
		})
	}
}

// A decision model named on this plugin, by its ID or its resource name,
// fails before any request, the media download included, with an error
// that names the plugin that serves it.
func TestDecisionModelRefused(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("unexpected request to %s", r.URL.Path)
	}))
	defer srv.Close()
	client := newTestClient(t, srv.URL)
	req := &ai.ModelRequest{Messages: []*ai.Message{ai.NewUserMessage(
		ai.NewTextPart("Is it damaged?"), ai.NewMediaPart("image/png", srv.URL+"/photo.png"))}}
	for _, id := range []string{"gemini-decision-1", "models/gemini-decision-1"} {
		m := newModel(client, id, GetModelOptions(id, googleAIProvider))
		_, err := m.Generate(t.Context(), req, nil)
		if !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "googleai-decisions/gemini-decision-1") {
			t.Errorf("%s: error = %v, want INVALID_ARGUMENT naming googleai-decisions/gemini-decision-1", id, err)
		}
	}
	// Vertex AI serves no decisions, so its error names no plugin.
	vertex, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend: genai.BackendVertexAI, APIKey: "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
	})
	if err != nil {
		t.Fatal(err)
	}
	m := newModel(vertex, "gemini-decision-1", GetModelOptions("gemini-decision-1", vertexAIProvider))
	if _, err := m.Generate(t.Context(), req, nil); !errors.Is(err, status.ErrInvalidArgument) || strings.Contains(err.Error(), "systemonex") {
		t.Errorf("vertexai: error = %v, want INVALID_ARGUMENT that names no plugin", err)
	}
}
