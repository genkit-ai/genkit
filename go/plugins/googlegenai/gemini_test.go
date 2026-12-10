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
	"encoding/base64"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"genkit.dev/genkit/plugins/internal/plugintest"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
)

// toGeminiRequestFromRaw runs the two steps a real request goes through: the
// framework deserializes the type-erased config into the model's config type,
// then the plugin folds the request into it. The tests below set
// [genkit.ModelRequest.Config] the way callers do, so going through both keeps
// them honest about what the model function actually receives.
func toGeminiRequestFromRaw(input *genkit.ModelRequest, modelName ...string) (*genai.GenerateContentConfig, error) {
	config, err := plugintest.DecodeConfig[genai.GenerateContentConfig](input.Config)
	if err != nil {
		return nil, err
	}
	return toGeminiRequest(input, &config, modelName...)
}

func TestConvertRequest(t *testing.T) {
	text := "hello"
	tool := &genkit.ToolDefinition{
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

	req := &genkit.ModelRequest{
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
		Tools:      []*genkit.ToolDefinition{tool},
		ToolChoice: genkit.ToolChoiceAuto,
		Output: &genkit.ModelOutputConfig{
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
		Messages: []*genkit.Message{
			{
				Role: genkit.RoleUser,
				Content: []*genkit.Part{
					{Text: text},
				},
			},
			{
				Role: genkit.RoleSystem,
				Content: []*genkit.Part{
					{Text: text},
				},
			},
			{
				Role: genkit.RoleUser,
				Content: []*genkit.Part{
					{Text: text},
				},
			},
			{
				Role: genkit.RoleSystem,
				Content: []*genkit.Part{
					{Text: text},
				},
			},
		},
	}
	t.Run("convert request", func(t *testing.T) {
		gcc, err := toGeminiRequestFromRaw(req)
		if err != nil {
			t.Fatal(err)
		}
		if gcc.SystemInstruction == nil {
			t.Error("expecting system instructions to be populated")
		}
		if len(gcc.SystemInstruction.Parts) != 2 {
			t.Errorf("got: %d, want: 2", len(gcc.SystemInstruction.Parts))
		}
		if gcc.SystemInstruction.Role != string(genkit.RoleSystem) {
			t.Errorf(" system instruction role: got: %q, want: %q", gcc.SystemInstruction.Role, string(genkit.RoleSystem))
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
		req := genkit.ModelRequest{
			Config: badCfg,
		}
		_, err := toGeminiRequestFromRaw(&req)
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
				name: "cached content is not supported",
				cfg: genai.GenerateContentConfig{
					CachedContent: "some cache uuid",
				},
				err: errors.New("cached content is not supported"),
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
				req := genkit.ModelRequest{
					Config: tc.cfg,
				}
				_, err := toGeminiRequestFromRaw(&req)
				if err == nil {
					t.Fatalf("expected an error: '%v' but got nil", tc.err)
				}
			})
		}
	})
	t.Run("invalid config map", func(t *testing.T) {
		req := genkit.ModelRequest{
			Config: map[string]any{
				"temperature": "not a number", // This should fail map->struct conversion
			},
		}
		_, err := toGeminiRequestFromRaw(&req)
		if err == nil {
			t.Fatal("expected error for invalid config map")
		}
	})
	t.Run("convert request for TTS model", func(t *testing.T) {
		req := &genkit.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					VoiceConfig: &genai.VoiceConfig{
						PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{
							VoiceName: "Algenib",
						},
					},
				},
			},
			Messages: []*genkit.Message{
				genkit.NewUserMessage(genkit.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, "googlegenai/gemini-3.1-flash-tts-preview")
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
		req := &genkit.ModelRequest{
			Messages: []*genkit.Message{
				genkit.NewUserMessage(genkit.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, "googlegenai/gemini-3.1-flash-tts-preview")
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
		req := &genkit.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					LanguageCode: "en-US",
				},
			},
			Messages: []*genkit.Message{
				genkit.NewUserMessage(genkit.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, "googlegenai/gemini-3.1-flash-tts-preview")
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
		req := &genkit.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					VoiceConfig: &genai.VoiceConfig{},
				},
			},
			Messages: []*genkit.Message{
				genkit.NewUserMessage(genkit.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, "googlegenai/gemini-3.1-flash-tts-preview")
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
		req := &genkit.ModelRequest{
			Config: &genai.GenerateContentConfig{
				SpeechConfig: &genai.SpeechConfig{
					MultiSpeakerVoiceConfig: msvc,
				},
			},
			Messages: []*genkit.Message{
				genkit.NewUserMessage(genkit.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, "googlegenai/gemini-3.1-flash-tts-preview")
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
		req := &genkit.ModelRequest{
			Messages: []*genkit.Message{
				genkit.NewUserMessage(genkit.NewTextPart("say hello")),
			},
		}

		gcc, err := toGeminiRequestFromRaw(req, "googlegenai/gemini-2.5-flash")
		if err != nil {
			t.Fatal(err)
		}
		if gcc.SpeechConfig != nil {
			t.Errorf("SpeechConfig = %v, want nil for non-TTS models", gcc.SpeechConfig)
		}
	})
	t.Run("convert tools with valid tool", func(t *testing.T) {
		tools := []*genkit.ToolDefinition{tool}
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
		tools := []*genkit.ToolDefinition{}
		gt, err := toGeminiTools(tools)
		if err != nil {
			t.Fatal("should not expect errors")
		}
		if gt != nil {
			t.Fatalf("should expect an empty tool list, got %#v", gt)
		}
	})
	t.Run("convert tools with invalid name", func(t *testing.T) {
		tools := []*genkit.ToolDefinition{{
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

// TestToolMerging tests that genkit.WithTools() merges with existing Gemini-specific tools
// instead of replacing them. This enables using Genkit tools alongside FileSearch,
// GoogleSearch, and CodeExecution.
func TestToolMerging(t *testing.T) {
	genkitTool := &genkit.ToolDefinition{
		Name:        "my_function",
		Description: "A test function for tool merging",
		InputSchema: map[string]any{"type": "object"},
	}

	t.Run("preserves Retrieval when adding Genkit tools", func(t *testing.T) {
		req := &genkit.ModelRequest{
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
			Tools: []*genkit.ToolDefinition{genkitTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req)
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
		req := &genkit.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{GoogleSearch: &genai.GoogleSearch{}},
				},
			},
			Tools: []*genkit.ToolDefinition{genkitTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req)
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
		req := &genkit.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				Tools: []*genai.Tool{
					{CodeExecution: &genai.ToolCodeExecution{}},
				},
			},
			Tools: []*genkit.ToolDefinition{genkitTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req)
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
		req := &genkit.ModelRequest{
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
			Tools: []*genkit.ToolDefinition{genkitTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req)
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
		req := &genkit.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
			},
			Tools: []*genkit.ToolDefinition{genkitTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req)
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
		anotherTool := &genkit.ToolDefinition{
			Name:        "another_function",
			Description: "Another test function",
			InputSchema: map[string]any{"type": "object"},
		}

		req := &genkit.ModelRequest{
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
			Tools: []*genkit.ToolDefinition{genkitTool, anotherTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req)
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
		// Custom function tools must go through genkit.WithTools() so they are
		// registered with the Genkit tool registry. Passing them via config
		// would skip registration and the model would call something with no
		// handler attached.
		req := &genkit.ModelRequest{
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
			Tools: []*genkit.ToolDefinition{genkitTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		if _, err := toGeminiRequestFromRaw(req); err == nil {
			t.Fatal("expected error rejecting FunctionDeclarations in config tools, got nil")
		}
	})

	t.Run("preserves user ToolConfig when no ToolChoice is set", func(t *testing.T) {
		// Regression: passing genkit.WithTools() without genkit.WithToolChoice() used
		// to clobber gcc.ToolConfig to nil, dropping any RetrievalConfig or
		// IncludeServerSideToolInvocations the user supplied.
		userToolConfig := &genai.ToolConfig{
			RetrievalConfig: &genai.RetrievalConfig{
				LanguageCode: "en-US",
			},
			IncludeServerSideToolInvocations: genai.Ptr(true),
		}
		req := &genkit.ModelRequest{
			Config: genai.GenerateContentConfig{
				Temperature: genai.Ptr[float32](0.5),
				ToolConfig:  userToolConfig,
			},
			Tools: []*genkit.ToolDefinition{genkitTool},
			Messages: []*genkit.Message{
				{Role: genkit.RoleUser, Content: []*genkit.Part{{Text: "test"}}},
			},
		}

		gcc, err := toGeminiRequestFromRaw(req)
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

func TestToGeminiPart_ToolResponseContent(t *testing.T) {
	const png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
	pngBytes, err := base64.StdEncoding.DecodeString(png)
	if err != nil {
		t.Fatal(err)
	}
	pdfBytes := []byte("%PDF-")

	tests := []struct {
		name      string
		resp      *genkit.ToolResponse
		wantResp  map[string]any
		wantParts []*genai.FunctionResponsePart
	}{
		{
			name:     "text without output",
			resp:     &genkit.ToolResponse{Name: "search", Content: []*genkit.Part{genkit.NewTextPart("first"), genkit.NewTextPart("second")}},
			wantResp: map[string]any{"name": "search", "text": "first\nsecond"},
		},
		{
			name: "text next to a map output",
			resp: &genkit.ToolResponse{
				Name:    "search",
				Output:  map[string]any{"status": "ok"},
				Content: []*genkit.Part{genkit.NewTextPart("found it")},
			},
			wantResp: map[string]any{"status": "ok", "text": "found it"},
		},
		{
			name: "map output with its own text key is wrapped",
			resp: &genkit.ToolResponse{
				Name:    "search",
				Output:  map[string]any{"text": "mine"},
				Content: []*genkit.Part{genkit.NewTextPart("folded")},
			},
			wantResp: map[string]any{"name": "search", "content": map[string]any{"text": "mine"}, "text": "folded"},
		},
		{
			name: "text next to a scalar output",
			resp: &genkit.ToolResponse{
				Name:    "search",
				Output:  "done",
				Content: []*genkit.Part{genkit.NewTextPart("details")},
			},
			wantResp: map[string]any{"name": "search", "content": "done", "text": "details"},
		},
		{
			name: "inline image goes to parts",
			resp: &genkit.ToolResponse{
				Name: "screenshot",
				Content: []*genkit.Part{
					genkit.NewTextPart("the screen"),
					genkit.NewMediaPart("image/png", "data:image/png;base64,"+png),
				},
			},
			wantResp:  map[string]any{"name": "screenshot", "text": "the screen"},
			wantParts: []*genai.FunctionResponsePart{genai.NewFunctionResponsePartFromBytes(pngBytes, "image/png")},
		},
		{
			name: "image URL goes to parts as file data",
			resp: &genkit.ToolResponse{
				Name:    "logo",
				Content: []*genkit.Part{genkit.NewMediaPart("image/png", "https://example.com/logo.png")},
			},
			wantResp:  map[string]any{"name": "logo"},
			wantParts: []*genai.FunctionResponsePart{genai.NewFunctionResponsePartFromURI("https://example.com/logo.png", "image/png")},
		},
		{
			name: "resources, text data URLs and unsupported media fold into text",
			resp: &genkit.ToolResponse{
				Name: "files",
				Content: []*genkit.Part{
					genkit.NewResourcePart("demo://resource/1"),
					genkit.NewMediaPart("text/plain", "data:text/plain,hello%20world"),
					genkit.NewMediaPart("", "data:text/markdown;charset=utf-8;base64,"+base64.StdEncoding.EncodeToString([]byte("# title"))),
					genkit.NewMediaPart("application/gzip", "data:application/gzip;base64,H4sI"),
					genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,"+base64.StdEncoding.EncodeToString(pdfBytes)),
				},
			},
			wantResp: map[string]any{
				"name": "files",
				"text": "Resource: demo://resource/1\nhello world\n# title\n[application/gzip content omitted: not supported by the model]",
			},
			wantParts: []*genai.FunctionResponsePart{genai.NewFunctionResponsePartFromBytes(pdfBytes, "application/pdf")},
		},
		{
			name: "CSV stays a document part",
			resp: &genkit.ToolResponse{
				Name:    "export",
				Content: []*genkit.Part{genkit.NewMediaPart("text/csv", "data:text/csv,a%2Cb")},
			},
			wantResp:  map[string]any{"name": "export"},
			wantParts: []*genai.FunctionResponsePart{genai.NewFunctionResponsePartFromBytes([]byte("a,b"), "text/csv")},
		},
		{
			name: "structured data part folds into text as JSON",
			resp: &genkit.ToolResponse{
				Name:    "lookup",
				Content: []*genkit.Part{genkit.NewDataPart(map[string]any{"id": 7})},
			},
			wantResp: map[string]any{"name": "lookup", "text": `{"id":7}`},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var output map[string]any
			if m, ok := tc.resp.Output.(map[string]any); ok {
				output = maps.Clone(m)
			}
			gp, err := toGeminiPart(genkit.NewToolResponsePart(tc.resp))
			if err != nil {
				t.Fatalf("toGeminiPart() error = %v", err)
			}
			fr := gp.FunctionResponse
			if fr == nil {
				t.Fatal("FunctionResponse = nil")
			}
			if fr.Name != tc.resp.Name {
				t.Errorf("Name = %q, want %q", fr.Name, tc.resp.Name)
			}
			if !reflect.DeepEqual(fr.Response, tc.wantResp) {
				t.Errorf("Response = %#v, want %#v", fr.Response, tc.wantResp)
			}
			if !reflect.DeepEqual(fr.Parts, tc.wantParts) {
				t.Errorf("Parts = %#v, want %#v", fr.Parts, tc.wantParts)
			}
			if output != nil && !reflect.DeepEqual(tc.resp.Output, output) {
				t.Errorf("tool output changed to %#v, want it left as %#v", tc.resp.Output, output)
			}
		})
	}
}

func TestToGeminiParts_SimpleToolResponse(t *testing.T) {
	// Create a simple tool response (no content)
	toolResp := &genkit.ToolResponse{
		Name:   "search",
		Output: map[string]any{"result": "foo"},
	}

	part := genkit.NewToolResponsePart(toolResp)

	geminiParts, err := toGeminiParts([]*genkit.Part{part})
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

	if _, err := toGeminiPart(genkit.NewCustomPart(map[string]any{"other": 1})); err == nil {
		t.Error("toGeminiPart(unknown custom part) error = nil, want it rejected")
	}
}

// A history from an Interactions model goes to a generateContent model: the
// steps the server ran itself are left out, and code execution goes as the
// generateContent parts it also carries.
func TestToGeminiPartsSkipsInteractionSteps(t *testing.T) {
	search := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "google_search", Ref: "s1", ProviderExecuted: true})
	search.Metadata = map[string]any{interactionStepKey: map[string]any{"type": "google_search_call", "id": "s1"}}
	code := newExecutableCodePart("python", "print(1)")
	code.Metadata = map[string]any{interactionStepKey: map[string]any{"type": "code_execution_call", "id": "c1"}}

	got, err := toGeminiParts([]*genkit.Part{search, genkit.NewTextPart("found"), code})
	if err != nil {
		t.Fatalf("toGeminiParts() error = %v", err)
	}
	if len(got) != 2 || got[0].Text != "found" || got[1].ExecutableCode == nil {
		t.Errorf("toGeminiParts() = %+v, want the text and the executable code", got)
	}
}

// TestThoughtSignatureRoundTrip tests that thought signatures are properly preserved
// when converting between Genkit and Gemini part formats.
func TestThoughtSignatureRoundTrip(t *testing.T) {
	testSignature := []byte("test-thought-signature-abc123")

	t.Run("text part preserves signature", func(t *testing.T) {
		// Create a Genkit text part with a signature
		genkitPart := genkit.NewTextPart("Hello world")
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
		// Create a Genkit reasoning part (signature is base64-encoded on Part.Signature)
		genkitPart := genkit.NewReasoningPart("I'm thinking about this...", encodeThoughtSignature(testSignature))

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
		genkitPart := genkit.NewToolRequestPart(&genkit.ToolRequest{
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
		genkitPart := genkit.NewToolResponsePart(&genkit.ToolResponse{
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
		genkitPart := genkit.NewToolResponsePart(&genkit.ToolResponse{
			Name:   "generateImage",
			Output: map[string]any{"status": "success"},
			Content: []*genkit.Part{
				genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="),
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
		if got := string(partSignatureBytes(part)); got != string(testSignature) {
			t.Errorf("signature mismatch: got %q (raw %q), want %q", got, part.Signature, testSignature)
		}
		if part.Metadata != nil {
			t.Errorf("expected nil Metadata, got %v", part.Metadata)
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
		if got := string(partSignatureBytes(part)); got != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", got, testSignature)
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
		if got := string(partSignatureBytes(part)); got != string(testSignature) {
			t.Errorf("signature mismatch: got %q, want %q", got, testSignature)
		}
	})
}

// TestTranslateCandidateMultiFieldPart verifies that a single genai.Part with
// multiple populated fields (e.g. text alongside InlineData, as returned by
// image-generation models like Nano Banana 2) is split into separate genkit.Parts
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
		if got := string(partSignatureBytes(resp.Message.Content[0])); got != string(testSignature) {
			t.Errorf("expected signature on first part, got %q", got)
		}
		if resp.Message.Content[1].Signature != "" {
			t.Errorf("did not expect signature on second part, got %q", resp.Message.Content[1].Signature)
		}
	})
}

func TestServerSideToolCallRoundTrip(t *testing.T) {
	candidate := &genai.Candidate{
		FinishReason: genai.FinishReasonStop,
		Content: &genai.Content{
			Role: "model",
			Parts: []*genai.Part{
				{ToolCall: &genai.ToolCall{ID: "tc-1", ToolType: genai.ToolTypeGoogleSearchWeb, Args: map[string]any{"query": "genkit"}}},
				{ToolResponse: &genai.ToolResponse{ID: "tc-1", ToolType: genai.ToolTypeGoogleSearchWeb, Response: map[string]any{"results": []any{"genkit.dev"}}}},
				{Text: "Found it."},
			},
		},
	}

	resp, err := translateCandidate(candidate)
	if err != nil {
		t.Fatalf("translateCandidate failed: %v", err)
	}
	if len(resp.Message.Content) != 3 {
		t.Fatalf("len(content) = %d, want 3", len(resp.Message.Content))
	}
	if !resp.Message.Content[0].ToolRequest.IsProviderExecuted() {
		t.Fatalf("content[0] = %+v, want provider-executed tool request", resp.Message.Content[0])
	}
	if !resp.Message.Content[1].ToolResponse.IsProviderExecuted() {
		t.Fatalf("content[1] = %+v, want provider-executed tool response", resp.Message.Content[1])
	}
	if len(resp.ToolRequests()) != 0 {
		t.Errorf("ToolRequests() = %v, want empty for server-side tool call", resp.ToolRequests())
	}

	// Same-provider replay round-trips ToolCall and ToolResponse.
	resp.Message.Model = "googlegenai/gemini-4-neon"
	contents, err := toGeminiContentsForProvider([]*genkit.Message{resp.Message}, provider)
	if err != nil {
		t.Fatalf("toGeminiContentsForProvider(same) error = %v", err)
	}
	if len(contents) != 1 || len(contents[0].Parts) != 3 || contents[0].Parts[0].ToolCall == nil || contents[0].Parts[1].ToolResponse == nil {
		t.Fatalf("same-provider replay parts = %+v, want ToolCall, ToolResponse, Text", contents)
	}

	// Cross-provider replay drops foreign server-side tool steps.
	resp.Message.Model = "anthropic/claude-opus-4-6"
	contents, err = toGeminiContentsForProvider([]*genkit.Message{resp.Message}, provider)
	if err != nil {
		t.Fatalf("toGeminiContentsForProvider(foreign) error = %v", err)
	}
	if len(contents) != 1 || len(contents[0].Parts) != 1 || contents[0].Parts[0].Text != "Found it." {
		t.Fatalf("foreign-provider replay parts = %+v, want only text", contents)
	}
}

func TestCrossProviderThoughtSignatures(t *testing.T) {
	sig := encodeThoughtSignature([]byte("gemini-sig"))
	fcPart := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "getWeather", Ref: "c1", Input: map[string]any{"city": "NYC"}})
	fcPart.Signature = sig

	msgs := []*genkit.Message{
		genkit.NewUserTextMessage("weather?"),
		{
			Role:  genkit.RoleModel,
			Model: "anthropic/claude-opus-4-6",
			Content: []*genkit.Part{
				genkit.NewReasoningPart("", "not-valid-base64!!!"),
				genkit.NewReasoningPart("thinking", "not-valid-base64!!!"),
				fcPart,
			},
		},
	}

	// Foreign provider (anthropic -> googlegenai): strips foreign signature, drops
	// signature-only reasoning, and injects skip_thought_signature_validator on
	// the current-turn function call.
	contents, err := toGeminiContentsForProvider(msgs, provider)
	if err != nil {
		t.Fatalf("toGeminiContentsForProvider error = %v", err)
	}
	modelParts := contents[1].Parts
	if len(modelParts) != 2 {
		t.Fatalf("got %d model parts, want 2 (reasoning + functionCall)", len(modelParts))
	}
	if len(modelParts[0].ThoughtSignature) != 0 {
		t.Errorf("foreign reasoning kept signature %q, want stripped", modelParts[0].ThoughtSignature)
	}
	if string(modelParts[1].ThoughtSignature) != string(skipThoughtSignatureValidator) {
		t.Errorf("foreign functionCall signature = %q, want %q", modelParts[1].ThoughtSignature, skipThoughtSignatureValidator)
	}

	// Same provider, different model (googlegenai/gemini-4-neon -> googlegenai):
	// preserves thought signature unchanged.
	msgs[1].Model = "googlegenai/gemini-4-neon"
	contents, err = toGeminiContentsForProvider(msgs, provider)
	if err != nil {
		t.Fatalf("toGeminiContentsForProvider(same) error = %v", err)
	}
	if got := string(contents[1].Parts[2].ThoughtSignature); got != "gemini-sig" {
		t.Errorf("same-provider functionCall signature = %q, want %q", got, "gemini-sig")
	}

	// Shared "vertexai" namespace: Vertex Claude (Model Garden) sent to Vertex
	// Gemini must be treated as foreign, dropping Claude's redactedThinking
	// custom part, stripping its signature, and injecting the skip sentinel.
	vertexClaudeMsgs := []*genkit.Message{
		genkit.NewUserTextMessage("weather?"),
		{
			Role:  genkit.RoleModel,
			Model: "vertexai/claude-opus-4-6",
			Content: []*genkit.Part{
				genkit.NewCustomPart(map[string]any{"redactedThinking": "opaque"}),
				genkit.NewReasoningPart("thinking", "Y2xhdWRlLXNpZw=="),
				fcPart,
			},
		},
	}
	contents, err = toGeminiContentsForProvider(vertexClaudeMsgs, "vertexai")
	if err != nil {
		t.Fatalf("toGeminiContentsForProvider(vertex claude -> vertex gemini) error = %v", err)
	}
	if len(contents[1].Parts) != 2 {
		t.Fatalf("got %d model parts, want 2 (redactedThinking custom part dropped)", len(contents[1].Parts))
	}
	if len(contents[1].Parts[0].ThoughtSignature) != 0 {
		t.Errorf("vertex claude reasoning kept signature %q, want stripped", contents[1].Parts[0].ThoughtSignature)
	}
	if string(contents[1].Parts[1].ThoughtSignature) != string(skipThoughtSignatureValidator) {
		t.Errorf("vertex claude functionCall signature = %q, want %q", contents[1].Parts[1].ThoughtSignature, skipThoughtSignatureValidator)
	}

	// Same provider on vertexai (vertexai/gemini-* -> vertexai): preserves signature.
	vertexGeminiMsgs := []*genkit.Message{
		genkit.NewUserTextMessage("weather?"),
		{
			Role:    genkit.RoleModel,
			Model:   "vertexai/gemini-4-neon",
			Content: []*genkit.Part{fcPart},
		},
	}
	contents, err = toGeminiContentsForProvider(vertexGeminiMsgs, "vertexai")
	if err != nil {
		t.Fatalf("toGeminiContentsForProvider(vertex gemini -> vertex gemini) error = %v", err)
	}
	if got := string(contents[1].Parts[0].ThoughtSignature); got != "gemini-sig" {
		t.Errorf("vertex gemini functionCall signature = %q, want %q", got, "gemini-sig")
	}
}

// TestFinishReasonMapping tests the mapping of Gemini finish reasons to Genkit finish reasons.
func TestFinishReasonMapping(t *testing.T) {
	testCases := []struct {
		name           string
		geminiReason   genai.FinishReason
		expectedReason genkit.FinishReason
	}{
		{"stop", genai.FinishReasonStop, genkit.FinishReasonStop},
		{"max tokens", genai.FinishReasonMaxTokens, genkit.FinishReasonLength},
		{"safety", genai.FinishReasonSafety, genkit.FinishReasonBlocked},
		{"recitation", genai.FinishReasonRecitation, genkit.FinishReasonBlocked},
		{"language", genai.FinishReasonLanguage, genkit.FinishReasonBlocked},
		{"blocklist", genai.FinishReasonBlocklist, genkit.FinishReasonBlocked},
		{"prohibited content", genai.FinishReasonProhibitedContent, genkit.FinishReasonBlocked},
		{"spii", genai.FinishReasonSPII, genkit.FinishReasonBlocked},
		{"image safety", genai.FinishReasonImageSafety, genkit.FinishReasonBlocked},
		{"image prohibited content", genai.FinishReasonImageProhibitedContent, genkit.FinishReasonBlocked},
		{"image recitation", genai.FinishReasonImageRecitation, genkit.FinishReasonBlocked},
		{"malformed function call", genai.FinishReasonMalformedFunctionCall, genkit.FinishReasonOther},
		{"unexpected tool call", genai.FinishReasonUnexpectedToolCall, genkit.FinishReasonOther},
		{"no image", genai.FinishReasonNoImage, genkit.FinishReasonOther},
		{"image other", genai.FinishReasonImageOther, genkit.FinishReasonOther},
		{"other", genai.FinishReasonOther, genkit.FinishReasonOther},
		{"missing thought signature", "MISSING_THOUGHT_SIGNATURE", genkit.FinishReasonOther},
		{"unknown reason", "SOME_FUTURE_REASON", genkit.FinishReasonUnknown},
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
		role genkit.Role
		want string
	}{
		{"user", genkit.RoleUser, "user"},
		{"model", genkit.RoleModel, "model"},
		{"tool maps to user", genkit.RoleTool, "user"},
		{"unknown defaults to user", genkit.Role("something"), "user"},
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
	input := &genkit.ModelRequest{
		Messages: []*genkit.Message{
			{Role: genkit.RoleSystem, Content: []*genkit.Part{genkit.NewTextPart("you are helpful")}},
			{Role: genkit.RoleUser, Content: []*genkit.Part{genkit.NewTextPart("hello")}},
			{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "myTool", Input: map[string]any{"Test": "x"}})}},
			{Role: genkit.RoleTool, Content: []*genkit.Part{genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "myTool", Output: "result"})}},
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
		req := &genkit.ModelRequest{
			Config:   caller,
			Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewTextPart("hi"))},
		}
		if _, err := toGeminiRequestFromRaw(req, "googlegenai/gemini-3.1-flash-tts-preview"); err != nil {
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
		req := &genkit.ModelRequest{
			Config:   caller,
			Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewTextPart("hi"))},
			Tools: []*genkit.ToolDefinition{{
				Name:        "myTool",
				Description: "this is a dummy tool",
				InputSchema: map[string]any{"type": "object"},
			}},
		}
		if _, err := toGeminiRequestFromRaw(req); err != nil {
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
		req := &genkit.ModelRequest{
			Config:     caller,
			Messages:   []*genkit.Message{genkit.NewUserMessage(genkit.NewTextPart("hi"))},
			ToolChoice: genkit.ToolChoiceRequired,
			Tools: []*genkit.ToolDefinition{{
				Name:        "myTool",
				Description: "this is a dummy tool",
				InputSchema: map[string]any{"type": "object"},
			}},
		}
		got, err := toGeminiRequestFromRaw(req)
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
	if r.FinishReason != genkit.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, genkit.FinishReasonBlocked)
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
	if r.Message.Role != genkit.RoleModel {
		t.Errorf("Message.Role = %q, want %q", r.Message.Role, genkit.RoleModel)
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
	if r.FinishReason != genkit.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, genkit.FinishReasonBlocked)
	}
	if r.FinishMessage == "" {
		t.Error("FinishMessage is empty, want a block explanation")
	}
	if r.Message == nil {
		t.Fatal("Message = nil, want an empty model message")
	}
	if _, ok := r.Raw.(map[string]any)["promptFeedback"]; !ok {
		t.Error("Raw[promptFeedback] missing")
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

func TestTranslateCandidateMetadata(t *testing.T) {
	t.Run("promotes grounding, urlContext, citations, and safetyRatings", func(t *testing.T) {
		grounding := &genai.GroundingMetadata{
			WebSearchQueries: []string{"weather in Toronto"},
			GroundingChunks: []*genai.GroundingChunk{{
				Web: &genai.GroundingChunkWeb{URI: "https://example.com", Title: "example.com"},
			}},
		}
		urlContext := &genai.URLContextMetadata{
			URLMetadata: []*genai.URLMetadata{{
				RetrievedURL:       "https://example.com",
				URLRetrievalStatus: genai.URLRetrievalStatusSuccess,
			}},
		}
		citations := []*genai.Citation{{
			StartIndex: 0,
			EndIndex:   10,
			URI:        "https://example.com/source",
		}}
		ratings := []*genai.SafetyRating{{
			Category:    genai.HarmCategoryHarassment,
			Probability: genai.HarmProbabilityNegligible,
		}}

		r, err := translateCandidate(&genai.Candidate{
			Content:            &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hello"}}},
			FinishReason:       genai.FinishReasonStop,
			GroundingMetadata:  grounding,
			URLContextMetadata: urlContext,
			CitationMetadata:   &genai.CitationMetadata{Citations: citations},
			SafetyRatings:      ratings,
		})
		if err != nil {
			t.Fatalf("translateCandidate: %v", err)
		}
		if r.Message.Metadata["grounding"] != grounding {
			t.Errorf("metadata[grounding] = %#v, want %#v", r.Message.Metadata["grounding"], grounding)
		}
		if r.Message.Metadata["urlContext"] != urlContext {
			t.Errorf("metadata[urlContext] = %#v, want %#v", r.Message.Metadata["urlContext"], urlContext)
		}
		if got, ok := r.Message.Metadata["citations"].([]*genai.Citation); !ok || len(got) != 1 || got[0].URI != "https://example.com/source" {
			t.Errorf("metadata[citations] = %#v, want %#v", r.Message.Metadata["citations"], citations)
		}
		if got, ok := r.Message.Metadata["safetyRatings"].([]*genai.SafetyRating); !ok || len(got) != 1 || got[0].Category != genai.HarmCategoryHarassment {
			t.Errorf("metadata[safetyRatings] = %#v, want %#v", r.Message.Metadata["safetyRatings"], ratings)
		}
	})

	t.Run("omits empty metadata objects and leaves Metadata nil", func(t *testing.T) {
		r, err := translateCandidate(&genai.Candidate{
			Content:            &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hello"}}},
			FinishReason:       genai.FinishReasonStop,
			GroundingMetadata:  &genai.GroundingMetadata{},
			URLContextMetadata: &genai.URLContextMetadata{URLMetadata: []*genai.URLMetadata{}},
			CitationMetadata:   &genai.CitationMetadata{Citations: []*genai.Citation{}},
			SafetyRatings:      []*genai.SafetyRating{},
		})
		if err != nil {
			t.Fatalf("translateCandidate: %v", err)
		}
		if r.Message.Metadata != nil {
			t.Errorf("Message.Metadata = %#v, want nil", r.Message.Metadata)
		}
	})

	t.Run("attaches safetyRatings on contentless blocked candidate", func(t *testing.T) {
		r, err := translateCandidate(&genai.Candidate{
			FinishReason: genai.FinishReasonSafety,
			SafetyRatings: []*genai.SafetyRating{{
				Category:    genai.HarmCategoryHateSpeech,
				Probability: genai.HarmProbabilityHigh,
				Blocked:     true,
			}},
		})
		if err != nil {
			t.Fatalf("translateCandidate: %v", err)
		}
		if got, ok := r.Message.Metadata["safetyRatings"].([]*genai.SafetyRating); !ok || len(got) != 1 || !got[0].Blocked {
			t.Errorf("metadata[safetyRatings] = %#v, want blocked rating", r.Message.Metadata["safetyRatings"])
		}
	})
}

func TestMergeCandidateMetadata(t *testing.T) {
	dst := &genai.Candidate{}

	mergeCandidateMetadata(dst, &genai.Candidate{
		SafetyRatings: []*genai.SafetyRating{{Category: genai.HarmCategoryHateSpeech}},
		CitationMetadata: &genai.CitationMetadata{
			Citations: []*genai.Citation{{URI: "https://one.example"}},
		},
		URLContextMetadata: &genai.URLContextMetadata{
			URLMetadata: []*genai.URLMetadata{{RetrievedURL: "https://one.example"}},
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
		URLContextMetadata: &genai.URLContextMetadata{
			URLMetadata: []*genai.URLMetadata{{RetrievedURL: "https://two.example"}},
		},
	})
	// An empty groundingMetadata or urlContextMetadata on a later chunk must
	// not clobber earlier values.
	mergeCandidateMetadata(dst, &genai.Candidate{
		GroundingMetadata:  &genai.GroundingMetadata{},
		URLContextMetadata: &genai.URLContextMetadata{},
	})

	if dst.FinishReason != genai.FinishReasonStop {
		t.Errorf("FinishReason = %q, want STOP", dst.FinishReason)
	}
	if dst.GroundingMetadata == nil || len(dst.GroundingMetadata.WebSearchQueries) != 1 {
		t.Errorf("GroundingMetadata = %+v, want web search queries preserved", dst.GroundingMetadata)
	}
	// Citations and URL context metadata accumulate; safety ratings take the latest chunk's values.
	if got := len(dst.CitationMetadata.Citations); got != 2 {
		t.Errorf("Citations count = %d, want 2", got)
	}
	if dst.URLContextMetadata == nil || len(dst.URLContextMetadata.URLMetadata) != 2 {
		t.Errorf("URLContextMetadata = %+v, want 2 URLs accumulated", dst.URLContextMetadata)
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

func streamInput() *genkit.ModelRequest {
	return &genkit.ModelRequest{
		Messages: []*genkit.Message{
			{Role: genkit.RoleUser, Content: []*genkit.Part{genkit.NewTextPart("hi")}},
		},
	}
}

// TestTranslateResponseUsage pins how Gemini's usage maps onto the
// [genkit.GenerationUsage] convention. Gemini counts thinking apart from the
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
			want := genkit.GenerationUsage{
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
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"hello "}]},"urlContextMetadata":{"urlMetadata":[{"retrievedUrl":"https://one.example","urlRetrievalStatus":"URL_RETRIEVAL_STATUS_SUCCESS"}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"world"}]},"finishReason":"STOP","groundingMetadata":{"webSearchQueries":["genkit"]},"urlContextMetadata":{"urlMetadata":[{"retrievedUrl":"https://two.example","urlRetrievalStatus":"URL_RETRIEVAL_STATUS_SUCCESS"}]},"safetyRatings":[{"category":"HARM_CATEGORY_HATE_SPEECH","probability":"NEGLIGIBLE"}]}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}`,
	))
	defer srv.Close()
	client := newTestClient(t, srv.URL)

	var streamed []*genkit.Part
	cb := func(ctx context.Context, c *genkit.ModelResponseChunk) error {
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
	if r.FinishReason != genkit.FinishReasonStop {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, genkit.FinishReasonStop)
	}
	if r.Usage == nil || r.Usage.TotalTokens != 3 {
		t.Errorf("Usage = %+v, want total tokens 3", r.Usage)
	}

	cands, ok := r.Raw.(map[string]any)["candidates"].([]*genai.Candidate)
	if !ok || len(cands) != 1 {
		t.Fatalf("Raw[candidates] = %#v, want one candidate", r.Raw)
	}
	if cands[0].GroundingMetadata == nil || len(cands[0].GroundingMetadata.WebSearchQueries) != 1 {
		t.Errorf("GroundingMetadata = %+v, want web search queries preserved across the stream", cands[0].GroundingMetadata)
	}
	if len(cands[0].SafetyRatings) != 1 {
		t.Errorf("SafetyRatings = %+v, want ratings preserved across the stream", cands[0].SafetyRatings)
	}

	// Streamed metadata is also promoted onto Message.Metadata.
	if g, ok := r.Message.Metadata["grounding"].(*genai.GroundingMetadata); !ok || len(g.WebSearchQueries) != 1 {
		t.Errorf("Message.Metadata[grounding] = %#v, want grounding metadata", r.Message.Metadata["grounding"])
	}
	if uc, ok := r.Message.Metadata["urlContext"].(*genai.URLContextMetadata); !ok || len(uc.URLMetadata) != 2 {
		t.Errorf("Message.Metadata[urlContext] = %#v, want 2 URLs merged across stream", r.Message.Metadata["urlContext"])
	}
	if sr, ok := r.Message.Metadata["safetyRatings"].([]*genai.SafetyRating); !ok || len(sr) != 1 {
		t.Errorf("Message.Metadata[safetyRatings] = %#v, want safety ratings", r.Message.Metadata["safetyRatings"])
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

	cb := func(ctx context.Context, c *genkit.ModelResponseChunk) error { return nil }
	r, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}

	type part struct {
		Kind      genkit.PartKind
		Text      string
		Signature string
	}
	var got []part
	for _, p := range r.Message.Content {
		text := p.Text
		if p.IsReasoning() {
			text = p.Reasoning
		}
		got = append(got, part{p.Kind, text, string(partSignatureBytes(p))})
	}
	want := []part{
		{genkit.PartReasoning, "plan more", ""},
		{genkit.PartText, "In Go, type parameters use [].", ""},
		{genkit.PartText, "", "sig1"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Message.Content = %+v, want %+v", got, want)
	}
}

func TestGenerateStreamEmptyStream(t *testing.T) {
	srv := httptest.NewServer(sseHandler())
	defer srv.Close()
	client := newTestClient(t, srv.URL)

	cb := func(ctx context.Context, c *genkit.ModelResponseChunk) error { return nil }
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
	cb := func(context.Context, *genkit.ModelResponseChunk) error {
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
	cb := func(ctx context.Context, c *genkit.ModelResponseChunk) error {
		streamed++
		return nil
	}
	r, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if r.FinishReason != genkit.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, genkit.FinishReasonBlocked)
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

	cb := func(ctx context.Context, c *genkit.ModelResponseChunk) error { return nil }
	r, err := generate(context.Background(), client, "gemini-flash-latest", streamInput(), &genai.GenerateContentConfig{}, cb)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if r.FinishReason != genkit.FinishReasonBlocked {
		t.Errorf("FinishReason = %q, want %q", r.FinishReason, genkit.FinishReasonBlocked)
	}
	if got := r.Text(); got != "so far" {
		t.Errorf("Text() = %q, want %q", got, "so far")
	}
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

// TestGenerateNoMessages keeps the plain empty-request rejection, which the
// cache placeholder above must not swallow.
func TestGenerateNoMessages(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("generate should have failed before reaching the API")
	}))
	defer srv.Close()

	_, err := generate(context.Background(), newTestClient(t, srv.URL), "gemini-2.5-flash", &genkit.ModelRequest{}, &genai.GenerateContentConfig{}, nil)
	if err == nil {
		t.Fatal("generate = nil error, want an error for a request with no messages")
	}
}

func TestToGeminiRequestResponseModalities(t *testing.T) {
	req := func(config any) *genkit.ModelRequest {
		return &genkit.ModelRequest{
			Config:   config,
			Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewTextPart("draw a cat"))},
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
			gcc, err := toGeminiRequestFromRaw(req(tt.config), tt.model)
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
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(
		genkit.NewTextPart("Is it damaged?"), genkit.NewMediaPart("image/png", srv.URL+"/photo.png"))}}
	for _, id := range []string{"gemini-decision-1", "models/gemini-decision-1"} {
		m := newModel(client, id, getModelOptions(id, genai.BackendGeminiAPI), false)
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
	m := newModel(vertex, "gemini-decision-1", getModelOptions("gemini-decision-1", genai.BackendVertexAI), false)
	if _, err := m.Generate(t.Context(), req, nil); !errors.Is(err, status.ErrInvalidArgument) || strings.Contains(err.Error(), "systemonex") {
		t.Errorf("vertexai: error = %v, want INVALID_ARGUMENT that names no plugin", err)
	}
}
