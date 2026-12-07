// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"testing"

	"github.com/firebase/genkit/go/ai"
)

// ttsModels are the dedicated text-to-speech models the plugin registers.
var ttsModels = []string{
	gemini25FlashPreviewTTS,
	gemini25ProPreviewTTS,
	gemini25FlashTTS,
	gemini25ProTTS,
	gemini25FlashLitePreviewTTS,
	gemini31FlashTTSPreview,
	gemini38FlashTTS,
	gemini38FlashLiteTTS,
}

// The two backends spell the 2.5 TTS models differently: Google AI uses the
// -preview- infix, Vertex AI does not. gemini-3.1-flash-tts-preview and the
// 3.8 TTS pair are served under one ID by both.
var (
	googleAIOnlyTTSModels = []string{
		gemini25FlashPreviewTTS,
		gemini25ProPreviewTTS,
	}

	vertexAIOnlyTTSModels = []string{
		gemini25FlashTTS,
		gemini25ProTTS,
		gemini25FlashLitePreviewTTS,
	}
)

func TestTTSModelClassification(t *testing.T) {
	t.Parallel()

	// TTS models keep the "gemini" prefix, so they classify as regular Gemini
	// models and reuse the standard content-generation action path.
	for _, name := range ttsModels {
		if mt := ClassifyModel(name); mt != ModelTypeGemini {
			t.Errorf("ClassifyModel(%q) = %v, want ModelTypeGemini", name, mt)
		}
	}
}

func TestTTSModelOptions(t *testing.T) {
	t.Parallel()

	for _, name := range ttsModels {
		t.Run(name, func(t *testing.T) {
			opts := GetModelOptions(name, googleAIProvider)
			if opts.Supports == nil {
				t.Fatal("Supports is nil")
			}
			if opts.Supports != &TTSSupports {
				t.Errorf("Supports = %p, want &TTSSupports (%p)", opts.Supports, &TTSSupports)
			}
			// TTS models emit audio, declared with the shared "media" output
			// token (matching Imagen/Veo), and do not converse or call tools.
			if got := opts.Supports.Output; len(got) != 1 || got[0] != "media" {
				t.Errorf("Output = %v, want [media]", got)
			}
			if opts.Supports.Tools {
				t.Error("Tools = true, want false")
			}
			if opts.Supports.Multiturn {
				t.Error("Multiturn = true, want false")
			}
			if opts.Supports.Media {
				t.Error("Media = true, want false")
			}
			if opts.Stage != ai.ModelStageStable {
				t.Errorf("Stage = %v, want Stable", opts.Stage)
			}
			// ConfigSchema falls back to GenerateContentConfig, which carries the
			// speechConfig field used to select voices.
			if opts.ConfigSchema == nil {
				t.Error("ConfigSchema is nil, want GenerateContentConfig schema")
			}
		})
	}
}

func TestTTSModelsPerBackend(t *testing.T) {
	t.Parallel()

	googleModels, err := listModels(googleAIProvider)
	if err != nil {
		t.Fatalf("listModels(googleAI) error = %v", err)
	}
	vertexModels, err := listModels(vertexAIProvider)
	if err != nil {
		t.Fatalf("listModels(vertexAI) error = %v", err)
	}

	for _, name := range googleAIOnlyTTSModels {
		if _, ok := googleModels[name]; !ok {
			t.Errorf("Google AI model list is missing TTS model %q", name)
		}
		if _, ok := vertexModels[name]; ok {
			t.Errorf("Vertex AI model list unexpectedly includes Google AI TTS name %q", name)
		}
	}

	for _, name := range vertexAIOnlyTTSModels {
		if _, ok := vertexModels[name]; !ok {
			t.Errorf("Vertex AI model list is missing TTS model %q", name)
		}
		if _, ok := googleModels[name]; ok {
			t.Errorf("Google AI model list unexpectedly includes Vertex AI TTS name %q", name)
		}
	}

	// gemini-3.1-flash-tts-preview and the 3.8 TTS pair are the TTS models
	// both backends serve under the same ID.
	for _, name := range []string{gemini31FlashTTSPreview, gemini38FlashTTS, gemini38FlashLiteTTS} {
		for _, models := range []map[string]ai.ModelOptions{googleModels, vertexModels} {
			if _, ok := models[name]; !ok {
				t.Errorf("model list is missing TTS model %q", name)
			}
		}
	}
}
