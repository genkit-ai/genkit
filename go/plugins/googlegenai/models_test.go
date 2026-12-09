// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"slices"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

// hitUnknownModelFallback reports whether GetModelOptions fell through to the
// unknown-model fallback instead of matching a curated map entry.
func hitUnknownModelFallback(opts genkit.ModelOptions, name string) bool {
	return strings.HasSuffix(opts.Label, name)
}

// TestCuratedCatalogInvariants holds every model listed for Google AI or
// Vertex AI to the same contract: known classification, curated label (not the
// unknown-model fallback), non-nil supports, and a config schema.
func TestCuratedCatalogInvariants(t *testing.T) {
	t.Parallel()

	backends := map[string][]string{
		googleAIProvider: googleAIModels,
		vertexAIProvider: vertexAIModels,
	}
	for provider, names := range backends {
		for _, name := range names {
			if got := ClassifyModel(name); got == ModelTypeUnknown {
				t.Errorf("%s/%s: ClassifyModel = ModelTypeUnknown", provider, name)
			}
			opts := GetModelOptions(name, provider)
			if hitUnknownModelFallback(opts, name) {
				t.Errorf("%s/%s: Label = %q, hit unknown-model fallback", provider, name, opts.Label)
			}
			if opts.Supports == nil {
				t.Errorf("%s/%s: Supports is nil", provider, name)
			}
			if opts.ConfigSchema == nil {
				t.Errorf("%s/%s: ConfigSchema is nil", provider, name)
			}
		}
	}

	// Every curated entry in supportedGeminiModels must be registered by at
	// least one backend so dead entries cannot accumulate.
	for name := range supportedGeminiModels {
		if !slices.Contains(googleAIModels, name) && !slices.Contains(vertexAIModels, name) {
			t.Errorf("supportedGeminiModels entry %q is not listed in googleAIModels or vertexAIModels", name)
		}
	}
}

// No Imagen model is curated now that every backend has retired them, but an
// Imagen ID still resolves through the generic Imagen path with its config
// schema, so code that names one keeps compiling and gets the provider's own
// answer.
func TestImagenModelOptions(t *testing.T) {
	t.Parallel()
	const name = "imagen-4.0-generate-001"
	if got := ClassifyModel(name); got != ModelTypeImagen {
		t.Fatalf("ClassifyModel(%q) = %v, want %v", name, got, ModelTypeImagen)
	}
	opts := GetModelOptions(name, googleAIProvider)
	if opts.Supports != &Media {
		t.Errorf("supports = %#v, want Media", opts.Supports)
	}
	if opts.ConfigSchema == nil {
		t.Error("ConfigSchema should be populated for an Imagen model")
	}
}

// TestGeminiEmbedding2Registered verifies the embedder resolves via the embedder
// path (taking precedence over the "gemini" prefix) with multimodal input.
func TestGeminiEmbedding2Registered(t *testing.T) {
	t.Parallel()
	if got := ClassifyModel(geminiEmbedding2); got != ModelTypeEmbedder {
		t.Errorf("ClassifyModel(%q) = %v, want ModelTypeEmbedder", geminiEmbedding2, got)
	}

	opts := GetEmbedderOptions(geminiEmbedding2, googleAIProvider)
	if opts.Dimensions != 3072 {
		t.Errorf("GetEmbedderOptions(%q).Dimensions = %d, want 3072", geminiEmbedding2, opts.Dimensions)
	}
	if opts.Supports == nil {
		t.Fatalf("GetEmbedderOptions(%q): Supports is nil", geminiEmbedding2)
	}
	for _, want := range []string{"text", "image", "video"} {
		if !slices.Contains(opts.Supports.Input, want) {
			t.Errorf("GetEmbedderOptions(%q): Input missing %q, got %v", geminiEmbedding2, want, opts.Supports.Input)
		}
	}
}
