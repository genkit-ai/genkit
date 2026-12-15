// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"genkit.dev/genkit/v2"
	"google.golang.org/genai"
)

// hitUnknownModelFallback reports whether getModelOptions fell through to the
// unknown-model fallback instead of matching a curated map entry.
func hitUnknownModelFallback(opts genkit.ModelOptions, name string) bool {
	return strings.HasSuffix(opts.Label, name)
}

// TestCuratedCatalogInvariants holds every model listed for Google AI or
// Vertex AI to the same contract: known classification, curated label (not the
// unknown-model fallback), non-nil supports, and a config schema.
func TestCuratedCatalogInvariants(t *testing.T) {
	t.Parallel()

	backends := map[genai.Backend][]string{
		genai.BackendGeminiAPI: googleAIModels,
		genai.BackendVertexAI:  vertexAIModels,
	}
	for backend, names := range backends {
		for _, name := range names {
			if got := ClassifyModel(name); got == ModelTypeUnknown {
				t.Errorf("%v/%s: ClassifyModel = ModelTypeUnknown", backend, name)
			}
			opts := getModelOptions(name, backend)
			if hitUnknownModelFallback(opts, name) {
				t.Errorf("%v/%s: Label = %q, hit unknown-model fallback", backend, name, opts.Label)
			}
			if opts.Supports == nil {
				t.Errorf("%v/%s: Supports is nil", backend, name)
			}
			if opts.ConfigSchema == nil {
				t.Errorf("%v/%s: ConfigSchema is nil", backend, name)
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

	// Gemini 2.5 Pro and Flash are deprecated (server routes them to newer models);
	// Flash Lite and Flash Image are legacy.
	wantStages := map[string]genkit.ModelStage{
		gemini25Pro:        genkit.ModelStageDeprecated,
		gemini25Flash:      genkit.ModelStageDeprecated,
		gemini25FlashLite:  genkit.ModelStageLegacy,
		gemini25FlashImage: genkit.ModelStageLegacy,
		gemini4Neon:        genkit.ModelStageStable,
		geminiOmni12Flash:  genkit.ModelStageStable,
	}
	for name, want := range wantStages {
		if got := getModelOptions(name, genai.BackendGeminiAPI).Stage; got != want {
			t.Errorf("%s Stage = %q, want %q", name, got, want)
		}
	}
}

// crossBackendGeminiModels are the multimodal Gemini models both backends
// document. The lists differ on purpose elsewhere (TTS and Veo IDs, Omni
// preview naming), so parity is pinned per model rather than list-wide.
var crossBackendGeminiModels = []string{
	gemini4Carbon,
	gemini4Neon,
	gemini4Hydrogen,
	gemini4Argon,
	gemini38Flash,
	gemini37Flash,
	gemini36Flash,
	gemini35Flash,
	gemini35FlashLite,
	gemini31ProPreview,
	gemini31FlashLite,
	gemini31FlashImage,
	gemini31FlashLiteImage,
	gemini3ProImage,
	geminiOmni12Flash,
}

// TestCrossBackendGeminiModels pins that each model stays registered on both
// backends with multimodal supports, so dropping one from a single list fails.
func TestCrossBackendGeminiModels(t *testing.T) {
	t.Parallel()
	for _, name := range crossBackendGeminiModels {
		if got := ClassifyModel(name); got != ModelTypeGemini {
			t.Errorf("ClassifyModel(%q) = %v, want ModelTypeGemini", name, got)
		}
		for backend, names := range map[genai.Backend][]string{
			genai.BackendGeminiAPI: googleAIModels,
			genai.BackendVertexAI:  vertexAIModels,
		} {
			if !slices.Contains(names, name) {
				t.Errorf("%v models missing %q", backend, name)
			}
			opts := getModelOptions(name, backend)
			if opts.Supports == nil || !opts.Supports.Multiturn || !opts.Supports.Media {
				t.Errorf("%v/%s: supports = %+v, want multiturn and media", backend, name, opts.Supports)
			}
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
	opts := getModelOptions(name, genai.BackendVertexAI)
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

	opts := getEmbedderOptions(geminiEmbedding2, genai.BackendGeminiAPI)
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

// A decision model is listed by the API but served by the Decisions API, so
// the listing leaves it out rather than offering it as a chat model.
func TestListGenaiModelsSkipsDecisionModels(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"models":[{"name":"models/gemini-decision-1"},{"name":"gemini-decision-2"},{"name":"models/gemini-flash-latest"}]}`)
	}))
	defer srv.Close()
	models, err := listGenaiModels(t.Context(), newTestClient(t, srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(models.gemini, []string{"gemini-flash-latest"}) {
		t.Errorf("gemini models = %v, want gemini-flash-latest alone", models.gemini)
	}
}
