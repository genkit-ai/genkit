// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
)

// Model capability definitions - these describe what different model types support.
var (
	// BasicText describes model capabilities for text-only Gemini models.
	BasicText = genkit.ModelSupports{
		Multiturn:  true,
		Tools:      true,
		ToolChoice: true,
		SystemRole: true,
		Media:      false,
	}

	// Multimodal describes model capabilities for multimodal Gemini models.
	Multimodal = genkit.ModelSupports{
		Multiturn:   true,
		Tools:       true,
		ToolChoice:  true,
		SystemRole:  true,
		Media:       true,
		Constrained: genkit.ConstrainedSupportAll,
	}

	// Media describes model capabilities for image generation models (Imagen).
	Media = genkit.ModelSupports{
		Multiturn:  false,
		Tools:      false,
		SystemRole: false,
		Media:      true,
		Output:     []string{genkit.OutputFormatMedia},
	}

	// VeoSupports describes model capabilities for video generation models (Veo).
	VeoSupports = genkit.ModelSupports{
		Media:       true,
		Multiturn:   false,
		Tools:       false,
		SystemRole:  false,
		Output:      []string{genkit.OutputFormatMedia},
		LongRunning: true,
	}

	// TTSSupports describes model capabilities for text-to-speech models
	// (gemini-*-tts). They emit audio and, unlike conversational Gemini models,
	// do not support tools, multi-turn history, or system roles. Output is
	// "media" to match the convention used by the other media producers
	// (Imagen, Veo) rather than a TTS-only token.
	TTSSupports = genkit.ModelSupports{
		Multiturn:  false,
		Media:      false,
		Tools:      false,
		ToolChoice: false,
		SystemRole: false,
		Output:     []string{genkit.OutputFormatMedia},
	}
)

// Config schemas advertised for each generation modality. Reflecting the SDK
// config structs is expensive and every model of a modality advertises the
// same read-only schema, so they are built once and shared.
var (
	geminiConfigSchema       = configToMap(genai.GenerateContentConfig{})
	interactionsConfigSchema = func() map[string]any {
		s := configToMap(genai.GenerateContentConfig{})
		interactionsOverrides.Apply(s)
		return s
	}()
	imagenConfigSchema = configToMap(genai.GenerateImagesConfig{})
	veoConfigSchema    = configToMap(genai.GenerateVideosConfig{})
)

// Default options for unknown models of each type. Every catalog entry is
// stable, but these are a guess at the capabilities of an ID the plugin does
// not know, so they stay unstable: the stage is the only thing telling a
// curated model apart from a typo the plugin served anyway.
var (
	defaultGeminiOpts = genkit.ModelOptions{
		Supports:     &Multimodal,
		Stage:        genkit.ModelStageUnstable,
		ConfigSchema: geminiConfigSchema,
	}

	defaultImagenOpts = genkit.ModelOptions{
		Supports:     &Media,
		Stage:        genkit.ModelStageUnstable,
		ConfigSchema: imagenConfigSchema,
	}

	defaultVeoOpts = genkit.ModelOptions{
		Supports:     &VeoSupports,
		Stage:        genkit.ModelStageUnstable,
		ConfigSchema: veoConfigSchema,
	}

	defaultEmbedOpts = genkit.EmbedderOptions{
		Supports:   &genkit.EmbedderSupports{Input: []string{"text"}},
		Dimensions: 768,
	}
)

const (
	gemini25Flash      = "gemini-2.5-flash"
	gemini25FlashLite  = "gemini-2.5-flash-lite"
	gemini25FlashImage = "gemini-2.5-flash-image"

	gemini25Pro = "gemini-2.5-pro"

	// Google AI names the omni model gemini-omni-flash; Vertex AI serves the
	// same model as gemini-omni-flash-preview. Both backends serve 1.2 under
	// gemini-omni-1.2-flash.
	geminiOmniFlash        = "gemini-omni-flash"
	geminiOmniFlashPreview = "gemini-omni-flash-preview"
	geminiOmni12Flash      = "gemini-omni-1.2-flash"

	gemini4Carbon   = "gemini-4-carbon"
	gemini4Neon     = "gemini-4-neon"
	gemini4Hydrogen = "gemini-4-hydrogen"
	gemini4Argon    = "gemini-4-argon"

	gemini3FlashPreview    = "gemini-3-flash-preview"
	gemini38Flash          = "gemini-3.8-flash"
	gemini37Flash          = "gemini-3.7-flash"
	gemini36Flash          = "gemini-3.6-flash"
	gemini35Flash          = "gemini-3.5-flash"
	gemini35FlashLite      = "gemini-3.5-flash-lite"
	gemini31ProPreview     = "gemini-3.1-pro-preview"
	gemini31FlashLite      = "gemini-3.1-flash-lite"
	gemini31FlashImage     = "gemini-3.1-flash-image"
	gemini31FlashLiteImage = "gemini-3.1-flash-lite-image"
	gemini3ProImage        = "gemini-3-pro-image"

	// Google AI TTS names. Vertex AI serves the 2.5 pair without the
	// "-preview-" infix, so the two backends need separate IDs.
	gemini25FlashPreviewTTS = "gemini-2.5-flash-preview-tts"
	gemini25ProPreviewTTS   = "gemini-2.5-pro-preview-tts"

	// Vertex AI TTS names.
	gemini25FlashTTS            = "gemini-2.5-flash-tts"
	gemini25ProTTS              = "gemini-2.5-pro-tts"
	gemini25FlashLitePreviewTTS = "gemini-2.5-flash-lite-preview-tts"

	// Served under the same ID by both backends.
	gemini31FlashTTSPreview = "gemini-3.1-flash-tts-preview"

	// Only Vertex AI serves Veo; see [checkModelBackend].
	veo31Generate001     = "veo-3.1-generate-001"
	veo31FastGenerate001 = "veo-3.1-fast-generate-001"
	veo31LiteGenerate001 = "veo-3.1-lite-generate-001"

	textembedding005             = "text-embedding-005"
	textembedding004             = "text-embedding-004"
	textmultilingualembedding002 = "text-multilingual-embedding-002"
	multimodalembedding          = "multimodalembedding"
	geminiEmbedding2             = "gemini-embedding-2"
	geminiEmbedding001           = "gemini-embedding-001"
)

var (
	// eventually, Vertex AI and Google AI models will match, in the meantime,
	// keep them sepparated
	vertexAIModels = []string{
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
		gemini3FlashPreview,
		geminiOmni12Flash,
		geminiOmniFlashPreview,
		gemini25Flash,
		gemini25FlashLite,
		gemini25FlashImage,
		gemini25Pro,

		gemini25FlashTTS,
		gemini25ProTTS,
		gemini25FlashLitePreviewTTS,
		gemini31FlashTTSPreview,

		veo31Generate001,
		veo31FastGenerate001,
		veo31LiteGenerate001,
	}

	googleAIModels = []string{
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
		gemini3FlashPreview,
		geminiOmni12Flash,
		geminiOmniFlash,
		gemini25Flash,
		gemini25FlashLite,
		gemini25FlashImage,
		gemini25Pro,

		gemini25FlashPreviewTTS,
		gemini25ProPreviewTTS,
		gemini31FlashTTSPreview,
	}

	supportedGeminiModels = map[string]genkit.ModelOptions{
		gemini4Carbon: {
			Label:    "Gemini 4 Carbon",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini4Neon: {
			Label:    "Gemini 4 Neon",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini4Hydrogen: {
			Label:    "Gemini 4 Hydrogen",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini4Argon: {
			Label:    "Gemini 4 Argon",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini38Flash: {
			Label:    "Gemini 3.8 Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		geminiOmni12Flash: {
			Label:    "Gemini Omni 1.2 Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini25Flash: {
			Label:    "Gemini 2.5 Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageDeprecated,
		},
		gemini25FlashLite: {
			Label:    "Gemini 2.5 Flash Lite",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageLegacy,
		},
		gemini25FlashImage: {
			Label:    "Gemini 2.5 Flash Image",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageLegacy,
		},
		gemini25Pro: {
			Label:    "Gemini 2.5 Pro",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageDeprecated,
		},
		geminiOmniFlash: {
			Label:    "Gemini Omni Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		geminiOmniFlashPreview: {
			Label:    "Gemini Omni Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini3FlashPreview: {
			Label:    "Gemini 3 Flash Preview",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini37Flash: {
			Label:    "Gemini 3.7 Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini36Flash: {
			Label:    "Gemini 3.6 Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini35Flash: {
			Label:    "Gemini 3.5 Flash",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini35FlashLite: {
			Label:    "Gemini 3.5 Flash Lite",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini31ProPreview: {
			Label:    "Gemini 3.1 Pro Preview",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini31FlashLite: {
			Label:    "Gemini 3.1 Flash Lite",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini31FlashImage: {
			Label:    "Gemini 3.1 Flash Image",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini31FlashLiteImage: {
			Label:    "Gemini 3.1 Flash Lite Image",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini3ProImage: {
			Label:    "Gemini 3 Pro Image",
			Versions: []string{},
			Supports: &Multimodal,
			Stage:    genkit.ModelStageStable,
		},
		gemini25FlashPreviewTTS: {
			Label:    "Gemini 2.5 Flash Preview TTS",
			Versions: []string{},
			Supports: &TTSSupports,
			Stage:    genkit.ModelStageStable,
		},
		gemini25ProPreviewTTS: {
			Label:    "Gemini 2.5 Pro Preview TTS",
			Versions: []string{},
			Supports: &TTSSupports,
			Stage:    genkit.ModelStageStable,
		},
		gemini25FlashTTS: {
			Label:    "Gemini 2.5 Flash TTS",
			Versions: []string{},
			Supports: &TTSSupports,
			Stage:    genkit.ModelStageStable,
		},
		gemini25ProTTS: {
			Label:    "Gemini 2.5 Pro TTS",
			Versions: []string{},
			Supports: &TTSSupports,
			Stage:    genkit.ModelStageStable,
		},
		gemini25FlashLitePreviewTTS: {
			Label:    "Gemini 2.5 Flash Lite Preview TTS",
			Versions: []string{},
			Supports: &TTSSupports,
			Stage:    genkit.ModelStageStable,
		},
		gemini31FlashTTSPreview: {
			Label:    "Gemini 3.1 Flash TTS Preview",
			Versions: []string{},
			Supports: &TTSSupports,
			Stage:    genkit.ModelStageStable,
		},
	}

	supportedVideoModels = map[string]genkit.ModelOptions{
		veo31Generate001: {
			Label:    "Veo 3.1 Generate 001",
			Versions: []string{},
			Supports: &VeoSupports,
			Stage:    genkit.ModelStageStable,
		},
		veo31FastGenerate001: {
			Label:    "Veo 3.1 Fast Generate 001",
			Versions: []string{},
			Supports: &VeoSupports,
			Stage:    genkit.ModelStageStable,
		},
		veo31LiteGenerate001: {
			Label:    "Veo 3.1 Lite Generate 001",
			Versions: []string{},
			Supports: &VeoSupports,
			Stage:    genkit.ModelStageStable,
		},
	}

	embedderConfig = map[string]genkit.EmbedderOptions{
		textembedding005: {
			Dimensions: 768,
			Label:      "Text Embedding 005",
			Supports: &genkit.EmbedderSupports{
				Input: []string{"text"},
			},
		},
		textembedding004: {
			Dimensions: 768,
			Label:      "Text Embedding 004",
			Supports: &genkit.EmbedderSupports{
				Input: []string{"text"},
			},
		},
		textmultilingualembedding002: {
			Dimensions: 768,
			Label:      "Text Multilingual Embedding 002",
			Supports: &genkit.EmbedderSupports{
				Input: []string{"text"},
			},
		},
		multimodalembedding: {
			Dimensions: 768,
			Label:      "Multimodal Embedding",
			Supports: &genkit.EmbedderSupports{
				Input: []string{
					"text",
					"image",
					"video",
				},
			},
		},
		geminiEmbedding001: {
			Dimensions: 3072,
			Label:      "Gemini Embedding 001",
			Supports: &genkit.EmbedderSupports{
				Input: []string{"text"},
			},
		},
		geminiEmbedding2: {
			Dimensions: 3072,
			Label:      "Gemini Embedding 2",
			Supports: &genkit.EmbedderSupports{
				Input: []string{
					"text",
					"image",
					"video",
				},
			},
		},
	}
)

// getModelOptions returns ModelOptions for a model name with a backend-prefixed label.
// The returned options share the package's schema maps and supports structs;
// they are read-only and must not be mutated.
func getModelOptions(name string, backend genai.Backend) genkit.ModelOptions {
	mt := ClassifyModel(name)
	var opts genkit.ModelOptions
	var ok bool

	switch mt {
	case ModelTypeGemini:
		opts, ok = supportedGeminiModels[name]
		if !ok {
			opts = defaultGeminiOpts
		}
	case ModelTypeImagen:
		// Imagen is shut down on the Gemini API (August 17, 2026) and
		// retired on Vertex AI (June 30, 2026), so no Imagen model is
		// curated. Nano Banana (gemini-*-image, via generateContent) is the
		// replacement on both. An Imagen ID still resolves here.
		opts = defaultImagenOpts
	case ModelTypeVeo:
		opts, ok = supportedVideoModels[name]
		if !ok {
			opts = defaultVeoOpts
		}
	default:
		opts = defaultGeminiOpts
	}

	if opts.ConfigSchema == nil {
		opts.ConfigSchema = mt.configSchema()
	}

	if opts.Label == "" {
		opts.Label = name
	}
	opts.Label = providerLabel(displayName(backend), opts.Label)

	return opts
}

// getEmbedderOptions returns EmbedderOptions for an embedder name with a backend-prefixed label.
func getEmbedderOptions(name string, backend genai.Backend) genkit.EmbedderOptions {
	opts, ok := embedderConfig[name]
	if !ok {
		opts = defaultEmbedOpts
	}

	if opts.Label == "" {
		opts.Label = name
	}
	opts.Label = providerLabel(displayName(backend), opts.Label)

	return opts
}

// listModels returns a map of supported models and their capabilities
// based on the detected backend.
func listModels(backend genai.Backend) (map[string]genkit.ModelOptions, error) {
	var names []string

	switch backend {
	case genai.BackendGeminiAPI:
		names = googleAIModels
	case genai.BackendVertexAI:
		names = vertexAIModels
	default:
		return nil, status.Errorf(status.ErrInvalidArgument, "unknown backend detected %v", backend)
	}

	models := make(map[string]genkit.ModelOptions, len(names))
	for _, n := range names {
		opts := getModelOptions(n, backend)
		models[n] = opts
	}

	return models, nil
}

// genaiModels collects all the available models in go-genai SDK
type genaiModels struct {
	gemini    []string
	imagen    []string
	embedders []string
	veo       []string
}

// listGenaiModels returns a list of supported models and embedders from the
// Go Genai SDK, categorized by model type.
func listGenaiModels(ctx context.Context, client *genai.Client) (genaiModels, error) {
	models := genaiModels{}

	for item, err := range client.Models.All(ctx) {
		if err != nil {
			return genaiModels{}, fmt.Errorf("failed to list models: %w", wrapAPIError(err))
		}

		name := strings.TrimPrefix(item.Name, "publishers/google/")
		name = strings.TrimPrefix(name, "models/")

		// The Vertex AI backend does not populate SupportedActions,
		// so we fall back to name-based categorization.
		if slices.Contains(item.SupportedActions, "embedContent") || strings.Contains(name, "embed") {
			models.embedders = append(models.embedders, name)
			continue
		}

		if strings.Contains(name, "imagen") {
			models.imagen = append(models.imagen, name)
			continue
		}

		if strings.Contains(name, "veo") {
			models.veo = append(models.veo, name)
			continue
		}

		// Only include models with known generative prefixes. Decision
		// models answer questions on their own endpoint, not generateContent.
		if isDecisionModel(modelID(name)) {
			continue
		}
		if strings.HasPrefix(name, "gemini") || strings.HasPrefix(name, "gemma") {
			models.gemini = append(models.gemini, name)
		}
	}

	return models, nil
}
