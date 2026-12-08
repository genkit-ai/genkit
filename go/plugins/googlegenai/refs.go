// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	genkit "github.com/genkit-ai/genkit-go/v2"
	"google.golang.org/genai"
)

// --- Gemini (text generation) ---

// ModelRef creates a ModelRef for a Gemini model.
// The name should include provider prefix (e.g., "googleai/gemini-flash-latest").
func ModelRef(name string, config *genai.GenerateContentConfig) genkit.ModelRef {
	return genkit.NewModelRef(name, config)
}

// --- Image generation (Imagen) ---

// ImageModelRef creates a ModelRef for an image generation model.
// The name should include provider prefix (e.g., "googleai/imagen-4.0-generate-001").
func ImageModelRef(name string, config *genai.GenerateImagesConfig) genkit.ModelRef {
	return genkit.NewModelRef(name, config)
}

// --- Video generation (Veo) ---

// VideoModelRef creates a ModelRef for a video generation model.
// The name should include provider prefix (e.g., "googleai/veo-3.1-generate-preview").
func VideoModelRef(name string, config *genai.GenerateVideosConfig) genkit.ModelRef {
	return genkit.NewModelRef(name, config)
}

// --- Embedders ---

// EmbedderRef creates an EmbedderRef for an embedding model.
// The name should include provider prefix (e.g., "googleai/text-embedding-004").
func EmbedderRef(name string, config *genai.EmbedContentConfig) genkit.EmbedderRef {
	return genkit.NewEmbedderRef(name, config)
}
