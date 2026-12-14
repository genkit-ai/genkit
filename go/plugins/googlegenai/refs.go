// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"strings"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"google.golang.org/genai"
)

// actionName qualifies id under the "googlegenai" provider prefix, accepting
// id bare or already prefixed (e.g. "gemini-flash-latest" or
// "googlegenai/gemini-flash-latest").
func actionName(id string) string {
	return action.NewName(provider, strings.TrimPrefix(id, provider+"/"))
}

// --- Gemini (text generation) ---

// ModelRef creates a ModelRef for a Gemini model.
// id may be bare or carry the "googlegenai/" prefix (e.g.
// "gemini-flash-latest" or "googlegenai/gemini-flash-latest").
func ModelRef(id string, config *genai.GenerateContentConfig) genkit.ModelRef {
	return genkit.NewModelRef(actionName(id), config)
}

// --- Image generation (Imagen) ---

// ImageModelRef creates a ModelRef for an Imagen image generation model.
// id may be bare or carry the "googlegenai/" prefix.
func ImageModelRef(id string, config *genai.GenerateImagesConfig) genkit.ModelRef {
	return genkit.NewModelRef(actionName(id), config)
}

// --- Video generation (Veo) ---

// VideoModelRef creates a ModelRef for a Veo video generation model.
// id may be bare or carry the "googlegenai/" prefix.
func VideoModelRef(id string, config *genai.GenerateVideosConfig) genkit.ModelRef {
	return genkit.NewModelRef(actionName(id), config)
}

// --- Embedders ---

// EmbedderRef creates an EmbedderRef for an embedding model.
// id may be bare or carry the "googlegenai/" prefix.
func EmbedderRef(id string, config *genai.EmbedContentConfig) genkit.EmbedderRef {
	return genkit.NewEmbedderRef(actionName(id), config)
}
