// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"strings"

	"genkit.dev/genkit/v2"
	"google.golang.org/genai"
)

// catalog is what one plugin instance knows about the models and embedders it
// serves: the capabilities the plugin ships, with the caller's overrides laid
// over them.
//
// Both paths that describe an action consult it, [listActions] and
// [resolveAction], which is what makes an override authoritative regardless of
// which path reaches a given ID first.
type catalog struct {
	backend            genai.Backend
	models             map[string]genkit.ModelOptions
	embedders          map[string]genkit.EmbedderOptions
	useGenerateContent bool
}

func (p *GoogleGenAI) catalog() catalog {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.catalogLocked()
}

func (p *GoogleGenAI) catalogLocked() catalog {
	backend := p.backend
	if backend == genai.BackendUnspecified && p.ClientConfig != nil {
		backend = p.ClientConfig.Backend
		if backend == genai.BackendEnterprise {
			backend = genai.BackendVertexAI
		}
	}
	if backend == genai.BackendUnspecified {
		backend = genai.BackendGeminiAPI
	}
	return catalog{backend: backend, models: p.Models, embedders: p.Embedders, useGenerateContent: p.UseGenerateContent}
}

// generateContentModels are the Gemini 3 models the Interactions API does not
// serve, by bare ID. The Interactions API serves no Gemini 2 model, so those
// are matched by prefix in [catalog.usesInteractions], dated and versioned
// variants included. Every other Gemini model is served through it.
var generateContentModels = map[string]bool{
	gemini3FlashPreview:                  true,
	gemini31ProPreview:                   true,
	"gemini-3.1-pro-preview-customtools": true,
	gemini31FlashLite:                    true,
	gemini35Flash:                        true,
	"gemini-3.8-flash-cyber":             true,
	gemini31FlashImage:                   true,
	gemini3ProImage:                      true,
}

// usesInteractions reports whether a Gemini model ID is served through the
// Interactions API. The Interactions API does not serve TTS models, Gemma
// models, tuned Vertex AI endpoints, or the Gemini image models on Vertex AI.
func (c catalog) usesInteractions(id string) bool {
	if c.useGenerateContent || isTunedGeminiName(id) {
		return false
	}
	bare := modelID(id)
	switch {
	case generateContentModels[bare],
		strings.HasPrefix(bare, "gemini-2."),
		isTTSModelName(bare),
		strings.HasPrefix(bare, "gemma"),
		c.backend == genai.BackendVertexAI && isImageModelName(bare):
		return false
	}
	return true
}

// modelOptions returns the capabilities to describe a model ID with: what
// [getModelOptions] resolves for it, overlaid with the caller's entry when
// there is one. Gemini, Imagen and Veo IDs all resolve through here, so an
// entry works the same for each.
func (c catalog) modelOptions(id string) genkit.ModelOptions {
	base := getModelOptions(id, c.backend)
	if override, ok := lookupOverride(c.models, provider, id); ok {
		return base.Overlay(override)
	}
	return base
}

// modelOverridden reports whether the caller described this model ID, which
// makes an ID the plugin does not ship a known one.
func (c catalog) modelOverridden(id string) bool {
	_, ok := lookupOverride(c.models, provider, id)
	return ok
}

// embedderOptions returns the capabilities to describe an embedder ID with:
// what [getEmbedderOptions] resolves for it, overlaid with the caller's entry
// when there is one.
func (c catalog) embedderOptions(id string) genkit.EmbedderOptions {
	base := getEmbedderOptions(id, c.backend)
	if override, ok := lookupOverride(c.embedders, provider, id); ok {
		return base.Overlay(override)
	}
	return base
}

// lookupOverride returns the caller's entry for id in a plugin's override map,
// accepting the key bare or provider-prefixed since both name the same model
// everywhere else. id may itself carry the prefix.
func lookupOverride[T any](overrides map[string]T, provider, id string) (T, bool) {
	id = strings.TrimPrefix(id, provider+"/")
	if o, ok := overrides[id]; ok {
		return o, true
	}
	o, ok := overrides[provider+"/"+id]
	return o, ok
}

// providerLabel joins a provider's display name and a model's into the label
// the dev UI lists a model under, e.g. "Google AI - Gemini 3.7 Flash".
func providerLabel(provider, name string) string {
	if provider == "" {
		return name
	}
	return provider + " - " + name
}
