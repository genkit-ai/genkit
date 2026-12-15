// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

// Package googlegenai provides a unified Genkit plugin ([GoogleGenAI],
// provider "googlegenai") for Google's generative AI models and embedders
// through either the Gemini Developer API (default) or Google Cloud Vertex AI
// (via [genai.BackendEnterprise], [genai.BackendVertexAI], or
// GOOGLE_GENAI_USE_ENTERPRISE=true).
//
// [GoogleGenAI] implements [genkit.DynamicPlugin] and resolves Gemini, Imagen,
// and embedder IDs on demand under the "googlegenai/<id>" prefix (for example,
// "googlegenai/gemini-flash-latest"), including newly released models not
// listed in internal capability tables. Switching between the Gemini Developer
// API and Vertex AI does not change model or embedder names. Veo video models,
// which only Vertex AI serves, resolve on demand as background models via
// [VideoModelRef], [genkit.Genkit.Generate], and [genkit.WithBackground].
//
// Gemini models are served through the Interactions API
// (https://ai.google.dev/gemini-api/docs/interactions) where it serves them,
// and through generateContent otherwise. Set UseGenerateContent on the plugin
// to serve every model through generateContent, for example behind a gateway
// that implements only that API. Requests are stateless by default: the whole
// history is sent each turn. With [genai.GenerateContentConfig.Store] set,
// the server keeps the interaction, the response message carries its ID in
// its "interactionId" metadata, and the next request sends only the messages
// after that message.
//
// Example:
//
//	g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{}))
//	if err != nil {
//		log.Fatal(err)
//	}
//
//	g.DefineFlow("helloFlow", func(ctx context.Context, name string) (string, error) {
//		return g.GenerateText(ctx,
//			genkit.WithModelName("googlegenai/gemini-flash-latest"),
//			genkit.WithPrompt("Say hello to %s", name),
//		)
//	})
package googlegenai

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
)

const (
	provider = "googlegenai"

	developerLabelPrefix  = "Google AI"
	enterpriseLabelPrefix = "Vertex AI"
)

// displayName returns the backend label prefix shown in the dev UI.
func displayName(backend genai.Backend) string {
	if backend == genai.BackendVertexAI {
		return enterpriseLabelPrefix
	}
	return developerLabelPrefix
}

// GoogleGenAI is a Genkit plugin for Google's generative AI models and
// embedders under the "googlegenai" provider prefix.
//
// Client configuration delegates directly to [genai.NewClient] via
// [GoogleGenAI.ClientConfig]. With a nil ClientConfig, the SDK resolves the
// backend and credentials from environment variables: GOOGLE_API_KEY or
// GEMINI_API_KEY for the Gemini Developer API, or
// GOOGLE_GENAI_USE_ENTERPRISE=true (or GOOGLE_GENAI_USE_VERTEXAI=true) with
// GOOGLE_CLOUD_PROJECT and optional GOOGLE_CLOUD_LOCATION (defaulting to
// "global") for Vertex AI. Action names stay "googlegenai/<id>" on both
// backends.
//
// It implements [genkit.DynamicPlugin] and resolves Gemini, Imagen, Veo, and
// embedder IDs on demand. Calling a model or embedder only served by the other
// backend fails with NOT_FOUND before any request is sent.
type GoogleGenAI struct {
	// ClientConfig configures the underlying [genai.Client]. It is copied and
	// passed to [genai.NewClient] with Genkit's attribution header merged into
	// HTTPOptions.Headers (caller headers win on collision). When nil, SDK
	// defaults and environment variables are used.
	ClientConfig *genai.ClientConfig

	// UseGenerateContent serves every Gemini model through the
	// generateContent API instead of the Interactions API. Set it when
	// ClientConfig.HTTPOptions.BaseURL points at a server that implements only
	// generateContent, such as a gateway in front of another provider. Optional.
	//
	// Without it, Gemini models are served through the Interactions API,
	// except those the Interactions API does not serve: older models, TTS
	// models, Gemma models, tuned Vertex AI endpoints, and Gemini image models
	// on Vertex AI.
	UseGenerateContent bool

	// Models overrides what the plugin knows about a model, keyed by bare
	// model ID (or "googlegenai/<model-id>"). Every model the backend serves
	// already works without an entry here: known IDs carry curated
	// capabilities and the rest take the defaults for their kind. Supply an
	// entry only to correct or extend what the plugin resolves, most often to
	// describe a model released after this version of the plugin.
	//
	//	&googlegenai.GoogleGenAI{Models: map[string]genkit.ModelOptions{
	//		"gemini-flash-latest": {Supports: &genkit.ModelSupports{Tools: true, Multiturn: true}},
	//	}}
	//
	// Fields left at their zero value keep what the plugin resolves. Entries
	// apply to both [GoogleGenAI.ListActions] and [GoogleGenAI.ResolveAction].
	Models map[string]genkit.ModelOptions

	// Embedders overrides what the plugin knows about an embedder, keyed by
	// bare embedder ID (or "googlegenai/<embedder-id>"). Works like Models.
	Embedders map[string]genkit.EmbedderOptions

	gclient *genai.Client
	backend genai.Backend
	mu      sync.Mutex
	initted bool
}

// mergedHeaders returns the plugin's default headers merged with extra.
// Extra values win on key collisions.
func mergedHeaders(extra http.Header) http.Header {
	h := genkitClientHeader.Clone()
	for k, vs := range extra {
		h[http.CanonicalHeaderKey(k)] = slices.Clone(vs)
	}
	return h
}

// Name returns the provider name of the plugin ("googlegenai"). Model and
// embedder references for this plugin use the "googlegenai/<id>" prefix.
func (p *GoogleGenAI) Name() string {
	return provider
}

// resolveBackend mirrors genai.NewClient's backend resolution so Init can
// validate backend-specific fields before calling the SDK initializer.
func resolveBackend(b genai.Backend) genai.Backend {
	switch b {
	case genai.BackendEnterprise, genai.BackendVertexAI:
		return genai.BackendVertexAI
	case genai.BackendGeminiAPI:
		return genai.BackendGeminiAPI
	}
	if v, ok := os.LookupEnv("GOOGLE_GENAI_USE_ENTERPRISE"); ok {
		if strings.EqualFold(v, "true") || v == "1" {
			return genai.BackendVertexAI
		}
		return genai.BackendGeminiAPI
	}
	if v, ok := os.LookupEnv("GOOGLE_GENAI_USE_VERTEXAI"); ok {
		if strings.EqualFold(v, "true") || v == "1" {
			return genai.BackendVertexAI
		}
		return genai.BackendGeminiAPI
	}
	return genai.BackendGeminiAPI
}

// Init initializes the underlying [genai.Client] from [GoogleGenAI.ClientConfig]
// (or SDK environment defaults when nil). It registers no actions up front;
// models and embedders are resolved on demand via "googlegenai/<id>".
func (p *GoogleGenAI) Init(ctx context.Context) ([]action.Any, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.initted {
		return nil, errors.New("plugin already initialized")
	}

	var cc genai.ClientConfig
	if p.ClientConfig != nil {
		cc = *p.ClientConfig
	}
	if resolveBackend(cc.Backend) != genai.BackendVertexAI && cc.Credentials != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "googlegenai: ClientConfig.Credentials requires genai.BackendEnterprise or genai.BackendVertexAI (or GOOGLE_GENAI_USE_ENTERPRISE=true)")
	}
	if cc.Credentials != nil && cc.HTTPClient != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "googlegenai: ClientConfig.HTTPClient and ClientConfig.Credentials are mutually exclusive; a custom HTTP client must handle authentication itself")
	}
	explicitKey := cc.APIKey != ""
	hasCustomBaseURL := cc.HTTPOptions.BaseURL != "" || os.Getenv("GOOGLE_VERTEX_BASE_URL") != ""
	cc.HTTPOptions.Headers = mergedHeaders(cc.HTTPOptions.Headers)

	client, err := genai.NewClient(ctx, &cc)
	if err != nil {
		return nil, fmt.Errorf("GoogleGenAI.Init: %w", err)
	}

	resolved := client.ClientConfig()
	if resolved.Backend == genai.BackendVertexAI && !explicitKey && !hasCustomBaseURL &&
		os.Getenv("GOOGLE_API_KEY") == "" && resolved.APIKey != "" {
		return nil, status.Errorf(status.ErrFailedPrecondition,
			"googlegenai: Enterprise/Vertex AI cannot authenticate with GEMINI_API_KEY; set GOOGLE_CLOUD_PROJECT, GOOGLE_API_KEY, or ClientConfig.APIKey")
	}

	p.gclient = client
	p.backend = resolved.Backend
	p.initted = true

	return nil, nil
}

// Client returns the underlying Google GenAI SDK client used by the plugin.
// It gives access to service features that Genkit does not wrap, such as the
// Files, Caches, Batches, and Tunings APIs. It returns an error if the plugin
// has not been initialized.
func (p *GoogleGenAI) Client() (*genai.Client, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.initted {
		return nil, status.Errorf(status.ErrFailedPrecondition, "GoogleGenAI plugin not initialized")
	}
	return p.gclient, nil
}
