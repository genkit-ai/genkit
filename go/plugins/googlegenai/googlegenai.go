// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

// Package googlegenai provides Genkit plugins for Google's generative AI
// models and embedders through the Gemini Developer API ([GoogleAI], provider
// "googleai") and Google Cloud Vertex AI ([VertexAI], provider "vertexai").
//
// Both plugins implement [genkit.DynamicPlugin] and resolve Gemini, Imagen, and
// embedder IDs served by the backend on demand when referenced with their
// required "<provider>/<model-id>" prefix (for example,
// "googleai/gemini-flash-latest" or "vertexai/gemini-3.8-flash"), including
// newly released models not listed in internal capability tables. Veo video
// models, which only Vertex AI serves, resolve on demand as background models
// via [VideoModelRef] and [genkit.GenerateOperation].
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
//	g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}))
//	if err != nil {
//		log.Fatal(err)
//	}
//
//	genkit.DefineFlow(g, "helloFlow", func(ctx context.Context, name string) (string, error) {
//		return genkit.GenerateText(ctx, g,
//			genkit.WithModelName("googleai/gemini-flash-latest"),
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
	"sync"

	"cloud.google.com/go/auth"
	"cloud.google.com/go/auth/credentials"
	"cloud.google.com/go/auth/httptransport"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/genkit-ai/genkit-go/v2/status"

	"google.golang.org/genai"
)

const (
	googleAIProvider = "googleai"
	vertexAIProvider = "vertexai"

	googleAILabelPrefix = "Google AI"
	vertexAILabelPrefix = "Vertex AI"
)

// displayName is how a provider is spelled in a model's dev UI label.
func displayName(provider string) string {
	if provider == vertexAIProvider {
		return vertexAILabelPrefix
	}
	return googleAILabelPrefix
}

// GoogleAI is a Genkit plugin for the Google AI (Gemini Developer API) service
// under the "googleai" provider prefix.
//
// It implements [genkit.DynamicPlugin] and resolves Gemini, Imagen, and embedder
// IDs served by the Gemini API on demand when referenced as "googleai/<id>"
// (for example, genkit.WithModelName("googleai/gemini-flash-latest")). The Gemini
// API no longer serves Veo, so a "googleai/veo-*" model fails with
// UNIMPLEMENTED before any request; generate video through [VertexAI].
type GoogleAI struct {
	APIKey     string // API key to access the service. If empty, the values of the environment variables GEMINI_API_KEY or GOOGLE_API_KEY will be consulted, in that order.
	APIVersion string // API version to use ("v1", "v1beta", or "v1alpha"). If empty, the GOOGLE_GENAI_API_VERSION environment variable is consulted, then v1beta, which serves context caching. Can be overridden per-request via config.HTTPOptions.APIVersion.

	// BaseURL overrides the default API endpoint
	// (https://generativelanguage.googleapis.com), e.g. to point at a proxy
	// or an API gateway. Optional.
	BaseURL string
	// Headers are additional HTTP headers to send with every request. They
	// are merged over the plugin's default headers, so a header set here wins
	// on collision. Optional.
	Headers http.Header
	// HTTPClient overrides the HTTP client used for API requests. Defaults
	// to http.DefaultClient. Supply a custom client to configure proxies,
	// custom timeouts, or to enable OpenTelemetry HTTP span tracing by
	// wrapping its transport with otelhttp.NewTransport. Optional.
	HTTPClient *http.Client

	// UseGenerateContent serves every Gemini model through the
	// generateContent API instead of the Interactions API. Set it when
	// BaseURL points at a server that implements only generateContent, such
	// as a gateway in front of another provider. Optional.
	//
	// Without it, Gemini models are served through the Interactions API,
	// except those the Interactions API does not serve: older models, TTS
	// models, and Gemma models. The config type is the same either way, but
	// the Interactions API cannot express every [genai.GenerateContentConfig]
	// field; a request that sets one of those (TopK, for example) fails with
	// INVALID_ARGUMENT and names the field.
	UseGenerateContent bool

	// Models overrides what the plugin knows about a model, keyed by bare
	// model ID (without the "googleai/" prefix; callers still reference the
	// model as "googleai/<model-id>"). Every model the backend serves already
	// works without an entry here: known IDs carry curated capabilities and
	// the rest take the defaults for their kind. Supply an entry only to
	// correct or extend what the plugin resolves, most often to describe a
	// model released after this version of the plugin.
	//
	//	&googlegenai.GoogleAI{Models: map[string]genkit.ModelOptions{
	//		"gemini-flash-latest": {Supports: &genkit.ModelSupports{Tools: true, Multiturn: true}},
	//	}}
	//
	// Fields left at their zero value keep what the plugin resolves, so an
	// entry can pin one capability without restating the label or the config
	// schema. Gemini, Imagen and Veo IDs are all keyed the same way, and
	// entries apply to the actions [GoogleAI.ListActions] advertises as well
	// as the ones [GoogleAI.ResolveAction] builds to serve a request.
	Models map[string]genkit.ModelOptions

	// Embedders overrides what the plugin knows about an embedder, keyed by
	// bare embedder ID (without the "googleai/" prefix; callers still
	// reference the embedder as "googleai/<embedder-id>"). It works exactly as
	// Models does.
	Embedders map[string]genkit.EmbedderOptions

	gclient *genai.Client // Client for the Google AI service.
	mu      sync.Mutex    // Mutex to control access.
	initted bool          // Whether the plugin has been initialized.
}

// VertexAI is a Genkit plugin for Google Cloud Vertex AI under the "vertexai"
// provider prefix.
//
// It implements [genkit.DynamicPlugin] and resolves Gemini, Imagen, and embedder
// IDs served by Vertex AI on demand when referenced as "vertexai/<id>"
// (for example, genkit.WithModelName("vertexai/gemini-3.8-flash")). Veo video
// models resolve as background models via [VideoModelRef] and
// [genkit.GenerateOperation].
type VertexAI struct {
	ProjectID  string // Google Cloud project to use for Vertex AI. If empty, the value of the environment variable GOOGLE_CLOUD_PROJECT will be consulted.
	Location   string // Location of the Vertex AI service. If empty, GOOGLE_CLOUD_LOCATION and GOOGLE_CLOUD_REGION environment variables will be consulted, in that order. Accepts a regional location (e.g. "us-central1"), a multi-region location ("us" or "eu"), or "global".
	APIVersion string // API version to use ("v1" or "v1beta1"). If empty, the genai SDK default (v1beta1) is used. Can be overridden per-request via config.HTTPOptions.APIVersion.

	// APIKey enables Vertex AI Express Mode: API key authentication with no
	// Google Cloud project, location, or Application Default Credentials
	// involved. See
	// https://cloud.google.com/vertex-ai/generative-ai/docs/start/express-mode/overview.
	// Mutually exclusive with ProjectID, Location, and Credentials. Optional.
	APIKey string
	// Credentials overrides the Google Cloud credentials used to authenticate.
	// If nil, Application Default Credentials are detected. Mutually exclusive
	// with APIKey and HTTPClient. Optional.
	Credentials *auth.Credentials
	// BaseURL overrides the default location-derived API endpoint, e.g. to
	// point at a proxy or an API gateway. Optional.
	BaseURL string
	// Headers are additional HTTP headers to send with every request. They
	// are merged over the plugin's default headers, so a header set here wins
	// on collision. Optional.
	Headers http.Header
	// HTTPClient overrides the HTTP client used for API requests. Defaults
	// to a client authenticated via Application Default Credentials (or
	// http.DefaultClient in Express Mode). Supply a custom client to configure
	// custom timeouts, proxies, or to enable OpenTelemetry HTTP span tracing
	// by wrapping its transport with otelhttp.NewTransport. When set, the
	// client must handle authentication itself unless APIKey is configured.
	// Mutually exclusive with Credentials. Optional.
	HTTPClient *http.Client

	// UseGenerateContent serves every Gemini model through the
	// generateContent API instead of the Interactions API; see
	// [GoogleAI.UseGenerateContent]. On Vertex AI, tuned model endpoints and
	// Gemini image models are always served through generateContent.
	// Optional.
	UseGenerateContent bool

	// Models overrides what the plugin knows about a model, keyed by bare
	// model ID (without the "vertexai/" prefix; callers still reference the
	// model as "vertexai/<model-id>"); see [GoogleAI.Models]. Tuned Gemini
	// endpoints are keyed in either the short form `endpoints/ID` or the full
	// resource path `projects/PROJECT/locations/LOCATION/endpoints/ID`,
	// whichever form the request names them by.
	Models map[string]genkit.ModelOptions

	// Embedders overrides what the plugin knows about an embedder, keyed by
	// bare embedder ID (without the "vertexai/" prefix; callers still
	// reference the embedder as "vertexai/<embedder-id>"); see
	// [GoogleAI.Embedders].
	Embedders map[string]genkit.EmbedderOptions

	gclient *genai.Client // Client for the Vertex AI service.
	mu      sync.Mutex    // Mutex to control access.
	initted bool          // Whether the plugin has been initialized.
}

// firstEnv returns the value of the first environment variable in names that
// is set to a non-empty value.
func firstEnv(names ...string) string {
	for _, n := range names {
		if v := os.Getenv(n); v != "" {
			return v
		}
	}
	return ""
}

// vertexLocationFromEnv returns the Vertex AI location named by the
// environment, or "".
func vertexLocationFromEnv() string {
	return firstEnv("GOOGLE_CLOUD_LOCATION", "GOOGLE_CLOUD_REGION")
}

// vertexAPIKeyFromEnv returns the Vertex AI Express Mode API key named by
// the environment and the variable it came from, or two empty strings.
// GEMINI_API_KEY is deliberately not consulted, matching the JS plugin: it
// names a Gemini Developer API key, which Vertex AI does not accept, and a
// process that also uses the Google AI plugin commonly has one set.
func vertexAPIKeyFromEnv() (key, source string) {
	for _, name := range []string{"VERTEX_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_API_KEY"} {
		if k := os.Getenv(name); k != "" {
			return k, name
		}
	}
	return "", ""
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

// httpClientOrDefault returns c, or http.DefaultClient when c is nil.
func httpClientOrDefault(c *http.Client) *http.Client {
	if c != nil {
		return c
	}
	return http.DefaultClient
}

// Name returns the provider name of the plugin ("googleai"). Model and
// embedder references for this plugin use the "googleai/<id>" prefix.
func (ga *GoogleAI) Name() string {
	return googleAIProvider
}

// Name returns the provider name of the plugin ("vertexai"). Model and
// embedder references for this plugin use the "vertexai/<id>" prefix.
func (v *VertexAI) Name() string {
	return vertexAIProvider
}

// expressAPIKey returns the API key that selects Express Mode, or "".
// An explicit APIKey always selects Express Mode, and combining it with
// project, location, or credentials is an error. Explicit project, location, or
// credentials always select credential authentication instead. With nothing
// configured, an environment key applies only when the environment names
// neither a project nor a location, the same precedence rule the genai SDK
// applies to its variables (the key names follow the JS plugin; see
// vertexAPIKeyFromEnv). For a key from the environment, source names the
// variable it came from; for an explicit key, source is "".
func (v *VertexAI) expressAPIKey() (key, source string, err error) {
	if v.APIKey != "" {
		if v.ProjectID != "" || v.Location != "" {
			return "", "", errors.New("Vertex AI: APIKey (Express Mode) is mutually exclusive with ProjectID and Location")
		}
		if v.Credentials != nil {
			return "", "", errors.New("Vertex AI: APIKey (Express Mode) is mutually exclusive with Credentials")
		}
		return v.APIKey, "", nil
	}
	if v.ProjectID != "" || v.Location != "" || v.Credentials != nil {
		return "", "", nil
	}
	if os.Getenv("GOOGLE_CLOUD_PROJECT") != "" || vertexLocationFromEnv() != "" {
		return "", "", nil
	}
	key, source = vertexAPIKeyFromEnv()
	return key, source, nil
}

// customEndpointOnly reports whether the only configuration present, here or
// in the environment, is a custom base URL: the BaseURL field, or
// GOOGLE_VERTEX_BASE_URL, which the SDK reads on its own. The SDK treats
// that as a valid standalone setup (the endpoint owns authentication), so
// the plugin must not demand a project for it. Call after expressAPIKey has
// returned "".
func (v *VertexAI) customEndpointOnly() bool {
	return (v.BaseURL != "" || os.Getenv("GOOGLE_VERTEX_BASE_URL") != "") &&
		v.ProjectID == "" && v.Location == "" && v.Credentials == nil &&
		os.Getenv("GOOGLE_CLOUD_PROJECT") == "" && vertexLocationFromEnv() == ""
}

// Init initializes the Google AI client. It registers no actions up front;
// models and embedders are resolved on demand via "googleai/<id>" (see
// [GoogleAI]). Configure [GoogleAI.Models] or [GoogleAI.Embedders] only to
// override capabilities for a specific ID.
func (ga *GoogleAI) Init(ctx context.Context) ([]action.Any, error) {
	ga.mu.Lock()
	defer ga.mu.Unlock()
	if ga.initted {
		return nil, errors.New("plugin already initialized")
	}

	switch ga.APIVersion {
	case "", "v1", "v1beta", "v1alpha":
	default:
		return nil, fmt.Errorf("Google AI APIVersion must be %q, %q, or %q, got %q", "v1", "v1beta", "v1alpha", ga.APIVersion)
	}

	apiKey := ga.APIKey
	if apiKey == "" {
		apiKey = firstEnv("GEMINI_API_KEY", "GOOGLE_API_KEY")
		if apiKey == "" {
			return nil, errors.New("Google AI requires setting GEMINI_API_KEY or GOOGLE_API_KEY in the environment. You can get an API key at https://ai.google.dev")
		}
	}

	// The SDK defaults the Gemini API to v1, which does not serve context
	// caching, so the plugin keeps v1beta unless told otherwise.
	apiVersion := ga.APIVersion
	if apiVersion == "" && os.Getenv("GOOGLE_GENAI_API_VERSION") == "" {
		apiVersion = "v1beta"
	}
	gc := genai.ClientConfig{
		Backend:    genai.BackendGeminiAPI,
		APIKey:     apiKey,
		HTTPClient: httpClientOrDefault(ga.HTTPClient),
		HTTPOptions: genai.HTTPOptions{
			BaseURL:    ga.BaseURL,
			Headers:    mergedHeaders(ga.Headers),
			APIVersion: apiVersion,
		},
	}

	client, err := genai.NewClient(ctx, &gc)
	if err != nil {
		return nil, fmt.Errorf("GoogleAI.Init: %w", err)
	}
	ga.gclient = client
	ga.initted = true

	return nil, nil
}

// Init initializes the Vertex AI client. It registers no actions up front;
// models and embedders are resolved on demand via "vertexai/<id>" (see
// [VertexAI]). Configure [VertexAI.Models] or [VertexAI.Embedders] only to
// override capabilities for a specific ID.
func (v *VertexAI) Init(ctx context.Context) ([]action.Any, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.initted {
		return nil, errors.New("plugin already initialized")
	}

	switch v.APIVersion {
	case "", "v1", "v1beta1":
	default:
		return nil, fmt.Errorf("Vertex AI APIVersion must be %q or %q, got %q", "v1", "v1beta1", v.APIVersion)
	}

	gc := genai.ClientConfig{
		Backend: genai.BackendVertexAI,
		HTTPOptions: genai.HTTPOptions{
			BaseURL:    v.BaseURL,
			Headers:    mergedHeaders(v.Headers),
			APIVersion: v.APIVersion,
		},
	}

	apiKey, keySource, err := v.expressAPIKey()
	if err != nil {
		return nil, err
	}
	switch {
	case apiKey != "":
		// Express Mode: the API key alone authenticates; no project,
		// location, or credentials are involved.
		if keySource != "" {
			// Breadcrumb for the ambient-key case: a Gemini Developer API
			// key in these variables is not valid for Vertex AI and fails
			// each request with PERMISSION_DENIED, so name where the key
			// came from.
			logger.Info(ctx, "Vertex AI: using Express Mode API key from environment", "variable", keySource)
		}
		gc.APIKey = apiKey
		gc.HTTPClient = httpClientOrDefault(v.HTTPClient)
	case v.customEndpointOnly():
		// A base URL with no project, location, key, or credentials routes
		// everything to the endpoint as-is; the endpoint owns
		// authentication. Mirrors the SDK, which accepts a custom base URL
		// as sufficient configuration on its own.
		gc.HTTPClient = httpClientOrDefault(v.HTTPClient)
	default:
		projectID := v.ProjectID
		if projectID == "" {
			projectID = os.Getenv("GOOGLE_CLOUD_PROJECT")
			if projectID == "" {
				return nil, errors.New("Vertex AI requires setting GOOGLE_CLOUD_PROJECT in the environment, or an Express Mode API key in VERTEX_API_KEY or GOOGLE_API_KEY. You can get a project ID at https://console.cloud.google.com/home/dashboard")
			}
		}

		location := v.Location
		if location == "" {
			location = vertexLocationFromEnv()
			if location == "" {
				return nil, errors.New("Vertex AI requires setting GOOGLE_CLOUD_LOCATION or GOOGLE_CLOUD_REGION in the environment. You can get a location at https://cloud.google.com/vertex-ai/docs/general/locations")
			}
		}

		// Project and Region values gets validated by genai SDK upon client creation
		gc.Project = projectID
		gc.Location = location

		if v.HTTPClient != nil {
			if v.Credentials != nil {
				return nil, errors.New("Vertex AI: HTTPClient and Credentials are mutually exclusive; a custom HTTP client must handle authentication itself")
			}
			gc.HTTPClient = v.HTTPClient
		} else {
			cred := v.Credentials
			if cred == nil {
				var err error
				cred, err = credentials.DetectDefault(&credentials.DetectOptions{
					Scopes: []string{"https://www.googleapis.com/auth/cloud-platform"},
				})
				if err != nil {
					return nil, fmt.Errorf("failed to find default credentials: %w", err)
				}
			}
			quotaProjectID, err := cred.QuotaProjectID(ctx)
			if err != nil {
				return nil, fmt.Errorf("failed to get quota project ID: %w", err)
			}
			var headers http.Header
			if quotaProjectID != "" {
				headers = http.Header{
					"X-Goog-User-Project": []string{quotaProjectID},
				}
			}
			httpClient, err := httptransport.NewClient(&httptransport.Options{
				Credentials:      cred,
				BaseRoundTripper: http.DefaultTransport,
				Headers:          headers,
			})
			if err != nil {
				return nil, fmt.Errorf("failed to create http client: %w", err)
			}
			gc.HTTPClient = httpClient
		}
	}

	client, err := genai.NewClient(ctx, &gc)
	if err != nil {
		return nil, fmt.Errorf("VertexAI.Init: %w", err)
	}
	v.gclient = client
	v.initted = true

	return nil, nil
}

// Client returns the underlying Google GenAI SDK client used by the plugin.
// It gives access to service features that Genkit does not wrap, such as the
// Files, Caches, Batches, and Tunings APIs. It returns an error if the plugin
// has not been initialized.
func (ga *GoogleAI) Client() (*genai.Client, error) {
	ga.mu.Lock()
	defer ga.mu.Unlock()
	if !ga.initted {
		return nil, status.Errorf(status.ErrFailedPrecondition, "GoogleAI plugin not initialized")
	}
	return ga.gclient, nil
}

// Client returns the underlying Google GenAI SDK client used by the plugin;
// see [GoogleAI.Client].
func (v *VertexAI) Client() (*genai.Client, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if !v.initted {
		return nil, status.Errorf(status.ErrFailedPrecondition, "VertexAI plugin not initialized")
	}
	return v.gclient, nil
}
