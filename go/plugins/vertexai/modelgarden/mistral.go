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

package modelgarden

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	genkit "github.com/firebase/genkit/go/v2"
	"github.com/firebase/genkit/go/v2/ai"
	"github.com/firebase/genkit/go/v2/core/api"
	"github.com/firebase/genkit/go/v2/plugins/compat_oai"
	"github.com/openai/openai-go/option"
	"golang.org/x/oauth2"
	"golang.org/x/oauth2/google"
)

const (
	mistralPluginName = "vertex-model-garden-mistral"
	mistralPublisher  = "mistralai"
)

// Mistral is a Genkit plugin for interacting with Mistral and Codestral MaaS
// models in Vertex AI Model Garden. The JS equivalent uses the native
// @mistralai/mistralai-gcp SDK; no maintained Mistral-GCP SDK exists for Go,
// and unlike Meta Llama, Mistral on Vertex is not served by the OpenAI-
// compatible chat completions endpoint. Requests are routed to per-model
// rawPredict / streamRawPredict URLs via a custom HTTP transport, while the
// rest of the OpenAI-shaped request and response handling is reused from
// compat_oai.
type Mistral struct {
	// ProjectID is the Google Cloud project to use for Vertex AI. If empty,
	// the value of the environment variable GOOGLE_CLOUD_PROJECT or
	// GCLOUD_PROJECT will be consulted in that order.
	ProjectID string
	// Location is the Vertex AI location (e.g. "us-central1"). If empty, the
	// value of GOOGLE_CLOUD_LOCATION or GOOGLE_CLOUD_REGION will be
	// consulted.
	Location string

	mu      sync.Mutex
	initted bool
	oai     compat_oai.OpenAICompatible
}

// Name returns the name of the plugin.
func (m *Mistral) Name() string { return mistralPluginName }

// Init initializes the Vertex AI Model Garden Mistral plugin and registers
// all known Mistral/Codestral MaaS models.
func (m *Mistral) Init(ctx context.Context) ([]api.Action, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.initted {
		return nil, errors.New("plugin already initialized")
	}

	projectID, location, err := resolveVertexMaasEnv(m.ProjectID, m.Location)
	if err != nil {
		return nil, err
	}

	// The token source and oauth2 client outlive Init's ctx — they back every
	// future generate call. Detach from Init's cancellation so a short-lived
	// ctx doesn't break token refreshes later, while still propagating ctx
	// values (trace IDs, loggers) into refresh calls.
	bgCtx := context.WithoutCancel(ctx)
	ts, err := google.DefaultTokenSource(bgCtx, "https://www.googleapis.com/auth/cloud-platform")
	if err != nil {
		return nil, fmt.Errorf("modelgarden mistral: obtaining default Google token source: %w", err)
	}
	httpClient := oauth2.NewClient(bgCtx, ts)
	// Wrap the oauth2 transport with one that rewrites /chat/completions
	// requests to Vertex's per-model rawPredict URLs. The inner oauth2
	// transport still adds the Bearer token.
	httpClient.Transport = &mistralVertexTransport{
		inner:    httpClient.Transport,
		project:  projectID,
		location: location,
	}

	// baseURL is a sentinel: the actual outbound URL is built by
	// mistralVertexTransport. The openai-go SDK appends "/chat/completions"
	// to this base, which the transport then detects and rewrites.
	baseURL := fmt.Sprintf("https://%s-aiplatform.googleapis.com/v1", location)

	m.oai.Provider = provider
	m.oai.Opts = []option.RequestOption{
		option.WithBaseURL(baseURL),
		option.WithHTTPClient(httpClient),
	}

	actions, err := m.oai.Init(ctx)
	if err != nil {
		return nil, err
	}

	for name, opts := range MistralModels {
		act, ok := m.oai.DefineModel(provider, name, opts).(api.Action)
		if !ok {
			return nil, fmt.Errorf("modelgarden: Mistral model %q does not implement api.Action", name)
		}
		actions = append(actions, act)
	}

	m.initted = true
	return actions, nil
}

// MistralModel returns the Mistral/Codestral [ai.Model] with the given id,
// or nil if it was not defined. Both bare ids ("mistral-small-2503") and
// publisher-qualified ids ("mistralai/mistral-small-2503") resolve to the
// same registered model.
func MistralModel(g *genkit.Genkit, id string) ai.Model {
	id = strings.TrimPrefix(id, mistralPublisher+"/")
	return genkit.LookupModel(g, api.NewName(provider, id))
}

// DefineModel adds a Mistral model to the registry. The optional
// "mistralai/" publisher prefix on name is stripped so registration stays in
// the bare-id namespace.
func (m *Mistral) DefineModel(name string, opts *ai.ModelOptions) (ai.Model, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.initted {
		return nil, fmt.Errorf("modelgarden mistral: plugin not initialized")
	}
	if opts == nil {
		return nil, fmt.Errorf("DefineModel called with nil ai.ModelOptions")
	}
	name = strings.TrimPrefix(name, mistralPublisher+"/")
	return m.oai.DefineModel(provider, name, *opts), nil
}
