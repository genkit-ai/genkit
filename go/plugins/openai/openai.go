// Copyright 2026 Google LLC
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

package openai

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"sync"
	"time"

	oa "github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"

	oai "genkit.dev/genkit/plugins/openai/internal/responses"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
)

const (
	provider          = "openai"
	openAILabelPrefix = "OpenAI"
)

// OpenAI is a Genkit plugin for interacting with OpenAI services.
type OpenAI struct {
	APIKey  string                 // If not provided, defaults to OPENAI_API_KEY.
	BaseURL string                 // Optional. If not provided, defaults to OPENAI_BASE_URL.
	Opts    []option.RequestOption // Optional SDK request options appended after API key and base URL.

	client      oa.Client
	mu          sync.Mutex
	initted     bool
	models      []string
	lastUpdated time.Time
}

// Name returns the name of the plugin.
func (o *OpenAI) Name() string {
	return provider
}

// Init initializes the OpenAI plugin.
func (o *OpenAI) Init(ctx context.Context) ([]action.Any, error) {

	o.mu.Lock()
	defer o.mu.Unlock()
	if o.initted {
		return nil, errors.New("openai: plugin already initialized")
	}

	apiKey := o.APIKey
	if apiKey == "" {
		apiKey = os.Getenv("OPENAI_API_KEY")
	}
	if apiKey == "" {
		return nil, errors.New("openai: set OPENAI_API_KEY in the environment or APIKey on the plugin")
	}

	opts := []option.RequestOption{option.WithAPIKey(apiKey)}
	baseURL := o.BaseURL
	if baseURL == "" {
		baseURL = os.Getenv("OPENAI_BASE_URL")
	}
	if baseURL != "" {
		opts = append(opts, option.WithBaseURL(baseURL))
	}
	if len(o.Opts) > 0 {
		opts = append(opts, o.Opts...)
	}

	o.client = oa.NewClient(opts...)
	// openai-go's option.WithBaseURL mutates its captured URL on the first
	// request when the path lacks a trailing slash, which races under
	// concurrent first requests. Apply the options once here; the nil HTTP
	// client stops before any I/O.
	_ = o.client.Execute(ctx, http.MethodGet, "", nil, nil, option.WithHTTPClient(nil))
	o.initted = true
	return nil, nil
}

// NewModel creates an unregistered model with the given name, described by
// opts. Register it with [genkit.Genkit.RegisterActions]. Models the API
// lists are resolved on first use without this.
func (o *OpenAI) NewModel(name string, opts genkit.ModelOptions) *genkit.Model {
	o.mu.Lock()
	initted := o.initted
	o.mu.Unlock()
	if !initted {
		panic("openai: NewModel called before the plugin was initialized by genkit.Init")
	}
	if opts.Label == "" {
		opts.Label = fmt.Sprintf("%s - %s", openAILabelPrefix, name)
	}
	return oai.DefineModel(o.client, provider, name, opts)
}

// ListActions lists all actions supported by the OpenAI plugin.
func (o *OpenAI) ListActions(ctx context.Context) ([]action.Desc, error) {
	models, err := o.getModels(ctx)
	if err != nil {
		return nil, fmt.Errorf("openai: listing models: %w", err)
	}

	actions := make([]action.Desc, 0, len(models))
	for _, name := range models {
		actions = append(actions, oai.DefineModel(o.client, provider, name, modelOptions(name)).Desc())
	}
	return actions, nil
}

// ModelRef returns a reference to the OpenAI model id with config, for
// [genkit.WithModel].
func ModelRef(id string, config *responses.ResponseNewParams) genkit.ModelRef {
	if config == nil {
		// A typed nil would read as a config to the framework.
		return genkit.NewModelRef(action.NewName(provider, id), nil)
	}
	return genkit.NewModelRef(action.NewName(provider, id), config)
}

// ResolveAction resolves an action with the given name.
func (o *OpenAI) ResolveAction(atype action.Type, id string) action.Any {
	switch atype {
	case action.TypeModel:
		return oai.DefineModel(o.client, provider, id, modelOptions(id))
	}
	return nil
}

// getModels returns the list of available models, using a cache if available.
func (o *OpenAI) getModels(ctx context.Context) ([]string, error) {
	// The lock isn't held across the network call; concurrent misses may
	// both fetch, and the later result wins.
	o.mu.Lock()
	if !o.lastUpdated.IsZero() && time.Since(o.lastUpdated) < time.Hour {
		models := o.models
		o.mu.Unlock()
		return models, nil
	}
	client := o.client
	o.mu.Unlock()

	models, err := listModels(ctx, &client)
	if err != nil {
		return nil, err
	}

	o.mu.Lock()
	o.models = models
	o.lastUpdated = time.Now()
	o.mu.Unlock()
	return models, nil
}

// modelOptions describes a model the API lists, the same way whether it is
// listed or resolved.
func modelOptions(id string) genkit.ModelOptions {
	opts := defaultOpenAIOpts
	opts.Label = fmt.Sprintf("%s - %s", openAILabelPrefix, id)
	return opts
}
