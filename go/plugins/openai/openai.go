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
	o.initted = true
	return nil, nil
}

// NewModel creates an unregistered model with the given name, described by
// opts. Register it with [genkit.Genkit.RegisterActions]. Models the API
// lists are resolved on first use without this.
func (o *OpenAI) NewModel(name string, opts genkit.ModelOptions) *genkit.Model {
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
		actions = append(actions, newModel(o.client, name, name, defaultOpenAIOpts).Desc())
	}
	return actions, nil
}

// Model returns a previously registered model.
func Model(g *genkit.Genkit, name string) *genkit.Model {
	return g.LookupModel(action.NewName(provider, name))
}

// IsDefinedModel returns whether a model is already defined.
func IsDefinedModel(g *genkit.Genkit, name string) bool {
	return g.LookupModel(action.NewName(provider, name)) != nil
}

// ResolveAction resolves an action with the given name.
func (o *OpenAI) ResolveAction(atype action.Type, id string) action.Any {
	switch atype {
	case action.TypeModel:
		return newModel(o.client, id, id, genkit.ModelOptions{
			Label:    fmt.Sprintf("%s - %s", openAILabelPrefix, id),
			Stage:    genkit.ModelStageStable,
			Versions: []string{},
			Supports: defaultOpenAIOpts.Supports,
		})
	}
	return nil
}

// getModels returns the list of available models, using a cache if available.
func (o *OpenAI) getModels(ctx context.Context) ([]string, error) {
	o.mu.Lock()
	defer o.mu.Unlock()

	if !o.lastUpdated.IsZero() && time.Since(o.lastUpdated) < time.Hour {
		return o.models, nil
	}

	models, err := listModels(ctx, &o.client)
	if err != nil {
		return nil, err
	}

	o.models = models
	o.lastUpdated = time.Now()
	return models, nil
}

// newModel creates a model without registering it.
func newModel(client oa.Client, name, apiModelName string, opts genkit.ModelOptions) *genkit.Model {
	config := &responses.ResponseNewParams{}

	meta := &genkit.ModelOptions{
		Label:        opts.Label,
		Supports:     opts.Supports,
		Versions:     opts.Versions,
		ConfigSchema: oai.ConfigSchema(config),
		Stage:        opts.Stage,
	}

	targetModel := name
	if apiModelName != "" {
		targetModel = apiModelName
	}

	fn := func(
		ctx context.Context,
		input *genkit.ModelRequest,
		_ responses.ResponseNewParams,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		return oai.Generate(ctx, client, targetModel, input, cb)
	}

	return genkit.NewModel(action.NewName(provider, name), meta, fn)
}
