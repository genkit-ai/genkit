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

package compat_oai

import (
	"context"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
)

// newResponsesModel wraps [OpenAICompatible.generateResponses] in an
// unregistered model with the Responses config schema, for the tests.
func newResponsesModel(o *OpenAICompatible, id string, opts genkit.ModelOptions, ro hooks.ResponsesOptions) *genkit.Model {
	o.checkInitted()
	if opts.ConfigSchema == nil {
		opts.ConfigSchema = responsesConfigSchema()
	}
	if opts.Label == "" {
		opts.Label = providerLabel(o.Provider, id)
	}
	if opts.Supports == nil {
		supports := responsesSupports()
		opts.Supports = &supports
	}
	ro.EncryptedReasoning = true
	ro.NoMedia = !opts.Supports.Media
	return genkit.NewModel(action.NewName(o.Provider, id), &opts, func(
		ctx context.Context,
		input *genkit.ModelRequest,
		config ResponsesConfig,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		return o.generateResponses(ctx, id, input, config, ro, cb)
	})
}
