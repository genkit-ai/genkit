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

// Package hooks lets the provider plugins built on compat_oai change settings
// that are not part of its public API.
package hooks

import (
	"context"

	"genkit.dev/genkit/v2"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/responses"
)

// SetObjectSchemaRoot records that a provider's json_schema response format
// accepts only an object at the schema root, as OpenAI's does. A JSON output
// schema with any other root is then sent wrapped in an object, and the reply
// is unwrapped. Its argument is a *compat_oai.OpenAICompatible; compat_oai
// installs the function when it is loaded, so it is set wherever the type
// can be used.
var SetObjectSchemaRoot func(o any)

// OnOpenAIHost reports whether a *compat_oai.OpenAICompatible sends requests
// to OpenAI's own API: api.openai.com or a regional *.api.openai.com host,
// over HTTPS on the default port. It panics before Init.
var OnOpenAIHost func(o any) bool

// ProviderLabel is the label of a model a plugin does not curate:
// "provider - name".
var ProviderLabel func(provider, name string) string

// ResponsesOptions is how [GenerateResponses] serves a model.
type ResponsesOptions struct {
	// NoStreaming is for a model that rejects streaming: a streaming request
	// to it gets the whole reply as one chunk.
	NoStreaming bool
	// EncryptedReasoning asks for encrypted reasoning under store false, so
	// reasoning replays without a stored response. Only reasoning models
	// take it; others reject the request.
	EncryptedReasoning bool
	// NoMedia is for a model that reads no media: media a tool returns is
	// sent as a note.
	NoMedia bool
}

// The functions below let the openai plugin, whose models pick the API per
// request, serve a request over either API. Their o is a
// *compat_oai.OpenAICompatible; compat_oai installs them when it is loaded.
var (
	// GenerateChat serves input over Chat Completions with the SDK's
	// request params as config. supports is what the model claims.
	GenerateChat func(o any, ctx context.Context, id string, supports *genkit.ModelSupports, input *genkit.ModelRequest, config openai.ChatCompletionNewParams, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error)
	// GenerateResponses serves input over the Responses API.
	GenerateResponses func(o any, ctx context.Context, id string, input *genkit.ModelRequest, config responses.ResponseNewParams, ro ResponsesOptions, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error)
	// ResponsesSupports returns a fresh copy of what a model served over
	// the Responses API supports.
	ResponsesSupports func() genkit.ModelSupports
	// ResponsesConfigSchema and ChatConfigSchema return the config schema
	// of a model served over each API. They are shared: copy one before
	// changing it.
	ResponsesConfigSchema func() map[string]any
	ChatConfigSchema      func() map[string]any
)
