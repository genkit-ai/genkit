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

import "genkit.dev/genkit/v2"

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

// ResponsesOptions are the per-model settings of a model served over the
// Responses API.
type ResponsesOptions struct {
	// NoStreaming marks a model that rejects streaming: a streaming request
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

// NewResponsesModel creates an unregistered model served over OpenAI's
// Responses API for a *compat_oai.OpenAICompatible.
var NewResponsesModel func(o any, id string, opts genkit.ModelOptions, ro ResponsesOptions) *genkit.Model

// ResponsesSupports returns what a model served over the Responses API
// supports. Each call returns a fresh value.
var ResponsesSupports func() genkit.ModelSupports
