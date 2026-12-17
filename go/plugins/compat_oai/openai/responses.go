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

package openai

import (
	"strings"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"

	"genkit.dev/genkit/plugins/compat_oai"
	"genkit.dev/genkit/v2"
	"github.com/openai/openai-go/responses"
)

// responsesOnlyModels are the model IDs OpenAI serves only over the Responses
// API (/v1/responses). A dated or otherwise suffixed ID (o3-pro-2025-06-10)
// routes like its base.
var responsesOnlyModels = []string{
	"gpt-5-pro",
	"gpt-5.2-pro",
	"gpt-5.4-pro",
	"gpt-5.5-pro",
	"gpt-5-codex",
	"gpt-5.1-codex",
	"gpt-5.1-codex-mini",
	"gpt-5.1-codex-max",
	"gpt-5.2-codex",
	"gpt-5.3-codex",
	"codex-mini-latest",
	"o1-pro",
	"o3-pro",
	"gpt-5.6-cyber",
}

// servedResponsesOnlyModels are the [responsesOnlyModels] OpenAI still serves.
// Only these register at Init. Most of the others are shut down (o1-pro,
// o3-pro and gpt-5-pro among them); they stay in the list so a named one is
// sent to the Responses API, which answers with its own error.
var servedResponsesOnlyModels = []string{
	"gpt-5.2-pro",
	"gpt-5.4-pro",
	"gpt-5.5-pro",
	"gpt-5.3-codex",
}

// deprecatedResponsesOnlyModels are the [servedResponsesOnlyModels] with an
// announced shutdown, marked deprecated. gpt-5.3-codex shuts down 2027-04-01.
var deprecatedResponsesOnlyModels = []string{"gpt-5.3-codex"}

// nonStreamingResponsesModels are the [responsesOnlyModels] that reject
// stream: true. A suffixed ID matches like its base.
var nonStreamingResponsesModels = []string{"o1-pro", "o3-pro"}

// isNonStreamingResponsesModel reports whether id names a model that rejects
// streaming on the Responses API.
func isNonStreamingResponsesModel(id string) bool {
	id = strings.TrimPrefix(id, provider+"/")
	if base, ok := fineTuneBase(id); ok {
		id = base
	}
	for _, base := range nonStreamingResponsesModels {
		if id == base || strings.HasPrefix(id, base+"-") {
			return true
		}
	}
	return false
}

// isResponsesOnlyModel reports whether id names a model OpenAI serves only
// over the Responses API: one of [responsesOnlyModels] or a suffixed form of
// one. A fine-tuned model is judged by its base model.
func isResponsesOnlyModel(id string) bool {
	id = strings.TrimPrefix(id, provider+"/")
	if base, ok := fineTuneBase(id); ok {
		id = base
	}
	for _, base := range responsesOnlyModels {
		if id == base || strings.HasPrefix(id, base+"-") {
			return true
		}
	}
	return false
}

// servesResponses reports whether the plugin serves id over the Responses
// API: a Responses-only model, on OpenAI's own host. A gateway or proxy may
// not serve /v1/responses, so elsewhere the model is served over Chat
// Completions.
func (o *OpenAI) servesResponses(id string) bool {
	return isResponsesOnlyModel(id) && hooks.OnOpenAIHost(&o.openAICompatible)
}

// newResponsesModel creates an OpenAI model served over the Responses API
// without registering it.
func (o *OpenAI) newResponsesModel(id string) *genkit.Model {
	return hooks.NewResponsesModel(&o.openAICompatible, id, o.responsesModelOptions(id), hooks.ResponsesOptions{NoStreaming: isNonStreamingResponsesModel(id)})
}

// responsesModelOptions is [OpenAI.modelOptions] for a model served over the
// Responses API.
func (o *OpenAI) responsesModelOptions(id string) genkit.ModelOptions {
	supports := hooks.ResponsesSupports()
	stage := genkit.ModelStageStable
	base := strings.TrimPrefix(id, provider+"/")
	for _, d := range deprecatedResponsesOnlyModels {
		if base == d || strings.HasPrefix(base, d+"-") {
			stage = genkit.ModelStageDeprecated
		}
	}
	return compat_oai.ModelOptionsFor(provider, id, nil, genkit.ModelOptions{
		Supports: &supports,
		Versions: []string{},
		Stage:    stage,
	}, o.Models)
}

// ResponsesConfig is the config of a model served over the Responses API:
// the SDK's responses.ResponseNewParams, embedded. Pass it to
// genkit.WithConfig, or use [ResponsesModelRef], which takes the params
// directly.
type ResponsesConfig = compat_oai.ResponsesConfig

// ResponsesModelRef names an OpenAI model served over the Responses API and
// carries the config to generate with. The config is the OpenAI SDK's
// Responses request params; a nil config leaves the request's config unset.
//
//	genkit.WithModel(openai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{
//		Reasoning: shared.ReasoningParam{Effort: shared.ReasoningEffortHigh},
//	}))
//
// Only the models OpenAI serves over the Responses API alone, such as the
// codex and -pro models, are served over it, and only on OpenAI's own host.
// Behind a custom base URL (WithBaseURL or OPENAI_BASE_URL) the same model is
// served over Chat Completions and takes [ModelRef]'s config instead, so a
// Responses config fails validation there.
//
// Config.Tools takes built-in tools OpenAI runs, such as web search or code
// interpreter; declare tools your app runs with genkit.WithTools().
func ResponsesModelRef(id string, config *responses.ResponseNewParams) genkit.ModelRef {
	if config == nil {
		return genkit.NewModelRef(compat_oai.ActionName(provider, id), nil)
	}
	return genkit.NewModelRef(compat_oai.ActionName(provider, id), &compat_oai.ResponsesConfig{ResponseNewParams: *config})
}
