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

// Package openai provides a Genkit plugin for OpenAI's models and embedders.
package openai

import (
	"context"
	"errors"
	"maps"
	"os"
	"regexp"
	"slices"
	"strings"

	genkit "github.com/firebase/genkit/go/v2"
	"github.com/firebase/genkit/go/v2/ai"
	"github.com/firebase/genkit/go/v2/core/api"
	"github.com/firebase/genkit/go/v2/plugins/compat_oai"
	"github.com/firebase/genkit/go/v2/plugins/internal"
	openaiGo "github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

const provider = "openai"

// TextEmbeddingConfig is the per-request config for OpenAI embedders.
//
// It is an alias for [compat_oai.EmbeddingConfig], the config every plugin in
// this family embeds with, which carries two fields beyond the Dimensions and
// EncodingFormat this type had through v1.11.0: a per-request APIKey override
// and a User identifier. Dimensions and EncodingFormat keep their names,
// types, order, and JSON tags, so keyed literals and the wire format are
// unchanged. An unkeyed literal (TextEmbeddingConfig{256, "float"}) no longer
// compiles, since Go requires one value per field; go vet's composites check
// flags those already.
type TextEmbeddingConfig = compat_oai.EmbeddingConfig

// Capability sets shared by the entries below.
var (
	multimodal = ai.ModelSupports{
		Multiturn:   true,
		Tools:       true,
		SystemRole:  true,
		Media:       true,
		ToolChoice:  true,
		Output:      []string{"text", "json"},
		Constrained: ai.ConstrainedSupportAll,
	}
	// multimodalNoTools is for models that cannot call tools through Chat
	// Completions.
	multimodalNoTools = ai.ModelSupports{
		Multiturn:   true,
		SystemRole:  true,
		Media:       true,
		Output:      []string{"text", "json"},
		Constrained: ai.ConstrainedSupportAll,
	}
	// searchSupports is for gpt-5-search-api, which takes no tools and ignores
	// image input.
	searchSupports = ai.ModelSupports{
		Multiturn:   true,
		SystemRole:  true,
		Output:      []string{"text", "json"},
		Constrained: ai.ConstrainedSupportAll,
	}
)

// mediaTypes are the media OpenAI's chat completions read: images, audio
// (wav and mp3, on the audio models), and PDF, the only file type chat
// completions take.
var mediaTypes = []string{"image/*", "audio/*", "application/pdf"}

// supportedModels curates capabilities for well-known OpenAI models. It is not
// the set of usable models: any OpenAI model resolves on demand, so an ID
// absent here still works. Dated snapshots are folded into Versions rather
// than registered as separate models. A snapshot of a model here takes that
// model's entry (see [curatedModels]); any other ID, a fine-tune included,
// takes [dynamicModelOptions]. Model IDs are spelled out rather than taken
// from the SDK's ChatModel constants, which trail the catalog by whichever SDK
// version go.mod pins.
//
// Models are dropped from here once OpenAI shuts them down, and marked
// deprecated once a shutdown date is announced for them.
//
// The "pro" tiers (gpt-5-pro, gpt-5.2-pro, gpt-5.4-pro, gpt-5.5-pro) are
// absent because only the Responses API serves them. Image, speech,
// realtime, transcription, and moderation models are absent because they are
// not chat models. Audio chat models (gpt-audio-*) are not curated but are
// listed and resolve dynamically.
//
// gpt-5.4 and later chat models, except those that advertise no tools, call
// tools in Chat Completions only with reasoning_effort "none": gpt-5.4,
// gpt-5.4-mini, gpt-5.4-nano, gpt-5.5, the gpt-5.6 models, gpt-6-sol,
// gpt-6-luna and gpt-6.1-terra.
var supportedModels = map[string]ai.ModelOptions{
	// GPT-6, the current frontier family. No dated snapshots yet. Astra and
	// gpt-6.1-sol call tools only through the Responses API.
	"gpt-6-astra": {
		Label:    "OpenAI GPT-6 Astra",
		Supports: &multimodalNoTools,
		Versions: []string{"gpt-6-astra"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-6.1-sol": {
		Label:    "OpenAI GPT-6.1 Sol",
		Supports: &multimodalNoTools,
		Versions: []string{"gpt-6.1-sol"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-6.1-terra": {
		Label:    "OpenAI GPT-6.1 Terra",
		Supports: &multimodal,
		Versions: []string{"gpt-6.1-terra"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-6-sol": {
		Label:    "OpenAI GPT-6 Sol",
		Supports: &multimodal,
		Versions: []string{"gpt-6-sol"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-6-luna": {
		Label:    "OpenAI GPT-6 Luna",
		Supports: &multimodal,
		Versions: []string{"gpt-6-luna"},
		Stage:    ai.ModelStageStable,
	},

	// GPT-5.6. No dated snapshots yet; the bare gpt-5.6 alias routes to sol
	// and resolves dynamically.
	"gpt-5.6-sol": {
		Label:    "OpenAI GPT-5.6 Sol",
		Supports: &multimodal,
		Versions: []string{"gpt-5.6-sol"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-5.6-terra": {
		Label:    "OpenAI GPT-5.6 Terra",
		Supports: &multimodal,
		Versions: []string{"gpt-5.6-terra"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-5.6-luna": {
		Label:    "OpenAI GPT-5.6 Luna",
		Supports: &multimodal,
		Versions: []string{"gpt-5.6-luna"},
		Stage:    ai.ModelStageStable,
	},

	"gpt-5-search-api": {
		Label:    "OpenAI GPT-5 Search API",
		Supports: &searchSupports,
		Versions: []string{"gpt-5-search-api", "gpt-5-search-api-2025-10-14"},
		Stage:    ai.ModelStageStable,
	},

	"gpt-5.5": {
		Label:    "OpenAI GPT-5.5",
		Supports: &multimodal,
		Versions: []string{"gpt-5.5", "gpt-5.5-2026-04-23"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-5.4": {
		Label:    "OpenAI GPT-5.4",
		Supports: &multimodal,
		Versions: []string{"gpt-5.4", "gpt-5.4-2026-03-05"},
		Stage:    ai.ModelStageStable,
	},
	"gpt-5.4-mini": {
		Label:    "OpenAI GPT-5.4-mini",
		Supports: &multimodal,
		Versions: []string{"gpt-5.4-mini", "gpt-5.4-mini-2026-03-17"},
		Stage:    ai.ModelStageStable,
	},
	// Shuts down 2027-04-01.
	"gpt-5.4-nano": {
		Label:    "OpenAI GPT-5.4-nano",
		Supports: &multimodal,
		Versions: []string{"gpt-5.4-nano", "gpt-5.4-nano-2026-03-17"},
		Stage:    ai.ModelStageDeprecated,
	},
	"gpt-5.2": {
		Label:    "OpenAI GPT-5.2",
		Supports: &multimodal,
		Versions: []string{"gpt-5.2", "gpt-5.2-2025-12-11"},
		Stage:    ai.ModelStageStable,
	},
	// Shuts down 2027-04-01.
	"gpt-5.1": {
		Label:    "OpenAI GPT-5.1",
		Supports: &multimodal,
		Versions: []string{"gpt-5.1", "gpt-5.1-2025-11-13"},
		Stage:    ai.ModelStageDeprecated,
	},

	// GPT-5 and o3 shut down 2026-12-11.
	"gpt-5": {
		Label:    "OpenAI GPT-5",
		Supports: &multimodal,
		Versions: []string{"gpt-5", "gpt-5-2025-08-07"},
		Stage:    ai.ModelStageDeprecated,
	},
	"gpt-5-mini": {
		Label:    "OpenAI GPT-5-mini",
		Supports: &multimodal,
		Versions: []string{"gpt-5-mini", "gpt-5-mini-2025-08-07"},
		Stage:    ai.ModelStageDeprecated,
	},
	"gpt-5-nano": {
		Label:    "OpenAI GPT-5-nano",
		Supports: &multimodal,
		Versions: []string{"gpt-5-nano", "gpt-5-nano-2025-08-07"},
		Stage:    ai.ModelStageDeprecated,
	},
	"o3": {
		Label:    "OpenAI o3",
		Supports: &multimodal,
		Versions: []string{"o3", "o3-2025-04-16"},
		Stage:    ai.ModelStageDeprecated,
	},

	// The GPT-4.1 and GPT-4o snapshots shut down 2027-01-14, and each alias
	// resolves to one of them.
	"gpt-4.1": {
		Label:    "OpenAI GPT-4.1",
		Supports: &multimodal,
		Versions: []string{"gpt-4.1", "gpt-4.1-2025-04-14"},
		Stage:    ai.ModelStageDeprecated,
	},
	"gpt-4.1-mini": {
		Label:    "OpenAI GPT-4.1-mini",
		Supports: &multimodal,
		Versions: []string{"gpt-4.1-mini", "gpt-4.1-mini-2025-04-14"},
		Stage:    ai.ModelStageDeprecated,
	},
	"gpt-4o": {
		Label:    "OpenAI GPT-4o",
		Supports: &multimodal,
		Versions: []string{"gpt-4o", "gpt-4o-2024-11-20", "gpt-4o-2024-08-06"},
		Stage:    ai.ModelStageDeprecated,
	},
	"gpt-4o-mini": {
		Label:    "OpenAI GPT-4o-mini",
		Supports: &multimodal,
		Versions: []string{"gpt-4o-mini", "gpt-4o-mini-2024-07-18"},
		Stage:    ai.ModelStageDeprecated,
	},
}

// dynamicModelOptions is advertised for OpenAI models that resolve dynamically
// and are neither in supportedModels nor a snapshot of a model there.
var dynamicModelOptions = ai.ModelOptions{
	Supports: &multimodal,
	Versions: []string{},
	Stage:    ai.ModelStageStable,
}

// supportedEmbeddingModels curates capabilities for well-known OpenAI
// embedders.
var supportedEmbeddingModels = map[string]ai.EmbedderOptions{
	"text-embedding-3-large": {
		Dimensions: 3072,
		Label:      "Open AI - Text Embedding 3 Large",
		Supports: &ai.EmbedderSupports{
			Input: []string{"text"},
		},
	},
	"text-embedding-3-small": {
		Dimensions: 1536,
		Label:      "Open AI - Text Embedding 3 Small",
		Supports: &ai.EmbedderSupports{
			Input: []string{"text"},
		},
	},
	"text-embedding-ada-002": {
		Dimensions: 1536,
		Label:      "Open AI - Text Embedding ADA 002",
		Supports: &ai.EmbedderSupports{
			Input: []string{"text"},
		},
	},
}

type OpenAI struct {
	// APIKey is the API key for the OpenAI API. If empty, the values of the environment variable "OPENAI_API_KEY" will be consulted.
	// Request a key at https://platform.openai.com/api-keys
	APIKey string
	// Optional: Opts are additional options for the OpenAI client, applied
	// last so an option here wins over what the plugin composes.
	// Can include other options like WithOrganization, WithBaseURL, etc.
	//
	// The organization and project come from OPENAI_ORG_ID and
	// OPENAI_PROJECT_ID when set; WithOrganization or WithProject here
	// overrides them.
	Opts []option.RequestOption

	// Models overrides what the plugin knows about an OpenAI model, keyed by
	// model ID, bare or provider-prefixed. Every OpenAI model already works
	// without an entry: known IDs carry curated capabilities and the rest take
	// the generic multimodal defaults. Supply an entry only to correct or
	// extend what the plugin resolves, most often for a model released after
	// this version of the plugin or served by a proxy that supports less than
	// OpenAI does.
	//
	//	&openai.OpenAI{Models: map[string]ai.ModelOptions{
	//		"gpt-5.4": {Supports: &ai.ModelSupports{Multiturn: true, Tools: true}},
	//	}}
	//
	// Fields left at their zero value keep what the plugin resolves, so an
	// entry can pin one capability without restating the label or the
	// versions. Entries apply to the models Init registers as well as the ones
	// [OpenAI.ListActions] advertises and [OpenAI.ResolveAction] builds, which
	// is the way to describe a curated model differently: Init has already
	// registered those and nothing can re-register them.
	Models map[string]ai.ModelOptions

	// Embedders is [OpenAI.Models] for embedders, keyed by embedder ID.
	Embedders map[string]ai.EmbedderOptions

	openAICompatible compat_oai.OpenAICompatible
}

// Name implements genkit.Plugin.
func (o *OpenAI) Name() string {
	return provider
}

// Init implements genkit.Plugin.
func (o *OpenAI) Init(ctx context.Context) ([]api.Action, error) {
	apiKey := o.APIKey

	// if api key is not set, get it from environment variable
	if apiKey == "" {
		apiKey = os.Getenv("OPENAI_API_KEY")
	}

	if apiKey == "" {
		return nil, errors.New("openai plugin initialization failed: apiKey is required")
	}

	// The base plugin does not inherit the identity the OpenAI SDK reads from
	// the environment, so that no plugin serving another provider sends
	// OpenAI's credentials to it. This plugin does serve OpenAI, so it applies
	// that identity itself: the key resolved above, plus the organization and
	// project, which keep the meaning the SDK gave them. Opts still come last
	// and win.
	opts := []option.RequestOption{option.WithAPIKey(apiKey)}
	if org := os.Getenv("OPENAI_ORG_ID"); org != "" {
		opts = append(opts, option.WithOrganization(org))
	}
	if project := os.Getenv("OPENAI_PROJECT_ID"); project != "" {
		opts = append(opts, option.WithProject(project))
	}
	o.openAICompatible.Opts = append(opts, o.Opts...)

	o.openAICompatible.Provider = provider
	o.openAICompatible.MediaTypes = mediaTypes
	actions, err := o.openAICompatible.Init(ctx)
	if err != nil {
		return nil, err
	}

	// define default models
	for model := range supportedModels {
		actions = append(actions, o.newModel(model, o.modelOptions(model)))
	}

	// define default embedders
	for name := range supportedEmbeddingModels {
		actions = append(actions, o.newEmbedder(name, o.embedderOptions(name)))
	}

	return actions, nil
}

// newModel creates an OpenAI model without registering it.
func (o *OpenAI) newModel(id string, opts ai.ModelOptions) *ai.ModelAction {
	return o.openAICompatible.NewModel(id, opts)
}

// newEmbedder creates an OpenAI embedder without registering it.
func (o *OpenAI) newEmbedder(id string, opts ai.EmbedderOptions) *ai.EmbedderAction {
	return o.openAICompatible.NewEmbedder(id, &opts)
}

// modelOptions returns the ModelOptions for an OpenAI model ID: curated
// capabilities for a known model and the generic multimodal defaults for the
// rest, with an entry from [OpenAI.Models] overlaid on whichever applies.
//
// Every path that describes a model goes through this one, which is what makes
// a caller's entry authoritative whether Init, ListActions or ResolveAction
// gets there first.
func (o *OpenAI) modelOptions(id string) ai.ModelOptions {
	return compat_oai.ModelOptionsFor(provider, id, curatedModels, dynamicModelOptions, o.Models)
}

// curatedModels is supportedModels plus an entry for each dated snapshot in
// its Versions, so a snapshot that is listed or resolved by name takes its
// model's capabilities and stage (a deprecation included) rather than the
// dynamic defaults. Init registers only the supportedModels entries.
var curatedModels = func() map[string]ai.ModelOptions {
	models := maps.Clone(supportedModels)
	for name, opts := range supportedModels {
		for _, v := range opts.Versions {
			if v == name {
				continue
			}
			snapshot := opts
			snapshot.Label = opts.Label + " " + strings.TrimPrefix(v, name+"-")
			snapshot.Versions = []string{v}
			models[v] = snapshot
		}
	}
	return models
}()

// embedderOptions is [OpenAI.modelOptions] for embedders. An unknown ID has no
// curated entry and takes the caller's alone.
func (o *OpenAI) embedderOptions(id string) ai.EmbedderOptions {
	opts := supportedEmbeddingModels[id]
	if override, ok := internal.LookupOverride(o.Embedders, provider, id); ok {
		return opts.Overlay(override)
	}
	return opts
}

// ModelRef names an OpenAI model and carries the config to generate with, so
// the config is typed at the call site instead of an any the model checks at
// runtime. The config is the OpenAI SDK's request params, the raw request the
// plugin sends; a nil config leaves the request's config unset.
//
//	ai.WithModel(openai.ModelRef("gpt-5.4", &openaiGo.ChatCompletionNewParams{
//		Temperature: openaiGo.Float(0.7),
//	}))
//
// name is the model ID, with or without the provider prefix: "gpt-5.4" and
// "openai/gpt-5.4" name the same model, as they do everywhere else in this
// package.
func ModelRef(id string, config *openaiGo.ChatCompletionNewParams) ai.ModelRef {
	return ai.NewModelRef(compat_oai.ActionName(provider, id), config)
}

// DefineModel builds an OpenAI model and returns it, without registering it.
//
// Deprecated: describe the model through [OpenAI.Models] instead. This method
// builds the model and registers nothing, so the result carries only the
// model's name: generation resolves a model from that name and serves the
// request with the capabilities the plugin resolves, not the ones passed
// here. An entry in Models reaches both paths.
func (o *OpenAI) DefineModel(id string, opts ai.ModelOptions) ai.Model {
	return o.newModel(id, opts)
}

// Model returns a previously registered model.
//
// Deprecated: Generation resolves a model from its name, so looking one up
// first is rarely necessary: pass ai.WithModelName("openai/gpt-5.4") or, to
// carry config with it, [ModelRef]. Use [genkit.LookupModel] when the action
// itself is what you need.
func (o *OpenAI) Model(g *genkit.Genkit, id string) ai.Model {
	return genkit.LookupModel(g, compat_oai.ActionName(provider, id))
}

// NewEmbedderRef names an OpenAI embedder and carries the config to embed
// with, so the config is typed at the call site. A nil config leaves the
// request's options unset.
//
//	ai.WithEmbedder(openai.NewEmbedderRef("text-embedding-3-small", &openai.TextEmbeddingConfig{
//		Dimensions: 256,
//	}))
//
// id is the embedder ID, with or without the provider prefix.
func NewEmbedderRef(id string, config *TextEmbeddingConfig) ai.EmbedderRef {
	return ai.NewEmbedderRef(compat_oai.ActionName(provider, id), config)
}

// EmbedderRef describes an embedding model.
//
// Deprecated: use [NewEmbedderRef], which builds an [ai.EmbedderRef] naming an
// embedder and carrying its typed config, the form generation and embedding
// calls accept.
type EmbedderRef struct {
	Name         string
	ConfigSchema TextEmbeddingConfig // Represents the schema, can be used for default config
	Label        string
	Supports     *ai.EmbedderSupports
	Dimensions   int
}

// DefineEmbedder builds an OpenAI embedder and returns it, without registering
// it.
//
// Deprecated: describe the embedder through [OpenAI.Embedders] instead. Like
// [OpenAI.DefineModel], the embedder this returns is not registered, so
// embedding by that name serves the request with the options the plugin
// resolves rather than the ones passed here.
func (o *OpenAI) DefineEmbedder(id string, opts *ai.EmbedderOptions) ai.Embedder {
	var embedOpts ai.EmbedderOptions
	if opts != nil {
		embedOpts = *opts
	}
	return o.newEmbedder(id, embedOpts)
}

// Embedder returns a previously registered embedder.
//
// Deprecated: Embedding resolves an embedder from its name, so looking one up
// first is rarely necessary: pass ai.WithEmbedderName("openai/text-embedding-3-small")
// or, to carry config with it, [EmbedderRef]. Use [genkit.LookupEmbedder]
// when the action itself is what you need.
func (o *OpenAI) Embedder(g *genkit.Genkit, id string) ai.Embedder {
	return genkit.LookupEmbedder(g, compat_oai.ActionName(provider, id))
}

// ListActions lists the chat models the configured endpoint exposes,
// described by the SDK config schema and the capabilities the plugin resolves
// for each ID, a caller's [OpenAI.Models] entry included. OpenAI's endpoint
// also reports image, speech (TTS), transcription, realtime, embedding,
// moderation, legacy completions and Responses-only models, which Chat
// Completions cannot serve; those are left out (see [isChatModel]). IDs
// outside OpenAI's naming, as a proxy or self-hosted server behind a custom
// base URL may report, are listed, except IDs named after OpenAI's legacy
// completion models, such as davinci-coder-7b or curie:7b, which are left out
// on any host. If the endpoint cannot be listed, the error is logged and
// nothing is listed.
func (o *OpenAI) ListActions(ctx context.Context) ([]api.ActionDesc, error) {
	actions, err := compat_oai.ListModelActions(ctx, &o.openAICompatible, o.modelOptions)
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(actions, func(a api.ActionDesc) bool {
		return !isChatModel(strings.TrimPrefix(a.Name, provider+"/"))
	}), nil
}

// ResolveAction dynamically builds a model the OpenAI endpoint exposes,
// described the same way [OpenAI.ListActions] describes it.
func (o *OpenAI) ResolveAction(atype api.ActionType, id string) api.Action {
	return compat_oai.ResolveModelAction(&o.openAICompatible, atype, id, o.modelOptions)
}

// nonChatPrefixes start the IDs of OpenAI's models that are not chat models
// and do not follow the gpt- or o-series naming.
var nonChatPrefixes = []string{
	"dall-e-", "tts-", "whisper-", "text-embedding-", "omni-moderation-",
	"text-moderation-", "sora-", "computer-use-", "codex-mini-",
}

// legacyCompletionID matches OpenAI's legacy completion, edit, similarity and
// search model IDs and their fine-tunes, on any host.
var legacyCompletionID = regexp.MustCompile(
	`^((text|code)-)?(babbage|curie|davinci)(-|:|$)|^((text|code)-)?ada(-\d{3})?(:|$)|^(text|code)-(similarity|search)-`)

// nonChatMarkers are ID words that mark models Chat Completions does not
// serve.
var nonChatMarkers = map[string]bool{
	"image":      true,
	"tts":        true,
	"transcribe": true,
	"realtime":   true,
	"live":       true,
	"instruct":   true,
	"pro":        true,
	"codex":      true,
	"research":   true,
	"rosalind":   true,
	"daybreak":   true,
}

// responsesOnlyModels are single Responses-only IDs whose family is otherwise
// served by Chat Completions: gpt-6-cyber takes Chat Completions, gpt-5.6-cyber
// does not.
var responsesOnlyModels = map[string]bool{
	"gpt-5.6-cyber": true,
}

// isChatModel reports whether an ID from the models list names a model Chat
// Completions serves. The filter only denies: it drops OpenAI's non-chat
// models and passes every other ID, so a proxy or self-hosted server behind a
// custom base URL keeps its listing, less any ID named after a legacy
// completion model (see [legacyCompletionID]). A fine-tuned model
// (ft:<base>:<org>:...) is judged by its base model.
func isChatModel(id string) bool {
	if base, ok := fineTuneBase(id); ok {
		id = base
	}
	for _, p := range nonChatPrefixes {
		if strings.HasPrefix(id, p) {
			return false
		}
	}
	if responsesOnlyModels[id] || legacyCompletionID.MatchString(id) {
		return false
	}
	if !strings.HasPrefix(id, "gpt-") && !strings.HasPrefix(id, "chatgpt-") && !isOSeries(id) {
		return true
	}
	for word := range strings.SplitSeq(id, "-") {
		if nonChatMarkers[word] {
			return false
		}
	}
	return true
}

// fineTuneBase returns the base model of a fine-tuned model ID
// (ft:<base>:<org>:...).
func fineTuneBase(id string) (string, bool) {
	rest, ok := strings.CutPrefix(id, "ft:")
	if !ok {
		return "", false
	}
	base, _, _ := strings.Cut(rest, ":")
	return base, true
}

// isOSeries reports whether id names an o-series reasoning model (o1, o3,
// o4-mini and so on), as opposed to another ID starting with "o" such as
// omni-moderation-latest.
func isOSeries(id string) bool {
	return len(id) >= 2 && id[0] == 'o' && id[1] >= '0' && id[1] <= '9'
}
