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

package compat_oai

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strings"
	"sync"

	"genkit.dev/genkit/v2/schema"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
	"github.com/invopop/jsonschema"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

var (
	// BasicText describes model capabilities for text-only GPT models.
	BasicText = genkit.ModelSupports{
		Multiturn:  true,
		Tools:      true,
		SystemRole: true,
		Media:      false,
	}

	// Multimodal describes model capabilities for multimodal GPT models.
	Multimodal = genkit.ModelSupports{
		Multiturn:  true,
		Tools:      true,
		SystemRole: true,
		Media:      true,
		ToolChoice: true,
	}
)

// managedRequestFields are the request fields Genkit owns, stripped from the
// advertised SDK config schema and cleared from any config that carries them
// (see [ModelGenerator.WithParams]). Messages, tools, and the tool choice are
// built from the Genkit request, and functions and function_call are the same
// surface under the names OpenAI used before tools: a config that set either
// pair would offer the model a callable the framework has no handler for, so
// the model could answer with a call Genkit cannot dispatch.
//
// The schema is what the framework validates against, so a config naming one
// of these is rejected rather than silently dropped.
var managedRequestFields = []string{
	"messages", "tools", "tool_choice", "functions", "function_call",
	// Built from the request's output config by applyResponseFormat; an extra
	// naming it would marshal over what Genkit computed.
	"response_format",
}

// sdkSchemaOverrides is the presentation layered onto the reflected
// [openai.ChatCompletionNewParams] schema before it is advertised: the SDK
// structs carry no schema descriptions, and the fields a Genkit option owns
// are hidden from the dev UI, with [rejectManagedConfig] telling a caller who
// sets one anyway which option to use. See [schema.Overrides] for the
// path notation; a stale entry is a no-op, which
// TestSDKSchemaOverridePathsResolve catches.
var sdkSchemaOverrides = schema.Overrides{
	Descriptions: map[string]string{
		"audio":                        "Audio output settings, required when modalities includes \"audio\": the voice to answer with and the format the audio comes back in.",
		"audio.format":                 "Output audio format, e.g. wav, mp3, flac, opus, or pcm16.",
		"audio.voice":                  "Voice the model answers with, e.g. alloy, ash, echo.",
		"frequency_penalty":            "Number between -2.0 and 2.0. Positive values penalize tokens by how often they have appeared so far, lowering the chance of repeating the same line verbatim.",
		"logit_bias":                   "Maps token IDs to a bias from -100 to 100 added before sampling. Values near the extremes effectively ban or force the token.",
		"logprobs":                     "Whether to return log probabilities of the output tokens.",
		"max_completion_tokens":        "Upper bound on tokens generated for this request, visible output and reasoning tokens both.",
		"max_tokens":                   "Legacy cap on generated tokens, not compatible with reasoning models. Prefer max_completion_tokens.",
		"metadata":                     "Up to 16 key-value string pairs attached to the request, readable when the completion is stored via the store field.",
		"modalities":                   "Output types the model should generate. Most models produce [\"text\"]; audio-capable models also accept [\"text\", \"audio\"].",
		"model":                        "Pins the exact model version the request is served by. When unset, the request is served by the model named in the action.",
		"parallel_tool_calls":          "Whether the model may call several tools in parallel during a single turn. Defaults to true.",
		"prediction":                   "Predicted output content, which can cut latency when much of the response is known ahead of time, such as when editing a file.",
		"presence_penalty":             "Number between -2.0 and 2.0. Positive values penalize tokens that have appeared at all, nudging the model toward new topics.",
		"reasoning_effort":             "How much reasoning a reasoning model spends before answering, e.g. minimal, low, medium, or high. Lower effort answers faster and spends fewer tokens.",
		"seed":                         "Best-effort determinism: repeated requests with the same seed and parameters should return the same result.",
		"service_tier":                 "Processing tier the request runs on, e.g. auto, default, flex, or priority, subject to the project's settings.",
		"stop":                         "Up to 4 sequences that stop generation when emitted; the response does not include the stop text. Not supported by reasoning models.",
		"store":                        "Whether to store the completion for later retrieval, for the model distillation and evals products.",
		"stream_options":               "Streaming options. Genkit always asks for usage on the final chunk; the rest pass through.",
		"stream_options.include_usage": "Send token usage on a final chunk before [DONE]. Genkit sets this on every streaming call so streamed responses report usage.",
		"temperature":                  "Sampling temperature from 0 to 2. Higher values increase randomness; lower values make output more focused. Tune this or top_p, not both.",
		"top_logprobs":                 "Number of most likely tokens, 0 to 20, to return log probabilities for at each position. Requires logprobs.",
		"top_p":                        "Nucleus sampling: consider only the tokens making up this cumulative probability mass. Tune this or temperature, not both.",
		"user":                         "Stable identifier for the end user, which OpenAI uses to detect abuse. Use a UUID or hash, never identifying information.",
		"web_search_options":           "Enables and configures web search for the request on search-capable models.",
	},
	Hidden: []string{
		// Owned by Genkit primitives; rejectManagedConfig names the option.
		"messages",        // genkit.WithMessages / genkit.WithPrompt
		"tools",           // genkit.WithTools
		"tool_choice",     // genkit.WithToolChoice
		"functions",       // the deprecated form of tools
		"function_call",   // the deprecated form of tool_choice
		"response_format", // genkit.WithOutputType / genkit.WithOutputFormat
		// The response path serves the first choice only, so extra candidates
		// would be billed and dropped.
		"n",
	},
}

// sdkConfigSchema is the schema advertised by models that take the OpenAI
// SDK's [openai.ChatCompletionNewParams] as their config. Reflecting the SDK
// params struct is expensive and the result is read-only, so it is built on
// first use and shared by every such model. Stop inlines a union that
// marshals as a string or a string array, which the shared reflector cannot
// know, so it is mapped here; the result is then curated by
// [sdkSchemaOverrides].
var sdkConfigSchema = sync.OnceValue(func() map[string]any {
	s := reflectConfigSchema(openai.ChatCompletionNewParams{}, map[string]*jsonschema.Schema{
		"ChatCompletionNewParamsStopUnion": {AnyOf: []*jsonschema.Schema{
			{Type: "string"},
			{Type: "array", Items: &jsonschema.Schema{Type: "string"}},
		}},
	})
	stripParamObjArtifact(s)
	sdkSchemaOverrides.Apply(s)
	return s
})

// stripParamObjArtifact removes the "any" property the SDK's embedded
// param.APIObject (an anonymous any carrying the raw decoded message)
// reflects into every object in the schema. It is machinery rather than a
// request field, and it appears at every depth, so the dev UI would render a
// junk field on each object.
func stripParamObjArtifact(s map[string]any) {
	drop := func(sub map[string]any) map[string]any {
		if props, ok := sub["properties"].(map[string]any); ok {
			delete(props, "any")
		}
		return sub
	}
	drop(s)
	schema.Walk(s, drop)
}

// OpenAICompatible is a plugin that provides compatibility with OpenAI's Compatible APIs.
// It allows defining models and embedders that can be used with Genkit.
type OpenAICompatible struct {
	// mu protects concurrent access to the client and initialization state
	mu sync.Mutex

	// initted tracks whether the plugin has been initialized
	initted bool

	// client is the OpenAI client used for making API requests
	// see https://github.com/openai/openai-go
	client *openai.Client

	// Opts contains request options for the OpenAI client, applied after
	// APIKey and BaseURL so an option here wins over those fields.
	// Required: authentication, either here via WithAPIKey or in APIKey.
	// Optional: Can include other options like WithOrganization, WithBaseURL, etc.
	//
	// The OpenAI SDK reads OPENAI_API_KEY, OPENAI_ORG_ID, and OPENAI_PROJECT_ID
	// from the environment for every client it builds. None of the three are
	// inherited, so a plugin serving another provider cannot send OpenAI's
	// identity to it: the key it authenticates with is the one configured
	// here or in APIKey, and the organization and project headers are sent
	// only if an option here sets them.
	Opts []option.RequestOption

	// Provider is a unique identifier for the plugin.
	// This will be used as a prefix for model names (e.g., "myprovider/model-name").
	// Should be lowercase and match the plugin's Name() method.
	Provider string

	// API key to use with the desired plugin.
	APIKey string

	// Base URL to use for custom endpoints.
	// This should be used if you are running through a proxy or
	// using a non-official endpoint
	BaseURL string

	// ListModels optionally overrides how the provider's model IDs are
	// listed, for providers whose models endpoint does not speak OpenAI's
	// pagination. It must return every model the provider serves; nil uses
	// the OpenAI-style listing.
	ListModels func(ctx context.Context, client *openai.Client) ([]string, error)

	// SeparateReasoningTokens records that the provider counts
	// completion_tokens_details.reasoning_tokens apart from completion_tokens,
	// as xAI does, rather than inside them, as OpenAI does. Left false, each
	// response is read by its total_tokens: a total that adds the reasoning on
	// top of the completion marks it as counted apart.
	SeparateReasoningTokens bool

	// ClassifyError optionally names the status of an error response the
	// provider sends with a misleading HTTP code, such as an unknown model
	// answered with 400 rather than 404. It returns "" to keep the status the
	// HTTP code gives.
	ClassifyError func(err *openai.Error) status.Name

	// MediaTypes optionally limits the media a user message may carry to the
	// types the provider's chat completions read, each an exact media type
	// such as "application/pdf" or a wildcard such as "image/*". A part of
	// any other type fails the request with INVALID_ARGUMENT before it is
	// sent, which matters for providers that strip content parts they do not
	// read rather than reject them. Empty sends every type and leaves the
	// provider to reject what its models do not read. Media of no known type
	// is sent as an image and is not checked.
	MediaTypes []string

	// objectSchemaRoot records that the provider's json_schema response
	// format accepts only an object at the schema root, as OpenAI's does.
	// A JSON output schema with any other root (an array, enum, scalar or
	// anyOf) is then sent wrapped as the single property "value" of an
	// object, and the reply is unwrapped before it is parsed. It is not
	// public: the openai plugin sets it through [hooks.SetObjectSchemaRoot].
	objectSchemaRoot bool

	// OmitStreamOptions records that the provider rejects the stream_options
	// request field, as Mistral does, whose request schema is closed to
	// fields it does not declare. Left false, every streaming request asks
	// for usage on its final chunk through stream_options.include_usage,
	// since a provider that follows OpenAI reports none otherwise. A provider
	// that sets this must report usage on its streams unasked, or streamed
	// responses report zero tokens.
	OmitStreamOptions bool

	// SendReasoningAsThinkingChunks records that the provider reads a model
	// turn's reasoning as a thinking chunk in the message's content array, as
	// Mistral does, rather than from a reasoning_content field beside it. It
	// governs the request only: the reasoning of a model turn in the history
	// is sent back as a leading thinking chunk, rather than as a
	// reasoning_content field a provider with a closed schema rejects.
	// Responses are read either way, since a content array is always unpacked
	// into its text and its reasoning. Reasoning parts in the provider's
	// replies are tagged with metadata["reasoningSource"] set to Provider, and
	// only reasoning so tagged is sent back, so another model's reasoning in a
	// mixed history is left out.
	SendReasoningAsThinkingChunks bool

	// descs caches the action descriptors of listed models by name; they are
	// deterministic per name, and rebuilding a full model action per listed
	// model on every reflection poll is wasteful. A plugin instance lists
	// through one config type, so the cache never mixes schemas.
	descs sync.Map

	// baseURL is the URL the client sends requests under, as Init resolved
	// it from the options; nil if it could not be resolved.
	baseURL *url.URL
}

// Init implements genkit.Plugin.
func (o *OpenAICompatible) Init(ctx context.Context) ([]action.Any, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.initted {
		return nil, errors.New("compat_oai.Init already called")
	}

	// The scrub goes first so everything below wins over it, and it is folded
	// into Opts rather than passed to NewClient alone so the per-request
	// clients clientForKey builds carry it too. The SSE filter is the
	// outermost middleware, so it runs nearest the SDK's stream decoder and
	// middleware passed in Opts still sees the raw stream.
	opts := append(clearInheritedOpenAIIdentity(), option.WithMiddleware(dropDatalessSSEEvents))
	if o.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(o.BaseURL))
	}
	if o.APIKey != "" {
		opts = append(opts, option.WithAPIKey(o.APIKey))
	}
	o.Opts = append(opts, o.Opts...)

	// create client
	client := openai.NewClient(o.Opts...)
	// openai-go's option.WithBaseURL mutates its captured *url.URL.Path on first
	// Apply when the path lacks a trailing slash, which races under concurrent
	// first requests. Apply all options once during Init; the trailing nil HTTP
	// client aborts RequestConfig construction before any middleware or I/O runs.
	_ = client.Execute(ctx, http.MethodGet, "", nil, nil, option.WithHTTPClient(nil))
	o.client = &client
	o.baseURL = resolveBaseURL(ctx, o.Opts)
	o.initted = true

	return nil, nil
}

// errBaseURLProbe ends the request [resolveBaseURL] sends to read its URL.
var errBaseURLProbe = errors.New("base URL probe")

// resolveBaseURL is the URL a client built from opts sends requests under.
// The options are opaque, and the base URL may come from any of them or from
// the environment, so it is read off a request that a middleware placed ahead
// of every other one stops before any I/O; no middleware in opts sees it.
func resolveBaseURL(ctx context.Context, opts []option.RequestOption) *url.URL {
	var base *url.URL
	probe := option.WithMiddleware(func(r *http.Request, _ option.MiddlewareNext) (*http.Response, error) {
		base = r.URL
		return nil, errBaseURLProbe
	})
	client := openai.NewClient(append([]option.RequestOption{probe}, opts...)...)
	_ = client.Execute(ctx, http.MethodGet, "", nil, nil, option.WithMaxRetries(0))
	return base
}

// onOpenAIHost reports whether the plugin sends requests to OpenAI's own API:
// api.openai.com or a regional *.api.openai.com host, over HTTPS on the
// default port, named or not. A gateway or proxy in between may not serve everything
// OpenAI does, such as the Responses API. It reads the base URL the options
// configure, so a middleware or HTTP client in Opts that sends requests
// elsewhere is not seen. It panics before Init.
func (o *OpenAICompatible) onOpenAIHost() bool {
	o.checkInitted()
	return isOpenAIHost(o.baseURL)
}

// isOpenAIHost reports whether u points at OpenAI's own API host.
func isOpenAIHost(u *url.URL) bool {
	if u == nil || u.Scheme != "https" {
		return false
	}
	if port := u.Port(); port != "" && port != "443" {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "api.openai.com" || strings.HasSuffix(host, ".api.openai.com")
}

// clearInheritedOpenAIIdentity returns the options that undo the OpenAI
// credentials [openai.NewClient] reads from the environment. The SDK prepends
// OPENAI_API_KEY, OPENAI_ORG_ID, and OPENAI_PROJECT_ID to the options of every
// client it builds, so without this a plugin pointed at another vendor sends
// OpenAI's identity to that vendor's endpoint: the organization and project
// headers always, and the bearer token whenever the plugin configures no key
// of its own. Nothing about the credentials says who they belong to, so the
// receiving provider cannot reject them and the caller never learns they went
// out.
//
// Each of the three is cleared twice over, because the option that sets one
// writes both a field on the request config and a header, and setting an
// empty value leaves the header in place rather than removing it.
//
// This is a scrub of what leaks in, not a ban: it applies before anything a
// plugin composes, so a plugin that wants any of the three sets it and wins.
// The openai plugin does exactly that, and is the only one that should.
func clearInheritedOpenAIIdentity() []option.RequestOption {
	return []option.RequestOption{
		option.WithAPIKey(""), option.WithHeaderDel("Authorization"),
		option.WithOrganization(""), option.WithHeaderDel("OpenAI-Organization"),
		option.WithProject(""), option.WithHeaderDel("OpenAI-Project"),
	}
}

// reasoningSource is the provider's tag for its own reasoning when it reads
// reasoning as thinking chunks, and empty otherwise.
func (o *OpenAICompatible) reasoningSource() string {
	if !o.SendReasoningAsThinkingChunks {
		return ""
	}
	return o.Provider
}

// newGenerator returns a generator for model id served by client, carrying
// every plugin-level setting that shapes the request or reads the response,
// and the model's media support from supports, which the framework reads as
// none when nil. Each model constructor starts from it, so none can leave a
// setting out or apply one after the messages are built.
func (o *OpenAICompatible) newGenerator(client *openai.Client, id string, supports *genkit.ModelSupports) *ModelGenerator {
	return NewModelGenerator(client, id).
		withSeparateReasoning(o.SeparateReasoningTokens).
		withMediaTypes(o.MediaTypes).
		withMedia(supports != nil && supports.Media).
		withOmitStreamOptions(o.OmitStreamOptions).
		withReasoningAsThinkingChunks(o.reasoningSource()).
		withObjectSchemaRoot(o.objectSchemaRoot)
}

// Name implements genkit.Plugin.
func (o *OpenAICompatible) Name() string {
	return o.Provider
}

// checkInitted panics unless Init has run, which is what makes the client
// available to the model constructors.
func (o *OpenAICompatible) checkInitted() {
	o.mu.Lock()
	defer o.mu.Unlock()
	if !o.initted {
		panic("OpenAICompatible.Init not called")
	}
}

// clientForKey returns the plugin's client, or a request-scoped client whose
// API key overrides the plugin's when key is non-empty. The plugin's options
// are cloned before appending so concurrent requests cannot write into each
// other's backing array, and the override is appended last so it wins over
// any key the options carry.
func (o *OpenAICompatible) clientForKey(key string) *openai.Client {
	if key == "" {
		return o.client
	}
	client := openai.NewClient(append(slices.Clip(o.Opts), option.WithAPIKey(key))...)
	return &client
}

// NewModel creates a model that takes the OpenAI SDK's
// [openai.ChatCompletionNewParams] as its config, the raw request the plugin
// sends to the provider. The framework validates the request's config against
// the SDK schema and deserializes it before the model function runs. A Model
// set in the config pins the exact version the request is served by.
// Providers with a curated config of their own use [NewChatModel] instead.
//
// The schema is the SDK's minus the fields Genkit owns (see
// [managedRequestFields]), so a config naming one of them is rejected rather
// than silently dropped.
//
// The model is not registered: return it from a plugin's Init for the
// framework to register, or register it with [genkit.Genkit.RegisterActions].
func (o *OpenAICompatible) NewModel(id string, opts genkit.ModelOptions) *genkit.Model {
	o.checkInitted()
	return newSDKModel(o, id, opts)
}

// newSDKModel creates an unregistered model of o's provider whose config is
// the OpenAI SDK's request params type. A nil ConfigSchema defaults to the
// reflected SDK schema and an empty label is derived from the provider and
// the name.
func newSDKModel(o *OpenAICompatible, id string, opts genkit.ModelOptions) *genkit.Model {
	if opts.ConfigSchema == nil {
		opts.ConfigSchema = sdkConfigSchema()
	}
	if opts.Label == "" {
		opts.Label = providerLabel(o.Provider, id)
	}

	return genkit.NewModel(action.NewName(o.Provider, id), &opts, func(
		ctx context.Context,
		input *genkit.ModelRequest,
		config openai.ChatCompletionNewParams,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		return o.GenerateChat(ctx, id, opts.Supports, input, config, cb)
	})
}

// GenerateChat serves input over Chat Completions with the SDK's request
// params as config, as a model from [OpenAICompatible.NewModel] does; it is
// for a plugin whose model picks the API per request. supports is what the
// model claims.
func (o *OpenAICompatible) GenerateChat(ctx context.Context, id string, supports *genkit.ModelSupports, input *genkit.ModelRequest, config openai.ChatCompletionNewParams, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
	o.checkInitted()
	if err := rejectManagedConfig(&config); err != nil {
		return nil, err
	}
	return o.newGenerator(o.client, id, supports).
		WithParams(config).
		WithMessages(input.Messages).
		WithTools(input.Tools).
		WithToolChoice(input.ToolChoice).
		Generate(ctx, input, cb)
}

// rejectManagedConfig reports a config field that a Genkit primitive owns.
//
// Each one is overwritten while the request is built, so accepting it would
// drop the caller's value on the floor. Failing with the option to use
// instead beats a request that silently ignores half of what it was given. n
// is refused for a different reason: the response path serves the first
// choice only, so extra candidates would be billed and never surfaced.
//
// These fields are hidden from the advertised schema (see
// [sdkSchemaOverrides]) by being replaced with a permissive schema rather
// than deleted, so a value passes boundary validation and reaches here rather
// than failing as an unknown property.
//
// Classified ErrInvalidArgument rather than ErrInvalidInput: the value passed
// the action's input schema and is refused on what it means, and the request
// is the caller's to fix.
func rejectManagedConfig(config *openai.ChatCompletionNewParams) error {
	switch {
	case len(config.Messages) > 0:
		return status.Errorf(status.ErrInvalidArgument, "messages must be set using Genkit feature: genkit.WithMessages() or genkit.WithPrompt()")
	case len(config.Tools) > 0 || len(config.Functions) > 0:
		return status.Errorf(status.ErrInvalidArgument, "tools must be set using Genkit feature: genkit.WithTools()")
	case config.ToolChoice.OfAuto.Valid() || config.ToolChoice.OfChatCompletionNamedToolChoice != nil ||
		config.FunctionCall.OfFunctionCallMode.Valid() || config.FunctionCall.OfFunctionCallOption != nil:
		return status.Errorf(status.ErrInvalidArgument, "tool choice must be set using Genkit feature: genkit.WithToolChoice()")
	case config.ResponseFormat.OfText != nil || config.ResponseFormat.OfJSONSchema != nil || config.ResponseFormat.OfJSONObject != nil:
		return status.Errorf(status.ErrInvalidArgument, "output format must be set using Genkit feature: genkit.WithOutputType(), genkit.WithOutputFormat(), or genkit.WithOutputInstructions()")
	case config.N.Valid():
		return status.Errorf(status.ErrInvalidArgument, "n is not supported: the response carries the first candidate only, so extra candidates would be billed and dropped")
	}
	return nil
}

// NewChatModel creates an unregistered model whose config is the provider's
// own Config type; the framework validates the request's config against the
// schema inferred from Config and deserializes it before the model function
// runs, and the config merges itself into the outgoing request through
// [ChatConfig], with its [RequestConfig.Extra] fields forwarded after that
// merge so a collision resolves in their favor. A config Version pins the
// model version the request is served by, and a config carrying a request
// API key (see
// [ChatCompletionConfig.APIKey]) is served by a request-scoped client. An
// empty label is derived from the plugin's provider and the name.
//
// Return the model from the plugin's Init for the framework to register, or
// register it with [genkit.Genkit.RegisterActions].
func NewChatModel[Config ChatConfig](o *OpenAICompatible, id string, opts genkit.ModelOptions) *genkit.Model {
	o.checkInitted()
	if opts.Label == "" {
		opts.Label = providerLabel(o.Provider, id)
	}

	return genkit.NewModel(action.NewName(o.Provider, id), &opts, func(
		ctx context.Context,
		input *genkit.ModelRequest,
		config Config,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		// A config Version lands on params.Model, which WithParams lets win
		// over the model ID: it names the exact version the request is
		// served by.
		var params openai.ChatCompletionNewParams
		config.ApplyToChatCompletion(&params)
		if err := forwardRequestExtra(&params, config.RequestExtra()); err != nil {
			return nil, err
		}

		var supports genkit.ModelSupports
		if opts.Supports != nil {
			supports = *opts.Supports
		}
		g := o.newGenerator(o.clientForKey(config.RequestAPIKey()), id, opts.Supports).
			WithParams(params).
			WithMessages(input.Messages).
			WithTools(input.Tools).
			WithToolChoice(input.ToolChoice).
			WithOutputFormats(supports.Output)
		g.constrained = supports.Constrained
		g.classify = o.ClassifyError
		return g.Generate(ctx, input, cb)
	})
}

// forwardRequestExtra merges the config's undeclared request fields into
// params after the config's own merge, which is what makes a colliding key
// win: [AddExtraFields] keeps the later write, and the SDK marshals an extra
// field over the struct field it collides with. The fields Genkit builds from
// the request are rejected loudly: the schema cannot see inside the
// passthrough, and clearing them silently would hide that the config tried to
// replace the conversation.
func forwardRequestExtra(params *openai.ChatCompletionNewParams, extra map[string]any) error {
	if len(extra) == 0 {
		return nil
	}
	for _, field := range managedRequestFields {
		if _, ok := extra[field]; ok {
			return status.Errorf(status.ErrInvalidArgument, "compat_oai: extra field %q is built by Genkit from the request and cannot be set from config", field)
		}
	}
	AddExtraFields(params, extra)
	return nil
}

// forwardEmbeddingExtra is [forwardRequestExtra] for the embeddings request,
// whose only Genkit-built field is the input. The model stays settable: it is
// this request's version pin. The extra fields are merged over any the
// config's own merge set (see [AddEmbeddingExtraFields]), so a declared
// field a provider names differently survives the passthrough.
func forwardEmbeddingExtra(params *openai.EmbeddingNewParams, extra map[string]any) error {
	if len(extra) == 0 {
		return nil
	}
	if _, ok := extra["input"]; ok {
		return status.Errorf(status.ErrInvalidArgument, "compat_oai: extra field %q is built by Genkit from the request and cannot be set from config", "input")
	}
	AddEmbeddingExtraFields(params, extra)
	return nil
}

// NewEmbedder creates an embedder that takes an [EmbeddingConfig] as its
// per-request config; a config carrying a request API key is served by a
// request-scoped client. The embedder is not registered: return it from a
// plugin's Init for the framework to register, or register it with
// [genkit.Genkit.RegisterActions].
func (o *OpenAICompatible) NewEmbedder(id string, embedOpts *genkit.EmbedderOptions) *genkit.Embedder {
	return o.newEmbedder(o.Provider, id, embedOpts)
}

// newEmbedder builds the embedder both entry points return.
func (o *OpenAICompatible) newEmbedder(provider, id string, embedOpts *genkit.EmbedderOptions) *genkit.Embedder {
	return newConfigEmbedder[EmbeddingConfig](o, provider, id, embedOpts)
}

// NewEmbedderWithConfig is [NewChatModel] for embedders: it creates an
// unregistered embedder whose config is the provider's own Config type, for
// providers whose embeddings request differs from OpenAI's; providers that
// take OpenAI's use [OpenAICompatible.NewEmbedder]. The framework validates
// the request's config against the schema inferred from Config and
// deserializes it before the embedder function runs, and the config merges
// itself into the outgoing request through [EmbedderConfig], with its extra
// fields forwarded after that merge so a collision resolves in their favor. A
// config carrying a request API key is served by a request-scoped client. An
// empty label is derived from the plugin's provider and the name.
//
// Return the embedder from the plugin's Init for the framework to register,
// or register it with [genkit.Genkit.RegisterActions].
func NewEmbedderWithConfig[Config EmbedderConfig](o *OpenAICompatible, id string, opts genkit.EmbedderOptions) *genkit.Embedder {
	if opts.Label == "" {
		opts.Label = providerLabel(o.Provider, id)
	}
	return newConfigEmbedder[Config](o, o.Provider, id, &opts)
}

// newConfigEmbedder builds an embedder of provider whose config is Config.
func newConfigEmbedder[Config EmbedderConfig](o *OpenAICompatible, provider, id string, embedOpts *genkit.EmbedderOptions) *genkit.Embedder {
	o.checkInitted()

	return genkit.NewEmbedder(action.NewName(provider, id), embedOpts, func(ctx context.Context, req *genkit.EmbedRequest, config Config) (*genkit.EmbedResponse, error) {
		var data openai.EmbeddingNewParamsInputUnion
		for _, doc := range req.Input {
			for _, p := range doc.Content {
				data.OfArrayOfStrings = append(data.OfArrayOfStrings, p.Text)
			}
		}

		params := openai.EmbeddingNewParams{
			Input:          data,
			Model:          id,
			EncodingFormat: openai.EmbeddingNewParamsEncodingFormatFloat,
		}
		config.ApplyToEmbedding(&params)
		if err := forwardEmbeddingExtra(&params, config.RequestExtra()); err != nil {
			return nil, err
		}

		embeddingResp, err := o.clientForKey(config.RequestAPIKey()).Embeddings.New(ctx, params)
		if err != nil {
			return nil, classifyAPIError(err, o.ClassifyError)
		}

		resp := &genkit.EmbedResponse{}
		for _, emb := range embeddingResp.Data {
			embedding, err := embeddingFloats(emb)
			if err != nil {
				return nil, err
			}
			resp.Embeddings = append(resp.Embeddings, &genkit.Embedding{Embedding: embedding})
		}
		return resp, nil
	})
}

// embeddingFloats extracts the vector from an embedding in either encoding
// the API can return: a float array, or (with encoding_format base64) a
// base64 string of little-endian float32s, which the SDK leaves undecoded in
// the raw JSON.
func embeddingFloats(emb openai.Embedding) ([]float32, error) {
	if len(emb.Embedding) > 0 {
		embedding := make([]float32, len(emb.Embedding))
		for i, val := range emb.Embedding {
			embedding[i] = float32(val)
		}
		return embedding, nil
	}

	var encoded string
	if err := json.Unmarshal([]byte(emb.JSON.Embedding.Raw()), &encoded); err != nil || encoded == "" {
		// Not a base64 string: a genuinely empty float vector.
		return []float32{}, nil
	}
	data, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidOutput, "compat_oai: decoding base64 embedding: %w", err)
	}
	if len(data)%4 != 0 {
		return nil, status.Errorf(status.ErrInvalidOutput, "compat_oai: base64 embedding has %d bytes, want a multiple of 4", len(data))
	}
	embedding := make([]float32, len(data)/4)
	for i := range embedding {
		embedding[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return embedding, nil
}

// ListActions lists the models the provider's API reports, described with the
// SDK config schema and generic multimodal capabilities. Plugins with a config
// type and curated capabilities of their own use [ListChatActions].
func (o *OpenAICompatible) ListActions(ctx context.Context) ([]action.Desc, error) {
	return listActions(ctx, o, func(id string) action.Desc {
		return newSDKModel(o, id, sdkModelOptions(o.Provider, id)).Desc()
	})
}

// ResolveAction resolves a model not registered up front, described with the
// SDK config schema and generic multimodal capabilities. Plugins with a config
// type and curated capabilities of their own use [ResolveChatAction].
func (o *OpenAICompatible) ResolveAction(atype action.Type, id string) action.Any {
	switch atype {
	case action.TypeModel:
		return newSDKModel(o, id, sdkModelOptions(o.Provider, id))
	}
	return nil
}

// sdkModelOptions is [DefaultModelOptions] with the label the SDK-config
// constructors would otherwise derive.
func sdkModelOptions(provider, id string) genkit.ModelOptions {
	opts := DefaultModelOptions()
	opts.Label = providerLabel(provider, id)
	return opts
}

// DefaultModelOptions is the capability set advertised for models that are
// discovered or resolved dynamically rather than curated by a plugin. Each
// call returns its own copy of the capabilities, so a caller that adjusts
// them adjusts one model's description rather than the package's default.
func DefaultModelOptions() genkit.ModelOptions {
	supports := Multimodal
	return genkit.ModelOptions{
		Stage:    genkit.ModelStageStable,
		Versions: []string{},
		Supports: &supports,
	}
}

// ActionName builds the action name for a model or embedder ID under
// provider, taking the ID either bare or already provider-prefixed. The
// prefix is applied by concatenation, so without the trim an
// already-prefixed name would double up and name an action that resolves
// nowhere.
func ActionName(provider, id string) string {
	return action.NewName(provider, trimProvider(provider, id))
}

// ModelOptionsFor resolves the options a plugin describes a model with:
// curated capabilities for a known ID, dynamic ones for the rest, and a
// caller's own entry from models overlaid on whichever applies. Overlaying
// rather than replacing lets an entry pin one capability without restating
// the label, the versions and the rest.
//
// This is how a plugin's catalog stays correctable. Every path that describes
// a model goes through it, so a caller's entry is authoritative no matter
// whether Init, ListActions or ResolveAction gets there first, and it applies
// to the models Init registers, which nothing can re-register afterwards.
//
// id is the bare model ID; models is keyed either bare or provider-prefixed
// (see [lookupOverride]).
func ModelOptionsFor(provider, id string, curated map[string]genkit.ModelOptions, dynamic genkit.ModelOptions, models map[string]genkit.ModelOptions) genkit.ModelOptions {
	opts, ok := curated[id]
	if !ok {
		opts = dynamic
	}
	if override, ok := lookupOverride(models, provider, id); ok {
		return opts.Overlay(override)
	}
	return opts
}

// ListActionsFunc is [ListModelActions] for a plugin that describes models
// itself, such as one that serves some models over another API: it lists the
// models the endpoint reports, each described by desc. Descriptors are cached
// per ID, so desc runs once for each and must describe an ID the same way
// every time.
func ListActionsFunc(ctx context.Context, o *OpenAICompatible, desc func(id string) action.Desc) ([]action.Desc, error) {
	return listActions(ctx, o, desc)
}

// ListModelActions lists the models the provider's API reports, each described
// by modelOptions and the SDK config schema. It is [ListChatActions] for a
// plugin whose config is the SDK request type: the plugin passes the same
// options lookup its ResolveAction and its Init use, so no path can describe a
// model differently from the others.
//
// [OpenAICompatible.ListActions] is the same listing for a plugin with no
// catalog of its own, describing every model with the generic defaults.
func ListModelActions(ctx context.Context, o *OpenAICompatible, modelOptions func(id string) genkit.ModelOptions) ([]action.Desc, error) {
	return listActions(ctx, o, func(id string) action.Desc {
		return newSDKModel(o, id, modelOptions(id)).Desc()
	})
}

// ResolveModelAction resolves a model not registered up front, described by
// modelOptions and the SDK config schema; see [ListModelActions].
func ResolveModelAction(o *OpenAICompatible, atype action.Type, id string, modelOptions func(id string) genkit.ModelOptions) action.Any {
	switch atype {
	case action.TypeModel:
		return newSDKModel(o, id, modelOptions(id))
	}
	return nil
}

// ListChatActions lists the models the provider's API reports, each described
// by modelOptions and the schema of the plugin's Config type. Plugins with
// curated capabilities pass the same options lookup their ResolveAction uses,
// so listing and resolving a model can never disagree.
func ListChatActions[Config ChatConfig](ctx context.Context, o *OpenAICompatible, modelOptions func(id string) genkit.ModelOptions) ([]action.Desc, error) {
	return listActions(ctx, o, func(id string) action.Desc {
		return NewChatModel[Config](o, id, modelOptions(id)).Desc()
	})
}

// ResolveChatAction resolves a model not registered up front, described by
// modelOptions and the schema of the plugin's Config type; see
// [ListChatActions].
func ResolveChatAction[Config ChatConfig](o *OpenAICompatible, atype action.Type, id string, modelOptions func(id string) genkit.ModelOptions) action.Any {
	switch atype {
	case action.TypeModel:
		return NewChatModel[Config](o, id, modelOptions(id))
	}
	return nil
}

// listActions lists the models the provider's API reports, described by desc.
func listActions(ctx context.Context, o *OpenAICompatible, desc func(id string) action.Desc) ([]action.Desc, error) {
	listModels := o.ListModels
	if listModels == nil {
		listModels = listOpenAIModels
	}
	models, err := listModels(ctx, o.client)
	if err != nil {
		return nil, err
	}
	actions := make([]action.Desc, 0, len(models))
	// Descriptors are cached per ID: they are deterministic, and reflection
	// polls the list often.
	for _, id := range models {
		if cached, ok := o.descs.Load(id); ok {
			actions = append(actions, cached.(action.Desc))
			continue
		}
		d := desc(id)
		o.descs.Store(id, d)
		actions = append(actions, d)
	}
	return actions, nil
}

func listOpenAIModels(ctx context.Context, client *openai.Client) ([]string, error) {
	models := []string{}
	iter := client.Models.ListAutoPaging(ctx)
	for iter.Next() {
		m := iter.Current()
		models = append(models, m.ID)
	}
	if err := iter.Err(); err != nil {
		return nil, WrapAPIError(err)
	}

	return models, nil
}

// reflectConfigSchema reflects an SDK request-params struct into the JSON
// schema map a model advertises as its config. The provider SDKs wrap
// optional primitives in generic Opt types that marshal as bare values but
// reflect as objects, so those are mapped to their wire shapes; overrides
// adds SDK-specific mappings by type name (e.g. inline unions) that take
// precedence.
func reflectConfigSchema(config any, overrides map[string]*jsonschema.Schema) map[string]any {
	r := jsonschema.Reflector{
		DoNotReference:             true, // Prevent $ref usage
		AllowAdditionalProperties:  false,
		ExpandedStruct:             true,
		RequiredFromJSONSchemaTags: true,
	}
	r.Mapper = func(t reflect.Type) *jsonschema.Schema {
		if s, ok := overrides[t.Name()]; ok {
			return s
		}
		switch t.Name() {
		case "Opt[float64]":
			return &jsonschema.Schema{Type: "number"}
		case "Opt[int64]":
			return &jsonschema.Schema{Type: "integer"}
		case "Opt[string]":
			return &jsonschema.Schema{Type: "string"}
		case "Opt[bool]":
			return &jsonschema.Schema{Type: "boolean"}
		}
		return nil
	}
	b, err := json.Marshal(r.Reflect(config))
	if err != nil {
		panic(fmt.Sprintf("marshaling a reflected schema: %v", err))
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		panic(fmt.Sprintf("unmarshaling a reflected schema: %v", err))
	}
	return m
}
