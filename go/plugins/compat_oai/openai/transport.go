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
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"sync"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"

	"genkit.dev/genkit/plugins/compat_oai"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
	openaiGo "github.com/openai/openai-go"
	"github.com/openai/openai-go/responses"
)

// Transport is the OpenAI API a request is sent over.
type Transport string

const (
	// TransportChatCompletions sends requests to /v1/chat/completions.
	TransportChatCompletions Transport = "chat_completions"
	// TransportResponses sends requests to /v1/responses.
	TransportResponses Transport = "responses"
)

// transportKey is the config key that picks a request's API.
const transportKey = "transport"

// newModel creates an OpenAI text model without registering it. It serves
// each request over Chat Completions or the Responses API: the API a typed
// config's params belong to, else a map config's transport, else the
// plugin's [OpenAI.Transport], else the model's default ([OpenAI.defaultTransport]).
func (o *OpenAI) newModel(id string) *genkit.Model {
	// Chat Completions is served with what it supports; the model claims
	// what either API does, unless a Models entry says otherwise.
	chat := o.modelOptions(id)
	opts := compat_oai.ModelOptionsFor(provider, id, curatedModels, dynamicModelOptions, nil)
	if isDeprecatedResponsesOnlyModel(id) {
		opts.Stage = genkit.ModelStageDeprecated
	}
	if !isChatOnlyModel(id) {
		supports := unionSupports(*opts.Supports, hooks.ResponsesSupports())
		opts.Supports = &supports
	}
	if override, ok := lookupOverride(o.Models, provider, id); ok {
		opts = opts.Overlay(override)
	}
	if opts.ConfigSchema == nil {
		opts.ConfigSchema = unionConfigSchema()
	}
	if opts.Label == "" {
		opts.Label = hooks.ProviderLabel(provider, id)
	}
	return genkit.NewModel(action.NewName(provider, id), &opts, func(
		ctx context.Context,
		input *genkit.ModelRequest,
		config any,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		transport, chatParams, respConfig, err := o.resolveConfig(id, config)
		if err != nil {
			return nil, err
		}
		if transport == TransportResponses {
			return hooks.GenerateResponses(&o.openAICompatible, ctx, id, input, respConfig.ResponseNewParams, hooks.ResponsesOptions{
				NoStreaming:        isNonStreamingResponsesModel(id),
				EncryptedReasoning: isReasoningModel(id),
				NoMedia:            opts.Supports == nil || !opts.Supports.Media,
			}, cb)
		}
		// A Models entry that says the model takes tools, as one behind a
		// gateway may, lifts this.
		if len(input.Tools) > 0 && (chat.Supports == nil || !chat.Supports.Tools) {
			if isChatOnlyModel(id) {
				return nil, status.Errorf(status.ErrInvalidArgument, "%s does not support tools", id)
			}
			return nil, status.Errorf(status.ErrInvalidArgument,
				"%s takes no tools over Chat Completions; use the Responses API (openai.ResponsesModelRef, or \"transport\": %q in a map config)", id, TransportResponses)
		}
		return hooks.GenerateChat(&o.openAICompatible, ctx, id, chat.Supports, input, chatParams, cb)
	})
}

// defaultTransport is the API a request to id goes over when nothing picks
// one: the plugin's [OpenAI.Transport], else the Responses API for a model
// OpenAI serves only there, on OpenAI's own host, else Chat Completions.
func (o *OpenAI) defaultTransport(id string) Transport {
	if o.Transport != "" {
		return o.Transport
	}
	if o.servesResponses(id) {
		return TransportResponses
	}
	return TransportChatCompletions
}

// resolveConfig picks a request's API from its config and converts the
// config to that API's params. Typed SDK params pin their own API. A map
// config, as from the dev UI, picks one with its transport key, else the
// default; its other keys must all belong to that API. A ResponsesConfig sent
// as JSON carries "transport", so it stays on the Responses API.
func (o *OpenAI) resolveConfig(id string, config any) (Transport, openaiGo.ChatCompletionNewParams, compat_oai.ResponsesConfig, error) {
	var chat openaiGo.ChatCompletionNewParams
	var resp compat_oai.ResponsesConfig
	switch c := config.(type) {
	case nil:
		return o.defaultTransport(id), chat, resp, nil
	case openaiGo.ChatCompletionNewParams:
		return o.chatParams(id, c)
	case *openaiGo.ChatCompletionNewParams:
		// A nil pointer is no config, as a prompt passes ModelRef's nil.
		if c == nil {
			return o.defaultTransport(id), chat, resp, nil
		}
		return o.chatParams(id, *c)
	case compat_oai.ResponsesConfig:
		return TransportResponses, chat, c, nil
	case *compat_oai.ResponsesConfig:
		if c == nil {
			return o.defaultTransport(id), chat, resp, nil
		}
		return TransportResponses, chat, *c, nil
	case responses.ResponseNewParams:
		return TransportResponses, chat, compat_oai.ResponsesConfig{ResponseNewParams: c}, nil
	case *responses.ResponseNewParams:
		if c == nil {
			return o.defaultTransport(id), chat, resp, nil
		}
		resp.ResponseNewParams = *c
		return TransportResponses, chat, resp, nil
	case map[string]any:
		return o.resolveMapConfig(id, c)
	case *map[string]any:
		if c == nil {
			return o.defaultTransport(id), chat, resp, nil
		}
		return o.resolveMapConfig(id, *c)
	}
	return "", chat, resp, status.Errorf(status.ErrInvalidArgument,
		"invalid config type %T: want openai.ChatCompletionNewParams, openai.ResponsesConfig, responses.ResponseNewParams, or map[string]any", config)
}

// chatParams is [OpenAI.resolveConfig] for typed Chat Completions params,
// which a model OpenAI serves only over the Responses API cannot take.
func (o *OpenAI) chatParams(id string, c openaiGo.ChatCompletionNewParams) (Transport, openaiGo.ChatCompletionNewParams, compat_oai.ResponsesConfig, error) {
	if o.servesResponses(id) {
		return "", c, compat_oai.ResponsesConfig{}, status.Errorf(status.ErrInvalidArgument,
			"%s is served only over the Responses API and takes no Chat Completions params: use openai.ResponsesConfig or openai.ResponsesModelRef", id)
	}
	return TransportChatCompletions, c, compat_oai.ResponsesConfig{}, nil
}

// resolveMapConfig is [OpenAI.resolveConfig] for a map config.
func (o *OpenAI) resolveMapConfig(id string, m map[string]any) (Transport, openaiGo.ChatCompletionNewParams, compat_oai.ResponsesConfig, error) {
	var chat openaiGo.ChatCompletionNewParams
	var resp compat_oai.ResponsesConfig
	params := maps.Clone(m)
	delete(params, transportKey)
	// A cleared field, as the dev UI sends one, is unset rather than an
	// explicit null or empty string.
	maps.DeleteFunc(params, func(_ string, v any) bool { return v == nil || v == "" })
	// A version, which Genkit offers for a model with versions, names the
	// model the request is served by.
	if v, ok := params["version"]; ok {
		delete(params, "version")
		if version, _ := v.(string); version != "" {
			if _, set := params["model"]; !set {
				params["model"] = version
			}
		}
	}
	// Only the transport key picks the API; a key the other API takes is an
	// error naming it, not a switch.
	responsesOnly := o.servesResponses(id)
	transport := o.defaultTransport(id)
	if v, ok := m[transportKey]; ok && v != nil {
		// A Go caller may set the Transport constant itself.
		var t Transport
		switch tv := v.(type) {
		case string:
			t = Transport(tv)
		case Transport:
			t = tv
		}
		switch t {
		case TransportChatCompletions, TransportResponses:
			transport = t
		default:
			return "", chat, resp, status.Errorf(status.ErrInvalidArgument, "unknown transport %v: use %q or %q", v, TransportChatCompletions, TransportResponses)
		}
	}
	// Config tools are the Responses API's built-in tools; Chat Completions
	// takes Genkit tools only.
	if _, ok := params["tools"]; ok && transport == TransportChatCompletions {
		return "", chat, resp, status.Errorf(status.ErrInvalidArgument,
			"config tools are built-in tools of the Responses API: set transport to %q to use them, and pass Genkit tools with genkit.WithTools", TransportResponses)
	}
	keys := chatConfigKeys()
	if transport == TransportResponses {
		keys = responsesConfigKeys()
	}
	var foreign []string
	for k := range params {
		if !keys[k] {
			foreign = append(foreign, k)
		}
	}
	if len(foreign) > 0 {
		slices.Sort(foreign)
		other := TransportResponses
		if transport == TransportResponses {
			other = TransportChatCompletions
		}
		if responsesOnly && transport == TransportResponses {
			return "", chat, resp, status.Errorf(status.ErrInvalidArgument,
				"config keys %s are not %s settings, and %s is served only over the Responses API", strings.Join(foreign, ", "), transport, id)
		}
		return "", chat, resp, status.Errorf(status.ErrInvalidArgument,
			"config keys %s are not %s settings: set transport to %q to use them", strings.Join(foreign, ", "), transport, other)
	}
	raw, err := json.Marshal(params)
	if err != nil {
		return "", chat, resp, status.Errorf(status.ErrInvalidArgument, "config: %v", err)
	}
	if transport == TransportResponses {
		err = json.Unmarshal(raw, &resp)
	} else {
		err = json.Unmarshal(raw, &chat)
	}
	if err != nil {
		return "", chat, resp, status.Errorf(status.ErrInvalidArgument, "config for %s: %v", transport, err)
	}
	return transport, chat, resp, nil
}

// isChatOnlyModel reports whether id names a model OpenAI serves only over
// Chat Completions, which claims only what Chat Completions supports.
func isChatOnlyModel(id string) bool {
	id = strings.TrimPrefix(id, provider+"/")
	return strings.HasPrefix(id, "gpt-5-search-api")
}

// propertyKeys is the set of top-level properties of a schema.
func propertyKeys(s map[string]any) map[string]bool {
	props, _ := s["properties"].(map[string]any)
	keys := make(map[string]bool, len(props))
	for k := range props {
		keys[k] = true
	}
	return keys
}

var (
	chatConfigKeys      = sync.OnceValue(func() map[string]bool { return propertyKeys(hooks.ChatConfigSchema()) })
	responsesConfigKeys = sync.OnceValue(func() map[string]bool { return propertyKeys(hooks.ResponsesConfigSchema()) })
)

// unionConfigSchema is the config schema of a model served over either API:
// every property of both, a property the two define differently accepting
// either, and transport. Built once and shared.
var unionConfigSchema = sync.OnceValue(func() map[string]any {
	s := cloneSchema(hooks.ChatConfigSchema())
	props, _ := s["properties"].(map[string]any)
	respProps, _ := cloneSchema(hooks.ResponsesConfigSchema())["properties"].(map[string]any)
	for k, rs := range respProps {
		cs, ok := props[k]
		switch {
		case !ok || cs == true:
			// A property one API hides as Genkit-managed takes the other's.
			props[k] = rs
		case rs == true:
		case !reflect.DeepEqual(withoutDescription(cs), withoutDescription(rs)):
			props[k] = map[string]any{"anyOf": []any{cs, rs}}
		}
	}
	delete(s, "$id")
	props[transportKey] = map[string]any{
		"type":        "string",
		"enum":        []any{string(TransportChatCompletions), string(TransportResponses), nil},
		"description": "The API the request goes over. Unset, the plugin's Transport, else the model's default: the Responses API for models OpenAI serves only there, else Chat Completions. Each API takes its own settings.",
	}
	return s
})

// withoutDescription is a property schema without its description, so two
// definitions that differ only in their wording compare equal.
func withoutDescription(s any) any {
	m, ok := s.(map[string]any)
	if !ok {
		return s
	}
	m = maps.Clone(m)
	delete(m, "description")
	return m
}

// cloneSchema deep-copies a JSON schema map.
func cloneSchema(s map[string]any) map[string]any {
	b, err := json.Marshal(s)
	if err != nil {
		panic(fmt.Sprintf("marshaling a config schema: %v", err))
	}
	var c map[string]any
	if err := json.Unmarshal(b, &c); err != nil {
		panic(fmt.Sprintf("unmarshaling a config schema: %v", err))
	}
	return c
}

// unionSupports is what a model served over either API supports: what
// either does. Chat Completions may still reject what only the Responses
// API takes, which the API error then reports.
func unionSupports(a, b genkit.ModelSupports) genkit.ModelSupports {
	u := a
	u.Multiturn = a.Multiturn || b.Multiturn
	u.Tools = a.Tools || b.Tools
	u.ToolChoice = a.ToolChoice || b.ToolChoice
	u.SystemRole = a.SystemRole || b.SystemRole
	u.Media = a.Media || b.Media
	u.Output = slices.Clone(a.Output)
	for _, f := range b.Output {
		if !slices.Contains(u.Output, f) {
			u.Output = append(u.Output, f)
		}
	}
	if a.Constrained != genkit.ConstrainedSupportAll && b.Constrained != "" {
		if b.Constrained == genkit.ConstrainedSupportAll || a.Constrained == "" || a.Constrained == genkit.ConstrainedSupportNone {
			u.Constrained = b.Constrained
		}
	}
	return u
}

// isReasoningModel reports whether id names a reasoning model, which takes
// encrypted reasoning: a Responses-only model, or a catalogued o-series,
// gpt-5 or gpt-6 model. Other models reject a request that asks for it.
func isReasoningModel(id string) bool {
	id = strings.TrimPrefix(id, provider+"/")
	if isResponsesOnlyModel(id) {
		return true
	}
	if base, ok := fineTuneBase(id); ok {
		id = base
	}
	if _, ok := curatedModels[id]; !ok || isChatOnlyModel(id) {
		return false
	}
	return isOSeries(id) || strings.HasPrefix(id, "gpt-5") || strings.HasPrefix(id, "gpt-6")
}
