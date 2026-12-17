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
		opts.Label = compat_oai.ProviderLabel(provider, id)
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
// default; its other keys must all belong to that API.
func (o *OpenAI) resolveConfig(id string, config any) (Transport, openaiGo.ChatCompletionNewParams, compat_oai.ResponsesConfig, error) {
	var chat openaiGo.ChatCompletionNewParams
	var resp compat_oai.ResponsesConfig
	switch c := config.(type) {
	case nil:
		return o.defaultTransport(id), chat, resp, nil
	case openaiGo.ChatCompletionNewParams:
		return TransportChatCompletions, c, resp, nil
	case *openaiGo.ChatCompletionNewParams:
		// A nil pointer is no config, as a prompt passes ModelRef's nil.
		if c == nil {
			return o.defaultTransport(id), chat, resp, nil
		}
		return TransportChatCompletions, *c, resp, nil
	case compat_oai.ResponsesConfig:
		return TransportResponses, chat, c, nil
	case *compat_oai.ResponsesConfig:
		if c == nil {
			return o.defaultTransport(id), chat, resp, nil
		}
		return TransportResponses, chat, *c, nil
	case *responsesRefConfig:
		if c != nil {
			resp = c.ResponsesConfig
		}
		return TransportResponses, chat, resp, nil
	case responsesRefConfig:
		return TransportResponses, chat, c.ResponsesConfig, nil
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
	// A model OpenAI serves only over the Responses API stays there: a chat
	// key in its config is an error, not a switch to an API that does not
	// serve it.
	responsesOnly := o.servesResponses(id)
	transport := o.defaultTransport(id)
	if !responsesOnly {
		transport = inferTransport(params, transport)
	}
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

// inferTransport is the API a map config with no transport belongs to: the
// one whose keys only it takes, when the config has some, else def. A
// config typed for one API and sent through JSON, as a prompt or the dev UI
// sends it, so stays on that API.
//
// Keys an API hides as Genkit-managed (its tools, say) do not count for it:
// a config that sets tools is a Responses config with built-in tools.
func inferTransport(params map[string]any, def Transport) Transport {
	chatOnly, respOnly := false, false
	for k := range params {
		inChat, inResp := chatSettingKeys()[k], responsesSettingKeys()[k]
		chatOnly = chatOnly || (inChat && !inResp)
		respOnly = respOnly || (inResp && !inChat)
	}
	switch {
	case respOnly && !chatOnly:
		return TransportResponses
	case chatOnly && !respOnly:
		return TransportChatCompletions
	}
	return def
}

// responsesRefConfig is the config [ResponsesModelRef] carries: it pins the
// Responses API, and keeps that pin when it is sent as JSON.
type responsesRefConfig struct {
	compat_oai.ResponsesConfig
}

// MarshalJSON adds the transport to the params.
func (c responsesRefConfig) MarshalJSON() ([]byte, error) {
	b, err := json.Marshal(c.ResponseNewParams)
	if err != nil {
		return nil, err
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	if m == nil {
		m = map[string]any{}
	}
	m[transportKey] = string(TransportResponses)
	return json.Marshal(m)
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

// settingKeys is the set of top-level properties of a schema that are not
// hidden as Genkit-managed, whose schema is true.
func settingKeys(s map[string]any) map[string]bool {
	props, _ := s["properties"].(map[string]any)
	keys := map[string]bool{}
	for k, v := range props {
		if v != true {
			keys[k] = true
		}
	}
	return keys
}

var (
	chatConfigKeys       = sync.OnceValue(func() map[string]bool { return propertyKeys(hooks.ChatConfigSchema()) })
	responsesConfigKeys  = sync.OnceValue(func() map[string]bool { return propertyKeys(hooks.ResponsesConfigSchema()) })
	chatSettingKeys      = sync.OnceValue(func() map[string]bool { return settingKeys(hooks.ChatConfigSchema()) })
	responsesSettingKeys = sync.OnceValue(func() map[string]bool { return settingKeys(hooks.ResponsesConfigSchema()) })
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
