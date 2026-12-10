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
//
// SPDX-License-Identifier: Apache-2.0

package genkit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/genkit-ai/genkit-go/v2/schema"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// chainModelMiddleware applies built-in model wrappers in order so that
// chainModelMiddleware(m1, m2)(fn) == m1(m2(fn)).
func chainModelMiddleware(middlewares ...modelMiddleware) modelMiddleware {
	return func(h modelFunc) modelFunc {
		for i := len(middlewares) - 1; i >= 0; i-- {
			h = middlewares[i](h)
		}
		return h
	}
}

// augmentWithContextOptions configures how a request is augmented with context.
type augmentWithContextOptions struct {
	Preface      *string                                                                // Preceding text to place before the rendered context documents.
	ItemTemplate func(d Document, index int, options *augmentWithContextOptions) string // A function to render a document into a text part to be included in the message.
	CitationKey  *string                                                                // Metadata key to use for citation reference. Pass `nil` to provide no citations.
}

// contextPreface is the default preface for context augmentation.
const contextPreface = "\n\nUse the following information to complete your task:\n\n"

// CalculateInputOutputUsage fills in the character, image, and video counts on
// resp.Usage, for providers whose API reports token counts only.
func CalculateInputOutputUsage(req *ModelRequest, resp *ModelResponse) {
	if resp.Usage == nil {
		resp.Usage = &GenerationUsage{}
	}
	if resp.Usage.InputCharacters == 0 {
		resp.Usage.InputCharacters = countInputCharacters(req)
	}
	if resp.Usage.OutputCharacters == 0 {
		resp.Usage.OutputCharacters = countOutputCharacters(resp)
	}
	if resp.Usage.InputImages == 0 {
		resp.Usage.InputImages = countInputParts(req, func(part *Part) bool { return part != nil && part.Media.IsImage() })
	}
	if resp.Usage.OutputImages == 0 {
		resp.Usage.OutputImages = countOutputParts(resp, func(part *Part) bool { return part != nil && part.Media.IsImage() })
	}
	if resp.Usage.InputVideos == 0 {
		resp.Usage.InputVideos = countInputParts(req, func(part *Part) bool { return part != nil && part.Media.IsVideo() })
	}
	if resp.Usage.OutputVideos == 0 {
		resp.Usage.OutputVideos = countOutputParts(resp, func(part *Part) bool { return part != nil && part.Media.IsVideo() })
	}
	if resp.Usage.InputAudioFiles == 0 {
		resp.Usage.InputAudioFiles = countInputParts(req, func(part *Part) bool { return part != nil && part.Media.IsAudio() })
	}
	if resp.Usage.OutputAudioFiles == 0 {
		resp.Usage.OutputAudioFiles = countOutputParts(resp, func(part *Part) bool { return part != nil && part.Media.IsAudio() })
	}
}

// addAutomaticTelemetry creates middleware that automatically measures latency and calculates character and media counts.
func addAutomaticTelemetry() modelMiddleware {
	return func(fn modelFunc) modelFunc {
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			startTime := time.Now()

			// Call the underlying model function
			resp, err := fn(ctx, req, cb)
			if err != nil {
				return nil, err
			}

			// Calculate latency
			latencyMs := float64(time.Since(startTime).Nanoseconds()) / 1e6
			if resp.LatencyMs == 0 {
				resp.LatencyMs = latencyMs
			}

			CalculateInputOutputUsage(req, resp)

			return resp, nil
		}
	}
}

// reportUsage reports each response's usage to the context's usage sink (see
// [base.WithUsageSink]), so every route to a model action counts: the
// generate loop, a hook that calls another model directly, a nested generate.
// It wraps the telemetry middleware so the usage it reports carries the
// character and media counts.
func reportUsage() modelMiddleware {
	return func(fn modelFunc) modelFunc {
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			resp, err := fn(ctx, req, cb)
			if resp != nil && resp.Usage != nil {
				if sink := base.UsageSinkFromContext(ctx); sink != nil {
					sink(resp.Usage)
				}
			}
			return resp, err
		}
	}
}

// stampMessageModel stamps the model's action name on the response message when
// the plugin did not set one, so downstream plugins can detect cross-provider
// history when replaying reasoning, thought signatures, and server-executed
// tool parts.
func stampMessageModel(model string) modelMiddleware {
	return func(fn modelFunc) modelFunc {
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			resp, err := fn(ctx, req, cb)
			if resp != nil && resp.Message != nil && resp.Message.Model == "" {
				resp.Message.Model = model
			}
			return resp, err
		}
	}
}

// fillRequest sets the response's Request, when the model left it unset, to
// the request the model action received. Generate wraps the model action with
// it, outside the wrappers that rewrite the request (a simulated system
// prompt, injected context), so [ModelResponse.History] gives back the
// caller's conversation, not the rewritten one, and agrees with the request
// an observer reports. The model action's own output does not carry the
// request, so its trace and wire form do not repeat the input.
func fillRequest() modelMiddleware {
	return func(fn modelFunc) modelFunc {
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			resp, err := fn(ctx, req, cb)
			if resp != nil && resp.Request == nil {
				resp.Request = req
			}
			return resp, err
		}
	}
}

// bareToolNames shows the model each tool under the last segment of its name,
// so that "mcp/fs_read_file" reaches the model as "fs_read_file": providers
// reject "/" in function names. The generation keeps the full names, which
// address the tools in the registry; only the request the model function
// receives and the responses and chunks it returns are translated. A tool
// whose bare name would collide with another tool keeps its full name.
func bareToolNames() modelMiddleware {
	return func(fn modelFunc) modelFunc {
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			toModel, fromModel := bareToolNameMaps(ctx, req.Tools)
			if len(toModel) == 0 {
				return fn(ctx, req, cb)
			}

			out := *req
			out.Tools = make([]*ToolDefinition, len(req.Tools))
			for i, def := range req.Tools {
				if bare, ok := toModel[def.Name]; ok {
					d := *def
					d.Name = bare
					def = &d
				}
				out.Tools[i] = def
			}
			out.Messages = make([]*Message, len(req.Messages))
			for i, msg := range req.Messages {
				out.Messages[i] = renameToolParts(msg, toModel)
			}

			var outCb ModelStreamCallback
			if cb != nil {
				outCb = func(ctx context.Context, chunk *ModelResponseChunk) error {
					if chunk != nil {
						c := *chunk
						c.Content, _ = renamePartsTools(chunk.Content, fromModel)
						chunk = &c
					}
					return cb(ctx, chunk)
				}
			}

			resp, err := fn(ctx, &out, outCb)
			if resp != nil {
				resp.Message = renameToolParts(resp.Message, fromModel)
				if resp.Request == &out || resp.Request == nil {
					resp.Request = req
				}
			}
			return resp, err
		}
	}
}

// bareToolNameMaps returns the bare name of each tool that has a unique one,
// and its inverse.
func bareToolNameMaps(ctx context.Context, defs []*ToolDefinition) (toModel, fromModel map[string]string) {
	full := make(map[string]bool, len(defs))
	bareCount := make(map[string]int, len(defs))
	for _, def := range defs {
		full[def.Name] = true
		bareCount[def.Name[strings.LastIndex(def.Name, "/")+1:]]++
	}
	for _, def := range defs {
		i := strings.LastIndex(def.Name, "/")
		if i < 0 {
			continue
		}
		bare := def.Name[i+1:]
		if bareCount[bare] > 1 || full[bare] {
			logger.Warn(ctx, "tool keeps its full name for the model because its bare name is not unique", "tool", def.Name, "bareName", bare)
			continue
		}
		if toModel == nil {
			toModel, fromModel = map[string]string{}, map[string]string{}
		}
		toModel[def.Name] = bare
		fromModel[bare] = def.Name
	}
	return toModel, fromModel
}

// renameToolParts returns msg with the tool names in its tool request and
// response parts renamed by names, sharing msg when nothing is renamed.
func renameToolParts(msg *Message, names map[string]string) *Message {
	if msg == nil {
		return nil
	}
	content, renamed := renamePartsTools(msg.Content, names)
	if !renamed {
		return msg
	}
	m := *msg
	m.Content = content
	return &m
}

// renamePartsTools returns parts with the tool names in tool request and
// response parts renamed by names, and whether it renamed any. It returns parts
// itself when nothing is renamed, and otherwise a new slice whose renamed parts
// are copies.
func renamePartsTools(parts []*Part, names map[string]string) ([]*Part, bool) {
	var out []*Part
	for i, p := range parts {
		var renamed *Part
		switch {
		case p == nil || p.isProviderExecuted():
		case p.ToolRequest != nil:
			if n, ok := names[p.ToolRequest.Name]; ok {
				renamed = p.Clone()
				renamed.ToolRequest.Name = n
			}
		case p.ToolResponse != nil:
			if n, ok := names[p.ToolResponse.Name]; ok {
				renamed = p.Clone()
				renamed.ToolResponse.Name = n
			}
		}
		if renamed == nil {
			if out != nil {
				out[i] = p
			}
			continue
		}
		if out == nil {
			out = slices.Clone(parts)
		}
		out[i] = renamed
	}
	if out == nil {
		return parts, false
	}
	return out, true
}

func init() {
	base.FailedModelResponse = func(ctx context.Context, req any, err error) any {
		r, _ := req.(*ModelRequest)
		return failurePartial(ctx, nil, r, err)
	}
}

// countInputParts counts parts in the input request that match the given predicate.
func countInputParts(req *ModelRequest, predicate func(*Part) bool) int {
	if req == nil {
		return 0
	}

	count := 0
	for _, msg := range req.Messages {
		if msg == nil {
			continue
		}
		for _, part := range msg.Content {
			if part != nil && predicate(part) {
				count++
			}
		}
	}
	return count
}

// countInputCharacters counts the total characters in the input request.
func countInputCharacters(req *ModelRequest) int {
	if req == nil {
		return 0
	}

	total := 0
	for _, msg := range req.Messages {
		if msg == nil {
			continue
		}
		for _, part := range msg.Content {
			if part.IsText() && part.Text != "" {
				total += len(part.Text)
			}
		}
	}
	return total
}

// countOutputParts counts parts in the output response that match the given predicate.
func countOutputParts(resp *ModelResponse, predicate func(*Part) bool) int {
	if resp == nil || resp.Message == nil {
		return 0
	}

	count := 0
	for _, part := range resp.Message.Content {
		if part != nil && predicate(part) {
			count++
		}
	}
	return count
}

// countOutputCharacters counts the total characters in the output response.
func countOutputCharacters(resp *ModelResponse) int {
	if resp == nil || resp.Message == nil {
		return 0
	}

	total := 0
	for _, part := range resp.Message.Content {
		if part.IsText() && part.Text != "" {
			total += len(part.Text)
		}
	}
	return total
}

// simulateSystemPrompt provides a simulated system prompt for models that don't support it natively.
func simulateSystemPrompt(modelOpts *ModelOptions, opts map[string]string) modelMiddleware {
	return func(next modelFunc) modelFunc {
		return func(ctx context.Context, input *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			// Short-circuiting middleware if system role is supported in model.
			if modelOpts.Supports.SystemRole {
				return next(ctx, input, cb)
			}
			preface := "SYSTEM INSTRUCTIONS:\n"
			acknowledgement := "Understood."

			if opts != nil {
				if p, ok := opts["preface"]; ok {
					preface = p
				}
				if a, ok := opts["acknowledgement"]; ok {
					acknowledgement = a
				}
			}
			modifiedMessages := make([]*Message, len(input.Messages))
			copy(modifiedMessages, input.Messages)
			for i, message := range input.Messages {
				if message.Role == "system" {
					systemPrompt := message.Content
					userMessage := &Message{
						Role:    "user",
						Content: append([]*Part{NewTextPart(preface)}, systemPrompt...),
					}
					modelMessage := NewModelTextMessage(acknowledgement)

					modifiedMessages = append(modifiedMessages[:i], append([]*Message{userMessage, modelMessage}, modifiedMessages[i+1:]...)...)
					break
				}
			}
			input.Messages = modifiedMessages
			return next(ctx, input, cb)
		}
	}
}

// validateSupport validates whether a model supports the features used in the model request.
func validateSupport(model string, opts *ModelOptions) modelMiddleware {
	return func(next modelFunc) modelFunc {
		return func(ctx context.Context, input *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if opts == nil {
				opts = &ModelOptions{
					Supports: &ModelSupports{},
					Versions: []string{},
				}
			}

			if !opts.Supports.Media {
				for _, msg := range input.Messages {
					for _, part := range msg.Content {
						if part.IsMedia() {
							return nil, status.Errorf(ErrUnsupportedByModel, "model %q does not support media, but media was provided. Request: %+v", model, input)
						}
					}
				}
			}

			if !opts.Supports.Tools && len(input.Tools) > 0 {
				return nil, status.Errorf(ErrUnsupportedByModel, "model %q does not support tool use, but tools were provided. Request: %+v", model, input)
			}

			if !opts.Supports.Multiturn && len(input.Messages) > 1 {
				return nil, status.Errorf(ErrUnsupportedByModel, "model %q does not support multiple messages, but %d were provided. Request: %+v", model, len(input.Messages), input)
			}

			if !opts.Supports.ToolChoice && input.ToolChoice != "" && input.ToolChoice != ToolChoiceAuto {
				return nil, status.Errorf(ErrUnsupportedByModel, "model %q does not support tool choice, but tool choice was provided. Request: %+v", model, input)
			}

			if !opts.Supports.SystemRole {
				for _, msg := range input.Messages {
					if msg.Role == RoleSystem {
						return nil, status.Errorf(ErrUnsupportedByModel, "model %q does not support system role, but system role was provided. Request: %+v", model, input)
					}
				}
			}

			if opts.Stage == ModelStageDeprecated {
				logger.Warn(ctx, "model is deprecated and may be removed in a future release", "model", model)
			}

			if (opts.Supports.Constrained == "" ||
				opts.Supports.Constrained == ConstrainedSupportNone ||
				(opts.Supports.Constrained == ConstrainedSupportNoTools && len(input.Tools) > 0)) &&
				input.Output != nil && input.Output.Constrained {
				return nil, status.Errorf(ErrUnsupportedByModel, "model %q does not support native constrained output, but constrained output was requested. Request: %+v", model, input)
			}

			return next(ctx, input, cb)
		}
	}
}

// validateVersion validates that the requested model version is supported.
// It runs against the raw, pre-conversion config (see [normalizeConfig])
// because conversion into a Config type without a version field would
// silently drop the key. A model that declares no versions is unconstrained:
// the declared list curates the known versions, it does not exist to forbid
// pinning on models that never enumerated any.
func validateVersion(model string, versions []string, config any) error {
	if len(versions) == 0 {
		return nil
	}

	var configMap map[string]any

	switch c := config.(type) {
	case map[string]any:
		configMap = c
	default:
		data, err := json.Marshal(config)
		if err != nil {
			return nil
		}
		if err := json.Unmarshal(data, &configMap); err != nil {
			return nil
		}
	}

	versionVal, exists := configMap["version"]
	if !exists {
		return nil
	}

	version, ok := versionVal.(string)
	if !ok {
		return status.Errorf(status.ErrInvalidArgument, "version must be a string, got %T", versionVal)
	}

	if slices.Contains(versions, version) {
		return nil
	}

	return status.Errorf(ErrUnsupportedByModel, "model %q does not support version %q, supported versions: %v", model, version, versions)
}

// ContextItemTemplate is the default item template for context augmentation.
func contextItemTemplate(d Document, index int, options *augmentWithContextOptions) string {
	out := "- "
	if options != nil && options.CitationKey != nil {
		out += fmt.Sprintf("[%v]: ", d.Metadata[*options.CitationKey])
	} else if options == nil || options.CitationKey == nil {
		if ref, ok := d.Metadata["ref"]; ok {
			out += fmt.Sprintf("[%v]: ", ref)
		} else if id, ok := d.Metadata["id"]; ok {
			out += fmt.Sprintf("[%v]: ", id)
		} else {
			out += fmt.Sprintf("[%v]: ", strconv.Itoa(index))
		}
	}
	out += d.concatText() + "\n"
	return out
}

// augmentWithContext augments a request with context documents.
func augmentWithContext(modelOpts *ModelOptions, augOpts *augmentWithContextOptions) modelMiddleware {
	return func(next modelFunc) modelFunc {
		return func(ctx context.Context, input *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			// Short-circuiting middleware if context is supported in model.
			if modelOpts.Supports.Context {
				return next(ctx, input, cb)
			}
			preface := contextPreface
			if augOpts != nil && augOpts.Preface != nil {
				preface = *augOpts.Preface
			}
			itemTemplate := contextItemTemplate
			if augOpts != nil && augOpts.ItemTemplate != nil {
				itemTemplate = augOpts.ItemTemplate
			}
			// if there is no context in the request, no-op
			if len(input.Docs) == 0 {
				return next(ctx, input, cb)
			}

			userMessage := lastUserMessage(input.Messages)
			// if there are no messages, no-op
			if userMessage == nil {
				return next(ctx, input, cb)
			}

			// if there is already a context part, no-op
			contextPartIndex := -1
			for i, part := range userMessage.Content {
				if part.Metadata != nil && part.Metadata["purpose"] == "context" {
					contextPartIndex = i
					break
				}
			}

			if contextPartIndex >= 0 && userMessage.Content[contextPartIndex].Metadata["pending"] == nil {
				return next(ctx, input, cb)
			}

			out := preface
			for i, doc := range input.Docs {
				out += itemTemplate(*doc, i, augOpts)
			}
			out += "\n"

			if contextPartIndex >= 0 {
				userMessage.Content[contextPartIndex] = &Part{
					Text:     out,
					Metadata: map[string]any{"purpose": "context"},
				}
			} else {
				userMessage.Content = append(userMessage.Content, &Part{
					Text:     out,
					Metadata: map[string]any{"purpose": "context"},
				})
			}
			return next(ctx, input, cb)
		}
	}
}

// lastUserMessage returns the last user message from a list of messages.
func lastUserMessage(messages []*Message) *Message {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			return messages[i]
		}
	}
	return nil
}

// concatText returns the concatenated text parts of the document content.
func (d *Document) concatText() string {
	var builder strings.Builder
	for _, part := range d.Content {
		if part.IsText() {
			builder.WriteString(part.Text)
		}
	}
	return builder.String()
}

// Overlay returns o with every field set in override replacing o's. A field
// left at its zero value in override keeps o's.
func (o ModelOptions) Overlay(override ModelOptions) ModelOptions {
	if override.ConfigSchema != nil {
		o.ConfigSchema = override.ConfigSchema
	}
	if override.Label != "" {
		o.Label = override.Label
	}
	if override.Stage != "" {
		o.Stage = override.Stage
	}
	if override.Supports != nil {
		o.Supports = override.Supports
	}
	if override.Versions != nil {
		o.Versions = override.Versions
	}
	if override.Metadata != nil {
		o.Metadata = override.Metadata
	}
	return o
}

func cloneModelSupports(s *ModelSupports) *ModelSupports {
	if s == nil {
		return &ModelSupports{}
	}
	c := *s
	c.ContentType = slices.Clone(s.ContentType)
	c.Output = slices.Clone(s.Output)
	return &c
}

// requestInputSchema infers the JSON schema for a request type and, when a
// config schema is provided, advertises it under the request's config slot.
// key names the request type's wire field for per-request configuration:
// "config" for [ModelRequest], "options" for the other request types.
func requestInputSchema(req any, key string, configSchema map[string]any) map[string]any {
	inputSchema := schema.Infer(req)
	if inputSchema != nil && configSchema != nil {
		if props, ok := inputSchema["properties"].(map[string]any); ok {
			props[key] = configSchema
		}
	}
	return inputSchema
}

// typedConfigFn wraps fn so it receives the typed config alongside a request
// whose type-erased config slot has been normalized to the same value, meaning
// the request's two views of the config never disagree. slot points at that
// slot on the shallow copy this makes: the incoming request is caller-owned
// memory that may be reused across actions or turns, so it keeps carrying the
// raw config.
//
// Models go through [normalizeConfig] instead, which does the same thing as
// middleware so the built-in wrappers see the typed value too.
func typedConfigFn[Req, Resp, Config any](
	slot func(*Req) *any,
	fn func(context.Context, *Req, Config) (*Resp, error),
) func(context.Context, *Req) (*Resp, error) {
	return func(ctx context.Context, req *Req) (*Resp, error) {
		reqCopy := *req
		cfg, err := resolveConfigInto[Config](slot(&reqCopy))
		if err != nil {
			return nil, err
		}
		return fn(ctx, &reqCopy, cfg)
	}
}

// actionMetadata builds an action descriptor's metadata: the caller's maps are
// merged in order, then the built-in entries and the action type are stamped
// over them so they cannot be corrupted. Registry discovery depends on those.
func actionMetadata(atype action.Type, builtin map[string]any, callerMetadata ...map[string]any) map[string]any {
	size := len(builtin) + 1
	for _, m := range callerMetadata {
		size += len(m)
	}
	metadata := make(map[string]any, size)
	for _, m := range callerMetadata {
		maps.Copy(metadata, m)
	}
	maps.Copy(metadata, builtin)
	metadata["type"] = atype
	return metadata
}

// nullableConfigSchema wraps a config schema for the request input-schema
// slot so that an explicit JSON null is accepted on the wire: a typed-nil Go
// config marshals to null and resolves to the zero Config value, so it must
// not be rejected by input validation. The advertised config schema (the
// customOptions metadata) stays unwrapped.
func nullableConfigSchema(schema map[string]any) map[string]any {
	if schema == nil {
		return nil
	}
	return map[string]any{"anyOf": []any{schema, map[string]any{"type": "null"}}}
}

// normalizeConfig returns a model middleware that resolves the request's raw
// config into Config and passes the request on with its config slot
// normalized to the converted value. It runs as the outermost step of a
// model's built-in chain so that every wrapper after it, and the model
// function itself, sees the typed value; by then the config has already been
// validated against the model's config schema at the action boundary. The
// normalization happens on a shallow copy: the incoming request is
// caller-owned memory that may be reused across actions or turns, so it must
// keep carrying the raw config.
//
// Version validation runs here, against the raw config, because conversion is
// lossy: a "version" key sent by a JSON caller would be silently dropped when
// deserializing into a Config type that has no such field.
func normalizeConfig[Config any](model string, versions []string) modelMiddleware {
	return func(next modelFunc) modelFunc {
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if err := validateVersion(model, versions, req.Config); err != nil {
				return nil, err
			}
			reqCopy := *req
			req = &reqCopy
			if _, err := resolveConfigInto[Config](&req.Config); err != nil {
				return nil, err
			}
			return next(ctx, req, cb)
		}
	}
}

// actionConfigSchemas returns the action's effective config schema (see
// effectiveConfigSchema) and the request input schema with its config slot
// replaced by the null-tolerant wrapping of that schema. reqZero is the zero
// request value to infer the input schema from and key is the config slot's
// wire name ("options" for embedders; models go
// through [modelConfigSchemas]).
func actionConfigSchemas[Config any](override map[string]any, reqZero any, key string) (configSchema, inputSchema map[string]any) {
	configSchema, enforced := configSchemas[Config](override)
	return configSchema, requestInputSchema(reqZero, key, nullableConfigSchema(enforced))
}

// configSchemas returns the config schema the action advertises and the one it
// enforces on the wire. The advertised one is the contract, verbatim from the
// plugin or inferred from Config; the enforced one is a copy that additionally
// tolerates the nulls a partial config marshals to, which stays out of the
// advertised copy so the dev UI is not littered with it.
//
// Both a declared and an inferred schema are widened, so a config behaves the
// same whichever way its schema was arrived at. The copy is what keeps that
// safe: a plugin's declared schema is usually a package-level value.
func configSchemas[Config any](override map[string]any) (advertised, enforced map[string]any) {
	advertised = effectiveConfigSchema[Config](override)
	enforced = base.CloneSchema(advertised)
	tolerateNulls(enforced)
	return advertised, enforced
}

// modelConfigSchemas is [actionConfigSchemas] for the model config slot. It
// additionally keeps the framework-level "version" key admissible: callers
// pin a model version through the config, validateVersion consumes the key on
// the raw value, and conversion drops it, so the schema must not reject it.
// The property is added to the advertised schema as well, which is honest:
// the key is accepted on the wire.
//
// versions is the model's supported version list. Only a model that declares
// one gets the property: validateVersion rejects every value when the list is
// empty, so advertising the key there offers a field that can only error.
func modelConfigSchemas[Config any](override map[string]any, versions []string) (configSchema, inputSchema map[string]any) {
	configSchema, enforced := configSchemas[Config](override)
	if len(versions) > 0 {
		configSchema = withVersionProperty(configSchema)
		enforced = withVersionProperty(enforced)
	}
	return configSchema, requestInputSchema(ModelRequest{}, "config", nullableConfigSchema(enforced))
}

// effectiveConfigSchema returns the explicit override when set, otherwise the
// schema inferred from Config. Inferred schemas have their "required" lists
// stripped: a config is partial by nature (callers set only the fields they
// want to override), so a struct field lacking omitempty must not become a
// mandatory config key. An explicit override is the caller's contract and
// passes through untouched, which is also what keeps the in-place strip safe:
// it only ever reaches the fresh map [base.SchemaMapFor] allocates per call.
func effectiveConfigSchema[Config any](override map[string]any) map[string]any {
	if override != nil {
		return override
	}
	schema := base.SchemaMapFor[Config]()
	stripRequired(schema)
	return schema
}

// stripRequired removes "required" from schema and every subschema: a config
// is partial by nature, so a field lacking omitempty must not become mandatory.
func stripRequired(schema map[string]any) {
	delete(schema, "required")
	base.WalkSubschemas(schema, func(sub map[string]any) map[string]any {
		delete(sub, "required")
		return sub
	})
}

// tolerateNulls widens every subschema of an inferred config schema to also
// accept an explicit JSON null.
//
// A pointer, slice, or map field that lacks omitempty marshals to null when it
// is unset, so enforcing the field's declared type would reject a partially
// filled value of the config type itself: sending Config{Temperature: 0.5}
// fails on `config.list: Invalid type. Expected: array, given: null`. That is
// the same "a config is partial by nature" reasoning that strips "required",
// applied to the fields that are present but empty.
//
// Every field is widened, not just the nilable ones, because the inferred
// schema cannot tell a *string from a string. Widening costs nothing: null
// decodes to the zero value for every Go kind, which is what omitting the
// field would have produced.
func tolerateNulls(schema map[string]any) {
	base.WalkSubschemas(schema, allowNull)
}

// allowNull returns schema widened to accept null, adding to its "type" when
// it has one and wrapping it in an anyOf otherwise.
func allowNull(schema map[string]any) map[string]any {
	switch t := schema["type"].(type) {
	case string:
		if t != "null" {
			schema["type"] = []any{t, "null"}
		}
		return schema
	case []any:
		if !slices.Contains(t, any("null")) {
			schema["type"] = append(t, "null")
		}
		return schema
	}
	if len(schema) == 0 {
		return schema // Already unconstrained, so null is in.
	}
	return nullableConfigSchema(schema)
}

// withVersionProperty returns schema with a string "version" property added
// unless one is already declared or the schema constrains no properties. The
// maps are cloned before modification since an override is caller-owned.
func withVersionProperty(schema map[string]any) map[string]any {
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		return schema
	}
	if _, ok := props["version"]; ok {
		return schema
	}
	schema = maps.Clone(schema)
	props = maps.Clone(props)
	props["version"] = map[string]any{"type": "string"}
	schema["properties"] = props
	return schema
}

// resolveConfig converts the raw config value carried by a request into the
// typed Config the action was defined with. It accepts the exact Config type
// (or a pointer to it, which is dereferenced), a map[string]any (as sent by
// the Dev UI and other JSON callers, deserialized via a JSON round-trip), or
// nil (yielding the zero value). Any other type is rejected so one provider's
// config cannot be silently passed to another provider's action.
func resolveConfig[Config any](raw any) (Config, error) {
	cfg, err := base.ConvertToExact[Config](raw)
	if err != nil {
		// Public: naming the config type is what tells a caller which
		// provider's config they reached for, and it leaks nothing.
		if errors.Is(err, base.ErrTypeMismatch) {
			return cfg, status.PublicErrorf(status.ErrInvalidArgument, "invalid config type %T, want %T or map[string]any", raw, cfg)
		}
		return cfg, status.PublicErrorf(status.ErrInvalidArgument, "invalid config for %T; check that field names and value types match: %w", cfg, err)
	}
	return cfg, nil
}

// resolveConfigInto resolves the type-erased config slot at *slot into the
// typed Config (see [resolveConfig]) and normalizes the slot to the converted
// value so the request's two views of the config never disagree. The slot is
// left untouched when the resolved value is a nil pointer, map, or slice:
// boxing a typed nil would make the slot compare non-nil for a request that
// carried no config, flipping every `== nil` default check downstream while
// dereferences still panic.
func resolveConfigInto[Config any](slot *any) (Config, error) {
	cfg, err := resolveConfig[Config](*slot)
	if err != nil {
		return cfg, err
	}
	if !base.IsNil(cfg) {
		*slot = cfg
	}
	return cfg, nil
}
