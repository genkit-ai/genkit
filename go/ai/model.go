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

package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/genkit-ai/genkit-go/v2/core/logger"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

// regBinder is an unexported alias of [base.RegisterBinder] embedded in
// concrete AI primitive types so internal registration stays out of godoc.
type regBinder = base.RegisterBinder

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
		resp.Usage.InputImages = countInputParts(req, func(part *Part) bool { return part.IsImage() })
	}
	if resp.Usage.OutputImages == 0 {
		resp.Usage.OutputImages = countOutputParts(resp, func(part *Part) bool { return part.IsImage() })
	}
	if resp.Usage.InputVideos == 0 {
		resp.Usage.InputVideos = countInputParts(req, func(part *Part) bool { return part.IsVideo() })
	}
	if resp.Usage.OutputVideos == 0 {
		resp.Usage.OutputVideos = countOutputParts(resp, func(part *Part) bool { return part.IsVideo() })
	}
	if resp.Usage.InputAudioFiles == 0 {
		resp.Usage.InputAudioFiles = countInputParts(req, func(part *Part) bool { return part.IsAudio() })
	}
	if resp.Usage.OutputAudioFiles == 0 {
		resp.Usage.OutputAudioFiles = countOutputParts(resp, func(part *Part) bool { return part.IsAudio() })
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
		case p == nil:
		case p.ToolRequest != nil:
			if n, ok := names[p.ToolRequest.Name]; ok {
				tr := *p.ToolRequest
				tr.Name = n
				renamed = p.Clone()
				renamed.ToolRequest = &tr
			}
		case p.ToolResponse != nil:
			if n, ok := names[p.ToolResponse.Name]; ok {
				tr := *p.ToolResponse
				tr.Name = n
				renamed = p.Clone()
				renamed.ToolResponse = &tr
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
			if part != nil && part.Text != "" {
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
		if part != nil && part.Text != "" {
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
