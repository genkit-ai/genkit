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
	"encoding/json"
	"slices"
	"strings"
	"sync"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"github.com/invopop/jsonschema"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/packages/param"
	"github.com/openai/openai-go/responses"
)

func init() {
	hooks.OnOpenAIHost = func(o any) bool { return o.(*OpenAICompatible).onOpenAIHost() }
	hooks.NewResponsesModel = func(o any, id string, opts genkit.ModelOptions) *genkit.Model {
		return newResponsesModel(o.(*OpenAICompatible), id, opts)
	}
	hooks.ResponsesSupports = responsesSupports
}

// responsesSupports returns what a model served over the Responses API
// supports. Tools are not offered yet. Each call returns a fresh value.
func responsesSupports() genkit.ModelSupports {
	return genkit.ModelSupports{
		Multiturn:   true,
		SystemRole:  true,
		Media:       true,
		Output:      []string{"text", "json"},
		Constrained: genkit.ConstrainedSupportAll,
	}
}

// newResponsesModel creates an unregistered model served over OpenAI's
// Responses API (POST /v1/responses) rather than Chat Completions. Its config
// is the OpenAI SDK's [responses.ResponseNewParams]: a config Model pins the
// model version the request is served by, store defaults to false, and the
// fields Genkit builds from the request (input, tools, tool_choice and the
// text format) are rejected, naming the option to use instead.
//
// Leading system messages become the request's instructions, after which a
// config's own instructions follow. A streaming request gets the whole reply
// as one chunk.
func newResponsesModel(o *OpenAICompatible, id string, opts genkit.ModelOptions) *genkit.Model {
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
	return genkit.NewModel(action.NewName(o.Provider, id), &opts, func(
		ctx context.Context,
		input *genkit.ModelRequest,
		config responses.ResponseNewParams,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		params, wrapped, err := toResponsesRequest(id, input, config, o.objectSchemaRoot, responsesMediaTypes)
		if err != nil {
			return nil, err
		}
		resp, err := o.client.Responses.New(ctx, *params)
		if err != nil {
			return nil, classifyAPIError(err, o.ClassifyError)
		}
		out, err := fromResponse(resp, wrapped)
		if err != nil {
			return nil, err
		}
		out.Request = input
		if cb != nil && out.Message != nil && len(out.Message.Content) > 0 {
			if err := cb(ctx, &genkit.ModelResponseChunk{Role: genkit.RoleModel, Content: out.Message.Content}); err != nil {
				return nil, err
			}
		}
		return out, nil
	})
}

// responsesSchemaOverrides hides the request fields a Genkit option owns from
// the dev UI; [rejectManagedResponsesConfig] names the option to a caller who
// sets one anyway.
var responsesSchemaOverrides = schema.Overrides{
	Descriptions: map[string]string{
		"instructions":         "Instructions placed before the conversation, after those from leading system messages.",
		"max_output_tokens":    "Upper bound on tokens generated for this request, visible output and reasoning tokens both.",
		"model":                "Pins the exact model version the request is served by. When unset, the request is served by the model named in the action.",
		"reasoning":            "Reasoning settings for reasoning models: effort (e.g. low, medium, high) and summary.",
		"store":                "Whether OpenAI stores the response for later retrieval. Defaults to false.",
		"temperature":          "Sampling temperature from 0 to 2. Higher values increase randomness; lower values make output more focused.",
		"top_logprobs":         "Number of most likely tokens, 0 to 20, to return log probabilities for at each position.",
		"top_p":                "Nucleus sampling: consider only the tokens making up this cumulative probability mass.",
		"truncation":           "auto drops items from the middle of the conversation when it exceeds the context window; disabled fails instead.",
		"service_tier":         "Processing tier the request runs on, e.g. auto, default, flex, or priority.",
		"metadata":             "Up to 16 key-value string pairs attached to the response.",
		"user":                 "Stable identifier for the end user, which OpenAI uses to detect abuse.",
		"include":              "Additional output to include in the response, e.g. message.output_text.logprobs.",
		"prompt":               "A prompt template stored in OpenAI, and the variables to fill it with.",
		"parallel_tool_calls":  "Whether the model may call several tools in parallel during a single turn.",
		"max_tool_calls":       "Maximum number of calls to built-in tools in one response.",
		"background":           "Not supported: the plugin waits for the response.",
		"previous_response_id": "Not supported yet: the plugin sends the whole conversation.",
	},
	Hidden: []string{
		"input",       // genkit.WithMessages / genkit.WithPrompt
		"tools",       // genkit.WithTools
		"tool_choice", // genkit.WithToolChoice
		"text",        // genkit.WithOutputType / genkit.WithOutputFormat
	},
}

// responsesConfigSchema is the schema advertised by models that take
// [responses.ResponseNewParams] as their config, built once and shared.
var responsesConfigSchema = sync.OnceValue(func() map[string]any {
	s := reflectConfigSchema(responses.ResponseNewParams{}, map[string]*jsonschema.Schema{
		// A string, or an input text, image or file object.
		"ResponsePromptVariableUnionParam": {AnyOf: []*jsonschema.Schema{{Type: "string"}, {Type: "object"}}},
	})
	stripParamObjArtifact(s)
	responsesSchemaOverrides.Apply(s)
	// The SDK params decode function tools from JSON but drop built-in ones,
	// so a config from the dev UI would lose them silently, past the check
	// in rejectManagedResponsesConfig. The schema refuses the field instead,
	// before the config is decoded.
	if props, ok := s["properties"].(map[string]any); ok {
		props["tools"] = map[string]any{
			"not":         map[string]any{},
			"description": "Not a config field: set tools with genkit.WithTools().",
		}
	}
	return s
})

// rejectManagedResponsesConfig reports a config field that a Genkit option
// owns, or that the plugin cannot serve.
func rejectManagedResponsesConfig(c *responses.ResponseNewParams) error {
	switch {
	case c.Input.OfString.Valid() || len(c.Input.OfInputItemList) > 0:
		return status.Errorf(status.ErrInvalidArgument, "input must be set using Genkit feature: genkit.WithMessages() or genkit.WithPrompt()")
	case len(c.Tools) > 0:
		return status.Errorf(status.ErrInvalidArgument, "tools must be set using Genkit feature: genkit.WithTools()")
	case c.ToolChoice.OfToolChoiceMode.Valid() || c.ToolChoice.OfHostedTool != nil || c.ToolChoice.OfFunctionTool != nil:
		return status.Errorf(status.ErrInvalidArgument, "tool choice must be set using Genkit feature: genkit.WithToolChoice()")
	case c.Text.Format.OfText != nil || c.Text.Format.OfJSONSchema != nil || c.Text.Format.OfJSONObject != nil:
		return status.Errorf(status.ErrInvalidArgument, "output format must be set using Genkit feature: genkit.WithOutputType() or genkit.WithOutputFormat()")
	case c.Background.Valid() && c.Background.Value:
		return status.Errorf(status.ErrInvalidArgument, "background responses are not supported: the plugin waits for the response")
	case c.PreviousResponseID.Valid():
		return status.Errorf(status.ErrUnimplemented, "previous_response_id is not supported yet: the plugin sends the whole conversation")
	}
	return nil
}

// toResponsesRequest builds the Responses API request for input, starting
// from config. It reports whether the output schema went out wrapped in an
// object, which the reply has to be unwrapped from.
func toResponsesRequest(id string, input *genkit.ModelRequest, config responses.ResponseNewParams, objectSchemaRoot bool, mediaTypes []string) (*responses.ResponseNewParams, bool, error) {
	if err := rejectManagedResponsesConfig(&config); err != nil {
		return nil, false, err
	}
	if len(input.Tools) > 0 {
		return nil, false, status.Errorf(status.ErrUnimplemented, "tool calling is not supported yet on the OpenAI Responses API (model %s)", id)
	}
	if config.Model == "" {
		config.Model = id
	}
	if !config.Store.Valid() {
		config.Store = openai.Bool(false)
	}
	if config.TopLogprobs.Valid() && !slices.Contains(config.Include, responses.ResponseIncludableMessageOutputTextLogprobs) {
		config.Include = append(slices.Clip(config.Include), responses.ResponseIncludableMessageOutputTextLogprobs)
	}

	items, instructions, err := toResponsesInput(input.Messages, mediaTypes)
	if err != nil {
		return nil, false, err
	}
	if config.Instructions.Valid() && config.Instructions.Value != "" {
		instructions = append(instructions, config.Instructions.Value)
	}
	// The API needs input unless the request chains or uses a stored prompt,
	// and rejects an empty list. A request with only system messages sends
	// them as a developer message instead of as instructions.
	if len(items) == 0 && len(instructions) > 0 && !config.PreviousResponseID.Valid() && config.Prompt.ID == "" {
		items = append(items, responses.ResponseInputItemParamOfMessage(strings.Join(instructions, "\n\n"), responses.EasyInputMessageRoleDeveloper))
		instructions = nil
		config.Instructions = param.Opt[string]{}
	}
	if len(instructions) > 0 {
		config.Instructions = openai.String(strings.Join(instructions, "\n\n"))
	}
	if len(items) > 0 {
		config.Input = responses.ResponseNewParamsInputUnion{OfInputItemList: items}
	}

	wrapped := false
	if out := input.Output; out != nil && out.Format == genkit.OutputFormatJSON {
		if out.Schema == nil {
			config.Text.Format = responses.ResponseFormatTextConfigUnionParam{
				OfJSONObject: &openai.ResponseFormatJSONObjectParam{},
			}
		} else {
			s := out.Schema
			if objectSchemaRoot && !hasObjectRoot(s) {
				s = wrapSchemaRoot(s)
				wrapped = true
			}
			// Strict mode closes every object and requires every property,
			// which a schema with optional fields or open maps cannot meet;
			// such a schema goes out as a non-strict hint rather than being
			// rejected or silently narrowed.
			strict := strictCompatible(s)
			if strict {
				s = schema.Strict(s)
			}
			config.Text.Format = responses.ResponseFormatTextConfigUnionParam{
				OfJSONSchema: &responses.ResponseFormatTextJSONSchemaConfigParam{
					Name:   "output",
					Schema: s,
					Strict: openai.Bool(strict),
				},
			}
		}
	}
	return &config, wrapped, nil
}

// toResponsesInput converts Genkit messages to Responses API input items.
// System messages before any other message become instructions; later ones
// stay in place as developer messages, since moving them to the front would
// change what they apply to.
func toResponsesInput(messages []*genkit.Message, mediaTypes []string) (responses.ResponseInputParam, []string, error) {
	items := responses.ResponseInputParam{}
	var instructions []string
	for _, msg := range messages {
		if msg == nil {
			continue
		}
		switch msg.Role {
		case genkit.RoleSystem:
			var text strings.Builder
			for _, p := range msg.Content {
				if p == nil {
					continue
				}
				if !p.IsText() {
					return nil, nil, status.Errorf(status.ErrInvalidArgument, "system messages may only hold text on the OpenAI Responses API")
				}
				text.WriteString(p.Text)
			}
			if text.Len() == 0 {
				continue
			}
			if len(items) == 0 {
				instructions = append(instructions, text.String())
				continue
			}
			items = append(items, responses.ResponseInputItemParamOfMessage(text.String(), responses.EasyInputMessageRoleDeveloper))
		case genkit.RoleUser:
			content, err := toResponsesContent(msg.Content, mediaTypes)
			if err != nil {
				return nil, nil, err
			}
			if len(content) > 0 {
				items = append(items, responses.ResponseInputItemParamOfMessage(content, responses.EasyInputMessageRoleUser))
			}
		case genkit.RoleModel:
			item, err := toResponsesModelItem(msg.Content)
			if err != nil {
				return nil, nil, err
			}
			if item != nil {
				items = append(items, *item)
			}
		default:
			return nil, nil, status.Errorf(status.ErrUnimplemented, "%s messages are not supported yet on the OpenAI Responses API", msg.Role)
		}
	}
	return items, instructions, nil
}

// toResponsesContent converts the parts of a user message. Data parts are
// left out, as on Chat Completions: their payload is not text for the model.
func toResponsesContent(parts []*genkit.Part, mediaTypes []string) (responses.ResponseInputMessageContentListParam, error) {
	content := responses.ResponseInputMessageContentListParam{}
	for _, p := range parts {
		switch {
		case p == nil:
		case p.IsText():
			content = append(content, responses.ResponseInputContentParamOfInputText(p.Text))
		case p.IsMedia():
			c, err := toResponsesMedia(p, mediaTypes)
			if err != nil {
				return nil, err
			}
			content = append(content, c)
		}
	}
	return content, nil
}

// responsesMediaTypes are the media the Responses API reads: images, and as
// input_file the documents, spreadsheets, presentations, text and code its
// file inputs guide lists. Chat Completions reads PDF files only, so the
// Responses API does not use the plugin's [OpenAICompatible.MediaTypes].
var responsesMediaTypes = []string{
	"image/*",
	"application/pdf",
	"text/*",
	"application/json",
	"application/csv",
	"application/rtf",
	"application/x-yaml",
	"application/x-iif",
	"application/msword",
	"application/vnd.ms-excel",
	"application/vnd.ms-powerpoint",
	"application/vnd.openxmlformats-officedocument.*",
	"application/vnd.oasis.opendocument.text",
	"application/vnd.apple.*",
	"application/vnd.google-apps.*",
}

// toResponsesMedia converts a media part. Images, and media without a content
// type, go as input_image, which takes a data: or http(s) URL. Other types go
// as input_file, which the plugin sends only inline, as a data: URL. The Responses API takes no
// audio or video. Media outside mediaTypes ([responsesMediaTypes])
// is refused before the request; none listed accepts every type.
func toResponsesMedia(p *genkit.Part, mediaTypes []string) (responses.ResponseInputContentUnionParam, error) {
	url := p.Text
	if url == "" {
		return responses.ResponseInputContentUnionParam{}, status.Errorf(status.ErrInvalidArgument, "media part has no URL")
	}
	contentType := mediaContentType(p)
	// Audio and video first: a plugin's accepted types may list them for
	// Chat Completions, which the Responses API does not take.
	if strings.HasPrefix(contentType, "audio/") || strings.HasPrefix(contentType, "video/") {
		return responses.ResponseInputContentUnionParam{}, status.Errorf(status.ErrInvalidArgument, "the OpenAI Responses API does not take audio or video input; got %s", contentType)
	}
	if contentType != "" && !mediaTypeAccepted(mediaTypes, contentType) {
		accepted := slices.DeleteFunc(slices.Clone(mediaTypes), func(t string) bool {
			return strings.HasPrefix(t, "audio/") || strings.HasPrefix(t, "video/")
		})
		return responses.ResponseInputContentUnionParam{}, status.Errorf(status.ErrInvalidArgument,
			"%s media is not accepted; accepted types are %s", contentType, strings.Join(accepted, ", "))
	}
	switch {
	case contentType == "" || strings.HasPrefix(contentType, "image/"):
		return responses.ResponseInputContentUnionParam{OfInputImage: &responses.ResponseInputImageParam{
			Detail:   responses.ResponseInputImageDetailAuto,
			ImageURL: openai.String(url),
		}}, nil
	case !strings.HasPrefix(url, "data:"):
		return responses.ResponseInputContentUnionParam{}, status.Errorf(status.ErrInvalidArgument, "%s media must be inline as a data: URL; the plugin sends only images by URL", contentType)
	}
	return responses.ResponseInputContentUnionParam{OfInputFile: &responses.ResponseInputFileParam{
		Filename: openai.String(fileName(contentType)),
		FileData: openai.String(url),
	}}, nil
}

// toResponsesModelItem rebuilds a prior model message as one assistant
// message of its text. Reasoning and custom parts carry nothing the API can
// use, and media is left out: assistant input holds text only.
func toResponsesModelItem(parts []*genkit.Part) (*responses.ResponseInputItemUnionParam, error) {
	var content []responses.ResponseOutputMessageContentUnionParam
	for _, p := range parts {
		switch {
		case p == nil:
		case p.IsText():
			content = append(content, responses.ResponseOutputMessageContentUnionParam{
				// The API requires annotations on output_text, even empty.
				OfOutputText: &responses.ResponseOutputTextParam{Text: p.Text, Annotations: []responses.ResponseOutputTextAnnotationUnionParam{}},
			})
		case p.IsToolRequest():
			return nil, status.Errorf(status.ErrUnimplemented, "tool calling is not supported yet on the OpenAI Responses API")
		}
	}
	if len(content) == 0 {
		return nil, nil
	}
	return &responses.ResponseInputItemUnionParam{OfOutputMessage: &responses.ResponseOutputMessageParam{
		Content: content,
		Status:  responses.ResponseOutputMessageStatusCompleted,
	}}, nil
}

// fromResponse converts a Response. A failed response is an error with a
// status from its error code; an output item the plugin cannot represent yet
// is an Unimplemented error.
func fromResponse(resp *responses.Response, wrapped bool) (*genkit.ModelResponse, error) {
	if resp.Status == responses.ResponseStatusFailed {
		return nil, failedResponseError(resp)
	}
	out := &genkit.ModelResponse{
		Raw:   json.RawMessage(resp.RawJSON()),
		Usage: responsesUsage(resp.Usage),
	}
	out.FinishReason, out.FinishMessage = finishOf(resp)

	msg := &genkit.Message{Role: genkit.RoleModel}
	var refusals []string
	for _, item := range resp.Output {
		switch v := item.AsAny().(type) {
		case responses.ResponseReasoningItem:
			for _, s := range v.Summary {
				if s.Text != "" {
					msg.Content = append(msg.Content, genkit.NewReasoningPart(s.Text, nil))
				}
			}
		case responses.ResponseOutputMessage:
			for _, c := range v.Content {
				switch c := c.AsAny().(type) {
				case responses.ResponseOutputText:
					msg.Content = append(msg.Content, genkit.NewTextPart(c.Text))
				case responses.ResponseOutputRefusal:
					refusals = append(refusals, c.Refusal)
				}
			}
		default:
			return nil, status.Errorf(status.ErrUnimplemented, "OpenAI Responses API output items of type %q are not supported yet", item.Type)
		}
	}
	if len(refusals) > 0 {
		out.FinishReason = genkit.FinishReasonBlocked
		out.FinishMessage = strings.Join(refusals, "\n")
	}
	if wrapped {
		cutOff := out.FinishReason == genkit.FinishReasonLength
		for _, p := range msg.Content {
			if p.IsText() {
				p.Text = unwrapText(p.Text, cutOff)
			}
		}
	}
	out.Message = msg
	return out, nil
}

// finishOf maps the terminal state of a Response to a finish reason.
func finishOf(resp *responses.Response) (genkit.FinishReason, string) {
	switch reason := resp.IncompleteDetails.Reason; {
	case reason == "max_output_tokens":
		return genkit.FinishReasonLength, ""
	case reason == "content_filter":
		return genkit.FinishReasonBlocked, ""
	}
	switch resp.Status {
	case "", responses.ResponseStatusCompleted:
		return genkit.FinishReasonStop, ""
	case responses.ResponseStatusIncomplete:
		reason := resp.IncompleteDetails.Reason
		if reason == "" {
			reason = "no reason given"
		}
		return genkit.FinishReasonOther, "Response incomplete: " + reason + "."
	case responses.ResponseStatusCancelled:
		return genkit.FinishReasonAborted, "Response cancelled."
	}
	return genkit.FinishReasonUnknown, ""
}

// responsesUsage converts a Response's usage. OpenAI counts reasoning tokens
// inside output_tokens; Genkit counts them apart.
func responsesUsage(u responses.ResponseUsage) *genkit.GenerationUsage {
	output := int(u.OutputTokens)
	reasoning := int(u.OutputTokensDetails.ReasoningTokens)
	if reasoning > 0 && output >= reasoning {
		output -= reasoning
	}
	return &genkit.GenerationUsage{
		InputTokens:         int(u.InputTokens),
		OutputTokens:        output,
		ThoughtsTokens:      reasoning,
		TotalTokens:         int(u.TotalTokens),
		CachedContentTokens: int(u.InputTokensDetails.CachedTokens),
	}
}

// failedResponseError is the error for a Response whose status is failed.
func failedResponseError(resp *responses.Response) error {
	code := string(resp.Error.Code)
	if code == "" && resp.Error.Message == "" {
		return status.Errorf(status.ErrUnknown, "OpenAI Responses API request failed without an error payload")
	}
	return status.Errorf(failureStatus(code), "OpenAI Responses API request failed (%s): %s", code, resp.Error.Message)
}

// failureStatus maps the error code of a failed Response to a status.
func failureStatus(code string) *status.Sentinel {
	switch code {
	case "rate_limit_exceeded", "insufficient_quota":
		return status.ErrResourceExhausted
	case "context_length_exceeded", "invalid_prompt":
		return status.ErrInvalidArgument
	case "server_error":
		return status.ErrInternal
	case "vector_store_timeout":
		return status.ErrDeadlineExceeded
	}
	if strings.Contains(code, "image") {
		return status.ErrInvalidArgument
	}
	return status.ErrUnknown
}

// strictCompatible reports whether s can be sent in strict mode once
// [schema.Strict] closes its objects: every object lists its properties, all
// of them required, and nesting goes through properties and items only. An
// object without properties (a map, or any value) would be closed to {}, a
// type list is not walked by schema.Strict, and neither are combinators and
// references.
func strictCompatible(s any) bool {
	m, ok := s.(map[string]any)
	if !ok {
		return false
	}
	for _, k := range strictIncompatibleKeywords {
		if _, ok := m[k]; ok {
			return false
		}
	}
	if ap, ok := m["additionalProperties"]; ok && ap != false {
		return false
	}
	// schema.Strict closes and walks a node only when its type is a single
	// string, so a type list (["object", "null"]) would go out open.
	if _, ok := m["type"].(string); !ok {
		return false
	}
	if isSchemaType(m, "object") {
		props, ok := m["properties"].(map[string]any)
		if !ok {
			return false
		}
		required := map[string]bool{}
		switch r := m["required"].(type) {
		case []any:
			for _, name := range r {
				if n, ok := name.(string); ok {
					required[n] = true
				}
			}
		case []string:
			for _, n := range r {
				required[n] = true
			}
		}
		for name, sub := range props {
			if !required[name] || !strictCompatible(sub) {
				return false
			}
		}
	} else if _, ok := m["properties"]; ok {
		return false
	}
	if isSchemaType(m, "array") {
		items, ok := m["items"]
		if !ok || !strictCompatible(items) {
			return false
		}
	}
	return true
}

// strictIncompatibleKeywords are schema keywords that strict mode rejects
// or that [schema.Strict] does not walk.
var strictIncompatibleKeywords = []string{
	"$ref", "$defs", "definitions", "anyOf", "oneOf", "allOf", "not", "if",
	"patternProperties", "dependentSchemas", "dependentRequired", "propertyNames",
	"unevaluatedProperties", "unevaluatedItems", "minProperties", "maxProperties",
	"uniqueItems", "contains", "minContains", "maxContains", "prefixItems",
}

// isSchemaType reports whether schema m's type is t.
func isSchemaType(m map[string]any, t string) bool {
	v, _ := m["type"].(string)
	return v == t
}
