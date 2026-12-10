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

package anthropic

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"reflect"
	"regexp"
	"slices"
	"strings"

	"github.com/genkit-ai/genkit-go/v2/schema"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/invopop/jsonschema"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/packages/respjson"
)

const (
	ToolNameRegex = `^[a-zA-Z0-9_-]{1,64}$`

	// DefaultMaxOutputTokens is used when the request config does not set
	// MaxTokens, which the Anthropic API requires. It matches the JS plugin's
	// DEFAULT_MAX_OUTPUT_TOKENS and is low enough for every Claude model.
	DefaultMaxOutputTokens = 4096
)

// defaultConfigSchema is the schema every Claude model advertises for its
// config. Reflecting the SDK params struct is expensive and the result is
// read-only, so it is built once and shared by every model of both plugins.
var defaultConfigSchema = reflectConfigSchema(anthropic.MessageNewParams{})

// anthropicBlockKey names the part metadata key carrying the verbatim JSON
// map of an Anthropic server-executed tool block so same-provider history
// replays it without losing provider-specific encrypted fields.
const anthropicBlockKey = "anthropicBlock"

// partSignature extracts a reasoning signature from p.Signature, falling back
// to legacy Metadata["signature"] for hand-assembled parts.
func partSignature(p *genkit.Part) string {
	if p.Signature != "" {
		return p.Signature
	}
	if p.Metadata == nil {
		return ""
	}
	switch sig := p.Metadata["signature"].(type) {
	case string:
		return sig
	case []byte:
		return string(sig)
	}
	return ""
}

// sameAnthropicProvider reports whether msgModel was produced by provider (or
// has no recorded provenance). Same-provider Claude-to-Claude switches keep
// thinking blocks intact so the Anthropic API can preserve or drop them
// server-side; cross-provider blocks must be dropped to avoid 400 errors.
// Vertex AI shares the "vertexai" namespace with Gemini, Llama, and Mistral,
// so on vertexai we also verify the model ID is a Claude model.
func sameAnthropicProvider(msgModel, provider string) bool {
	if msgModel == "" || provider == "" {
		return true
	}
	p, id := action.ParseName(msgModel)
	if p != provider {
		return false
	}
	if provider == "vertexai" {
		lower := strings.ToLower(id)
		return strings.HasPrefix(lower, "claude-") || strings.HasPrefix(lower, "anthropic/claude-")
	}
	return true
}

// toAnthropicMediaBlock converts a media or data [genkit.Part] to the content block
// its media type calls for. Anthropic only accepts images in an image block;
// PDFs and plain text must be sent as document blocks.
func toAnthropicMediaBlock(p *genkit.Part, kind string) (anthropic.ContentBlockParamUnion, error) {
	contentType, data, err := p.InlineData()
	if err != nil {
		return anthropic.ContentBlockParamUnion{}, status.Errorf(genkit.ErrInvalidPart, "unable to parse %s part: %w", kind, err)
	}

	switch {
	case strings.HasPrefix(contentType, "image/"):
		return anthropic.NewImageBlockBase64(contentType, base64.StdEncoding.EncodeToString(data)), nil
	case contentType == "application/pdf":
		return anthropic.NewDocumentBlock(anthropic.Base64PDFSourceParam{Data: base64.StdEncoding.EncodeToString(data)}), nil
	case contentType == "text/plain":
		return anthropic.NewDocumentBlock(anthropic.PlainTextSourceParam{Data: string(data)}), nil
	default:
		return anthropic.ContentBlockParamUnion{}, status.Errorf(genkit.ErrUnsupportedByModel,
			"unsupported %s content type %q: Anthropic accepts image/*, application/pdf, and text/plain", kind, contentType)
	}
}

// NewModel creates a Claude model action without registering it. name is both
// the Genkit action name and the model ID requests are sent to: Anthropic
// resolves an alias like claude-opus-4-5 to its current dated release itself.
//
// opts is used as given, except that a nil ConfigSchema defaults to the
// reflected [anthropic.MessageNewParams] schema and an empty Label is derived
// from the provider and the name. The framework validates the request's config
// against that schema and deserializes it into [anthropic.MessageNewParams]
// before the model function runs.
func NewModel(client anthropic.Client, provider, name string, opts genkit.ModelOptions) *genkit.Model {
	if opts.ConfigSchema == nil {
		opts.ConfigSchema = defaultConfigSchema
	}
	if opts.Label == "" {
		opts.Label = providerLabel(displayName(provider), name)
	}

	return genkit.NewModel(action.NewName(provider, name), &opts, func(
		ctx context.Context,
		input *genkit.ModelRequest,
		config anthropic.MessageNewParams,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		return generate(ctx, client, provider, name, input, config, cb)
	})
}

// DisplayName is how a provider is spelled in a model's dev UI label. Plugins
// that curate their own labels join it with [providerLabel], so every Claude
// model names its provider the same way whichever plugin serves it.
func displayName(provider string) string {
	if provider == "vertexai" {
		return "Vertex AI"
	}
	return "Anthropic"
}

// reflectConfigSchema converts a config struct to a map[string]any.
func reflectConfigSchema(config any) map[string]any {
	r := jsonschema.Reflector{
		DoNotReference:             true, // Prevent $ref usage
		AllowAdditionalProperties:  false,
		ExpandedStruct:             true,
		RequiredFromJSONSchemaTags: true,
	}
	// The anthropic SDK uses a number of wrapper types for float, int, etc.
	// By default, jsonschema will treat these as objects, but we want to
	// treat them as their underlying primitive types.
	r.Mapper = func(r reflect.Type) *jsonschema.Schema {
		if r.Name() == "Opt[float64]" {
			return &jsonschema.Schema{
				Type: "number",
			}
		}
		if r.Name() == "Opt[int64]" {
			return &jsonschema.Schema{
				Type: "integer",
			}
		}
		if r.Name() == "Opt[string]" {
			return &jsonschema.Schema{
				Type: "string",
			}
		}
		if r.Name() == "Opt[bool]" {
			return &jsonschema.Schema{
				Type: "boolean",
			}
		}
		return nil
	}
	s := schemaAsMap(r.Reflect(config))
	stripParamObjArtifact(s)
	mncOverrides.Apply(s)
	return s
}

// schemaAsMap returns s as the JSON object it marshals to.
func schemaAsMap(s *jsonschema.Schema) map[string]any {
	b, err := json.Marshal(s)
	if err != nil {
		panic(fmt.Sprintf("marshaling a reflected schema: %v", err))
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		panic(fmt.Sprintf("unmarshaling a reflected schema: %v", err))
	}
	return m
}

// rejectManagedConfig reports a config field that a Genkit primitive owns.
//
// Each one is overwritten while the request is built, so accepting it would
// drop the caller's value on the floor: messages and the model unconditionally,
// the system prompt whenever the request carries system messages, and the
// output format whenever constrained generation is on. Failing with the option
// to use instead beats a request that silently ignores half of what it was
// given.
//
// These are hidden from the advertised schema (see mncOverrides), so this is
// what a caller setting one in code sees. They are hidden by being replaced
// with a permissive schema rather than deleted, so the value reaches here
// rather than failing validation as an unknown property.
//
// Classified ErrInvalidArgument: the request is the caller's to fix, so this
// reaches the dev UI and any HTTP transport as a 400 rather than a 500. Not
// ErrInvalidInput, which means a value failed the action's input schema; these
// pass the schema and are refused on what they mean.
func rejectManagedConfig(config *anthropic.MessageNewParams) error {
	switch {
	case len(config.Messages) > 0:
		return status.Errorf(status.ErrInvalidArgument, "messages must be set using Genkit feature: genkit.WithMessages() or genkit.WithPrompt()")
	case len(config.System) > 0:
		return status.Errorf(status.ErrInvalidArgument, "system prompt must be set using Genkit feature: genkit.WithSystem()")
	case config.Model != "":
		return status.Errorf(status.ErrInvalidArgument, "the model is chosen by the action; set it using Genkit feature: genkit.WithModel() or genkit.WithModelName()")
	case config.OutputConfig.Format.Schema != nil || config.OutputConfig.Format.Type != "":
		return status.Errorf(status.ErrInvalidArgument, "output format must be set using Genkit feature: genkit.WithOutputType() or genkit.WithOutputSchema(); the config-level output_config.effort field is unaffected")
	}
	for _, t := range config.Tools {
		if t.OfTool != nil {
			return status.Errorf(status.ErrInvalidArgument, "custom function tools must be set using Genkit feature: genkit.WithTools(); the config-level tools field is reserved for server-side tools (web search, code execution, etc.)")
		}
	}
	return nil
}

// generate defines how a generate request is done in Anthropic models.
// config is the request's config, already deserialized by the framework, and is
// the base the request is built on.
func generate(
	ctx context.Context,
	client anthropic.Client,
	provider string,
	model string,
	input *genkit.ModelRequest,
	config anthropic.MessageNewParams,
	cb func(context.Context, *genkit.ModelResponseChunk) error,
) (*genkit.ModelResponse, error) {
	req, err := toAnthropicRequest(provider, input, config)
	if err != nil {
		return nil, fmt.Errorf("unable to generate anthropic request: %w", err)
	}

	req.Model = anthropic.Model(model)

	if cb == nil && !mustStream(client, req) {
		msg, err := client.Messages.New(ctx, *req)
		if err != nil {
			return nil, wrapAPIError(err)
		}

		r, err := toGenkitResponse(msg, thinkingTokens(msg.Usage.JSON.ExtraFields["output_tokens_details"]))
		if err != nil {
			return nil, err
		}

		r.Request = input
		return r, nil
	}
	return generateStream(ctx, client, input, req, cb)
}

// mustStream reports whether the SDK would refuse req as a non-streaming
// request. The SDK estimates a request's duration from max_tokens, at an hour
// per 128,000 tokens, and refuses one it expects to run past ten minutes
// (about 21,333 tokens) or whose max_tokens exceeds the model's non-streaming
// cap, unless the client sets a request timeout. A large max_tokens is common
// with extended thinking, so such a request streams instead, and the caller
// still gets one response.
func mustStream(client anthropic.Client, req *anthropic.MessageNewParams) bool {
	_, err := anthropic.CalculateNonStreamingTimeout(int(req.MaxTokens), req.Model, client.Messages.Options)
	return err != nil
}

// generateStream sends req as a streaming request and accumulates the events
// into one response. cb receives each chunk as it arrives; nil streams only
// to build the response.
func generateStream(
	ctx context.Context,
	client anthropic.Client,
	input *genkit.ModelRequest,
	req *anthropic.MessageNewParams,
	cb func(context.Context, *genkit.ModelResponseChunk) error,
) (*genkit.ModelResponse, error) {
	stream := client.Messages.NewStreaming(ctx, *req)
	message := anthropic.Message{}
	var thinking int64
	for stream.Next() {
		event := stream.Current()
		err := message.Accumulate(event)
		if err != nil {
			return nil, err
		}

		switch event := event.AsAny().(type) {
		case anthropic.ContentBlockDeltaEvent:
			if cb == nil {
				continue
			}
			var content []*genkit.Part
			if event.Delta.Type == "thinking_delta" {
				content = append(content, genkit.NewReasoningPart(event.Delta.Thinking, event.Delta.Signature))
			} else {
				content = append(content, genkit.NewTextPart(event.Delta.Text))
			}
			err := cb(ctx, &genkit.ModelResponseChunk{
				Content: content,
			})
			if err != nil {
				return nil, err
			}
		case anthropic.ContentBlockStopEvent:
			if cb == nil || int(event.Index) >= len(message.Content) {
				continue
			}
			block := message.Content[event.Index]
			if p, ok := fromAnthropicToolBlock(block); ok {
				err := cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{p},
				})
				if err != nil {
					return nil, err
				}
			}
		case anthropic.MessageDeltaEvent:
			applyDeltaUsage(&message.Usage, event.Usage)
			thinking = max(thinking, thinkingTokens(event.Usage.JSON.ExtraFields["output_tokens_details"]))
		case anthropic.MessageStopEvent:
			r, err := toGenkitResponse(&message, thinking)
			if err != nil {
				return nil, err
			}
			r.Request = input
			return r, nil
		}
	}
	if err := stream.Err(); err != nil {
		return nil, wrapAPIError(err)
	}
	// The loop only returns from the message_stop case. Falling out of it
	// means the stream ended early without one, and the SDK reports no
	// error for a body that simply stops, so say so rather than returning
	// a nil response the caller would dereference.
	// Internal, not InvalidArgument: a body that stops early is usually a
	// truncated response rather than a bad request, so this stays in the
	// set the retry middleware reissues.
	return nil, status.Errorf(status.ErrInternal, "anthropic stream ended without a message_stop event")
}

func toAnthropicRole(role genkit.Role) (anthropic.MessageParamRole, error) {
	switch role {
	case genkit.RoleUser:
		return anthropic.MessageParamRoleUser, nil
	case genkit.RoleModel:
		return anthropic.MessageParamRoleAssistant, nil
	case genkit.RoleTool:
		return anthropic.MessageParamRoleAssistant, nil
	default:
		return "", status.Errorf(status.ErrInvalidArgument, "unknown role given: %q", role)
	}
}

// toAnthropicRequest folds an [genkit.ModelRequest] into the config the framework
// deserialized for the request, and returns the result to send to the API.
// config is taken by value: the request's own copy is what gets amended, never
// the caller's.
func toAnthropicRequest(provider string, i *genkit.ModelRequest, config anthropic.MessageNewParams) (*anthropic.MessageNewParams, error) {
	messages := make([]anthropic.MessageParam, 0)

	req := &config
	if err := rejectManagedConfig(req); err != nil {
		return nil, err
	}

	// max_tokens is required by the Anthropic API. Fall back to a conservative
	// default that every Claude model accepts, mirroring the JS plugin's
	// DEFAULT_MAX_OUTPUT_TOKENS, so a bare Generate call works without config.
	if req.MaxTokens == 0 {
		req.MaxTokens = DefaultMaxOutputTokens
	}

	// configure system prompt (if given)
	sysBlocks := []anthropic.TextBlockParam{}
	for _, message := range i.Messages {
		if message.Role == genkit.RoleSystem {
			// only text is supported for system messages
			sysBlocks = append(sysBlocks, anthropic.TextBlockParam{Text: message.Text()})
			continue
		}

		parts, err := toAnthropicPartsForProvider(message.Content, sameAnthropicProvider(message.Model, provider))
		if err != nil {
			return nil, err
		}
		// Anthropic rejects messages with an empty content array.
		if len(parts) == 0 {
			continue
		}

		if message.Role == genkit.RoleTool || hasClientToolResponse(message.Content) {
			// Client tool responses must be sent in a user message. Provider-executed
			// tool responses stay in the assistant message that produced them.
			// see: https://docs.anthropic.com/en/docs/build-with-claude/tool-use#handling-tool-use-and-tool-result-content-blocks
			messages = append(messages, anthropic.NewUserMessage(parts...))
			continue
		}

		role, err := toAnthropicRole(message.Role)
		if err != nil {
			return nil, err
		}
		messages = append(messages, anthropic.MessageParam{
			Role:    role,
			Content: parts,
		})
	}

	// The config cannot carry a system prompt (rejectManagedConfig refuses
	// one), so this only guards against sending an empty array.
	if len(sysBlocks) > 0 {
		req.System = sysBlocks
	}
	req.Messages = messages

	tools, err := toAnthropicTools(provider, i.Tools)
	if err != nil {
		return nil, err
	}
	// Append rather than assign: server-side tools (web search, code execution,
	// ...) can only be expressed through the config, and assigning here would
	// silently drop them.
	//
	// Clip first so the append always allocates. config is only a shallow copy,
	// so its slice header still points at the caller's backing array, and a
	// config hoisted into a package-level var or a ModelRef is shared by every
	// request made with it. Appending in place would write into that array's
	// spare capacity, which two concurrent requests then race over, and one
	// request's tools would surface in another's.
	req.Tools = append(slices.Clip(req.Tools), tools...)

	if toolChoice, ok := toAnthropicToolChoice(i.ToolChoice); ok {
		req.ToolChoice = toolChoice
	}

	if i.Output != nil && i.Output.Schema != nil && i.Output.Constrained {
		// Native structured output via OutputConfig, for every format that
		// asks for it: the API takes an array or an enum at the schema root
		// as well as an object. Set only the format so a config-provided
		// OutputConfig.Effort survives.
		req.OutputConfig.Format = anthropic.JSONOutputFormatParam{
			Schema: schema.Strict(i.Output.Schema),
			// Type is elided, defaults to "json_schema"
		}
	}

	return req, nil
}

// toAnthropicToolChoice translates [genkit.ToolChoice] to the Anthropic tool_choice
// union. The second return value reports whether a choice was set; when false
// the caller leaves any config-provided tool_choice untouched.
func toAnthropicToolChoice(choice genkit.ToolChoice) (anthropic.ToolChoiceUnionParam, bool) {
	switch choice {
	case genkit.ToolChoiceAuto:
		return anthropic.ToolChoiceUnionParam{OfAuto: &anthropic.ToolChoiceAutoParam{}}, true
	case genkit.ToolChoiceRequired:
		return anthropic.ToolChoiceUnionParam{OfAny: &anthropic.ToolChoiceAnyParam{}}, true
	case genkit.ToolChoiceNone:
		return anthropic.ToolChoiceUnionParam{OfNone: &anthropic.ToolChoiceNoneParam{}}, true
	default:
		return anthropic.ToolChoiceUnionParam{}, false
	}
}

// toAnthropicTools translates [genkit.ToolDefinition] to an anthropic.ToolParam type
func toAnthropicTools(provider string, tools []*genkit.ToolDefinition) ([]anthropic.ToolUnionParam, error) {
	if len(tools) == 0 {
		return nil, nil
	}
	resp := make([]anthropic.ToolUnionParam, 0, len(tools))
	regex := regexp.MustCompile(ToolNameRegex)

	for _, t := range tools {
		if t.Name == "" {
			return nil, status.Errorf(status.ErrInvalidArgument, "tool name is required")
		}
		if !regex.MatchString(t.Name) {
			return nil, status.Errorf(status.ErrInvalidArgument, "tool name %q must match regex: %s", t.Name, ToolNameRegex)
		}

		inputSchema := t.InputSchema
		if len(inputSchema) == 0 {
			inputSchema = map[string]any{"type": "object", "properties": map[string]any{}}
		}

		// Vertex AI's Anthropic endpoint does not support the strict field;
		// elsewhere, strict is the default unless the tool opts out.
		strictSupported := provider != "vertexai"
		strictRequested := true
		if v, ok := t.Metadata["strict"].(bool); ok {
			strictRequested = v
		}
		strict := strictSupported && strictRequested

		if strict {
			inputSchema = schema.Strict(inputSchema)
		}

		b, err := json.Marshal(inputSchema)
		if err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "unable to marshal input schema for tool %q: %w", t.Name, err)
		}
		var toolSchema anthropic.ToolInputSchemaParam
		if err := json.Unmarshal(b, &toolSchema); err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "unable to parse input schema for tool %q: %w", t.Name, err)
		}

		// ToolInputSchemaParam struct doesn't have AdditionalProperties field,
		// so we must add it to ExtraFields manually for the top-level schema.
		if strict {
			if toolSchema.ExtraFields == nil {
				toolSchema.ExtraFields = make(map[string]any)
			}
			if typ, ok := inputSchema["type"].(string); ok && typ == "object" {
				toolSchema.ExtraFields["additionalProperties"] = false
			}
		}

		tool := &anthropic.ToolParam{
			Name:        t.Name,
			Description: anthropic.String(t.Description),
			InputSchema: toolSchema,
		}
		// Only set strict when true. Sending strict: false still triggers
		// Anthropic's supported-keywords validator (which rejects e.g.
		// maxItems/minItems); omitting the field skips validation entirely.
		if strict {
			tool.Strict = anthropic.Bool(true)
		}
		resp = append(resp, anthropic.ToolUnionParam{OfTool: tool})
	}

	return resp, nil
}

// hasClientToolResponse reports whether parts contains a client-executed tool
// response (not a provider-executed server tool result).
func hasClientToolResponse(parts []*genkit.Part) bool {
	for _, p := range parts {
		if p != nil && p.IsToolResponse() && !p.ToolResponse.IsProviderExecuted() {
			return true
		}
	}
	return false
}

// toAnthropicParts translates [genkit.Part] to an anthropic.ContentBlockParamUnion type
func toAnthropicParts(parts []*genkit.Part) ([]anthropic.ContentBlockParamUnion, error) {
	return toAnthropicPartsForProvider(parts, true)
}

func toAnthropicPartsForProvider(parts []*genkit.Part, sameProvider bool) ([]anthropic.ContentBlockParamUnion, error) {
	blocks := []anthropic.ContentBlockParamUnion{}

	for _, p := range parts {
		if p == nil {
			continue
		}
		switch {
		case p.IsText():
			blocks = append(blocks, anthropic.NewTextBlock(p.Text))
		case p.IsMedia():
			block, err := toAnthropicMediaBlock(p, "media")
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, block)
		case p.IsData():
			block, err := toAnthropicMediaBlock(p, "data")
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, block)
		case p.ToolRequest.IsProviderExecuted() || p.ToolResponse.IsProviderExecuted():
			if !sameProvider {
				continue
			}
			if raw, ok := p.Metadata[anthropicBlockKey]; ok {
				b, err := json.Marshal(raw)
				if err != nil {
					return nil, status.Errorf(genkit.ErrInvalidPart, "encoding anthropic server tool block: %w", err)
				}
				var cu anthropic.ContentBlockUnion
				if err := json.Unmarshal(b, &cu); err != nil {
					return nil, status.Errorf(genkit.ErrInvalidPart, "decoding anthropic server tool block: %w", err)
				}
				blocks = append(blocks, cu.ToParam())
			}
		case p.IsToolRequest():
			toolReq := p.ToolRequest
			blocks = append(blocks, anthropic.NewToolUseBlock(toolReq.Ref, toolReq.Input, toolReq.Name))
		case p.IsToolResponse():
			block, err := toAnthropicToolResultBlock(p.ToolResponse, p.ToolResponse.IsError())
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, block)
		case p.IsReasoning():
			// Anthropic rejects unsigned or foreign-provider thinking blocks
			// with 400. Drop foreign or unsigned reasoning parts.
			if !sameProvider {
				continue
			}
			sig := partSignature(p)
			if sig == "" {
				continue
			}
			blocks = append(blocks, anthropic.NewThinkingBlock(sig, p.Reasoning))
		case p.IsCustom():
			if !sameProvider {
				continue
			}
			// Redacted thinking goes back exactly as it came, as the API
			// requires.
			data, ok := p.Custom[redactedThinkingKey].(string)
			if !ok {
				return nil, status.Errorf(genkit.ErrInvalidPart, "unknown custom part in the request: %v", p.Custom)
			}
			blocks = append(blocks, anthropic.NewRedactedThinkingBlock(data))
		default:
			return nil, status.Errorf(genkit.ErrInvalidPart, "unknown part type in the request")
		}
	}

	return blocks, nil
}

// toAnthropicToolResultBlock translates an [genkit.ToolResponse] to an Anthropic
// tool_result block. isError marks a response that answers the call with an
// error (see [genkit.ToolResponse.IsError]).
//
// Multipart tools return rich content parts alongside their structured output.
// Anthropic exposes a single content array per tool_result rather than separate
// fields, so the structured output is emitted as a leading text block and the
// content parts follow (see [toAnthropicToolResultContent]).
func toAnthropicToolResultBlock(toolResp *genkit.ToolResponse, isError bool) (anthropic.ContentBlockParamUnion, error) {
	if toolResp == nil {
		return anthropic.ContentBlockParamUnion{}, status.Errorf(genkit.ErrInvalidPart, "tool response part carries no tool response")
	}

	content := make([]anthropic.ToolResultBlockParamContentUnion, 0, len(toolResp.Content)+1)

	// Only send the structured output when the tool produced one. A multipart
	// tool may return content parts alone, and a literal "null" text block
	// would be noise to the model. Tool responses with neither output nor
	// content still send "null" so the block is never empty, which the API
	// rejects.
	if toolResp.Output != nil || len(toolResp.Content) == 0 {
		output, err := json.Marshal(toolResp.Output)
		if err != nil {
			return anthropic.ContentBlockParamUnion{}, status.Errorf(status.ErrInvalidArgument, "unable to marshal response of tool %q: %w", toolResp.Name, err)
		}
		content = append(content, anthropic.ToolResultBlockParamContentUnion{
			OfText: &anthropic.TextBlockParam{Text: string(output)},
		})
	}

	for _, p := range toolResp.Content {
		c, err := toAnthropicToolResultContent(p)
		if err != nil {
			return anthropic.ContentBlockParamUnion{}, err
		}
		content = append(content, c)
	}

	return anthropic.ContentBlockParamUnion{
		OfToolResult: &anthropic.ToolResultBlockParam{
			ToolUseID: toolResp.Ref,
			Content:   content,
			IsError:   anthropic.Bool(isError),
		},
	}, nil
}

// toAnthropicToolResultContent translates a part of a multipart tool response
// to a block accepted inside an Anthropic tool_result: text, image, or
// document. Parts a tool_result cannot carry (audio, video, other files,
// resources) become a short text note instead of failing the request, so the
// model still learns what the tool returned.
func toAnthropicToolResultContent(p *genkit.Part) (anthropic.ToolResultBlockParamContentUnion, error) {
	switch {
	case p == nil:
		return anthropic.ToolResultBlockParamContentUnion{}, status.Errorf(genkit.ErrInvalidPart, "nil part in tool response content")
	case p.IsText():
		return toolResultText(p.Text), nil
	case p.IsResource() && p.Resource != nil:
		return toolResultText("Resource: " + p.Resource.URI), nil
	case p.IsMedia() && p.Media != nil:
		return toolResultMediaPart(p.Media), nil
	case p.IsData():
		// A data part may hold a "data:" URL; any other payload goes as text.
		s := p.DataString()
		if strings.HasPrefix(s, "data:") {
			return toolResultMedia("", s), nil
		}
		return toolResultText(s), nil
	}
	// Any other kind goes as its JSON encoding, as in the JS plugin.
	b, err := json.Marshal(p)
	if err != nil {
		return anthropic.ToolResultBlockParamContentUnion{}, status.Errorf(genkit.ErrInvalidPart, "unable to encode tool response content part: %w", err)
	}
	return toolResultText(string(b)), nil
}

// toolResultMediaPart translates a [genkit.Media] to a tool_result block.
func toolResultMediaPart(m *genkit.Media) anthropic.ToolResultBlockParamContentUnion {
	if m.Data != nil {
		return toolResultInlineMedia(m.ContentType, m.Data)
	}
	return toolResultMedia(m.ContentType, m.URL)
}

func toolResultInlineMedia(contentType string, data []byte) anthropic.ToolResultBlockParamContentUnion {
	mediaType, _, _ := strings.Cut(contentType, ";")
	mediaType = strings.ToLower(strings.TrimSpace(mediaType))
	switch {
	case mediaType == "application/pdf":
		return anthropic.ToolResultBlockParamContentUnion{
			OfDocument: anthropic.NewDocumentBlock(anthropic.Base64PDFSourceParam{Data: base64.StdEncoding.EncodeToString(data)}).OfDocument,
		}
	case toolResultImageTypes[mediaType]:
		return anthropic.ToolResultBlockParamContentUnion{
			OfImage: anthropic.NewImageBlockBase64(mediaType, base64.StdEncoding.EncodeToString(data)).OfImage,
		}
	case strings.HasPrefix(mediaType, "text/"):
		return toolResultText(string(data))
	}
	return toolResultNote(contentType)
}

// toolResultMedia translates media at url, inline as a "data:" URL or remote,
// to a tool_result block. contentType, when set, takes precedence over the
// media type of a "data:" URL. A remote URL with no content type is sent as an
// image, the only kind Anthropic fetches by URL without one.
func toolResultMedia(contentType, url string) anthropic.ToolResultBlockParamContentUnion {
	inline := strings.HasPrefix(url, "data:")
	var data []byte
	if inline {
		urlType, d, err := genkit.ParseDataURL(url)
		if err != nil {
			return toolResultNote(contentType)
		}
		data = d
		if contentType == "" {
			contentType = urlType
		}
	}

	mediaType, _, _ := strings.Cut(contentType, ";")
	mediaType = strings.ToLower(strings.TrimSpace(mediaType))
	switch {
	case mediaType == "application/pdf" && inline:
		return anthropic.ToolResultBlockParamContentUnion{
			OfDocument: anthropic.NewDocumentBlock(anthropic.Base64PDFSourceParam{Data: base64.StdEncoding.EncodeToString(data)}).OfDocument,
		}
	case mediaType == "application/pdf":
		return anthropic.ToolResultBlockParamContentUnion{
			OfDocument: anthropic.NewDocumentBlock(anthropic.URLPDFSourceParam{URL: url}).OfDocument,
		}
	case toolResultImageTypes[mediaType] && inline:
		return anthropic.ToolResultBlockParamContentUnion{
			OfImage: anthropic.NewImageBlockBase64(mediaType, base64.StdEncoding.EncodeToString(data)).OfImage,
		}
	case toolResultImageTypes[mediaType], mediaType == "" && !inline:
		return anthropic.ToolResultBlockParamContentUnion{
			OfImage: anthropic.NewImageBlock(anthropic.URLImageSourceParam{URL: url}).OfImage,
		}
	case strings.HasPrefix(mediaType, "text/") && inline:
		return toolResultText(string(data))
	}
	return toolResultNote(contentType)
}

// toolResultImageTypes are the image media types Anthropic accepts.
var toolResultImageTypes = map[string]bool{
	"image/jpeg": true,
	"image/png":  true,
	"image/gif":  true,
	"image/webp": true,
}

// toolResultNote stands in for tool response content of contentType that a
// tool_result cannot carry. The wording matches the JS plugin.
func toolResultNote(contentType string) anthropic.ToolResultBlockParamContentUnion {
	if contentType == "" {
		contentType = "media"
	}
	return toolResultText("[" + contentType + " content omitted: not supported by the model]")
}

func toolResultText(text string) anthropic.ToolResultBlockParamContentUnion {
	return anthropic.ToolResultBlockParamContentUnion{OfText: &anthropic.TextBlockParam{Text: text}}
}

// redactedThinkingKey names the custom part that carries a redacted_thinking
// block: thinking the API encrypted for safety reasons, which a later turn
// must send back unchanged. It is a custom part rather than a reasoning part
// since it holds no readable thought. The JS plugin uses the same shape.
const redactedThinkingKey = "redactedThinking"

// toGenkitResponse translates an Anthropic Message, and the thinking token
// count reported beside it, to [genkit.ModelResponse].
func toGenkitResponse(m *anthropic.Message, thinking int64) (*genkit.ModelResponse, error) {
	r := genkit.ModelResponse{}

	switch m.StopReason {
	case anthropic.StopReasonMaxTokens:
		r.FinishReason = genkit.FinishReasonLength
	case anthropic.StopReasonStopSequence:
		r.FinishReason = genkit.FinishReasonStop
	case anthropic.StopReasonEndTurn:
		r.FinishReason = genkit.FinishReasonStop
	case anthropic.StopReasonToolUse:
		r.FinishReason = genkit.FinishReasonStop
	default:
		r.FinishReason = genkit.FinishReasonUnknown
	}

	msg := &genkit.Message{}
	msg.Role = genkit.RoleModel
	for _, part := range m.Content {
		var p *genkit.Part
		switch part.AsAny().(type) {
		case anthropic.ThinkingBlock:
			p = genkit.NewReasoningPart(part.Thinking, part.Signature)
		case anthropic.RedactedThinkingBlock:
			p = genkit.NewCustomPart(map[string]any{redactedThinkingKey: part.Data})
		case anthropic.TextBlock:
			p = genkit.NewTextPart(string(part.Text))
		default:
			if tp, ok := fromAnthropicToolBlock(part); ok {
				p = tp
			} else {
				return nil, status.Errorf(genkit.ErrInvalidPart, "unknown part: %#v", part)
			}
		}
		msg.Content = append(msg.Content, p)
	}

	r.Message = msg
	r.Raw = m.JSON
	r.Usage = toGenkitUsage(m.Usage, thinking)
	return &r, nil
}

// fromAnthropicToolBlock converts a client tool_use block or a provider-executed
// server tool block (server_tool_use, web_search_tool_result, code_execution_tool_result,
// etc.) into a Genkit Part.
func fromAnthropicToolBlock(block anthropic.ContentBlockUnion) (*genkit.Part, bool) {
	attachRaw := func(p *genkit.Part) *genkit.Part {
		if raw := block.RawJSON(); raw != "" {
			var m map[string]any
			if err := json.Unmarshal([]byte(raw), &m); err == nil && len(m) > 0 {
				p.Metadata = map[string]any{anthropicBlockKey: m}
			}
		}
		return p
	}
	switch b := block.AsAny().(type) {
	case anthropic.ToolUseBlock:
		return genkit.NewToolRequestPart(&genkit.ToolRequest{
			Ref:   b.ID,
			Input: b.Input,
			Name:  b.Name,
		}), true
	case anthropic.ServerToolUseBlock:
		p := genkit.NewToolRequestPart(&genkit.ToolRequest{
			Ref:              b.ID,
			Name:             string(b.Name),
			Input:            b.Input,
			ProviderExecuted: true,
		})
		return attachRaw(p), true
	case anthropic.WebSearchToolResultBlock,
		anthropic.WebFetchToolResultBlock,
		anthropic.CodeExecutionToolResultBlock,
		anthropic.BashCodeExecutionToolResultBlock,
		anthropic.TextEditorCodeExecutionToolResultBlock,
		anthropic.ToolSearchToolResultBlock:
		var rawMap map[string]any
		if raw := block.RawJSON(); raw != "" {
			_ = json.Unmarshal([]byte(raw), &rawMap)
		}
		var out any
		isErr := false
		if rawMap != nil {
			out = rawMap["content"]
			if cm, ok := out.(map[string]any); ok {
				if t, _ := cm["type"].(string); strings.HasSuffix(t, "_error") {
					isErr = true
				}
			}
		}
		p := genkit.NewToolResponsePart(&genkit.ToolResponse{
			Ref:              block.ToolUseID,
			Name:             strings.TrimSuffix(block.Type, "_tool_result"),
			Output:           out,
			Error:            isErr,
			ProviderExecuted: true,
		})
		return attachRaw(p), true
	default:
		return nil, false
	}
}

// toGenkitUsage maps a message's usage and its thinking token count onto
// [genkit.GenerationUsage]'s convention. Anthropic's input_tokens leaves out the
// tokens read from and written to the cache, so they are added back to make
// InputTokens the whole prompt. Its output_tokens includes thinking, so the
// thinking count is taken out of it. A response with no thinking count, as
// from an API that does not report one, leaves all of it in OutputTokens.
func toGenkitUsage(u anthropic.Usage, thinking int64) *genkit.GenerationUsage {
	if thinking > u.OutputTokens {
		thinking = 0
	}
	usage := &genkit.GenerationUsage{
		InputTokens:         int(u.InputTokens + u.CacheReadInputTokens + u.CacheCreationInputTokens),
		OutputTokens:        int(u.OutputTokens - thinking),
		ThoughtsTokens:      int(thinking),
		CachedContentTokens: int(u.CacheReadInputTokens),
		CacheWriteTokens:    int(u.CacheCreationInputTokens),
	}
	usage.TotalTokens = usage.InputTokens + usage.OutputTokens + usage.ThoughtsTokens

	// Cache writes are billed by how long the entry lives, and server tools
	// by the request, neither of which has a field of its own. The split by
	// lifetime is reported only while it adds up to CacheWriteTokens: a
	// stream whose server tools write more cache after message_start may not
	// say how the extra writes split, and a partial split would undercharge.
	split := u.CacheCreation
	if split.Ephemeral5mInputTokens+split.Ephemeral1hInputTokens != u.CacheCreationInputTokens {
		split = anthropic.CacheCreation{}
	}
	for _, c := range [...]struct {
		name  string
		count int64
	}{
		{"cacheWrite5mTokens", split.Ephemeral5mInputTokens},
		{"cacheWrite1hTokens", split.Ephemeral1hInputTokens},
		{"webSearchRequests", u.ServerToolUse.WebSearchRequests},
		{"webFetchRequests", u.ServerToolUse.WebFetchRequests},
	} {
		if c.count <= 0 {
			continue
		}
		if usage.Custom == nil {
			usage.Custom = make(map[string]float64)
		}
		usage.Custom[c.name] = float64(c.count)
	}
	return usage
}

// thinkingTokens reads output_tokens_details.thinking_tokens, which the SDK
// models only from v1.62.0, returning zero when the field is absent. Once the
// SDK is bumped, Usage.OutputTokensDetails replaces it.
func thinkingTokens(details respjson.Field) int64 {
	var d struct {
		ThinkingTokens int64 `json:"thinking_tokens"`
	}
	if raw := details.Raw(); raw != "" && raw != "null" {
		_ = json.Unmarshal([]byte(raw), &d)
	}
	return d.ThinkingTokens
}

// applyDeltaUsage folds a message_delta's usage into the usage that
// message_start reported. The delta's counts are cumulative, and server tools
// can raise the input counts after the start, but the SDK's accumulator keeps
// only output_tokens before v1.62.0. Cumulative counts never fall, so each
// keeps the larger of the two: a delta that leaves a count out, or a proxy
// that zeroes it, does not lower what the start reported.
func applyDeltaUsage(u *anthropic.Usage, d anthropic.MessageDeltaUsage) {
	u.InputTokens = max(u.InputTokens, d.InputTokens)
	u.CacheReadInputTokens = max(u.CacheReadInputTokens, d.CacheReadInputTokens)
	u.CacheCreationInputTokens = max(u.CacheCreationInputTokens, d.CacheCreationInputTokens)
	u.ServerToolUse.WebSearchRequests = max(u.ServerToolUse.WebSearchRequests, d.ServerToolUse.WebSearchRequests)
	u.ServerToolUse.WebFetchRequests = max(u.ServerToolUse.WebFetchRequests, d.ServerToolUse.WebFetchRequests)
	// The split of cache writes by lifetime, which the SDK does not model on
	// the delta.
	if raw := d.JSON.ExtraFields["cache_creation"].Raw(); raw != "" && raw != "null" {
		var c anthropic.CacheCreation
		if json.Unmarshal([]byte(raw), &c) == nil {
			u.CacheCreation.Ephemeral5mInputTokens = max(u.CacheCreation.Ephemeral5mInputTokens, c.Ephemeral5mInputTokens)
			u.CacheCreation.Ephemeral1hInputTokens = max(u.CacheCreation.Ephemeral1hInputTokens, c.Ephemeral1hInputTokens)
		}
	}
}
