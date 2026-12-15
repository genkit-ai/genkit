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
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"genkit.dev/genkit/v2/schema"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/packages/param"
	"github.com/openai/openai-go/shared"
)

// ModelGenerator handles OpenAI generation requests
type ModelGenerator struct {
	client    *openai.Client
	modelName string
	request   *openai.ChatCompletionNewParams
	messages  []openai.ChatCompletionMessageParamUnion
	// input is the Genkit messages the request is built from.
	input []*genkit.Message
	tools []openai.ChatCompletionToolParam
	// outputFormats is what the model declares it serves natively on the
	// wire; empty declares nothing and keeps every format eligible.
	outputFormats []string
	// separateReasoning is [OpenAICompatible.SeparateReasoningTokens].
	separateReasoning bool
	// constrained is the model's constrained output claim. A model that
	// claims it only without tools gets no JSON mode on a request with
	// tools, as it gets no schema.
	constrained genkit.ConstrainedSupport
	// mediaTypes is [OpenAICompatible.MediaTypes].
	mediaTypes []string
	// media reports whether the model reads media, which decides whether
	// media a tool returns is sent to it or described in a note.
	media bool
	// omitStreamOptions is [OpenAICompatible.OmitStreamOptions].
	omitStreamOptions bool
	// reasoningSource is the provider name when the provider reads reasoning
	// as thinking chunks ([OpenAICompatible.SendReasoningAsThinkingChunks]),
	// and empty otherwise. Reasoning parts the provider answers with are
	// tagged with it, and only parts so tagged are sent back.
	reasoningSource string
	// classify is the provider's [OpenAICompatible.ClassifyError].
	classify func(*openai.Error) status.Name
	// objectSchemaRoot is the provider's OpenAICompatible.objectSchemaRoot.
	objectSchemaRoot bool
	// unwrapRoot records that the request's schema went out wrapped, so the
	// reply's text is unwrapped before the framework parses it.
	unwrapRoot bool
	// Store any errors that occur during building
	err error
}

// GetRequest returns the request built so far, for tests and for plugins
// that need to inspect what will be sent.
func (g *ModelGenerator) GetRequest() *openai.ChatCompletionNewParams {
	return g.request
}

// NewModelGenerator creates a new ModelGenerator instance
func NewModelGenerator(client *openai.Client, modelName string) *ModelGenerator {
	return &ModelGenerator{
		client:    client,
		modelName: modelName,
		request: &openai.ChatCompletionNewParams{
			Model: (modelName),
		},
		media: true,
	}
}

// withSeparateReasoning sets whether the provider counts reasoning tokens
// apart from completion_tokens; see [OpenAICompatible.SeparateReasoningTokens].
func (g *ModelGenerator) withSeparateReasoning(separate bool) *ModelGenerator {
	g.separateReasoning = separate
	return g
}

// withObjectSchemaRoot records that the provider takes only an object at the
// schema root; see [hooks.SetObjectSchemaRoot].
func (g *ModelGenerator) withObjectSchemaRoot(objectOnly bool) *ModelGenerator {
	g.objectSchemaRoot = objectOnly
	return g
}

// withMediaTypes limits the media a user message may carry; see
// [OpenAICompatible.MediaTypes]. It must come before [ModelGenerator.WithMessages].
func (g *ModelGenerator) withMediaTypes(types []string) *ModelGenerator {
	g.mediaTypes = types
	return g
}

// withMedia sets whether the model reads media; see [genkit.ModelSupports.Media].
// A model that does not gets a note in place of each media part a tool
// returns. It must come before [ModelGenerator.WithMessages].
func (g *ModelGenerator) withMedia(media bool) *ModelGenerator {
	g.media = media
	return g
}

// withOmitStreamOptions sets whether a streaming request leaves out
// stream_options; see [OpenAICompatible.OmitStreamOptions].
func (g *ModelGenerator) withOmitStreamOptions(omit bool) *ModelGenerator {
	g.omitStreamOptions = omit
	return g
}

// withReasoningAsThinkingChunks makes a model turn's reasoning go back as
// thinking chunks, keeping only the reasoning source answered with; see
// [OpenAICompatible.SendReasoningAsThinkingChunks]. An empty source leaves the
// setting off. It must come before [ModelGenerator.WithMessages].
func (g *ModelGenerator) withReasoningAsThinkingChunks(source string) *ModelGenerator {
	g.reasoningSource = source
	return g
}

// reasoningSourceKey is the reasoning part metadata key naming the provider
// whose reply the reasoning came from, for a provider that reads reasoning
// as thinking chunks. The Python and JS plugins use the same key and value,
// so a history persisted by one replays the same way in another.
const reasoningSourceKey = "reasoningSource"

// tagReasoning marks every reasoning part of resp as source's.
func tagReasoning(resp *genkit.ModelResponse, source string) {
	if resp == nil || resp.Message == nil {
		return
	}
	for _, part := range resp.Message.Content {
		if part == nil || !part.IsReasoning() {
			continue
		}
		if part.Metadata == nil {
			part.Metadata = map[string]any{}
		}
		part.Metadata[reasoningSourceKey] = source
	}
}

// WithMessages adds messages to the request
func (g *ModelGenerator) WithMessages(messages []*genkit.Message) *ModelGenerator {
	// Return early if we already have an error
	if g.err != nil {
		return g
	}
	g.input = messages

	if messages == nil {
		return g
	}

	oaiMessages := make([]openai.ChatCompletionMessageParamUnion, 0, len(messages))
	// toolMedia is the media of the tool responses since the last message
	// that was not a tool message. It goes into one user message after the
	// run of tool messages: tool messages carry only text, and the messages
	// answering parallel calls must follow the assistant message that made
	// them with nothing in between.
	var toolMedia []openai.ChatCompletionContentPartUnionParam
	flushToolMedia := func() {
		if len(toolMedia) == 0 {
			return
		}
		oaiMessages = append(oaiMessages, openai.ChatCompletionMessageParamUnion{
			OfUser: &openai.ChatCompletionUserMessageParam{
				Content: openai.ChatCompletionUserMessageParamContentUnion{OfArrayOfContentParts: toolMedia},
			},
		})
		toolMedia = nil
	}
	for _, msg := range messages {
		if msg == nil {
			continue
		}
		if msg.Role != genkit.RoleTool {
			flushToolMedia()
		}
		content := concatenateTextContent(msg.Content)
		switch msg.Role {
		case genkit.RoleSystem:
			oaiMessages = append(oaiMessages, openai.SystemMessage(content))
		case genkit.RoleModel:
			am := openai.ChatCompletionAssistantMessageParam{}
			am.Content.OfString = param.NewOpt(content)
			switch {
			case !slices.ContainsFunc(msg.Content, (*genkit.Part).IsReasoning):
			case g.reasoningSource != "":
				// The content array replaces the string content: the SDK
				// marshals an extra field over the struct field it collides
				// with. Each reasoning part goes back as its own thinking
				// chunk, so a signature stays with the block it signs. Only
				// the provider's own reasoning goes back: another model's
				// chain of thought, and the signature it carries, mean
				// nothing to it. An empty chain of thought with no
				// signature has nothing to send back.
				if blocks := thinkingBlocks(msg.Content, g.reasoningSource); len(blocks) > 0 {
					am.SetExtraFields(map[string]any{
						"content": thinkingContent(blocks, content),
					})
				}
			default:
				// A reasoning part goes back even when its text is empty.
				// DeepSeek rejects a thinking-mode tool call it cannot match
				// to one of its own replies, as when the caller rewrote the
				// call IDs, unless the turn carries reasoning_content, and a
				// turn with no chain of thought carries it empty.
				am.SetExtraFields(map[string]any{
					"reasoning_content": concatenateReasoningContent(msg.Content),
				})
			}
			toolCalls, err := convertToolCalls(msg.Content)
			if err != nil {
				g.err = err
				return g
			}
			if len(toolCalls) > 0 {
				am.ToolCalls = (toolCalls)
			}
			oaiMessages = append(oaiMessages, openai.ChatCompletionMessageParamUnion{
				OfAssistant: &am,
			})
		case genkit.RoleTool:
			for _, p := range msg.Content {
				if p == nil || !p.IsToolResponse() {
					continue
				}
				// Use the captured tool call ID (Ref) if available, otherwise fall back to tool name
				toolCallID := p.ToolResponse.Ref
				if toolCallID == "" {
					toolCallID = p.ToolResponse.Name
				}

				text, media, err := g.toolResponseContent(p.ToolResponse)
				if err != nil {
					g.err = err
					return g
				}
				if len(media) > 0 {
					toolMedia = append(toolMedia, openai.TextContentPart(fmt.Sprintf("Media returned by tool %q:", p.ToolResponse.Name)))
					toolMedia = append(toolMedia, media...)
				}
				oaiMessages = append(oaiMessages, openai.ToolMessage(text, toolCallID))
			}
		case genkit.RoleUser:
			parts := []openai.ChatCompletionContentPartUnionParam{}
			for _, p := range msg.Content {
				if p == nil {
					continue
				}
				if p.IsText() {
					parts = append(parts, openai.TextContentPart(p.Text))
				}
				if p.IsMedia() {
					part, err := g.mediaContentPart(p)
					if err != nil {
						g.err = err
						return g
					}
					parts = append(parts, part)
					continue
				}
			}
			if len(parts) > 0 {
				oaiMessages = append(oaiMessages, openai.ChatCompletionMessageParamUnion{
					OfUser: &openai.ChatCompletionUserMessageParam{
						Content: openai.ChatCompletionUserMessageParamContentUnion{OfArrayOfContentParts: parts},
					},
				})
			}
		default:
			// ignore parts from not supported roles
			continue
		}

	}
	flushToolMedia()
	g.messages = oaiMessages
	return g
}

// toolResponseContent converts a tool response to the text of its tool
// message and the media to send after it in a user message. A tool message
// carries only text, so the output is followed by the text of each content
// part, and media that cannot be sent is described in a note. A response
// whose output is nil but whose content says something sends no output,
// rather than a "null" ahead of what the tool returned.
func (g *ModelGenerator) toolResponseContent(resp *genkit.ToolResponse) (string, []openai.ChatCompletionContentPartUnionParam, error) {
	var text []string
	var media []openai.ChatCompletionContentPartUnionParam
	for _, p := range resp.Content {
		if p == nil {
			continue
		}
		s, part, err := g.toolContentPart(p)
		if err != nil {
			return "", nil, err
		}
		if part != nil {
			media = append(media, *part)
		} else {
			text = append(text, s)
		}
	}
	if len(media) > 0 {
		text = append(text, fmt.Sprintf("[%d media part(s) follow in the next message]", len(media)))
	}
	if resp.Output != nil || len(text) == 0 {
		output, err := toolOutputText(resp.Output)
		if err != nil {
			return "", nil, err
		}
		text = slices.Insert(text, 0, output)
	}
	return strings.Join(text, "\n\n"), media, nil
}

// toolContentPart converts one content part of a tool response to either
// text for the tool message or a content part for the user message after it.
// Images, inline PDFs, and inline WAV and MP3 audio are sent as media when the
// model reads media of their type; inline text media is sent as its text. Any
// other media is described in a note, since a tool, not the caller, chose to
// return it, and failing the request over it would leave the model with no
// result at all.
func (g *ModelGenerator) toolContentPart(p *genkit.Part) (string, *openai.ChatCompletionContentPartUnionParam, error) {
	switch {
	case p.IsText():
		return p.Text, nil, nil
	case p.IsResource() && p.Resource != nil:
		return "Resource: " + p.Resource.URI, nil, nil
	case p.IsData():
		return p.DataString(), nil, nil
	case !p.IsMedia():
		b, err := json.Marshal(p)
		if err != nil {
			return "", nil, status.Errorf(status.ErrInvalidArgument, "tool response content: %w", err)
		}
		return string(b), nil, nil
	}
	contentType := mediaContentType(p)
	inline := strings.HasPrefix(p.Text, "data:")
	note := fmt.Sprintf("[%s content omitted: not supported by the model]", cmp.Or(contentType, "media"))
	if strings.HasPrefix(contentType, "text/") && inline {
		if _, data, err := p.InlineData(); err == nil {
			return string(data), nil, nil
		}
		return note, nil, nil
	}
	if !g.media || (contentType != "" && !mediaTypeAccepted(g.mediaTypes, contentType)) {
		return note, nil, nil
	}
	switch {
	case contentType == "" || strings.HasPrefix(contentType, "image/"):
	case inline && contentType == "application/pdf":
	case inline && strings.HasPrefix(contentType, "audio/") && slices.Contains([]string{"wav", "mp3"}, audioFormat(contentType)):
	default:
		return note, nil, nil
	}
	part, err := g.mediaContentPart(p)
	if err != nil {
		return note, nil, nil
	}
	return "", &part, nil
}

// mediaContentPart converts a user message's media part to the content part
// its type calls for: image_url for images and for media of no known type,
// input_audio for audio, and file for every other type. Audio and files are
// sent inline, so they must come as data URIs: the plugin does not fetch URLs.
func (g *ModelGenerator) mediaContentPart(p *genkit.Part) (openai.ChatCompletionContentPartUnionParam, error) {
	var none openai.ChatCompletionContentPartUnionParam
	contentType := mediaContentType(p)
	if contentType != "" && !mediaTypeAccepted(g.mediaTypes, contentType) {
		return none, status.Errorf(status.ErrInvalidArgument,
			"model %q does not accept %s media; it accepts %s", g.modelName, contentType, strings.Join(g.mediaTypes, ", "))
	}
	switch {
	case contentType == "" || strings.HasPrefix(contentType, "image/"):
		return openai.ImageContentPart(openai.ChatCompletionContentPartImageImageURLParam{URL: p.Text}), nil
	case strings.HasPrefix(contentType, "video/"):
		return none, status.Errorf(status.ErrInvalidArgument,
			"%s media is not supported: chat completions have no standard content part for video", contentType)
	}
	if !strings.HasPrefix(p.Text, "data:") {
		return none, status.Errorf(status.ErrInvalidArgument,
			"%s media must be a data URI: chat completions take audio and files inline, and the plugin does not fetch URLs", contentType)
	}
	_, data, err := p.InlineData()
	if err != nil {
		return none, status.Errorf(status.ErrInvalidArgument, "%s media: %w", contentType, err)
	}
	encoded := base64.StdEncoding.EncodeToString(data)
	if strings.HasPrefix(contentType, "audio/") {
		return openai.InputAudioContentPart(openai.ChatCompletionContentPartInputAudioInputAudioParam{
			Data:   encoded,
			Format: audioFormat(contentType),
		}), nil
	}
	return openai.FileContentPart(openai.ChatCompletionContentPartFileFileParam{
		FileData: param.NewOpt("data:" + contentType + ";base64," + encoded),
		Filename: param.NewOpt(fileName(contentType)),
	}), nil
}

// mediaContentType returns the part's media type, lowercased and without
// parameters: the declared content type, or else the one its data URI names.
func mediaContentType(p *genkit.Part) string {
	contentType := p.ContentType
	if contentType == "" {
		if rest, ok := strings.CutPrefix(p.Text, "data:"); ok {
			contentType, _, _ = strings.Cut(rest, ",")
		}
	}
	contentType, _, _ = strings.Cut(contentType, ";")
	return strings.ToLower(strings.TrimSpace(contentType))
}

// mediaTypeAccepted reports whether contentType matches one of patterns, each
// an exact media type or a "type/*" wildcard. No patterns accept every type.
func mediaTypeAccepted(patterns []string, contentType string) bool {
	if len(patterns) == 0 {
		return true
	}
	for _, pattern := range patterns {
		pattern = strings.ToLower(pattern)
		if prefix, ok := strings.CutSuffix(pattern, "*"); ok {
			if strings.HasPrefix(contentType, prefix) {
				return true
			}
		} else if pattern == contentType {
			return true
		}
	}
	return false
}

// audioFormat names the input_audio format of an audio media type: "wav" and
// "mp3" for their common aliases, else the subtype without an "x-" prefix,
// which providers that take more formats than OpenAI read as is.
func audioFormat(contentType string) string {
	subtype := strings.TrimPrefix(strings.TrimPrefix(contentType, "audio/"), "x-")
	switch subtype {
	case "wav", "wave", "vnd.wave":
		return "wav"
	case "mpeg", "mp3", "mpeg3":
		return "mp3"
	}
	return subtype
}

// fileName names an inline file after its media type, since some providers
// read the extension to pick a parser.
func fileName(contentType string) string {
	switch contentType {
	case "application/pdf":
		return "file.pdf"
	case "text/plain":
		return "file.txt"
	case "text/csv":
		return "file.csv"
	case "application/msword":
		return "file.doc"
	case "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
		return "file.docx"
	case "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
		return "file.xlsx"
	case "application/vnd.openxmlformats-officedocument.presentationml.presentation":
		return "file.pptx"
	case "application/json":
		return "file.json"
	case "text/markdown":
		return "file.md"
	case "text/html":
		return "file.html"
	}
	return "file"
}

// WithParams uses params as the base the request is built on, carrying the
// request's config onto the wire. A model the params carry wins over the
// generator's: that is how a config pins the exact version the request is
// served by, matching the JS plugin's version handling. The generator's model
// fills in otherwise.
//
// The fields Genkit manages are cleared out of params and refilled from the
// Genkit request by the other builders (see [clearManagedFields]). Clearing
// them is what keeps a config from smuggling in a tool: the builders only
// assign when the Genkit request carries something, so a tool set here and
// nowhere else would otherwise survive onto the wire and the model could
// answer with a call the framework has no handler for.
func (g *ModelGenerator) WithParams(params openai.ChatCompletionNewParams) *ModelGenerator {
	if g.err != nil {
		return g
	}

	if params.Model == "" {
		params.Model = g.request.Model
	}
	clearManagedFields(&params)
	g.request = &params
	return g
}

// clearManagedFields zeroes the request fields Genkit owns, so that whatever
// the caller's config carried in them cannot reach the provider. Messages,
// tools, and the tool choice are rebuilt from the Genkit request; functions
// and function_call are the same surface under the names OpenAI used before
// tools, and have no Genkit counterpart to rebuild them from. The params'
// extra fields are swept for the same names, since the SDK marshals an extra
// field over the struct field it collides with, which would resurrect what
// the zeroing removed.
func clearManagedFields(params *openai.ChatCompletionNewParams) {
	params.Messages = nil
	params.Tools = nil
	params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{}
	params.Functions = nil
	params.FunctionCall = openai.ChatCompletionNewParamsFunctionCallUnion{}
	if extras := params.ExtraFields(); len(extras) > 0 {
		kept := maps.Clone(extras)
		for _, field := range managedRequestFields {
			delete(kept, field)
		}
		if len(kept) != len(extras) {
			params.SetExtraFields(kept)
		}
	}
}

// WithOutputFormats declares the output formats the model serves natively on
// the wire. When the declaration leaves "json" out, a schema-less JSON
// request sends no response_format and rides on the injected format
// instructions instead. A constrained "array" or "enum" request sends its
// schema as a json_schema response_format only when the declaration lists
// that format, since some endpoints (OpenAI's among them) accept only an
// object at the schema root. Nil declares nothing and keeps the json format
// eligible.
func (g *ModelGenerator) WithOutputFormats(formats []string) *ModelGenerator {
	if g.err != nil {
		return g
	}
	g.outputFormats = formats
	return g
}

// WithToolChoice adds Genkit's tool choice setting to the OpenAI-compatible
// request.
func (g *ModelGenerator) WithToolChoice(toolChoice genkit.ToolChoice) *ModelGenerator {
	if g.err != nil || toolChoice == "" {
		return g
	}

	switch toolChoice {
	case genkit.ToolChoiceAuto, genkit.ToolChoiceNone, genkit.ToolChoiceRequired:
		g.request.ToolChoice.OfAuto = param.NewOpt(string(toolChoice))
	default:
		g.err = status.Errorf(status.ErrInvalidArgument, "unsupported tool choice: %q", toolChoice)
	}

	return g
}

// effectiveToolChoice is the tool_choice to send. Without tools there is
// nothing to choose from, so none is sent; some servers reject a
// tool_choice without tools. Once a tool response follows the last model
// message, "required" becomes "auto": forcing another call on every turn
// would loop until the turn limit instead of letting the model answer with
// the tool's result. Middleware may add a user message after the tool
// response (the filesystem middleware queues file contents that way), so
// the check looks back to the last model message rather than at the last
// message only.
func effectiveToolChoice(choice openai.ChatCompletionToolChoiceOptionUnionParam, hasTools bool, messages []*genkit.Message) openai.ChatCompletionToolChoiceOptionUnionParam {
	if !hasTools {
		return openai.ChatCompletionToolChoiceOptionUnionParam{}
	}
	if choice.OfAuto.Valid() && choice.OfAuto.Value == string(genkit.ToolChoiceRequired) && answeredToolCall(messages) {
		choice.OfAuto = param.NewOpt(string(genkit.ToolChoiceAuto))
	}
	return choice
}

// answeredToolCall reports whether a tool response follows the last model
// message in messages. Nil messages are skipped, as the request builder
// skips them.
func answeredToolCall(messages []*genkit.Message) bool {
	for i := len(messages) - 1; i >= 0; i-- {
		msg := messages[i]
		if msg == nil {
			continue
		}
		if msg.Role == genkit.RoleModel {
			return false
		}
		for _, part := range msg.Content {
			if part != nil && part.IsToolResponse() {
				return true
			}
		}
	}
	return false
}

// WithTools adds tools to the request
func (g *ModelGenerator) WithTools(tools []*genkit.ToolDefinition) *ModelGenerator {
	if g.err != nil {
		return g
	}

	if tools == nil {
		return g
	}

	toolParams := make([]openai.ChatCompletionToolParam, 0, len(tools))
	for _, tool := range tools {
		if tool == nil || tool.Name == "" {
			continue
		}

		// Strict mode is opt-in. When enabled, recursively set
		// additionalProperties: false on every object subschema; the caller
		// is responsible for OpenAI's other strict requirements (e.g. every
		// property must be listed in "required").
		strict := false
		if v, ok := tool.Metadata["strict"].(bool); ok {
			strict = v
		}
		var params openai.FunctionParameters
		if strict {
			params = openai.FunctionParameters(schema.Strict(tool.InputSchema))
		} else {
			params = openai.FunctionParameters(tool.InputSchema)
		}

		toolParams = append(toolParams, openai.ChatCompletionToolParam{
			Function: (shared.FunctionDefinitionParam{
				Name:        tool.Name,
				Description: openai.String(tool.Description),
				Parameters:  params,
				Strict:      openai.Bool(strict),
			}),
		})
	}

	// Set the tools in the request
	// If no tools are provided, set it to nil
	// This is important to avoid sending an empty array in the request
	// which is not supported by some vendor APIs
	if len(toolParams) > 0 {
		g.tools = toolParams
	}

	return g
}

// Generate executes the generation request
func (g *ModelGenerator) Generate(ctx context.Context, req *genkit.ModelRequest, handleChunk func(context.Context, *genkit.ModelResponseChunk) error) (*genkit.ModelResponse, error) {
	// Check for any errors that occurred during building
	if g.err != nil {
		return nil, g.err
	}

	if len(g.messages) == 0 {
		return nil, status.Errorf(status.ErrInvalidArgument, "no messages provided")
	}
	g.request.Messages = g.messages

	if len(g.tools) > 0 {
		g.request.Tools = g.tools
	}
	// The choice follows the messages the request is built from, which a
	// caller of this exported builder may pass apart from req.
	g.request.ToolChoice = effectiveToolChoice(g.request.ToolChoice, len(g.tools) > 0, g.input)

	if req.Output != nil {
		g.applyResponseFormat(req.Output)
	}

	var resp *genkit.ModelResponse
	var err error
	if handleChunk != nil {
		resp, err = g.generateStream(ctx, req, handleChunk)
	} else {
		resp, err = g.generateComplete(ctx, req)
	}
	if err == nil && g.reasoningSource != "" {
		tagReasoning(resp, g.reasoningSource)
	}
	return resp, err
}

// applyResponseFormat sets the request's response format from the output
// configuration. A model that declares its native output formats and leaves
// "json" out has no schema-less JSON mode on the wire (Anthropic's compatible
// endpoint rejects the json_object type), so such a request sends no
// response_format and the format instructions the framework injects carry it
// instead, as does a request with tools to a model that constrains output
// only without them. A constrained array or enum request sends its schema
// only to a model that declares the format.
func (g *ModelGenerator) applyResponseFormat(output *genkit.ModelOutputConfig) {
	format := getResponseFormat(output)
	if format.OfJSONObject != nil && len(g.outputFormats) > 0 && !slices.Contains(g.outputFormats, "json") {
		format = openai.ChatCompletionNewParamsResponseFormatUnion{}
	}
	// The framework drops the schema of a model that constrains output only
	// without tools when the request has tools, since such a model answers
	// in JSON at once and never calls them. JSON mode does the same, so it
	// goes too, and the injected format instructions carry the format.
	if format.OfJSONObject != nil && len(g.tools) > 0 && g.constrained == genkit.ConstrainedSupportNoTools {
		format = openai.ChatCompletionNewParamsResponseFormatUnion{}
	}
	if output != nil && output.Constrained && output.Schema != nil && slices.Contains(g.outputFormats, output.Format) {
		switch output.Format {
		case genkit.OutputFormatArray, genkit.OutputFormatEnum:
			format = jsonSchemaFormat(output.Schema)
		}
	}
	if g.objectSchemaRoot && format.OfJSONSchema != nil && output.Format == genkit.OutputFormatJSON && !hasObjectRoot(output.Schema) {
		format = jsonSchemaFormat(wrapSchemaRoot(output.Schema))
		g.unwrapRoot = true
	}
	g.request.ResponseFormat = format
}

// unwrapMessage replaces a wrapped reply's text with the wrapped value. Text
// that accompanies tool calls is a preamble, not the output, and is left
// alone. cutOff is as for [unwrapText].
func unwrapMessage(m *genkit.Message, cutOff bool) {
	if m == nil || slices.ContainsFunc(m.Content, (*genkit.Part).IsToolRequest) {
		return
	}
	for _, p := range m.Content {
		if p.IsText() {
			p.Text = unwrapText(p.Text, cutOff)
		}
	}
}

// jsonSchemaFormat is a strict json_schema response format for schema.
func jsonSchemaFormat(schema map[string]any) openai.ChatCompletionNewParamsResponseFormatUnion {
	return openai.ChatCompletionNewParamsResponseFormatUnion{
		OfJSONSchema: &shared.ResponseFormatJSONSchemaParam{
			JSONSchema: shared.ResponseFormatJSONSchemaJSONSchemaParam{
				Name:   "output",
				Schema: schema,
				Strict: openai.Bool(true),
			},
		},
	}
}

// getResponseFormat determines the appropriate response format based on the output configuration
func getResponseFormat(output *genkit.ModelOutputConfig) openai.ChatCompletionNewParamsResponseFormatUnion {
	var format openai.ChatCompletionNewParamsResponseFormatUnion

	if output == nil {
		return format
	}

	switch output.Format {
	case genkit.OutputFormatJSON:
		if output.Schema != nil {
			format = jsonSchemaFormat(output.Schema)
		} else {
			jsonObjectParam := shared.NewResponseFormatJSONObjectParam()
			format.OfJSONObject = &jsonObjectParam
		}
	}
	// The text format sends nothing: an explicit response_format of type
	// text only restates the default, and some compatible endpoints
	// (Anthropic's among them) reject the parameter outright.

	return format
}

// concatenateTextContent joins a message's text parts, matching [genkit.Message.Text].
// A data part is skipped rather than concatenated: it carries a blob, so writing
// it here would put base64 in the outbound message content.
func concatenateTextContent(parts []*genkit.Part) string {
	var content strings.Builder
	for _, part := range parts {
		if part == nil {
			continue
		}
		// Data parts are deliberately excluded: their payload lives on Data (not
		// Text), so they contribute no text (e.g. A2UI envelope JSON must not
		// leak into aggregated message text).
		if part.IsText() {
			content.WriteString(part.Text)
		}
	}
	return content.String()
}

// thinkingBlocks returns one block per reasoning part among parts that
// source answered with, in order, each with the signature its own part
// carries. A part with neither text nor a signature is left out, as is one
// without source's tag, such as another model's or one from history saved
// before parts were tagged.
func thinkingBlocks(parts []*genkit.Part, source string) []thinkingBlock {
	var blocks []thinkingBlock
	for _, part := range parts {
		if part == nil || !part.IsReasoning() {
			continue
		}
		if tag, _ := part.Metadata[reasoningSourceKey].(string); tag != source {
			continue
		}
		b := thinkingBlock{text: part.Text, signature: string(metadataSignature(part.Metadata))}
		if b.text != "" || b.signature != "" {
			blocks = append(blocks, b)
		}
	}
	return blocks
}

// metadataSignature extracts a reasoning signature from part metadata: the
// []byte [genkit.NewReasoningPart] stores, or the base64 string it becomes after
// a JSON round trip, such as persisted session history.
func metadataSignature(metadata map[string]any) []byte {
	switch sig := metadata["signature"].(type) {
	case []byte:
		return sig
	case string:
		decoded, err := base64.StdEncoding.DecodeString(sig)
		if err != nil {
			return nil
		}
		return decoded
	}
	return nil
}

func concatenateReasoningContent(parts []*genkit.Part) string {
	var reasoning strings.Builder
	for _, part := range parts {
		if part == nil {
			continue
		}
		if part.IsReasoning() {
			reasoning.WriteString(part.Text)
		}
	}
	return reasoning.String()
}

// generateStream generates a streaming model response
func (g *ModelGenerator) generateStream(ctx context.Context, req *genkit.ModelRequest, handleChunk func(context.Context, *genkit.ModelResponseChunk) error) (*genkit.ModelResponse, error) {
	// A streamed request carries no token usage at all unless it asks for it,
	// so it is requested here rather than left to each plugin: a response
	// without usage would otherwise report zero tokens for every stream.
	// A provider that rejects the field reports usage unasked instead.
	if !g.omitStreamOptions {
		g.request.StreamOptions.IncludeUsage = openai.Bool(true)
	}

	stream := g.client.Chat.Completions.NewStreaming(withStreamingRequest(ctx), *g.request)
	defer func() {
		_ = stream.Close()
	}()

	// Use openai-go's accumulator to collect the complete response
	acc := &openai.ChatCompletionAccumulator{}
	var reasoning strings.Builder
	// Thinking chunks stream as fragments of a block, joined until one carries
	// a signature, which closes the block. Each block becomes its own reasoning
	// part, so a signature goes back only with the text it signs.
	var thinking []thinkingBlock
	var openThinking strings.Builder
	// The accumulator drops the reasoning fields, so whether the provider
	// sent one at all, even empty, is tracked apart from its text.
	var reasoningSeen bool
	// The accumulator adds up the three top-level token counts and drops
	// everything else the usage carries, including the reasoning and cache
	// breakdowns, so the usage chunk is kept whole and used in its place.
	var usage openai.CompletionUsage
	var usageSeen bool
	// The accumulator knows nothing of the citations xAI answers a live search
	// with either, so they are carried out of the chunk that has them.
	var citations any
	// An error object a provider attaches to a failing choice is raw JSON the
	// accumulator drops with the rest, so it too is carried out by hand. That
	// is the shape of a failure a gateway reports on the response as a whole; a
	// failure part-way through a stream is reported at the top level of a chunk
	// instead, which ends the stream rather than reaching this loop. See
	// [wrapStreamError].
	var failure map[string]any
	var unwrapper *streamUnwrapper
	if g.unwrapRoot {
		unwrapper = &streamUnwrapper{}
	}

	for stream.Next() {
		chunk := stream.Current()
		// A content array carries text and reasoning together, and the SDK
		// reads it into the content string as raw JSON. The delta's content is
		// rewritten to the text alone before the accumulator sees it, so
		// neither the streamed chunks nor the final message carry the JSON.
		var chunked chunkedContent
		var chunkReasoningSeen bool
		if len(chunk.Choices) > 0 {
			if c, ok := contentChunks(chunk.Choices[0].Delta.JSON.Content.Raw()); ok {
				chunk.Choices[0].Delta.Content = c.text
				chunked, chunkReasoningSeen = c, c.reasoning != "" || c.signature != ""
				for _, b := range c.thinking {
					openThinking.WriteString(b.text)
					if b.signature != "" {
						thinking = append(thinking, thinkingBlock{text: openThinking.String(), signature: b.signature})
						openThinking.Reset()
					}
				}
			}
		}
		acc.AddChunk(chunk)

		// Usage rides on a final chunk of its own and is null on the rest.
		if chunk.JSON.Usage.Valid() {
			usage = chunk.Usage
			usageSeen = true
		}
		if value := extractJSONValue(chunk.JSON.ExtraFields["citations"].Raw()); value != nil {
			citations = value
		}

		if len(chunk.Choices) == 0 {
			continue
		}

		if value := extractErrorObject(chunk.Choices[0].JSON.ExtraFields["error"].Raw()); value != nil {
			failure = value
		}

		// Create chunk for callback
		modelChunk := &genkit.ModelResponseChunk{}

		// Some OpenAI-compatible reasoning models return reasoning in a
		// non-standard field: reasoning_content for Kimi and DeepSeek,
		// reasoning for OpenRouter.
		reasoningDelta, ok := firstReasoning(
			chunk.Choices[0].Delta.JSON.ExtraFields["reasoning_content"].Raw(),
			chunk.Choices[0].Delta.JSON.ExtraFields["reasoning"].Raw(),
		)
		var deltaSignature []byte
		if chunkReasoningSeen {
			reasoningDelta, ok = chunked.reasoning, true
			if chunked.signature != "" {
				deltaSignature = []byte(chunked.signature)
			}
		}
		reasoningSeen = reasoningSeen || ok
		if reasoningDelta != "" || len(deltaSignature) > 0 {
			reasoning.WriteString(reasoningDelta)
			modelChunk.Content = append(modelChunk.Content, genkit.NewReasoningPart(reasoningDelta, deltaSignature))
		}

		// Text beside a tool call is a preamble, not the output, so once a
		// tool call arrives the rest of the text passes through as sent, as
		// it does in the final message.
		if unwrapper != nil && len(chunk.Choices[0].Delta.ToolCalls) > 0 {
			if rest := unwrapper.passThrough(); rest != "" {
				modelChunk.Content = append(modelChunk.Content, genkit.NewTextPart(rest))
			}
			unwrapper = nil
		}
		// Handle content delta
		if text := chunk.Choices[0].Delta.Content; text != "" {
			if unwrapper != nil {
				text = unwrapper.push(text)
			}
			if text != "" {
				modelChunk.Content = append(modelChunk.Content, genkit.NewTextPart(text))
			}
		}

		// Handle tool call deltas
		for _, toolCall := range chunk.Choices[0].Delta.ToolCalls {
			// Send the incremental tool call part in the chunk
			if toolCall.Function.Name != "" || toolCall.Function.Arguments != "" {
				modelChunk.Content = append(modelChunk.Content, genkit.NewToolRequestPart(&genkit.ToolRequest{
					Name:  toolCall.Function.Name,
					Input: toolCall.Function.Arguments,
					Ref:   toolCall.ID,
				}))
			}
		}

		// Call the chunk handler with incremental data
		if len(modelChunk.Content) > 0 {
			if err := handleChunk(ctx, modelChunk); err != nil {
				return nil, fmt.Errorf("callback error: %w", err)
			}
		}
	}

	// NewStreaming defers its HTTP error to the stream, so a 4xx on the request
	// that opened it surfaces here rather than at the call, as does a gateway's
	// mid-stream failure. Whatever was generated before the failure has already
	// reached the callback, and the aggregate response is dropped: a caller and
	// the middleware around it are told the generation failed, rather than
	// handed a short answer that reads as a complete one.
	if err := stream.Err(); err != nil {
		return nil, wrapStreamError(err, g.classify)
	}

	if unwrapper != nil {
		cutOff := len(acc.Choices) > 0 && acc.Choices[0].FinishReason == "length"
		if rest := unwrapper.flush(cutOff); rest != "" {
			if err := handleChunk(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(rest)}}); err != nil {
				return nil, fmt.Errorf("callback error: %w", err)
			}
		}
	}

	if usageSeen {
		acc.Usage = usage
	}

	// Convert accumulated ChatCompletion to genkit.ModelResponse.
	resp, err := convertChatCompletionToModelResponse(&acc.ChatCompletion, g.separateReasoning)
	if err != nil {
		return nil, err
	}
	if g.unwrapRoot {
		unwrapMessage(resp.Message, resp.FinishReason == genkit.FinishReasonLength)
	}
	if reasoningSeen && !slices.ContainsFunc(resp.Message.Content, (*genkit.Part).IsReasoning) {
		if openThinking.Len() > 0 {
			thinking = append(thinking, thinkingBlock{text: openThinking.String()})
		}
		var parts []*genkit.Part
		for _, b := range thinking {
			var sig []byte
			if b.signature != "" {
				sig = []byte(b.signature)
			}
			parts = append(parts, genkit.NewReasoningPart(b.text, sig))
		}
		if len(parts) == 0 {
			parts = []*genkit.Part{genkit.NewReasoningPart(reasoning.String(), nil)}
		}
		resp.Message.Content = append(parts, resp.Message.Content...)
	}
	// The message the failing upstream sent rode on a chunk's raw choice, so
	// it is restored here; a refusal, which the accumulator does keep, wins as
	// the more specific reason.
	if message, _ := failure["message"].(string); message != "" &&
		resp.FinishMessage == "" && resp.FinishReason != genkit.FinishReasonStop {
		resp.FinishMessage = message
	}
	if citations != nil || failure != nil {
		raw, ok := resp.Raw.(map[string]any)
		if !ok {
			raw = map[string]any{}
		}
		if citations != nil {
			raw["citations"] = citations
		}
		if failure != nil {
			raw["error"] = failure
		}
		resp.Raw = raw
	}
	resp.Request = req
	return resp, nil
}

// wrapStreamError classifies the error a stream ended with, so that
// status-aware middleware can tell a rate limit from a request the provider
// will refuse again.
//
// A gateway whose upstream fails part-way through a generation reports it as an
// error object at the top level of a chunk. The SDK looks for that field before
// it unmarshals and ends the stream when it finds one, so the chunk never
// reaches the caller and the object survives only as raw JSON inside the error
// message. Reading the code back out of it is the one way to recover the status
// the failure carries.
//
// The code is an HTTP status or a status name, which some providers spell in
// lower case with dashes (xAI sends "resource-exhausted"). A provider's own
// numbering, such as Z.ai's four-digit codes, is not an HTTP status and is not
// read as one.
//
// An error that classifies to nothing is left unclassified rather than marked
// Unknown, since the retry middleware reissues an unclassified error and gives
// up on an Unknown one, and a failure this cannot read is not a reason to stop
// trying.
func wrapStreamError(err error, classify func(*openai.Error) status.Name) error {
	err = classifyAPIError(err, classify)
	if _, classified := status.Classified(err); classified {
		return fmt.Errorf("stream error: %w", err)
	}
	message := err.Error()
	if brace := strings.IndexByte(message, '{'); brace >= 0 {
		if name := statusOfCode(extractErrorObject(message[brace:])["code"]); name != "" {
			return status.Errorf(status.Base(name), "stream error: %w", err)
		}
	}
	return fmt.Errorf("stream error: %w", err)
}

// statusOfCode reads the code of an error object as a status, or returns ""
// when it names none.
func statusOfCode(code any) status.Name {
	var name status.Name
	switch c := code.(type) {
	case float64:
		if c >= 400 && c < 600 {
			name = status.FromHTTPCode(int(c))
		}
	case string:
		name = status.Name(strings.ToUpper(strings.ReplaceAll(c, "-", "_")))
	}
	if !name.IsValid() || name == status.OK || name == status.Unknown {
		return ""
	}
	return name
}

// extractTokenCount reads a token count a provider reports as a usage field the
// SDK does not model, returning 0 when it is absent or is not a number.
func extractTokenCount(raw string) int {
	if raw == "" || raw == "null" {
		return 0
	}
	var count int
	if err := json.Unmarshal([]byte(raw), &count); err != nil {
		return 0
	}
	return count
}

// extractJSONValue decodes a response field a provider returns that the SDK
// does not model, returning nil when it is absent or does not parse. The value
// is kept in whatever shape it arrived in, so a provider adding detail to it
// does not turn into a decode that silently drops the field.
func extractJSONValue(raw string) any {
	if raw == "" || raw == "null" {
		return nil
	}
	var value any
	if err := json.Unmarshal([]byte(raw), &value); err != nil {
		return nil
	}
	return value
}

// extractReasoningContent decodes a raw reasoning field. ok is false when the
// field is absent, null, or not a string.
func extractReasoningContent(raw string) (reasoning string, ok bool) {
	if raw == "" || raw == "null" {
		return "", false
	}
	if err := json.Unmarshal([]byte(raw), &reasoning); err != nil {
		return "", false
	}
	return reasoning, true
}

// firstReasoning returns the first non-empty reasoning string among raws, the
// raw JSON of the response fields a provider may carry reasoning in. None of
// them is in the OpenAI schema and providers disagree on the name, so the
// caller passes every field it knows in preference order; a provider sending
// two of them is read once rather than appended twice.
//
// ok reports whether any of the fields holds a string, even an empty one. A
// provider that sends an empty reasoning_content still wants it passed back
// on the turns that follow, so an empty field yields an empty reasoning part
// rather than none.
func firstReasoning(raws ...string) (reasoning string, ok bool) {
	for _, raw := range raws {
		r, present := extractReasoningContent(raw)
		if r != "" {
			return r, true
		}
		ok = ok || present
	}
	return "", ok
}

// thinkingBlock is one thinking chunk: its reasoning and the signature it
// carried, if any.
type thinkingBlock struct {
	text, signature string
}

// chunkedContent is what a message content array holds: the joined text
// chunks, each thinking chunk as a block of its own, the joined reasoning of
// those blocks, and the signature the last thinking chunk that had one
// carried. Each signature stays with its own reasoning: a complete response
// keeps the blocks apart, and a stream joins a block's fragments until one
// carries its signature.
type chunkedContent struct {
	text, reasoning, signature string
	thinking                   []thinkingBlock
}

// contentChunks unpacks the raw JSON of a message's content when it is an
// array of chunks rather than a string, the shape Mistral answers with when a
// response carries reasoning. Text chunks are joined into text, and thinking
// chunks into reasoning; a thinking chunk holds its reasoning as an array of
// text chunks, or as a bare string, and may carry a signature the provider
// replays it with across turns.
//
// Each chunk is read on its own, so one of an unexpected shape is skipped
// rather than failing the rest, as are reference chunks, which carry no text.
// ok is false when the content is not such an array, holds no text or
// thinking chunk at all, or holds a chunk of any other type, such as an
// image; the caller then keeps the content as the SDK read it, so nothing the
// provider sent is dropped unseen. A plain string keeps its meaning however
// it reads.
func contentChunks(raw string) (c chunkedContent, ok bool) {
	raw = strings.TrimSpace(raw)
	if !strings.HasPrefix(raw, "[") {
		return c, false
	}
	var chunks []json.RawMessage
	if err := json.Unmarshal([]byte(raw), &chunks); err != nil {
		return c, false
	}
	var textOut, reasoningOut strings.Builder
	for _, rawChunk := range chunks {
		var chunk struct {
			Type      string          `json:"type"`
			Text      json.RawMessage `json:"text"`
			Thinking  json.RawMessage `json:"thinking"`
			Signature json.RawMessage `json:"signature"`
		}
		if json.Unmarshal(rawChunk, &chunk) != nil {
			continue
		}
		switch chunk.Type {
		case "text":
			var t string
			if json.Unmarshal(chunk.Text, &t) == nil {
				textOut.WriteString(t)
				ok = true
			}
		case "thinking":
			var block thinkingBlock
			r, read := thinkingText(chunk.Thinking)
			if read {
				block.text = r
				reasoningOut.WriteString(r)
				ok = true
			}
			var sig string
			if json.Unmarshal(chunk.Signature, &sig) == nil && sig != "" {
				block.signature = sig
				c.signature = sig
				ok = true
			}
			if block.text != "" || block.signature != "" {
				c.thinking = append(c.thinking, block)
			}
		case "reference":
		default:
			return chunkedContent{}, false
		}
	}
	if !ok {
		return chunkedContent{}, false
	}
	c.text, c.reasoning = textOut.String(), reasoningOut.String()
	return c, true
}

// thinkingText reads the reasoning a thinking chunk carries: a bare string,
// or an array of chunks whose text chunks it joins. read is false when the
// field is neither.
func thinkingText(raw json.RawMessage) (text string, read bool) {
	if json.Unmarshal(raw, &text) == nil {
		return text, true
	}
	var parts []json.RawMessage
	if json.Unmarshal(raw, &parts) != nil {
		return "", false
	}
	var out strings.Builder
	for _, rawPart := range parts {
		var part struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if json.Unmarshal(rawPart, &part) == nil && part.Type == "text" {
			out.WriteString(part.Text)
		}
	}
	return out.String(), true
}

// thinkingContent is the content array a model turn is sent back with when
// its provider reads reasoning as thinking chunks: a thinking chunk per
// block first, as the provider answered it and with the signature it
// carried, if any, then the text, if any.
func thinkingContent(blocks []thinkingBlock, text string) []map[string]any {
	content := make([]map[string]any, 0, len(blocks)+1)
	for _, b := range blocks {
		thinking := map[string]any{
			"type":     "thinking",
			"thinking": []map[string]any{{"type": "text", "text": b.text}},
		}
		if b.signature != "" {
			thinking["signature"] = b.signature
		}
		content = append(content, thinking)
	}
	if text != "" {
		content = append(content, map[string]any{"type": "text", "text": text})
	}
	return content
}

// extractErrorObject decodes the error object a provider returns beside a
// choice when an upstream fails mid-generation, or nil when the field is
// absent or is not an object. The object is kept whole: its message becomes
// the finish message, and the code and metadata beside it, which name the
// upstream provider and the failure class, ride on the response's Raw.
func extractErrorObject(raw string) map[string]any {
	failure, _ := extractJSONValue(raw).(map[string]any)
	return failure
}

// convertChatCompletionToModelResponse converts openai.ChatCompletion to
// genkit.ModelResponse. separateReasoning is
// [OpenAICompatible.SeparateReasoningTokens].
func convertChatCompletionToModelResponse(completion *openai.ChatCompletion, separateReasoning bool) (*genkit.ModelResponse, error) {
	if len(completion.Choices) == 0 {
		return nil, status.Errorf(status.ErrInvalidOutput, "no choices in completion")
	}

	choice := completion.Choices[0]

	resp := &genkit.ModelResponse{
		Usage: convertUsage(completion.Usage, separateReasoning),
		Message: &genkit.Message{
			Role:    genkit.RoleModel,
			Content: make([]*genkit.Part, 0),
		},
	}

	// Map finish reason. end_turn is xAI's name for an answer the model chose
	// to end, one of the three reasons it documents, so leaving it out reports
	// an ordinary completion as unknown. model_length is Mistral's for a
	// generation cut off by the model's context length.
	switch choice.FinishReason {
	case "stop", "tool_calls", "end_turn":
		resp.FinishReason = genkit.FinishReasonStop
	case "length", "model_context_window_exceeded", "model_length":
		resp.FinishReason = genkit.FinishReasonLength
	case "content_filter", "sensitive":
		resp.FinishReason = genkit.FinishReasonBlocked
	case "error", "function_call", "network_error", "insufficient_system_resource":
		resp.FinishReason = genkit.FinishReasonOther
	default:
		resp.FinishReason = genkit.FinishReasonUnknown
	}

	// A provider that fails part-way through a generation is answered by a
	// gateway with a 200: the status and headers are already committed, so the
	// failure rides on the choice as finish_reason "error" and an error object,
	// next to whatever text was produced first. Reading that object is what
	// tells a failed request apart from a complete answer, since the response
	// is otherwise well-formed. A choice that finished cleanly keeps an empty
	// FinishMessage even when an error-shaped extra rides beside it.
	failure := extractErrorObject(choice.JSON.ExtraFields["error"].Raw())
	if message, _ := failure["message"].(string); message != "" && resp.FinishReason != genkit.FinishReasonStop {
		resp.FinishMessage = message
	}

	// Set finish message if there's a refusal
	if choice.Message.Refusal != "" {
		resp.FinishMessage = choice.Message.Refusal
		resp.FinishReason = genkit.FinishReasonBlocked
	}

	// Keep parity with the JS compat-oai plugin by surfacing the non-standard
	// reasoning field as a Genkit reasoning part. DeepSeek and Kimi name it
	// reasoning_content; OpenRouter normalizes every vendor it fronts onto
	// reasoning.
	reasoning, reasoningSeen := firstReasoning(
		choice.Message.JSON.ExtraFields["reasoning_content"].Raw(),
		choice.Message.JSON.ExtraFields["reasoning"].Raw(),
	)
	// Mistral carries reasoning as thinking chunks in a content array
	// instead, which the SDK reads into the content string as raw JSON.
	// Each chunk becomes a reasoning part of its own, and its signature, when
	// it has one, rides on that part's metadata, so it goes back with the
	// reasoning it signs on the next turn.
	text := choice.Message.Content
	var thinking []thinkingBlock
	if c, ok := contentChunks(choice.Message.JSON.Content.Raw()); ok {
		text = c.text
		thinking = c.thinking
	}
	if len(thinking) > 0 {
		for _, b := range thinking {
			var signature []byte
			if b.signature != "" {
				signature = []byte(b.signature)
			}
			resp.Message.Content = append(resp.Message.Content, genkit.NewReasoningPart(b.text, signature))
		}
	} else if reasoningSeen {
		resp.Message.Content = append(resp.Message.Content, genkit.NewReasoningPart(reasoning, nil))
	}

	// Add text content
	if text != "" {
		resp.Message.Content = append(resp.Message.Content, genkit.NewTextPart(text))
	}

	// Add tool calls
	for _, toolCall := range choice.Message.ToolCalls {
		args, err := jsonStringToMap(toolCall.Function.Arguments)
		if err != nil {
			return nil, fmt.Errorf("could not parse tool args: %w", err)
		}
		resp.Message.Content = append(resp.Message.Content, genkit.NewToolRequestPart(&genkit.ToolRequest{
			Ref:   toolCall.ID,
			Name:  toolCall.Function.Name,
			Input: args,
		}))
	}

	// Collect the response metadata that is not part of the generated message.
	custom := map[string]any{}
	if completion.SystemFingerprint != "" {
		custom["systemFingerprint"] = completion.SystemFingerprint
		custom["model"] = completion.Model
		custom["id"] = completion.ID
	}
	// xAI answers a live search with the sources behind it, in a citations
	// field the SDK does not model. It is the only way a caller that asked for
	// citations gets them, so it rides on the response's custom metadata. The
	// entries pass through as xAI returns them, like the search sources the
	// request carries.
	if citations := extractJSONValue(completion.JSON.ExtraFields["citations"].Raw()); citations != nil {
		custom["citations"] = citations
	}
	// The error object rides whole beside the finish message it fed: the code
	// and the typed error_type saying which class of failure it was have no
	// [genkit.ModelResponse] field but belong to the response's metadata.
	if failure != nil {
		custom["error"] = failure
	}
	if len(custom) > 0 {
		resp.Raw = custom
	}

	return resp, nil
}

// convertUsage maps a chat completion's usage onto [genkit.GenerationUsage]'s
// convention: output excludes the reasoning reported beside it, and the total
// is the provider's, or input + output + thoughts when it reports none.
// separateReasoning is [OpenAICompatible.SeparateReasoningTokens].
func convertUsage(u openai.CompletionUsage, separateReasoning bool) *genkit.GenerationUsage {
	// OpenAI and most providers count reasoning inside completion_tokens. xAI
	// counts it beside them, which its plugin declares. For a provider that
	// declares nothing, a total_tokens that adds the reasoning on top tells
	// the two apart, and a completion count below the reasoning count cannot
	// contain it either.
	completion := int(u.CompletionTokens)
	reasoning := int(u.CompletionTokensDetails.ReasoningTokens)
	if reasoning > 0 && !separateReasoning && completion >= reasoning &&
		int(u.TotalTokens) != int(u.PromptTokens)+completion+reasoning {
		completion -= reasoning
	}
	total := int(u.TotalTokens)
	if total == 0 {
		total = int(u.PromptTokens) + completion + reasoning
	}

	// DeepSeek reports its cache hits as a usage field of its own and, on
	// older models, returns no prompt_tokens_details at all, so that field
	// stands in when OpenAI's breakdown is absent. OpenRouter reports cache
	// writes, which OpenAI's shape has no field for.
	cached := int(u.PromptTokensDetails.CachedTokens)
	if cached == 0 {
		cached = extractTokenCount(u.JSON.ExtraFields["prompt_cache_hit_tokens"].Raw())
	}

	usage := &genkit.GenerationUsage{
		InputTokens:         int(u.PromptTokens),
		OutputTokens:        completion,
		ThoughtsTokens:      reasoning,
		TotalTokens:         total,
		CachedContentTokens: cached,
		CacheWriteTokens: extractTokenCount(
			u.PromptTokensDetails.JSON.ExtraFields["cache_write_tokens"].Raw()),
	}

	// Add the token counts Genkit has no field of its own for.
	addCustomTokens(usage, "audioTokens", int(u.CompletionTokensDetails.AudioTokens))
	addCustomTokens(usage, "acceptedPredictionTokens", int(u.CompletionTokensDetails.AcceptedPredictionTokens))
	addCustomTokens(usage, "rejectedPredictionTokens", int(u.CompletionTokensDetails.RejectedPredictionTokens))
	// xAI counts the live-search sources it consulted and breaks image tokens
	// out of the prompt, neither of which is in OpenAI's usage shape.
	addCustomTokens(usage, "numSourcesUsed", extractTokenCount(
		u.JSON.ExtraFields["num_sources_used"].Raw()))
	addCustomTokens(usage, "imageTokens", extractTokenCount(
		u.PromptTokensDetails.JSON.ExtraFields["image_tokens"].Raw()))
	// A gateway prices the request it routed and reports what it charged, which
	// is a main reason to route through one. Unlike the counts above, presence
	// decides rather than the value: a free-tier request is priced at an
	// explicit zero, which is an answer, while a provider that does not price
	// requests has no cost field at all.
	if cost, ok := extractJSONValue(u.JSON.ExtraFields["cost"].Raw()).(float64); ok {
		if usage.Custom == nil {
			usage.Custom = make(map[string]float64)
		}
		usage.Custom["cost"] = cost
	}
	return usage
}

// addCustomTokens records a token count Genkit has no [genkit.GenerationUsage]
// field of its own for, allocating the map on first use. A count of zero is
// dropped: every caller reads it from a usage field that is absent, and
// reporting a zero would not tell that apart from a genuine zero.
func addCustomTokens(usage *genkit.GenerationUsage, name string, count int) {
	if count <= 0 {
		return
	}
	if usage.Custom == nil {
		usage.Custom = make(map[string]float64)
	}
	usage.Custom[name] = float64(count)
}

// generateComplete generates a complete model response
func (g *ModelGenerator) generateComplete(ctx context.Context, req *genkit.ModelRequest) (*genkit.ModelResponse, error) {
	completion, err := g.client.Chat.Completions.New(ctx, *g.request)
	if err != nil {
		return nil, fmt.Errorf("failed to create completion: %w", classifyAPIError(err, g.classify))
	}

	resp, err := convertChatCompletionToModelResponse(completion, g.separateReasoning)
	if err != nil {
		return nil, err
	}
	if g.unwrapRoot {
		unwrapMessage(resp.Message, resp.FinishReason == genkit.FinishReasonLength)
	}

	// Set the original request
	resp.Request = req

	return resp, nil
}

func convertToolCalls(content []*genkit.Part) ([]openai.ChatCompletionMessageToolCallParam, error) {
	var toolCalls []openai.ChatCompletionMessageToolCallParam
	for _, p := range content {
		if p == nil || !p.IsToolRequest() {
			continue
		}
		toolCall, err := convertToolCall(p)
		if err != nil {
			return nil, err
		}
		toolCalls = append(toolCalls, *toolCall)
	}
	return toolCalls, nil
}

func convertToolCall(part *genkit.Part) (*openai.ChatCompletionMessageToolCallParam, error) {
	toolCallID := part.ToolRequest.Ref
	if toolCallID == "" {
		toolCallID = part.ToolRequest.Name
	}

	param := &openai.ChatCompletionMessageToolCallParam{
		ID: (toolCallID),
		Function: (openai.ChatCompletionMessageToolCallFunctionParam{
			Name: (part.ToolRequest.Name),
		}),
	}

	args, err := anyToJSONString(part.ToolRequest.Input)
	if err != nil {
		return nil, err
	}
	if part.ToolRequest.Input != nil {
		param.Function.Arguments = args
	}

	return param, nil
}

func jsonStringToMap(jsonString string) (map[string]any, error) {
	var result map[string]any
	if err := json.Unmarshal([]byte(jsonString), &result); err != nil {
		return nil, status.Errorf(status.ErrInvalidOutput, "unmarshal failed to parse json string %s: %w", jsonString, err)
	}
	return result, nil
}

// toolOutputText returns the text of a tool's output for its tool message: a
// string as it is, as in the JS plugin, and any other value as JSON.
func toolOutputText(output any) (string, error) {
	if s, ok := output.(string); ok {
		return s, nil
	}
	return anyToJSONString(output)
}

func anyToJSONString(data any) (string, error) {
	jsonBytes, err := json.Marshal(data)
	if err != nil {
		return "", status.Errorf(status.ErrInvalidArgument, "failed to marshal any to JSON string: data %#v: %w", data, err)
	}
	return string(jsonBytes), nil
}
