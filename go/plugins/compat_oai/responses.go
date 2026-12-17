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
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"

	"genkit.dev/genkit/plugins/compat_oai/internal/hooks"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"github.com/invopop/jsonschema"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/packages/param"
	"github.com/openai/openai-go/responses"
)

// responsesSupports returns what a model served over the Responses API
// supports. Each call returns a fresh value.
func responsesSupports() genkit.ModelSupports {
	return genkit.ModelSupports{
		Multiturn:   true,
		Tools:       true,
		ToolChoice:  true,
		SystemRole:  true,
		Media:       true,
		Output:      []string{"text", "json"},
		Constrained: genkit.ConstrainedSupportAll,
	}
}

// ResponsesConfig is the config of a model served over the Responses API:
// the OpenAI SDK's Responses request params, under their wire names. It
// exists to decode a JSON config's tools, which the SDK params drop: a
// built-in tool from the dev UI is kept as the raw object it was sent as.
type ResponsesConfig struct {
	responses.ResponseNewParams
}

// responsesTransportKey is the config key the openai plugin picks a request's
// API with.
const responsesTransportKey = "transport"

// MarshalJSON encodes the params with "transport": "responses", so a config
// sent as JSON, as a prompt or the dev UI sends it, stays on the Responses
// API in a plugin that serves both APIs.
func (c ResponsesConfig) MarshalJSON() ([]byte, error) {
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
	m[responsesTransportKey] = "responses"
	return json.Marshal(m)
}

// UnmarshalJSON decodes the params, keeping each tool as its raw object. A
// "transport" key is not a Responses API field and is left out.
func (c *ResponsesConfig) UnmarshalJSON(b []byte) error {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(b, &m); err != nil {
		return err
	}
	if _, ok := m[responsesTransportKey]; ok {
		delete(m, responsesTransportKey)
		var err error
		if b, err = json.Marshal(m); err != nil {
			return err
		}
	}
	if err := json.Unmarshal(b, &c.ResponseNewParams); err != nil {
		return err
	}
	var raw struct {
		Tools []json.RawMessage `json:"tools"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	c.Tools = nil
	for _, t := range raw.Tools {
		c.Tools = append(c.Tools, param.Override[responses.ToolUnionParam](t))
	}
	return nil
}

// generateResponses serves input over OpenAI's Responses API (POST
// /v1/responses), as the openai plugin's models do through
// [hooks.GenerateResponses]. Its config is [ResponsesConfig]: a config Model
// pins the model version the request is served by, store defaults to false,
// or to true for a chained request, Tools takes built-in tools OpenAI runs,
// and the fields Genkit builds from the request (input, tool_choice and the
// text format) are rejected, naming the option to use instead.
//
// Each part of a reply keeps the output item it came from in its metadata,
// and replay rebuilds the item from it, so ids, encrypted reasoning and items
// with no Genkit equivalent survive a round trip.
//
// Leading system messages become the request's instructions, after which a
// config's own instructions follow. Genkit tools are sent as function tools.
// Text, reasoning summaries and tool requests stream as they arrive, unless
// ro.NoStreaming is set, for a model that rejects streaming: a streaming
// request to it gets the whole reply as one chunk.
func (o *OpenAICompatible) generateResponses(ctx context.Context, id string, input *genkit.ModelRequest, config ResponsesConfig, ro hooks.ResponsesOptions, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
	o.checkInitted()
	params, wrapped, err := toResponsesRequest(id, input, config.ResponseNewParams, requestOptions{
		objectSchemaRoot:   o.objectSchemaRoot,
		mediaTypes:         responsesMediaTypes,
		encryptedReasoning: ro.EncryptedReasoning,
		media:              !ro.NoMedia,
	})
	if err != nil {
		return nil, err
	}
	if cb != nil && !ro.NoStreaming {
		out, err := streamResponse(ctx, o, *params, wrapped, cb)
		if err != nil {
			return nil, err
		}
		out.Request = input
		return out, nil
	}
	resp, err := o.client.Responses.New(ctx, *params)
	if err != nil {
		return nil, classifyAPIError(err, o.ClassifyError)
	}
	out, err := fromResponse(resp, wrapped, params.Store.Value)
	if err != nil {
		return nil, err
	}
	out.Request = input
	if cb != nil && out.Message != nil && len(out.Message.Content) > 0 {
		// The chunk gets copies, so a caller that changes a streamed part
		// does not change the final message.
		content := make([]*genkit.Part, len(out.Message.Content))
		for i, p := range out.Message.Content {
			content[i] = p.Clone()
		}
		if err := cb(ctx, &genkit.ModelResponseChunk{Role: genkit.RoleModel, Content: content}); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func init() {
	hooks.OnOpenAIHost = func(o any) bool { return o.(*OpenAICompatible).onOpenAIHost() }
	hooks.ProviderLabel = providerLabel
	hooks.GenerateResponses = func(o any, ctx context.Context, id string, input *genkit.ModelRequest, config responses.ResponseNewParams, ro hooks.ResponsesOptions, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return o.(*OpenAICompatible).generateResponses(ctx, id, input, ResponsesConfig{ResponseNewParams: config}, ro, cb)
	}
	hooks.GenerateChat = func(o any, ctx context.Context, id string, supports *genkit.ModelSupports, input *genkit.ModelRequest, config openai.ChatCompletionNewParams, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return o.(*OpenAICompatible).generateChat(ctx, id, supports, input, config, cb)
	}
	hooks.ResponsesSupports = responsesSupports
	hooks.ResponsesConfigSchema = responsesConfigSchema
	hooks.ChatConfigSchema = sdkConfigSchema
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
		"previous_response_id": "Chains the request onto a stored response, sending only the messages after it and the leading system messages. Store then defaults to true.",
	},
	Hidden: []string{
		"input",       // genkit.WithMessages / genkit.WithPrompt
		"tool_choice", // genkit.WithToolChoice
		"text",        // genkit.WithOutputType / genkit.WithOutputFormat
	},
}

// responsesConfigSchema is the schema advertised by models that take
// [ResponsesConfig] as their config, built once and shared.
var responsesConfigSchema = sync.OnceValue(func() map[string]any {
	s := reflectConfigSchema(ResponsesConfig{}, map[string]*jsonschema.Schema{
		// A string, or an input text, image or file object.
		"ResponsePromptVariableUnionParam": {AnyOf: []*jsonschema.Schema{{Type: "string"}, {Type: "object"}}},
	})
	stripParamObjArtifact(s)
	responsesSchemaOverrides.Apply(s)
	// Built-in tools are open objects: the SDK's types lag the API, and
	// ResponsesConfig keeps each one as it was sent.
	if props, ok := s["properties"].(map[string]any); ok {
		props["tools"] = map[string]any{
			"type":        "array",
			"items":       map[string]any{"type": "object", "properties": map[string]any{"type": map[string]any{"type": "string"}}, "required": []any{"type"}},
			"description": "Built-in tools OpenAI runs, such as web_search_preview, file_search, code_interpreter, image_generation or mcp, as OpenAI's tool objects. Declare tools your app runs as Genkit tools.",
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
	case c.ToolChoice.OfToolChoiceMode.Valid() || c.ToolChoice.OfHostedTool != nil || c.ToolChoice.OfFunctionTool != nil:
		return status.Errorf(status.ErrInvalidArgument, "tool choice must be set using Genkit feature: genkit.WithToolChoice()")
	case c.Text.Format.OfText != nil || c.Text.Format.OfJSONSchema != nil || c.Text.Format.OfJSONObject != nil:
		return status.Errorf(status.ErrInvalidArgument, "output format must be set using Genkit feature: genkit.WithOutputType() or genkit.WithOutputFormat()")
	case c.Background.Valid() && c.Background.Value:
		return status.Errorf(status.ErrInvalidArgument, "background responses are not supported: the plugin waits for the response")
	}
	return checkBuiltInTools(c.Tools)
}

// neverAsksApproval reports whether an mcp tool's require_approval says its
// tools need none: "never", or an object listing tools under never and none
// under always. A tool left off that list may still ask, and the request
// then fails: the plugin cannot answer an approval request.
func neverAsksApproval(v any) bool {
	switch t := v.(type) {
	case string:
		return t == "never"
	case map[string]any:
		// A never list must name tools; an empty one exempts none.
		never, _ := t["never"].(map[string]any)
		_, always := t["always"]
		return len(never) > 0 && !always
	}
	return false
}

// appRunToolTypes are tool types whose calls come back for the app to run.
// Genkit answers only function calls, and only for Genkit tools.
var appRunToolTypes = map[string]bool{
	"function":             true,
	"custom":               true,
	"computer":             true,
	"computer_use_preview": true,
	"local_shell":          true,
	"shell":                true,
	"apply_patch":          true,
}

// checkBuiltInTools validates a config's tools, which must be tools OpenAI
// runs: a tool the app runs is declared as a Genkit tool, and an mcp tool
// that may ask for approval would need an answer the plugin cannot give.
func checkBuiltInTools(tools []responses.ToolUnionParam) error {
	for _, t := range tools {
		raw, err := json.Marshal(t)
		if err != nil {
			return status.Errorf(status.ErrInvalidArgument, "config tools: %v", err)
		}
		var tool struct {
			Type            string `json:"type"`
			ServerLabel     string `json:"server_label"`
			RequireApproval any    `json:"require_approval"`
			Execution       string `json:"execution"`
		}
		if err := json.Unmarshal(raw, &tool); err != nil || tool.Type == "" {
			return status.Errorf(status.ErrInvalidArgument, "config tools must be OpenAI tool objects, each with a string type")
		}
		if appRunToolTypes[tool.Type] {
			return status.Errorf(status.ErrInvalidArgument, "config tools take tools OpenAI runs, not %q: declare tools your app runs with genkit.WithTools()", tool.Type)
		}
		// tool_search run by the client hands the search back to the app,
		// which would have to answer with a tool_search_output.
		if tool.Type == "tool_search" && tool.Execution == "client" {
			return status.Errorf(status.ErrInvalidArgument, "config tools take tool_search run by OpenAI, not execution \"client\": the plugin cannot answer a client tool search")
		}
		if tool.Type == "mcp" && !neverAsksApproval(tool.RequireApproval) {
			return status.Errorf(status.ErrInvalidArgument, "config tools mcp entries need require_approval \"never\", or a never list with no always list (server_label %q): the plugin cannot answer an approval request", tool.ServerLabel)
		}
	}
	return nil
}

// requestOptions is how [toResponsesRequest] builds a request.
type requestOptions struct {
	objectSchemaRoot   bool
	mediaTypes         []string
	encryptedReasoning bool
	// media is whether the model reads media; when not, media a tool
	// returns becomes a note.
	media bool
}

// toResponsesRequest builds the Responses API request for input, starting
// from config. It reports whether the output schema went out wrapped in an
// object, which the reply has to be unwrapped from.
func toResponsesRequest(id string, input *genkit.ModelRequest, config responses.ResponseNewParams, ro requestOptions) (*responses.ResponseNewParams, bool, error) {
	if err := rejectManagedResponsesConfig(&config); err != nil {
		return nil, false, err
	}
	// An unknown tool choice is an error with or without tools.
	choice, err := responsesToolChoice(input.ToolChoice, input.Messages)
	if err != nil {
		return nil, false, err
	}
	if tools := append(toResponsesTools(input.Tools), config.Tools...); len(tools) > 0 {
		config.Tools = tools
		if choice != "" {
			config.ToolChoice = responses.ResponseNewParamsToolChoiceUnion{OfToolChoiceMode: openai.Opt(choice)}
		}
	}
	if config.Model == "" {
		config.Model = id
	}
	chainedAfter := -1
	previous := ""
	if config.PreviousResponseID.Valid() {
		previous = config.PreviousResponseID.Value
	}
	// Store true with no id chains onto the newest stored reply in the
	// history, so a stored conversation sends only what is new.
	if previous != "" || (config.Store.Valid() && config.Store.Value) {
		if index, id, ok := chainPoint(input.Messages, previous); ok {
			chainedAfter = index
			previous = id
		}
	}
	if previous == "" {
		// An empty id, as an app passes before its first stored reply, is
		// no id: the API rejects an empty previous_response_id.
		config.PreviousResponseID = param.Opt[string]{}
	} else {
		config.PreviousResponseID = openai.String(previous)
		// A chained request continues a stored response, so it is stored too
		// unless the config says otherwise.
		if !config.Store.Valid() {
			config.Store = openai.Bool(true)
		}
	}
	if !config.Store.Valid() {
		config.Store = openai.Bool(false)
	}
	if config.TopLogprobs.Valid() && !slices.Contains(config.Include, responses.ResponseIncludableMessageOutputTextLogprobs) {
		config.Include = append(slices.Clip(config.Include), responses.ResponseIncludableMessageOutputTextLogprobs)
	}

	// Without a stored response, reasoning replays only from its encrypted
	// content.
	stateless := !config.Store.Value
	if stateless && ro.encryptedReasoning && !slices.Contains(config.Include, responses.ResponseIncludableReasoningEncryptedContent) {
		config.Include = append(slices.Clip(config.Include), responses.ResponseIncludableReasoningEncryptedContent)
	}

	items, instructions, err := toResponsesInput(input.Messages, ro.mediaTypes, stateless, ro.media, chainedAfter)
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
			if ro.objectSchemaRoot && !hasObjectRoot(s) {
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

// chainPoint finds the model message a request chained onto the response
// id continues from: the newest stored reply at or after the newest model
// message whose responseId or previousResponseId is id, so a tool loop
// advances. Failing that, the same search from the newest model message
// whose responseId is id, else that message. It reports false when no model
// message matches, and the request then sends the whole history. An empty id
// finds the newest stored reply in the history.
func chainPoint(messages []*genkit.Message, id string) (int, string, bool) {
	metaOf := func(m *genkit.Message) map[string]any {
		if m == nil || m.Role != genkit.RoleModel {
			return nil
		}
		meta, _ := m.Metadata["openai"].(map[string]any)
		return meta
	}
	newest := func(match func(map[string]any) bool) int {
		for i := len(messages) - 1; i >= 0; i-- {
			if meta := metaOf(messages[i]); meta != nil && match(meta) {
				return i
			}
		}
		return -1
	}
	storedFrom := func(start int) (int, string, bool) {
		for i := len(messages) - 1; i >= start; i-- {
			meta := metaOf(messages[i])
			if rid, _ := meta["responseId"].(string); rid != "" && meta["stored"] == true {
				return i, rid, true
			}
		}
		return 0, "", false
	}
	if id == "" {
		return storedFrom(0)
	}
	start := newest(func(m map[string]any) bool { return m["responseId"] == id || m["previousResponseId"] == id })
	if start < 0 {
		return 0, "", false
	}
	if i, rid, ok := storedFrom(start); ok {
		return i, rid, true
	}
	own := newest(func(m map[string]any) bool { return m["responseId"] == id })
	if own < 0 {
		return 0, "", false
	}
	if i, rid, ok := storedFrom(own); ok {
		return i, rid, true
	}
	return own, id, true
}

// toResponsesInput converts Genkit messages to Responses API input items.
// System messages before any other message become instructions; later ones
// stay in place as developer messages, since moving them to the front would
// change what they apply to.
//
// Media tools return follows the run of tool messages it came in, in one user
// message, so parallel function_call_output items stay together. media is
// whether the model reads media; when not, tool media becomes a note.
//
// A request chained onto the model message at chainedAfter (-1 for none)
// sends none of the messages up to it but the leading system messages: the
// server does not keep instructions.
func toResponsesInput(messages []*genkit.Message, mediaTypes []string, stateless, media bool, chainedAfter int) (responses.ResponseInputParam, []string, error) {
	items := responses.ResponseInputParam{}
	var instructions []string
	sentIDs := map[string]bool{}
	var toolMedia responses.ResponseInputMessageContentListParam
	flushToolMedia := func() {
		if len(toolMedia) > 0 {
			items = append(items, responses.ResponseInputItemParamOfMessage(toolMedia, responses.EasyInputMessageRoleUser))
			toolMedia = nil
		}
	}
	leading := 0
	for leading < len(messages) && (messages[leading] == nil || messages[leading].Role == genkit.RoleSystem) {
		leading++
	}
	for index, msg := range messages {
		if msg == nil || (index >= leading && index <= chainedAfter) {
			continue
		}
		if msg.Role != genkit.RoleTool {
			flushToolMedia()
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
			if index < leading {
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
			modelItems, err := toModelTurnItems(msg.Content, stateless, sentIDs, messageStored(msg))
			if err != nil {
				return nil, nil, err
			}
			items = append(items, modelItems...)
		case genkit.RoleTool:
			toolItems, m, err := toResponsesToolItems(msg.Content, mediaTypes, media)
			if err != nil {
				return nil, nil, err
			}
			items = append(items, toolItems...)
			toolMedia = append(toolMedia, m...)
		default:
			return nil, nil, status.Errorf(status.ErrInvalidArgument, "unknown message role %q", msg.Role)
		}
	}
	flushToolMedia()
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

// toResponsesModelItems rebuilds model parts with no usable envelope as input
// items, with no ids, in order: neighbouring text parts become the output_text entries of one
// assistant message, and a tool request becomes a function_call item.
// Reasoning and custom parts carry nothing the API can use, and media is left
// out: assistant input holds text only.
func toResponsesModelItems(parts []*genkit.Part) ([]responses.ResponseInputItemUnionParam, error) {
	var items []responses.ResponseInputItemUnionParam
	var message *responses.ResponseOutputMessageParam
	for _, p := range parts {
		switch {
		case p == nil:
		case p.IsText():
			if message == nil {
				message = &responses.ResponseOutputMessageParam{Status: responses.ResponseOutputMessageStatusCompleted}
				items = append(items, responses.ResponseInputItemUnionParam{OfOutputMessage: message})
			}
			// The API requires annotations on output_text, even empty.
			message.Content = append(message.Content, responses.ResponseOutputMessageContentUnionParam{
				OfOutputText: &responses.ResponseOutputTextParam{Text: p.Text, Annotations: []responses.ResponseOutputTextAnnotationUnionParam{}},
			})
		case p.IsToolRequest() && p.ToolRequest != nil:
			message = nil
			args, err := json.Marshal(cmp.Or[any](p.ToolRequest.Input, map[string]any{}))
			if err != nil {
				return nil, status.Errorf(status.ErrInvalidArgument, "tool request %s input: %v", p.ToolRequest.Name, err)
			}
			// A request with no ref falls back to the tool name, as on Chat
			// Completions; its response does the same.
			items = append(items, responses.ResponseInputItemParamOfFunctionCall(string(args), cmp.Or(p.ToolRequest.Ref, p.ToolRequest.Name), p.ToolRequest.Name))
		}
	}
	return items, nil
}

// toResponsesToolItems converts the tool responses of a tool message into
// function_call_output items, and returns the media the tools returned. An
// output carries text only, so that media follows in a user message after
// the outputs, as on Chat Completions.
func toResponsesToolItems(parts []*genkit.Part, mediaTypes []string, readsMedia bool) ([]responses.ResponseInputItemUnionParam, responses.ResponseInputMessageContentListParam, error) {
	var items []responses.ResponseInputItemUnionParam
	var media responses.ResponseInputMessageContentListParam
	for _, p := range parts {
		if p == nil || !p.IsToolResponse() || p.ToolResponse == nil {
			continue
		}
		resp := p.ToolResponse
		var text []string
		var toolMedia responses.ResponseInputMessageContentListParam
		for _, c := range resp.Content {
			if c == nil {
				continue
			}
			s, m := responsesToolContent(c, mediaTypes, readsMedia)
			if m != nil {
				toolMedia = append(toolMedia, *m)
			} else {
				text = append(text, s)
			}
		}
		if len(toolMedia) > 0 {
			media = append(media, responses.ResponseInputContentParamOfInputText(fmt.Sprintf("Media returned by tool %q:", resp.Name)))
			media = append(media, toolMedia...)
			text = append(text, fmt.Sprintf("[%d media part(s) follow in the next message]", len(toolMedia)))
		}
		if resp.Output != nil || len(text) == 0 {
			output, err := toolOutputText(resp.Output)
			if err != nil {
				return nil, nil, err
			}
			text = slices.Insert(text, 0, output)
		}
		items = append(items, responses.ResponseInputItemParamOfFunctionCallOutput(cmp.Or(resp.Ref, resp.Name), strings.Join(text, "\n\n")))
	}
	return items, media, nil
}

// responsesToolContent converts a content part of a tool response: text,
// resources and data fold into the output text, and images and inline PDFs
// become input content. Anything else becomes a note, as on Chat
// Completions; the Responses API takes no audio. A model that reads no media
// gets a note for every media part.
func responsesToolContent(p *genkit.Part, mediaTypes []string, readsMedia bool) (string, *responses.ResponseInputContentUnionParam) {
	switch {
	case p.IsText():
		return p.Text, nil
	case p.IsResource() && p.Resource != nil:
		return "Resource: " + p.Resource.URI, nil
	case p.IsData():
		return p.DataString(), nil
	case !p.IsMedia():
		b, err := json.Marshal(p)
		if err != nil {
			return "", nil
		}
		return string(b), nil
	}
	contentType := mediaContentType(p)
	inline := strings.HasPrefix(p.Text, "data:")
	note := fmt.Sprintf("[%s content omitted: not supported by the model]", cmp.Or(contentType, "media"))
	if strings.HasPrefix(contentType, "text/") && inline {
		if _, data, err := p.InlineData(); err == nil {
			return string(data), nil
		}
		return note, nil
	}
	if !readsMedia || !(contentType == "" || strings.HasPrefix(contentType, "image/") || (inline && contentType == "application/pdf")) {
		return note, nil
	}
	c, err := toResponsesMedia(p, mediaTypes)
	if err != nil {
		return note, nil
	}
	return "", &c
}

// toResponsesTools converts Genkit tools to function tools. Strict mode is
// opt-in through the tool's "strict" metadata, as on Chat Completions, so a
// tool behaves the same on either API: Genkit schemas are not written for
// it. A tool without an input schema takes no arguments.
func toResponsesTools(tools []*genkit.ToolDefinition) []responses.ToolUnionParam {
	var out []responses.ToolUnionParam
	for _, t := range tools {
		if t == nil || t.Name == "" {
			continue
		}
		params := t.InputSchema
		if params == nil {
			params = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		strict, _ := t.Metadata["strict"].(bool)
		if strict {
			params = schema.Strict(params)
		}
		fn := &responses.FunctionToolParam{
			Name:       t.Name,
			Parameters: params,
			Strict:     openai.Bool(strict),
		}
		if strings.TrimSpace(t.Description) != "" {
			fn.Description = openai.String(t.Description)
		}
		out = append(out, responses.ToolUnionParam{OfFunction: fn})
	}
	return out
}

// responsesToolChoice is the tool_choice to send with tools, or "" for none:
// the caller's choice, with "required" relaxed to "auto" once a tool response
// follows the last model message, as on Chat Completions.
//
// An unknown choice is an InvalidArgument error, as on Chat Completions.
func responsesToolChoice(choice genkit.ToolChoice, messages []*genkit.Message) (responses.ToolChoiceOptions, error) {
	switch choice {
	case "":
		return "", nil
	case genkit.ToolChoiceRequired:
		if answeredToolCall(messages) {
			return responses.ToolChoiceOptionsAuto, nil
		}
		return responses.ToolChoiceOptionsRequired, nil
	case genkit.ToolChoiceAuto:
		return responses.ToolChoiceOptionsAuto, nil
	case genkit.ToolChoiceNone:
		return responses.ToolChoiceOptionsNone, nil
	}
	return "", status.Errorf(status.ErrInvalidArgument, "unsupported tool choice: %q", choice)
}

// fromResponse converts a Response. Each part keeps the output item it came
// from (see [toModelTurnItems]); items with no Genkit equivalent become
// custom parts, as do function calls that did not complete or whose
// arguments are not JSON. The model message keeps the response's id and
// stored, the store value the request was sent with. A failed response is an
// error with a status from its error code, and an item that asks the caller
// to act is an Unimplemented error.
func fromResponse(resp *responses.Response, wrapped, stored bool) (*genkit.ModelResponse, error) {
	if resp.Status == responses.ResponseStatusFailed {
		return nil, failedResponseError(resp)
	}
	out := &genkit.ModelResponse{
		Raw:   json.RawMessage(resp.RawJSON()),
		Usage: responsesUsage(resp.Usage),
	}
	out.FinishReason, out.FinishMessage = finishOf(resp)

	meta := map[string]any{"responseId": resp.ID, "stored": stored}
	if resp.PreviousResponseID != "" {
		meta["previousResponseId"] = resp.PreviousResponseID
	}
	msg := &genkit.Message{Role: genkit.RoleModel, Metadata: map[string]any{"openai": meta}}
	incomplete := resp.Status != "" && resp.Status != responses.ResponseStatusCompleted
	var refusals []string
	for _, o := range resp.Output {
		item, err := rawItem(o.RawJSON())
		if err != nil {
			return nil, err
		}
		parts, refusal, err := fromOutputItem(item, incomplete)
		if err != nil {
			return nil, err
		}
		msg.Content = append(msg.Content, parts...)
		refusals = append(refusals, refusal...)
	}
	if len(refusals) > 0 {
		out.FinishReason = genkit.FinishReasonBlocked
		out.FinishMessage = strings.Join(refusals, "\n")
	}
	// Text beside a tool request is a preamble, not the structured output.
	if wrapped && !slices.ContainsFunc(msg.Content, (*genkit.Part).IsToolRequest) {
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
