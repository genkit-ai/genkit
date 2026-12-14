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
//
// SPDX-License-Identifier: Apache-2.0

package responses

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"

	oa "github.com/openai/openai-go"
	"github.com/openai/openai-go/packages/param"
	"github.com/openai/openai-go/responses"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"github.com/invopop/jsonschema"
)

const toolNameRegex = `^[a-zA-Z0-9_-]{1,64}$`

var toolNameRegexp = regexp.MustCompile(toolNameRegex)

type streamState struct {
	functionCallNames map[string]string
	functionCallIDs   map[string]string
	emittedToolCalls  map[string]bool
	emittedText       map[string]bool
	emittedRefusals   map[string]bool
	emittedReasoning  map[string]bool
	// wrapped is set when the output schema went out wrapped in an object:
	// each text item's deltas then pass through its own unwrapper, in
	// unwrappers, until a tool call shows the text is a preamble rather than
	// the output (unwrapOff).
	wrapped     bool
	unwrapOff   bool
	unwrappers  map[string]*streamUnwrapper
	unwrapOrder []string
}

func newStreamState() *streamState {
	return &streamState{
		functionCallNames: make(map[string]string),
		functionCallIDs:   make(map[string]string),
		emittedToolCalls:  make(map[string]bool),
		emittedText:       make(map[string]bool),
		emittedRefusals:   make(map[string]bool),
		emittedReasoning:  make(map[string]bool),
	}
}

// DefineModel creates an unregistered model named provider/name served by
// client.
func DefineModel(client oa.Client, provider, name string, info genkit.ModelOptions) *genkit.Model {
	meta := info
	if meta.ConfigSchema == nil {
		meta.ConfigSchema = defaultConfigSchema()
	}

	return genkit.NewModel(action.NewName(provider, name), &meta, func(
		ctx context.Context,
		input *genkit.ModelRequest,
		_ responses.ResponseNewParams,
		cb genkit.ModelStreamCallback,
	) (*genkit.ModelResponse, error) {
		// The framework has already decoded and validated the config into
		// input.Config, which Generate reads.
		return Generate(ctx, client, name, input, cb)
	})
}

// defaultConfigSchema is the schema of [responses.ResponseNewParams],
// reflected once and shared by every model: reflecting it is expensive and
// the result is read-only.
var defaultConfigSchema = sync.OnceValue(func() map[string]any {
	return ConfigSchema(responses.ResponseNewParams{})
})

// ConfigSchema converts a config struct to a map[string]any.
func ConfigSchema(config any) map[string]any {
	r := jsonschema.Reflector{
		DoNotReference:             true,
		AllowAdditionalProperties:  false,
		ExpandedStruct:             true,
		RequiredFromJSONSchemaTags: true,
	}
	r.Mapper = func(rt reflect.Type) *jsonschema.Schema {
		switch rt.Name() {
		case "Opt[string]":
			return &jsonschema.Schema{Type: "string"}
		case "Opt[int64]":
			return &jsonschema.Schema{Type: "integer"}
		case "Opt[float64]":
			return &jsonschema.Schema{Type: "number"}
		case "Opt[bool]":
			return &jsonschema.Schema{Type: "boolean"}
		case "ResponsePromptVariableUnionParam":
			// A string, or an input text, image or file object.
			return &jsonschema.Schema{AnyOf: []*jsonschema.Schema{{Type: "string"}, {Type: "object"}}}
		}
		return nil
	}
	s := schemaAsMap(r.Reflect(config))
	// The SDK's embedded param.APIObject reflects an "any" property into
	// every object; it is machinery, not a request field.
	drop := func(sub map[string]any) map[string]any {
		if props, ok := sub["properties"].(map[string]any); ok {
			delete(props, "any")
		}
		return sub
	}
	drop(s)
	schema.Walk(s, drop)
	configSchemaOverrides.Apply(s)
	return s
}

// configSchemaOverrides hides the request fields a Genkit option owns from the
// dev UI. They stay in the schema as permissive entries so a config that sets
// one reaches [rejectManagedConfig], which names the option to use.
var configSchemaOverrides = schema.Overrides{
	Hidden: []string{
		"input",       // genkit.WithMessages / genkit.WithPrompt
		"tools",       // genkit.WithTools
		"tool_choice", // genkit.WithToolChoice
		"text",        // genkit.WithOutputType / genkit.WithOutputFormat
	},
}

// rejectManagedConfig reports a config field that a Genkit option owns: the
// request builds each one, so accepting it would silently drop the value.
func rejectManagedConfig(c *responses.ResponseNewParams) error {
	switch {
	case c.Input.OfString.Valid() || len(c.Input.OfInputItemList) > 0:
		return status.Errorf(status.ErrInvalidArgument, "input must be set using Genkit feature: genkit.WithMessages() or genkit.WithPrompt()")
	case len(c.Tools) > 0:
		return status.Errorf(status.ErrInvalidArgument, "tools must be set using Genkit feature: genkit.WithTools()")
	case c.ToolChoice.OfToolChoiceMode.Valid() || c.ToolChoice.OfHostedTool != nil || c.ToolChoice.OfFunctionTool != nil:
		return status.Errorf(status.ErrInvalidArgument, "tool choice must be set using Genkit feature: genkit.WithToolChoice()")
	case c.Background.Valid() && c.Background.Value:
		return status.Errorf(status.ErrInvalidArgument, "background responses are not supported: the plugin waits for the response")
	case c.Text.Format.OfText != nil || c.Text.Format.OfJSONSchema != nil || c.Text.Format.OfJSONObject != nil:
		return status.Errorf(status.ErrInvalidArgument, "output format must be set using Genkit feature: genkit.WithOutputType() or genkit.WithOutputFormat()")
	}
	return nil
}

func Generate(
	ctx context.Context,
	client oa.Client,
	model string,
	input *genkit.ModelRequest,
	cb func(context.Context, *genkit.ModelResponseChunk) error,
) (*genkit.ModelResponse, error) {
	req, err := toOpenAIRequest(input)
	if err != nil {
		if _, ok := status.Classified(err); ok {
			return nil, err
		}
		return nil, status.Errorf(status.ErrInvalidArgument, "openai: building the request: %w", err)
	}
	// A config model pins the exact version the request is served by.
	if req.Model == "" {
		req.Model = model
	}

	if cb == nil {
		resp, err := client.Responses.New(ctx, *req)
		if err != nil {
			return nil, WrapAPIError(err)
		}
		if resp.Status == responses.ResponseStatusFailed {
			return nil, failedResponseError(resp)
		}
		return finishResponse(resp, input)
	}

	stream := client.Responses.NewStreaming(ctx, *req)
	defer stream.Close()
	state := newStreamState()
	state.wrapped = outputWrapped(input)

	for stream.Next() {
		event := stream.Current()
		if err := handleStreamEvent(ctx, state, event, cb); err != nil {
			return nil, err
		}
		var final *responses.Response
		switch v := event.AsAny().(type) {
		case responses.ResponseCompletedEvent:
			final = &v.Response
		case responses.ResponseIncompleteEvent:
			final = &v.Response
		case responses.ResponseFailedEvent:
			return nil, failedResponseError(&v.Response)
		}
		if final != nil {
			cutOff := final.IncompleteDetails.Reason == "max_output_tokens"
			if err := state.flushUnwrappers(ctx, cb, cutOff); err != nil {
				return nil, err
			}
			return finishResponse(final, input)
		}
	}
	if err := stream.Err(); err != nil {
		return nil, WrapAPIError(err)
	}
	return nil, errors.New("openai stream completed without final response")
}

func handleStreamEvent(
	ctx context.Context,
	state *streamState,
	event responses.ResponseStreamEventUnion,
	cb func(context.Context, *genkit.ModelResponseChunk) error,
) error {
	switch v := event.AsAny().(type) {
	case responses.ResponseTextDeltaEvent:
		if v.Delta == "" {
			return nil
		}
		key := contentKey(v.ItemID, v.ContentIndex)
		state.emittedText[key] = true
		text := v.Delta
		if u, err := state.unwrapperFor(ctx, cb, key); err != nil {
			return err
		} else if u != nil {
			if text = u.push(text); text == "" {
				return nil
			}
		}
		return cb(ctx, &genkit.ModelResponseChunk{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewTextPart(text)},
		})
	case responses.ResponseTextDoneEvent:
		if v.Text == "" {
			return nil
		}
		key := contentKey(v.ItemID, v.ContentIndex)
		if state.emittedText[key] {
			return nil
		}
		state.emittedText[key] = true
		text := v.Text
		if state.wrapped && !state.unwrapOff {
			text = unwrapText(text, false)
		}
		return cb(ctx, &genkit.ModelResponseChunk{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewTextPart(text)},
		})
	case responses.ResponseRefusalDeltaEvent, responses.ResponseRefusalDoneEvent:
		// A refusal isn't output: the final response reports it as blocked,
		// with the refusal as its finish message.
		return nil
	case responses.ResponseReasoningDeltaEvent:
		text := normalizeReasoningDelta(v.Delta)
		if text == "" {
			return nil
		}
		state.emittedReasoning[contentKey(v.ItemID, v.ContentIndex)] = true
		return cb(ctx, &genkit.ModelResponseChunk{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewReasoningPart(text, nil)},
		})
	case responses.ResponseReasoningDoneEvent:
		if v.Text == "" {
			return nil
		}
		key := contentKey(v.ItemID, v.ContentIndex)
		if state.emittedReasoning[key] {
			return nil
		}
		state.emittedReasoning[key] = true
		return cb(ctx, &genkit.ModelResponseChunk{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewReasoningPart(v.Text, nil)},
		})
	case responses.ResponseReasoningSummaryTextDeltaEvent:
		if v.Delta == "" {
			return nil
		}
		state.emittedReasoning[summaryKey(v.ItemID, v.SummaryIndex)] = true
		return cb(ctx, &genkit.ModelResponseChunk{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewReasoningPart(v.Delta, nil)},
		})
	case responses.ResponseReasoningSummaryTextDoneEvent:
		if v.Text == "" {
			return nil
		}
		key := summaryKey(v.ItemID, v.SummaryIndex)
		if state.emittedReasoning[key] {
			return nil
		}
		state.emittedReasoning[key] = true
		return cb(ctx, &genkit.ModelResponseChunk{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewReasoningPart(v.Text, nil)},
		})
	case responses.ResponseReasoningSummaryDoneEvent:
		if v.Text == "" {
			return nil
		}
		key := summaryKey(v.ItemID, v.SummaryIndex)
		if state.emittedReasoning[key] {
			return nil
		}
		state.emittedReasoning[key] = true
		return cb(ctx, &genkit.ModelResponseChunk{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewReasoningPart(v.Text, nil)},
		})
	case responses.ResponseOutputItemAddedEvent:
		if tool, ok := v.Item.AsAny().(responses.ResponseFunctionToolCall); ok {
			ref := firstNonEmpty(tool.ID, tool.CallID)
			state.functionCallNames[ref] = tool.Name
			state.functionCallIDs[ref] = firstNonEmpty(tool.CallID, tool.ID)
			// Text before a tool call is a preamble, not the output.
			return state.stopUnwrapping(ctx, cb)
		}
	case responses.ResponseFunctionCallArgumentsDeltaEvent:
		if v.ItemID == "" {
			return nil
		}
	case responses.ResponseFunctionCallArgumentsDoneEvent:
		if v.ItemID == "" {
			return nil
		}
		name := state.functionCallNames[v.ItemID]
		if name == "" {
			return nil
		}
		if state.emittedToolCalls[v.ItemID] {
			return nil
		}
		if err := state.stopUnwrapping(ctx, cb); err != nil {
			return err
		}
		args := decodeJSONArg(v.Arguments)
		state.emittedToolCalls[v.ItemID] = true
		return cb(ctx, &genkit.ModelResponseChunk{
			Role: genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
				Ref:   firstNonEmpty(state.functionCallIDs[v.ItemID], v.ItemID),
				Name:  name,
				Input: args,
			})},
		})
	case responses.ResponseOutputItemDoneEvent:
		if tool, ok := v.Item.AsAny().(responses.ResponseFunctionToolCall); ok {
			if err := state.stopUnwrapping(ctx, cb); err != nil {
				return err
			}
			ref := firstNonEmpty(tool.ID, tool.CallID)
			if ref != "" && tool.Name != "" {
				state.functionCallNames[ref] = tool.Name
				state.functionCallIDs[ref] = firstNonEmpty(tool.CallID, tool.ID)
			}
			if ref != "" && state.emittedToolCalls[ref] {
				return nil
			}
			args := decodeJSONArg(tool.Arguments)
			if ref != "" {
				state.emittedToolCalls[ref] = true
			}
			return cb(ctx, &genkit.ModelResponseChunk{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
					Ref:   firstNonEmpty(tool.CallID, tool.ID),
					Name:  tool.Name,
					Input: args,
				})},
			})
		}
	case responses.ResponseErrorEvent:
		return responseError(v.Code, v.Message)
	}
	return nil
}

// emitText streams text as a chunk, unless it is empty.
func emitText(ctx context.Context, cb func(context.Context, *genkit.ModelResponseChunk) error, text string) error {
	if text == "" {
		return nil
	}
	return cb(ctx, &genkit.ModelResponseChunk{
		Role:    genkit.RoleModel,
		Content: []*genkit.Part{genkit.NewTextPart(text)},
	})
}

// unwrapperFor returns the unwrapper for the text item key, or nil when the
// output isn't wrapped. A new item means the ones before it are complete, so
// they are flushed first, which keeps the chunks in order.
func (s *streamState) unwrapperFor(ctx context.Context, cb func(context.Context, *genkit.ModelResponseChunk) error, key string) (*streamUnwrapper, error) {
	if !s.wrapped || s.unwrapOff {
		return nil, nil
	}
	if u, ok := s.unwrappers[key]; ok {
		return u, nil
	}
	if err := s.flushUnwrappers(ctx, cb, false); err != nil {
		return nil, err
	}
	if s.unwrappers == nil {
		s.unwrappers = map[string]*streamUnwrapper{}
	}
	u := &streamUnwrapper{}
	s.unwrappers[key] = u
	s.unwrapOrder = append(s.unwrapOrder, key)
	return u, nil
}

// flushUnwrappers emits what each open unwrapper still holds, in order.
// cutOff is as for [streamUnwrapper.flush].
func (s *streamState) flushUnwrappers(ctx context.Context, cb func(context.Context, *genkit.ModelResponseChunk) error, cutOff bool) error {
	for _, key := range s.unwrapOrder {
		if err := emitText(ctx, cb, s.unwrappers[key].flush(cutOff)); err != nil {
			return err
		}
	}
	s.unwrappers, s.unwrapOrder = nil, nil
	return nil
}

// stopUnwrapping gives up unwrapping when a tool call shows the text so far
// was a preamble, and emits what was held back, before the tool call.
func (s *streamState) stopUnwrapping(ctx context.Context, cb func(context.Context, *genkit.ModelResponseChunk) error) error {
	if !s.wrapped || s.unwrapOff {
		return nil
	}
	s.unwrapOff = true
	for _, key := range s.unwrapOrder {
		if err := emitText(ctx, cb, s.unwrappers[key].passThrough()); err != nil {
			return err
		}
	}
	s.unwrappers, s.unwrapOrder = nil, nil
	return nil
}

func toOpenAIRequest(input *genkit.ModelRequest) (*responses.ResponseNewParams, error) {
	req, err := configFromRequest(input)
	if err != nil {
		return nil, err
	}
	if err := rejectManagedConfig(req); err != nil {
		return nil, err
	}

	items, err := toOpenAIInput(input.Messages)
	if err != nil {
		return nil, err
	}
	if req.Store.Valid() && !req.Store.Value {
		items = dropUnreplayableReasoning(items)
	}
	if len(items) > 0 {
		req.Input = responses.ResponseNewParamsInputUnion{
			OfInputItemList: items,
		}
	}

	tools, err := toOpenAITools(input.Tools)
	if err != nil {
		return nil, err
	}
	if len(tools) > 0 {
		req.Tools = tools
		req.ToolChoice = toOpenAIToolChoice(input.ToolChoice)
	}

	if input.Output != nil && input.Output.Format == "json" && input.Output.Schema != nil {
		// Strict mode requires every property to be required; a schema with
		// optional fields is sent as a non-strict hint instead of being
		// rejected by the API.
		outSchema := input.Output.Schema
		if outputWrapped(input) {
			outSchema = wrapSchemaRoot(outSchema)
		}
		strict := input.Output.Constrained && strictCompatible(outSchema)
		if strict {
			outSchema = schema.Strict(outSchema)
		}
		req.Text = responses.ResponseTextConfigParam{
			Format: responses.ResponseFormatTextConfigUnionParam{
				OfJSONSchema: &responses.ResponseFormatTextJSONSchemaConfigParam{
					Name:        "structured_output",
					Schema:      outSchema,
					Strict:      oa.Bool(strict),
					Description: oa.String("Structured output generated by Genkit."),
				},
			},
		}
	}

	return req, nil
}

func configFromRequest(input *genkit.ModelRequest) (*responses.ResponseNewParams, error) {
	var result responses.ResponseNewParams

	switch config := input.Config.(type) {
	case responses.ResponseNewParams:
		result = config
	case *responses.ResponseNewParams:
		result = *config
	case map[string]any:
		var err error
		result, err = mapToParams(config)
		if err != nil {
			return nil, err
		}
	case nil:
	default:
		return nil, fmt.Errorf("unexpected config type: %T", input.Config)
	}
	return &result, nil
}

func toOpenAIInput(messages []*genkit.Message) (responses.ResponseInputParam, error) {
	items := responses.ResponseInputParam{}

	for _, message := range messages {
		if message == nil {
			continue
		}

		switch message.Role {
		case genkit.RoleSystem:
			parts, err := toOpenAIMessageContent(message.Content)
			if err != nil {
				return nil, err
			}
			items = append(items, responses.ResponseInputItemUnionParam{
				OfInputMessage: &responses.ResponseInputItemMessageParam{
					Content: parts,
					Role:    "system",
				},
			})
		case genkit.RoleUser:
			parts, err := toOpenAIMessageContent(message.Content)
			if err != nil {
				return nil, err
			}
			items = append(items, responses.ResponseInputItemUnionParam{
				OfInputMessage: &responses.ResponseInputItemMessageParam{
					Content: parts,
					Role:    "user",
				},
			})
		case genkit.RoleModel:
			outputItems, err := toOpenAIModelHistoryItems(message.Content)
			if err != nil {
				return nil, err
			}
			items = append(items, outputItems...)
		case genkit.RoleTool:
			for _, part := range message.Content {
				if !part.IsToolResponse() || part.ToolResponse == nil {
					return nil, fmt.Errorf("unsupported tool message part: %+v", part)
				}
				output, err := toolOutput(part.ToolResponse)
				if err != nil {
					return nil, err
				}
				items = append(items, responses.ResponseInputItemUnionParam{
					OfFunctionCallOutput: &responses.ResponseInputItemFunctionCallOutputParam{
						CallID: part.ToolResponse.Ref,
						Output: output,
						Status: "completed",
					},
				})
			}
		default:
			return nil, fmt.Errorf("unknown role given: %q", message.Role)
		}
	}

	return items, nil
}

func toOpenAIMessageContent(parts []*genkit.Part) (responses.ResponseInputMessageContentListParam, error) {
	out := responses.ResponseInputMessageContentListParam{}

	for _, part := range parts {
		if part == nil {
			continue
		}
		switch {
		case part.IsText():
			out = append(out, responses.ResponseInputContentUnionParam{
				OfInputText: &responses.ResponseInputTextParam{
					Text: part.Text,
				},
			})
		case part.IsMedia():
			// A media part holds a data: URL or an http(s) URL; the Responses
			// API takes either as the image URL.
			// Images go as input_image; anything else (a PDF, say) as
			// input_file, which takes a data: URL or a file URL.
			url := part.Text
			if url == "" {
				return nil, errors.New("media part has no URL")
			}
			if contentType := mediaContentType(part); contentType != "" && !strings.HasPrefix(contentType, "image/") {
				file := &responses.ResponseInputFileParam{Filename: oa.String(fileName(contentType))}
				if !strings.HasPrefix(url, "data:") {
					return nil, fmt.Errorf("%s media must be inline as a data: URL", contentType)
				}
				file.FileData = oa.String(url)
				out = append(out, responses.ResponseInputContentUnionParam{OfInputFile: file})
				continue
			}
			out = append(out, responses.ResponseInputContentUnionParam{
				OfInputImage: &responses.ResponseInputImageParam{
					Detail:   responses.ResponseInputImageDetailAuto,
					ImageURL: oa.String(url),
				},
			})
		case part.IsData():
			// A data part carries structured data; the model reads it as its
			// JSON text.
			out = append(out, responses.ResponseInputContentUnionParam{
				OfInputText: &responses.ResponseInputTextParam{
					Text: part.DataString(),
				},
			})
		default:
			return nil, fmt.Errorf("unsupported part type in OpenAI input message: %+v", part)
		}
	}

	return out, nil
}

func toOpenAIModelHistoryItems(parts []*genkit.Part) ([]responses.ResponseInputItemUnionParam, error) {
	items := make([]responses.ResponseInputItemUnionParam, 0)
	textContent := make([]responses.ResponseOutputMessageContentUnionParam, 0)
	// messageID is the ID of the output message the pending text came from.
	// A reasoning item must be followed by the item it produced, so items
	// are replayed with the IDs the API issued.
	messageID := ""
	flushText := func() {
		if len(textContent) == 0 {
			return
		}
		items = append(items, responses.ResponseInputItemUnionParam{
			OfOutputMessage: &responses.ResponseOutputMessageParam{
				ID:      messageID,
				Status:  responses.ResponseOutputMessageStatusCompleted,
				Content: textContent,
			},
		})
		textContent = nil
		messageID = ""
	}
	addText := func(part *genkit.Part, text string) {
		id := itemID(part)
		if len(textContent) > 0 && id != messageID {
			flushText()
		}
		messageID = id
		textContent = append(textContent, responses.ResponseOutputMessageContentUnionParam{
			OfOutputText: &responses.ResponseOutputTextParam{Text: text},
		})
	}

	for _, part := range parts {
		if part == nil {
			continue
		}
		switch {
		case part.IsText():
			addText(part, part.Text)
		case part.IsData():
			addText(part, part.DataString())
		case part.IsToolRequest():
			if part.ToolRequest == nil {
				return nil, fmt.Errorf("tool request part has no request: %+v", part)
			}
			flushText()
			input := part.ToolRequest.Input
			if input == nil {
				input = map[string]any{}
			}
			payload, err := json.Marshal(input)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal tool request input for %s: %w", part.ToolRequest.Ref, err)
			}
			call := &responses.ResponseFunctionToolCallParam{
				CallID:    part.ToolRequest.Ref,
				Name:      part.ToolRequest.Name,
				Arguments: string(payload),
				Status:    responses.ResponseFunctionToolCallStatusCompleted,
			}
			if id := itemID(part); id != "" {
				call.ID = oa.String(id)
			}
			items = append(items, responses.ResponseInputItemUnionParam{OfFunctionCall: call})
		case part.IsToolResponse():
			if part.ToolResponse == nil {
				return nil, fmt.Errorf("tool response part has no response: %+v", part)
			}
			flushText()
			output, err := toolOutput(part.ToolResponse)
			if err != nil {
				return nil, err
			}
			items = append(items, responses.ResponseInputItemUnionParam{
				OfFunctionCallOutput: &responses.ResponseInputItemFunctionCallOutputParam{
					CallID: part.ToolResponse.Ref,
					Output: output,
					Status: "completed",
				},
			})
		case part.IsReasoning():
			// The API accepts a reasoning item only by the ID it issued; one
			// from another provider, or without an ID, can't be replayed.
			id, _ := part.Metadata["id"].(string)
			if id == "" {
				continue
			}
			flushText()
			summary := []responses.ResponseReasoningItemSummaryParam{}
			if part.Text != "" {
				summary = append(summary, responses.ResponseReasoningItemSummaryParam{Text: part.Text})
			}
			reasoning := &responses.ResponseReasoningItemParam{
				Summary: summary,
				Status:  responses.ResponseReasoningItemStatusCompleted,
			}
			if part.Metadata != nil {
				if encrypted, ok := part.Metadata["encrypted_content"].(string); ok && encrypted != "" {
					reasoning.EncryptedContent = oa.String(encrypted)
				}
				if id, ok := part.Metadata["id"].(string); ok && id != "" {
					reasoning.ID = id
				}
			}
			items = append(items, responses.ResponseInputItemUnionParam{
				OfReasoning: reasoning,
			})
		default:
			return nil, fmt.Errorf("unsupported part type in OpenAI model history: %+v", part)
		}
	}

	flushText()
	return items, nil
}

func toOpenAITools(tools []*genkit.ToolDefinition) ([]responses.ToolUnionParam, error) {
	resp := make([]responses.ToolUnionParam, 0, len(tools))
	for _, t := range tools {
		if t == nil {
			continue
		}
		if t.Name == "" {
			return nil, errors.New("tool name is required")
		}
		if !toolNameRegexp.MatchString(t.Name) {
			return nil, fmt.Errorf("tool name must match regex: %s", toolNameRegex)
		}
		inputSchema := t.InputSchema
		if len(inputSchema) == 0 {
			inputSchema = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		// Strict mode is opt-in, as in compat_oai: it requires every
		// property to be required, which most Go input types don't satisfy.
		strict := false
		if v, ok := t.Metadata["strict"].(bool); ok {
			strict = v
		}
		if strict {
			inputSchema = schema.Strict(inputSchema)
		}
		resp = append(resp, responses.ToolUnionParam{
			OfFunction: &responses.FunctionToolParam{
				Name:        t.Name,
				Description: oa.String(t.Description),
				Parameters:  inputSchema,
				Strict:      oa.Bool(strict),
			},
		})
	}
	return resp, nil
}

func toOpenAIToolChoice(choice genkit.ToolChoice) responses.ResponseNewParamsToolChoiceUnion {
	switch choice {
	case genkit.ToolChoiceRequired:
		return responses.ResponseNewParamsToolChoiceUnion{
			OfToolChoiceMode: param.NewOpt(responses.ToolChoiceOptionsRequired),
		}
	case genkit.ToolChoiceNone:
		return responses.ResponseNewParamsToolChoiceUnion{
			OfToolChoiceMode: param.NewOpt(responses.ToolChoiceOptionsNone),
		}
	default:
		return responses.ResponseNewParamsToolChoiceUnion{
			OfToolChoiceMode: param.NewOpt(responses.ToolChoiceOptionsAuto),
		}
	}
}

func toGenkitResponse(resp *responses.Response) (*genkit.ModelResponse, error) {
	// OpenAI's output tokens include the reasoning tokens; Genkit counts
	// them apart.
	outputTokens := int(resp.Usage.OutputTokens)
	reasoningTokens := int(resp.Usage.OutputTokensDetails.ReasoningTokens)
	if reasoningTokens > 0 && outputTokens >= reasoningTokens {
		outputTokens -= reasoningTokens
	}
	r := &genkit.ModelResponse{
		Raw: resp.RawJSON(),
		Usage: &genkit.GenerationUsage{
			InputTokens:         int(resp.Usage.InputTokens),
			OutputTokens:        outputTokens,
			TotalTokens:         int(resp.Usage.TotalTokens),
			CachedContentTokens: int(resp.Usage.InputTokensDetails.CachedTokens),
			ThoughtsTokens:      reasoningTokens,
		},
	}

	switch resp.Status {
	case responses.ResponseStatusCompleted:
		r.FinishReason = genkit.FinishReasonStop
	case responses.ResponseStatusIncomplete:
		switch resp.IncompleteDetails.Reason {
		case "max_output_tokens":
			r.FinishReason = genkit.FinishReasonLength
		case "content_filter":
			r.FinishReason = genkit.FinishReasonBlocked
		default:
			r.FinishReason = genkit.FinishReasonOther
		}
		r.FinishMessage = resp.IncompleteDetails.Reason
	case responses.ResponseStatusFailed:
		r.FinishReason = genkit.FinishReasonFailed
		r.FinishMessage = resp.Error.Message
	case responses.ResponseStatusCancelled:
		r.FinishReason = genkit.FinishReasonInterrupted
	default:
		r.FinishReason = genkit.FinishReasonUnknown
	}

	msg := &genkit.Message{Role: genkit.RoleModel}
	for _, item := range resp.Output {
		switch v := item.AsAny().(type) {
		case responses.ResponseOutputMessage:
			for _, content := range v.Content {
				switch c := content.AsAny().(type) {
				case responses.ResponseOutputText:
					part := genkit.NewTextPart(c.Text)
					if v.ID != "" {
						// Replayed with the message's ID; see toOpenAIModelHistoryItems.
						part.Metadata = map[string]any{"id": v.ID}
					}
					msg.Content = append(msg.Content, part)
				case responses.ResponseOutputRefusal:
					r.FinishReason = genkit.FinishReasonBlocked
					r.FinishMessage = c.Refusal
				}
			}
		case responses.ResponseFunctionToolCall:
			part := genkit.NewToolRequestPart(&genkit.ToolRequest{
				Ref:   firstNonEmpty(v.CallID, v.ID),
				Name:  v.Name,
				Input: decodeJSONArg(v.Arguments),
			})
			if v.ID != "" {
				part.Metadata = map[string]any{"id": v.ID}
			}
			msg.Content = append(msg.Content, part)
		case responses.ResponseReasoningItem:
			text := make([]string, 0, len(v.Summary))
			for _, s := range v.Summary {
				text = append(text, s.Text)
			}
			// Keep an item with an empty summary too: replaying it by ID (and
			// its encrypted content) carries the reasoning to the next turn.
			if len(text) > 0 || v.ID != "" {
				part := genkit.NewReasoningPart(strings.Join(text, "\n"), nil)
				if part.Metadata == nil {
					part.Metadata = map[string]any{}
				}
				if v.ID != "" {
					part.Metadata["id"] = v.ID
				}
				if v.EncryptedContent != "" {
					part.Metadata["encrypted_content"] = v.EncryptedContent
				}
				msg.Content = append(msg.Content, part)
			}
		}
	}

	r.Message = msg
	return r, nil
}

func normalizeReasoningDelta(delta any) string {
	switch v := delta.(type) {
	case string:
		return v
	case map[string]any:
		if text, ok := v["text"].(string); ok {
			return text
		}
	case []any:
		parts := make([]string, 0, len(v))
		for _, item := range v {
			if text := normalizeReasoningDelta(item); text != "" {
				parts = append(parts, text)
			}
		}
		return strings.Join(parts, "")
	}
	return ""
}

func decodeJSONArg(raw string) any {
	var args any
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	if err := json.Unmarshal([]byte(raw), &args); err != nil {
		return map[string]any{"raw": raw}
	}
	return args
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func contentKey(itemID string, index int64) string {
	return fmt.Sprintf("%s:%d", itemID, index)
}

func summaryKey(itemID string, index int64) string {
	return fmt.Sprintf("%s:summary:%d", itemID, index)
}

// schemaAsMap converts a reflected JSON schema to the map form Genkit uses.
func schemaAsMap(s *jsonschema.Schema) map[string]any {
	b, err := json.Marshal(s)
	if err != nil {
		panic(fmt.Sprintf("marshaling config schema: %v", err))
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		panic(fmt.Sprintf("unmarshaling config schema: %v", err))
	}
	return m
}

// mapToParams decodes a JSON-shaped config into the SDK's request params.
func mapToParams(m map[string]any) (responses.ResponseNewParams, error) {
	var p responses.ResponseNewParams
	b, err := json.Marshal(m)
	if err != nil {
		return p, err
	}
	err = json.Unmarshal(b, &p)
	return p, err
}

// WrapAPIError classifies an error the OpenAI SDK returned for an HTTP
// response by the status the server reported, so retry and fallback
// middleware can tell a rate limit from a rejected request. Other errors,
// such as transport failures, pass through unclassified.
func WrapAPIError(err error) error {
	var apiErr *oa.Error
	if err == nil || !errors.As(err, &apiErr) {
		return err
	}
	return status.Errorf(status.Base(status.FromHTTPCode(apiErr.StatusCode)), "%w", err)
}

// responseError classifies a failure the API reported inside a response or a
// stream rather than as an HTTP error.
func responseError(code, message string) error {
	sentinel := status.ErrUnknown
	switch code {
	case "rate_limit_exceeded":
		sentinel = status.ErrResourceExhausted
	case "server_error", "vector_store_timeout":
		sentinel = status.ErrUnavailable
	case "invalid_prompt", "invalid_image", "invalid_image_format", "invalid_base64_image",
		"invalid_image_url", "image_too_large", "image_too_small", "image_parse_error",
		"image_content_policy_violation", "invalid_image_mode", "image_file_too_large",
		"unsupported_image_media_type", "empty_image_file", "failed_to_download_image",
		"image_file_not_found":
		sentinel = status.ErrInvalidArgument
	}
	if message == "" {
		message = "the response failed without error details"
	}
	if code == "" {
		return status.Errorf(sentinel, "openai: %s", message)
	}
	return status.Errorf(sentinel, "openai: %s: %s", code, message)
}

// strictCompatible reports whether s can be sent in strict mode once
// [schema.Strict] closes its objects. It accepts only what that handles:
// every object lists its properties, all of them required, and nesting goes
// through properties and items. An object without properties (a map, or
// any value) would be closed to {} and a boolean schema has no type, so
// either makes the schema incompatible, as do combinators and references,
// which schema.Strict doesn't walk.
func strictCompatible(s any) bool {
	m, ok := s.(map[string]any)
	if !ok {
		return false
	}
	for _, k := range []string{"$ref", "$defs", "definitions", "anyOf", "oneOf", "allOf", "not", "patternProperties", "if", "dependentSchemas"} {
		if _, ok := m[k]; ok {
			return false
		}
	}
	if ap, ok := m["additionalProperties"]; ok && ap != false {
		return false
	}
	if isType(m, "object") {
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
	if isType(m, "array") {
		items, ok := m["items"]
		if !ok || !strictCompatible(items) {
			return false
		}
	}
	if _, typed := m["type"]; !typed {
		return false
	}
	return true
}

// isType reports whether schema m's type is, or includes, t.
func isType(m map[string]any, t string) bool {
	switch v := m["type"].(type) {
	case string:
		return v == t
	case []any:
		for _, x := range v {
			if x == t {
				return true
			}
		}
	case []string:
		for _, x := range v {
			if x == t {
				return true
			}
		}
	}
	return false
}

// toolOutput is a tool's output as the function_call_output string: a string
// output as it is, anything else as JSON.
func toolOutput(resp *genkit.ToolResponse) (string, error) {
	if s, ok := resp.Output.(string); ok {
		return s, nil
	}
	b, err := json.Marshal(resp.Output)
	if err != nil {
		return "", fmt.Errorf("failed to marshal tool response output for %s: %w", resp.Ref, err)
	}
	return string(b), nil
}

// mediaContentType is a media part's content type, from the part or from its
// data: URL.
func mediaContentType(p *genkit.Part) string {
	ct := p.ContentType
	if ct == "" {
		if rest, ok := strings.CutPrefix(p.Text, "data:"); ok {
			ct, _, _ = strings.Cut(rest, ",")
		}
	}
	ct, _, _ = strings.Cut(ct, ";")
	return strings.ToLower(strings.TrimSpace(ct))
}

// fileName is a placeholder file name for an input_file of contentType; the
// API reads the file's type from its extension.
func fileName(contentType string) string {
	switch contentType {
	case "application/pdf":
		return "input.pdf"
	case "text/plain":
		return "input.txt"
	}
	if _, sub, ok := strings.Cut(contentType, "/"); ok && sub != "" {
		return "input." + sub
	}
	return "input"
}

// outputWrapped reports whether the request's JSON output schema goes out
// wrapped in an object, because OpenAI requires an object root.
func outputWrapped(input *genkit.ModelRequest) bool {
	return input.Output != nil && input.Output.Format == "json" && input.Output.Schema != nil &&
		!hasObjectRoot(input.Output.Schema)
}

// finishResponse converts resp, unwrapping a wrapped output.
func finishResponse(resp *responses.Response, input *genkit.ModelRequest) (*genkit.ModelResponse, error) {
	out, err := toGenkitResponse(resp)
	if err != nil {
		return nil, err
	}
	if outputWrapped(input) && out.Message != nil && !slices.ContainsFunc(out.Message.Content, (*genkit.Part).IsToolRequest) {
		cutOff := out.FinishReason == genkit.FinishReasonLength
		for _, p := range out.Message.Content {
			if p.IsText() {
				p.Text = unwrapText(p.Text, cutOff)
			}
		}
	}
	out.Request = input
	return out, nil
}

// failedResponseError is the error for a response whose status is failed,
// the same whether it streamed or not.
func failedResponseError(resp *responses.Response) error {
	msg := resp.Error.Message
	if msg == "" && resp.ID != "" {
		msg = "response " + resp.ID + " failed without error details"
	}
	return responseError(string(resp.Error.Code), msg)
}

// itemID is the ID of the API output item a part came from, if any.
func itemID(p *genkit.Part) string {
	id, _ := p.Metadata["id"].(string)
	return id
}

// dropUnreplayableReasoning removes reasoning items the API can't resolve:
// with store false, it keeps no items, so a reasoning item is only usable
// with its encrypted content (from include "reasoning.encrypted_content").
func dropUnreplayableReasoning(items responses.ResponseInputParam) responses.ResponseInputParam {
	out := items[:0]
	for _, it := range items {
		if it.OfReasoning != nil && !it.OfReasoning.EncryptedContent.Valid() {
			continue
		}
		out = append(out, it)
	}
	return out
}
