// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"encoding/json"
	"fmt"
	"maps"
	"reflect"
	"regexp"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
	"google.golang.org/genai"
)

const (
	// toolNameRegex validates tool names.
	toolNameRegex = "^[a-zA-Z_][a-zA-Z0-9_.-]{0,63}$"
)

// toGeminiTools translates a slice of [genkit.ToolDefinition] to a slice of [genai.Tool].
func toGeminiTools(inTools []*genkit.ToolDefinition) ([]*genai.Tool, error) {
	var outTools []*genai.Tool
	functions := []*genai.FunctionDeclaration{}

	for _, t := range inTools {
		if !validToolName(t.Name) {
			return nil, status.Errorf(status.ErrInvalidArgument, `invalid tool name: %q, must start with a letter or an underscore, must be alphanumeric, underscores, dots or dashes with a max length of 64 chars`, t.Name)
		}
		inputSchema, err := toGeminiSchema(t.InputSchema, t.InputSchema)
		if err != nil {
			return nil, err
		}
		fd := &genai.FunctionDeclaration{
			Name:        t.Name,
			Parameters:  inputSchema,
			Description: t.Description,
		}
		functions = append(functions, fd)
	}

	if len(functions) > 0 {
		outTools = append(outTools, &genai.Tool{
			FunctionDeclarations: functions,
		})
	}

	return outTools, nil
}

// toGeminiFunctionResponse converts a tool response to a Gemini function
// response part. function_response.parts takes only inline and file data, so
// media Gemini accepts there goes as parts and the rest of the content (text,
// text/* data URLs, resources, unsupported media) is folded into the JSON
// response as text. No content fails the request or is dropped silently.
func toGeminiFunctionResponse(tr *genkit.ToolResponse) (*genai.Part, error) {
	if tr == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "tool response part has no tool response")
	}
	parts, text, err := toGeminiToolResponseContent(tr.Content)
	if err != nil {
		return nil, err
	}
	response := toGeminiFunctionResponseObject(tr, text)
	if len(parts) == 0 {
		return genai.NewPartFromFunctionResponse(tr.Name, response), nil
	}
	return genai.NewPartFromFunctionResponseWithParts(tr.Name, response, parts), nil
}

// toGeminiFunctionResponseObject builds the JSON response of a function
// response. A map output is the response as is; any other output is wrapped
// as {"name", "content"}. Folded content text goes under "text": next to the
// keys of a map output, or in the wrapper when the map already has a "text"
// key.
func toGeminiFunctionResponseObject(tr *genkit.ToolResponse, text []string) map[string]any {
	m, isMap := tr.Output.(map[string]any)
	if isMap && len(text) == 0 {
		return m
	}
	joined := strings.Join(text, "\n")
	if _, taken := m["text"]; isMap && !taken {
		m = maps.Clone(m)
		m["text"] = joined
		return m
	}
	response := map[string]any{"name": tr.Name}
	if tr.Output != nil {
		response["content"] = tr.Output
	}
	if len(text) > 0 {
		response["text"] = joined
	}
	return response
}

// toGeminiToolResponseContent splits a tool response's content into the
// parts Gemini takes in function_response.parts and the text to fold into the
// JSON response, in content order.
func toGeminiToolResponseContent(content []*genkit.Part) ([]*genai.FunctionResponsePart, []string, error) {
	var parts []*genai.FunctionResponsePart
	var text []string
	for _, p := range content {
		switch {
		case p == nil:
		case p.IsText():
			text = append(text, p.Text)
		case p.IsMedia() && p.Media != nil:
			inline := p.Media.IsInline()
			mimeType := toolContentMIMEType(p.Media.ContentType, p.Media.URL)
			switch {
			case inline && strings.HasPrefix(mimeType, "text/") && mimeType != "text/csv":
				if _, data, err := p.Media.Bytes(); err == nil {
					text = append(text, string(data))
				} else {
					text = append(text, decodeDataURLText(p.Media.URL))
				}
			case !isGeminiToolResultMIMEType(mimeType):
				text = append(text, fmt.Sprintf("[%s content omitted: not supported by the model]", mimeType))
			case inline:
				contentType, data, err := p.Media.Bytes()
				if err != nil {
					return nil, nil, status.Errorf(status.ErrInvalidArgument, "tool response content: %v", err)
				}
				parts = append(parts, genai.NewFunctionResponsePartFromBytes(data, contentType))
			default:
				// Gemini fetches the URL itself. The plugin does not download
				// it, as a tool's URL may point anywhere the app can reach.
				parts = append(parts, genai.NewFunctionResponsePartFromURI(p.Media.URL, p.Media.ContentType))
			}
		case p.IsData() && strings.HasPrefix(p.DataString(), "data:"):
			url := p.DataString()
			mimeType := toolContentMIMEType("", url)
			switch {
			case strings.HasPrefix(mimeType, "text/") && mimeType != "text/csv":
				text = append(text, decodeDataURLText(url))
			case !isGeminiToolResultMIMEType(mimeType):
				text = append(text, fmt.Sprintf("[%s content omitted: not supported by the model]", mimeType))
			default:
				contentType, data, err := p.InlineData()
				if err != nil {
					return nil, nil, status.Errorf(status.ErrInvalidArgument, "tool response content: %v", err)
				}
				parts = append(parts, genai.NewFunctionResponsePartFromBytes(data, contentType))
			}
		case p.IsData():
			text = append(text, p.DataString())
		case p.IsResource():
			text = append(text, "Resource: "+p.Resource.URI)
		default:
			b, err := json.Marshal(p)
			if err != nil {
				return nil, nil, status.Errorf(status.ErrInvalidArgument, "tool response content: %v", err)
			}
			text = append(text, string(b))
		}
	}
	return parts, text, nil
}

// toolContentMIMEType returns the bare, lowercase MIME type of tool response
// media: contentType if set, else the type a data URL names. A data URL that
// names none is text/plain (RFC 2397). Other URLs without a contentType have
// an unknown type, returned as "".
func toolContentMIMEType(contentType, url string) string {
	mimeType := contentType
	if mimeType == "" {
		if rest, ok := strings.CutPrefix(url, "data:"); ok {
			mimeType, _, _ = strings.Cut(rest, ",")
			mimeType, _, _ = strings.Cut(mimeType, ";")
			if strings.TrimSpace(mimeType) == "" {
				mimeType = "text/plain"
			}
		}
	}
	mimeType, _, _ = strings.Cut(mimeType, ";")
	return strings.ToLower(strings.TrimSpace(mimeType))
}

// isGeminiToolResultMIMEType reports whether Gemini accepts a media type in
// function_response.parts. An unknown type ("") is passed through and left to
// the API.
func isGeminiToolResultMIMEType(mimeType string) bool {
	switch {
	case mimeType == "",
		strings.HasPrefix(mimeType, "image/"),
		strings.HasPrefix(mimeType, "audio/"),
		strings.HasPrefix(mimeType, "video/"),
		strings.HasPrefix(mimeType, "text/"):
		return true
	}
	return isGeminiDocumentMIMEType(mimeType)
}

// isGeminiDocumentMIMEType reports whether mimeType is a document type Gemini
// accepts in function results: PDF, CSV and Office or OpenDocument files.
func isGeminiDocumentMIMEType(mimeType string) bool {
	switch mimeType {
	case "application/pdf", "text/csv", "application/msword", "application/vnd.ms-excel", "application/vnd.ms-powerpoint":
		return true
	}
	return strings.HasPrefix(mimeType, "application/vnd.openxmlformats-officedocument.") ||
		strings.HasPrefix(mimeType, "application/vnd.oasis.opendocument.")
}

// decodeDataURLText returns the text of a data URL. A malformed URL yields its
// raw payload rather than failing the request.
func decodeDataURLText(url string) string {
	_, data, err := genkit.ParseDataURL(url)
	if err != nil {
		_, payload, _ := strings.Cut(url, ",")
		return payload
	}
	return string(data)
}

// mergeTools consolidates all FunctionDeclarations into a single Tool
// while preserving non-function tools (Retrieval, GoogleSearch, CodeExecution, etc.)
func mergeTools(ts []*genai.Tool) []*genai.Tool {
	var decls []*genai.FunctionDeclaration
	var out []*genai.Tool

	for _, t := range ts {
		if t == nil {
			continue
		}
		if len(t.FunctionDeclarations) == 0 {
			out = append(out, t)
			continue
		}
		decls = append(decls, t.FunctionDeclarations...)
		if cpy := cloneToolWithoutFunctions(t); cpy != nil && !reflect.ValueOf(*cpy).IsZero() {
			out = append(out, cpy)
		}
	}

	if len(decls) > 0 {
		out = append([]*genai.Tool{{FunctionDeclarations: decls}}, out...)
	}
	return out
}

func cloneToolWithoutFunctions(t *genai.Tool) *genai.Tool {
	if t == nil {
		return nil
	}
	clone := *t
	clone.FunctionDeclarations = nil
	return &clone
}

// toGeminiToolChoice translates tool choice settings to Gemini tool config.
func toGeminiToolChoice(toolConfig *genai.ToolConfig, toolChoice genkit.ToolChoice, tools []*genkit.ToolDefinition) (*genai.ToolConfig, error) {
	var mode genai.FunctionCallingConfigMode
	switch toolChoice {
	case "":
		// No ToolChoice was set; leave whatever ToolConfig the user supplied
		// via config alone so RetrievalConfig and IncludeServerSideToolInvocations
		// survive instead of being clobbered to nil.
		return toolConfig, nil
	case genkit.ToolChoiceAuto:
		mode = genai.FunctionCallingConfigModeAuto
	case genkit.ToolChoiceRequired:
		mode = genai.FunctionCallingConfigModeAny
	case genkit.ToolChoiceNone:
		mode = genai.FunctionCallingConfigModeNone
	default:
		return nil, status.Errorf(status.ErrInvalidArgument, "tool choice mode %q not supported", toolChoice)
	}

	var toolNames []string
	// Per docs, only set AllowedToolNames with mode set to ANY.
	if mode == genai.FunctionCallingConfigModeAny {
		for _, t := range tools {
			toolNames = append(toolNames, t.Name)
		}
	}

	// If a config already exists, add the calling mode to a clone of it. The
	// caller's ToolConfig rides the request's shallow config copy, so amending
	// it in place would write this request's mode and allowed names into a
	// config hoisted into a package var or a ModelRef, and race with any
	// concurrent request sharing it.
	if toolConfig != nil {
		clone := *toolConfig
		clone.FunctionCallingConfig = &genai.FunctionCallingConfig{
			Mode:                 mode,
			AllowedFunctionNames: toolNames,
		}
		return &clone, nil
	}

	return &genai.ToolConfig{
		FunctionCallingConfig: &genai.FunctionCallingConfig{
			Mode:                 mode,
			AllowedFunctionNames: toolNames,
		},
	}, nil
}

var toolNameRegexCompiled = regexp.MustCompile(toolNameRegex)

// validToolName checks whether the provided tool name matches the
// following criteria:
// - Start with a letter or an underscore
// - Must be alphanumeric and can include underscores, dots or dashes
// - Maximum length of 64 chars
func validToolName(n string) bool {
	return toolNameRegexCompiled.MatchString(n)
}
