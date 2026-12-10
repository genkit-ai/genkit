// Copyright 2024 Google LLC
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

package genkit

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
)

const (
	// OutputFormatText is the default format.
	OutputFormatText string = "text"
	// OutputFormatJSON is the format for JSON content (default when an output schema is provided).
	// For streaming, each chunk represents the full object received up to that point.
	OutputFormatJSON string = "json"
	// OutputFormatJSONL is the format for JSONL content.
	//
	// For streaming, each chunk carries the objects whose line finished since
	// the last chunk. A line still being written is held back until it parses,
	// so no object is ever handed over incomplete or handed over twice.
	OutputFormatJSONL string = "jsonl"
	// OutputFormatMedia is the format for media content.
	OutputFormatMedia string = "media"
	// OutputFormatArray is the format for array content.
	//
	// For streaming, each chunk carries the elements that finished since the
	// last chunk. An element still being written is held back until it parses,
	// so no element is ever handed over incomplete or handed over twice.
	OutputFormatArray string = "array"
	// OutputFormatEnum is the format for enum content.
	// The value must be a string.
	OutputFormatEnum string = "enum"
)

// quoteStripper removes the single and double quotes models sometimes wrap enum
// values in. It runs on every streamed chunk, so it is built once here rather
// than per call.
var quoteStripper = strings.NewReplacer("'", "", `"`, "")

// defaultFormats are automatically registered on Genkit init.
var defaultFormats = []Formatter{
	textFormatter{},
	jsonFormatter{},
	jsonlFormatter{},
	mediaFormatter{},
	arrayFormatter{},
	enumFormatter{},
}

// Formatter defines an output format for model responses (see
// [Genkit.RegisterFormatters] and [WithOutputFormat]).
type Formatter interface {
	// Name returns the name of the formatter.
	Name() string
	// Handler returns the handler for the formatter.
	Handler(schema map[string]any) (FormatHandler, error)
}

// FormatHandler parses a model's output in one format. [Formatter.Handler]
// creates one for each request, so a handler may keep state across the
// chunks of a stream. Parsing never changes the message or chunk it reads.
type FormatHandler interface {
	// Instructions returns the format instructions to add to the prompt, or ""
	// for none.
	Instructions() string
	// Config returns the output config for the model request.
	Config() ModelOutputConfig
	// ParseMessage parses a complete message into the output value that
	// [ModelResponse.OutputAs] returns. An error means the message does not hold
	// valid output, and generation reports it as invalid output.
	ParseMessage(message *Message) (any, error)
	// ParseChunk parses the output streamed so far, which
	// [ModelResponseChunk.OutputAs] returns, or nil if nothing can be parsed
	// yet. The handler accumulates chunks itself and starts again when a
	// chunk's Index changes.
	ParseChunk(chunk *ModelResponseChunk) (any, error)
}

// configureFormats registers default formats on g.
func configureFormats(g *Genkit) {
	g.RegisterFormatters(defaultFormats...)
}

// RegisterFormatters registers each [Formatter] under the name returned by its Name
// method. Formatters control how model responses are structured and parsed.
//
// Formatters can be used with [WithOutputFormat] to inject specific formatting
// instructions into prompts and to parse the model response into the desired
// output. Parsing reads the response and never changes it.
//
// Built-in formatters registered during [Init]:
//   - "text": Plain text output (default if no format or schema is specified)
//   - "json": Structured JSON output (default when an output schema is provided)
//   - "jsonl": JSON Lines format for streaming sequences of JSON objects
//   - "media": Media output (images, audio, video)
//   - "array": JSON array format for streaming array elements
//   - "enum": Single string constrained to a set of enum values
//
// Example:
//
//	// Define a custom formatter
//	type csvFormatter struct{}
//	func (f csvFormatter) Name() string { return "csv" }
//	func (f csvFormatter) Handler(schema map[string]any) (genkit.FormatHandler, error) {
//		// Implementation details...
//	}
//
//	// Register the formatter
//	g.RegisterFormatters(csvFormatter{})
//
//	// Use the formatter in a generation request
//	resp, err := g.Generate(ctx,
//		genkit.WithPrompt("List 3 countries and their capitals"),
//		genkit.WithOutputFormat("csv"), // Use the custom formatter
//	)
//
// It panics if a format with that name is already registered, which
// includes the built-in formats registered during [Init], so a format
// cannot be replaced once registered.
func (g *Genkit) RegisterFormatters(formatters ...Formatter) {
	for _, f := range formatters {
		g.reg.registerValue("/format/"+f.Name(), f)
	}
}

// LookupFormatter returns the [Formatter] registered under name (or full
// "/format/<name>" key), or nil if none is registered.
func (g *Genkit) LookupFormatter(name string) Formatter {
	bare, ok := base.NormalizeLookupName(name, "format")
	if !ok {
		return nil
	}
	v := g.reg.lookupValue("/format/" + bare)
	if v == nil {
		return nil
	}
	f, _ := v.(Formatter)
	return f
}

// resolveFormat returns a [Formatter], either a default one or one from g.
func resolveFormat(g *Genkit, schema map[string]any, format string) (Formatter, error) {
	if format == "" {
		if schema != nil {
			format = OutputFormatJSON
		} else {
			format = OutputFormatText
		}
	}
	if f := g.LookupFormatter(format); f != nil {
		return f, nil
	}
	return nil, status.Errorf(status.ErrInvalidArgument, "output format %q is invalid", format)
}

// partPurposeKey is the part metadata key that records why the framework
// added a part; partPurposeOutput marks injected output instructions (see
// [Part.IsOutputInstructions]).
const (
	partPurposeKey    = "purpose"
	partPurposeOutput = "output"
)

// injectInstructions looks through the messages and injects formatting directives
func injectInstructions(messages []*Message, instructions string) []*Message {
	if instructions == "" {
		return messages
	}

	// bail out if an output part is already present
	for _, m := range messages {
		if slices.ContainsFunc(m.Content, (*Part).IsOutputInstructions) {
			return messages
		}
	}

	part := NewTextPart(instructions)
	part.Metadata = map[string]any{partPurposeKey: partPurposeOutput}

	targetIndex := -1

	// First try to find a system message
	for i, m := range messages {
		if m.Role == RoleSystem {
			targetIndex = i
			break
		}
	}

	// If no system message, find the last user message
	if targetIndex == -1 {
		for i := len(messages) - 1; i >= 0; i-- {
			if messages[i].Role == RoleUser {
				targetIndex = i
				break
			}
		}
	}

	if targetIndex == -1 {
		return messages
	}

	// Copy the target message and both slices so the caller's messages are never
	// mutated in place. Callers reuse their message slice across turns, so an
	// in-place append would leak the instructions into stored history.
	target := *messages[targetIndex]
	target.Content = append(slices.Clone(target.Content), part)
	out := slices.Clone(messages)
	out[targetIndex] = &target

	return out
}

// Every handler carries the same three things: the instructions it embeds in
// the prompt, the output config it puts on the request, and the text streamed
// so far for the turn it is parsing. baseHandler holds all three so a handler
// is only its own parsing.
type baseHandler struct {
	instructions string
	config       ModelOutputConfig
	text         string // Text accumulated for the current turn.
	index        int    // Index of that turn.
	cursor       int    // How much of text has already been emitted.
}

// Instructions returns the instructions for the formatter.
func (h *baseHandler) Instructions() string { return h.instructions }

// Config returns the output config for the formatter.
func (h *baseHandler) Config() ModelOutputConfig { return h.config }

// accumulate appends chunk's text to the turn in progress and returns the text
// so far. A chunk from a new turn resets the state first: a handler instance
// spans the whole request, and a tool loop starts a fresh message each turn.
func (h *baseHandler) accumulate(chunk *ModelResponseChunk) string {
	if chunk.Index != h.index {
		h.text, h.index, h.cursor = "", chunk.Index, 0
	}
	for _, part := range chunk.Content {
		if part.IsText() {
			h.text += part.Text
		}
	}
	return h.text
}

type textFormatter struct{}

// Name returns the name of the formatter.
func (t textFormatter) Name() string {
	return OutputFormatText
}

// Handler returns a new formatter handler for the given schema.
func (t textFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	return &textHandler{baseHandler{config: ModelOutputConfig{ContentType: "text/plain"}}}, nil
}

type textHandler struct{ baseHandler }

// ParseMessage parses the final message and returns the text content.
func (t *textHandler) ParseMessage(m *Message) (any, error) {
	return m.Text(), nil
}

// ParseChunk processes a streaming chunk and returns parsed output.
func (t *textHandler) ParseChunk(chunk *ModelResponseChunk) (any, error) {
	return t.accumulate(chunk), nil
}

type mediaFormatter struct{}

// Name returns the name of the formatter.
func (m mediaFormatter) Name() string {
	return OutputFormatMedia
}

// Handler returns a new formatter handler for media output.
func (m mediaFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	return &mediaHandler{baseHandler{config: ModelOutputConfig{Format: OutputFormatMedia}}}, nil
}

type mediaHandler struct{ baseHandler }

// ParseMessage returns the first media URL or data URI in msg, or an
// invalid-output error if msg contains no media part.
func (m *mediaHandler) ParseMessage(msg *Message) (any, error) {
	if parts := msg.MediaParts(); len(parts) > 0 && parts[0].Media != nil {
		if media := parts[0].Media.DataURL(); media != "" {
			return media, nil
		}
	}
	return nil, status.Errorf(status.ErrInvalidOutput, "expected media output, got none")
}

// ParseChunk returns the chunk's first media URL or data URI, or nil if none.
func (m *mediaHandler) ParseChunk(chunk *ModelResponseChunk) (any, error) {
	if parts := chunk.MediaParts(); len(parts) > 0 && parts[0].Media != nil {
		if media := parts[0].Media.DataURL(); media != "" {
			return media, nil
		}
	}
	return nil, nil
}

type jsonFormatter struct{}

// Name returns the name of the formatter.
func (j jsonFormatter) Name() string {
	return OutputFormatJSON
}

// Handler returns a new formatter handler for the given schema.
func (j jsonFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	var instructions string
	if schema != nil {
		jsonBytes, err := json.Marshal(schema)
		if err != nil {
			return nil, status.Errorf(status.ErrInvalidSchema, "marshalling schema to JSON: %w", err)
		}

		instructions = fmt.Sprintf("Output should be in JSON format and conform to the following schema:\n\n```%s```", string(jsonBytes))
	}

	return &jsonHandler{baseHandler{
		instructions: instructions,
		config: ModelOutputConfig{
			Constrained: true,
			Format:      OutputFormatJSON,
			Schema:      schema,
			ContentType: "application/json",
		},
	}}, nil
}

// jsonHandler is a handler for the JSON formatter.
type jsonHandler struct{ baseHandler }

// ParseMessage parses the final message and returns the parsed JSON value.
func (j *jsonHandler) ParseMessage(m *Message) (any, error) {
	result, err := j.parseJSON(m.Text(), hasScalarRoot(j.config.Schema))
	if err != nil {
		return nil, err
	}

	if j.config.Schema != nil {
		if err := base.ValidateValue(result, j.config.Schema); err != nil {
			return nil, err
		}
	}

	return result, nil
}

// ParseChunk processes a streaming chunk and returns parsed output.
//
// A scalar schema root is held back until the final message: any prefix of a
// number is itself a number, so a partial scalar cannot be told from a whole one.
func (j *jsonHandler) ParseChunk(chunk *ModelResponseChunk) (any, error) {
	return j.parseJSON(j.accumulate(chunk), false)
}

// parseJSON is the shared parsing logic used by both ParseMessage and ParseChunk.
// With scalar set, text holding no object or array is parsed as one JSON value.
func (j *jsonHandler) parseJSON(text string, scalar bool) (any, error) {
	if text == "" {
		return nil, nil
	}

	extracted := base.ExtractJSONFromMarkdown(text)
	if extracted == "" {
		return nil, nil
	}

	result, err := base.ExtractJSON(extracted)
	if err != nil {
		return nil, nil
	}
	if result == nil && scalar {
		// A scalar schema root has no object or array to extract, so try the whole text.
		var value any
		if json.Unmarshal([]byte(extracted), &value) == nil {
			return value, nil
		}
	}

	return result, nil
}

// hasScalarRoot reports whether schema's root is a number, boolean or string
// (enums included) rather than an object or array. A nil schema, or a root with no type
// (such as a $ref), is not treated as scalar.
func hasScalarRoot(schema map[string]any) bool {
	switch t := schema["type"].(type) {
	case string:
		return t != "object" && t != "array"
	case []any:
		for _, v := range t {
			if v == "object" || v == "array" {
				return false
			}
		}
		return len(t) > 0
	case []string:
		return len(t) > 0 && !slices.Contains(t, "object") && !slices.Contains(t, "array")
	}
	return false
}

type jsonlFormatter struct{}

// Name returns the name of the formatter.
func (j jsonlFormatter) Name() string {
	return OutputFormatJSONL
}

// Handler returns a new formatter handler for the given schema.
func (j jsonlFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	if schema == nil || !base.ValidateIsJSONArray(schema) {
		return nil, status.Errorf(status.ErrInvalidSchema, "schema must be an array of objects for JSONL format")
	}

	jsonBytes, err := json.Marshal(schema["items"])
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "marshalling schema to JSONL: %w", err)
	}

	instructions := fmt.Sprintf("Output should be JSONL format, a sequence of JSON objects (one per line) separated by a newline '\\n' character. Each line should be a JSON object conforming to the following schema:\n\n```%s```", string(jsonBytes))

	return &jsonlHandler{baseHandler{
		instructions: instructions,
		config: ModelOutputConfig{
			Format:      OutputFormatJSONL,
			Schema:      schema,
			ContentType: "application/jsonl",
		},
	}}, nil
}

type jsonlHandler struct{ baseHandler }

// ParseMessage parses the final message and returns the parsed array of objects.
func (j *jsonlHandler) ParseMessage(m *Message) (any, error) {
	text := m.Text()
	result, _, err := j.parseJSONL(text, 0, false)
	if err != nil {
		return nil, err
	}

	if j.config.Schema != nil {
		if err := base.ValidateValue(result, j.config.Schema); err != nil {
			return nil, err
		}
	}

	return result, nil
}

// ParseChunk processes a streaming chunk and returns parsed output.
func (j *jsonlHandler) ParseChunk(chunk *ModelResponseChunk) (any, error) {
	items, cursor, err := j.parseJSONL(j.accumulate(chunk), j.cursor, true)
	if err != nil {
		return nil, err
	}
	j.cursor = cursor
	if len(items) == 0 {
		return nil, nil
	}
	return items, nil
}

// parseJSONL parses JSONL starting from the cursor position.
// Returns the parsed items, the new cursor position, and any error.
//
// streaming says the text is a turn in progress, so a trailing line that does
// not parse is a line still being written rather than malformed output.
func (j *jsonlHandler) parseJSONL(text string, cursor int, streaming bool) ([]any, int, error) {
	if text == "" || cursor >= len(text) {
		return nil, cursor, nil
	}

	results := []any{}
	remaining := text[cursor:]
	lines := strings.Split(remaining, "\n")
	currentPos := cursor

	for i, line := range lines {
		isLastLine := i == len(lines)-1
		lineLen := len(line)
		trimmed := strings.TrimSpace(line)

		if strings.HasPrefix(trimmed, "{") {
			var result any
			err := json.Unmarshal([]byte(trimmed), &result)
			if err != nil {
				if streaming && isLastLine {
					// The line is still being written. Leave the cursor where it
					// is and hand nothing over: the next chunk parses the line
					// once it is whole, so an item reaches the caller complete
					// and only once.
					break
				}
				return nil, cursor, status.Errorf(status.ErrInvalidOutput, "invalid JSON on line %d: %w", i+1, err)
			}
			if result != nil {
				results = append(results, result)
			}
			if isLastLine {
				// The line parsed as a complete object even though its
				// terminating newline has not arrived yet. Consume it now, or
				// the next chunk re-parses and re-emits the same object.
				currentPos += lineLen
			}
		}

		if !isLastLine {
			currentPos += lineLen + 1 // +1 for newline
		}
	}

	return results, currentPos, nil
}

type arrayFormatter struct{}

// Name returns the name of the formatter.
func (a arrayFormatter) Name() string {
	return OutputFormatArray
}

// Handler returns a new formatter handler for the given schema.
func (a arrayFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	if schema == nil || !base.ValidateIsJSONArray(schema) {
		return nil, status.Errorf(status.ErrInvalidSchema, "schema must be an array for array format")
	}

	jsonBytes, err := json.Marshal(schema["items"])
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "marshalling schema to JSON: %w", err)
	}
	instructions := fmt.Sprintf("Output should be a JSON array conforming to the following schema:\n\n```%s```", string(jsonBytes))

	return &arrayHandler{baseHandler{
		instructions: instructions,
		config: ModelOutputConfig{
			Constrained: true,
			Format:      OutputFormatArray,
			Schema:      schema,
			ContentType: "application/json",
		},
	}}, nil
}

type arrayHandler struct{ baseHandler }

// ParseMessage parses the final message and returns the parsed array.
func (a *arrayHandler) ParseMessage(m *Message) (any, error) {
	extracted := base.ExtractJSONFromMarkdown(m.Text())
	arrayStart := strings.IndexAny(extracted, "{[")
	if arrayStart == -1 || extracted[arrayStart] != '[' {
		return nil, status.Errorf(status.ErrInvalidOutput, "no JSON array found in message")
	}

	var items []any
	dec := json.NewDecoder(strings.NewReader(extracted[arrayStart:]))
	if err := dec.Decode(&items); err != nil {
		return nil, status.Errorf(status.ErrInvalidOutput, "invalid JSON array: %w", err)
	}
	if items == nil {
		items = []any{}
	}

	if a.config.Schema != nil {
		if err := base.ValidateValue(items, a.config.Schema); err != nil {
			return nil, err
		}
	}

	return items, nil
}

// ParseChunk processes a streaming chunk and returns parsed output.
func (a *arrayHandler) ParseChunk(chunk *ModelResponseChunk) (any, error) {
	result := base.ExtractItems(a.accumulate(chunk), a.cursor)
	a.cursor = result.Cursor
	if len(result.Items) == 0 {
		return nil, nil
	}
	return result.Items, nil
}

type enumFormatter struct{}

// Name returns the name of the formatter.
func (e enumFormatter) Name() string {
	return OutputFormatEnum
}

// Handler returns a new formatter handler for the given schema.
func (e enumFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	enums := objectEnums(schema)
	if schema == nil || len(enums) == 0 {
		return nil, status.Errorf(status.ErrInvalidSchema, "schema must be an object with an 'enum' property for enum format")
	}

	instructions := fmt.Sprintf("Output should be ONLY one of the following enum values. Do not output any additional information or add quotes.\n\n```%s```", strings.Join(enums, "\n"))

	return &enumHandler{
		baseHandler: baseHandler{
			instructions: instructions,
			config: ModelOutputConfig{
				Constrained: true,
				Format:      OutputFormatEnum,
				Schema:      schema,
				ContentType: "text/enum",
			},
		},
		enums: enums,
	}, nil
}

type enumHandler struct {
	baseHandler
	enums []string
}

// ParseMessage parses the final message and returns the enum value.
func (e *enumHandler) ParseMessage(m *Message) (any, error) {
	return e.parseEnum(m.Text())
}

// ParseChunk processes a streaming chunk and returns parsed output.
func (e *enumHandler) ParseChunk(chunk *ModelResponseChunk) (any, error) {
	// Ignore the error: a partial stream is not yet a whole enum value.
	enum, err := e.parseEnum(e.accumulate(chunk))
	if err != nil {
		return nil, nil
	}
	return enum, nil
}

// Get enum strings from json schema.
// Supports both top-level enum (e.g. {"type": "string", "enum": ["a", "b"]})
// and nested property enum (e.g. {"properties": {"value": {"enum": ["a", "b"]}}}).
func objectEnums(schema map[string]any) []string {
	if enums := extractEnumStrings(schema["enum"]); len(enums) > 0 {
		return enums
	}

	if properties, ok := schema["properties"].(map[string]any); ok {
		for _, propValue := range properties {
			if propMap, ok := propValue.(map[string]any); ok {
				if enums := extractEnumStrings(propMap["enum"]); len(enums) > 0 {
					return enums
				}
			}
		}
	}

	return nil
}

// Extracts string values from an enum field, supporting both []any (from JSON) and []string (from Go code).
func extractEnumStrings(v any) []string {
	if v == nil {
		return nil
	}

	if strs, ok := v.([]string); ok {
		return strs
	}

	if slice, ok := v.([]any); ok {
		enums := make([]string, 0, len(slice))
		for _, val := range slice {
			if s, ok := val.(string); ok {
				enums = append(enums, s)
			}
		}
		return enums
	}

	return nil
}

// parseEnum is the shared parsing logic used by both ParseMessage and ParseChunk.
func (e *enumHandler) parseEnum(text string) (string, error) {
	if text == "" {
		return "", status.Errorf(status.ErrInvalidOutput, "message has no enum value, want one of: %s", strings.Join(e.enums, ", "))
	}

	trimmed := strings.TrimSpace(quoteStripper.Replace(text))

	if !slices.Contains(e.enums, trimmed) {
		return "", status.Errorf(status.ErrInvalidOutput, "message %s not in list of valid enums: %s", trimmed, strings.Join(e.enums, ", "))
	}

	return trimmed, nil
}
