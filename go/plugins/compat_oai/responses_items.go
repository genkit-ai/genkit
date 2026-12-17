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
	"bytes"
	"cmp"
	"encoding/base64"
	"encoding/json"
	"maps"
	"strings"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go/packages/param"
	"github.com/openai/openai-go/responses"
)

// Output items are handled as open records (map[string]any) rather than the
// SDK's types: the pinned SDK lags the API (no phase, no newer item types),
// and every field the plugin does not name has to survive a round trip.
//
// A part made from an output item keeps that item, without the part's own
// content, at part.Metadata["openai"]["item"]: the envelope. Replay rebuilds
// the item from the envelope and the part's current content, so ids,
// encrypted reasoning and phase survive while edits to the content are sent.
// Citations of a text part are at part.Metadata["openai"]["annotations"]. A
// model message keeps the response's id and the request's store value at
// message.Metadata["openai"]["responseId"] and ["stored"]. The envelope is
// opaque: its shape follows the API.

// callerActionItemTypes are output items that ask the caller to act. Genkit
// cannot answer them, so they fail rather than being dropped.
var callerActionItemTypes = map[string]bool{
	"computer_call":        true,
	"local_shell_call":     true,
	"shell_call":           true,
	"apply_patch_call":     true,
	"mcp_approval_request": true,
	"custom_tool_call":     true,
}

// idRequiredItemTypes are output items the API rejects without their id, so
// replay keeps it even where it drops other ids, and leaves out a repeat.
var idRequiredItemTypes = map[string]bool{
	"code_interpreter_call": true,
	"file_search_call":      true,
	"image_generation_call": true,
}

// inputOnlyItemTypes are items that carry what the caller sends, not what
// the model produced. A model message never replays them.
var inputOnlyItemTypes = map[string]bool{
	"function_call_output":    true,
	"custom_tool_call_output": true,
	"computer_call_output":    true,
	"local_shell_call_output": true,
	"shell_call_output":       true,
	"apply_patch_call_output": true,
	"mcp_approval_response":   true,
	"item_reference":          true,
	"compaction_trigger":      true,
	"configuration_update":    true,
	// Input content, which is never an item of its own.
	"input_text":  true,
	"input_image": true,
	"input_file":  true,
	"input_audio": true,
}

// without returns a copy of item without keys.
func without(item map[string]any, keys ...string) map[string]any {
	c := maps.Clone(item)
	for _, k := range keys {
		delete(c, k)
	}
	return c
}

// withItem sets part's openai metadata to the envelope item, and the
// annotations when there are any.
func withItem(part *genkit.Part, item map[string]any, annotations []any) *genkit.Part {
	meta := map[string]any{"item": item}
	if len(annotations) > 0 {
		meta["annotations"] = annotations
	}
	if part.Metadata == nil {
		part.Metadata = map[string]any{}
	}
	part.Metadata["openai"] = meta
	return part
}

// carrierPart is a custom part that carries an item with no Genkit
// equivalent.
func carrierPart(item map[string]any) *genkit.Part {
	typ, _ := item["type"].(string)
	return withItem(genkit.NewCustomPart(map[string]any{"openai": map[string]any{"type": typ}}), item, nil)
}

// rawItem decodes an output item as an open record.
func rawItem(raw string) (map[string]any, error) {
	// Numbers decode exactly: integers as int64, the rest as float64. Not
	// json.Number, which the SDK's encoder would send back as a string.
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	var item map[string]any
	if err := dec.Decode(&item); err != nil {
		return nil, status.Errorf(status.ErrInternal, "decoding an OpenAI Responses API output item: %w", err)
	}
	if item == nil {
		return nil, status.Errorf(status.ErrInternal, "decoding an OpenAI Responses API output item: got null")
	}
	return exactNumbers(item).(map[string]any), nil
}

// exactNumbers replaces the json.Number values in v with int64, for an
// integer that fits, else float64.
func exactNumbers(v any) any {
	switch t := v.(type) {
	case json.Number:
		if i, err := t.Int64(); err == nil {
			return i
		}
		f, _ := t.Float64()
		return f
	case map[string]any:
		for k, e := range t {
			t[k] = exactNumbers(e)
		}
	case []any:
		for i, e := range t {
			t[i] = exactNumbers(e)
		}
	}
	return v
}

// fromOutputItem converts one output item to Genkit parts, each keeping its
// envelope. It returns the refusal a message item holds, if any. A function
// call from a response that did not complete (incomplete) becomes a custom
// part, not a tool request. Items that ask the caller to act fail as
// Unimplemented.
func fromOutputItem(item map[string]any, incomplete bool) ([]*genkit.Part, []string, error) {
	typ, _ := item["type"].(string)
	switch typ {
	case "message":
		var parts []*genkit.Part
		var refusals []string
		base := without(item, "content")
		content, _ := item["content"].([]any)
		for _, e := range content {
			entry, ok := e.(map[string]any)
			if !ok {
				continue
			}
			env := maps.Clone(base)
			switch entry["type"] {
			case "refusal":
				r, _ := entry["refusal"].(string)
				refusals = append(refusals, r)
			case "output_text":
				text, _ := entry["text"].(string)
				annotations, _ := entry["annotations"].([]any)
				env["content"] = []any{without(entry, "text", "annotations")}
				parts = append(parts, withItem(genkit.NewTextPart(text), env, annotations))
			default:
				env["content"] = []any{entry}
				parts = append(parts, withItem(genkit.NewCustomPart(map[string]any{"openai": map[string]any{"type": "message"}}), env, nil))
			}
		}
		return parts, refusals, nil
	case "reasoning":
		summary, _ := item["summary"].([]any)
		if len(summary) == 0 {
			env := maps.Clone(item)
			env["summary"] = []any{}
			return []*genkit.Part{carrierPart(env)}, nil, nil
		}
		base := without(item, "summary")
		var parts []*genkit.Part
		for _, e := range summary {
			entry, ok := e.(map[string]any)
			if !ok {
				continue
			}
			text, _ := entry["text"].(string)
			env := maps.Clone(base)
			env["summary"] = []any{without(entry, "text")}
			parts = append(parts, withItem(genkit.NewReasoningPart(text, nil), env, nil))
		}
		return parts, nil, nil
	case "function_call":
		st, _ := item["status"].(string)
		var input any
		if !incomplete && (st == "" || st == "completed") {
			input = functionCallInput(item)
		}
		// Genkit runs every tool request, so a cut-off call must not become one.
		if input == nil {
			return []*genkit.Part{carrierPart(item)}, nil, nil
		}
		name, _ := item["name"].(string)
		callID, _ := item["call_id"].(string)
		part := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: name, Ref: callID, Input: input})
		return []*genkit.Part{withItem(part, without(item, "name", "arguments"), nil)}, nil, nil
	case "image_generation_call":
		if result, _ := item["result"].(string); result != "" {
			return []*genkit.Part{imagePart(item)}, nil, nil
		}
		return []*genkit.Part{carrierPart(item)}, nil, nil
	}
	if callerActionItemTypes[typ] {
		return nil, nil, status.Errorf(status.ErrUnimplemented, "the plugin cannot handle OpenAI Responses API %q output items: they need an action from the caller", typ)
	}
	return []*genkit.Part{carrierPart(item)}, nil, nil
}

// functionCallInput is the parsed arguments of a function call item, or nil
// if they are not JSON. Empty arguments, or null, are no arguments.
func functionCallInput(item map[string]any) any {
	args, _ := item["arguments"].(string)
	if args == "" {
		return map[string]any{}
	}
	var input any
	if err := json.Unmarshal([]byte(args), &input); err != nil {
		return nil
	}
	if input == nil {
		return map[string]any{}
	}
	return input
}

// imageSignatures are the leading bytes of the image types the API makes.
var imageSignatures = []struct {
	magic       []byte
	contentType string
}{
	{[]byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}, "image/png"},
	{[]byte{0xff, 0xd8, 0xff}, "image/jpeg"},
	{[]byte("GIF8"), "image/gif"},
}

// generatedImageType is the type of a generated image from its leading
// bytes, else from output_format, else PNG.
func generatedImageType(result string, outputFormat any) string {
	head, _ := base64.StdEncoding.DecodeString(result[:min(len(result), 24)])
	for _, s := range imageSignatures {
		if bytes.HasPrefix(head, s.magic) {
			return s.contentType
		}
	}
	if len(head) >= 12 && string(head[:4]) == "RIFF" && string(head[8:12]) == "WEBP" {
		return "image/webp"
	}
	if f, _ := outputFormat.(string); f != "" {
		return "image/" + f
	}
	return "image/png"
}

// imagePart converts a finished image_generation_call item to a media part
// that keeps the item without its result.
func imagePart(item map[string]any) *genkit.Part {
	result, _ := item["result"].(string)
	contentType := generatedImageType(result, item["output_format"])
	part := genkit.NewMediaPart(contentType, "data:"+contentType+";base64,"+result)
	return withItem(part, without(item, "result"), nil)
}

// envelopeOf is a part's envelope, or nil when it has no usable one.
func envelopeOf(p *genkit.Part) map[string]any {
	meta, _ := p.Metadata["openai"].(map[string]any)
	env, _ := meta["item"].(map[string]any)
	if typ, _ := env["type"].(string); typ == "" {
		return nil
	}
	return env
}

// annotationsOf is a text part's citations.
func annotationsOf(p *genkit.Part) []any {
	meta, _ := p.Metadata["openai"].(map[string]any)
	a, _ := meta["annotations"].([]any)
	if a == nil {
		return []any{}
	}
	return a
}

// replayKind is the kind of envelope p's content can fill, or "" for none.
func replayKind(p *genkit.Part, env map[string]any) string {
	if env == nil {
		return ""
	}
	typ, _ := env["type"].(string)
	switch typ {
	case "message":
		// A message from anyone but the assistant is not model output.
		if role, ok := env["role"]; ok && role != "assistant" {
			return ""
		}
		content, _ := env["content"].([]any)
		if len(content) != 1 {
			return ""
		}
		entry, ok := content[0].(map[string]any)
		if !ok {
			return ""
		}
		// Input content is what the caller sends, not model output.
		if t, _ := entry["type"].(string); strings.HasPrefix(t, "input_") {
			return ""
		}
		if p.IsText() || p.IsCustom() {
			return "message"
		}
	case "reasoning":
		summary, ok := env["summary"].([]any)
		if !ok || !(p.IsReasoning() || p.IsCustom()) {
			return ""
		}
		for _, e := range summary {
			if _, ok := e.(map[string]any); !ok {
				return ""
			}
		}
		return "reasoning"
	case "function_call":
		if p.IsToolRequest() && p.ToolRequest != nil {
			return "function_call"
		}
	case "image_generation_call":
		if id, _ := env["id"].(string); p.IsMedia() && id != "" {
			return "image_generation_call"
		}
	default:
		role, hasRole := env["role"]
		if !p.IsCustom() || inputOnlyItemTypes[typ] || callerActionItemTypes[typ] || (hasRole && role != "assistant") {
			return ""
		}
		return "verbatim"
	}
	return ""
}

// run is a run of parts replayed as one input item; env is nil for parts
// rebuilt from their Genkit fields.
type run struct {
	env   map[string]any
	parts []*genkit.Part
}

// toRuns splits parts into runs. Neighbouring parts whose envelopes are the
// same message or reasoning item (same type and id) form one run.
func toRuns(parts []*genkit.Part) []run {
	var runs []run
	for _, p := range parts {
		if p == nil {
			continue
		}
		env := envelopeOf(p)
		kind := replayKind(p, env)
		if kind == "" {
			env = nil
		}
		if n := len(runs); env != nil && n > 0 && runs[n-1].env != nil && (kind == "message" || kind == "reasoning") {
			// Compared as strings: a forged envelope may hold anything, and
			// comparing a map or slice would panic.
			last := runs[n-1].env
			id, _ := env["id"].(string)
			lastID, _ := last["id"].(string)
			lastType, _ := last["type"].(string)
			typ, _ := env["type"].(string)
			if lastType == typ && id != "" && lastID == id {
				runs[n-1].parts = append(runs[n-1].parts, p)
				continue
			}
		}
		runs = append(runs, run{env: env, parts: []*genkit.Part{p}})
	}
	return runs
}

// fromEnvelope rebuilds an item from its envelope and the current content of
// its parts.
func fromEnvelope(env map[string]any, parts []*genkit.Part) map[string]any {
	item := maps.Clone(env)
	switch env["type"] {
	case "message":
		item["role"] = "assistant"
		var content []any
		for _, p := range parts {
			entry := maps.Clone(envelopeOf(p)["content"].([]any)[0].(map[string]any))
			if p.IsText() {
				entry["type"] = "output_text"
				entry["text"] = p.Text
				entry["annotations"] = annotationsOf(p)
			}
			content = append(content, entry)
		}
		item["content"] = content
	case "reasoning":
		summary := []any{}
		for _, p := range parts {
			if !p.IsReasoning() {
				continue
			}
			for _, e := range envelopeOf(p)["summary"].([]any) {
				entry, ok := e.(map[string]any)
				if !ok {
					continue
				}
				entry = maps.Clone(entry)
				entry["text"] = p.Text
				summary = append(summary, entry)
			}
		}
		item["summary"] = summary
	case "function_call":
		req := parts[0].ToolRequest
		args, err := json.Marshal(cmp.Or[any](req.Input, map[string]any{}))
		if err != nil {
			args = []byte("{}")
		}
		// The ref wins, then the envelope's call_id, then the tool name, as a
		// request rebuilt from its Genkit fields falls back to.
		callID, _ := item["call_id"].(string)
		item["call_id"] = cmp.Or(req.Ref, callID, req.Name)
		item["name"] = req.Name
		item["arguments"] = string(args)
	case "image_generation_call":
		item["result"] = nil
		if rest, ok := strings.CutPrefix(parts[0].Text, "data:"); ok {
			if _, data, ok := strings.Cut(rest, ";base64,"); ok {
				item["result"] = data
			}
		}
	}
	return item
}

// toModelTurnItems converts a prior model message to input items. A part
// made from an output item replays that item: the envelope from its
// metadata, the content from the part. Other parts are rebuilt from their
// Genkit fields, with no ids (see [toResponsesModelItems]).
//
// With stateless (store false), a message whose reasoning has no encrypted
// content (made under store true) drops that reasoning and the ids of its
// other items, which the server cannot resolve, except the items the API
// requires an id on ([idRequiredItemTypes]). A generated image is resolved by
// its id only, so one from a message that was not stored is left out. An
// item of those types whose id this request already sends is left out too;
// any other item whose id is already in sentIDs, reasoning included, is sent
// without it, so one request never repeats an id. Sent ids are added to
// sentIDs.
func toModelTurnItems(parts []*genkit.Part, stateless bool, sentIDs map[string]bool, stored bool) ([]responses.ResponseInputItemUnionParam, error) {
	runs := toRuns(parts)
	mixed := false
	if stateless {
		for _, r := range runs {
			if r.env != nil && r.env["type"] == "reasoning" {
				if ec, _ := r.env["encrypted_content"].(string); ec == "" {
					mixed = true
				}
			}
		}
	}
	var items []responses.ResponseInputItemUnionParam
	var pending []*genkit.Part
	flush := func() error {
		if len(pending) > 0 {
			rebuilt, err := toResponsesModelItems(pending)
			if err != nil {
				return err
			}
			items = append(items, rebuilt...)
			pending = nil
		}
		return nil
	}
	for _, r := range runs {
		if r.env == nil {
			pending = append(pending, r.parts...)
			continue
		}
		if err := flush(); err != nil {
			return nil, err
		}
		typ, _ := r.env["type"].(string)
		if typ == "image_generation_call" && !stored {
			continue
		}
		if mixed && typ == "reasoning" {
			if ec, _ := r.env["encrypted_content"].(string); ec == "" {
				continue
			}
		}
		item := fromEnvelope(r.env, r.parts)
		if mixed && typ != "reasoning" && !idRequiredItemTypes[typ] {
			delete(item, "id")
		}
		if id, ok := item["id"].(string); ok && id != "" {
			if sentIDs[id] {
				// An item the API needs the id of cannot be sent again
				// without it or with it, so a repeat is left out. Any other
				// item, reasoning included, is sent without its id.
				if idRequiredItemTypes[typ] {
					continue
				}
				delete(item, "id")
			} else {
				sentIDs[id] = true
			}
		}
		items = append(items, param.Override[responses.ResponseInputItemUnionParam](item))
	}
	if err := flush(); err != nil {
		return nil, err
	}
	return items, nil
}

// messageStored reports whether a model message came from a request sent
// with store true.
func messageStored(msg *genkit.Message) bool {
	meta, _ := msg.Metadata["openai"].(map[string]any)
	stored, _ := meta["stored"].(bool)
	return stored
}
