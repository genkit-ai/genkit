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
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"genkit.dev/genkit/v2/status"
	"github.com/google/go-cmp/cmp"
)

func TestTextFormatter(t *testing.T) {
	t.Run("handler config", func(t *testing.T) {
		handler, err := textFormatter{}.Handler(nil)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		config := handler.Config()
		if config.ContentType != "text/plain" {
			t.Errorf("ContentType = %q, want %q", config.ContentType, "text/plain")
		}
		if handler.Instructions() != "" {
			t.Errorf("Instructions() = %q, want empty", handler.Instructions())
		}
	})

	t.Run("ParseMessage returns text content", func(t *testing.T) {
		handler, _ := textFormatter{}.Handler(nil)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("Hello, world!")},
		}

		got, err := sfh.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}
		if got != "Hello, world!" {
			t.Errorf("ParseMessage() = %v, want %q", got, "Hello, world!")
		}
	})

	t.Run("ParseChunk accumulates text across chunks", func(t *testing.T) {
		handler, _ := textFormatter{}.Handler(nil)
		sfh := handler

		chunks := []string{"Hello", ", ", "world!"}
		var lastResult any

		for _, text := range chunks {
			chunk := &ModelResponseChunk{
				Content: []*Part{NewTextPart(text)},
				Index:   0,
			}
			got, err := sfh.ParseChunk(chunk)
			if err != nil {
				t.Fatalf("ParseChunk() error = %v", err)
			}
			lastResult = got
		}

		if lastResult != "Hello, world!" {
			t.Errorf("final ParseChunk() = %v, want %q", lastResult, "Hello, world!")
		}
	})

	t.Run("ParseChunk resets on index change", func(t *testing.T) {
		handler, _ := textFormatter{}.Handler(nil)
		sfh := handler

		sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart("first turn")},
			Index:   0,
		})

		got, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart("second turn")},
			Index:   1,
		})

		if got != "second turn" {
			t.Errorf("ParseChunk() after index change = %v, want %q", got, "second turn")
		}
	})
}

func TestJSONFormatter(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{"type": "string"},
			"age":  map[string]any{"type": "integer"},
		},
		"additionalProperties": false,
	}

	t.Run("handler config with schema", func(t *testing.T) {
		handler, err := jsonFormatter{}.Handler(schema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		config := handler.Config()
		if config.Format != OutputFormatJSON {
			t.Errorf("Format = %q, want %q", config.Format, OutputFormatJSON)
		}
		if config.ContentType != "application/json" {
			t.Errorf("ContentType = %q, want %q", config.ContentType, "application/json")
		}
		if !config.Constrained {
			t.Errorf("Constrained = false, want true")
		}
		if config.Schema == nil {
			t.Errorf("Schema = nil, want schema")
		}

		instructions := handler.Instructions()
		if !strings.Contains(instructions, "JSON format") {
			t.Errorf("Instructions() should mention JSON format")
		}
		if !strings.Contains(instructions, `"name"`) {
			t.Errorf("Instructions() should contain schema")
		}
	})

	t.Run("handler config without schema", func(t *testing.T) {
		handler, err := jsonFormatter{}.Handler(nil)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		if handler.Instructions() != "" {
			t.Errorf("Instructions() = %q, want empty when no schema", handler.Instructions())
		}
	})

	t.Run("ParseMessage extracts and validates JSON", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart(`{"name": "Alice", "age": 30}`)},
		}

		got, err := sfh.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}

		want := map[string]any{"name": "Alice", "age": float64(30)}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("ParseMessage() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("ParseMessage extracts JSON from markdown", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("Here is the result:\n\n```json\n{\"name\": \"Bob\", \"age\": 25}\n```")},
		}

		got, err := sfh.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}

		want := map[string]any{"name": "Bob", "age": float64(25)}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("ParseMessage() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("ParseMessage validates against schema", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart(`{"name": "Alice", "unknown_field": "bad"}`)},
		}

		_, err := sfh.ParseMessage(msg)
		if err == nil {
			t.Error("ParseMessage() should fail validation for unknown field")
		}
	})

	t.Run("ParseMessage parses a scalar root", func(t *testing.T) {
		tests := []struct {
			desc   string
			schema map[string]any
			text   string
			want   any
		}{
			{"integer", map[string]any{"type": "integer"}, "42", float64(42)},
			{"number in markdown", map[string]any{"type": "number"}, "```json\n3.5\n```", 3.5},
			{"boolean", map[string]any{"type": "boolean"}, " false\n", false},
			{"string", map[string]any{"type": "string"}, `"hello"`, "hello"},
			{"string enum", map[string]any{"type": "string", "enum": []any{"red", "green"}}, `"green"`, "green"},
			{"string holding braces", map[string]any{"type": "string"}, `"a {b} [c]"`, "a {b} [c]"},
			{"nullable integer", map[string]any{"type": []any{"integer", "null"}}, "42", float64(42)},
			{"nullable integer as []string", map[string]any{"type": []string{"integer", "null"}}, "42", float64(42)},
		}
		for _, tt := range tests {
			t.Run(tt.desc, func(t *testing.T) {
				handler, _ := jsonFormatter{}.Handler(tt.schema)

				got, err := handler.ParseMessage(&Message{
					Role:    RoleModel,
					Content: []*Part{NewTextPart(tt.text)},
				})
				if err != nil {
					t.Fatalf("ParseMessage() error = %v", err)
				}
				if got != tt.want {
					t.Errorf("ParseMessage() = %#v, want %#v", got, tt.want)
				}
			})
		}
	})

	t.Run("ParseMessage rejects a scalar that breaks the schema", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(map[string]any{"type": "string", "enum": []any{"red", "green"}})

		_, err := handler.ParseMessage(&Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart(`"blue"`)},
		})
		if err == nil {
			t.Error("ParseMessage() should fail validation for a value outside the enum")
		}
	})

	t.Run("ParseMessage leaves prose unparsed", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(nil)

		got, err := handler.ParseMessage(&Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("The answer is 42.")},
		})
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}
		if got != nil {
			t.Errorf("ParseMessage() = %#v, want nil", got)
		}
	})

	t.Run("a scalar root leaves prose unparsed", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(map[string]any{"type": "integer"})
		got, err := handler.(*jsonHandler).parseJSON("The answer is 42.", true)
		if err != nil {
			t.Fatalf("parseJSON() error = %v", err)
		}
		if got != nil {
			t.Errorf("parseJSON() = %#v, want nil", got)
		}
	})

	t.Run("ParseChunk holds a scalar root back", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(map[string]any{"type": "integer"})

		for _, part := range []string{"4", "2"} {
			got, err := handler.ParseChunk(&ModelResponseChunk{Content: []*Part{NewTextPart(part)}})
			if err != nil {
				t.Fatalf("ParseChunk() error = %v", err)
			}
			if got != nil {
				t.Errorf("ParseChunk(%q) = %#v, want nil", part, got)
			}
		}
	})

	t.Run("only a scalar schema root parses the whole text", func(t *testing.T) {
		tests := []struct {
			desc   string
			schema map[string]any
		}{
			{"no schema", nil},
			{"object root", map[string]any{"type": "object"}},
			{"array root", map[string]any{"type": "array"}},
			{"root without a type", map[string]any{"$ref": "#/$defs/T"}},
			{"nullable object root", map[string]any{"type": []any{"object", "null"}}},
			{"nullable object root as []string", map[string]any{"type": []string{"object", "null"}}},
		}
		for _, tt := range tests {
			t.Run(tt.desc, func(t *testing.T) {
				handler, _ := jsonFormatter{}.Handler(tt.schema)
				got, err := handler.(*jsonHandler).parseJSON("42", hasScalarRoot(tt.schema))
				if err != nil {
					t.Fatalf("parseJSON() error = %v", err)
				}
				if got != nil {
					t.Errorf("parseJSON() = %#v, want nil", got)
				}
			})
		}
	})

	t.Run("ParseChunk with an object root ignores leading prose", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(map[string]any{"type": "object"})

		for _, part := range []string{"2", " results:\n", "```json\n{\"a\": 1}\n```"} {
			got, err := handler.ParseChunk(&ModelResponseChunk{Content: []*Part{NewTextPart(part)}})
			if err != nil {
				t.Fatalf("ParseChunk() error = %v", err)
			}
			if _, isNumber := got.(float64); isNumber {
				t.Fatalf("ParseChunk(%q) = %#v, want the leading number ignored", part, got)
			}
		}
	})

	t.Run("ParseChunk handles partial JSON", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(nil)
		sfh := handler

		got, err := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(`{"name": "Jo`)},
			Index:   0,
		})
		if err != nil {
			t.Fatalf("ParseChunk() error = %v", err)
		}

		gotMap, ok := got.(map[string]any)
		if !ok {
			t.Fatalf("ParseChunk() returned %T, want map[string]any", got)
		}
		if gotMap["name"] != "Jo" {
			t.Errorf("ParseChunk() name = %v, want %q", gotMap["name"], "Jo")
		}
	})

	t.Run("ParseChunk accumulates across chunks", func(t *testing.T) {
		handler, _ := jsonFormatter{}.Handler(nil)
		sfh := handler

		sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(`{"name"`)},
			Index:   0,
		})

		got, err := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(`: "Alice", "age": 30}`)},
			Index:   0,
		})
		if err != nil {
			t.Fatalf("ParseChunk() error = %v", err)
		}

		want := map[string]any{"name": "Alice", "age": float64(30)}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("ParseChunk() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("ParseChunk streams an array of objects", func(t *testing.T) {
		// Completing the containers by type rather than by nesting order turned
		// `[{"name": "Jo` into `[{"name": "Jo"]}`, which failed to parse and
		// left every chunk of an array of objects empty until the array closed.
		handler, _ := jsonFormatter{}.Handler(nil)
		sfh := handler

		chunks := []string{`[{"name": "Jo`, `hn"}, {"nam`, `e": "Jane"}]`}
		want := []any{
			[]any{map[string]any{"name": "Jo"}},
			// The second object has been opened but holds nothing yet: its key
			// is still arriving, so there is no member to report.
			[]any{map[string]any{"name": "John"}, map[string]any{}},
			[]any{map[string]any{"name": "John"}, map[string]any{"name": "Jane"}},
		}

		for i, chunk := range chunks {
			got, err := sfh.ParseChunk(&ModelResponseChunk{
				Content: []*Part{NewTextPart(chunk)},
				Index:   0,
			})
			if err != nil {
				t.Fatalf("ParseChunk(%q) error = %v", chunk, err)
			}
			if diff := cmp.Diff(want[i], got); diff != "" {
				t.Errorf("ParseChunk(%q) mismatch (-want +got):\n%s", chunk, diff)
			}
		}
	})
}

func TestJSONLFormatter(t *testing.T) {
	schema := map[string]any{
		"type": "array",
		"items": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id":   map[string]any{"type": "integer"},
				"name": map[string]any{"type": "string"},
			},
		},
	}

	t.Run("handler requires array schema", func(t *testing.T) {
		_, err := jsonlFormatter{}.Handler(nil)
		if err == nil {
			t.Error("Handler() should fail without schema")
		}

		_, err = jsonlFormatter{}.Handler(map[string]any{"type": "object"})
		if err == nil {
			t.Error("Handler() should fail with non-array schema")
		}
	})

	t.Run("handler config", func(t *testing.T) {
		handler, err := jsonlFormatter{}.Handler(schema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		config := handler.Config()
		if config.Format != OutputFormatJSONL {
			t.Errorf("Format = %q, want %q", config.Format, OutputFormatJSONL)
		}
		if config.ContentType != "application/jsonl" {
			t.Errorf("ContentType = %q, want %q", config.ContentType, "application/jsonl")
		}

		instructions := handler.Instructions()
		if !strings.Contains(instructions, "JSONL format") {
			t.Errorf("Instructions() should mention JSONL format")
		}
	})

	t.Run("ParseMessage parses multiple lines", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("{\"id\": 1, \"name\": \"Alice\"}\n{\"id\": 2, \"name\": \"Bob\"}")},
		}

		got, err := sfh.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}

		want := []any{
			map[string]any{"id": float64(1), "name": "Alice"},
			map[string]any{"id": float64(2), "name": "Bob"},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("ParseMessage() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("ParseChunk handles streaming JSONL", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		got1, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart("{\"id\": 1}\n")},
			Index:   0,
		})

		items1, ok := got1.([]any)
		if !ok || len(items1) != 1 {
			t.Fatalf("first ParseChunk() should return 1 item, got %v", got1)
		}

		got2, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart("{\"id\": 2}")},
			Index:   0,
		})

		items2, ok := got2.([]any)
		if !ok || len(items2) != 1 {
			t.Fatalf("second ParseChunk() should return 1 new item, got %v", got2)
		}
	})

	t.Run("ParseChunk does not re-emit an object whose newline arrives late", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		// The object completes before its terminating newline, which is the
		// common case when a model streams one token at a time.
		got1, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(`{"id": 1}`)},
			Index:   0,
		})
		if items, ok := got1.([]any); !ok || len(items) != 1 {
			t.Fatalf("first ParseChunk() should return 1 item, got %v", got1)
		}

		got2, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart("\n" + `{"id": 2}`)},
			Index:   0,
		})
		items2, ok := got2.([]any)
		if !ok {
			t.Fatalf("second ParseChunk() returned %T, want []any", got2)
		}
		if len(items2) != 1 {
			t.Fatalf("second ParseChunk() should return only the new item, got %v", items2)
		}
		if id := items2[0].(map[string]any)["id"]; id != float64(2) {
			t.Errorf("second ParseChunk() id = %v, want 2", id)
		}
	})

	t.Run("ParseChunk holds a partial trailing line back until it parses", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		got1, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(`{"id": 1}` + "\n" + `{"id":`)},
			Index:   0,
		})
		items1, ok := got1.([]any)
		if !ok || len(items1) != 1 {
			t.Fatalf("first ParseChunk() should return only the finished line, got %v", got1)
		}

		got, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(" 2}")},
			Index:   0,
		})
		items, ok := got.([]any)
		if !ok || len(items) != 1 {
			t.Fatalf("ParseChunk() should complete the partial line into 1 item, got %v", got)
		}
		if id := items[0].(map[string]any)["id"]; id != float64(2) {
			t.Errorf("ParseChunk() id = %v, want 2", id)
		}
	})

	// Models emit the closing brace on its own often enough that this is the
	// common shape of a stream, and the object it closes must arrive once.
	t.Run("ParseChunk hands over an item once when its closing brace arrives alone", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		got := streamItems(t, sfh, 0, `{"name":"Pip"`, `}`, "\n"+`{"name":"Silas"`, `}`)
		want := []string{`{"name":"Pip"}`, `{"name":"Silas"}`}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("streamed items mismatch (-want +got):\n%s", diff)
		}
	})

	// Same, but the brace arrives with the start of the next line, so the
	// finished line is no longer the trailing one.
	t.Run("ParseChunk hands over an item once when it finishes alongside the next line", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		got := streamItems(t, sfh, 0, `{"name":"Pip"`, "}\n"+`{"name":"Silas"}`)
		want := []string{`{"name":"Pip"}`, `{"name":"Silas"}`}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("streamed items mismatch (-want +got):\n%s", diff)
		}
	})

	// Nothing partial reaches the caller, so a line arriving a few characters at
	// a time is handed over once, whole, and never as the fragments it grew from.
	t.Run("ParseChunk hands over nothing while a line is still being written", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		got := streamItems(t, sfh, 0, `{"name":"Pi`, `p the Pu`, `ffin"}`)
		want := []string{`{"name":"Pip the Puffin"}`}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("streamed items mismatch (-want +got):\n%s", diff)
		}
	})

	// A tool loop starts a fresh message, so the line the old turn never
	// finished is dropped rather than joined to the new turn's first line.
	t.Run("ParseChunk starts a new turn from a clean cursor", func(t *testing.T) {
		handler, _ := jsonlFormatter{}.Handler(schema)
		sfh := handler

		if got := streamItems(t, sfh, 0, `{"name":"Pi`); len(got) != 0 {
			t.Fatalf("unfinished line should hand over nothing, got %v", got)
		}
		got := streamItems(t, sfh, 1, `{"name":"Silas"}`)
		want := []string{`{"name":"Silas"}`}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("streamed items mismatch (-want +got):\n%s", diff)
		}
	})
}

// streamItems feeds text to a handler one chunk at a time and returns the JSON
// of every item handed over, in order, so a test can assert on what a consumer
// of the stream would actually see.
func streamItems(t *testing.T, sfh FormatHandler, index int, chunks ...string) []string {
	t.Helper()

	var got []string
	for _, text := range chunks {
		out, err := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(text)},
			Index:   index,
		})
		if err != nil {
			t.Fatalf("ParseChunk(%q) error = %v", text, err)
		}
		if out == nil {
			continue
		}
		items, ok := out.([]any)
		if !ok {
			t.Fatalf("ParseChunk(%q) returned %T, want []any or nil", text, out)
		}
		for _, item := range items {
			b, err := json.Marshal(item)
			if err != nil {
				t.Fatalf("marshalling streamed item: %v", err)
			}
			got = append(got, string(b))
		}
	}
	return got
}

func TestArrayFormatter(t *testing.T) {
	schema := map[string]any{
		"type": "array",
		"items": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id": map[string]any{"type": "integer"},
			},
		},
	}

	t.Run("handler requires array schema", func(t *testing.T) {
		_, err := arrayFormatter{}.Handler(nil)
		if err == nil {
			t.Error("Handler() should fail without schema")
		}

		_, err = arrayFormatter{}.Handler(map[string]any{"type": "string"})
		if err == nil {
			t.Error("Handler() should fail with non-array schema")
		}
	})

	t.Run("handler config", func(t *testing.T) {
		handler, err := arrayFormatter{}.Handler(schema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		config := handler.Config()
		if config.Format != OutputFormatArray {
			t.Errorf("Format = %q, want %q", config.Format, OutputFormatArray)
		}
		if config.ContentType != "application/json" {
			t.Errorf("ContentType = %q, want %q", config.ContentType, "application/json")
		}
		if !config.Constrained {
			t.Error("Constrained = false, want true")
		}

		instructions := handler.Instructions()
		if !strings.Contains(instructions, "JSON array") {
			t.Errorf("Instructions() should mention JSON array")
		}
	})

	t.Run("ParseMessage extracts array items", func(t *testing.T) {
		handler, _ := arrayFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart(`[{"id": 1}, {"id": 2}]`)},
		}

		got, err := sfh.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}

		want := []any{
			map[string]any{"id": float64(1)},
			map[string]any{"id": float64(2)},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("ParseMessage() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("ParseChunk handles streaming array", func(t *testing.T) {
		handler, _ := arrayFormatter{}.Handler(schema)
		sfh := handler

		sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(`[{"id": 1},`)},
			Index:   0,
		})

		got, _ := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart(` {"id": 2}]`)},
			Index:   0,
		})

		items, ok := got.([]any)
		if !ok {
			t.Fatalf("ParseChunk() returned %T, want []any", got)
		}
		if len(items) != 1 {
			t.Errorf("ParseChunk() returned %d new items, want 1", len(items))
		}
	})

	// Same contract as JSONL: an element under construction is held back until
	// it parses, so nothing is handed over incomplete or handed over twice.
	t.Run("ParseChunk hands over each element once and never partially", func(t *testing.T) {
		handler, _ := arrayFormatter{}.Handler(schema)
		sfh := handler

		got := streamItems(t, sfh, 0, `[{"id"`, `: 1`, `}`, `,`, `{"id": 2}`, `]`)
		want := []string{`{"id":1}`, `{"id":2}`}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("streamed items mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("ParseMessage validates schema and rejects invalid arrays", func(t *testing.T) {
		strictSchema := map[string]any{
			"type":     "array",
			"minItems": 1,
			"items": map[string]any{
				"type":     "object",
				"required": []any{"id"},
				"properties": map[string]any{
					"id": map[string]any{"type": "integer"},
				},
			},
		}
		handler, err := arrayFormatter{}.Handler(strictSchema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		for _, tc := range []struct {
			name string
			text string
		}{
			{"non-json prose", "no array here"},
			{"truncated array", `[{"id": 1`},
			{"object instead of array", `{"id": 1}`},
			{"object containing nested array", `{"items": [{"id": 1}]}`},
			{"empty array violates minItems", `[]`},
			{"missing required field", `[{}]`},
			{"wrong field type", `[{"id": "not-an-int"}]`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				msg := &Message{Role: RoleModel, Content: []*Part{NewTextPart(tc.text)}}
				if got, err := handler.ParseMessage(msg); err == nil {
					t.Errorf("ParseMessage(%q) = %v, want error", tc.text, got)
				}
			})
		}
	})

	t.Run("handles non-object arrays in ParseMessage and ParseChunk", func(t *testing.T) {
		strSchema := map[string]any{
			"type":  "array",
			"items": map[string]any{"type": "string"},
		}
		handler, err := arrayFormatter{}.Handler(strSchema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		msg := &Message{Role: RoleModel, Content: []*Part{NewTextPart("Here:\n[\"a\", \"b\"]")}}
		got, err := handler.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}
		if diff := cmp.Diff([]any{"a", "b"}, got); diff != "" {
			t.Errorf("ParseMessage() mismatch (-want +got):\n%s", diff)
		}

		streamed := streamItems(t, handler, 0, `Here: `, `["al`, `pha", `, `"beta"]`)
		if diff := cmp.Diff([]string{`"alpha"`, `"beta"`}, streamed); diff != "" {
			t.Errorf("streamed items mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestEnumFormatter(t *testing.T) {
	schema := map[string]any{
		"type": "string",
		"enum": []any{"red", "green", "blue"},
	}

	nestedSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"color": map[string]any{
				"type": "string",
				"enum": []any{"red", "green", "blue"},
			},
		},
	}

	t.Run("handler requires schema with enum", func(t *testing.T) {
		_, err := enumFormatter{}.Handler(nil)
		if err == nil {
			t.Error("Handler() should fail without schema")
		}

		_, err = enumFormatter{}.Handler(map[string]any{"type": "string"})
		if err == nil {
			t.Error("Handler() should fail without enum property")
		}
	})

	t.Run("handler config with top-level enum", func(t *testing.T) {
		handler, err := enumFormatter{}.Handler(schema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		config := handler.Config()
		if config.Format != OutputFormatEnum {
			t.Errorf("Format = %q, want %q", config.Format, OutputFormatEnum)
		}
		if config.ContentType != "text/enum" {
			t.Errorf("ContentType = %q, want %q", config.ContentType, "text/enum")
		}
		if !config.Constrained {
			t.Error("Constrained = false, want true")
		}

		instructions := handler.Instructions()
		if !strings.Contains(instructions, "red") || !strings.Contains(instructions, "green") {
			t.Errorf("Instructions() should list enum values")
		}
	})

	t.Run("handler supports nested enum in properties", func(t *testing.T) {
		handler, err := enumFormatter{}.Handler(nestedSchema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}

		instructions := handler.Instructions()
		if !strings.Contains(instructions, "red") {
			t.Errorf("Instructions() should list enum values from nested property")
		}
	})

	t.Run("ParseMessage validates enum value", func(t *testing.T) {
		handler, _ := enumFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("green")},
		}

		got, err := sfh.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}
		if got != "green" {
			t.Errorf("ParseMessage() = %v, want %q", got, "green")
		}
	})

	t.Run("ParseMessage strips quotes and whitespace", func(t *testing.T) {
		handler, _ := enumFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("  \"blue\"  \n")},
		}

		got, err := sfh.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}
		if got != "blue" {
			t.Errorf("ParseMessage() = %v, want %q", got, "blue")
		}
	})

	t.Run("ParseMessage fails on invalid enum", func(t *testing.T) {
		handler, _ := enumFormatter{}.Handler(schema)
		sfh := handler

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("yellow")},
		}

		_, err := sfh.ParseMessage(msg)
		if err == nil {
			t.Error("ParseMessage() should fail for invalid enum value")
		}
	})

	t.Run("ParseChunk returns valid enum or nil", func(t *testing.T) {
		handler, _ := enumFormatter{}.Handler(schema)
		sfh := handler

		got1, err := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart("re")},
			Index:   0,
		})
		if err != nil {
			t.Fatalf("ParseChunk() error = %v", err)
		}
		if got1 != nil {
			t.Errorf("ParseChunk() with partial = %#v, want nil", got1)
		}

		got2, err := sfh.ParseChunk(&ModelResponseChunk{
			Content: []*Part{NewTextPart("d")},
			Index:   0,
		})
		if err != nil {
			t.Fatalf("ParseChunk() error = %v", err)
		}
		if got2 != "red" {
			t.Errorf("ParseChunk() with complete enum = %v, want %q", got2, "red")
		}
	})

	t.Run("ParseMessage cleans the enum value", func(t *testing.T) {
		handler, _ := enumFormatter{}.Handler(schema)

		msg := &Message{
			Role:    RoleModel,
			Content: []*Part{NewTextPart("  'green'\n")},
		}

		got, err := handler.ParseMessage(msg)
		if err != nil {
			t.Fatalf("ParseMessage() error = %v", err)
		}

		if got != "green" {
			t.Errorf("ParseMessage() = %v, want %q", got, "green")
		}
	})
}

func TestResolveFormat(t *testing.T) {
	t.Run("defaults to text when no format or schema", func(t *testing.T) {
		formatter, err := resolveFormat(r, nil, "")
		if err != nil {
			t.Fatalf("resolveFormat() error = %v", err)
		}
		if formatter.Name() != OutputFormatText {
			t.Errorf("resolveFormat() = %q, want %q", formatter.Name(), OutputFormatText)
		}
	})

	t.Run("defaults to json when schema present but no format", func(t *testing.T) {
		schema := map[string]any{"type": "object"}
		formatter, err := resolveFormat(r, schema, "")
		if err != nil {
			t.Fatalf("resolveFormat() error = %v", err)
		}
		if formatter.Name() != OutputFormatJSON {
			t.Errorf("resolveFormat() = %q, want %q", formatter.Name(), OutputFormatJSON)
		}
	})

	t.Run("uses explicit format", func(t *testing.T) {
		formatter, err := resolveFormat(r, nil, OutputFormatJSON)
		if err != nil {
			t.Fatalf("resolveFormat() error = %v", err)
		}
		if formatter.Name() != OutputFormatJSON {
			t.Errorf("resolveFormat() = %q, want %q", formatter.Name(), OutputFormatJSON)
		}
	})

	t.Run("returns error for unknown format", func(t *testing.T) {
		_, err := resolveFormat(r, nil, "unknown_format")
		if err == nil {
			t.Error("resolveFormat() should fail for unknown format")
		}
	})
}

type bananaFormatter struct{}

func (bananaFormatter) Name() string { return "banana" }

func (bananaFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	return bananaHandler{}, nil
}

type bananaHandler struct{}

func (bananaHandler) ParseMessage(m *Message) (any, error) { return m.Text(), nil }

func (bananaHandler) ParseChunk(*ModelResponseChunk) (any, error) { return nil, nil }

func (bananaHandler) Instructions() string { return "Respond with bananas." }

func (bananaHandler) Config() ModelOutputConfig {
	return ModelOutputConfig{Format: "banana", ContentType: "text/banana"}
}

func TestDefineFormatsCustom(t *testing.T) {
	r := childRegistry(t)
	r.RegisterFormatters(bananaFormatter{})

	t.Run("resolves a custom format by its name", func(t *testing.T) {
		for _, name := range []string{"banana", "/format/banana"} {
			formatter, err := resolveFormat(r, nil, name)
			if err != nil {
				t.Fatalf("resolveFormat(%q) error = %v", name, err)
			}
			if formatter.Name() != "banana" {
				t.Errorf("resolveFormat(%q) = %q, want %q", name, formatter.Name(), "banana")
			}
		}
	})

	t.Run("generates with a custom format", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(echoModel),
			WithPrompt("generate bananas"),
			WithOutputFormat("banana"),
		)
		if err != nil {
			t.Fatalf("Generate() error = %v", err)
		}

		if res.Request.Output.Format != "banana" {
			t.Errorf("output format = %q, want %q", res.Request.Output.Format, "banana")
		}
		if res.Request.Output.ContentType != "text/banana" {
			t.Errorf("output content type = %q, want %q", res.Request.Output.ContentType, "text/banana")
		}

		var foundInstructions bool
		for _, msg := range res.Request.Messages {
			for _, part := range msg.Content {
				if part.Metadata != nil && part.Metadata["purpose"] == "output" {
					foundInstructions = true
					if part.Text != "Respond with bananas." {
						t.Errorf("instructions = %q, want %q", part.Text, "Respond with bananas.")
					}
				}
			}
		}
		if !foundInstructions {
			t.Error("custom format instructions should be injected into the prompt")
		}
	})
}

func TestInjectInstructions(t *testing.T) {
	t.Run("empty instructions returns unchanged messages", func(t *testing.T) {
		msgs := []*Message{{Role: RoleUser, Content: []*Part{NewTextPart("hello")}}}
		result := injectInstructions(msgs, "")
		if len(result[0].Content) != 1 {
			t.Errorf("should not modify messages with empty instructions")
		}
	})

	t.Run("adds to system message if present", func(t *testing.T) {
		msgs := []*Message{
			{Role: RoleSystem, Content: []*Part{NewTextPart("system prompt")}},
			{Role: RoleUser, Content: []*Part{NewTextPart("user message")}},
		}

		result := injectInstructions(msgs, "output instructions")

		if len(result[0].Content) != 2 {
			t.Fatalf("system message should have 2 parts, got %d", len(result[0].Content))
		}
		if result[0].Content[1].Text != "output instructions" {
			t.Errorf("injected text = %q, want %q", result[0].Content[1].Text, "output instructions")
		}
		if result[0].Content[1].Metadata["purpose"] != "output" {
			t.Errorf("injected part should have purpose=output metadata")
		}
	})

	t.Run("adds to last user message if no system message", func(t *testing.T) {
		msgs := []*Message{
			{Role: RoleUser, Content: []*Part{NewTextPart("first user")}},
			{Role: RoleModel, Content: []*Part{NewTextPart("model response")}},
			{Role: RoleUser, Content: []*Part{NewTextPart("second user")}},
		}

		result := injectInstructions(msgs, "output instructions")

		if len(result[2].Content) != 2 {
			t.Fatalf("last user message should have 2 parts, got %d", len(result[2].Content))
		}
		if result[2].Content[1].Text != "output instructions" {
			t.Errorf("should inject into last user message")
		}
	})

	t.Run("does not inject if output part already exists", func(t *testing.T) {
		existingOutputPart := NewTextPart("existing output")
		existingOutputPart.Metadata = map[string]any{"purpose": "output"}

		msgs := []*Message{
			{Role: RoleUser, Content: []*Part{NewTextPart("user"), existingOutputPart}},
		}

		result := injectInstructions(msgs, "new instructions")

		if len(result[0].Content) != 2 {
			t.Errorf("should not add additional output part when one exists")
		}
	})

	t.Run("does not mutate the caller's messages", func(t *testing.T) {
		original := &Message{Role: RoleUser, Content: []*Part{NewTextPart("user message")}}
		msgs := []*Message{original}

		result := injectInstructions(msgs, "output instructions")

		if len(original.Content) != 1 {
			t.Errorf("caller's message gained %d parts, want 0", len(original.Content)-1)
		}
		if msgs[0] != original {
			t.Error("caller's slice was reassigned in place")
		}
		if result[0] == original {
			t.Error("result should hold a copy of the target message, not the original")
		}
		if len(result[0].Content) != 2 {
			t.Fatalf("result message should have 2 parts, got %d", len(result[0].Content))
		}
	})

	t.Run("does not mutate a caller's shared content backing array", func(t *testing.T) {
		// Content with spare capacity: an in-place append would write into the
		// array the caller's other slice still points at.
		content := make([]*Part, 1, 4)
		content[0] = NewTextPart("user message")
		msgs := []*Message{{Role: RoleUser, Content: content}}

		injectInstructions(msgs, "output instructions")

		if got := content[:2][1]; got != nil {
			t.Errorf("injected into the caller's backing array: %+v", got)
		}
	})
}

func TestMediaFormatterRegistered(t *testing.T) {
	r := childRegistry(t)
	if f := r.LookupFormatter(OutputFormatMedia); f == nil {
		t.Fatalf("LookupFormatter(%q) = nil, want registered formatter", OutputFormatMedia)
	}
	const wantURI = "data:image/png;base64,abc"
	mediaModel := defineModel(r, "test/mediaModel", &ModelOptions{
		Supports: &ModelSupports{Output: []string{OutputFormatMedia}},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		part := NewMediaPart("image/png", wantURI)
		if cb != nil {
			if err := cb(ctx, &ModelResponseChunk{Content: []*Part{part}}); err != nil {
				return nil, err
			}
		}
		return &ModelResponse{
			Request: req,
			Message: NewModelMessage(part),
		}, nil
	})
	textOnlyModel := defineModel(r, "test/textOnlyForMedia", &ModelOptions{
		Supports: &ModelSupports{Output: []string{OutputFormatMedia}},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage("no media here"),
		}, nil
	})

	resp, err := r.Generate(context.Background(), WithModel(mediaModel), WithPrompt("draw"), WithOutputFormat(OutputFormatMedia))
	if err != nil {
		t.Fatalf("Generate(WithOutputFormat(OutputFormatMedia)) error = %v", err)
	}
	if resp.Request.Output.Format != OutputFormatMedia {
		t.Errorf("Output.Format = %q, want %q", resp.Request.Output.Format, OutputFormatMedia)
	}
	got, err := resp.OutputAs[string]()
	if err != nil {
		t.Fatalf("OutputAs[string]() error = %v", err)
	}
	if got != wantURI {
		t.Errorf("OutputAs[string]() = %q, want %q", got, wantURI)
	}

	t.Run("GenerateData returns media URI for media-only response", func(t *testing.T) {
		out, _, err := r.GenerateData[string](context.Background(), WithModel(mediaModel), WithPrompt("draw"), WithOutputFormat(OutputFormatMedia))
		if err != nil {
			t.Fatalf("GenerateData error = %v", err)
		}
		if out != wantURI {
			t.Errorf("GenerateData output = %q, want %q", out, wantURI)
		}
	})

	t.Run("GenerateDataStream yields media URI for media-only response", func(t *testing.T) {
		var finalOut string
		for v, err := range r.GenerateDataStream[string](context.Background(), WithModel(mediaModel), WithPrompt("draw"), WithOutputFormat(OutputFormatMedia)) {
			if err != nil {
				t.Fatalf("GenerateDataStream error = %v", err)
			}
			if v.Done {
				finalOut = v.Output
			}
		}
		if finalOut != wantURI {
			t.Errorf("GenerateDataStream final output = %q, want %q", finalOut, wantURI)
		}
	})

	t.Run("DataPrompt.Execute returns media URI for media-only response", func(t *testing.T) {
		p := r.DefineDataPrompt[any, string]("mediaPrompt", WithModel(mediaModel), WithPrompt("draw"), WithOutputFormat(OutputFormatMedia))
		out, _, err := p.Execute(context.Background(), nil)
		if err != nil {
			t.Fatalf("DataPrompt.Execute error = %v", err)
		}
		if out != wantURI {
			t.Errorf("DataPrompt.Execute output = %q, want %q", out, wantURI)
		}
	})

	t.Run("rejects text-only response when OutputFormatMedia is requested with schema", func(t *testing.T) {
		_, _, err := r.GenerateData[string](context.Background(), WithModel(textOnlyModel), WithPrompt("draw"), WithOutputFormat(OutputFormatMedia))
		if !errors.Is(err, status.ErrInvalidOutput) {
			t.Errorf("GenerateData(text-only) err = %v, want %v", err, status.ErrInvalidOutput)
		}
	})
}

func TestObjectEnums(t *testing.T) {
	t.Run("extracts top-level enum", func(t *testing.T) {
		schema := map[string]any{
			"type": "string",
			"enum": []any{"a", "b", "c"},
		}

		enums := objectEnums(schema)
		want := []string{"a", "b", "c"}
		if diff := cmp.Diff(want, enums); diff != "" {
			t.Errorf("objectEnums() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("extracts enum from nested property", func(t *testing.T) {
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"status": map[string]any{
					"type": "string",
					"enum": []any{"active", "inactive"},
				},
			},
		}

		enums := objectEnums(schema)
		want := []string{"active", "inactive"}
		if diff := cmp.Diff(want, enums); diff != "" {
			t.Errorf("objectEnums() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("handles []string enum values", func(t *testing.T) {
		schema := map[string]any{
			"type": "string",
			"enum": []string{"x", "y", "z"},
		}

		enums := objectEnums(schema)
		want := []string{"x", "y", "z"}
		if diff := cmp.Diff(want, enums); diff != "" {
			t.Errorf("objectEnums() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("returns nil for schema without enum", func(t *testing.T) {
		schema := map[string]any{"type": "string"}
		enums := objectEnums(schema)
		if enums != nil {
			t.Errorf("objectEnums() = %v, want nil", enums)
		}
	})
}

func TestConstrainedGenerateWithFormats(t *testing.T) {
	r := childRegistry(t)

	type FooBar struct {
		Foo string `json:"foo"`
	}

	JSON := `{"foo": "bar"}`
	JSONmd := "```json" + JSON + "```"

	modelOpts := ModelOptions{
		Label: "formatModel",
		Supports: &ModelSupports{
			Multiturn:   true,
			Tools:       true,
			SystemRole:  true,
			Media:       false,
			Constrained: ConstrainedSupportAll,
		},
	}

	formatModel := defineModel(r, "test/format", &modelOpts, func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: gr,
			Message: NewModelTextMessage(JSONmd),
		}, nil
	})

	t.Run("native constrained mode sends schema to model", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(formatModel),
			WithPrompt("generate json"),
			WithOutputType(FooBar{}),
		)
		if err != nil {
			t.Fatal(err)
		}

		if res.Request.Output == nil {
			t.Fatal("Output config should be set")
		}
		if !res.Request.Output.Constrained {
			t.Error("Constrained should be true for native mode")
		}
		if res.Request.Output.Schema == nil {
			t.Error("Schema should be set in output config")
		}
	})

	t.Run("simulated constrained mode injects instructions", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(formatModel),
			WithPrompt("generate json"),
			WithOutputType(FooBar{}),
			WithCustomConstrainedOutput(),
		)
		if err != nil {
			t.Fatal(err)
		}

		if res.Request.Output.Constrained {
			t.Error("Constrained should be false for simulated mode")
		}

		var foundOutputPart bool
		for _, msg := range res.Request.Messages {
			for _, part := range msg.Content {
				if part.Metadata != nil && part.Metadata["purpose"] == "output" {
					foundOutputPart = true
					if !strings.Contains(part.Text, "JSON format") {
						t.Error("Output instructions should mention JSON format")
					}
				}
			}
		}
		if !foundOutputPart {
			t.Error("Should inject output instructions in simulated mode")
		}
	})

	t.Run("empty output instructions disables injection", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(formatModel),
			WithPrompt("generate json"),
			WithOutputType(FooBar{}),
			WithOutputInstructions(""),
		)
		if err != nil {
			t.Fatal(err)
		}

		for _, msg := range res.Request.Messages {
			for _, part := range msg.Content {
				if part.Metadata != nil && part.Metadata["purpose"] == "output" {
					t.Error("Should not inject output part when instructions are empty string")
				}
			}
		}
		if res.Request.Output.Schema != nil {
			t.Error("Schema should not be set when using empty output instructions")
		}
	})

	t.Run("custom output instructions are used", func(t *testing.T) {
		customInstructions := "Please respond with valid JSON matching the schema"

		res, err := r.Generate(context.Background(), WithModel(formatModel),
			WithPrompt("generate json"),
			WithOutputType(FooBar{}),
			WithOutputInstructions(customInstructions),
		)
		if err != nil {
			t.Fatal(err)
		}

		var foundCustomInstructions bool
		for _, msg := range res.Request.Messages {
			for _, part := range msg.Content {
				if part.Text == customInstructions {
					foundCustomInstructions = true
				}
			}
		}
		if !foundCustomInstructions {
			t.Error("Custom output instructions should be injected")
		}
	})

	t.Run("parsed output is available", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(formatModel),
			WithPrompt("generate json"),
			WithOutputType(FooBar{}),
		)
		if err != nil {
			t.Fatal(err)
		}

		output, err := res.OutputAs[FooBar]()
		if err != nil {
			t.Fatalf("Output() error = %v", err)
		}

		if output.Foo != "bar" {
			t.Errorf("Output().Foo = %v, want %q", output.Foo, "bar")
		}
	})

	t.Run("the message keeps the model's text", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(formatModel),
			WithPrompt("generate json"),
			WithOutputType(FooBar{}),
		)
		if err != nil {
			t.Fatal(err)
		}

		// Parsing reads the message and never rewrites it, so the markdown
		// fence the model wrote stays in the text.
		if want := "```json" + JSON + "```"; res.Text() != want {
			t.Errorf("Text() = %q, want %q", res.Text(), want)
		}
	})
}

func TestDefaultFormats(t *testing.T) {
	expectedFormats := []string{
		OutputFormatText,
		OutputFormatJSON,
		OutputFormatJSONL,
		OutputFormatArray,
		OutputFormatEnum,
	}

	for _, format := range expectedFormats {
		t.Run(format+" is registered", func(t *testing.T) {
			formatter := r.reg.lookupValue("/format/" + format)
			if formatter == nil {
				t.Errorf("format %q not registered", format)
			}
			if f, ok := formatter.(Formatter); !ok || f.Name() != format {
				t.Errorf("registered format has wrong name")
			}
		})
	}
}
