// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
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
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"genkit.dev/genkit/plugins/internal/plugintest"
)

var personArray = map[string]any{
	"type": "array",
	"items": map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"name": map[string]any{"type": "string"}},
		"required":             []any{"name"},
		"additionalProperties": false,
	},
}

func TestHasObjectRoot(t *testing.T) {
	for _, tc := range []struct {
		schema map[string]any
		want   bool
	}{
		{map[string]any{"type": "object", "properties": map[string]any{}}, true},
		{map[string]any{"properties": map[string]any{"a": map[string]any{"type": "string"}}}, false},
		{personArray, false},
		{map[string]any{"type": "string", "enum": []any{"a", "b"}}, false},
		{map[string]any{"type": "integer"}, false},
		{map[string]any{"anyOf": []any{map[string]any{"type": "object"}, map[string]any{"type": "string"}}}, false},
		{map[string]any{"type": []any{"object", "null"}}, false},
		{map[string]any{"$ref": "#/definitions/Foo", "definitions": map[string]any{"Foo": map[string]any{"type": "object"}}}, true},
		{map[string]any{"$ref": "#/$defs/Foo", "$defs": map[string]any{"Foo": map[string]any{"type": "object"}}}, true},
		{map[string]any{"$schema": "http://json-schema.org/draft-07/schema#", "$ref": "#/$defs/Foo", "$defs": map[string]any{"Foo": map[string]any{"type": "object"}}}, true},
		// OpenAI does not resolve escaped names or allow keywords beside $ref.
		{map[string]any{"$ref": "#/$defs/a~1b", "$defs": map[string]any{"a/b": map[string]any{"type": "object"}}}, false},
		{map[string]any{"$ref": "#/$defs/Foo", "description": "d", "$defs": map[string]any{"Foo": map[string]any{"type": "object"}}}, false},
		{map[string]any{"$ref": "#/$defs/A", "$defs": map[string]any{"A": map[string]any{"$ref": "#/$defs/B", "title": "A"}, "B": map[string]any{"type": "object"}}}, false},
		{map[string]any{"$ref": "#/$defs/A", "$defs": map[string]any{"A": map[string]any{"$ref": "#/$defs/B"}, "B": map[string]any{"type": "object"}}}, true},
		{map[string]any{"$ref": "#/$defs/Foo", "$defs": map[string]any{"Foo": personArray}}, false},
		{map[string]any{"$ref": "#/$defs/Missing", "$defs": map[string]any{}}, false},
		{map[string]any{"$ref": "#/$defs/A", "$defs": map[string]any{"A": map[string]any{"$ref": "#/$defs/A"}}}, false},
		{map[string]any{"$ref": "#/$defs/Foo/properties/a", "$defs": map[string]any{"Foo": map[string]any{"type": "object"}}}, false},
	} {
		if got := hasObjectRoot(tc.schema); got != tc.want {
			t.Errorf("hasObjectRoot(%v) = %v, want %v", tc.schema, got, tc.want)
		}
	}
}

func TestWrapSchemaRoot(t *testing.T) {
	got := wrapSchemaRoot(personArray)
	want := map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"value": personArray},
		"required":             []any{"value"},
		"additionalProperties": false,
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("wrapSchemaRoot() = %v, want %v", got, want)
	}
}

func TestWrapSchemaRootMovesRefWithSiblingsIntoAnyOf(t *testing.T) {
	person := map[string]any{"type": "object", "properties": map[string]any{"name": map[string]any{"type": "string"}}}
	schema := map[string]any{
		"$ref":        "#/$defs/Person",
		"description": "a person",
		"$defs":       map[string]any{"Person": person},
	}
	got := wrapSchemaRoot(schema)
	want := map[string]any{
		"type": "object",
		"properties": map[string]any{"value": map[string]any{
			"anyOf":       []any{map[string]any{"$ref": "#/$defs/Person"}},
			"description": "a person",
		}},
		"required":             []any{"value"},
		"additionalProperties": false,
		"$defs":                map[string]any{"Person": person},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("wrapSchemaRoot() = %v, want %v", got, want)
	}
}

func TestWrapSchemaRootKeepsDefinitionsAtRoot(t *testing.T) {
	schema := map[string]any{
		"$schema":     "https://json-schema.org/draft/2020-12/schema",
		"type":        "array",
		"items":       map[string]any{"$ref": "#/$defs/Item"},
		"$defs":       map[string]any{"Item": map[string]any{"type": "string"}},
		"definitions": map[string]any{"Old": map[string]any{"type": "number"}},
	}
	got := wrapSchemaRoot(schema)
	for _, k := range []string{"$schema", "$defs", "definitions"} {
		if !reflect.DeepEqual(got[k], schema[k]) {
			t.Errorf("wrapped[%q] = %v, want %v at the root", k, got[k], schema[k])
		}
	}
	inner := got["properties"].(map[string]any)["value"]
	wantInner := map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/Item"}}
	if !reflect.DeepEqual(inner, wantInner) {
		t.Errorf("wrapped value schema = %v, want %v", inner, wantInner)
	}
	if _, ok := schema["properties"]; ok {
		t.Error("wrapSchemaRoot mutated its input")
	}
}

func TestWrapSchemaRootHoistsLocalRefs(t *testing.T) {
	first := map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"n": map[string]any{"type": "number"}},
		"required":             []any{"n"},
		"additionalProperties": false,
	}
	schema := map[string]any{
		"type": "array",
		"items": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"first":  first,
				"second": map[string]any{"$ref": "#/items/properties/first"},
				"all":    map[string]any{"$ref": "#"},
				"a":      map[string]any{"$ref": "#/$defs/value"},
				"remote": map[string]any{"$ref": "https://example.com/schema"},
				"gone":   map[string]any{"$ref": "#/nowhere"},
			},
			"default": map[string]any{"$ref": "#/items"},
		},
		// A definition already named "value" pushes the hoisted root to
		// "value_2".
		"$defs": map[string]any{"value": map[string]any{"type": "string"}},
	}
	got := wrapSchemaRoot(schema)

	want := map[string]any{
		"type":                 "object",
		"required":             []any{"value"},
		"additionalProperties": false,
		"properties":           map[string]any{"value": map[string]any{"$ref": "#/$defs/value_2"}},
		"$defs": map[string]any{
			"value": map[string]any{"type": "string"},
			"value_2": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"first":  map[string]any{"$ref": "#/$defs/value_items_properties_first"},
						"second": map[string]any{"$ref": "#/$defs/value_items_properties_first"},
						"all":    map[string]any{"$ref": "#/$defs/value_2"},
						"a":      map[string]any{"$ref": "#/$defs/value"},
						"remote": map[string]any{"$ref": "https://example.com/schema"},
						"gone":   map[string]any{"$ref": "#/nowhere"},
					},
					"default": map[string]any{"$ref": "#/items"},
				},
			},
			"value_items_properties_first": first,
		},
	}
	if !reflect.DeepEqual(got, want) {
		gotJSON, _ := json.MarshalIndent(got, "", "  ")
		t.Errorf("wrapSchemaRoot() =\n%s", gotJSON)
	}
	if ref := schema["items"].(map[string]any)["properties"].(map[string]any)["all"].(map[string]any)["$ref"]; ref != "#" {
		t.Errorf("wrapSchemaRoot mutated its input: $ref = %v", ref)
	}
}

func TestWrappedSchemaResolvesLocalRefs(t *testing.T) {
	// A recursive tree, as an array root: "#" refers back to the array and
	// "#/items" to its item, both of which move under the wrapper.
	schema := map[string]any{
		"type": "array",
		"items": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"name": map[string]any{"type": "string"},
				"kids": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/items"}},
				"all":  map[string]any{"$ref": "#"},
			},
			"required": []any{"name"},
		},
	}
	wrapped := wrapSchemaRoot(schema)
	valid := map[string]any{"value": []any{map[string]any{
		"name": "a",
		"kids": []any{map[string]any{"name": "b"}},
		"all":  []any{map[string]any{"name": "c"}},
	}}}
	if err := plugintest.ValidateValue(valid, wrapped); err != nil {
		t.Errorf("valid tree failed validation: %v", err)
	}
	invalid := map[string]any{"value": []any{map[string]any{
		"name": "a",
		"kids": []any{map[string]any{"name": 1}},
	}}}
	if err := plugintest.ValidateValue(invalid, wrapped); err == nil {
		t.Error("a kid with a numeric name passed validation, want the rewritten $ref enforced")
	}
}

// personDefs is a $defs map whose Person has a name that other schemas refer
// into, plus a definition already holding the name that ref would hoist to.
func personDefs() map[string]any {
	return map[string]any{
		"Person": map[string]any{
			"type":                 "object",
			"properties":           map[string]any{"name": map[string]any{"type": "string", "minLength": 1}},
			"required":             []any{"name"},
			"additionalProperties": false,
		},
		"Person_properties_name": map[string]any{"type": "number"},
	}
}

func TestWrapSchemaRootTreatsNamesAsNames(t *testing.T) {
	// const, enum, default and examples are data only in keyword position.
	// As property or definition names they hold schemas, and refs to and
	// from them are rewritten like any other.
	inner := map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"n": map[string]any{"type": "number"}},
		"required":             []any{"n"},
		"additionalProperties": false,
	}
	schema := map[string]any{
		"type": "array",
		"items": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"default": inner,
				"other":   map[string]any{"$ref": "#/items/properties/default"},
				"const":   map[string]any{"$ref": "#/items/properties/default"},
			},
			"required":             []any{"default", "other", "const"},
			"additionalProperties": false,
		},
		"$defs": map[string]any{"examples": map[string]any{"$ref": "#/items/properties/default"}},
	}
	got := wrapSchemaRoot(schema)

	const target = "#/$defs/value_items_properties_default"
	defs := got["$defs"].(map[string]any)
	if !reflect.DeepEqual(defs["value_items_properties_default"], inner) {
		t.Errorf("$defs = %v, want the default property hoisted", defs)
	}
	if ref := defs["examples"].(map[string]any)["$ref"]; ref != target {
		t.Errorf("examples definition $ref = %v, want %v", ref, target)
	}
	props := got["properties"].(map[string]any)["value"].(map[string]any)["items"].(map[string]any)["properties"].(map[string]any)
	for _, name := range []string{"default", "other", "const"} {
		if ref := props[name].(map[string]any)["$ref"]; ref != target {
			t.Errorf("property %q $ref = %v, want %v", name, ref, target)
		}
	}
	valid := map[string]any{"value": []any{map[string]any{
		"default": map[string]any{"n": 1}, "other": map[string]any{"n": 2}, "const": map[string]any{"n": 3},
	}}}
	if err := plugintest.ValidateValue(valid, got); err != nil {
		t.Errorf("valid value failed validation: %v", err)
	}
	invalid := map[string]any{"value": []any{map[string]any{
		"default": map[string]any{"n": 1}, "other": map[string]any{"n": "x"}, "const": map[string]any{"n": 3},
	}}}
	if err := plugintest.ValidateValue(invalid, got); err == nil {
		t.Error("a non-numeric other.n passed validation, want the rewritten $ref enforced")
	}
}

func TestWrapSchemaRootHoistsRefsIntoDefinitions(t *testing.T) {
	schema := map[string]any{
		"type":  "array",
		"items": map[string]any{"$ref": "#/$defs/Person/properties/name"},
		"$defs": personDefs(),
	}
	got := wrapSchemaRoot(schema)

	want := map[string]any{
		"type":                 "object",
		"required":             []any{"value"},
		"additionalProperties": false,
		"properties": map[string]any{"value": map[string]any{
			"type":  "array",
			"items": map[string]any{"$ref": "#/$defs/Person_properties_name_2"},
		}},
		"$defs": map[string]any{
			"Person": map[string]any{
				"type":                 "object",
				"properties":           map[string]any{"name": map[string]any{"$ref": "#/$defs/Person_properties_name_2"}},
				"required":             []any{"name"},
				"additionalProperties": false,
			},
			"Person_properties_name":   map[string]any{"type": "number"},
			"Person_properties_name_2": map[string]any{"type": "string", "minLength": 1},
		},
	}
	if !reflect.DeepEqual(got, want) {
		gotJSON, _ := json.MarshalIndent(got, "", "  ")
		t.Errorf("wrapSchemaRoot() =\n%s", gotJSON)
	}
	if err := plugintest.ValidateValue(map[string]any{"value": []any{"Ann"}}, got); err != nil {
		t.Errorf("valid value failed validation: %v", err)
	}
	if err := plugintest.ValidateValue(map[string]any{"value": []any{""}}, got); err == nil {
		t.Error("an empty name passed validation, want minLength enforced")
	}
}

func TestUnwrapText(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{`{"value":[{"name":"a"}]}`, `[{"name":"a"}]`},
		{`{"value": {"b":1,"a":2}}`, `{"b":1,"a":2}`},
		{`{"value":0}`, `0`},
		{`{"value":false}`, `false`},
		{`{"value":""}`, `""`},
		{`[1,2]`, `[1,2]`},
		{`{"other":1}`, `{"other":1}`},
		{`not json`, `not json`},
		// Only an object whose sole key is value is the wrapper.
		{`{"value":1,"other":2}`, `{"value":1,"other":2}`},
		{`{"other":2,"value":1}`, `{"other":2,"value":1}`},
		// A reply cut off mid-value (finish_reason length) loses the prefix.
		{`{"value":[{"name":"a"},{"na`, `[{"name":"a"},{"na`},
		{`{"value": [1, 2`, `[1, 2`},
		// A fenced reply, with or without its closing fence.
		{"```json\n{\"value\":[1,2]}\n```", `[1,2]`},
		{"```\n{\"value\":[1,2]}\n```\n", `[1,2]`},
		{"```json\n{\"value\":[1,", `[1,`},
		{"```json\n[1,2]\n```", "```json\n[1,2]\n```"},
	} {
		if got := unwrapText(tc.in, false); got != tc.want {
			t.Errorf("unwrapText(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func runUnwrapper(deltas []string) string {
	u := &streamUnwrapper{}
	var b strings.Builder
	for _, d := range deltas {
		b.WriteString(u.push(d))
	}
	b.WriteString(u.flush(false))
	return b.String()
}

func TestStreamUnwrapper(t *testing.T) {
	full := `{"value":[{"name":"a"},{"name":"b"}]}`
	want := `[{"name":"a"},{"name":"b"}]`
	for _, tc := range []struct {
		name   string
		deltas []string
		want   string
	}{
		{"whole", []string{full}, want},
		{"one character at a time", strings.Split(full, ""), want},
		{"token-sized", []string{`{"`, `value`, `":[`, `{"name":"a"}`, `,{"name":"b"}`, `]}`}, want},
		{"pretty-printed", []string{"{\n  \"value\": ", "[1, 2]\n", "}\n"}, "[1, 2]"},
		{"nested braces in the value", []string{`{"value":{"a":{"b":1}}}`}, `{"a":{"b":1}}`},
		{"object closing before the array", []string{`{"value":[{"a":1}`, `]}`}, `[{"a":1}]`},
		{"scalar", []string{`{"value":"he`, `llo"}`}, `"hello"`},
		{"spaced opening whole", []string{"{" + strings.Repeat(" ", 42) + `"value":1}`}, "1"},
		{"spaced opening one character at a time", strings.Split("{"+strings.Repeat(" ", 42)+`"value":1}`, ""), "1"},
		{"not a wrapper", []string{`[1,`, `2]`}, `[1,2]`},
		{"key that only starts like the wrapper's", strings.Split(`{"valuable":1}`, ""), `{"valuable":1}`},
		{"other object one character at a time", strings.Split(`{"other":1}`, ""), `{"other":1}`},
		{"long object that is not a wrapper", []string{`{"other":1,"more":"text that is long enough to decide"}`}, `{"other":1,"more":"text that is long enough to decide"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := runUnwrapper(tc.deltas); got != tc.want {
				t.Errorf("unwrapped stream = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestStreamUnwrapperNeverEmitsTheClosingBraceEarly(t *testing.T) {
	u := &streamUnwrapper{}
	emitted := u.push(`{"value":[1,2`) + u.push(`]}`)
	if emitted != "[1,2]" {
		t.Errorf("emitted before flush = %q, want %q", emitted, "[1,2]")
	}
	if rest := u.flush(false); rest != "" {
		t.Errorf("flush() = %q, want nothing left", rest)
	}
}

func TestUnwrapKeepsTheValuesBraceWhenCutOff(t *testing.T) {
	// The wrapper's brace never came, so the last brace is the value's.
	cut := `{"value":["a}`
	if got, want := unwrapText(cut, true), `["a}`; got != want {
		t.Errorf("unwrapText(%q, cut off) = %q, want %q", cut, got, want)
	}
	u := &streamUnwrapper{}
	if got, want := u.push(cut)+u.flush(true), `["a}`; got != want {
		t.Errorf("streamed %q, cut off = %q, want %q", cut, got, want)
	}
	// A whole reply still loses the wrapper's brace.
	if got, want := unwrapText(`{"value":["a}"]}`, false), `["a}"]`; got != want {
		t.Errorf("unwrapText of a whole reply = %q, want %q", got, want)
	}
}

func TestStreamUnwrapperWithKeysBesideTheValue(t *testing.T) {
	// Chunks can't know keys follow the value until they arrive, so they are
	// unwrapped as far as the reply looks like a wrapper, while the final
	// text, which sees the whole object, keeps it as sent.
	reply := `{"value":[{"name":"a"}],"x":1}`
	if got, want := runUnwrapper(strings.Split(reply, "")), `[{"name":"a"}],"x":1`; got != want {
		t.Errorf("streamed = %q, want %q", got, want)
	}
	if got := unwrapText(reply, false); got != reply {
		t.Errorf("unwrapText = %q, want it unchanged", got)
	}
}

func TestStreamUnwrapperDropsWhitespaceAfterTheColonHoweverSplit(t *testing.T) {
	spaced := "{ \"value\" :\n  [1, 2] }\n"
	for i := 0; i <= len(spaced); i++ {
		if got := runUnwrapper([]string{spaced[:i], spaced[i:]}); got != "[1, 2]" {
			t.Errorf("split at %d: got %q, want %q", i, got, "[1, 2]")
		}
	}
}
