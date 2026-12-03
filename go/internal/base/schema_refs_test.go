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

package base

import (
	"encoding/json"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestInlineSchemaRefs(t *testing.T) {
	open := map[string]any{"type": "object", "additionalProperties": true}
	tests := []struct {
		name, in string
		want     map[string]any
	}{
		{
			name: "recursion is cut to an open object",
			in:   `{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/Node"}}},"$defs":{"Node":{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/Node"}}}}}}`,
			want: map[string]any{"type": "object", "properties": map[string]any{"kids": map[string]any{"type": "array", "items": map[string]any{
				"type": "object", "properties": map[string]any{"kids": map[string]any{"type": "array", "items": open}},
			}}}},
		},
		{
			name: "legacy definitions, escaped names and keywords beside a ref",
			in:   `{"type":"object","properties":{"a":{"$ref":"#/definitions/x~1y","description":"d"}},"definitions":{"x/y":{"type":"string","description":"x"}}}`,
			want: map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string", "description": "d"}}},
		},
		{
			name: "a definition reused without recursion is inlined each time",
			in:   `{"type":"object","properties":{"a":{"$ref":"#/$defs/P"},"b":{"$ref":"#/$defs/P"}},"$defs":{"P":{"type":"number"}}}`,
			want: map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "number"}, "b": map[string]any{"type": "number"}}},
		},
		{
			name: "a root $ref is resolved and its definitions removed",
			in:   `{"$ref":"#/$defs/Node","description":"root","$defs":{"Node":{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/Node"}}}}}}`,
			want: map[string]any{"type": "object", "description": "root", "properties": map[string]any{"kids": map[string]any{"type": "array", "items": open}}},
		},
		{
			name: "refs into a definition, with escaped segments and array indexes",
			in:   `{"type":"object","properties":{"a":{"$ref":"#/$defs/P/properties/name"},"b":{"$ref":"#/$defs/a~1b/properties/c%20d~0e"},"c":{"$ref":"#/definitions/U/anyOf/1"}},"$defs":{"P":{"type":"object","properties":{"name":{"type":"string"}}},"a/b":{"type":"object","properties":{"c d~e":{"type":"integer"}}}},"definitions":{"U":{"anyOf":[{"type":"string"},{"type":"boolean"}]}}}`,
			want: map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}, "b": map[string]any{"type": "integer"}, "c": map[string]any{"type": "boolean"}}},
		},
		{
			name: "a ref into a recursive definition is cut when it repeats",
			in:   `{"type":"object","properties":{"kids":{"$ref":"#/$defs/Node/properties/kids"}},"$defs":{"Node":{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/Node"}}}}}}`,
			want: map[string]any{"type": "object", "properties": map[string]any{"kids": map[string]any{"type": "array", "items": map[string]any{
				"type": "object", "properties": map[string]any{"kids": map[string]any{"type": "array", "items": open}},
			}}}},
		},
		{
			name: "a ref to a missing definition becomes an open object",
			in:   `{"type":"object","properties":{"a":{"$ref":"#/$defs/Missing"},"b":{"$ref":"#/$defs/P/properties/nope","description":"d"}},"$defs":{"P":{"type":"number"}}}`,
			want: map[string]any{"type": "object", "properties": map[string]any{"a": open, "b": map[string]any{"type": "object", "additionalProperties": true, "description": "d"}}},
		},
		{
			name: "other refs and a property named definitions are kept",
			in:   `{"type":"object","properties":{"definitions":{"type":"string"},"u":{"$ref":"https://example.com/u.json"}},"$defs":{"P":{"type":"number"}}}`,
			want: map[string]any{"type": "object", "properties": map[string]any{"definitions": map[string]any{"type": "string"}, "u": map[string]any{"$ref": "https://example.com/u.json"}}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var in map[string]any
			if err := json.Unmarshal([]byte(tt.in), &in); err != nil {
				t.Fatal(err)
			}
			before := JSONString(in)
			if diff := cmp.Diff(tt.want, InlineSchemaRefs(in)); diff != "" {
				t.Errorf("InlineSchemaRefs() diff (-want +got):\n%s", diff)
			}
			if JSONString(in) != before {
				t.Error("InlineSchemaRefs() modified its input")
			}
		})
	}

	t.Run("a schema without definitions is returned as is", func(t *testing.T) {
		in := map[string]any{"type": "string"}
		if got := InlineSchemaRefs(in); len(got) != 1 || got["type"] != "string" {
			t.Errorf("InlineSchemaRefs() = %v", got)
		}
	})
}

func TestIsRecursiveSchema(t *testing.T) {
	for in, want := range map[string]bool{
		`{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/Node"}}},"$defs":{"Node":{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/Node"}}}}}}`: true,
		`{"$ref":"#/$defs/A","$defs":{"A":{"type":"object","properties":{"b":{"$ref":"#/$defs/B"}}},"B":{"type":"object","properties":{"a":{"$ref":"#/$defs/A"}}}}}`:                                         true,
		`{"type":"object","properties":{"a":{"$ref":"#/$defs/P"},"b":{"$ref":"#/$defs/P"}},"$defs":{"P":{"type":"number"}}}`:                                                                                 false,
		`{"type":"object","properties":{"a":{"$ref":"#/$defs/Missing"}},"$defs":{"P":{"type":"number"}}}`:                                                                                                    false,
		`{"type":"object","properties":{"a":{"type":"string"}}}`:                                                                                                                                             false,
	} {
		var schema map[string]any
		if err := json.Unmarshal([]byte(in), &schema); err != nil {
			t.Fatal(err)
		}
		if got := IsRecursiveSchema(schema); got != want {
			t.Errorf("IsRecursiveSchema(%s) = %v, want %v", in, got, want)
		}
	}
}
