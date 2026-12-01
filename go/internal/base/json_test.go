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

package base

import (
	"encoding/json"
	"reflect"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
)

func TestExtractJSONFromMarkdown(t *testing.T) {
	tests := []struct {
		desc string
		in   string
		want string
	}{
		{
			desc: "no markdown",
			in:   "abcdefg",
			want: "abcdefg",
		},
		{
			desc: "no markdown (with line breaks)",
			in:   "ab\ncd\nfg",
			want: "ab\ncd\nfg",
		},
		{
			desc: "simple markdown",
			in:   "```foo bar```",
			want: "```foo bar```",
		},
		{
			desc: "empty markdown",
			in:   "``` ```",
			want: "``` ```",
		},
		{
			desc: "json markdown",
			in:   "```json{\"a\":1}```",
			want: "{\"a\":1}",
		},
		{
			desc: "json multiple line markdown",
			in:   "```json\n{\"a\": 1}\n```",
			want: "{\"a\": 1}",
		},
		{
			desc: "returns first of multiple blocks",
			in:   "```json{\"a\":\n1}```\n```json\n{\"b\":\n1}```",
			want: "{\"a\":\n1}",
		},
		{
			desc: "yaml markdown",
			in:   "```yaml\nkey: 1\nanother-key: 2```",
			want: "```yaml\nkey: 1\nanother-key: 2```",
		},
		{
			desc: "yaml + json markdown",
			in:   "```yaml\nkey: 1\nanother-key: 2``` ```json\n{\"a\": 1}\n```",
			want: "{\"a\": 1}",
		},
		{
			desc: "json + yaml markdown",
			in:   "```json\n{\"a\": 1}\n``` ```yaml\nkey: 1\nanother-key: 2```",
			want: "{\"a\": 1}",
		},
		{
			desc: "uppercase JSON identifier",
			in:   "```JSON\n{\"a\": 1}\n```",
			want: "{\"a\": 1}",
		},
		{
			desc: "mixed case Json identifier",
			in:   "```Json\n{\"a\": 1}\n```",
			want: "{\"a\": 1}",
		},
		{
			desc: "plain code block without identifier",
			in:   "```\n{\"a\": 1}\n```",
			want: "{\"a\": 1}",
		},
		{
			desc: "plain code block with text before",
			in:   "Here is the result:\n\n```\n{\"title\": \"Pizza\"}\n```",
			want: "{\"title\": \"Pizza\"}",
		},
		{
			desc: "json block preferred over plain block",
			in:   "```\n{\"plain\": true}\n``` then ```json\n{\"json\": true}\n```",
			want: "{\"json\": true}",
		},
		{
			desc: "json block with spaces",
			in:   "``` json\n{\"a\": 1}\n```",
			want: "{\"a\": 1}",
		},
		{
			desc: "implicit json block",
			in:   "```{\"a\": 1}```",
			want: "{\"a\": 1}",
		},
		{
			desc: "implicit json block array",
			in:   "```[1, 2]```",
			want: "[1, 2]",
		},
	}
	for _, tc := range tests {
		t.Run(tc.desc, func(t *testing.T) {
			if diff := cmp.Diff(ExtractJSONFromMarkdown(tc.in), tc.want); diff != "" {
				t.Errorf("ExtractJSONFromMarkdown diff (+got -want):\n%s", diff)
			}
		})
	}
}

func TestSchemaAsMap(t *testing.T) {
	type Bar struct {
		Bar string
	}
	type Foo struct {
		BarField Bar
		Str      string
	}

	want := map[string]any{
		"additionalProperties": bool(false),
		"properties": map[string]any{
			"BarField": map[string]any{
				"additionalProperties": bool(false),
				"properties": map[string]any{
					"Bar": map[string]any{"type": string("string")},
				},
				"required": []any{string("Bar")},
				"type":     string("object"),
			},
			"Str": map[string]any{"type": string("string")},
		},
		"required": []any{string("BarField"), string("Str")},
		"type":     string("object"),
	}

	got := SchemaAsMap(InferJSONSchema(Foo{}))
	if diff := cmp.Diff(got, want); diff != "" {
		t.Errorf("SchemaAsMap diff (+got -want):\n%s", diff)
	}
}

func TestSchemaAsMapRecursive(t *testing.T) {
	type Node struct {
		Value    string  `json:"value,omitempty"`
		Children []*Node `json:"children,omitempty"`
	}

	got := SchemaAsMap(InferJSONSchema(Node{}))

	// The root stays expanded; the self-reference points at a definition of
	// the same schema, so the schema is closed at every level.
	node := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"properties": map[string]any{
			"value": map[string]any{"type": "string"},
			"children": map[string]any{
				"type":  "array",
				"items": map[string]any{"$ref": "#/$defs/Node"},
			},
		},
	}
	want := map[string]any{"$defs": map[string]any{"Node": node}}
	for k, v := range node {
		want[k] = v
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("SchemaAsMap diff (-want +got):\n%s", diff)
	}
}

// recursiveA and recursiveB refer to each other.
type recursiveA struct {
	Name string      `json:"name"`
	B    *recursiveB `json:"b,omitempty"`
}

type recursiveB struct {
	A []recursiveA `json:"a"`
}

type recursiveTree[T any] struct {
	Value    T                   `json:"value"`
	Children []*recursiveTree[T] `json:"children,omitempty"`
}

type recursiveMarshaler struct {
	Next *recursiveMarshaler `json:"next,omitempty"`
}

func (recursiveMarshaler) MarshalJSON() ([]byte, error) { return []byte(`"x"`), nil }

func TestInferJSONSchema_RecursiveTypes(t *testing.T) {
	type Node struct {
		Name     string  `json:"name"`
		Children []*Node `json:"children"`
	}
	type Doc struct {
		Title string `json:"title"`
		Root  Node   `json:"root"`
	}

	t.Run("mutual recursion", func(t *testing.T) {
		got := SchemaAsMap(InferJSONSchema(recursiveA{}))
		defs, _ := got["$defs"].(map[string]any)
		if len(defs) != 1 || defs["recursiveA"] == nil {
			t.Fatalf("$defs = %v, want only recursiveA", defs)
		}
		b := got["properties"].(map[string]any)["b"].(map[string]any)
		items := b["properties"].(map[string]any)["a"].(map[string]any)["items"]
		if diff := cmp.Diff(map[string]any{"$ref": "#/$defs/recursiveA"}, items); diff != "" {
			t.Errorf("b.a.items diff (-want +got):\n%s", diff)
		}
	})

	t.Run("recursive type below the root", func(t *testing.T) {
		got := SchemaAsMap(InferJSONSchema(Doc{}))
		defs, _ := got["$defs"].(map[string]any)
		root := got["properties"].(map[string]any)["root"]
		if diff := cmp.Diff(defs["Node"], root); diff != "" {
			t.Errorf("$defs.Node and properties.root differ (-def +root):\n%s", diff)
		}
	})

	t.Run("slice of a recursive type", func(t *testing.T) {
		got := SchemaAsMap(InferJSONSchema([]Node{}))
		if got["type"] != "array" || got["$defs"].(map[string]any)["Node"] == nil {
			t.Errorf("schema = %v, want an array with $defs.Node", got)
		}
	})

	t.Run("generic type", func(t *testing.T) {
		got := SchemaAsMap(InferJSONSchema(recursiveTree[string]{}))
		defs, _ := got["$defs"].(map[string]any)
		if len(defs) != 1 {
			t.Fatalf("$defs = %v, want one definition", defs)
		}
		if _, ok := defs["recursiveTree_string"]; !ok {
			t.Errorf("$defs = %v, want recursiveTree_string", defs)
		}
	})

	t.Run("same name in two scopes", func(t *testing.T) {
		other := func() reflect.Type {
			type Node struct {
				Next *Node `json:"next"`
			}
			return reflect.TypeOf(Node{})
		}()
		d := newSchemaDefs()
		refs := []string{d.ref(reflect.TypeOf(Node{})), d.ref(other), d.ref(reflect.TypeOf(Node{}))}
		want := []string{"#/$defs/Node", "#/$defs/Node_2", "#/$defs/Node"}
		if diff := cmp.Diff(want, refs); diff != "" {
			t.Errorf("refs diff (-want +got):\n%s", diff)
		}
	})

	t.Run("generic type argument from another package", func(t *testing.T) {
		got := SchemaAsMap(InferJSONSchema(recursiveTree[time.Duration]{}))
		defs, _ := got["$defs"].(map[string]any)
		if _, ok := defs["recursiveTree_Duration"]; !ok {
			t.Errorf("$defs = %v, want recursiveTree_Duration", defs)
		}
	})

	t.Run("json.Marshaler stays open", func(t *testing.T) {
		got := SchemaAsMap(InferJSONSchema(recursiveMarshaler{}))
		if _, ok := got["$defs"]; ok {
			t.Errorf("schema = %v, want no $defs", got)
		}
	})

	t.Run("validates nested levels", func(t *testing.T) {
		schema := SchemaAsMap(InferJSONSchema(Node{}))
		valid := map[string]any{"name": "a", "children": []any{map[string]any{"name": "b", "children": []any{}}}}
		if err := ValidateValue(valid, schema); err != nil {
			t.Errorf("ValidateValue(valid) = %v", err)
		}
		invalid := map[string]any{"name": "a", "children": []any{map[string]any{"name": "b", "children": []any{map[string]any{"name": "c"}}}}}
		if err := ValidateValue(invalid, schema); err == nil {
			t.Error("ValidateValue() accepted a grandchild missing children")
		}
	})
}

func TestInferJSONSchema_SharedType(t *testing.T) {
	type Shared struct {
		Amount float64 `json:"amount"`
	}
	type Prizes struct {
		First  Shared `json:"first"`
		Second Shared `json:"second"`
	}

	schema := SchemaAsMap(InferJSONSchema(Prizes{}))
	properties, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatal("expected properties in schema")
	}

	// A non-recursive shared struct type should produce the same full schema
	// for every occurrence rather than collapsing to {additionalProperties: true}.
	want := map[string]any{
		"additionalProperties": false,
		"type":                 "object",
		"required":             []any{"amount"},
		"properties": map[string]any{
			"amount": map[string]any{"type": "number"},
		},
	}
	for _, name := range []string{"first", "second"} {
		got, ok := properties[name].(map[string]any)
		if !ok {
			t.Fatalf("expected %q property in schema", name)
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("%q schema mismatch (-want +got):\n%s", name, diff)
		}
	}
}

type testStringer struct {
	Value string
}

func (s testStringer) MarshalJSON() ([]byte, error) {
	return json.Marshal(s.Value)
}

func TestInferJSONSchema_SharedTypeWithMarshaler(t *testing.T) {
	type Container struct {
		A testStringer
		B testStringer
	}
	schema := SchemaAsMap(InferJSONSchema(Container{}))
	properties, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatal("expected properties in schema")
	}

	a, ok := properties["A"].(map[string]any)
	if !ok {
		t.Fatal("expected 'A' property in schema")
	}
	b, ok := properties["B"].(map[string]any)
	if !ok {
		t.Fatal("expected 'B' property in schema")
	}
	if diff := cmp.Diff(a, b); diff != "" {
		t.Errorf("expected A and B to have identical schemas, diff:\n%s", diff)
	}
}

// TestInferJSONSchema_SharedTimeFields is a regression test for issue #5200:
// `time.Time` used in two fields of the same struct must produce the correct
// `{type: string, format: date-time}` schema for both fields.
func TestInferJSONSchema_SharedTimeFields(t *testing.T) {
	type Input struct {
		StartsAfter  *time.Time `json:"starts_after,omitempty"`
		StartsBefore *time.Time `json:"starts_before,omitempty"`
	}

	schema := SchemaAsMap(InferJSONSchema(Input{}))
	properties, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatal("expected properties in schema")
	}

	want := map[string]any{
		"type":   "string",
		"format": "date-time",
	}
	for _, name := range []string{"starts_after", "starts_before"} {
		got, ok := properties[name].(map[string]any)
		if !ok {
			t.Fatalf("expected %q property in schema", name)
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("%q schema mismatch (-want +got):\n%s", name, diff)
		}
	}
}

// TestInferJSONSchema_RecursiveSharedType verifies that a recursive type
// used in multiple fields of the same struct still produces a usable schema
// for every occurrence. Both fields should expand the same way; recursion is
// only broken at the self-reference inside the type, not across siblings.
func TestInferJSONSchema_RecursiveSharedType(t *testing.T) {
	type Node struct {
		Value    string  `json:"value,omitempty"`
		Children []*Node `json:"children,omitempty"`
	}
	type Pair struct {
		Left  Node `json:"left"`
		Right Node `json:"right"`
	}

	schema := SchemaAsMap(InferJSONSchema(Pair{}))
	properties, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatal("expected properties in schema")
	}

	left, ok := properties["left"].(map[string]any)
	if !ok {
		t.Fatal("expected 'left' property in schema")
	}
	right, ok := properties["right"].(map[string]any)
	if !ok {
		t.Fatal("expected 'right' property in schema")
	}
	if diff := cmp.Diff(left, right); diff != "" {
		t.Errorf("expected 'left' and 'right' schemas to match, diff:\n%s", diff)
	}
	if left["type"] != "object" {
		t.Errorf("expected left.type=object, got %v", left["type"])
	}
	leftProps, ok := left["properties"].(map[string]any)
	if !ok {
		t.Fatal("expected 'left' to have properties")
	}
	if _, ok := leftProps["value"]; !ok {
		t.Errorf("expected 'left' schema to expose 'value' field, got %v", leftProps)
	}
}
