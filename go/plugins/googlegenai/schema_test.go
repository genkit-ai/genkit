// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"encoding/json"
	"github.com/firebase/genkit/go/ai"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
)

func TestToGeminiSchema(t *testing.T) {
	tests := []struct {
		name         string
		genkitSchema map[string]any
		want         *genai.Schema
		wantErr      bool
	}{
		{
			name: "string type",
			genkitSchema: map[string]any{
				"type": "string",
			},
			want: &genai.Schema{
				Type: genai.TypeString,
			},
		},
		{
			name: "array type [string, null]",
			genkitSchema: map[string]any{
				"type": []any{"string", "null"},
			},
			want: &genai.Schema{
				Type:     genai.TypeString,
				Nullable: genai.Ptr(true),
			},
		},
		{
			name: "array type [null, integer]",
			genkitSchema: map[string]any{
				"type": []any{"null", "integer"},
			},
			want: &genai.Schema{
				Type:     genai.TypeInteger,
				Nullable: genai.Ptr(true),
			},
		},
		{
			name: "array type [null]",
			genkitSchema: map[string]any{
				"type": []any{"null"},
			},
			want: &genai.Schema{
				Nullable: genai.Ptr(true),
			},
		},
		{
			name: "array type [array, null] with items",
			genkitSchema: map[string]any{
				"type": []any{"array", "null"},
				"items": map[string]any{
					"type": "number",
				},
			},
			want: &genai.Schema{
				Type:     genai.TypeArray,
				Nullable: genai.Ptr(true),
				Items: &genai.Schema{
					Type: genai.TypeNumber,
				},
			},
		},
		{
			name: "object with array-typed property (MCP reverse_list style)",
			genkitSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"numbers": map[string]any{
						"type": []any{"array", "null"},
						"items": map[string]any{
							"type": "number",
						},
						"description": "List of numbers to reverse",
					},
				},
				"required": []any{"numbers"},
			},
			want: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"numbers": {
						Type:     genai.TypeArray,
						Nullable: genai.Ptr(true),
						Items: &genai.Schema{
							Type: genai.TypeNumber,
						},
						Description: "List of numbers to reverse",
					},
				},
				Required: []string{"numbers"},
			},
		},
		{
			name: "anyOf with []any (as decoded by json.Unmarshal)",
			genkitSchema: map[string]any{
				"anyOf": []any{
					map[string]any{"type": "string"},
					map[string]any{"type": "null"},
				},
				"title":       "Domain",
				"description": "A domain",
			},
			want: &genai.Schema{
				Type:        genai.TypeString,
				Title:       "Domain",
				Description: "A domain",
			},
		},
		{
			name: "anyOf with []map[string]any",
			genkitSchema: map[string]any{
				"anyOf": []map[string]any{
					{"type": "string"},
					{"type": "null"},
				},
				"title":       "Domain",
				"description": "A domain",
			},
			want: &genai.Schema{
				Type:        genai.TypeString,
				Title:       "Domain",
				Description: "A domain",
			},
		},
		{
			name: "anyOf with subschema using array type",
			genkitSchema: map[string]any{
				"anyOf": []any{
					map[string]any{"type": []any{"string", "null"}},
				},
				"title": "MaybeString",
			},
			want: &genai.Schema{
				Type:     genai.TypeString,
				Nullable: genai.Ptr(true),
				Title:    "MaybeString",
			},
		},
		{
			name: "type as []string",
			genkitSchema: map[string]any{
				"type": []string{"string", "null"},
			},
			want: &genai.Schema{
				Type:     genai.TypeString,
				Nullable: genai.Ptr(true),
			},
		},
		{
			name: "unsupported type string",
			genkitSchema: map[string]any{
				"type": "bogus",
			},
			wantErr: true,
		},
		{
			name: "type is wrong shape (int)",
			genkitSchema: map[string]any{
				"type": 42,
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := toGeminiSchema(tt.genkitSchema, tt.genkitSchema)
			if (err != nil) != tt.wantErr {
				t.Errorf("toGeminiSchema() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantErr {
				return
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("toGeminiSchema() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestToGeminiSchemaRecursiveRefs pins that a recursive $ref is cut to an
// open object where it points back into a definition being expanded, rather
// than expanded until the stack overflows, and that a definition referenced
// more than once without recursion is expanded in full each time.
func TestToGeminiSchemaRecursiveRefs(t *testing.T) {
	cut := &genai.Schema{Type: genai.TypeObject}
	obj := func(props map[string]*genai.Schema) *genai.Schema {
		return &genai.Schema{Type: genai.TypeObject, Properties: props}
	}
	arr := func(items *genai.Schema) *genai.Schema {
		return &genai.Schema{Type: genai.TypeArray, Items: items}
	}
	point := obj(map[string]*genai.Schema{"x": {Type: genai.TypeNumber}})
	tests := []struct {
		name   string
		schema string
		want   *genai.Schema
	}{
		{
			name:   "self-reference in array items",
			schema: `{"type":"object","properties":{"children":{"type":"array","items":{"$ref":"#/$defs/Node"}}},"$defs":{"Node":{"type":"object","properties":{"children":{"type":"array","items":{"$ref":"#/$defs/Node"}}}}}}`,
			want:   obj(map[string]*genai.Schema{"children": arr(obj(map[string]*genai.Schema{"children": arr(cut)}))}),
		},
		{
			name:   "root is a recursive reference",
			schema: `{"$ref":"#/$defs/Node","$defs":{"Node":{"type":"object","properties":{"next":{"$ref":"#/$defs/Node"}}}}}`,
			want:   obj(map[string]*genai.Schema{"next": cut}),
		},
		{
			name:   "mutual recursion",
			schema: `{"type":"object","properties":{"a":{"$ref":"#/$defs/A"}},"$defs":{"A":{"type":"object","properties":{"b":{"$ref":"#/$defs/B"}}},"B":{"type":"object","properties":{"a":{"$ref":"#/$defs/A"}}}}}`,
			want:   obj(map[string]*genai.Schema{"a": obj(map[string]*genai.Schema{"b": obj(map[string]*genai.Schema{"a": cut})})}),
		},
		{
			name:   "recursion through a nullable anyOf",
			schema: `{"type":"object","properties":{"next":{"$ref":"#/$defs/Node"}},"$defs":{"Node":{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#/$defs/Node"},{"type":"null"}]}}}}}`,
			want:   obj(map[string]*genai.Schema{"next": obj(map[string]*genai.Schema{"next": cut})}),
		},
		{
			name:   "self-reference under legacy definitions",
			schema: `{"type":"object","properties":{"next":{"$ref":"#/definitions/Node"}},"definitions":{"Node":{"type":"object","properties":{"next":{"$ref":"#/definitions/Node"}}}}}`,
			want:   obj(map[string]*genai.Schema{"next": obj(map[string]*genai.Schema{"next": cut})}),
		},
		{
			name:   "same definition used twice",
			schema: `{"type":"object","properties":{"from":{"$ref":"#/$defs/Point"},"to":{"$ref":"#/$defs/Point"},"path":{"type":"array","items":{"$ref":"#/$defs/Point"}}},"$defs":{"Point":{"type":"object","properties":{"x":{"type":"number"}}}}}`,
			want:   obj(map[string]*genai.Schema{"from": point, "to": point, "path": arr(point)}),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var schema map[string]any
			if err := json.Unmarshal([]byte(tt.schema), &schema); err != nil {
				t.Fatal(err)
			}
			got, err := toGeminiSchema(schema, schema)
			if err != nil {
				t.Fatalf("toGeminiSchema() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("toGeminiSchema() diff (-want +got):\n%s", diff)
			}
		})
	}
}

// TestToGeminiSchemaRecursiveRefInGoBuiltAnyOf covers an anyOf built in Go as
// []map[string]any rather than decoded from JSON.
func TestToGeminiSchemaRecursiveRefInGoBuiltAnyOf(t *testing.T) {
	node := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"next": map[string]any{
				"anyOf": []map[string]any{{"$ref": "#/$defs/Node"}, {"type": "null"}},
			},
		},
	}
	schema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"next": map[string]any{"$ref": "#/$defs/Node"}},
		"$defs":      map[string]any{"Node": node},
	}
	got, err := toGeminiSchema(schema, schema)
	if err != nil {
		t.Fatalf("toGeminiSchema() error = %v", err)
	}
	want := &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{
		"next": {Type: genai.TypeObject, Properties: map[string]*genai.Schema{"next": {Type: genai.TypeObject}}},
	}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("toGeminiSchema() diff (-want +got):\n%s", diff)
	}
}

// A recursive schema goes to Gemini as a JSON schema, which keeps its $defs,
// rather than as a [genai.Schema], which would cut it short.
func TestRecursiveSchemasSentAsJSONSchema(t *testing.T) {
	node := map[string]any{
		"type":       "object",
		"properties": map[string]any{"kids": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/Node"}}},
	}
	recursive := map[string]any{"$ref": "#/$defs/Node", "$defs": map[string]any{"Node": node}}
	flat := map[string]any{"type": "object", "properties": map[string]any{"name": map[string]any{"type": "string"}}}

	for _, tc := range []struct {
		name   string
		schema map[string]any
		native bool
	}{
		{"recursive", recursive, true},
		{"not recursive", flat, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gcc, err := toGeminiRequestFromRaw(&ai.ModelRequest{
				Output: &ai.ModelOutputConfig{Constrained: true, Format: "json", Schema: tc.schema},
				Tools:  []*ai.ToolDefinition{{Name: "save", InputSchema: tc.schema}},
			}, nil)
			if err != nil {
				t.Fatal(err)
			}
			fd := gcc.Tools[0].FunctionDeclarations[0]
			if tc.native {
				if gcc.ResponseSchema != nil || fd.Parameters != nil {
					t.Errorf("got a genai.Schema for a recursive schema")
				}
				if diff := cmp.Diff(tc.schema, gcc.ResponseJsonSchema); diff != "" {
					t.Errorf("ResponseJsonSchema diff (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(tc.schema, fd.ParametersJsonSchema); diff != "" {
					t.Errorf("ParametersJsonSchema diff (-want +got):\n%s", diff)
				}
				return
			}
			if gcc.ResponseJsonSchema != nil || fd.ParametersJsonSchema != nil {
				t.Errorf("got a JSON schema for a schema without recursion")
			}
			if gcc.ResponseSchema == nil || fd.Parameters == nil {
				t.Errorf("missing genai.Schema")
			}
		})
	}
}
