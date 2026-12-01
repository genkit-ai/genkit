// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/firebase/genkit/go/core/status"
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

// TestToGeminiSchemaRecursiveRefs pins that a recursive $ref is rejected with
// an error rather than expanded until the stack overflows, and that a
// definition referenced more than once without recursion still converts.
func TestToGeminiSchemaRecursiveRefs(t *testing.T) {
	tests := []struct {
		name, schema string
		wantErr      bool
	}{
		{
			name:    "self-reference in array items",
			schema:  `{"type":"object","properties":{"children":{"type":"array","items":{"$ref":"#/$defs/Node"}}},"$defs":{"Node":{"type":"object","properties":{"children":{"type":"array","items":{"$ref":"#/$defs/Node"}}}}}}`,
			wantErr: true,
		},
		{
			name:    "root is a recursive reference",
			schema:  `{"$ref":"#/$defs/Node","$defs":{"Node":{"type":"object","properties":{"next":{"$ref":"#/$defs/Node"}}}}}`,
			wantErr: true,
		},
		{
			name:    "mutual recursion",
			schema:  `{"type":"object","properties":{"a":{"$ref":"#/$defs/A"}},"$defs":{"A":{"type":"object","properties":{"b":{"$ref":"#/$defs/B"}}},"B":{"type":"object","properties":{"a":{"$ref":"#/$defs/A"}}}}}`,
			wantErr: true,
		},
		{
			name:    "recursion through a nullable anyOf",
			schema:  `{"type":"object","properties":{"next":{"$ref":"#/$defs/Node"}},"$defs":{"Node":{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#/$defs/Node"},{"type":"null"}]}}}}}`,
			wantErr: true,
		},
		{
			name:    "self-reference under legacy definitions",
			schema:  `{"type":"object","properties":{"next":{"$ref":"#/definitions/Node"}},"definitions":{"Node":{"type":"object","properties":{"next":{"$ref":"#/definitions/Node"}}}}}`,
			wantErr: true,
		},
		{
			name:    "cycle mixing $defs and definitions spellings",
			schema:  `{"type":"object","properties":{"next":{"$ref":"#/$defs/Node"}},"$defs":{"Node":{"type":"object","properties":{"next":{"$ref":"#/definitions/Node"}}}},"definitions":{"Node":{"type":"object","properties":{"next":{"$ref":"#/$defs/Node"}}}}}`,
			wantErr: true,
		},
		{
			name:   "same definition used twice",
			schema: `{"type":"object","properties":{"from":{"$ref":"#/$defs/Point"},"to":{"$ref":"#/$defs/Point"},"path":{"type":"array","items":{"$ref":"#/$defs/Point"}}},"$defs":{"Point":{"type":"object","properties":{"x":{"type":"number"}}}}}`,
		},
		{
			name:   "nested definitions without a cycle",
			schema: `{"type":"object","properties":{"a":{"$ref":"#/$defs/A"}},"$defs":{"A":{"type":"object","properties":{"b":{"$ref":"#/$defs/B"},"c":{"$ref":"#/$defs/B"}}},"B":{"type":"object","properties":{"x":{"type":"string"}}}}}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var schema map[string]any
			if err := json.Unmarshal([]byte(tt.schema), &schema); err != nil {
				t.Fatal(err)
			}
			got, err := toGeminiSchema(schema, schema)
			if tt.wantErr {
				if !errors.Is(err, errRecursiveRef) || !errors.Is(err, status.ErrInvalidArgument) {
					t.Fatalf("toGeminiSchema() = %v, %v; want an INVALID_ARGUMENT error wrapping errRecursiveRef", got, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("toGeminiSchema() error = %v", err)
			}
			if got.Type != genai.TypeObject || len(got.Properties) == 0 {
				t.Errorf("toGeminiSchema() = %+v, want an object with properties", got)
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
	if got, err := toGeminiSchema(schema, schema); !errors.Is(err, errRecursiveRef) {
		t.Fatalf("toGeminiSchema() = %v, %v; want an error wrapping errRecursiveRef", got, err)
	}
}
