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

package schema

import (
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestRef(t *testing.T) {
	t.Run("returns schema reference map", func(t *testing.T) {
		ref := Ref("MyType")

		want := map[string]any{
			"$ref": "genkit:MyType",
		}
		if diff := cmp.Diff(want, ref); diff != "" {
			t.Errorf("Ref mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("handles various names", func(t *testing.T) {
		tests := []struct {
			name string
			want string
		}{
			{"Simple", "genkit:Simple"},
			{"Package.Type", "genkit:Package.Type"},
			{"my-schema", "genkit:my-schema"},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				ref := Ref(tt.name)
				if ref["$ref"] != tt.want {
					t.Errorf("$ref = %q, want %q", ref["$ref"], tt.want)
				}
			})
		}
	})
}

func TestInfer(t *testing.T) {
	t.Run("infers schema from struct", func(t *testing.T) {
		type TestStruct struct {
			Name    string `json:"name"`
			Count   int    `json:"count"`
			Enabled bool   `json:"enabled"`
		}

		schema := Infer(TestStruct{})

		if schema["type"] != "object" {
			t.Errorf("type = %v, want %q", schema["type"], "object")
		}
		props, ok := schema["properties"].(map[string]any)
		if !ok {
			t.Fatal("expected properties map")
		}
		if props["name"] == nil {
			t.Error("expected 'name' property")
		}
		if props["count"] == nil {
			t.Error("expected 'count' property")
		}
		if props["enabled"] == nil {
			t.Error("expected 'enabled' property")
		}
	})

	t.Run("infers schema from primitive types", func(t *testing.T) {
		tests := []struct {
			value    any
			wantType string
		}{
			{"hello", "string"},
			{42, "integer"},
			{3.14, "number"},
			{true, "boolean"},
		}

		for _, tt := range tests {
			t.Run(tt.wantType, func(t *testing.T) {
				schema := Infer(tt.value)
				if schema["type"] != tt.wantType {
					t.Errorf("type = %v, want %q", schema["type"], tt.wantType)
				}
			})
		}
	})

	t.Run("infers schema from slice", func(t *testing.T) {
		schema := Infer([]string{})

		if schema["type"] != "array" {
			t.Errorf("type = %v, want %q", schema["type"], "array")
		}
	})

	t.Run("infers schema from nested struct", func(t *testing.T) {
		type Inner struct {
			Value string `json:"value"`
		}
		type Outer struct {
			Inner Inner `json:"inner"`
		}

		schema := Infer(Outer{})

		props := schema["properties"].(map[string]any)
		innerProp := props["inner"].(map[string]any)
		if innerProp["type"] != "object" {
			t.Errorf("inner type = %v, want %q", innerProp["type"], "object")
		}
	})
}

type celsius float64

func (celsius) JSONSchema() map[string]any {
	return map[string]any{"type": "number", "minimum": -273.15}
}

type opaque struct{ v int }

func (*opaque) JSONSchema() map[string]any {
	return map[string]any{"type": "integer"}
}

// A Provider replaces reflection at any depth, through a pointer, and from a
// pointer-receiver method.
func TestInferProvider(t *testing.T) {
	type reading struct {
		Temp   celsius  `json:"temp"`
		Max    *celsius `json:"max,omitempty"`
		Opaque opaque   `json:"opaque"`
	}
	got := Infer(reading{})["properties"]
	want := map[string]any{
		"temp":   map[string]any{"type": "number", "minimum": -273.15},
		"max":    map[string]any{"type": "number", "minimum": -273.15},
		"opaque": map[string]any{"type": "integer"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Infer properties mismatch (-want +got):\n%s", diff)
	}
}
