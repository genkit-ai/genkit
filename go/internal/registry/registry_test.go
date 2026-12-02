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

package registry

import (
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestRegisterSchema(t *testing.T) {
	t.Run("registers schema in registry", func(t *testing.T) {
		r := New()
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"name": map[string]any{"type": "string"},
				"age":  map[string]any{"type": "integer"},
			},
			"required": []any{"name"},
		}

		r.RegisterSchema("Person", schema)

		found := r.LookupSchema("Person")
		if found == nil {
			t.Fatal("schema not found in registry")
		}
		if diff := cmp.Diff(schema, found); diff != "" {
			t.Errorf("schema mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestResolveSchema(t *testing.T) {
	t.Run("returns nil for nil schema", func(t *testing.T) {
		r := New()

		resolved, err := ResolveSchema(r, nil)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if resolved != nil {
			t.Errorf("expected nil, got %v", resolved)
		}
	})

	t.Run("returns original schema without ref", func(t *testing.T) {
		r := New()
		schema := map[string]any{
			"type": "string",
		}

		resolved, err := ResolveSchema(r, schema)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if diff := cmp.Diff(schema, resolved); diff != "" {
			t.Errorf("schema mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("resolves genkit ref", func(t *testing.T) {
		r := New()
		originalSchema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id": map[string]any{"type": "integer"},
			},
		}
		r.RegisterSchema("Entity", originalSchema)

		refSchema := map[string]any{
			"$ref": "genkit:Entity",
		}

		resolved, err := ResolveSchema(r, refSchema)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if diff := cmp.Diff(originalSchema, resolved); diff != "" {
			t.Errorf("resolved schema mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("returns original schema for non-genkit ref", func(t *testing.T) {
		r := New()
		schema := map[string]any{
			"$ref": "#/definitions/Other",
		}

		resolved, err := ResolveSchema(r, schema)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if diff := cmp.Diff(schema, resolved); diff != "" {
			t.Errorf("schema mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("returns error for missing schema", func(t *testing.T) {
		r := New()
		refSchema := map[string]any{
			"$ref": "genkit:NonExistent",
		}

		_, err := ResolveSchema(r, refSchema)

		if err == nil {
			t.Error("expected error for missing schema, got nil")
		}
	})
}
