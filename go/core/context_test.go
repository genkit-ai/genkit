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

package core

import (
	"context"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/internal/actionctx"
	"github.com/google/go-cmp/cmp"
)

func TestWithActionContextValue(t *testing.T) {
	parent := WithActionContextValue(context.Background(), "tenant", "acme")
	child := WithActionContextValue(parent, "auth", "ada")

	want := map[string]any{"tenant": "acme", "auth": "ada"}
	if diff := cmp.Diff(want, actionctx.From(child)); diff != "" {
		t.Errorf("child action context mismatch (-want +got):\n%s", diff)
	}
	// Middleware adding a value must not change what its caller's context holds.
	if diff := cmp.Diff(map[string]any{"tenant": "acme"}, actionctx.From(parent)); diff != "" {
		t.Errorf("parent action context changed (-want +got):\n%s", diff)
	}
}

func TestActionContextValue(t *testing.T) {
	type user struct {
		UID string `json:"uid"`
	}
	ctx := actionctx.With(context.Background(), map[string]any{
		"go":    user{UID: "ada"},
		"json":  map[string]any{"uid": "bob"}, // as the Dev UI sends it
		"count": float64(3),
		"nil":   nil,
	})

	for _, name := range []string{"go", "json"} {
		if got, ok := ActionContextValue[user](ctx, name); !ok || got.UID == "" {
			t.Errorf("ActionContextValue[user](%q) = %+v, %v; want a user", name, got, ok)
		}
	}
	if got, ok := ActionContextValue[int](ctx, "count"); !ok || got != 3 {
		t.Errorf("ActionContextValue[int](count) = %v, %v; want 3, true", got, ok)
	}
	for _, name := range []string{"missing", "nil"} {
		if _, ok := ActionContextValue[user](ctx, name); ok {
			t.Errorf("ActionContextValue[user](%q) ok = true, want false", name)
		}
	}
	if _, ok := ActionContextValue[int](ctx, "json"); ok {
		t.Error("ActionContextValue[int](json) ok = true, want false")
	}
}
