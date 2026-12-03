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

package genkit

import (
	"context"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/core"
)

type authUser struct {
	UID   string `json:"uid"`
	Admin bool   `json:"admin"`
}

func TestContextKey(t *testing.T) {
	userKey := NewContextKey[authUser]("auth")

	t.Run("round-trips a typed value", func(t *testing.T) {
		want := authUser{UID: "u-123", Admin: true}
		got, ok := userKey.FromContext(userKey.WithValue(context.Background(), want))
		if !ok || got != want {
			t.Errorf("FromContext() = (%+v, %v), want (%+v, true)", got, ok, want)
		}
	})

	t.Run("writes the JSON form into the action context", func(t *testing.T) {
		parent := core.WithActionContext(context.Background(), core.ActionContext{"tenant": "acme"})
		ctx := userKey.WithValue(parent, authUser{UID: "u-1"})

		actionCtx := core.FromContext(ctx)
		want := map[string]any{"uid": "u-1", "admin": false}
		if diff := cmp.Diff(want, actionCtx["auth"]); diff != "" {
			t.Errorf(`action context["auth"] mismatch (-want +got):\n%s`, diff)
		}
		if got := actionCtx["tenant"]; got != "acme" {
			t.Errorf(`action context["tenant"] = %v, want acme (kept from parent)`, got)
		}
		if _, ok := core.FromContext(parent)["auth"]; ok {
			t.Error("WithValue changed the parent's action context map")
		}
	})

	t.Run("keys with the same name share the action context entry", func(t *testing.T) {
		other := NewContextKey[authUser]("auth")
		ctx := userKey.WithValue(context.Background(), authUser{UID: "shared"})
		if got, ok := other.FromContext(ctx); !ok || got.UID != "shared" {
			t.Errorf("other.FromContext() = (%+v, %v), want UID shared", got, ok)
		}
	})

	t.Run("decodes a JSON action context entry from the Dev UI", func(t *testing.T) {
		ctx := core.WithActionContext(context.Background(), core.ActionContext{
			"auth": map[string]any{"uid": "dev-456", "admin": true},
		})
		want := authUser{UID: "dev-456", Admin: true}
		if got, ok := userKey.FromContext(ctx); !ok || got != want {
			t.Errorf("FromContext() = (%+v, %v), want (%+v, true)", got, ok, want)
		}
	})

	t.Run("typed value wins over a later action context", func(t *testing.T) {
		ctx := userKey.WithValue(context.Background(), authUser{UID: "typed"})
		ctx = core.WithActionContext(ctx, core.ActionContext{"auth": map[string]any{"uid": "replaced"}})
		if got, ok := userKey.FromContext(ctx); !ok || got.UID != "typed" {
			t.Errorf("FromContext() = (%+v, %v), want UID typed", got, ok)
		}
	})

	t.Run("missing or incompatible value reports false", func(t *testing.T) {
		for name, ctx := range map[string]context.Context{
			"missing":      context.Background(),
			"incompatible": core.WithActionContext(context.Background(), core.ActionContext{"auth": "not-an-object"}),
		} {
			if got, ok := userKey.FromContext(ctx); ok || got != (authUser{}) {
				t.Errorf("%s: FromContext() = (%+v, %v), want (zero, false)", name, got, ok)
			}
		}
	})

	t.Run("stored nil is present", func(t *testing.T) {
		ptrKey := NewContextKey[*authUser]("ptr")
		got, ok := ptrKey.FromContext(ptrKey.WithValue(context.Background(), nil))
		if !ok || got != nil {
			t.Errorf("FromContext() = (%v, %v), want (nil, true)", got, ok)
		}
	})

	t.Run("invalid keys panic", func(t *testing.T) {
		assertPanics(t, "empty name", func() { NewContextKey[string]("") })
		var zero ContextKey[string]
		assertPanics(t, "zero key WithValue", func() { zero.WithValue(context.Background(), "x") })
	})
}

// A value that HTTP middleware stores reaches Dotprompt templates.
func TestContextKey_DotpromptTemplate(t *testing.T) {
	g := MustInit(context.Background())
	userKey := NewContextKey[authUser]("auth")
	p := DefinePrompt[any](g, "greetUser", ai.WithPrompt("Hello {{@auth.uid}}"))

	ctx := userKey.WithValue(context.Background(), authUser{UID: "ada"})
	opts, err := p.Render(ctx, nil)
	if err != nil {
		t.Fatalf("Render() error = %v", err)
	}
	var text strings.Builder
	for _, m := range opts.Messages {
		text.WriteString(m.Text())
	}
	if got := text.String(); !strings.Contains(got, "Hello ada") {
		t.Errorf("rendered prompt = %q, want it to contain %q", got, "Hello ada")
	}
}

func assertPanics(t *testing.T, name string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s: expected a panic", name)
		}
	}()
	fn()
}
