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

package genkit

import (
	"context"
	"encoding/json"
	"maps"
	"sync"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

type actionCtxKey struct{}

// actionCtxBox holds an immutable action context map and lazily caches its
// template-ready JSON representation so multi-turn prompt loops do not
// re-marshal struct values on every render, while requests that render no
// templates pay zero conversion cost.
type actionCtxBox struct {
	values   map[string]any
	once     sync.Once
	template map[string]any
}

// withActionContext returns a copy of ctx that carries m in place of any action
// context ctx already carries. The caller must not change m afterward.
func withActionContext(ctx context.Context, m map[string]any) context.Context {
	return context.WithValue(ctx, actionCtxKey{}, &actionCtxBox{values: m})
}

// actionContextFrom returns the action context that ctx carries, or nil. The
// map is shared with ctx; treat it as read-only.
func actionContextFrom(ctx context.Context) map[string]any {
	b, _ := ctx.Value(actionCtxKey{}).(*actionCtxBox)
	if b == nil {
		return nil
	}
	return b.values
}

// actionContextTemplateValues returns the action context values converted into
// JSON-shaped values for Dotprompt templates, computed at most once per context
// snapshot. The returned map is shared; treat it as read-only.
func actionContextTemplateValues(ctx context.Context) map[string]any {
	b, _ := ctx.Value(actionCtxKey{}).(*actionCtxBox)
	if b == nil || len(b.values) == 0 {
		return nil
	}
	b.once.Do(func() {
		out := make(map[string]any, len(b.values))
		for k, v := range b.values {
			out[k] = templateValue(v)
		}
		b.template = out
	})
	return b.template
}

// templateValue returns v in the form a Dotprompt template reads. The template
// engine resolves a struct field by its Go name, so a struct, or a pointer,
// slice, or map holding one, becomes its JSON form, and the template addresses
// fields by JSON name ({{@auth.uid}}). A value that is already JSON-shaped, or
// that does not encode, is returned unchanged.
func templateValue(v any) any {
	switch v.(type) {
	case nil, string, bool, float64, float32, int, int8, int16, int32, int64,
		uint, uint8, uint16, uint32, uint64, json.Number, map[string]any, []any:
		return v
	}
	b, err := json.Marshal(v)
	if err != nil {
		return v
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		return v
	}
	return out
}

// WithActionContextValue returns a copy of ctx whose action context holds
// value under name, alongside the values ctx already carries. It copies the
// map rather than changing it, so middleware can each add a value without
// affecting the parent context or one another.
//
// HTTP middleware uses it to pass request values, such as the caller's
// verified identity, to flows and to Dotprompt templates, which read them
// as {{@name}}. A struct value is read by its JSON field names
// ({{@auth.uid}}). Flows read it with [ActionContextValue]. For a value that
// only Go code reads, use [context.WithValue].
func WithActionContextValue(ctx context.Context, name string, value any) context.Context {
	m := maps.Clone(actionContextFrom(ctx))
	if m == nil {
		m = map[string]any{}
	}
	m[name] = value
	return withActionContext(ctx, m)
}

// ActionContextValue returns the action context value under name as a T. It
// reports false when the value is missing, nil, or does not convert to T.
//
// HTTP middleware stores Go values, but the Dev UI and the CLI (--context)
// store decoded JSON, so a value that is not already a T (or a *T) is
// converted through JSON: an object becomes a struct, and a number becomes an
// int. A struct of another type is not converted. ActionContextValue[any]
// returns the value as stored.
//
//	user, ok := genkit.ActionContextValue[User](ctx, "auth")
func ActionContextValue[T any](ctx context.Context, name string) (T, bool) {
	v, ok := actionContextFrom(ctx)[name]
	if !ok || v == nil {
		var zero T
		return zero, false
	}
	return base.ConvertTo[T](v)
}
