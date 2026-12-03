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
	"encoding/json"
	"maps"

	"github.com/genkit-ai/genkit-go/v2/core"
)

// ContextKey is a typed key for a request-scoped value, such as the
// authenticated user that HTTP middleware stores for the flows, tools, and
// prompts of a request.
//
// A value stored with [ContextKey.WithValue] is also visible, in its JSON
// form, under the key's name in the action context ([core.FromContext]), so a
// Dotprompt template reads its fields by their JSON names, as in
// {{@auth.uid}}. In the other direction, [ContextKey.FromContext] falls back
// to the action context, so a value supplied as JSON by the Dev UI or the CLI
// (--context) reads back as a T. Keys with the same name share that entry.
//
// Create keys once, at package level, with [NewContextKey].
type ContextKey[T any] struct {
	name string
	key  *contextKeyToken
}

// contextKeyToken identifies one [ContextKey]. It has nonzero size so that
// every new(contextKeyToken) is a distinct pointer.
type contextKeyToken struct {
	_ byte
}

// contextKeyValue wraps a stored value so that a stored nil is distinct from
// an absent key.
type contextKeyValue[T any] struct {
	val T
}

// NewContextKey returns a new [ContextKey] for values of type T, stored in the
// action context under name. It panics if name is empty.
func NewContextKey[T any](name string) ContextKey[T] {
	if name == "" {
		panic("genkit.NewContextKey: name must not be empty")
	}
	return ContextKey[T]{name: name, key: new(contextKeyToken)}
}

// WithValue returns a copy of ctx that holds val under k, both as a typed
// value and, in its JSON form, under k's name in the action context. A value
// that does not encode as JSON goes into the action context unchanged. It
// panics if k was not created with [NewContextKey].
func (k ContextKey[T]) WithValue(ctx context.Context, val T) context.Context {
	if k.key == nil {
		panic("genkit.ContextKey.WithValue: zero ContextKey; create it with NewContextKey")
	}
	// Copy the map so that contexts derived earlier keep their own view.
	actionCtx := maps.Clone(core.FromContext(ctx))
	if actionCtx == nil {
		actionCtx = core.ActionContext{}
	}
	actionCtx[k.name] = jsonForm(val)
	ctx = core.WithActionContext(ctx, actionCtx)
	return context.WithValue(ctx, k.key, contextKeyValue[T]{val: val})
}

// FromContext returns the value of k in ctx and whether it is present. It
// returns the value stored with [ContextKey.WithValue] if there is one.
// Otherwise it reads k's name from the action context ([core.FromContext]),
// converting the entry to T through JSON when it is not already a T, as for
// values supplied by the Dev UI or the CLI (--context).
func (k ContextKey[T]) FromContext(ctx context.Context) (T, bool) {
	if k.key != nil {
		if v, ok := ctx.Value(k.key).(contextKeyValue[T]); ok {
			return v.val, true
		}
	}
	var zero T
	if k.name == "" {
		return zero, false
	}
	raw, ok := core.FromContext(ctx)[k.name]
	if !ok {
		return zero, false
	}
	if v, ok := raw.(T); ok {
		return v, true
	}
	b, err := json.Marshal(raw)
	if err != nil {
		return zero, false
	}
	var v T
	if err := json.Unmarshal(b, &v); err != nil {
		return zero, false
	}
	return v, true
}

// jsonForm returns v as the generic value (map, slice, string, number, bool,
// or nil) that decoding its JSON encoding yields, which is the shape the Dev
// UI supplies and Dotprompt templates address by JSON field name. It returns v
// unchanged if v does not round-trip through JSON.
func jsonForm(v any) any {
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
