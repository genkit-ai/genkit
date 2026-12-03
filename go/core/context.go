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
	"encoding/json"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

var actionCtxKey = base.NewContextKey[int]()

// WithActionContext returns a new Context with Action runtime context (side channel data) value set.
func WithActionContext(ctx context.Context, actionCtx ActionContext) context.Context {
	return context.WithValue(ctx, actionCtxKey, actionCtx)
}

// FromContext returns the Action runtime context (side channel data) from context.
func FromContext(ctx context.Context) ActionContext {
	val := ctx.Value(actionCtxKey)
	if val == nil {
		return nil
	}
	return val.(ActionContext)
}

// ActionContext is the runtime context for an Action, populated by the
// reflection server (Dev UI / CLI --context) and Dotprompt rendering.
type ActionContext = map[string]any

// contextKeyToken is a unique unexported non-zero-sized allocation identifying
// a [ContextKey]. It must have non-zero size so Go allocates distinct addresses
// for every [NewContextKey] call rather than reusing runtime.zerobase.
type contextKeyToken struct {
	_ byte
}

// contextKeyValue wraps a typed value stored in a [context.Context] so that a
// stored nil interface value is distinguishable from an absent key.
type contextKeyValue[T any] struct {
	val T
}

// ContextKey is a typed key for storing and retrieving request-scoped values in
// a [context.Context], with an automatic fallback to [FromContext] (the Dev UI /
// CLI --context map) for seamless local development and Dotprompt
// interoperability.
//
// Construct keys once at package level with [NewContextKey].
type ContextKey[T any] struct {
	name string
	key  *contextKeyToken
}

// NewContextKey returns a unique typed [ContextKey] associated with name.
// When [ContextKey.FromContext] does not find a value stored via
// [ContextKey.WithValue] and name is non-empty, it falls back to looking up
// name in [FromContext] and JSON-unmarshaling the entry into T.
func NewContextKey[T any](name string) ContextKey[T] {
	return ContextKey[T]{
		name: name,
		key:  new(contextKeyToken),
	}
}

// Name returns the fallback key name used for [ActionContext] lookups.
func (k ContextKey[T]) Name() string {
	return k.name
}

// WithValue attaches val to ctx under this typed key with zero JSON overhead.
// Panics if k was not constructed with [NewContextKey].
func (k ContextKey[T]) WithValue(ctx context.Context, val T) context.Context {
	if k.key == nil {
		panic("core.ContextKey.WithValue: zero ContextKey; construct with NewContextKey")
	}
	return context.WithValue(ctx, k.key, contextKeyValue[T]{val: val})
}

// FromContext retrieves the typed value associated with k from ctx.
//
// Lookup order:
//  1. Fast path: a typed value stored via [ContextKey.WithValue].
//  2. Dev/reflection fallback: if [FromContext] contains k.name, returns it
//     directly when already of type T, or JSON-roundtrips it into T.
func (k ContextKey[T]) FromContext(ctx context.Context) (T, bool) {
	if k.key != nil {
		if v, ok := ctx.Value(k.key).(contextKeyValue[T]); ok {
			return v.val, true
		}
	}
	if k.name != "" {
		if actionCtx := FromContext(ctx); actionCtx != nil {
			if raw, exists := actionCtx[k.name]; exists {
				if v, ok := raw.(T); ok {
					return v, true
				}
				b, err := json.Marshal(raw)
				if err == nil {
					var v T
					if err := json.Unmarshal(b, &v); err == nil {
						return v, true
					}
				}
			}
		}
	}
	var zero T
	return zero, false
}
