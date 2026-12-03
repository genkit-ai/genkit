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
	"maps"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

var actionCtxKey = base.NewContextKey[int]()

// WithActionContext returns a new Context with Action runtime context (side channel data) value set.
func WithActionContext(ctx context.Context, actionCtx ActionContext) context.Context {
	return context.WithValue(ctx, actionCtxKey, actionCtx)
}

// WithActionContextValue returns a copy of ctx whose action context holds
// value under name, alongside the values ctx already carries. It copies the
// map rather than changing it, so middleware can each add a value without
// affecting the parent context or one another.
//
// HTTP middleware uses it to pass request values, such as the caller's
// verified identity, to flows and to Dotprompt templates, which read them
// as {{@name}}. A struct value is read by its JSON field names
// ({{@auth.uid}}). For a value that only Go code reads, use
// [context.WithValue].
func WithActionContextValue(ctx context.Context, name string, value any) context.Context {
	actionCtx := maps.Clone(FromContext(ctx))
	if actionCtx == nil {
		actionCtx = ActionContext{}
	}
	actionCtx[name] = value
	return WithActionContext(ctx, actionCtx)
}

// FromContext returns the Action runtime context (side channel data) from context.
// Treat the map as read-only; add values with [WithActionContextValue].
func FromContext(ctx context.Context) ActionContext {
	val := ctx.Value(actionCtxKey)
	if val == nil {
		return nil
	}
	return val.(ActionContext)
}

// ActionContext is the runtime context for an Action: named values that
// Dotprompt templates read as {{@name}}. The Dev UI and the CLI (--context)
// fill it with decoded JSON, and HTTP middleware adds to it with
// [WithActionContextValue].
type ActionContext = map[string]any
