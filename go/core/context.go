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

// WithActionContext returns a copy of ctx that carries actionCtx in place of
// any action context ctx already carries. To add one value, use
// [WithActionContextValue].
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
// ({{@auth.uid}}). Flows read it with [ActionContextValue]. For a value that
// only Go code reads, use [context.WithValue].
func WithActionContextValue(ctx context.Context, name string, value any) context.Context {
	actionCtx := maps.Clone(ActionContextFromContext(ctx))
	if actionCtx == nil {
		actionCtx = ActionContext{}
	}
	actionCtx[name] = value
	return WithActionContext(ctx, actionCtx)
}

// ActionContextFromContext returns the action context that ctx carries, or
// nil. Treat the map as read-only; add values with [WithActionContextValue].
// To read one value as a Go type, use [ActionContextValue].
func ActionContextFromContext(ctx context.Context) ActionContext {
	val := ctx.Value(actionCtxKey)
	if val == nil {
		return nil
	}
	return val.(ActionContext)
}

// ActionContextValue returns the action context value under name as a T. It
// reports false when the value is missing, nil, or does not convert to T.
//
// HTTP middleware stores Go values, but the Dev UI and the CLI (--context)
// store decoded JSON, so a value that is not already a T (or a *T) is
// converted through JSON: an object becomes a struct, and a number becomes an
// int. A struct of another type is not converted.
//
//	user, ok := core.ActionContextValue[User](ctx, "auth")
func ActionContextValue[T any](ctx context.Context, name string) (T, bool) {
	v, ok := ActionContextFromContext(ctx)[name]
	if !ok || v == nil {
		var zero T
		return zero, false
	}
	return base.ConvertTo[T](v)
}

// ActionContext is the runtime context for an Action: named values that
// Dotprompt templates read as {{@name}}. The Dev UI and the CLI (--context)
// fill it with decoded JSON, and HTTP middleware adds to it with
// [WithActionContextValue].
type ActionContext = map[string]any
