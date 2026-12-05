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

// Package actionctx stores the action context: the named request values that
// flows, tools, and Dotprompt templates ({{@name}}) read. Applications use
// core.WithActionContextValue and core.ActionContextValue; this package holds
// the whole map for the framework code that fills or lists it, such as the
// reflection server and prompt rendering.
package actionctx

import "context"

type ctxKey struct{}

// With returns a copy of ctx that carries m in place of any action context ctx
// already carries. The caller must not change m afterward.
func With(ctx context.Context, m map[string]any) context.Context {
	return context.WithValue(ctx, ctxKey{}, m)
}

// From returns the action context that ctx carries, or nil. The map is shared
// with ctx; treat it as read-only.
func From(ctx context.Context) map[string]any {
	m, _ := ctx.Value(ctxKey{}).(map[string]any)
	return m
}
