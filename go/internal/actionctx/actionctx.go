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

import (
	"context"
	"encoding/json"
	"sync"
)

type ctxKey struct{}

// box holds an immutable action context map and lazily caches its
// template-ready JSON representation so multi-turn prompt loops do not
// re-marshal struct values on every render, while requests that render no
// templates pay zero conversion cost.
type box struct {
	values   map[string]any
	once     sync.Once
	template map[string]any
}

// With returns a copy of ctx that carries m in place of any action context ctx
// already carries. The caller must not change m afterward.
func With(ctx context.Context, m map[string]any) context.Context {
	return context.WithValue(ctx, ctxKey{}, &box{values: m})
}

// From returns the action context that ctx carries, or nil. The map is shared
// with ctx; treat it as read-only.
func From(ctx context.Context) map[string]any {
	b, _ := ctx.Value(ctxKey{}).(*box)
	if b == nil {
		return nil
	}
	return b.values
}

// TemplateValues returns the action context values converted into JSON-shaped
// values for Dotprompt templates, computed at most once per context snapshot.
// The returned map is shared; treat it as read-only.
func TemplateValues(ctx context.Context) map[string]any {
	b, _ := ctx.Value(ctxKey{}).(*box)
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
