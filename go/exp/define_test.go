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

package genkitx

import (
	"context"

	genkit "github.com/genkit-ai/genkit-go/v2"

	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/core"
)

// Test-local define helpers: New* + Register in one call, mirroring the
// removed registry-taking ai.Define* helpers so tests stay concise.

// untypedModelFunc is a test model function that reads its config from the
// request rather than taking it as a parameter.
type untypedModelFunc = func(context.Context, *ai.ModelRequest, ai.ModelStreamCallback) (*ai.ModelResponse, error)

// withAnyConfig adapts fn to an [ai.ModelFunc] that accepts any config.
func withAnyConfig(fn untypedModelFunc) ai.ModelFunc[any] {
	return func(ctx context.Context, req *ai.ModelRequest, _ any, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
		return fn(ctx, req, cb)
	}
}

func defineTestModel(r *genkit.Genkit, name string, opts *ai.ModelOptions, fn untypedModelFunc) *ai.Model {
	m := ai.NewModel(name, opts, withAnyConfig(fn))
	genkit.RegisterAction(r, m)
	return m
}

func defineTestTool[In, Out any](r *genkit.Genkit, name, description string, fn ai.ToolFunc[In, Out], opts ...ai.ToolOption) *ai.Tool[In, Out] {
	t := ai.NewTool(name, description, fn, opts...)
	genkit.RegisterAction(r, t)
	return t
}

// resolveActionFor returns the typed action registered with g under the given
// type and name, or nil if there is none.
func resolveActionFor[In, Out, Stream any](g *genkit.Genkit, atype core.ActionType, name string) *core.Action[In, Out, Stream] {
	a, _ := genkit.LookupAction(g, core.KeyFromName(atype, name)).(*core.Action[In, Out, Stream])
	return a
}
