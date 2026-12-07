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
)

// Test-local define helpers: New* + Register in one call, mirroring the
// removed registry-taking genkit.Define* helpers so tests stay concise.

// untypedModelFunc is a test model function that reads its config from the
// request rather than taking it as a parameter.
type untypedModelFunc = func(context.Context, *genkit.ModelRequest, genkit.ModelStreamCallback) (*genkit.ModelResponse, error)

// withAnyConfig adapts fn to an [genkit.ModelFunc] that accepts any config.
func withAnyConfig(fn untypedModelFunc) genkit.ModelFunc[any] {
	return func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return fn(ctx, req, cb)
	}
}

func defineTestModel(r *genkit.Genkit, name string, opts *genkit.ModelOptions, fn untypedModelFunc) *genkit.Model {
	m := genkit.NewModel(name, opts, withAnyConfig(fn))
	genkit.RegisterAction(r, m)
	return m
}

func defineTestTool[In, Out any](r *genkit.Genkit, name, description string, fn genkit.ToolFunc[In, Out], opts ...genkit.ToolOption) *genkit.Tool[In, Out] {
	t := genkit.NewTool(name, description, fn, opts...)
	genkit.RegisterAction(r, t)
	return t
}

func resolveTestAction[In, Out, Stream any](g *genkit.Genkit, atype genkit.ActionType, name string) *genkit.Action[In, Out, Stream] {
	a := genkit.LookupAction(g, genkit.KeyFromName(atype, name))
	if a == nil {
		return nil
	}
	return a.(*genkit.Action[In, Out, Stream])
}
