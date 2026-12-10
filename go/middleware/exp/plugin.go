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

// Package middlewarex provides experimental middleware: [Agents] for sub-agent
// delegation and [Artifacts] for session artifact access, which build on the
// agent APIs in [github.com/genkit-ai/genkit-go/v2/exp], and
// [ContextCompression], which keeps long conversations inside a context
// budget. These middlewares are experimental and may change in any minor
// release.
package middlewarex

import (
	"context"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
)

// provider names the experimental middleware plugin and prefixes the
// registered middleware names (e.g. genkit-middleware-exp/agents).
const provider = "genkit-middleware-exp"

// Middleware provides the experimental middleware ([Agents], [Artifacts],
// [Budget], [ContextCompression]) as a Genkit plugin. Register it with
// [genkit.WithPlugins] during [genkit.Init] to make them resolvable by name
// (e.g. for the Dev UI). Using them directly via [genkit.WithUse] does not require
// the plugin.
type Middleware struct{}

func (p *Middleware) Name() string { return provider }

func (p *Middleware) Init(ctx context.Context) ([]action.Any, error) { return nil, nil }

func (p *Middleware) Middlewares(ctx context.Context) ([]*genkit.MiddlewareDesc, error) {
	return []*genkit.MiddlewareDesc{
		genkit.NewMiddlewareDesc(Agents{}, genkit.WithDescription("Delegate tasks to registered sub-agents via per-agent tools")),
		genkit.NewMiddlewareDesc(Artifacts{}, genkit.WithDescription("Provide read/write tools for session artifacts")),
		genkit.NewMiddlewareDesc(Budget{}, genkit.WithDescription("Cap the usage a generate run or agent session may spend")),
		genkit.NewMiddlewareDesc(ContextCompression{}, genkit.WithDescription("Compress the conversation when it grows too large, by deduplicating and truncating tool responses, summarizing, and dropping older messages")),
	}, nil
}
