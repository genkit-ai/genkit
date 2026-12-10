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

package middleware

import (
	"context"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
)

const provider = "genkit-middleware"

// Middleware provides the built-in middleware (Retry, Fallback, ToolApproval)
// as a Genkit plugin. Register it with [genkit.WithPlugins] during [genkit.Init].
type Middleware struct{}

func (p *Middleware) Name() string { return provider }

func (p *Middleware) Init(ctx context.Context) ([]action.Any, error) { return nil, nil }

func (p *Middleware) Middlewares(ctx context.Context) ([]*genkit.MiddlewareDesc, error) {
	return []*genkit.MiddlewareDesc{
		genkit.NewMiddlewareDesc(Retry{}, genkit.WithDescription("Retry failed model calls with exponential backoff")),
		genkit.NewMiddlewareDesc(Fallback{}, genkit.WithDescription("Try alternative models when the primary model fails")),
		genkit.NewMiddlewareDesc(ToolApproval{}, genkit.WithDescription("Require approval, from the caller or a judge model, before executing tools")),
		genkit.NewMiddlewareDesc(SoftToolErrors{}, genkit.WithDescription("Return tool errors to the model instead of failing the generation")),
		genkit.NewMiddlewareDesc(Skills{}, genkit.WithDescription("Expose a local library of skills as loadable system instructions")),
		genkit.NewMiddlewareDesc(Filesystem{}, genkit.WithDescription("Grant the model file access scoped to a directory")),
		genkit.NewMiddlewareDesc(DownloadRequestMedia{}, genkit.WithDescription("Download HTTP(S) media URLs and inline them before each model call")),
		genkit.NewMiddlewareDesc(FoldToolResponseContent{}, genkit.WithDescription("Fold tool response content into the output and a user message, for models that do not deliver it")),
	}, nil
}
