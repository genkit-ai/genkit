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

package ai

import (
	"context"

	"github.com/genkit-ai/genkit-go/v2/internal/registry"

	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

// Test-local define helpers: New* + Register in one call, mirroring the
// removed registry-taking Define functions so tests stay concise.

func defineModel(r core.Registry, name string, opts *ModelOptions, fn modelFunc) *Model {
	m := NewModel(name, opts, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return fn(ctx, req, cb)
	})
	registry.Register(r, m)
	return m
}

func defineEmbedder(r core.Registry, name string, opts *EmbedderOptions, fn func(context.Context, *EmbedRequest) (*EmbedResponse, error)) *Embedder {
	e := NewEmbedder(name, opts, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
		return fn(ctx, req)
	})
	registry.Register(r, e)
	return e
}

func defineTool[In, Out any](r core.Registry, name, description string, fn ToolFunc[In, Out], opts ...ToolOption) *Tool[In, Out] {
	t := NewTool(name, description, fn, opts...)
	registry.Register(r, t)
	return t
}

// defineMultipartTool registers a tool made by [newMultipartTool].
func defineMultipartTool[In any](r core.Registry, name, description string, fn func(context.Context, In) (*MultipartToolResponse, error), opts ...ToolOption) *Tool[In, any] {
	t := newMultipartTool(name, description, fn, opts...)
	registry.Register(r, t)
	return t
}

// newMultipartTool makes a tool that builds its whole response envelope,
// splitting it the way a tool does through the ai/tool verbs: the output is
// returned, and the content and metadata are attached to the call.
func newMultipartTool[In any](name, description string, fn func(context.Context, In) (*MultipartToolResponse, error), opts ...ToolOption) *Tool[In, any] {
	return NewTool(name, description, func(ctx context.Context, in In) (any, error) {
		resp, err := fn(ctx, in)
		if err != nil || resp == nil {
			return nil, err
		}
		if sink := base.ToolPartSinkKey.FromContext(ctx); sink != nil {
			for _, p := range resp.Content {
				sink.Add(p)
			}
			sink.AddMetadata(resp.Metadata)
		}
		return resp.Output, nil
	}, opts...)
}

func defineResource(r core.Registry, name, uri string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResource(name, uri, fn, opts...)
	registry.Register(r, res)
	return res
}

func defineResourceTemplate(r core.Registry, name, template string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResourceTemplate(name, template, fn, opts...)
	registry.Register(r, res)
	return res
}
