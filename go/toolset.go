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

package genkit

import (
	"context"
	"errors"
)

// ToolsetFunc returns the tools of a [Toolset] for one generation.
type ToolsetFunc = func(ctx context.Context) ([]AnyTool, error)

// Toolset is a named set of tools that is resolved when a generation starts,
// with that generation's context, rather than when the generation is
// configured. Pass it to [WithTools] like a single tool:
//
//	genkit.Generate(ctx, g, genkit.WithPrompt("..."), genkit.WithTools(files, search))
//
// A toolset suits tools that come from somewhere else and can change: the
// tools of an MCP server, or registered tools chosen for the user who makes
// the request. Unregistered tools from a toolset are registered for the
// generation only, under their own names, and must not shadow a different
// registered tool.
//
// A prompt defined with a toolset executes with it, also from the handle
// [LookupPrompt] returns. A request that names its tools, such as the one the
// Developer UI sends when it runs a prompt, cannot reach a toolset, which has
// no registered name: for that, register the tools, as the MCP plugin does.
//
// Create one with [NewToolset]. A type that embeds a Toolset is one too, so a
// client of a tool source can be passed to [WithTools] itself.
type Toolset interface {
	ToolArg
	// Tools returns the tools of the set for one generation.
	Tools(ctx context.Context) ([]AnyTool, error)
}

// NewToolset returns a [Toolset] named name whose tools fn returns. The name
// identifies the set in errors and traces; it is not a tool name and the model
// never sees it.
func NewToolset(name string, fn ToolsetFunc) Toolset {
	if name == "" {
		panic("genkit.NewToolset: name is required")
	}
	if fn == nil {
		panic("genkit.NewToolset: fn is required")
	}
	return &toolset{name: name, fn: fn}
}

// toolset is the [Toolset] that [NewToolset] returns.
type toolset struct {
	name string
	fn   ToolsetFunc
}

func (*toolset) toolArg() {}

// Name returns the name of the toolset.
func (t *toolset) Name() string { return t.name }

// Tools returns the tools of the set for one generation.
func (t *toolset) Tools(ctx context.Context) ([]AnyTool, error) {
	tools, err := t.fn(ctx)
	if err != nil {
		return nil, err
	}
	for _, tool := range tools {
		if tool == nil {
			return nil, errors.New("toolset returned a nil tool")
		}
	}
	return tools, nil
}
