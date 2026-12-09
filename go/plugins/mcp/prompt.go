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

package mcp

import (
	"context"
	"encoding/json"
	"fmt"

	genkit "github.com/genkit-ai/genkit-go/v2"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// Prompt is a prompt an MCP server offers.
type Prompt = sdk.Prompt

// ListPrompts returns the prompts the server offers.
func (c *Client) ListPrompts(ctx context.Context) ([]*Prompt, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	if serverCaps(s).Prompts == nil {
		return nil, nil
	}
	var prompts []*Prompt
	for p, err := range s.Prompts(ctx, nil) {
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: list prompts of server %q: %w", c.name, err)
		}
		prompts = append(prompts, p)
	}
	return prompts, nil
}

// GetPrompt renders the server's prompt named name with args and returns its
// messages, to pass to [genkit.WithMessages].
func (c *Client) GetPrompt(ctx context.Context, name string, args map[string]string) ([]*genkit.Message, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	params := &sdk.GetPromptParams{Name: name, Arguments: args, Meta: c.meta(ctx)}
	var res *sdk.GetPromptResult
	for round := 0; ; round++ {
		res, err = s.GetPrompt(ctx, params)
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: get prompt %q of server %q: %w", name, c.name, err)
		}
		if !res.NeedsInput() {
			break
		}
		if round == maxInputRounds {
			return nil, fmt.Errorf("mcp: prompt %q of server %q asked for input more than %d times", name, c.name, maxInputRounds)
		}
		responses, err := c.answerInput(ctx, res.InputRequests)
		if err != nil {
			return nil, fmt.Errorf("mcp: prompt %q of server %q: %w", name, c.name, err)
		}
		params = &sdk.GetPromptParams{Name: name, Arguments: args, Meta: params.Meta, InputResponses: responses, RequestState: res.RequestState}
	}
	msgs := make([]*genkit.Message, 0, len(res.Messages))
	for _, m := range res.Messages {
		p, err := partFromContent(m.Content)
		if err != nil {
			return nil, fmt.Errorf("mcp: prompt %q of server %q: %w", name, c.name, err)
		}
		role := genkit.RoleUser
		if m.Role == "assistant" {
			role = genkit.RoleModel
		}
		// MCP gives each message one block; consecutive blocks of a role
		// are one Genkit message.
		if n := len(msgs); n > 0 && msgs[n-1].Role == role {
			msgs[n-1].Content = append(msgs[n-1].Content, p)
			continue
		}
		msgs = append(msgs, genkit.NewMessage(role, nil, p))
	}
	return msgs, nil
}

// PromptMessages returns a function that renders the server's prompt named
// name, for [genkit.WithMessagesFn]: a Genkit prompt defined with it fetches the
// server's prompt each time it renders, with its input as the arguments.
// Arguments that are not strings are passed as their JSON encoding.
//
//	genkit.DefinePrompt[map[string]any](g, "review",
//		genkit.WithModelName("googleai/gemini-flash-latest"),
//		genkit.WithMessagesFn(github.PromptMessages("code_review")),
//	)
func (c *Client) PromptMessages(name string) func(context.Context, map[string]any) ([]*genkit.Message, error) {
	return func(ctx context.Context, input map[string]any) ([]*genkit.Message, error) {
		args := make(map[string]string, len(input))
		for k, v := range input {
			if v == nil {
				continue
			}
			if s, ok := v.(string); ok {
				args[k] = s
				continue
			}
			b, err := json.Marshal(v)
			if err != nil {
				return nil, fmt.Errorf("mcp: prompt %q argument %q: %w", name, k, err)
			}
			args[k] = string(b)
		}
		return c.GetPrompt(ctx, name, args)
	}
}
