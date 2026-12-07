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
	"fmt"
	"slices"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// Sampler returns a [SamplingHandler] that answers a server's requests to
// sample a model with [genkit.Generate], configured by opts: give it the model
// and config to use, since the server's model preferences are only hints.
// The server's system prompt and messages are added to opts; its token limit
// and temperature are not, since their config fields differ between models.
//
//	mcp.WithSampling(mcp.Sampler(g, ai.WithModelName("googleai/gemini-flash-latest")))
func Sampler(g *genkit.Genkit, opts ...ai.GenerateOption) SamplingHandler {
	return func(ctx context.Context, req *CreateMessageParams) (*CreateMessageResult, error) {
		msgs := make([]*ai.Message, 0, len(req.Messages))
		for _, m := range req.Messages {
			p, err := partFromContent(m.Content)
			if err != nil {
				return nil, fmt.Errorf("mcp: sampling message: %w", err)
			}
			role := ai.RoleUser
			if m.Role == "assistant" {
				role = ai.RoleModel
			}
			msgs = append(msgs, ai.NewMessage(role, nil, p))
		}
		genOpts := append(slices.Clone(opts), ai.WithMessages(msgs...))
		if req.SystemPrompt != "" {
			genOpts = append(genOpts, ai.WithSystem(req.SystemPrompt))
		}
		resp, err := genkit.Generate(ctx, g, genOpts...)
		if err != nil {
			return nil, err
		}
		// MCP takes one block of content: the text, or else the first media.
		var content sdk.Content = &sdk.TextContent{Text: resp.Text()}
		if resp.Text() == "" && resp.Message != nil {
			for _, p := range resp.Message.Content {
				if !p.IsMedia() {
					continue
				}
				if c, err := contentFromPart(p, ""); err == nil {
					content = c
					break
				}
			}
		}
		res := &CreateMessageResult{Content: content, Role: "assistant", Model: "genkit"}
		switch resp.FinishReason {
		case ai.FinishReasonStop:
			res.StopReason = "endTurn"
		case ai.FinishReasonLength:
			res.StopReason = "maxTokens"
		}
		return res, nil
	}
}
