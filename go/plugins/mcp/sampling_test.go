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
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestSampler(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	var system, user string
	genkit.DefineModel(g, "test/sampler", &ai.ModelOptions{Supports: &ai.ModelSupports{Multiturn: true, SystemRole: true}},
		func(ctx context.Context, req *ai.ModelRequest, _ any, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			for _, m := range req.Messages {
				switch m.Role {
				case ai.RoleSystem:
					system = m.Text()
				case ai.RoleUser:
					user = m.Text()
				}
			}
			return &ai.ModelResponse{Message: ai.NewModelTextMessage("a haiku"), FinishReason: ai.FinishReasonStop}, nil
		})

	srv := sdk.NewServer(&sdk.Implementation{Name: "poet", Version: "v1"}, nil)
	sdk.AddTool(srv, &sdk.Tool{Name: "poem"}, func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
		params := &sdk.CreateMessageParams{
			SystemPrompt: "You are a poet.",
			Messages:     []*sdk.SamplingMessage{{Role: "user", Content: &sdk.TextContent{Text: "Write a haiku."}}},
			MaxTokens:    100,
		}
		// The server reads a sample as the result of the newer sampling
		// request, which may hold several blocks.
		if res, ok := req.Params.InputResponses["poem"].(*sdk.CreateMessageWithToolsResult); ok {
			return &sdk.CallToolResult{Content: res.Content}, nil, nil
		}
		return &sdk.CallToolResult{InputRequests: sdk.InputRequestMap{"poem": params}}, nil, nil
	})
	tr, _ := serving(t, srv)
	c, err := Connect(ctx, "poet", tr, WithSampling(Sampler(g, ai.WithModelName("test/sampler"))))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	out, err := tools[0].RunRaw(ctx, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if out != "a haiku" || system != "You are a poet." || user != "Write a haiku." {
		t.Errorf("poem = %v; model got system %q and user %q", out, system, user)
	}
}
