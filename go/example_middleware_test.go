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

package genkit_test

import (
	"context"
	"fmt"
	"log"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

type prefixMiddleware struct {
	Prefix string `json:"prefix,omitempty"`
}

func (prefixMiddleware) Name() string { return "example/prefix" }

func (m prefixMiddleware) New(ctx context.Context) (*genkit.Hooks, error) {
	return &genkit.Hooks{
		WrapModel: func(ctx context.Context, p *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
			resp, err := next(ctx, p)
			if err != nil {
				return nil, err
			}
			resp.Message = genkit.NewModelTextMessage(m.Prefix + resp.Text())
			return resp, nil
		},
	}, nil
}

// This example registers middleware with RegisterMiddlewares and applies it with WithUse.
func ExampleGenkit_RegisterMiddlewares() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	g.RegisterMiddlewares(genkit.NewMiddlewareDesc(prefixMiddleware{}, genkit.WithDescription("Prefixes model text")))

	model := genkit.NewModel("mock/plain", nil,
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("world"),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	text, err := g.GenerateText(ctx, genkit.WithModel(model),
		genkit.WithPrompt("hi"),
		genkit.WithUse(prefixMiddleware{Prefix: "hello "}),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(text)
	// Output: hello world
}
