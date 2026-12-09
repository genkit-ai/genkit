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
)

func TestGetPrompt(t *testing.T) {
	ctx := context.Background()
	c := connect(t)
	prompts, err := c.ListPrompts(ctx)
	if err != nil || len(prompts) != 2 {
		t.Fatalf("ListPrompts() = %v, %v", prompts, err)
	}
	msgs, err := c.GetPrompt(ctx, "greet", map[string]string{"name": "Ada"})
	if err != nil {
		t.Fatal(err)
	}
	// The two user blocks are one user message.
	if len(msgs) != 2 || msgs[0].Role != genkit.RoleUser || len(msgs[0].Content) != 2 || msgs[1].Role != genkit.RoleModel {
		t.Fatalf("messages = %v, want a user message with text and an image, then a model message", msgs)
	}
	if msgs[0].Content[0].Text != "Greet Ada" || !msgs[0].Content[1].IsMedia() {
		t.Errorf("user message = %v", msgs[0].Content)
	}
}

// TestGetPromptAsksForInput checks that a prompt whose server asks for input
// is answered by the handler even when elicitations interrupt tool calls:
// fetching a prompt cannot be interrupted.
func TestGetPromptAsksForInput(t *testing.T) {
	ctx := context.Background()
	c := connect(t, WithElicitationInterrupts(), WithElicitation(func(ctx context.Context, req *ElicitParams) (*ElicitResult, error) {
		return &ElicitResult{Action: "accept", Content: map[string]any{"name": "Ada"}}, nil
	}))
	msgs, err := c.GetPrompt(ctx, "ask-greet", nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs) != 1 || msgs[0].Text() != "Greet Ada (accept)" {
		t.Errorf("messages = %v, want the greeting the answer built", msgs)
	}

	// Without a handler, the client declines.
	c = connect(t, WithElicitationInterrupts())
	msgs, err = c.GetPrompt(ctx, "ask-greet", nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs) != 1 || msgs[0].Text() != "Greet <nil> (decline)" {
		t.Errorf("messages = %v, want the greeting of a declined request", msgs)
	}
}

// TestPromptMessages checks that a Genkit prompt built on an MCP prompt
// fetches it each time it renders, with the input as arguments.
func TestPromptMessages(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	var got []string
	genkit.DefineModel(g, "test/record", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, Media: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			got = append(got, req.Messages[0].Content[0].Text)
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ok")}, nil
		})
	c := connect(t)
	p := genkit.DefinePrompt[map[string]any](g, "greet", genkit.WithModelName("test/record"), genkit.WithMessagesFn(c.PromptMessages("greet")))
	for _, name := range []string{"Ada", "Grace"} {
		if _, _, err := p.Execute(ctx, map[string]any{"name": name}); err != nil {
			t.Fatal(err)
		}
	}
	if len(got) != 2 || got[0] != "Greet Ada" || got[1] != "Greet Grace" {
		t.Errorf("model saw %v, want each render's own arguments", got)
	}
}

func TestPromptMessagesSkipsNilValues(t *testing.T) {
	ctx := context.Background()
	c := connect(t)
	msgs, err := c.PromptMessages("greet")(ctx, map[string]any{"name": "Ada", "extra": nil})
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs) == 0 || msgs[0].Content[0].Text != "Greet Ada" {
		t.Errorf("messages = %v, want Greet Ada", msgs)
	}
}
