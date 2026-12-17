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

package openai_test

import (
	"testing"

	"genkit.dev/genkit/plugins/compat_oai/openai"
	"genkit.dev/genkit/plugins/internal/livetest"
	"genkit.dev/genkit/v2"
	openaiGo "github.com/openai/openai-go"
	"github.com/openai/openai-go/responses"
	"github.com/openai/openai-go/shared"
)

// TestReplayAcrossStoreLive sends a reply made with store false back with
// store true: its item ids, which OpenAI never stored, replay with their
// content and the request succeeds.
func TestReplayAcrossStoreLive(t *testing.T) {
	g := livetest.Init(t, &openai.OpenAI{APIKey: livetest.Env(t, "OPENAI_API_KEY")})
	ctx := t.Context()
	first, err := g.Generate(ctx, genkit.WithModel(openai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{
		Store:     openaiGo.Bool(false),
		Reasoning: shared.ReasoningParam{Effort: shared.ReasoningEffortMedium},
	})), genkit.WithPrompt("Name a prime number above 50."))
	if err != nil {
		t.Fatalf("first turn: Generate() error = %v", err)
	}
	resp, err := g.Generate(ctx, genkit.WithModel(openai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{Store: openaiGo.Bool(true)})),
		genkit.WithMessages(append(first.History(), genkit.NewUserTextMessage("And one above 100?"))...))
	if err != nil {
		t.Fatalf("second turn with store true: Generate() error = %v", err)
	}
	if resp.Text() == "" {
		t.Error("Text() is empty")
	}
}
