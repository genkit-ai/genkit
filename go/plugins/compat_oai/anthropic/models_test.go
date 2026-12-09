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

package anthropic

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/genkit-ai/genkit-go/plugins/internal/livetest"
	genkit "github.com/genkit-ai/genkit-go/v2"
)

// TestCuratedModels verifies catalog invariants across every curated entry
// without mirroring the full model ID list.
func TestCuratedModels(t *testing.T) {
	if len(supportedModels) == 0 {
		t.Fatal("supportedModels is empty")
	}
	for id, opts := range supportedModels {
		if !strings.HasPrefix(id, "claude-") {
			t.Errorf("%s: unexpected model prefix", id)
		}
		if opts.Label == "" {
			t.Errorf("%s has no label", id)
		}
		alias := id
		if i := strings.LastIndex(id, "-20"); i > 0 {
			alias = id[:i]
		}
		if !slices.Contains(opts.Versions, alias) {
			t.Errorf("%s versions = %v, want them to include %s", id, opts.Versions, alias)
		}
		if opts.Supports == nil {
			t.Errorf("%s has no supports", id)
		} else if opts.Supports.Constrained != genkit.ConstrainedSupportAll || !opts.Supports.SystemRole || !opts.Supports.Tools || !opts.Supports.Media {
			t.Errorf("%s supports = %+v, want the structured-output set", id, opts.Supports)
		}
		if opts.Stage != genkit.ModelStageStable {
			t.Errorf("%s stage = %q, want %q", id, opts.Stage, genkit.ModelStageStable)
		}
	}
}

// TestNoRetiredModels guards the curated list against IDs the API no longer
// serves. Init registers every curated model, so a retired one would be
// offered and then fail each request with a 404.
//
// Retirements: https://platform.claude.com/docs/en/about-claude/model-deprecations
func TestNoRetiredModels(t *testing.T) {
	retired := []string{
		"claude-sonnet-4-5", // retired 2026-11-30
		"claude-opus-4-1",   // retired 2026-08-05
		"claude-opus-4",     // retired 2026-06-15
		"claude-sonnet-4",   // retired 2026-06-15
		"claude-3-7-sonnet", // retired 2026-02-19
		"claude-3-5-haiku",  // retired 2026-02-19
		"claude-3-haiku",    // retired 2026-04-20
		"claude-3-opus",     // retired 2026-01-05
		"claude-3-5-sonnet", // retired 2025-10-28
		"claude-3-sonnet",   // retired 2025-07-21
	}
	for id, opts := range supportedModels {
		for _, name := range append([]string{id}, opts.Versions...) {
			for _, r := range retired {
				// A retired family prefix on its own, followed by a date, or
				// followed by -latest. Matching only those suffixes keeps
				// claude-opus-4 from matching claude-opus-4-5.
				if name == r || strings.HasPrefix(name, r+"-20") || strings.HasPrefix(name, r+"-latest") {
					t.Errorf("%s (curated as %s) is retired", name, id)
				}
			}
		}
	}
}

// TestDynamicModelOptions pins what an uncurated ID resolves with: the full
// Claude set without native constrained generation, since the base URL can
// point at a gateway serving models that predate Structured Outputs.
func TestDynamicModelOptions(t *testing.T) {
	opts := (&Anthropic{}).modelOptions("claude-something-unreleased")
	if opts.Supports.Constrained != "" {
		t.Errorf("dynamic constrained = %q, want unset", opts.Supports.Constrained)
	}
	if !opts.Supports.Tools || !opts.Supports.SystemRole || !opts.Supports.Media || !opts.Supports.Multiturn {
		t.Errorf("dynamic supports = %+v, want the full Claude set", opts.Supports)
	}
	if opts.Stage != genkit.ModelStageStable {
		t.Errorf("dynamic stage = %q, want %q", opts.Stage, genkit.ModelStageStable)
	}
}

// TestSupportedModelsAreServableLive sends one small request to every curated
// model through the OpenAI-compatible endpoint, so a retired model is caught
// here rather than by an application. A retired model left in supportedModels
// still resolves and registers with curated capabilities, and only fails when
// a request comes back 404.
//
// Reads supportedModels directly so a model added to the catalog is covered
// without touching this test.
//
// Retirements: https://platform.claude.com/docs/en/about-claude/model-deprecations
func TestSupportedModelsAreServableLive(t *testing.T) {
	livetest.Env(t, "ANTHROPIC_API_KEY")
	livetest.Expensive(t)

	ctx := context.Background()
	g := genkit.MustInit(ctx, genkit.WithPlugins(&Anthropic{}))

	for id := range supportedModels {
		t.Run(id, func(t *testing.T) {
			t.Parallel()
			resp, err := genkit.Generate(ctx, g,
				// Temperature stays unset: it is deprecated on Claude 4.7 and
				// later and returns 400 when set. A model that thinks by
				// default can use the whole budget before any text, so a stop
				// at the output limit counts as servable.
				genkit.WithModel(ModelRef(id, &ChatConfig{MaxOutputTokens: 1024})),
				genkit.WithPrompt("Reply with the single word: ok"))
			if err != nil {
				t.Fatalf("%s is curated but not servable: %v", id, err)
			}
			if strings.TrimSpace(resp.Text()) == "" && resp.FinishReason != genkit.FinishReasonLength {
				t.Errorf("%s returned an empty response (finish reason %q)", id, resp.FinishReason)
			}
		})
	}
}
