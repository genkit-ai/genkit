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

package middlewarex

import (
	"context"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
)

func TestArtifactsReadonlyOmitsWriteTool(t *testing.T) {
	hooks, err := (&Artifacts{Readonly: true}).New(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(hooks.Tools) != 1 || hooks.Tools[0].Name() != "read_artifact" {
		t.Fatalf("readonly should expose only read_artifact, got %v", toolNames(hooks.Tools))
	}

	hooks, err = (&Artifacts{}).New(ctx)
	if err != nil {
		t.Fatal(err)
	}
	names := toolNames(hooks.Tools)
	if len(names) != 2 || !contains(names, "read_artifact") || !contains(names, "write_artifact") {
		t.Fatalf("default should expose read_artifact and write_artifact, got %v", names)
	}
}

func TestArtifactsWriteThenRead(t *testing.T) {
	g := newTestGenkit(t)

	// The model writes an artifact, reads it back, then finishes.
	model := toolModel(t, g, "test/artifact-model", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		var wrote, read bool
		for _, m := range req.Messages {
			for _, p := range m.Content {
				if p.IsToolResponse() && p.ToolResponse != nil {
					switch p.ToolResponse.Name {
					case "write_artifact":
						wrote = true
					case "read_artifact":
						read = true
					}
				}
			}
		}
		switch {
		case read:
			return textResp(req, "done"), nil
		case wrote:
			return toolReqResp(req, &genkit.ToolRequest{Name: "read_artifact", Input: map[string]any{"name": "report.md"}}), nil
		default:
			return toolReqResp(req, &genkit.ToolRequest{Name: "write_artifact", Input: map[string]any{"name": "report.md", "content": "hello world"}}), nil
		}
	})

	builder := genkitx.DefineAgent[any](g, "builder",
		genkitx.InlinePrompt{genkit.WithModel(model), genkit.WithSystem("be a builder"), genkit.WithUse(&Artifacts{})},
	)

	out, err := builder.RunText(ctx, "make a report")
	if err != nil {
		t.Fatal(err)
	}

	// read_artifact returned the content written by write_artifact.
	reads := toolOutputs(statemessages(out), "read_artifact")
	if len(reads) == 0 {
		t.Fatal("no read_artifact tool response found")
	}
	read := decodeToolOutput[readArtifactOutput](t, reads[0])
	if !read.Found || read.Content != "hello world" {
		t.Errorf("read_artifact = %+v, want found with content %q", read, "hello world")
	}

	// The artifact persisted on the session.
	if !hasArtifactNamed(out.Artifacts, "report.md") {
		t.Errorf("expected artifact %q on session; got %v", "report.md", artifactNames(out.Artifacts))
	}
}

func TestArtifactsSystemPromptListing(t *testing.T) {
	g := newTestGenkit(t)

	var captured []*genkit.Message
	capture := toolModel(t, g, "test/capture", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		captured = req.Messages
		return textResp(req, "ok"), nil
	})

	// A custom agent seeds an artifact, then generates with the Artifacts
	// middleware so the listing reflects the seeded artifact.
	lister := genkitx.DefineCustomAgent[any](g, "lister",
		func(ctx context.Context, resp genkitx.Responder, sess *genkitx.SessionRunner[any]) (*genkitx.AgentResult, error) {
			err := sess.Run(ctx, func(ctx context.Context, input *genkitx.AgentInput) (*genkitx.TurnResult, error) {
				resp.SendArtifact(&genkitx.Artifact{
					Name:  "notes.md",
					Parts: []*genkit.Part{genkit.NewTextPart("some notes here")},
				})
				if _, err := genkit.Generate(ctx, g,
					genkit.WithModel(capture),
					genkit.WithMessages(input.Message),
					genkit.WithUse(&Artifacts{}),
				); err != nil {
					return nil, err
				}
				return &genkitx.TurnResult{FinishReason: genkitx.AgentFinishReasonStop}, nil
			})
			if err != nil {
				return nil, err
			}
			return &genkitx.AgentResult{Message: genkit.NewModelTextMessage("listed")}, nil
		},
	)

	if _, err := lister.RunText(ctx, "what artifacts are there?"); err != nil {
		t.Fatal(err)
	}

	sys := findSystem(captured)
	if sys == nil {
		t.Fatalf("expected a system message; got %v", captured)
	}
	text := systemText(sys)
	if !strings.Contains(text, "<artifacts>") || !strings.Contains(text, "notes.md") {
		t.Errorf("system prompt missing artifact listing for notes.md; got:\n%s", text)
	}
}

func TestArtifactsNoSession(t *testing.T) {
	g := newTestGenkit(t)

	// With a plain Generate call there is no agent session.
	model := toolModel(t, g, "test/no-session", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		for _, m := range req.Messages {
			for _, p := range m.Content {
				if p.IsToolResponse() {
					return textResp(req, "done"), nil
				}
			}
		}
		return toolReqResp(req, &genkit.ToolRequest{Name: "read_artifact", Input: map[string]any{"name": "x"}}), nil
	})

	resp, err := genkit.Generate(ctx, g, genkit.WithModel(model), genkit.WithPrompt("read x"), genkit.WithUse(&Artifacts{}))
	if err != nil {
		t.Fatal(err)
	}
	reads := toolOutputs(resp.History(), "read_artifact")
	if len(reads) == 0 {
		t.Fatal("no read_artifact tool response found")
	}
	read := decodeToolOutput[readArtifactOutput](t, reads[0])
	if read.Found || !strings.Contains(read.Content, "no active session") {
		t.Errorf("expected a no-active-session result, got %+v", read)
	}
}

func toolNames(tools []genkit.AnyTool) []string {
	names := make([]string, 0, len(tools))
	for _, tl := range tools {
		names = append(names, tl.Name())
	}
	return names
}

func contains(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}
