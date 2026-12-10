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

package middleware

import (
	"context"
	"errors"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

// failingTool registers a tool that always fails with err.
func failingTool(r *genkit.Genkit, name string, err error) genkit.AnyTool {
	return registerTestTool(r, name, "always fails",
		func(ctx context.Context, input struct{}) (string, error) {
			return "", err
		})
}

// toolLoopModel requests the named tools, one per turn, and then answers
// "done". It records every tool response it receives in *got.
func toolLoopModel(got *[]*genkit.Part, names ...string) untypedModelFunc {
	turn := 0
	return func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		if last := req.Messages[len(req.Messages)-1]; last.Role == genkit.RoleTool {
			*got = append(*got, last.Content...)
		}
		if turn == len(names) {
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("done")}, nil
		}
		turn++
		return &genkit.ModelResponse{Request: req, Message: &genkit.Message{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: names[turn-1], Input: map[string]any{}})},
		}}, nil
	}
}

// errorMessage returns the error a tool error response carries, or fails t.
func errorMessage(t *testing.T, p *genkit.Part) string {
	t.Helper()
	if !p.ToolResponse.IsError() {
		t.Fatalf("part %+v is not a tool error response", p)
	}
	out, ok := p.ToolResponse.Output.(map[string]any)
	if !ok {
		t.Fatalf("tool error output = %T, want map[string]any", p.ToolResponse.Output)
	}
	msg, _ := out["error"].(string)
	return msg
}

func TestSoftToolErrorsReturnsErrorsOnEveryTurn(t *testing.T) {
	r := newTestRegistry(t)
	var got []*genkit.Part
	m := defineToolModel(t, r, "test/loop", toolLoopModel(&got, "flaky", "missing", "flaky"))
	flaky := failingTool(r, "flaky", errors.New("upstream timeout"))

	resp, err := genkit.Generate(ctx, r,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(flaky),
		genkit.WithUse(&SoftToolErrors{}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "done" {
		t.Errorf("Text() = %q, want %q", resp.Text(), "done")
	}
	if len(got) != 3 {
		t.Fatalf("model received %d tool responses, want 3", len(got))
	}
	for i, want := range []string{"upstream timeout", `tool "missing" not found`, "upstream timeout"} {
		if msg := errorMessage(t, got[i]); !strings.Contains(msg, want) {
			t.Errorf("response %d error = %q, want it to contain %q", i, msg, want)
		}
	}
}

func TestSoftToolErrorsLimitedToListedTools(t *testing.T) {
	r := newTestRegistry(t)
	var got []*genkit.Part
	m := defineToolModel(t, r, "test/loop", toolLoopModel(&got, "covered", "uncovered"))
	covered := failingTool(r, "covered", errors.New("boom"))
	uncovered := failingTool(r, "uncovered", errors.New("boom"))

	_, err := genkit.Generate(ctx, r,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(covered, uncovered),
		genkit.WithUse(&SoftToolErrors{Tools: []string{"covered"}}),
	)
	if !errors.Is(err, genkit.ErrToolFailed) {
		t.Fatalf("err = %v, want ErrToolFailed from the uncovered tool", err)
	}
	if len(got) != 1 || errorMessage(t, got[0]) == "" {
		t.Errorf("model received %v, want the covered tool's error alone", got)
	}
}

func TestSoftToolErrorsCombineAcrossInstances(t *testing.T) {
	r := newTestRegistry(t)
	var got []*genkit.Part
	m := defineToolModel(t, r, "test/loop", toolLoopModel(&got, "a", "b"))
	a := failingTool(r, "a", errors.New("boom"))
	b := failingTool(r, "b", errors.New("boom"))

	_, err := genkit.Generate(ctx, r,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(a, b),
		genkit.WithUse(&SoftToolErrors{Tools: []string{"a"}}, &SoftToolErrors{Tools: []string{"b"}}),
	)
	if err != nil {
		t.Fatalf("err = %v, want each tool covered by one of the two instances", err)
	}
	if len(got) != 2 {
		t.Fatalf("model received %d tool responses, want 2", len(got))
	}
}

func TestSoftToolErrorsKeepsApprovalInterrupts(t *testing.T) {
	r := newTestRegistry(t)
	var got []*genkit.Part
	m := defineToolModel(t, r, "test/loop", toolLoopModel(&got, "dangerous"))
	dangerous := defineTool(t, r, "dangerous")

	resp, err := genkit.Generate(ctx, r,
		genkit.WithModel(m),
		genkit.WithPrompt("go"),
		genkit.WithTools(dangerous),
		genkit.WithUse(&SoftToolErrors{}, &ToolApproval{}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if resp.FinishReason != "interrupted" {
		t.Errorf("FinishReason = %q, want interrupted", resp.FinishReason)
	}
}
