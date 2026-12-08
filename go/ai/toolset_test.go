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

package ai

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/google/go-cmp/cmp"
)

type echoIn struct {
	Text string `json:"text"`
}

func newEchoTool(name string) *Tool[echoIn, string] {
	return NewTool(name, "echoes", func(ctx context.Context, in echoIn) (string, error) {
		return "echo: " + in.Text, nil
	})
}

// callOnceModel asks for the named tool on its first turn and answers with the
// tool's output on the next. It records the tool names of every request and
// streams the tool request when streaming.
func callOnceModel(t *testing.T, r core.Registry, name, toolName string, seen *[][]string) {
	t.Helper()
	defineFakeModel(t, r, fakeModelConfig{
		name: name,
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			var names []string
			for _, d := range req.Tools {
				names = append(names, d.Name)
			}
			*seen = append(*seen, names)
			last := req.Messages[len(req.Messages)-1]
			if last.Role == RoleTool {
				return &ModelResponse{Message: NewModelTextMessage(last.Content[0].ToolResponse.Output.(string))}, nil
			}
			reqPart := NewToolRequestPart(&ToolRequest{Name: toolName, Ref: "1", Input: map[string]any{"text": "hi"}})
			if cb != nil {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{reqPart}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{Message: NewModelMessage(reqPart)}, nil
		},
	})
}

func TestToolsetGenerate(t *testing.T) {
	r := newTestRegistry(t)
	var seen [][]string
	callOnceModel(t, r, "test/toolsetModel", "echo", &seen)

	var gotCtx bool
	type ctxKey struct{}
	ts := NewToolset("srv", func(ctx context.Context) ([]AnyTool, error) {
		gotCtx = ctx.Value(ctxKey{}) == "v"
		return []AnyTool{newEchoTool("srv/echo")}, nil
	})

	var chunkNames []string
	ctx := context.WithValue(testCtx, ctxKey{}, "v")
	resp, err := Generate(ctx, r,
		WithModelName("test/toolsetModel"),
		WithPrompt("hi"),
		WithTools(ts),
		WithStreaming(func(ctx context.Context, c *ModelResponseChunk) error {
			for _, p := range c.Content {
				if p.IsToolRequest() {
					chunkNames = append(chunkNames, p.ToolRequest.Name)
				}
			}
			return nil
		}),
	)
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if !gotCtx {
		t.Error("toolset did not receive the generation's context")
	}
	if got, want := resp.Text(), "echo: hi"; got != want {
		t.Errorf("resp.Text() = %q, want %q", got, want)
	}
	// The model sees the bare name; the generation keeps the full one.
	if diff := cmp.Diff([][]string{{"echo"}, {"echo"}}, seen); diff != "" {
		t.Errorf("tool names the model saw (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"srv/echo"}, chunkNames); diff != "" {
		t.Errorf("streamed tool request names (-want +got):\n%s", diff)
	}
	var historyNames []string
	for _, msg := range resp.History() {
		for _, p := range msg.Content {
			switch {
			case p.IsToolRequest():
				historyNames = append(historyNames, p.ToolRequest.Name)
			case p.IsToolResponse():
				historyNames = append(historyNames, p.ToolResponse.Name)
			}
		}
	}
	if diff := cmp.Diff([]string{"srv/echo", "srv/echo"}, historyNames); diff != "" {
		t.Errorf("tool names in history (-want +got):\n%s", diff)
	}
}

func TestToolsetErrors(t *testing.T) {
	r := newTestRegistry(t)
	defineFakeModel(t, r, fakeModelConfig{name: "test/toolsetErrModel"})
	defineTool(r, "taken", "registered", func(ctx context.Context, in struct{}) (string, error) { return "", nil })

	tests := []struct {
		name  string
		tools []ToolArg
		want  string
	}{
		{
			name: "toolset fails",
			tools: []ToolArg{NewToolset("broken", func(ctx context.Context) ([]AnyTool, error) {
				return nil, errors.New("server down")
			})},
			want: `toolset "broken": server down`,
		},
		{
			name: "toolset tool has a registered name",
			tools: []ToolArg{NewToolset("set", func(ctx context.Context) ([]AnyTool, error) {
				return []AnyTool{newEchoTool("taken")}, nil
			})},
			want: `tool "taken" of toolset "set" has the name of a registered tool`,
		},
		{
			name: "toolset tool duplicates a tool",
			tools: []ToolArg{
				newEchoTool("echo"),
				NewToolset("set", func(ctx context.Context) ([]AnyTool, error) {
					return []AnyTool{newEchoTool("echo")}, nil
				}),
			},
			want: `duplicate tool "echo"`,
		},
		{
			name: "toolset returns nil tool",
			tools: []ToolArg{NewToolset("set", func(ctx context.Context) ([]AnyTool, error) {
				return []AnyTool{nil}, nil
			})},
			want: "nil tool",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Generate(testCtx, r, WithModelName("test/toolsetErrModel"), WithPrompt("hi"), WithTools(tc.tools...))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("Generate error = %v, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestBareToolNamesKeepFullNameOnCollision(t *testing.T) {
	r := newTestRegistry(t)
	var got []string
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/collisionModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for _, d := range req.Tools {
				got = append(got, d.Name)
			}
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})

	_, err := Generate(testCtx, r,
		WithModelName("test/collisionModel"),
		WithPrompt("hi"),
		WithTools(newEchoTool("a/search"), newEchoTool("b/search"), newEchoTool("x/lookup"), newEchoTool("plain")),
	)
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	slices.Sort(got)
	if diff := cmp.Diff([]string{"a/search", "b/search", "lookup", "plain"}, got); diff != "" {
		t.Errorf("tool names the model saw (-want +got):\n%s", diff)
	}
}

func TestPromptWithToolset(t *testing.T) {
	r := newTestRegistry(t)
	var seen [][]string
	callOnceModel(t, r, "test/promptToolsetModel", "echo", &seen)

	ts := NewToolset("srv", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{newEchoTool("srv/echo")}, nil
	})
	p := DefinePrompt[any](r, "withToolset",
		WithModelName("test/promptToolsetModel"),
		WithPrompt("hi"),
		WithTools(ts),
	)
	// The handle a lookup returns executes with the toolset too.
	for name, p := range map[string]*TextPrompt[any]{"defined": p, "looked up": LookupPrompt(r, "withToolset")} {
		out, _, err := p.Execute(testCtx, nil)
		if err != nil {
			t.Fatalf("%s: Execute: %v", name, err)
		}
		if want := "echo: hi"; out != want {
			t.Errorf("%s: Execute output = %q, want %q", name, out, want)
		}
	}
}

func TestToolsetRegisteredTools(t *testing.T) {
	r := newTestRegistry(t)
	var seen [][]string
	callOnceModel(t, r, "test/regToolsetModel", "regEcho", &seen)

	reg := defineTool(r, "regEcho", "registered echo", func(ctx context.Context, in echoIn) (string, error) {
		return "reg: " + in.Text, nil
	})
	ts := NewToolset("user-tools", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{reg}, nil
	})

	resp, err := Generate(testCtx, r,
		WithModelName("test/regToolsetModel"),
		WithPrompt("hi"),
		WithTools(ts),
	)
	if err != nil {
		t.Fatalf("Generate with registered tool in toolset: %v", err)
	}
	if want := "reg: hi"; resp.Text() != want {
		t.Errorf("Generate() = %q, want %q", resp.Text(), want)
	}
}

type embeddedNilToolset struct {
	Toolset
}

func (embeddedNilToolset) Name() string { return "custom" }

func (embeddedNilToolset) Tools(ctx context.Context) ([]AnyTool, error) {
	var nilTool *Tool[struct{}, string]
	return []AnyTool{nilTool}, nil
}

func TestEmbeddedToolsetNilTool(t *testing.T) {
	r := newTestRegistry(t)
	defineFakeModel(t, r, fakeModelConfig{name: "test/nilToolModel"})

	_, err := Generate(testCtx, r,
		WithModelName("test/nilToolModel"),
		WithPrompt("hi"),
		WithTools(embeddedNilToolset{}),
	)
	if err == nil || !strings.Contains(err.Error(), "nil tool") {
		t.Errorf("Generate error = %v, want nil tool error", err)
	}
}

func TestPromptWithDuplicateToolsetNames(t *testing.T) {
	r := newTestRegistry(t)
	var offered []string
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/dupToolsetPromptModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for _, d := range req.Tools {
				offered = append(offered, d.Name)
			}
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})

	ts1 := NewToolset("github", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{newEchoTool("github_a")}, nil
	})
	ts2 := NewToolset("github", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{newEchoTool("github_b")}, nil
	})
	p := DefinePrompt[any](r, "dupToolsets",
		WithModelName("test/dupToolsetPromptModel"),
		WithPrompt("hi"),
		WithTools(ts1, ts2),
	)
	if _, _, err := p.Execute(testCtx, nil); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	slices.Sort(offered)
	if diff := cmp.Diff([]string{"github_a", "github_b"}, offered); diff != "" {
		t.Errorf("offered tools (-want +got):\n%s", diff)
	}
}
