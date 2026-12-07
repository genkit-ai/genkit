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
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/google/go-cmp/cmp"
)

// clientTool returns the tool of a fixture client named name on the server.
func clientTool(t *testing.T, c *Client, name string) ai.AnyTool {
	t.Helper()
	tools, err := c.Tools(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	for _, tool := range tools {
		if tool.Name() == c.toolName(name) {
			return tool
		}
	}
	t.Fatalf("no tool %q among %v", name, toolNames(tools))
	return nil
}

func TestToolResults(t *testing.T) {
	ctx := context.Background()
	tests := []struct {
		name        string
		result      ToolResultFunc
		tool        string
		wantOutput  any
		wantContent []string // the text of text parts, the content type of others
		wantStruct  bool     // whether the metadata keeps structured content
	}{
		{name: "content text", tool: "echo", wantContent: []string{"echo: hi"}},
		{name: "content media", tool: "image", wantContent: []string{"a drawing", "image/png"}},
		{name: "content structured only", tool: "weather", wantContent: []string{`{"temp":21}`}, wantStruct: true},
		{name: "structured", result: StructuredResult, tool: "weather", wantOutput: map[string]any{"temp": float64(21)}, wantStruct: true},
		{name: "structured falls back", result: StructuredResult, tool: "echo", wantContent: []string{"echo: hi"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var opts []ClientOption
			if tc.result != nil {
				opts = append(opts, WithToolResult(tc.result))
			}
			c := connect(t, opts...)
			in := map[string]any{}
			if tc.tool == "echo" {
				in["text"] = "hi"
			}
			resp, err := clientTool(t, c, tc.tool).RunRawMultipart(ctx, in)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tc.wantOutput, resp.Output); diff != "" {
				t.Errorf("output (-want +got):\n%s", diff)
			}
			var content []string
			for _, p := range resp.Content {
				if p.IsText() {
					content = append(content, p.Text)
				} else {
					content = append(content, p.ContentType)
				}
			}
			if diff := cmp.Diff(tc.wantContent, content); diff != "" {
				t.Errorf("content (-want +got):\n%s", diff)
			}
			details, _ := resp.Metadata[metadataKey].(map[string]any)
			if _, ok := details["structuredContent"]; ok != tc.wantStruct {
				t.Errorf("response metadata %v, want structured content kept: %v", resp.Metadata, tc.wantStruct)
			}
		})
	}
}

func TestRawResult(t *testing.T) {
	c := connect(t, WithToolResult(RawResult))
	resp, err := clientTool(t, c, "fail").RunRawMultipart(context.Background(), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	// The output is the whole result, as JSON once it leaves the tool.
	res, ok := resp.Output.(map[string]any)
	if !ok || res["isError"] != true || res["content"] == nil {
		t.Errorf("output = %#v, want the error result itself", resp.Output)
	}
}

func TestToolErrorResultReachesModel(t *testing.T) {
	ctx := context.Background()
	c := connect(t)
	_, err := clientTool(t, c, "fail").RunRaw(ctx, map[string]any{})
	if !ai.IsToolFailError(err) || !strings.Contains(err.Error(), "no such city") {
		t.Fatalf("RunRaw error = %v, want a tool failure with the server's message", err)
	}

	// In a generation, the failure answers the call for the model.
	g := genkit.MustInit(ctx)
	scriptedModel(t, g, "fx_fail", map[string]any{})
	got, err := genkit.GenerateText(ctx, g, ai.WithModelName("test/scripted"), ai.WithPrompt("go"), ai.WithTools(c))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "no such city") {
		t.Errorf("model saw %q, want the tool's error", got)
	}
}

func TestToolHintsNeedTrust(t *testing.T) {
	if h := clientTool(t, connect(t), "weather").Definition().Hints(); h != (ai.ToolHints{}) {
		t.Errorf("hints without WithTrustedHints = %+v, want none", h)
	}
	if h := clientTool(t, connect(t, WithTrustedHints()), "weather").Definition().Hints(); !h.ReadOnly {
		t.Errorf("hints with WithTrustedHints = %+v, want read-only", h)
	}
}

func TestToolMetadataHasAnnotations(t *testing.T) {
	c := connect(t)
	want := map[string]any{"server": "fx", "name": "weather", "annotations": map[string]any{"readOnlyHint": true, "idempotentHint": false}}
	if diff := cmp.Diff(want, clientTool(t, c, "weather").Definition().Metadata[metadataKey]); diff != "" {
		t.Errorf("tool metadata (-want +got):\n%s", diff)
	}
}

func TestToolInputSchemaDropsDialect(t *testing.T) {
	c := connect(t)
	tool := clientTool(t, c, "dialect")
	if _, ok := tool.Definition().InputSchema["$schema"]; ok {
		t.Errorf("input schema keeps $schema: %v", tool.Definition().InputSchema)
	}
	out, err := runText(context.Background(), tool, map[string]any{"n": 3})
	if err != nil {
		t.Fatal(err)
	}
	if out != `{"n":3}` {
		t.Errorf("RunRaw() = %v, want the arguments sent", out)
	}
}

func TestToolProgressStreams(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	scriptedModel(t, g, "fx_slow", map[string]any{})
	c := connect(t)

	var progress []string
	for v, err := range genkit.GenerateStream(ctx, g, ai.WithModelName("test/scripted"), ai.WithPrompt("go"), ai.WithTools(c)) {
		if err != nil {
			t.Fatal(err)
		}
		if v.Done || v.Chunk.Role != ai.RoleTool {
			continue
		}
		for _, p := range v.Chunk.Content {
			if md, ok := p.Metadata[metadataKey].(map[string]any); ok && md["progress"] != nil {
				progress = append(progress, p.Text)
			}
		}
	}
	if diff := cmp.Diff([]string{"step 1", "step 2"}, progress); diff != "" {
		t.Errorf("progress chunks (-want +got):\n%s", diff)
	}
}
