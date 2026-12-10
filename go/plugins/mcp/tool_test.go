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
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/tool"
	"github.com/google/go-cmp/cmp"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// clientTool returns the tool of a fixture client named name on the server.
func clientTool(t *testing.T, c *Client, name string) genkit.AnyTool {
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
				} else if p.Media != nil {
					content = append(content, p.Media.ContentType)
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
	if !tool.IsFailError(err) || !strings.Contains(err.Error(), "no such city") {
		t.Fatalf("RunRaw error = %v, want a tool failure with the server's message", err)
	}

	// In a generation, the failure answers the call for the model.
	g := genkit.MustInit(ctx)
	scriptedModel(t, g, "fx_fail", map[string]any{})
	got, err := genkit.GenerateText(ctx, g, genkit.WithModelName("test/scripted"), genkit.WithPrompt("go"), genkit.WithTools(c))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "no such city") {
		t.Errorf("model saw %q, want the tool's error", got)
	}
}

func TestToolHintsNeedTrust(t *testing.T) {
	if h := hintsFromDefinition(clientTool(t, connect(t), "weather").Definition()); h != (tool.Hints{}) {
		t.Errorf("hints without WithTrustedHints = %+v, want none", h)
	}
	if h := hintsFromDefinition(clientTool(t, connect(t, WithTrustedHints()), "weather").Definition()); !h.ReadOnly {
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
	ctx := t.Context()
	g := genkit.MustInit(ctx)
	scriptedModel(t, g, "fx_slow", map[string]any{})

	// Hold the server's tool response until the client has observed both
	// progress chunks so notification delivery does not race result completion.
	progressDone := make(chan struct{})
	srv := sdk.NewServer(&sdk.Implementation{Name: "progress", Version: "v1"}, nil)
	sdk.AddTool(srv, &sdk.Tool{Name: "slow", Description: "Reports progress."},
		func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
			for i := 1; i <= 2; i++ {
				if err := req.Session.NotifyProgress(ctx, &sdk.ProgressNotificationParams{
					ProgressToken: req.Params.GetProgressToken(), Progress: float64(i), Total: 2, Message: fmt.Sprintf("step %d", i),
				}); err != nil {
					return nil, nil, err
				}
			}
			select {
			case <-progressDone:
			case <-ctx.Done():
				return nil, nil, ctx.Err()
			}
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "done"}}}, nil, nil
		})
	tr, _ := serving(t, srv)
	c, err := Connect(ctx, "fx", tr)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })

	var progress []string
	var closed bool
	for v, err := range genkit.GenerateStream(ctx, g, genkit.WithModelName("test/scripted"), genkit.WithPrompt("go"), genkit.WithTools(c)) {
		if err != nil {
			t.Fatal(err)
		}
		if v.Done || v.Chunk.Role != genkit.RoleTool {
			continue
		}
		for _, p := range v.Chunk.Content {
			if md, ok := p.Metadata[metadataKey].(map[string]any); ok && md["progress"] != nil {
				progress = append(progress, p.Text)
				if len(progress) == 2 && !closed {
					close(progressDone)
					closed = true
				}
			}
		}
	}
	if !closed {
		close(progressDone)
	}
	if diff := cmp.Diff([]string{"step 1", "step 2"}, progress); diff != "" {
		t.Errorf("progress chunks (-want +got):\n%s", diff)
	}
}

func TestClientToolAndSelectFailFast(t *testing.T) {
	ctx := context.Background()
	c := connect(t, WithToolFilter(DenyTools("fail")))

	echo, err := c.Tool(ctx, "echo")
	if err != nil {
		t.Fatalf("Tool(echo): %v", err)
	}
	if out, err := runText(ctx, echo, map[string]any{"text": "direct"}); err != nil || out != "echo: direct" {
		t.Errorf("direct echo = %q, %v", out, err)
	}
	if _, err := c.Tool(ctx, "does_not_exist"); err == nil || !strings.Contains(err.Error(), "does_not_exist") {
		t.Errorf("Tool(does_not_exist) error = %v, want missing tool error", err)
	}
	if _, err := c.Tool(ctx, "fail"); err == nil || !strings.Contains(err.Error(), "fail") {
		t.Errorf("Tool(filtered out) error = %v, want missing tool error", err)
	}
	if _, err := c.Select("echo", "typo").Tools(ctx); err == nil || !strings.Contains(err.Error(), "typo") {
		t.Errorf("Select(echo, typo) error = %v, want error naming typo", err)
	}
}

func TestToolCacheTTLAndInvalidate(t *testing.T) {
	ctx := context.Background()

	// Stateless server (ListChanged: false, TTLMs: 0): WithToolCache caches it,
	// and InvalidateTools clears the cache.
	var listCalls atomic.Int32
	srv := sdk.NewServer(&sdk.Implementation{Name: "stateless", Version: "v1"}, &sdk.ServerOptions{
		Capabilities: &sdk.ServerCapabilities{Tools: &sdk.ToolCapabilities{ListChanged: false}},
	})
	srv.AddReceivingMiddleware(func(next sdk.MethodHandler) sdk.MethodHandler {
		return func(ctx context.Context, method string, req sdk.Request) (sdk.Result, error) {
			if method == "tools/list" {
				listCalls.Add(1)
			}
			return next(ctx, method, req)
		}
	})
	sdk.AddTool(srv, &sdk.Tool{Name: "ping"}, func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
		return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "pong"}}}, nil, nil
	})

	tr, _ := serving(t, srv)
	c, err := Connect(ctx, "s", tr, WithToolCache(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	if _, err := c.Tools(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Tools(ctx); err != nil {
		t.Fatal(err)
	}
	if got := listCalls.Load(); got != 1 {
		t.Errorf("tools/list calls with WithToolCache(1m) = %d, want 1", got)
	}

	c.InvalidateTools()
	if _, err := c.Tools(ctx); err != nil {
		t.Fatal(err)
	}
	if got := listCalls.Load(); got != 2 {
		t.Errorf("tools/list calls after InvalidateTools = %d, want 2", got)
	}

	// Negative WithToolCache disables caching even when ListChanged is true.
	var liveCalls atomic.Int32
	liveSrv := sdk.NewServer(&sdk.Implementation{Name: "live", Version: "v1"}, nil)
	liveSrv.AddReceivingMiddleware(func(next sdk.MethodHandler) sdk.MethodHandler {
		return func(ctx context.Context, method string, req sdk.Request) (sdk.Result, error) {
			if method == "tools/list" {
				liveCalls.Add(1)
			}
			return next(ctx, method, req)
		}
	})
	sdk.AddTool(liveSrv, &sdk.Tool{Name: "ping"}, func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
		return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "pong"}}}, nil, nil
	})
	liveTr, _ := serving(t, liveSrv)
	cNoCache, err := Connect(ctx, "live", liveTr, WithToolCache(-1))
	if err != nil {
		t.Fatal(err)
	}
	defer cNoCache.Close()
	if _, err := cNoCache.Tools(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := cNoCache.Tools(ctx); err != nil {
		t.Fatal(err)
	}
	if got := liveCalls.Load(); got != 2 {
		t.Errorf("tools/list calls with WithToolCache(-1) = %d, want 2", got)
	}
}

func TestToolTimeout(t *testing.T) {
	ctx := context.Background()
	srv := sdk.NewServer(&sdk.Implementation{Name: "slow", Version: "v1"}, nil)
	sdk.AddTool(srv, &sdk.Tool{Name: "hang"}, func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
		select {
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		case <-time.After(5 * time.Second):
			return &sdk.CallToolResult{}, nil, nil
		}
	})
	tr, _ := serving(t, srv)
	c, err := Connect(ctx, "slow", tr, WithToolTimeout(30*time.Millisecond))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tl, err := c.Tool(ctx, "hang")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tl.RunRaw(ctx, map[string]any{}); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("hang error = %v, want DeadlineExceeded", err)
	}
}

func TestToolOutputSchemaAndMetaPreserved(t *testing.T) {
	ctx := context.Background()
	srv := sdk.NewServer(&sdk.Implementation{Name: "rich", Version: "v1"}, nil)
	srv.AddTool(&sdk.Tool{
		Name:         "widget",
		Title:        "Widget Builder",
		Description:  "Builds a widget.",
		InputSchema:  map[string]any{"type": "object"},
		OutputSchema: map[string]any{"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": map[string]any{"id": map[string]any{"type": "integer"}}},
		Meta:         sdk.Meta{"ui": map[string]any{"resourceUri": "ui://widget"}},
	}, func(ctx context.Context, req *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		return &sdk.CallToolResult{StructuredContent: map[string]any{"id": 1}}, nil
	})
	tr, _ := serving(t, srv)
	c, err := Connect(ctx, "rich", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tl, err := c.Tool(ctx, "widget")
	if err != nil {
		t.Fatal(err)
	}
	def := tl.Definition()
	if def.OutputSchema == nil || def.OutputSchema["type"] != "object" {
		t.Errorf("OutputSchema = %v, want object schema", def.OutputSchema)
	}
	if _, hasDialect := def.OutputSchema["$schema"]; hasDialect {
		t.Errorf("OutputSchema kept $schema: %v", def.OutputSchema)
	}
	md, _ := def.Metadata[metadataKey].(map[string]any)
	if md["title"] != "Widget Builder" {
		t.Errorf("metadata title = %v, want Widget Builder", md["title"])
	}
	meta, _ := md["_meta"].(map[string]any)
	if meta["ui"] == nil {
		t.Errorf("metadata _meta = %v, want ui", meta)
	}
}
