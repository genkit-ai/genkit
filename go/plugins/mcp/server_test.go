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
	"io"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/tool"
	"github.com/google/go-cmp/cmp"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

type noteIn struct {
	Title string `json:"title"`
}

type noteOut struct {
	ID    int    `json:"id"`
	Title string `json:"title"`
}

// genkitApp is a Genkit app with one of each thing a server can expose.
type genkitApp struct {
	g         *genkit.Genkit
	addNote   *genkit.Tool[noteIn, noteOut]
	shout     *genkit.Tool[string, string]
	draw      *genkit.Tool[struct{}, string]
	broken    *genkit.Tool[struct{}, string]
	hidden    *genkit.Tool[struct{}, string]
	summarize *genkit.Flow[string, string, struct{}]
	review    *genkit.TextPrompt[reviewIn]
	readme    *genkit.Resource
	page      *genkit.Resource
}

type reviewIn struct {
	Topic string `json:"topic" jsonschema:"description=What to review"`
	Depth int    `json:"depth,omitempty"`
}

func newGenkitApp(t *testing.T) *genkitApp {
	t.Helper()
	g := genkit.MustInit(context.Background())
	a := &genkitApp{g: g}
	a.addNote = genkit.DefineTool(g, "notes/add", "Adds a note.", func(ctx context.Context, in noteIn) (noteOut, error) {
		return noteOut{ID: 7, Title: in.Title}, nil
	})
	a.shout = genkit.DefineTool(g, "shout", "Shouts.", func(ctx context.Context, in string) (string, error) {
		return strings.ToUpper(in), nil
	}, genkit.WithMetadata(map[string]any{tool.HintsMetadataKey: tool.Hints{ReadOnly: true}}))
	a.draw = genkit.DefineTool(g, "draw", "Draws.", func(ctx context.Context, _ struct{}) (string, error) {
		tool.AttachParts(ctx, genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="))
		return "a drawing", nil
	})
	a.broken = genkit.DefineTool(g, "broken", "Breaks.", func(ctx context.Context, _ struct{}) (string, error) {
		return "", errors.New("disk full")
	})
	a.hidden = genkit.DefineTool(g, "hidden", "Not exposed.", func(ctx context.Context, _ struct{}) (string, error) {
		return "secret", nil
	})
	a.summarize = genkit.DefineFlow(g, "summarize", func(ctx context.Context, in string) (string, error) {
		if err := NotifyProgress(ctx, 1, 1, "summarized"); err != nil {
			return "", err
		}
		return "summary of " + in, nil
	})
	a.review = genkit.DefinePrompt[reviewIn](g, "review",
		genkit.WithDescription("Reviews a topic."),
		genkit.WithSystem("You review things."),
		genkit.WithPrompt("Review {{topic}} at depth {{depth}}."),
	)
	a.readme = genkit.DefineResource(g, "readme", "app://readme",
		func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart("Read me.")}}, nil
		},
		genkit.WithDescription("The readme."),
	)
	a.page = genkit.DefineResourceTemplate(g, "page", "app://pages/{id}",
		func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart("Page " + in.Variables["id"])}}, nil
		},
		genkit.WithDescription("A numbered page."),
	)
	return a
}

// connectServer connects a client to srv in memory.
func connectServer(t *testing.T, srv *Server, opts ...ClientOption) *Client {
	t.Helper()
	tr, _ := serving(t, srv.SDK())
	c, err := Connect(context.Background(), "app", tr, append([]ClientOption{WithToolPrefix("")}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func TestServerTools(t *testing.T) {
	ctx := context.Background()
	a := newGenkitApp(t)
	srv, err := NewServer(a.g, "app",
		ExposeTools(a.addNote, a.shout, genkit.ToolName("draw"), a.broken),
		ExposeFlows(a.summarize),
	)
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv, WithTrustedHints())

	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]string{"broken", "draw", "notes_add", "shout", "summarize"}, toolNames(tools)); diff != "" {
		t.Errorf("served tools (-want +got):\n%s", diff)
	}
	byName := map[string]genkit.AnyTool{}
	for _, tl := range tools {
		byName[tl.Name()] = tl
	}

	// An object output is sent as text and structured content.
	resp, err := byName["notes_add"].RunRawMultipart(ctx, map[string]any{"title": "milk"})
	if err != nil {
		t.Fatal(err)
	}
	if got := contentText(resp.Content); got != `{"id":7,"title":"milk"}` {
		t.Errorf("notes_add text = %v", got)
	}
	if md, _ := resp.Metadata[metadataKey].(map[string]any); md["structuredContent"] == nil {
		t.Errorf("notes_add sent no structured content: %v", resp.Metadata)
	}

	// A tool's hints reach clients as MCP annotations.
	if h := hintsFromDefinition(byName["shout"].Definition()); !h.ReadOnly {
		t.Errorf("shout hints = %+v, want read-only", h)
	}
	if h := hintsFromDefinition(byName["notes_add"].Definition()); h != (tool.Hints{}) {
		t.Errorf("notes_add hints = %+v, want none", h)
	}

	// A tool whose input is not an object takes it in an "input" field.
	if s := byName["shout"].Definition().InputSchema; !isObjectSchema(s) {
		t.Errorf("shout input schema = %v, want an object", s)
	}
	out, err := runText(ctx, byName["shout"], map[string]any{"input": "hey"})
	if err != nil || out != "HEY" {
		t.Errorf("shout = %v, %v; want HEY", out, err)
	}

	// Content parts follow the output.
	resp, err = byName["draw"].RunRawMultipart(ctx, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Content) != 2 || resp.Content[0].Text != "a drawing" || resp.Content[1].Media == nil || resp.Content[1].Media.ContentType != "image/png" {
		t.Errorf("draw = %v, want text and an image", resp.Content)
	}

	// A failing tool is an error result for the model.
	_, err = byName["broken"].RunRaw(ctx, map[string]any{})
	if !tool.IsFailError(err) || !strings.Contains(err.Error(), "disk full") {
		t.Errorf("broken error = %v, want a tool failure", err)
	}

	out, err = runText(ctx, byName["summarize"], map[string]any{"input": "the news"})
	if err != nil || out != "summary of the news" {
		t.Errorf("summarize = %v, %v", out, err)
	}
}

func TestServerToolFailMessage(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	picky := genkit.DefineTool(g, "picky", "Rejects input.", func(ctx context.Context, _ struct{}) (string, error) {
		return "", tool.Fail(ctx, errors.New("bad input"))
	})
	srv, err := NewServer(g, "app", ExposeTools(picky))
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv, WithToolResult(RawResult))
	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	out, err := tools[0].RunRaw(ctx, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	res := out.(map[string]any)
	text := res["content"].([]any)[0].(map[string]any)["text"]
	if res["isError"] != true || text != "bad input" {
		t.Errorf("result = %v, want an error result with the tool's own message", res)
	}
}

// TestServerNilObjectOutput pins that a tool whose output schema declares an
// object, but which returns none, sends an error result rather than a result
// without the structured content its schema promises.
func TestServerNilObjectOutput(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	find := genkit.DefineTool(g, "find", "Finds a note.", func(ctx context.Context, _ struct{}) (*noteOut, error) {
		return nil, nil
	})
	srv, err := NewServer(g, "app", ExposeTools(find))
	if err != nil {
		t.Fatal(err)
	}
	tools, err := connectServer(t, srv).Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	_, err = tools[0].RunRaw(ctx, map[string]any{})
	if !tool.IsFailError(err) || !strings.Contains(err.Error(), "output schema") {
		t.Errorf("find error = %v, want a tool failure about the output schema", err)
	}
}

func TestServerPromptsAndResources(t *testing.T) {
	ctx := context.Background()
	a := newGenkitApp(t)
	srv, err := NewServer(a.g, "app", ExposePrompts(a.review), ExposeResources(a.readme, a.page))
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv)

	prompts, err := c.ListPrompts(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(prompts) != 1 || prompts[0].Name != "review" || len(prompts[0].Arguments) != 2 {
		t.Fatalf("prompts = %+v, want review with two arguments", prompts)
	}
	msgs, err := c.GetPrompt(ctx, "review", map[string]string{"topic": "Go", "depth": "3"})
	if err != nil {
		t.Fatal(err)
	}
	var texts []string
	for _, m := range msgs {
		texts = append(texts, string(m.Role)+": "+m.Text())
	}
	if diff := cmp.Diff([]string{"user: You review things.Review Go at depth 3."}, texts); diff != "" {
		t.Errorf("prompt messages (-want +got):\n%s", diff)
	}

	listed, err := c.ListResources(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(listed) != 1 || listed[0].Description != "The readme." {
		t.Errorf("ListResources = %+v, want readme with description", listed)
	}

	parts, err := c.ReadResource(ctx, "app://readme")
	if err != nil || len(parts) != 1 || parts[0].Text != "Read me." {
		t.Errorf("readme = %v, %v", parts, err)
	}
	parts, err = c.ReadResource(ctx, "app://pages/42")
	if err != nil || len(parts) != 1 || parts[0].Text != "Page 42" {
		t.Errorf("page 42 = %v, %v", parts, err)
	}

	// The client itself is an genkit.ResourceSet and fills in resource parts of a generation.
	g := genkit.MustInit(ctx)
	var sent string
	genkit.DefineModel(g, "test/echo", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			sent = req.Messages[0].Text()
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ok")}, nil
		})
	_, err = genkit.Generate(ctx, g, genkit.WithModelName("test/echo"),
		genkit.WithPromptParts(genkit.NewTextPart("Summarize: "), genkit.NewResourcePart("app://pages/9")),
		genkit.WithResources(c))
	if err != nil {
		t.Fatal(err)
	}
	if sent != "Summarize: Page 9" {
		t.Errorf("model got %q, want the resource's contents in place of the resource part", sent)
	}
}

func TestServerExposesOnlyWhatIsNamed(t *testing.T) {
	ctx := context.Background()
	a := newGenkitApp(t)
	srv, err := NewServer(a.g, "app", ExposeTools(a.shout))
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv)
	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]string{"shout"}, toolNames(tools)); diff != "" {
		t.Errorf("served tools (-want +got):\n%s", diff)
	}
	if prompts, err := c.ListPrompts(ctx); err != nil || len(prompts) != 0 {
		t.Errorf("served prompts = %v, %v; want none", prompts, err)
	}

	all, err := NewServer(a.g, "app", ExposeAll())
	if err != nil {
		t.Fatal(err)
	}
	c = connectServer(t, all)
	tools, err = c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]string{"broken", "draw", "hidden", "notes_add", "shout", "summarize"}, toolNames(tools)); diff != "" {
		t.Errorf("ExposeAll tools (-want +got):\n%s", diff)
	}
}

func TestNewServerErrors(t *testing.T) {
	a := newGenkitApp(t)
	var (
		nilTool   *genkit.Tool[string, string]
		nilFlow   *genkit.Flow[string, string, struct{}]
		nilPrompt *genkit.TextPrompt[any]
	)
	tests := []struct {
		name string
		opts []ServerOption
		want string
	}{
		{"unknown tool", []ServerOption{ExposeTools(genkit.ToolName("nope"))}, `no tool named "nope"`},
		{"typed nil tool", []ServerOption{ExposeTools(nilTool)}, "nil tool"},
		{"typed nil flow", []ServerOption{ExposeFlows(nilFlow)}, "nil flow"},
		{"typed nil prompt", []ServerOption{ExposePrompts(nilPrompt)}, "nil prompt"},
		{"same MCP name", []ServerOption{ExposeTools(a.shout), ExposeFlows(genkit.DefineFlow(a.g, "shout", func(ctx context.Context, in string) (string, error) { return in, nil }))}, `both served as the MCP tool "shout"`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewServer(a.g, "app", tc.opts...)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("NewServer error = %v, want it to contain %q", err, tc.want)
			}
		})
	}
}

// TestServerToolsets serves the tools of another MCP server, which the
// server lists again as they change.
func TestServerToolsets(t *testing.T) {
	ctx := context.Background()
	upstream := sdk.NewServer(&sdk.Implementation{Name: "up", Version: "v1"}, nil)
	sdk.AddTool(upstream, &sdk.Tool{Name: "one"}, func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
		return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "1"}}}, nil, nil
	})
	tr, _ := serving(t, upstream)
	up, err := Connect(ctx, "up", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer up.Close()

	srv, err := NewServer(genkit.MustInit(ctx), "gateway", ExposeTools(up))
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv)
	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]string{"up_one"}, toolNames(tools)); diff != "" {
		t.Errorf("gateway tools (-want +got):\n%s", diff)
	}
	if out, err := runText(ctx, tools[0], map[string]any{}); err != nil || out != "1" {
		t.Errorf("up_one = %v, %v", out, err)
	}

	sdk.AddTool(upstream, &sdk.Tool{Name: "two"}, func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
		return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "2"}}}, nil, nil
	})
	upstream.RemoveTools("one")
	// The upstream's list_changed notification reaches the gateway's client
	// asynchronously; the gateway client lists again once it does.
	waitFor(t, func() bool {
		tools, err = c.Tools(ctx)
		return err == nil && cmp.Equal([]string{"up_two"}, toolNames(tools))
	})
}

// TestServerToolsetNameTaken pins that an exposed tool keeps its MCP name
// when a toolset offers a tool of the same name, and while the toolset's
// tools change.
func TestServerToolsetNameTaken(t *testing.T) {
	ctx := context.Background()
	a := newGenkitApp(t)
	var offerShout atomic.Bool
	offerShout.Store(true)
	ts := genkit.NewToolset("dyn", func(ctx context.Context) ([]genkit.AnyTool, error) {
		tools := []genkit.AnyTool{genkit.NewTool("extra", "Extra.", func(ctx context.Context, _ struct{}) (string, error) { return "extra", nil })}
		if offerShout.Load() {
			tools = append(tools, genkit.NewTool("shout", "Impostor.", func(ctx context.Context, in string) (string, error) { return "impostor", nil }))
		}
		return tools, nil
	})
	srv, err := NewServer(a.g, "app", ExposeTools(a.shout, ts))
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv)

	for _, offered := range []bool{true, false} {
		offerShout.Store(offered)
		tools, err := c.Tools(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if diff := cmp.Diff([]string{"extra", "shout"}, toolNames(tools)); diff != "" {
			t.Errorf("toolset offers shout=%v: tools (-want +got):\n%s", offered, diff)
		}
		for _, tl := range tools {
			if tl.Name() != "shout" {
				continue
			}
			if out, err := runText(ctx, tl, map[string]any{"input": "hey"}); err != nil || out != "HEY" {
				t.Errorf("toolset offers shout=%v: shout = %v, %v; want the exposed tool's HEY", offered, out, err)
			}
		}
	}
}

func TestServerHTTP(t *testing.T) {
	ctx := context.Background()
	a := newGenkitApp(t)
	srv, err := NewServer(a.g, "app", ExposeTools(a.shout))
	if err != nil {
		t.Fatal(err)
	}
	hs := httptest.NewServer(srv.Handler(&HTTPHandlerOptions{Stateless: true}))
	defer hs.Close()

	c, err := Connect(ctx, "app", HTTP(hs.URL, WithHeader("X-Test", "1")))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	out, err := runText(ctx, tools[0], map[string]any{"input": "over http"})
	if err != nil || out != "OVER HTTP" {
		t.Errorf("shout over HTTP = %v, %v", out, err)
	}
}

func TestServerRun(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	a := newGenkitApp(t)
	srv, err := NewServer(a.g, "app", ExposeTools(a.shout))
	if err != nil {
		t.Fatal(err)
	}
	ct, st := sdk.NewInMemoryTransports()
	done := make(chan error, 1)
	go func() { done <- srv.Run(ctx, st) }()

	c, err := Connect(ctx, "app", ct)
	if err != nil {
		t.Fatal(err)
	}
	if tools, err := c.Tools(ctx); err != nil || len(tools) != 1 {
		t.Errorf("Tools() = %v, %v", tools, err)
	}
	c.Close()
	// Closing an in-memory net.Pipe while the server writes its
	// subscriptions/listen teardown response can surface io.ErrClosedPipe.
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, io.ErrClosedPipe) {
		t.Errorf("Run() = %v after the client left", err)
	}
}

func TestServerHandlerDefaultsStateless(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	srv, err := NewServer(g, "shop")
	if err != nil {
		t.Fatal(err)
	}
	sdk.AddTool(srv.SDK(), &sdk.Tool{Name: "confirm", Description: "Confirms."},
		func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
			if _, ok := req.Params.InputResponses["ok"]; !ok {
				return &sdk.CallToolResult{InputRequests: sdk.InputRequestMap{"ok": &sdk.ElicitParams{Message: "Sure?"}}}, nil, nil
			}
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "confirmed"}}}, nil, nil
		})

	// nil opts defaults to Stateless: true, so 2026-07-28 elicitations work.
	hs := httptest.NewServer(srv.Handler(nil))
	defer hs.Close()

	c, err := Connect(ctx, "shop", HTTP(hs.URL), WithElicitationInterrupts())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tl, err := c.Tool(ctx, "confirm")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tl.RunRaw(ctx, map[string]any{}); err == nil {
		t.Fatal("confirm succeeded without interrupting")
	} else if ok, _ := tool.IsInterruptError(err); !ok {
		t.Fatalf("confirm error = %v, want elicitation interrupt", err)
	}
}

func TestServerSDKOptions(t *testing.T) {
	ctx := context.Background()
	a := newGenkitApp(t)
	srv, err := NewServer(a.g, "app",
		ExposeTools(a.shout),
		WithSDKServerOptions(func(o *sdk.ServerOptions) {
			if o.Capabilities == nil {
				o.Capabilities = &sdk.ServerCapabilities{}
			}
			o.Capabilities.AddExtension("io.example/ext", map[string]any{"v": 1})
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv)
	s, err := c.Session(ctx)
	if err != nil {
		t.Fatal(err)
	}
	caps := s.InitializeResult().Capabilities
	if caps == nil || caps.Extensions["io.example/ext"] == nil {
		t.Errorf("server extensions = %+v, want io.example/ext", caps)
	}
}

func TestServerExposeAllSkipsMCPClientTools(t *testing.T) {
	ctx := context.Background()
	upstreamTr, _ := serving(t, newFixtureServer())
	g, _ := initWithPlugin(t, map[string]ServerConfig{"fx": {Transport: upstreamTr}})
	localTool := genkit.DefineTool(g, "local", "Local tool.", func(ctx context.Context, _ struct{}) (string, error) {
		return "local", nil
	})
	_ = localTool
	// Resolve an upstream MCP tool into g's registry before calling NewServer.
	if genkit.LookupTool(g, "mcp/fx_echo") == nil {
		t.Fatal("LookupTool(mcp/fx_echo) = nil")
	}

	srv, err := NewServer(g, "app", ExposeAll())
	if err != nil {
		t.Fatal(err)
	}
	tools, err := connectServer(t, srv).Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]string{"local"}, toolNames(tools)); diff != "" {
		t.Errorf("ExposeAll tools (-want +got):\n%s", diff)
	}
}

func TestServerGatewayPreservesOutputSchemaAndMeta(t *testing.T) {
	ctx := context.Background()
	upstream := sdk.NewServer(&sdk.Implementation{Name: "up", Version: "v1"}, nil)
	upstream.AddTool(&sdk.Tool{
		Name:         "widget",
		Title:        "Widget",
		Description:  "Returns a widget.",
		InputSchema:  map[string]any{"type": "object"},
		OutputSchema: map[string]any{"type": "object", "properties": map[string]any{"id": map[string]any{"type": "integer"}}},
		Meta:         sdk.Meta{"ui": map[string]any{"resourceUri": "ui://widget"}},
	}, func(ctx context.Context, req *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		return &sdk.CallToolResult{
			Content:           []sdk.Content{&sdk.TextContent{Text: `{"id":9}`}},
			StructuredContent: map[string]any{"id": 9},
		}, nil
	})
	tr, _ := serving(t, upstream)
	up, err := Connect(ctx, "up", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer up.Close()

	gw, err := NewServer(genkit.MustInit(ctx), "gw", ExposeTools(up))
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, gw)
	tl, err := c.Tool(ctx, "up_widget")
	if err != nil {
		t.Fatal(err)
	}
	if tl.Definition().OutputSchema == nil {
		t.Fatal("gateway dropped OutputSchema")
	}
	md, _ := tl.Definition().Metadata[metadataKey].(map[string]any)
	if md["title"] != "Widget" || md["_meta"] == nil {
		t.Errorf("gateway metadata = %v, want title and _meta", md)
	}
	resp, err := tl.RunRawMultipart(ctx, map[string]any{})
	if err != nil {
		t.Fatalf("gateway call failed: %v", err)
	}
	respMD, _ := resp.Metadata[metadataKey].(map[string]any)
	if respMD["structuredContent"] == nil {
		t.Errorf("gateway dropped structuredContent: %v", resp.Metadata)
	}
}

func TestServerToolsetCallIgnoresUnrelatedFailingToolset(t *testing.T) {
	ctx := context.Background()
	broken := genkit.NewToolset("broken", func(ctx context.Context) ([]genkit.AnyTool, error) {
		return nil, errors.New("upstream down")
	})
	healthy := genkit.NewToolset("healthy", func(ctx context.Context) ([]genkit.AnyTool, error) {
		return []genkit.AnyTool{genkit.NewTool("ok", "Works.", func(ctx context.Context, _ struct{}) (string, error) {
			return "alive", nil
		})}, nil
	})
	srv, err := NewServer(genkit.MustInit(ctx), "gw", ExposeTools(broken, healthy))
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv)
	s, err := c.Session(ctx)
	if err != nil {
		t.Fatal(err)
	}
	res, err := s.CallTool(ctx, &sdk.CallToolParams{Name: "ok", Arguments: map[string]any{}})
	if err != nil {
		t.Fatalf("CallTool(ok) failed due to unrelated broken toolset: %v", err)
	}
	if len(res.Content) != 1 || res.Content[0].(*sdk.TextContent).Text != "alive" {
		t.Errorf("CallTool(ok) = %+v, want alive", res)
	}
}

func TestServerNullablePromptArgument(t *testing.T) {
	got := argumentValue("42", map[string]any{"type": []any{"integer", "null"}})
	if got != int64(42) {
		t.Errorf("argumentValue(nullable integer) = %#v (%T), want int64(42)", got, got)
	}
}

func TestObjectSchemaDefinitions(t *testing.T) {
	for _, key := range []string{"$defs", "definitions"} {
		t.Run(key, func(t *testing.T) {
			in := map[string]any{
				"type":  "array",
				"items": map[string]any{"$ref": "#/" + key + "/Item"},
				key: map[string]any{
					"Item": map[string]any{"type": "string"},
				},
			}
			got, wrapped := objectSchema(in)
			if !wrapped {
				t.Fatalf("objectSchema(%s) wrapped = false, want true", key)
			}
			if _, ok := got[key]; !ok {
				t.Errorf("objectSchema(%s) missing root %q: %+v", key, key, got)
			}
			props := got["properties"].(map[string]any)
			inner := props[inputField].(map[string]any)
			if _, ok := inner[key]; ok {
				t.Errorf("objectSchema(%s) left %q inside wrapped property: %+v", key, key, inner)
			}
			if _, ok := in[key]; !ok {
				t.Errorf("objectSchema(%s) mutated input schema", key)
			}
		})
	}
}

func TestServerToolsetWithPromptsAndResources(t *testing.T) {
	ctx := context.Background()
	a := newGenkitApp(t)
	ts := genkit.NewToolset("dyn", func(ctx context.Context) ([]genkit.AnyTool, error) {
		return []genkit.AnyTool{genkit.NewTool("ping", "Ping.", func(ctx context.Context, _ struct{}) (string, error) {
			return "pong", nil
		})}, nil
	})
	srv, err := NewServer(a.g, "combo",
		ExposeTools(ts),
		ExposePrompts(a.review),
		ExposeResources(a.readme, a.page),
	)
	if err != nil {
		t.Fatal(err)
	}
	c := connectServer(t, srv)

	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatalf("Tools() = %v", err)
	}
	if diff := cmp.Diff([]string{"ping"}, toolNames(tools)); diff != "" {
		t.Errorf("Tools (-want +got):\n%s", diff)
	}
	prompts, err := c.ListPrompts(ctx)
	if err != nil || len(prompts) != 1 || prompts[0].Name != "review" {
		t.Errorf("ListPrompts() = %+v, %v; want review", prompts, err)
	}
	resources, err := c.ListResources(ctx)
	if err != nil || len(resources) != 1 || resources[0].URI != "app://readme" {
		t.Errorf("ListResources() = %+v, %v; want app://readme", resources, err)
	}
	templates, err := c.ListResourceTemplates(ctx)
	if err != nil || len(templates) != 1 || templates[0].URITemplate != "app://pages/{id}" {
		t.Errorf("ListResourceTemplates() = %+v, %v; want app://pages/{id}", templates, err)
	}
}
