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
	"slices"
	"strings"
	"testing"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/google/go-cmp/cmp"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

func initWithPlugin(t *testing.T, servers map[string]ServerConfig) (*genkit.Genkit, *MCP) {
	t.Helper()
	m := &MCP{Servers: servers}
	g, err := genkit.Init(context.Background(), genkit.WithPlugins(m))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { g.Close() })
	return g, m
}

func TestPluginResolvesToolsByName(t *testing.T) {
	ctx := context.Background()
	tr, _ := serving(t, newFixtureServer())
	g, m := initWithPlugin(t, map[string]ServerConfig{
		"fx": {Transport: tr, Options: []ClientOption{WithToolFilter(AllowTools("echo", "weather"))}},
	})

	descs, err := m.ListActions(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var keys []string
	for _, d := range descs {
		keys = append(keys, d.Key)
	}
	slices.Sort(keys)
	if diff := cmp.Diff([]string{"/tool.v2/mcp/fx_echo", "/tool.v2/mcp/fx_weather"}, keys); diff != "" {
		t.Errorf("listed actions (-want +got):\n%s", diff)
	}

	tool := genkit.LookupTool(g, "mcp/fx_echo")
	if tool == nil {
		t.Fatal(`LookupTool("mcp/fx_echo") = nil`)
	}
	if out, err := runText(ctx, tool, map[string]any{"text": "a"}); err != nil || out != "echo: a" {
		t.Errorf("mcp/fx_echo = %v, %v", out, err)
	}
	if genkit.LookupTool(g, "mcp/fx_fail") != nil {
		t.Error("a filtered-out tool resolved")
	}

	// A .prompt file names the tool; the model sees its bare name.
	scriptedModel(t, g, "fx_echo", map[string]any{"text": "from a prompt"})
	p, err := genkit.LoadPromptFromSource(g, "---\nmodel: test/scripted\ntools: [mcp/fx_echo]\n---\nRepeat something.", "repeat", "")
	if err != nil {
		t.Fatal(err)
	}
	got, _, err := p.Execute(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := "echo: from a prompt"; got != want {
		t.Errorf("prompt output = %q, want %q", got, want)
	}

	if c := LookupClient(g, "fx"); c == nil || c.Name() != "fx" {
		t.Errorf("LookupClient(fx) = %v", c)
	}
	if c := LookupClient(g, "nope"); c != nil {
		t.Errorf("LookupClient(nope) = %v, want nil", c)
	}
}

func TestPluginConnectAndShutdown(t *testing.T) {
	ctx := context.Background()
	g, m := initWithPlugin(t, nil)
	tr, _ := serving(t, newFixtureServer())
	c, err := m.Connect(ctx, "late", tr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.ListActions(ctx); err != nil {
		t.Fatal(err)
	}
	if genkit.LookupTool(g, "mcp/late_echo") == nil {
		t.Error("tool of a server connected after Init did not resolve")
	}
	if _, err := m.Connect(ctx, "late", tr); err == nil {
		t.Error("connecting a second server named late succeeded")
	}

	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Tools(ctx); !errors.Is(err, ErrClosed) {
		t.Errorf("Tools after Genkit closed = %v, want ErrClosed", err)
	}
}

func TestPluginInitFails(t *testing.T) {
	tr, sessions := serving(t, newFixtureServer())
	down := transportFunc(func(context.Context) (sdk.Connection, error) { return nil, errors.New("refused") })
	_, err := genkit.Init(context.Background(), genkit.WithPlugins(&MCP{Servers: map[string]ServerConfig{
		"up":   {Transport: tr},
		"down": {Transport: down},
	}}))
	if err == nil || !strings.Contains(err.Error(), `server "down"`) {
		t.Fatalf("Init error = %v, want the down server's", err)
	}
	// The server that did connect was disconnected again.
	ss := sessions()
	if len(ss) != 1 {
		t.Fatalf("up saw %d sessions, want 1", len(ss))
	}
	closed := make(chan struct{})
	go func() {
		ss[0].Wait()
		close(closed)
	}()
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Error("the session of the server that connected was left open")
	}
}

func TestPluginToolNameCollision(t *testing.T) {
	a, _ := serving(t, newFixtureServer())
	b, _ := serving(t, newFixtureServer())
	_, err := genkit.Init(context.Background(), genkit.WithPlugins(&MCP{Servers: map[string]ServerConfig{
		"a": {Transport: a, Options: []ClientOption{WithToolPrefix("")}},
		"b": {Transport: b, Options: []ClientOption{WithToolPrefix("")}},
	}}))
	if err == nil || !strings.Contains(err.Error(), "set a tool prefix") {
		t.Errorf("Init error = %v, want a name collision", err)
	}
}

func TestPluginToolInGenerateByName(t *testing.T) {
	ctx := context.Background()
	tr, _ := serving(t, newFixtureServer())
	g, _ := initWithPlugin(t, map[string]ServerConfig{"fx": {Transport: tr}})
	scriptedModel(t, g, "fx_echo", map[string]any{"text": "by name"})
	got, err := genkit.GenerateText(ctx, g, ai.WithModelName("test/scripted"), ai.WithPrompt("go"), ai.WithTools(ai.ToolName("mcp/fx_echo")))
	if err != nil {
		t.Fatal(err)
	}
	if want := "echo: by name"; got != want {
		t.Errorf("GenerateText() = %q, want %q", got, want)
	}
}
