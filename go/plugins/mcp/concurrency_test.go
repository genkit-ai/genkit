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

package mcp_test

import (
	"context"
	"fmt"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
)

func TestMCP_ConcurrentClientServerRoundTrip(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	type echoInput struct {
		Text string `json:"text"`
	}
	type greetInput struct {
		Name string `json:"name"`
	}

	serverApp := genkit.MustInit(ctx)
	t.Cleanup(func() { _ = serverApp.Close() })

	echoTool := genkit.DefineTool(serverApp, "echo", "Echoes input text.",
		func(ctx context.Context, in echoInput) (string, error) {
			return "echo:" + in.Text, nil
		})
	greetPrompt := genkit.DefinePrompt[greetInput](serverApp, "greet",
		genkit.WithPrompt("Hello {{name}}!"))
	pageRes := genkit.DefineResourceTemplate(serverApp, "page", "app://pages/{id}",
		func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{
				Content: []*genkit.Part{genkit.NewTextPart("page:" + in.Variables["id"])},
			}, nil
		})

	srv, err := mcp.NewServer(serverApp, "app",
		mcp.ExposeTools(echoTool),
		mcp.ExposePrompts(greetPrompt),
		mcp.ExposeResources(pageRes),
	)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	httpSrv := httptest.NewServer(srv.Handler(nil))
	t.Cleanup(httpSrv.Close)

	plugin := &mcp.MCP{
		Servers: map[string]mcp.ServerConfig{
			"app": {Transport: mcp.HTTP(httpSrv.URL, mcp.WithHTTPClient(httpSrv.Client()))},
		},
	}
	clientApp := genkit.MustInit(ctx, genkit.WithPlugins(plugin))
	t.Cleanup(func() { _ = clientApp.Close() })

	client := mcp.LookupClient(clientApp, "app")
	if client == nil {
		t.Fatal("LookupClient(app) = nil")
	}

	const workers = 16
	start := make(chan struct{})
	errCh := make(chan error, workers*4)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			tag := fmt.Sprintf("w-%d", id)

			// Tool resolution and execution through the Genkit registry.
			tool := genkit.LookupTool(clientApp, "mcp/app_echo")
			if tool == nil {
				errCh <- fmt.Errorf("worker %d: LookupTool returned nil", id)
				return
			}
			resp, err := tool.RunRawMultipart(ctx, map[string]any{"text": tag})
			if err != nil {
				errCh <- fmt.Errorf("worker %d: tool.RunRawMultipart: %w", id, err)
				return
			}
			var sb strings.Builder
			for _, p := range resp.Content {
				if p.IsText() {
					sb.WriteString(p.Text)
				}
			}
			if got, want := sb.String(), "echo:"+tag; got != want {
				errCh <- fmt.Errorf("worker %d: tool output = %q, want %q", id, got, want)
				return
			}

			// Prompt rendering over the shared MCP client session.
			msgs, err := client.GetPrompt(ctx, "greet", map[string]string{"name": tag})
			if err != nil {
				errCh <- fmt.Errorf("worker %d: GetPrompt: %w", id, err)
				return
			}
			if len(msgs) != 1 || msgs[0].Text() != "Hello "+tag+"!" {
				errCh <- fmt.Errorf("worker %d: prompt = %v, want Hello %s!", id, msgs, tag)
				return
			}

			// Templated resource read over the shared MCP client session.
			parts, err := client.ReadResource(ctx, "app://pages/"+tag)
			if err != nil {
				errCh <- fmt.Errorf("worker %d: ReadResource: %w", id, err)
				return
			}
			if len(parts) != 1 || parts[0].Text != "page:"+tag {
				errCh <- fmt.Errorf("worker %d: resource = %v, want page:%s", id, parts, tag)
				return
			}

			// Concurrent action listing + tool cache invalidation.
			if id%4 == 0 {
				client.InvalidateTools()
			}
			if _, err := plugin.ListActions(ctx); err != nil {
				errCh <- fmt.Errorf("worker %d: ListActions: %w", id, err)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
}

func TestMCP_ConcurrentConnectAndDisconnect(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	serverApp := genkit.MustInit(ctx)
	t.Cleanup(func() { _ = serverApp.Close() })
	pingTool := genkit.DefineTool(serverApp, "ping", "Pings.",
		func(ctx context.Context, in string) (string, error) {
			return "pong:" + in, nil
		})
	srv, err := mcp.NewServer(serverApp, "dyn", mcp.ExposeTools(pingTool))
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	httpSrv := httptest.NewServer(srv.Handler(nil))
	t.Cleanup(httpSrv.Close)

	plugin := &mcp.MCP{}
	clientApp := genkit.MustInit(ctx, genkit.WithPlugins(plugin))
	t.Cleanup(func() { _ = clientApp.Close() })

	const workers = 8
	start := make(chan struct{})
	errCh := make(chan error, workers*2)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			name := fmt.Sprintf("srv%d", id)
			c, err := plugin.Connect(ctx, name, mcp.HTTP(httpSrv.URL, mcp.WithHTTPClient(httpSrv.Client())))
			if err != nil {
				errCh <- fmt.Errorf("worker %d: Connect: %w", id, err)
				return
			}
			tools, err := c.Tools(ctx)
			if err != nil {
				errCh <- fmt.Errorf("worker %d: Tools: %w", id, err)
				return
			}
			if len(tools) != 1 {
				errCh <- fmt.Errorf("worker %d: len(Tools) = %d, want 1", id, len(tools))
				return
			}
			if _, err := plugin.ListActions(ctx); err != nil {
				errCh <- fmt.Errorf("worker %d: ListActions: %w", id, err)
				return
			}
			if err := plugin.Disconnect(name); err != nil {
				errCh <- fmt.Errorf("worker %d: Disconnect: %w", id, err)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
}
