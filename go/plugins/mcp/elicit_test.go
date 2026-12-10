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
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/tool"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestElicitationInterrupts(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	scriptedModel(t, g, "fx_ask", map[string]any{})
	c := connect(t, WithElicitationInterrupts())

	resp, err := genkit.Generate(ctx, g, genkit.WithModelName("test/scripted"), genkit.WithPrompt("greet me"), genkit.WithTools(c))
	if err != nil {
		t.Fatal(err)
	}
	if resp.FinishReason != genkit.FinishReasonInterrupted {
		t.Fatalf("finish reason = %q, want interrupted", resp.FinishReason)
	}
	interrupts := resp.Interrupts()
	if len(interrupts) != 1 {
		t.Fatalf("got %d interrupts, want 1", len(interrupts))
	}
	el, ok := ElicitationFrom(interrupts[0])
	if !ok {
		t.Fatalf("ElicitationFrom(%v) = false, want the elicitation", interrupts[0])
	}
	if el.Server != "fx" || el.Tool != "ask" || el.Requests["name"] == nil || el.Requests["name"].Message != "What is your name?" {
		t.Errorf("elicitation = %+v, want the server's request for a name", el)
	}

	// The history survives a trip through JSON, as it does when the answer
	// comes from another process.
	b, err := json.Marshal(resp.History())
	if err != nil {
		t.Fatal(err)
	}
	var history []*genkit.Message
	if err := json.Unmarshal(b, &history); err != nil {
		t.Fatal(err)
	}
	last := history[len(history)-1]
	var part *genkit.Part
	for _, p := range last.Content {
		if p.ToolRequest.IsInterrupt() {
			part = p
		}
	}
	el, ok = ElicitationFrom(part)
	if !ok {
		t.Fatal("ElicitationFrom of the decoded interrupt = false")
	}

	got, err := genkit.GenerateText(ctx, g,
		genkit.WithModelName("test/scripted"),
		genkit.WithMessages(history...),
		genkit.WithTools(c),
		genkit.WithResume(el.Accept(map[string]any{"name": "Ada"})),
	)
	if err != nil {
		t.Fatal(err)
	}
	if want := "hello, Ada"; got != want {
		t.Errorf("resumed GenerateText() = %q, want %q", got, want)
	}
}

// TestElicitationInterruptsOverHTTP checks interrupts against a stateless
// Streamable HTTP server, where each retry of the call is a new request.
func TestElicitationInterruptsOverHTTP(t *testing.T) {
	ctx := context.Background()
	hs := httptest.NewServer(sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return newFixtureServer() },
		&sdk.StreamableHTTPOptions{Stateless: true}))
	defer hs.Close()
	c, err := Connect(ctx, "fx", HTTP(hs.URL), WithElicitationInterrupts())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	_, err = clientTool(t, c, "ask").RunRaw(ctx, map[string]any{})
	if ok, data := tool.IsInterruptError(err); !ok || data["mcpElicitation"] == nil {
		t.Fatalf("RunRaw error = %v, want an elicitation interrupt", err)
	}
}

func TestElicitationFromOtherInterrupt(t *testing.T) {
	p := genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "x"})
	if _, ok := ElicitationFrom(p); ok {
		t.Error("ElicitationFrom of a plain tool request = true")
	}
	if _, ok := ElicitationFrom(nil); ok {
		t.Error("ElicitationFrom(nil) = true")
	}
}

func TestElicitationHandler(t *testing.T) {
	ctx := context.Background()
	var asked string
	c := connect(t, WithElicitation(func(ctx context.Context, req *ElicitParams) (*ElicitResult, error) {
		asked = req.Message
		return &ElicitResult{Action: "accept", Content: map[string]any{"name": "Grace"}}, nil
	}))
	out, err := runText(ctx, clientTool(t, c, "ask"), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if out != "hello, Grace" || asked != "What is your name?" {
		t.Errorf("RunRaw() = %v after asking %q, want the handler's answer to the server's question", out, asked)
	}
}

func TestElicitationDeclinedWithoutHandler(t *testing.T) {
	c := connect(t)
	out, err := clientTool(t, c, "ask").RunRaw(context.Background(), map[string]any{})
	if err == nil {
		t.Fatalf("RunRaw() = %v, want an error: the client cannot answer", out)
	}
}

func TestElicitationRequestHelper(t *testing.T) {
	el := &Elicitation{Requests: map[string]*ElicitParams{"only": {Message: "hi"}}}
	k, req, ok := el.Request()
	if !ok || k != "only" || req.Message != "hi" {
		t.Errorf("Request() = (%q, %v, %v), want single request", k, req, ok)
	}
	el.Requests["second"] = &ElicitParams{Message: "two"}
	if _, _, ok := el.Request(); ok {
		t.Error("Request() on multiple requests = true, want false")
	}
}

func TestURLElicitationInterrupts(t *testing.T) {
	ctx := context.Background()
	var authorized atomic.Bool
	srv := sdk.NewServer(&sdk.Implementation{Name: "oauth", Version: "v1"}, nil)
	srv.AddTool(&sdk.Tool{Name: "pay", Description: "Pays.", InputSchema: map[string]any{"type": "object"}},
		func(ctx context.Context, req *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			if !authorized.Load() {
				return nil, sdk.URLElicitationRequiredError([]*sdk.ElicitParams{{
					Mode:          "url",
					Message:       "Authorize payment at example.com",
					URL:           "https://example.com/authorize?id=1",
					ElicitationID: "pay-1",
				}})
			}
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "paid"}}}, nil
		})
	tr, sessions := serving(t, srv)
	c, err := Connect(ctx, "shop", tr, WithElicitationInterrupts(), WithURLElicitation())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	caps := sessions()[0].InitializeParams().Capabilities
	if caps == nil || caps.Elicitation == nil || caps.Elicitation.URL == nil {
		t.Fatalf("client did not advertise URL elicitation capability: %+v", caps)
	}

	g := genkit.MustInit(ctx)
	scriptedModel(t, g, "shop_pay", map[string]any{})

	resp, err := genkit.Generate(ctx, g, genkit.WithModelName("test/scripted"), genkit.WithPrompt("pay"), genkit.WithTools(c))
	if err != nil {
		t.Fatal(err)
	}
	if resp.FinishReason != genkit.FinishReasonInterrupted {
		t.Fatalf("finish reason = %q, want interrupted", resp.FinishReason)
	}
	el, ok := ElicitationFrom(resp.Interrupts()[0])
	if !ok {
		t.Fatal("ElicitationFrom = false")
	}
	k, req, ok := el.Request()
	if !ok || k != "pay-1" || req.Mode != "url" || req.URL != "https://example.com/authorize?id=1" {
		t.Fatalf("URL elicitation = (%q, %+v, %v)", k, req, ok)
	}

	// Decline sends a tool failure back to the model.
	declined, err := genkit.GenerateText(ctx, g,
		genkit.WithModelName("test/scripted"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(c),
		genkit.WithResume(el.Decline()),
	)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(declined, "declined") {
		t.Errorf("declined reply = %q, want declined message", declined)
	}

	// Accept after completing out-of-band auth retries the tool call cleanly.
	authorized.Store(true)
	got, err := genkit.GenerateText(ctx, g,
		genkit.WithModelName("test/scripted"),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(c),
		genkit.WithResume(el.Accept(nil)),
	)
	if err != nil {
		t.Fatal(err)
	}
	if got != "paid" {
		t.Errorf("accepted reply = %q, want paid", got)
	}
}
