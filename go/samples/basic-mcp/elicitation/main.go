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

// This sample demonstrates MCP elicitation as Genkit tool interrupts.
//
// An embedded MCP server serves a restaurant over stateless Streamable HTTP,
// and a standalone mcp.Connect client connects to it with
// mcp.WithElicitationInterrupts. When the model calls the server's book tool,
// the server asks the user to confirm in the tool reply (MCP spec 2026-07-28):
//
//   - The generation stops with ai.FinishReasonInterrupted instead of blocking
//     the tool call.
//   - The flow claims the interrupt with mcp.ElicitationFrom, reads the prompt
//     with el.Request, and builds a restart part with el.Accept or el.Decline.
//   - Resuming carries the server's opaque state back, so a real app can ask
//     the user in a web UI and resume later in another process.
//
// The approve field stands in for the user, as in basic-tool-interrupts.
//
// Run it (the Google AI plugin reads GEMINI_API_KEY):
//
//	go run .
//
// Or with the Dev UI, to inspect both turns in a trace at
// http://localhost:4000/traces:
//
//	curl -sL cli.genkit.dev | bash    # install the Genkit CLI, once
//	genkit start -- go run .
//
// Or over HTTP. Decline the confirmation:
//
//	curl -X POST http://localhost:8080/bookTableFlow \
//	  -H "Content-Type: application/json" \
//	  -d '{"data": {"request": "Book a table for Ada, 4 people at 19:30, if they have something vegetarian.", "approve": false}}'
//
// Or approve it:
//
//	curl -X POST http://localhost:8080/bookTableFlow \
//	  -H "Content-Type: application/json" \
//	  -d '{"data": {"request": "Book a table for Ada, 4 people at 19:30, if they have something vegetarian.", "approve": true}}'
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/core/logger"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

type (
	Booking struct {
		Name   string `json:"name" jsonschema_description:"The name to book under"`
		People int    `json:"people" jsonschema_description:"How many people"`
		Time   string `json:"time" jsonschema_description:"Booking time, such as 19:30"`
	}

	BookRequest struct {
		Request string `json:"request" jsonschema:"default=Book a table for Ada, 4 people at 19:30, if they have something vegetarian." jsonschema_description:"What to check and book"`
		Approve bool   `json:"approve,omitempty" jsonschema:"default=true" jsonschema_description:"Whether to confirm when the server asks"`
	}

	BookResponse struct {
		Reply    string `json:"reply"`
		Prompted string `json:"prompted,omitempty"`
		Approved bool   `json:"approved"`
	}
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	// The Google AI plugin reads GEMINI_API_KEY or GOOGLE_API_KEY.
	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}),
		genkit.WithDefaultModel("googleai/gemini-flash-latest"),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	mcpURL, closeServer := serveRestaurant(g)
	defer closeServer()

	// A standalone client for one remote HTTP server, turning MCP elicitations
	// into durable Genkit tool interrupts.
	restaurant, err := mcp.Connect(ctx, "restaurant",
		mcp.HTTP(mcpURL),
		mcp.WithElicitationInterrupts(),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer restaurant.Close()

	genkit.DefineFlow(g, "bookTableFlow", func(ctx context.Context, in BookRequest) (*BookResponse, error) {
		opts := []ai.GenerateOption{
			ai.WithSystem("You book restaurants for people. Check the menu, then book: the booking tool asks the user to confirm, so do not ask them yourself."),
			ai.WithTools(restaurant),
		}

		resp, err := genkit.Generate(ctx, g, append(opts, ai.WithPrompt(in.Request))...)
		if err != nil {
			return nil, fmt.Errorf("could not start booking: %w", err)
		}

		var prompted string
		for resp.FinishReason == ai.FinishReasonInterrupted {
			var restarts []*ai.Part
			for _, part := range resp.Interrupts() {
				el, ok := mcp.ElicitationFrom(part)
				if !ok {
					return nil, status.Errorf(status.ErrInternal, "unexpected interrupt: %s", part.ToolRequest.Name)
				}
				if _, req, ok := el.Request(); ok {
					prompted = req.Message
					logger.Info(ctx, "mcp server requested confirmation",
						"server", el.Server, "tool", el.Tool, "message", req.Message, "approve", in.Approve)
				}
				if in.Approve {
					restarts = append(restarts, el.Accept(map[string]any{"confirm": true}))
				} else {
					restarts = append(restarts, el.Decline())
				}
			}

			resp, err = genkit.Generate(ctx, g, append(opts,
				ai.WithMessages(resp.History()...),
				ai.WithResume(restarts...),
			)...)
			if err != nil {
				return nil, fmt.Errorf("could not resume booking: %w", err)
			}
		}

		return &BookResponse{
			Reply:    resp.Text(),
			Prompted: prompted,
			Approved: in.Approve,
		}, nil
	})

	mux := http.NewServeMux()
	for _, a := range genkit.ListFlows(g) {
		mux.Handle("POST /"+a.Name(), genkithttp.NewHandler(a))
	}
	hs := &http.Server{Addr: "127.0.0.1:8080", Handler: mux}
	go func() {
		<-ctx.Done()
		_ = hs.Shutdown(context.Background())
	}()
	if err := hs.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
}

// serveRestaurant runs an MCP server on a local port and returns its URL and a
// shutdown function. The menu is a Genkit flow; book uses Server.SDK directly
// so it can send an MCP elicitation mid-call.
func serveRestaurant(g *genkit.Genkit) (string, func()) {
	menu := genkit.DefineFlow(g, "menu", func(ctx context.Context, _ struct{}) ([]string, error) {
		return []string{"mushroom risotto (vegetarian)", "grilled salmon", "lentil soup (vegan)"}, nil
	})

	srv, err := mcp.NewServer(g, "restaurant", mcp.ExposeFlows(menu))
	if err != nil {
		log.Fatal(err)
	}
	sdk.AddTool(srv.SDK(), &sdk.Tool{Name: "book", Description: "Books a table. The user confirms first."},
		func(ctx context.Context, req *sdk.CallToolRequest, b Booking) (*sdk.CallToolResult, any, error) {
			answer, ok := req.Params.InputResponses["confirm"].(*sdk.ElicitResult)
			if !ok {
				return &sdk.CallToolResult{InputRequests: sdk.InputRequestMap{"confirm": &sdk.ElicitParams{
					Message: fmt.Sprintf("Book a table for %d under %s at %s?", b.People, b.Name, b.Time),
					RequestedSchema: map[string]any{
						"type":       "object",
						"properties": map[string]any{"confirm": map[string]any{"type": "boolean"}},
						"required":   []string{"confirm"},
					},
				}}}, nil, nil
			}
			if answer.Action != "accept" || answer.Content["confirm"] != true {
				return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{
					Text: "The user did not confirm; nothing was booked.",
				}}}, nil, nil
			}
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{
				Text: fmt.Sprintf("Booked: %d people under %s at %s.", b.People, b.Name, b.Time),
			}}}, nil, nil
		})

	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		log.Fatal(err)
	}
	hs := &http.Server{Handler: srv.Handler(nil)}
	go func() {
		_ = hs.Serve(l)
	}()
	return "http://" + l.Addr().String(), func() { _ = hs.Close() }
}
