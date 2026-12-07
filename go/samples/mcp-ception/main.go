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

// This sample is a Genkit app on both ends of MCP: it serves a restaurant's
// tools over Streamable HTTP, and an agent in the same program books a table
// through them, as one on another machine would.
//
// The booking tool asks the user to confirm before it books, with an MCP
// elicitation. The agent's client handles elicitations with
// mcp.WithElicitationInterrupts, so the request does not block the agent: the
// generation stops with an interrupt, the program asks the user, and the
// generation resumes with the answer. Nothing waits meanwhile, so the answer
// could come from a web page, hours later, in another process: the interrupt
// carries all the server needs to finish the call.
//
// The booking tool is written against the official MCP SDK and added through
// Server.SDK, for what Genkit tools cannot do yet: ask for input mid-call.
// The menu is a Genkit flow.
//
// To run it:
//
//	export GEMINI_API_KEY=<your key>
//	go run .
//
// It asks for confirmation on the terminal; pass -yes to accept without
// asking.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"strings"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

type Booking struct {
	Name   string `json:"name" jsonschema_description:"The name to book under."`
	People int    `json:"people" jsonschema_description:"How many people."`
	Time   string `json:"time" jsonschema_description:"When, such as 19:30."`
}

func main() {
	yes := flag.Bool("yes", false, "accept the booking without asking")
	flag.Parse()
	ctx := context.Background()

	g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}))
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	url := serveRestaurant(g)

	restaurant, err := mcp.Connect(ctx, "restaurant", mcp.HTTP(url), mcp.WithElicitationInterrupts())
	if err != nil {
		log.Fatal(err)
	}
	defer restaurant.Close()

	opts := []ai.GenerateOption{
		ai.WithModelName("googleai/gemini-flash-latest"),
		ai.WithSystem("You book restaurants for people. Check the menu, then book: the booking tool asks the user to confirm, so do not ask them yourself."),
		ai.WithTools(restaurant),
	}
	resp, err := genkit.Generate(ctx, g, append(opts,
		ai.WithPrompt("Book a table for Ada, 4 people at 19:30, if they have something vegetarian."))...)
	if err != nil {
		log.Fatal(err)
	}

	// Each interrupt is a request for input; answer them all and resume.
	for resp.FinishReason == ai.FinishReasonInterrupted {
		var restarts []*ai.Part
		for _, p := range resp.Interrupts() {
			el, ok := mcp.ElicitationFrom(p)
			if !ok {
				log.Fatalf("unexpected interrupt: %v", p)
			}
			for _, req := range el.Requests {
				fmt.Printf("%s asks: %s\n", el.Server, req.Message)
			}
			if *yes || confirm() {
				restarts = append(restarts, el.Accept(map[string]any{"confirm": true}))
			} else {
				restarts = append(restarts, el.Decline())
			}
		}
		resp, err = genkit.Generate(ctx, g, append(opts,
			ai.WithMessages(resp.History()...),
			ai.WithResume(restarts...))...)
		if err != nil {
			log.Fatal(err)
		}
	}
	fmt.Println(resp.Text())
}

// serveRestaurant serves the restaurant's MCP server on a local port and
// returns its URL.
func serveRestaurant(g *genkit.Genkit) string {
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
				// Ask in the reply, and get the answer in a retry of the call.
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
				return textResult("The user did not confirm; nothing was booked."), nil, nil
			}
			return textResult(fmt.Sprintf("Booked: %d people under %s at %s.", b.People, b.Name, b.Time)), nil, nil
		})

	l, err := net.Listen("tcp", "localhost:0")
	if err != nil {
		log.Fatal(err)
	}
	// Stateless, as MCP spec 2026-07-28 servers are: each request stands
	// alone, and input requests travel in replies.
	go http.Serve(l, srv.Handler(&mcp.HTTPHandlerOptions{Stateless: true}))
	return "http://" + l.Addr().String()
}

func textResult(s string) *sdk.CallToolResult {
	return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: s}}}
}

func confirm() bool {
	fmt.Print("Confirm? [y/N] ")
	line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(line)), "y")
}
