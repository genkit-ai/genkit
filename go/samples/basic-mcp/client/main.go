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

// This sample consumes tools, resources, and prompts from an MCP server using
// the mcp.MCP plugin. It starts the sibling basic-mcp/server sample over stdio,
// so no external tools or extra terminals are needed.
//
// Two flows show the main ways a Genkit app uses an MCP server:
//
//   - askLibraryFlow passes the mcp.MCP plugin directly to genkit.WithTools and
//     genkit.WithResources. The plugin implements both genkit.Toolset and
//     genkit.ResourceSet, so the model gets the server's tools and Genkit resolves
//     resource parts (library://hours and library://books/{id}) from the server
//     before calling the model.
//   - recommendFlow uses mcp.LookupClient to render a server-hosted prompt via
//     PromptMessages, and narrows the model to one registered tool with
//     genkit.ToolName("mcp/library_searchBooks"). The plugin registers every server
//     tool under "mcp/", so .prompt files, genkit.ToolName, and the Dev UI can name
//     them, while the model sees each tool without the "mcp/" prefix.
//
// Run it (the Google AI plugin reads GEMINI_API_KEY):
//
//	go run .
//
// Or with the Dev UI, where the MCP tools appear alongside the flows and every
// run is traced at http://localhost:4000/traces:
//
//	curl -sL cli.genkit.dev | bash    # install the Genkit CLI, once
//	genkit start -- go run .
//
// Or over HTTP:
//
//	curl -X POST http://localhost:8080/askLibraryFlow \
//	  -H "Content-Type: application/json" \
//	  -d '{"data": {"question": "What Go books are in stock, and when are you open?", "bookId": "gopl"}}'
//
//	curl -X POST http://localhost:8080/recommendFlow \
//	  -H "Content-Type: application/json" \
//	  -d '{"data": {"topic": "concurrency", "level": "intermediate"}}'
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

type (
	AskRequest struct {
		Question string `json:"question" jsonschema:"default=What Go books are in stock, and when are you open?" jsonschema_description:"Question for the librarian"`
		BookID   string `json:"bookId,omitempty" jsonschema:"default=gopl" jsonschema_description:"Optional book ID to attach as an MCP resource"`
	}

	RecommendRequest struct {
		Topic string `json:"topic" jsonschema:"default=concurrency" jsonschema_description:"Topic to recommend books for"`
		Level string `json:"level,omitempty" jsonschema:"default=intermediate" jsonschema_description:"Optional reader experience level"`
	}
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	// Start the sibling MCP server sample over stdio. GENKIT_ENV=prod keeps the
	// child server out of the Dev UI so only this app registers with it.
	mcpPlugin := &mcp.MCP{
		Servers: map[string]mcp.ServerConfig{
			"library": {
				Transport: mcp.Stdio("go", "run", "github.com/genkit-ai/genkit-go/samples/basic-mcp/server").
					WithEnv("GENKIT_ENV", "prod"),
				Options: []mcp.ClientOption{mcp.WithTrustedHints()},
			},
		},
	}

	// The Google AI plugin reads GEMINI_API_KEY or GOOGLE_API_KEY.
	// Closing g stops the MCP server processes started by mcpPlugin.
	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}, mcpPlugin),
		genkit.WithDefaultModel("googleai/gemini-flash-latest"),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	// askLibraryFlow gives the model every tool and resource on mcpPlugin.
	// Resource parts are expanded against the MCP server before generation.
	genkit.DefineFlow(g, "askLibraryFlow", func(ctx context.Context, in AskRequest) (string, error) {
		parts := []*genkit.Part{
			genkit.NewTextPart(in.Question),
			genkit.NewTextPart("\nLibrary hours:\n"),
			genkit.NewResourcePart("library://hours"),
		}
		if in.BookID != "" {
			parts = append(parts,
				genkit.NewTextPart("\nFeatured book:\n"),
				genkit.NewResourcePart("library://books/"+in.BookID),
			)
		}
		return genkit.GenerateText(ctx, g,
			genkit.WithSystem("You are a helpful librarian. Use the library tools and attached resources to answer concisely."),
			genkit.WithPromptParts(parts...),
			genkit.WithTools(mcpPlugin),
			genkit.WithResources(mcpPlugin),
		)
	})

	// recommendFlow renders a prompt hosted on the MCP server and gives the
	// model only the read-only search tool by its registered name.
	library := mcp.LookupClient(g, "library")
	recommendPrompt := genkit.DefinePrompt[map[string]any](g, "recommend",
		genkit.WithMessagesFn(library.PromptMessages("recommendReading")),
		genkit.WithTools(genkit.ToolName("mcp/library_searchBooks")),
	)

	genkit.DefineFlow(g, "recommendFlow", func(ctx context.Context, in RecommendRequest) (string, error) {
		args := map[string]any{"topic": in.Topic}
		if in.Level != "" {
			args["level"] = in.Level
		}
		text, _, err := recommendPrompt.Execute(ctx, args)
		if err != nil {
			return "", fmt.Errorf("could not generate recommendation: %w", err)
		}
		return text, nil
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
