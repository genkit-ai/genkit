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

// This sample serves a Genkit app to MCP clients, such as Claude, an IDE, or
// the sibling basic-mcp/client sample. mcp.NewServer exposes only what its
// options name, so internal tools never leak to clients:
//
//   - tools (searchBooks, reserveBook) become MCP tools, with schemas inferred
//     from their Go types. Tool hints reach clients as MCP annotations, and
//     tool.Fail errors reach the client's model as actionable tool errors.
//   - a flow (catalogSummary) becomes an MCP tool too.
//   - a prompt (recommendReading) becomes an MCP prompt whose arguments come
//     from its input struct.
//   - resources become MCP resources (library://hours) and resource templates
//     (library://books/{id}).
//
// No model or API key is needed: the MCP client brings its own model.
//
// Serve over standard input and output, as a process a client starts:
//
//	go run .
//
// Try it interactively with the MCP Inspector:
//
//	npx @modelcontextprotocol/inspector go run .
//
// Or serve over stateless Streamable HTTP, for clients connecting to a URL:
//
//	go run . -http 127.0.0.1:8081
//
// and point the client at http://127.0.0.1:8081/mcp.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"

	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/tool"
)

type (
	Book struct {
		ID        string `json:"id"`
		Title     string `json:"title"`
		Author    string `json:"author"`
		Topic     string `json:"topic"`
		Available int    `json:"available"`
		Synopsis  string `json:"synopsis"`
	}

	SearchInput struct {
		Query string `json:"query,omitempty" jsonschema_description:"Keyword matching title, author, or topic. Leave empty to list all books."`
	}

	SearchOutput struct {
		Books []Book `json:"books"`
	}

	ReserveInput struct {
		ID string `json:"id" jsonschema_description:"The book ID to reserve, such as gopl."`
	}

	ReserveOutput struct {
		ID        string `json:"id"`
		Title     string `json:"title"`
		Remaining int    `json:"remaining"`
	}

	CatalogSummary struct {
		Titles    int `json:"titles"`
		Available int `json:"available"`
	}

	RecommendInput struct {
		Topic string `json:"topic" jsonschema_description:"The subject the reader wants to learn about."`
		Level string `json:"level,omitempty" jsonschema_description:"Optional reader experience level, such as beginner or intermediate."`
	}
)

var (
	catalogMu sync.Mutex
	catalog   = []Book{
		{
			ID:        "gopl",
			Title:     "The Go Programming Language",
			Author:    "Alan Donovan and Brian Kernighan",
			Topic:     "go",
			Available: 3,
			Synopsis:  "A thorough introduction to Go, covering types, interfaces, goroutines, channels, and testing with idiomatic examples.",
		},
		{
			ID:        "concurrency-in-go",
			Title:     "Concurrency in Go",
			Author:    "Katherine Cox-Buday",
			Topic:     "concurrency",
			Available: 1,
			Synopsis:  "Practical concurrency patterns in Go, including pipelines, cancellation, fan-out/fan-in, and avoiding leaks.",
		},
		{
			ID:        "ddia",
			Title:     "Designing Data-Intensive Applications",
			Author:    "Martin Kleppmann",
			Topic:     "distributed systems",
			Available: 0,
			Synopsis:  "Storage engines, replication, partitioning, transactions, and stream processing for reliable distributed systems.",
		},
	}
)

func main() {
	addr := flag.String("http", "", "serve over Streamable HTTP at this address, such as 127.0.0.1:8081, instead of stdio")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	g, err := genkit.Init(ctx)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	// Read-only hints travel to clients as MCP tool annotations. Clients that
	// trust this server can auto-approve or filter read-only tools.
	searchBooks := genkit.DefineTool(g, "searchBooks", "Searches the library catalog by title, author, or topic.",
		func(ctx context.Context, in SearchInput) (SearchOutput, error) {
			catalogMu.Lock()
			defer catalogMu.Unlock()

			q := strings.ToLower(strings.TrimSpace(in.Query))
			var matches []Book
			for _, b := range catalog {
				if q == "" ||
					strings.Contains(strings.ToLower(b.Title), q) ||
					strings.Contains(strings.ToLower(b.Author), q) ||
					strings.Contains(strings.ToLower(b.Topic), q) {
					matches = append(matches, b)
				}
			}
			return SearchOutput{Books: matches}, nil
		},
		genkit.WithMetadata(map[string]any{
			genkit.ToolHintsMetadataKey: genkit.ToolHints{ReadOnly: true, Idempotent: true},
		}),
	)

	// reserveBook mutates state, so it does not claim ReadOnly. Recoverable
	// errors use tool.Fail so the client's model sees the reason and can react.
	reserveBook := genkit.DefineTool(g, "reserveBook", "Reserves one copy of a book by ID.",
		func(ctx context.Context, in ReserveInput) (ReserveOutput, error) {
			catalogMu.Lock()
			defer catalogMu.Unlock()

			for i := range catalog {
				if catalog[i].ID != in.ID {
					continue
				}
				if catalog[i].Available == 0 {
					return ReserveOutput{}, tool.Fail(ctx, fmt.Errorf("no copies of %q are available", catalog[i].Title))
				}
				catalog[i].Available--
				return ReserveOutput{
					ID:        catalog[i].ID,
					Title:     catalog[i].Title,
					Remaining: catalog[i].Available,
				}, nil
			}
			return ReserveOutput{}, tool.Fail(ctx, fmt.Errorf("no book with id %q", in.ID))
		},
	)

	// Any Genkit flow can be exposed as an MCP tool with mcp.ExposeFlows.
	catalogSummary := genkit.DefineFlow(g, "catalogSummary", func(ctx context.Context, _ struct{}) (CatalogSummary, error) {
		catalogMu.Lock()
		defer catalogMu.Unlock()

		var total int
		for _, b := range catalog {
			total += b.Available
		}
		return CatalogSummary{Titles: len(catalog), Available: total}, nil
	})

	// Prompts exposed over MCP let clients reuse server-authored templates.
	recommendReading := genkit.DefinePrompt[RecommendInput](g, "recommendReading",
		genkit.WithDescription("Recommends books from the library catalog for a topic."),
		genkit.WithPrompt("Recommend books from the library catalog about {{topic}}{{#if level}} for a {{level}} reader{{/if}}. "+
			"Search the catalog first and mention which titles are currently available."),
	)

	hours := genkit.DefineResource(g, "hours", "library://hours",
		func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{
				Content: []*genkit.Part{genkit.NewTextPart("Open Monday to Saturday, 09:00 to 18:00. Closed Sunday.")},
			}, nil
		},
		genkit.WithDescription("Library opening hours."),
	)

	book := genkit.DefineResourceTemplate(g, "book", "library://books/{id}",
		func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			catalogMu.Lock()
			defer catalogMu.Unlock()

			id := in.Variables["id"]
			for _, b := range catalog {
				if b.ID == id {
					text := fmt.Sprintf("%s by %s (%s, %d available)\n%s",
						b.Title, b.Author, b.Topic, b.Available, b.Synopsis)
					return &genkit.ResourceOutput{Content: []*genkit.Part{genkit.NewTextPart(text)}}, nil
				}
			}
			return nil, fmt.Errorf("no book with id %q", id)
		},
		genkit.WithDescription("Full details and synopsis for a book by ID."),
	)

	srv, err := mcp.NewServer(g, "library",
		mcp.ExposeTools(searchBooks, reserveBook),
		mcp.ExposeFlows(catalogSummary),
		mcp.ExposePrompts(recommendReading),
		mcp.ExposeResources(hours, book),
		mcp.WithInstructions("Use these tools to search the library catalog, check availability, and reserve books."),
	)
	if err != nil {
		log.Fatal(err)
	}

	if *addr == "" {
		if err := srv.ServeStdio(ctx); err != nil && ctx.Err() == nil {
			log.Fatal(err)
		}
		return
	}

	mux := http.NewServeMux()
	mux.Handle("/mcp", srv.Handler(nil))
	hs := &http.Server{Addr: *addr, Handler: mux}
	go func() {
		<-ctx.Done()
		_ = hs.Shutdown(context.Background())
	}()
	log.Printf("serving MCP at http://%s/mcp", *addr)
	if err := hs.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
}
