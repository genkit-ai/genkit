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
// another agent. mcp.NewServer exposes what its options name, and nothing
// else, so a tool the app uses internally does not reach clients by
// accident:
//
//   - tools (encodeText, hashText) become MCP tools, with the schemas Genkit
//     infers from their Go types;
//   - a flow (countWords) becomes an MCP tool too. Its input is a string, and
//     MCP tools take objects, so clients send it as {"input": "..."};
//   - a prompt (explainCode) becomes an MCP prompt, whose input fields are its
//     arguments;
//   - resources become MCP resources, and a resource with a URI template an
//     MCP resource template.
//
// Tool errors reach the client's model as error results it can act on, and
// each request runs in a Genkit trace, so the Developer UI shows what clients
// ran.
//
// No model is needed: the client brings its own.
//
// Serve over standard input and output, as a process a client starts:
//
//	go run .
//
// Try it with the MCP Inspector:
//
//	npx @modelcontextprotocol/inspector go run .
//
// Or serve over Streamable HTTP, for clients that connect to a URL:
//
//	go run . -http localhost:8080
//
// and point the client at http://localhost:8080/mcp.
package main

import (
	"context"
	"crypto/md5"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"flag"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"

	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/ai/tool"
)

type EncodeInput struct {
	Text   string `json:"text" jsonschema_description:"The text to encode or decode."`
	Method string `json:"method" jsonschema:"enum=base64_encode,enum=base64_decode,enum=url_encode"`
}

type HashInput struct {
	Text      string `json:"text" jsonschema_description:"The text to hash."`
	Algorithm string `json:"algorithm" jsonschema:"enum=md5,enum=sha256"`
}

type HashOutput struct {
	Algorithm string `json:"algorithm"`
	Hex       string `json:"hex"`
}

type ExplainInput struct {
	Code     string `json:"code" jsonschema_description:"The code to explain."`
	Language string `json:"language,omitempty" jsonschema_description:"The programming language, if known."`
}

func main() {
	addr := flag.String("http", "", "serve over Streamable HTTP at this address, such as localhost:8080, instead of stdio")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	g, err := genkit.Init(ctx)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	encodeText := genkit.DefineTool(g, "encodeText", "Encodes or decodes text as base64, or encodes it for a URL.",
		func(ctx context.Context, in EncodeInput) (string, error) {
			switch in.Method {
			case "base64_encode":
				return base64.StdEncoding.EncodeToString([]byte(in.Text)), nil
			case "base64_decode":
				b, err := base64.StdEncoding.DecodeString(in.Text)
				if err != nil {
					// The client's model sent something that is not base64;
					// it can fix that, so the error goes back to it.
					return "", tool.Fail(ctx, fmt.Errorf("not valid base64: %w", err))
				}
				return string(b), nil
			case "url_encode":
				return url.QueryEscape(in.Text), nil
			}
			return "", tool.Fail(ctx, fmt.Errorf("unknown method %q", in.Method))
		},
		// Hints reach clients as MCP annotations: this tool changes nothing.
		ai.WithMetadata(map[string]any{ai.ToolHintsMetadataKey: ai.ToolHints{ReadOnly: true}}))

	// A struct output reaches clients as text and as structured content
	// that matches the output schema the tool declares.
	hashText := genkit.DefineTool(g, "hashText", "Hashes text with MD5 or SHA-256.",
		func(ctx context.Context, in HashInput) (HashOutput, error) {
			switch in.Algorithm {
			case "md5":
				sum := md5.Sum([]byte(in.Text))
				return HashOutput{Algorithm: "md5", Hex: hex.EncodeToString(sum[:])}, nil
			case "sha256":
				sum := sha256.Sum256([]byte(in.Text))
				return HashOutput{Algorithm: "sha256", Hex: hex.EncodeToString(sum[:])}, nil
			}
			return HashOutput{}, tool.Fail(ctx, fmt.Errorf("unknown algorithm %q", in.Algorithm))
		},
		ai.WithMetadata(map[string]any{ai.ToolHintsMetadataKey: ai.ToolHints{ReadOnly: true}}))

	countWords := genkit.DefineFlow(g, "countWords", func(ctx context.Context, text string) (int, error) {
		return len(strings.Fields(text)), nil
	})

	explainCode := genkit.DefinePrompt[ExplainInput](g, "explainCode",
		ai.WithDescription("Asks for an explanation of a piece of code."),
		ai.WithPrompt("Explain what this {{#if language}}{{language}} {{/if}}code does, step by step:\n\n{{code}}"),
	)

	about := genkit.DefineResource(g, "about", &ai.ResourceOptions{
		URI:         "text-utils://about",
		Description: "What this server is for.",
	}, func(ctx context.Context, in *ai.ResourceInput) (*ai.ResourceOutput, error) {
		return &ai.ResourceOutput{Content: []*ai.Part{ai.NewTextPart("Text utilities served by Genkit: encoding, hashing, and word counts.")}}, nil
	})

	algorithm := genkit.DefineResource(g, "algorithm", &ai.ResourceOptions{
		Template:    "text-utils://algorithms/{name}",
		Description: "A description of a hash algorithm.",
	}, func(ctx context.Context, in *ai.ResourceInput) (*ai.ResourceOutput, error) {
		descriptions := map[string]string{
			"md5":    "MD5: a 128-bit hash. Fast, but broken for security uses.",
			"sha256": "SHA-256: a 256-bit hash from the SHA-2 family.",
		}
		d, ok := descriptions[in.Variables["name"]]
		if !ok {
			return nil, fmt.Errorf("no algorithm named %q", in.Variables["name"])
		}
		return &ai.ResourceOutput{Content: []*ai.Part{ai.NewTextPart(d)}}, nil
	})

	srv, err := mcp.NewServer(g, "text-utils",
		mcp.ExposeTools(encodeText, hashText),
		mcp.ExposeFlows(countWords),
		mcp.ExposePrompts(explainCode),
		mcp.ExposeResources(about, algorithm),
		mcp.WithInstructions("Use these tools to encode, hash, and count words in text."),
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

	http.Handle("/mcp", srv.Handler(nil))
	hs := &http.Server{Addr: *addr}
	go func() {
		<-ctx.Done()
		hs.Shutdown(context.Background())
	}()
	log.Printf("serving MCP at http://%s/mcp", *addr)
	if err := hs.ListenAndServe(); err != http.ErrServerClosed {
		log.Fatal(err)
	}
}
