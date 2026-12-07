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

// This sample gives a model the tools of MCP servers, in the two ways the MCP
// plugin offers:
//
//   - mcp.Connect returns a client for one server, here mcp-server-time. The
//     client is a toolset: pass it to ai.WithTools and the model gets the
//     server's tools, listed when each generation starts.
//   - The mcp.MCP plugin connects to servers when Genkit starts, here the
//     filesystem server, and registers their tools under "mcp/<name>". A
//     .prompt file, ai.ToolName, and the Developer UI can then name them. The
//     model sees each tool without the "mcp/" prefix.
//
// Each server's tools are prefixed with its name ("time_get_current_time",
// "fs_read_text_file"), so servers never collide, and the filesystem server's
// tools are filtered down to the ones that only read: a model should not
// get a tool it does not need.
//
// The servers run as local processes, started with uvx and npx. Genkit stops
// them when it closes.
//
// To run it:
//
//	export GEMINI_API_KEY=<your key>
//	go run .
//
// To try the flows in the Developer UI, where the fs tools are listed too:
//
//	genkit start -- go run .
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
)

func main() {
	ctx := context.Background()

	dir, err := os.Getwd()
	if err != nil {
		log.Fatal(err)
	}

	g, err := genkit.Init(ctx, genkit.WithPlugins(
		&googlegenai.GoogleAI{},
		&mcp.MCP{Servers: map[string]mcp.ServerConfig{
			"fs": {
				Transport: mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir),
				// MCP servers mark the tools that change nothing as read-only.
				Options: []mcp.ClientOption{mcp.WithToolFilter(func(ctx context.Context, t *mcp.Tool) bool {
					return t.Annotations != nil && t.Annotations.ReadOnlyHint
				})},
			},
		}},
	))
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	// A client of its own, for a server only this flow uses.
	clock, err := mcp.Connect(ctx, "time", mcp.Stdio("uvx", "mcp-server-time"))
	if err != nil {
		log.Fatal(err)
	}
	defer clock.Close()

	worldTime := genkit.DefineFlow(g, "worldTime", func(ctx context.Context, city string) (string, error) {
		if city == "" {
			city = "Tokyo"
		}
		return genkit.GenerateText(ctx, g,
			ai.WithModelName("googleai/gemini-flash-latest"),
			ai.WithPrompt("What time is it in %s right now, and how far ahead of or behind UTC is it?", city),
			ai.WithTools(clock),
		)
	})

	// The tools registered by the plugin are named like any registered tool.
	describeFile := genkit.DefineFlow(g, "describeFile", func(ctx context.Context, name string) (string, error) {
		if name == "" {
			name = "main.go"
		}
		return genkit.GenerateText(ctx, g,
			ai.WithModelName("googleai/gemini-flash-latest"),
			ai.WithPrompt("In two sentences, what does the file %s do?", filepath.Join(dir, name)),
			ai.WithTools(ai.ToolName("mcp/fs_read_text_file"), ai.ToolName("mcp/fs_list_directory")),
		)
	})

	if os.Getenv("GENKIT_ENV") == "dev" {
		<-ctx.Done()
		return
	}

	out, err := worldTime.Run(ctx, "Tokyo")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("worldTime:", out)

	out, err = describeFile.Run(ctx, "main.go")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("describeFile:", out)
}
