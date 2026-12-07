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

// This sample explains a GitHub pull request with the tools of GitHub's
// remote MCP server, which it reaches over Streamable HTTP with a token.
//
// GitHub's server offers dozens of tools, many of which change things. The
// client offers the model only the read-only ones, which the server marks
// with the readOnlyHint annotation, and the server itself is asked for the
// pull request tools only, through a header it reads. Fewer tools mean a
// shorter prompt and a model that picks the right one.
//
// To run it:
//
//	export GEMINI_API_KEY=<your key>
//	export GITHUB_TOKEN=<a token that can read the repository>
//	go run . -repo genkit-ai/genkit -pr 1234
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
)

func main() {
	repo := flag.String("repo", "genkit-ai/genkit", "the repository, as owner/name")
	pr := flag.Int("pr", 0, "the pull request number")
	flag.Parse()
	token := os.Getenv("GITHUB_TOKEN")
	if token == "" || *pr <= 0 {
		log.Fatal("set GITHUB_TOKEN and pass -pr <number>")
	}

	ctx := context.Background()
	g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}))
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	github, err := mcp.Connect(ctx, "github",
		mcp.HTTP("https://api.githubcopilot.com/mcp/",
			mcp.WithBearerToken(token),
			mcp.WithHeader("X-MCP-Toolsets", "pull_requests,repos"),
			mcp.WithHeader("X-MCP-Readonly", "true"),
		),
		mcp.WithToolFilter(func(ctx context.Context, t *mcp.Tool) bool {
			return t.Annotations != nil && t.Annotations.ReadOnlyHint
		}),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer github.Close()

	explanation, err := genkit.GenerateText(ctx, g,
		ai.WithModelName("googleai/gemini-flash-latest"),
		ai.WithSystem("You explain pull requests to reviewers. Read the pull request and its diff with the tools before you answer. Answer in markdown."),
		ai.WithPrompt("Explain pull request #%d of %s: a one-sentence summary, what changed (3 to 6 bullets), and why.", *pr, *repo),
		ai.WithTools(github),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(explanation)
}
