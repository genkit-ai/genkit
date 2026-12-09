// Copyright 2025 Google LLC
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

package main

import (
	"context"
	"fmt"

	"github.com/genkit-ai/genkit-go/plugins/mcp"
	genkit "github.com/genkit-ai/genkit-go/v2"
)

func main() {
	g := genkit.MustInit(context.Background())

	// Resource that provides different content based on filename
	genkit.DefineResource(g, "content-provider", &genkit.ResourceOptions{
		Template: "file://data/{filename}",
	}, func(ctx context.Context, input *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
		filename := input.Variables["filename"]
		content := fmt.Sprintf("CONTENT_FROM_SERVER: This is %s with important data.", filename)
		return &genkit.ResourceOutput{
			Content: []*genkit.Part{genkit.NewTextPart(content)},
		}, nil
	})

	server := mcp.NewMCPServer(g, mcp.MCPServerOptions{Name: "content-server"})
	server.ServeStdio()
}
