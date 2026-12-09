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

// Package mcp connects Genkit to the Model Context Protocol (MCP), in both
// directions: a Genkit app can use the tools, prompts, and resources of MCP
// servers, and serve its own tools, flows, prompts, and resources to MCP
// clients. It is built on the official MCP Go SDK,
// github.com/modelcontextprotocol/go-sdk, and speaks MCP spec 2026-07-28 and
// the versions before it.
//
// # Using MCP servers
//
// [Connect] connects to a server and returns a [Client] (use [NewClient] to
// defer connecting until first use). A client is both an [genkit.Toolset] and an
// [genkit.ResourceSet]: pass it to [genkit.WithTools] to offer the model the server's
// tools, or to [genkit.WithResources] to resolve resource parts in a prompt:
//
//	fs, err := mcp.Connect(ctx, "fs", mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir))
//	if err != nil {
//		return err
//	}
//	defer fs.Close()
//
//	text, err := genkit.GenerateText(ctx, g, genkit.WithPrompt("What is in notes.txt?"), genkit.WithTools(fs))
//
// [Stdio] (with [StdioTransport.WithEnv], [StdioTransport.WithDir], and
// [StdioTransport.WithStderr]) and [Command] start a server as a local
// process. [HTTP] reaches a remote one over Streamable HTTP, with static or
// per-request headers and bearer tokens ([WithHeader], [WithHeaderFunc],
// [WithBearerToken], [WithBearerTokenFunc]), [WithOAuth], or
// [WithDisableStandaloneSSE], and any transport of the SDK works too. Each
// tool's name is prefixed with the server's name, "fs_read_text_file" here,
// so servers never collide; [WithToolFilter] narrows the tools a model gets,
// [Client.Select] takes some of them for one generation, and [Client.Tool]
// looks up one tool by its server name for direct calls.
//
// A tool's result reaches the model as [WithToolResult] says: by default,
// each block of its content as a content part of the tool response, and no
// output. Model plugins deliver content parts; for a model whose plugin does
// not, use the FoldToolResponseContent middleware. An error result is
// returned to the model, which can correct the call, as with tool.Fail. A
// tool's MCP annotations, title, and _meta are in its metadata, under "mcp",
// and annotations are copied into [genkit.ToolHints] under
// [genkit.ToolHintsMetadataKey] with [WithTrustedHints]. Use
// [WithToolCache] and [Client.InvalidateTools] to control tool list caching,
// [WithToolTimeout] to bound individual calls, and [WithSDKClientOptions] to
// configure any underlying SDK option (such as protocol extensions).
//
// The client also fetches the server's prompts ([Client.GetPrompt],
// [Client.PromptMessages]), reads its resources ([Client.ReadResource],
// [Client.Resources]), and subscribes to changes to them
// ([Client.Subscribe], restored automatically on reconnect). It streams the
// progress the server reports to the generation's stream, logs the server's
// log messages, and connects again when the connection is lost.
//
// # Elicitation
//
// A server can ask the user for input during a call. [WithElicitation]
// answers right away, with a handler that asks a user who is at hand.
// [WithElicitationInterrupts] interrupts the generation instead, as a Genkit
// tool that calls tool.Interrupt does: [ElicitationFrom] reads the request
// from the interrupt, and the restart its methods build resumes the
// generation, from any process, at any later time. Add [WithURLElicitation]
// when your app can also show URL-mode authorization prompts.
//
// # The plugin
//
// The [MCP] plugin connects to servers when Genkit starts and registers their
// tools under "mcp/", so that a .prompt file, [genkit.ToolName], and the
// Developer UI can name them. The plugin itself is also an [genkit.Toolset] and an
// [genkit.ResourceSet], so passing it to [genkit.WithTools] or [genkit.WithResources]
// offers all servers' tools or resources at once. Set [ServerConfig.Optional]
// or [ServerConfig.Lazy] for servers that should not block startup. Genkit's
// Close stops the servers.
//
//	mcpPlugin := &mcp.MCP{
//		Servers: map[string]mcp.ServerConfig{
//			"fs": {Transport: mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir)},
//		},
//	}
//	g := genkit.MustInit(ctx, genkit.WithPlugins(mcpPlugin))
//
// # Serving MCP clients
//
// [NewServer] serves what its options name from a Genkit app: tools and flows
// as MCP tools, prompts as MCP prompts, and resources as MCP resources. Use
// [WithSDKServerOptions] to configure underlying SDK options.
// [Server.ServeStdio] serves a client that starts the app as a process, and
// [Server.Handler] serves clients over Streamable HTTP (stateless by default).
//
//	srv, err := mcp.NewServer(g, "notes", mcp.ExposeTools(addNote), mcp.ExposeFlows(summarize))
//	if err != nil {
//		return err
//	}
//	http.Handle("/mcp", srv.Handler(nil))
//
// # Names
//
// The SDK's package is also named mcp. This package gives the SDK types its
// API uses names of its own, such as [Tool] and [ElicitParams], so most
// programs need not import the SDK; those that do can name it sdk:
//
//	import sdk "github.com/modelcontextprotocol/go-sdk/mcp"
package mcp
