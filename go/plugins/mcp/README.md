# Genkit MCP plugin

Connects Genkit Go to the [Model Context Protocol](https://modelcontextprotocol.io)
in both directions: use the tools, prompts, and resources of MCP servers, and
serve Genkit tools, flows, prompts, and resources to MCP clients. Built on the
official [MCP Go SDK](https://github.com/modelcontextprotocol/go-sdk).

> **Building with a coding agent? Install the Genkit Go skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-go
> ```
>
> It teaches your agent the current Genkit Go APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

```bash
go get github.com/genkit-ai/genkit-go/plugins/mcp
```

## Use an MCP server's tools

A client is a toolset: pass it to `genkit.WithTools`.

```go
fs, err := mcp.Connect(ctx, "fs",
	mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir),
	mcp.WithToolFilter(mcp.AllowTools("read_text_file", "list_directory")),
)
if err != nil {
	return err
}
defer fs.Close()

text, err := genkit.GenerateText(ctx, g,
	genkit.WithPrompt("What is in notes.txt?"),
	genkit.WithTools(fs),
)
```

Remote servers use Streamable HTTP, with static or per-request headers and tokens:

```go
github, err := mcp.Connect(ctx, "github",
	mcp.HTTP("https://api.githubcopilot.com/mcp/", mcp.WithBearerToken(token)),
)
```

Local stdio servers can also set environment variables or a working directory:

```go
git, err := mcp.Connect(ctx, "git",
	mcp.Stdio("uvx", "mcp-server-git").WithDir(repo).WithEnv("GIT_PAGER", "cat"),
)
```

Tool names are prefixed with the server name (`fs_read_text_file`), so two
servers never collide. `WithToolPrefix` changes the prefix.

A tool's result reaches the model as content parts, one for each block of the
result, with no output. `WithToolResult` picks another mapping:
`StructuredResult` gives the structured content as the output, and `RawResult`
gives the whole result. The structured content is also in the response
metadata, under `mcp`. The model plugins of this repository deliver content
parts; for another plugin, add `genkit.WithUse(&middleware.FoldToolResponseContent{})`.

A server's annotations, such as `readOnlyHint`, are in each tool's metadata
under `mcp`. They are what the server says about its tools, so they are copied
into `genkit.ToolHints` under `genkit.ToolHintsMetadataKey` only for a server you trust:

```go
fs, err := mcp.Connect(ctx, "fs", transport, mcp.WithTrustedHints())

resp, err := genkit.Generate(ctx, g,
	genkit.WithPrompt("Tidy up the notes folder."),
	genkit.WithTools(fs),
	genkit.WithUse(&middleware.ToolApproval{AllowReadOnly: true}), // read-only tools run; others wait for approval
)
```

## Register servers with the plugin

The plugin connects when Genkit starts and registers the servers' tools under
`mcp/`, so `.prompt` files and the Developer UI can name them:

```go
g := genkit.MustInit(ctx, genkit.WithPlugins(&mcp.MCP{
	Servers: map[string]mcp.ServerConfig{
		"fs": {Transport: mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir)},
	},
}))
defer g.Close() // stops the servers
```

```yaml
---
model: googleai/gemini-flash-latest
tools: [mcp/fs_read_text_file]
---
Summarize notes.txt.
```

`mcp.LookupClient(g, "fs")` returns a server's client, and `*mcp.MCP` itself
is both an `genkit.Toolset` and an `genkit.ResourceSet` (pass it to `genkit.WithTools` or
`genkit.WithResources` for all servers at once). Set `Optional: true` or
`Lazy: true` on `ServerConfig` for servers that should not block startup.

## Ask the user for input

A server can ask the user for input mid-call. With
`WithElicitationInterrupts`, the generation stops with an interrupt and
resumes with the answer, from any process:

```go
srv, _ := mcp.Connect(ctx, "shop", mcp.HTTP(url), mcp.WithElicitationInterrupts())
resp, _ := genkit.Generate(ctx, g, genkit.WithPrompt("Order more coffee."), genkit.WithTools(srv))

for _, p := range resp.Interrupts() {
	if el, ok := mcp.ElicitationFrom(p); ok {
		restarts = append(restarts, el.Accept(askUser(el.Requests)))
	}
}
resp, _ = genkit.Generate(ctx, g,
	genkit.WithMessages(resp.History()...),
	genkit.WithTools(srv),
	genkit.WithResume(restarts...),
)
```

`WithElicitation` answers right away with a handler instead.

## Serve a Genkit app to MCP clients

The server exposes only what its options name:

```go
srv, err := mcp.NewServer(g, "notes",
	mcp.ExposeTools(addNote, searchNotes),
	mcp.ExposeFlows(summarize),
	mcp.ExposePrompts(review),
	mcp.ExposeResources(readme),
)
if err != nil {
	return err
}

srv.ServeStdio(ctx)                   // a process a client starts
http.Handle("/mcp", srv.Handler(nil)) // or over Streamable HTTP (stateless by default)
```

A tool's hints, attached with `genkit.WithMetadata(map[string]any{genkit.ToolHintsMetadataKey: genkit.ToolHints{...}})`,
reach clients as its MCP annotations.

## Samples

- [`basic-mcp/server`](../../samples/basic-mcp/server): a Genkit app served over
  stdio or Streamable HTTP.
- [`basic-mcp/client`](../../samples/basic-mcp/client): the `mcp.MCP` plugin
  consuming tools, resources, and prompts from `basic-mcp/server`.
- [`basic-mcp/elicitation`](../../samples/basic-mcp/elicitation): standalone
  `mcp.Connect` over HTTP with durable elicitation interrupts.

Reference: [pkg.go.dev](https://pkg.go.dev/github.com/genkit-ai/genkit-go/plugins/mcp).
