# Serve a Genkit app over MCP

This sample serves Genkit tools, a flow, a prompt, and resources to MCP
clients, such as Claude, an IDE, or another agent. See the package comment in
`main.go` for what each becomes.

## Run

Over standard input and output, as a process a client starts:

```bash
go run .
```

Try it with the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector go run .
```

Over Streamable HTTP, at `http://localhost:8080/mcp`:

```bash
go run . -http localhost:8080
```

To add it to a client that starts servers, give the client the command
`go run .` with this directory as its working directory, or build it with
`go build -o text-utils .` and give the client the binary's path.
