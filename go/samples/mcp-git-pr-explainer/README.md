# GitHub pull request explainer

This sample explains a GitHub pull request with the tools of
[GitHub's remote MCP server](https://github.com/github/github-mcp-server),
which it reaches over Streamable HTTP. It offers the model only the
server's read-only pull request tools.

## Run

```bash
export GEMINI_API_KEY=<your key>
export GITHUB_TOKEN=<a token that can read the repository>
go run . -repo genkit-ai/genkit -pr 1234
```

With the GitHub CLI installed, `export GITHUB_TOKEN=$(gh auth token)` uses
the token it signed in with.
