# OpenAI Plugin

This plugin provides Genkit models backed by OpenAI's Responses API.

## Prerequisites

- Go installed on your system
- An OpenAI API key

Set the API key in your environment:

```bash
export OPENAI_API_KEY=<your-api-key>
```

You can also set `OPENAI_BASE_URL` or pass `BaseURL` and additional OpenAI SDK
request options on the plugin struct.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"genkit.dev/genkit/plugins/openai"
	"genkit.dev/genkit/v2"
)

func main() {
	ctx := context.Background()
	g, err := genkit.Init(ctx, genkit.WithPlugins(&openai.OpenAI{}))
	if err != nil {
		panic(err)
	}

	resp, err := g.Generate(ctx,
		genkit.WithModelName("openai/gpt-4.1"),
		genkit.WithPrompt("Write a short sentence about artificial intelligence."),
	)
	if err != nil {
		panic(err)
	}
	fmt.Println(resp.Text())
}
```

Use `genkit.WithConfig` with `responses.ResponseNewParams` for OpenAI-specific
generation options.
Set `Model` in the config to pin an exact model version. Input, tools, tool
choice and output format come from Genkit options (`genkit.WithPrompt`,
`genkit.WithTools`, `genkit.WithToolChoice`, `genkit.WithOutputType`); a config
that sets them is rejected.

Tools are sent non-strict by default. Set `"strict": true` in a tool's metadata
to opt in; strict mode requires every property to be required. Structured
output is sent strict when its schema meets that rule.

This plugin registers its models under the `openai` provider, as
`compat_oai/openai` does, so use one of the two in an app.

## OpenAI Compatible Plugin

This package targets OpenAI's Responses API. If you need a generic
OpenAI-compatible Chat Completions provider, use `plugins/compat_oai/openai`.

## Running Tests

Unit tests do not require an API key:

```bash
cd plugins/openai && go test ./...
```

Live tests require `OPENAI_API_KEY`:

```bash
OPENAI_API_KEY=<your-api-key> go test -run TestOpenAILive ./plugins/openai
```
