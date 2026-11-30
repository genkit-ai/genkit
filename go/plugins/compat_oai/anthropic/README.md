# Anthropic Plugin

This plugin provides Genkit support for Claude models through Anthropic's
OpenAI-compatible Chat Completions endpoint.

> **Building with a coding agent? Install the Genkit Go skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-go
> ```
>
> It teaches your agent the current Genkit Go APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

Anthropic positions that endpoint as a compatibility layer for testing and
comparing Claude rather than a long-term integration surface: it does not
return thinking content, ignores `response_format`, and hoists system
messages to the start of the conversation. The full support matrix is at
https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk.
For the native Messages API surface (thinking output, prompt caching,
citations, structured outputs), use the `go/plugins/anthropic` plugin
instead; this one is for code that must speak the OpenAI shape.

## Setup

Set an Anthropic API key:

```bash
export ANTHROPIC_API_KEY=<your-api-key>
```

The plugin's `APIKey` field overrides the environment. The plugin uses
`https://api.anthropic.com/v1` by default; set `ANTHROPIC_BASE_URL` or pass
`option.WithBaseURL` through the plugin's `Opts` to use another compatible
endpoint.

```go
import (
    "context"

    genkit "github.com/firebase/genkit/go/v2"
    "github.com/firebase/genkit/go/v2/ai"
    "github.com/firebase/genkit/go/v2/plugins/compat_oai/anthropic"
)

ctx := context.Background()
plugin := &anthropic.Anthropic{}
g, err := genkit.Init(ctx,
    genkit.WithPlugins(plugin),
    genkit.WithDefaultModel("anthropic/claude-haiku-4-5-20251001"),
)
if err != nil {
    log.Fatal(err)
}

response, err := genkit.Generate(ctx, g, ai.WithPrompt("Explain constitutional AI."))
```

## Models

A catalog of well-known Claude models is registered at Init, and the catalog is
not a ceiling: any Claude model ID resolves on demand, and the plugin lists
what Anthropic's native models API reports (paged, authenticated with
`x-api-key`, since listing is not part of the compatible surface). Use the
`Models` field to describe or correct any model, most often one released
after this plugin:

```go
plugin := &anthropic.Anthropic{Models: map[string]ai.ModelOptions{
    "claude-opus-6": {Label: "Claude Opus 6"},
}}
```

The current model list is at
https://platform.claude.com/docs/en/models/overview.

## Config

Models take a typed `anthropic.ChatConfig`: the fields the compatible
endpoint honors, and none of the OpenAI fields it documents as ignored (the
penalties, `logprobs`, `seed`). `temperature` runs 0 to 1, where the endpoint
caps it. `anthropic.ModelRef` carries the config with the model ID:

```go
response, err := genkit.Generate(ctx, g,
    ai.WithModel(anthropic.ModelRef("claude-haiku-4-5-20251001", &anthropic.ChatConfig{
        MaxOutputTokens: 2048,
        Thinking:        &anthropic.ThinkingConfig{Type: "enabled", BudgetTokens: 2000},
    })),
    ai.WithPrompt("Work through this carefully."),
)
```

`thinking` spends a reasoning budget, but the compatible endpoint does not
return the thinking content itself; only the native API does. On Claude 5
models thinking is adaptive and on by default, which makes the manual control
a legacy mode.

Every config also carries the settings Genkit owns: `version` pins the exact
model version a request is served by, `apiKey` (settable only from Go code)
serves one request with a different credential, and `extra` forwards request
body fields the config does not declare, keyed by Anthropic's wire names.

## Live tests

Live tests are skipped unless `GENKIT_LIVE` and `ANTHROPIC_API_KEY` are set.
`GENKIT_LIVE=1` runs the standard cases, and `GENKIT_LIVE=all` adds the
expensive ones, such as a request to every curated model:

```bash
GENKIT_LIVE=1 go test -v ./plugins/compat_oai/anthropic
```
