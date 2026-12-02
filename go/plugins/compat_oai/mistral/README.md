# Mistral Plugin

This plugin provides Genkit support for Mistral AI's models through Mistral's
OpenAI-compatible chat completions and embeddings endpoints.

> **Building with a coding agent? Install the Genkit Go skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-go
> ```
>
> It teaches your agent the current Genkit Go APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

## Setup

Set a Mistral API key:

```bash
export MISTRAL_API_KEY=<your-api-key>
```

The plugin uses `https://api.mistral.ai/v1` by default. Set `MISTRAL_BASE_URL`,
or pass `option.WithBaseURL` through the plugin's `Opts`, to use another
compatible endpoint.

```go
import (
    "context"

    genkit "github.com/genkit-ai/genkit-go/v2"
    "github.com/genkit-ai/genkit-go/v2/ai"
    "github.com/genkit-ai/genkit-go/plugins/compat_oai/mistral"
)

ctx := context.Background()
g, err := genkit.Init(ctx,
    genkit.WithPlugins(&mistral.Mistral{}),
    genkit.WithDefaultModel("mistral/mistral-small-latest"),
)
if err != nil {
    log.Fatal(err)
}

response, err := genkit.Generate(ctx, g, ai.WithPrompt("Explain mixture-of-experts models."))
```

## Models

These chat models are registered, most by the aliases Mistral moves to each
new snapshot:

| Model | Input |
| --- | --- |
| `mistral-large-4` (also `mistral-large-latest`) | text, images |
| `mistral-small-latest` | text, images |
| `ministral-14b-latest` | text, images |
| `ministral-8b-latest` | text, images |
| `ministral-3b-latest` | text, images |
| `codestral-latest` | text |
| `mistral-medium-latest` (deprecated) | text, images |

`mistral-large-latest` names Mistral Large 4, as does `mistral-large-4-0`.
Mistral Large 3 is served only as `mistral-large-2512`, which resolves on
demand. `mistral-medium-latest` names Mistral Medium 3.5, which Mistral has
deprecated and retires on 2027-04-30, so it is registered with the deprecated
stage.

All of them call tools and constrain JSON output to a schema, including one
with an array or enum root. Whether Mistral
honors the two together is not confirmed, so a structured-output request that
carries tools sends its schema as prompt instructions rather than as a
`json_schema` response format. Magistral, Pixtral and Devstral are left out because
Mistral has deprecated or retired them.

The catalog is not a ceiling: any chat model Mistral serves resolves on
demand, a config `version` pins a dated snapshot such as
`mistral-small-2603`, and the `Models` field describes or corrects any model,
curated or not. A model the plugin does not curate takes tool and image
support from the `capabilities` Mistral's `/v1/models` reports for it
(`function_calling`, `vision`), with no constrained output; one the endpoint
doesn't describe is text only. That listing is the one the Dev UI's model list
makes; a model resolved before any listing has succeeded keeps the Mistral
defaults and lets Mistral reject what it doesn't support. A `Models` entry
overrides any of these. The model list is at
https://docs.mistral.ai/getting-started/models and the API reference at
https://docs.mistral.ai/api.

## Config

Models take a typed `mistral.ChatConfig`, carried with the model ID by
`mistral.ModelRef`:

```go
response, err := genkit.Generate(ctx, g,
    ai.WithModel(mistral.ModelRef("mistral-large-4", &mistral.ChatConfig{
        ReasoningEffort: mistral.ReasoningEffortHigh,
        MaxOutputTokens: 1024,
    })),
    ai.WithPrompt("How many r's are in strawberry?"),
)
```

Mistral's request schema is closed: a field it does not declare fails the
request. The config follows it, so three fields differ from OpenAI's.
`maxOutputTokens` is sent as `max_tokens`, `seed` as `random_seed`, and there
is no `user`. The Mistral-specific fields are `safePrompt` (`safe_prompt`),
`promptCacheKey` (`prompt_cache_key`) and `serviceTier` (`auto` or
`standard_only`).

Every config also carries the settings Genkit owns: `version` pins the exact
model version a request is served by, `apiKey` (settable only from Go code)
serves one request with a different credential, and `extra` forwards request
body fields the config does not declare, keyed by Mistral's wire names (for
example `min_tokens`).

## Reasoning

`reasoningEffort` turns reasoning on for the models that take it. Each model
takes a subset of the levels: Mistral Small and Medium take `none` and `high`
and reason only when asked; Mistral Large 4 takes `low`, `medium` and `high`
and always reasons; the Z.ai GLM 5.3 models Mistral serves take `low`, `high`
and `max`. Mistral's API reference also lists `minimal` and `xhigh`, which no
model Mistral serves takes; the config leaves them out, and `extra` can still
send one. Mistral returns the reasoning as a `thinking` chunk in the message
content, which the plugin turns into Genkit reasoning parts, available
through `response.Reasoning()`, with the chunk's `signature`, when it has one,
in the part's `signature` metadata. When the conversation goes back to
Mistral, as in a tool loop, the reasoning is sent back as the same `thinking`
chunk, signature included, as Mistral asks for multi-turn reasoning. Each
reasoning part from Mistral carries `reasoningSource: "mistral"` in its
metadata, and only reasoning with that tag is sent back, so another model's
reasoning in a mixed history, or its signature, never reaches Mistral. The
Python and JS plugins use the same tag.

## Streaming

Mistral's request schema has no `stream_options` field, which the plugin
sends other providers, and rejects fields it does not declare, so streaming
requests leave it out. Mistral reports usage on the final chunk of every
stream without it.

## Embedders

`mistral-embed` (1024 dimensions) and `codestral-embed` (1536 by default, up
to 3072) are registered; other embedders do not resolve on demand. They take a
`mistral.EmbedConfig`, carried by `mistral.EmbedderRef`. `dimensions` is sent
as Mistral's `output_dimension`, for models that let you choose it:

```go
res, err := genkit.Embed(ctx, g,
    ai.WithEmbedder(mistral.EmbedderRef("codestral-embed", &mistral.EmbedConfig{
        Dimensions: 256,
    })),
    ai.WithTextDocs("func main() {}"),
)
```

## Not supported

PDF input is not sent: Mistral reads documents as `document_url` chunks
rather than OpenAI's `file` parts, so the models accept images only. Mistral's
FIM, OCR, moderation, and audio endpoints are not exposed by this plugin, and
`ListActions` lists only the models whose card reports chat completion.

## Live tests

Live tests are skipped unless `GENKIT_LIVE` and `MISTRAL_API_KEY` are both
set (`GENKIT_LIVE=all` adds the expensive cases):

```bash
GENKIT_LIVE=1 go test -race ./plugins/compat_oai/mistral -run '^TestPluginLive$' -v -count=1
```
