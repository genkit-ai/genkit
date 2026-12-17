# OpenAI Plugin

This plugin provides Genkit support for OpenAI chat models and embedders
through the Chat Completions API.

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

Set an OpenAI API key:

```bash
export OPENAI_API_KEY=<your-api-key>
```

```go
import (
    "context"

    "genkit.dev/genkit/v2"
    oai "genkit.dev/genkit/plugins/compat_oai/openai"
)

ctx := context.Background()
plugin := &oai.OpenAI{}
g, err := genkit.Init(ctx,
    genkit.WithPlugins(plugin),
    genkit.WithDefaultModelName("openai/gpt-5.4"),
)
if err != nil {
    log.Fatal(err)
}

response, err := g.Generate(ctx, genkit.WithPrompt("Write a haiku about Go."))
```

Client options such as a different base URL or an organization ride the
plugin's `Opts` (`option.WithBaseURL`, `option.WithOrganization`, and the rest
of the SDK's request options).

## Models

The plugin registers a curated catalog spanning the GPT-6 line (`gpt-6-astra`,
`gpt-6-sol`, `gpt-6-luna`, `gpt-6.1-sol`, `gpt-6.1-terra`), the GPT-5 line
(`gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna`, `gpt-5.5`, `gpt-5.4`, and
earlier, plus `gpt-5-search-api`), `gpt-4.1`, `gpt-4o`, and `o3`. Models
OpenAI has shut down are not registered.

Every catalog model with an announced shutdown date is marked deprecated, its
dated snapshots included, so generating with one logs a warning:

- `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, and `o3` (2026-12-11)
- `gpt-4.1`, `gpt-4.1-mini`, `gpt-4o`, and `gpt-4o-mini` (2027-01-14)
- `gpt-5.1` and `gpt-5.4-nano` (2027-04-01)

To silence the warning for a model, give it a `Models` entry with a stable
stage. The entry applies to the exact ID, so a dated snapshot needs its own:

```go
plugin := &oai.OpenAI{Models: map[string]genkit.ModelOptions{
    "gpt-4o": {Stage: genkit.ModelStageStable},
}}
```

Models outside the catalog, such as `gpt-audio-mini` (shutdown 2027-01-20),
resolve with the generic defaults and are not marked deprecated. The same
applies to models OpenAI has already shut down, such as `o4-mini`.

`gpt-6-astra` and `gpt-6.1-sol` call tools only through the Responses API (see
[Responses API](#responses-api)). `gpt-5-search-api` takes no tools either,
and it advertises no media support because it ignores image input.
The other `gpt-5.4` and later chat models (`gpt-5.4`, `gpt-5.4-mini`,
`gpt-5.4-nano`, `gpt-5.5`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna`,
`gpt-6-sol`, `gpt-6-luna`, and `gpt-6.1-terra`) advertise tool support, but they
call tools in Chat Completions only with `ReasoningEffort` set to `none`. The
`gpt-5.4` models and `gpt-5.5` default to `none`; the others default to a higher
effort, so a request with tools must set `none` or the API rejects it. Earlier
models (`gpt-5`, `gpt-5.1`, `gpt-5.2`, `o3`) take tools at any effort.

The catalog is not a ceiling: any model ID the API serves resolves on demand,
and the chat models the endpoint reports are listed dynamically. The listing
leaves out the image, speech (TTS), transcription, realtime, embedding,
moderation, and legacy completions models OpenAI's endpoint also reports. An
ID the listing leaves out still resolves by name, and a
`Models` entry does not bring it back into the listing. IDs that don't follow
OpenAI's naming, as a proxy or self-hosted server behind a custom base URL may
report, are listed, except IDs named after OpenAI's legacy completion models,
such as `davinci-coder-7b` or `curie:7b`, which the listing leaves out on any
host. They still resolve by name. If the endpoint cannot be listed, the plugin
logs a warning.

Use the `Models` field to describe or correct any model, most often one
released after this plugin:

```go
plugin := &oai.OpenAI{Models: map[string]genkit.ModelOptions{
    "gpt-7": {Label: "GPT-7", Supports: &compat_oai.Multimodal},
}}
```

The current model list and capabilities are at
https://developers.openai.com/api/docs/models.

### Responses API

Every OpenAI text model is served over Chat Completions or the Responses API
(`/v1/responses`), per request:

1. Typed config params pin their API: `oai.ModelRef` with
   `openai.ChatCompletionNewParams` goes over Chat Completions, and
   `oai.ResponsesModelRef` (with params or nil), `oai.ResponsesConfig` or the
   SDK's `responses.ResponseNewParams` over the Responses API. Chat Completions
   params for a model OpenAI serves only over the Responses API fail before the
   request.
2. A map config, as from the Dev UI, picks one with `"transport"`:
   `"chat_completions"` or `"responses"`. Its other keys must be that API's: a
   key only the other API takes is an error naming `"transport"`, not a switch.
   `"version"` names the model.
3. Else the plugin's `Transport` field.
4. Else the model's default: the Responses API for the models OpenAI serves only
   there (the codex models, the `-pro` models, `codex-mini-latest` and
   `gpt-5.6-cyber`) on OpenAI's own host, and Chat Completions for the rest.

```go
import "github.com/openai/openai-go/responses"

// Any model, over the Responses API.
response, err := g.Generate(ctx,
    genkit.WithModel(oai.ResponsesModelRef("gpt-5.4", &responses.ResponseNewParams{
        MaxOutputTokens: openai.Int(2048),
    })),
    genkit.WithPrompt("Summarize the release notes."),
)

// Every model without a typed config, over the Responses API.
plugin := &oai.OpenAI{Transport: oai.TransportResponses}
```

A config sent as JSON, as a prompt or the Dev UI sends it, keeps its pin only
through `"transport"`. `oai.ResponsesModelRef` and `oai.ResponsesConfig` write
`"transport": "responses"` into their JSON, so a prompt with
`genkit.WithConfig(&oai.ResponsesConfig{...})` runs over the Responses API from
the Dev UI too. The SDK's `responses.ResponseNewParams` has no such key: use
`oai.ResponsesConfig` in a prompt, or set `"transport"` in a map.

`gpt-5.2-pro`, `gpt-5.4-pro`, `gpt-5.5-pro` and `gpt-5.3-codex` register at
`Init` with the catalog, on any host; other Responses-only models, and
dated snapshots such as `o3-pro-2025-06-10`, resolve by name. A model
advertises what either API supports (`gpt-5-search-api`, served over Chat
Completions only, what that supports), and its config schema holds both APIs'
settings and `transport`.
`gpt-6-astra` and `gpt-6.1-sol` take tools only over the Responses API: a
request with tools over Chat Completions fails before it is sent. A `Models`
entry that says the model takes tools, as one behind a gateway may, lifts
this.

The Responses-only models default to the Responses API only on OpenAI's own
host: `api.openai.com` or a regional `*.api.openai.com` host, over HTTPS on the
default port. A gateway or proxy may not serve `/v1/responses`, so behind a
custom base URL they default to Chat Completions; a typed Responses config,
`"transport"`, or `Transport` still sends them over the Responses API.

Their config is `oai.ResponsesConfig`, which embeds the SDK's
`responses.ResponseNewParams`; `oai.ResponsesModelRef` takes the params
directly, and `genkit.WithConfig` takes an `oai.ResponsesConfig`, the SDK params, or a
map. `Store`
defaults to `false`, and `Model` pins a dated snapshot. Leading system messages
become the request's `instructions`, followed by any `Instructions` the config
sets. The fields Genkit builds from the request (`input`, `tool_choice`, and
the `text` format) are rejected, as is `background`. The Responses API takes
no audio or video. Besides images and PDFs it reads text, code, CSV, Word,
Excel and PowerPoint files, which must be inline as `data:` URLs.

`PreviousResponseID` chains the request onto a stored response, and `Store`
then defaults to `true`. When the history holds that response, or one chained
onto it, the request chains onto the newest stored reply at or after it and
sends only the messages after that, so a tool loop advances; otherwise it sends
the whole history. `Store: true` with no `PreviousResponseID` chains the same
way onto the newest stored reply in the history. The leading system messages are always sent, as
instructions: OpenAI does not keep instructions with a stored response. A
system message after the chain point is sent in place as a developer message.
Messages up to the chain point are not sent: OpenAI uses its stored copy, so
an edit to them, such as redacting history, does not reach the model.

Genkit tools work as on Chat Completions, sent as function tools with
`strict: false`. Media a tool returns follows its output in a user message.
`genkit.WithToolChoice()` is sent only with tools, and `required` becomes `auto`
once a tool response follows the last model message. A tool call cut off by
the token cap comes back as a custom part and never runs.

`Tools` in the config takes built-in tools OpenAI runs, such as web search,
file search, code interpreter, image generation or a remote MCP server, as the
SDK's tool params or, from JSON, as OpenAI's raw tool objects:

```go
oai.ResponsesModelRef("gpt-5.3-codex", &responses.ResponseNewParams{
    Tools: []responses.ToolUnionParam{{OfWebSearchPreview: &responses.WebSearchToolParam{
        Type: responses.WebSearchToolTypeWebSearchPreview,
    }}},
})
```

Tools your app runs are Genkit tools, so a config `function` tool, and other
tools whose calls come back to the app (`computer_use_preview`, `local_shell`
and the like), are rejected. An `mcp` tool needs `require_approval` set to
`"never"`, or to an object with a `never` list and no `always` list: the plugin
cannot answer an approval request, so one from a tool left off the list fails
the request.

Each part of a reply keeps the output item it came from at
`part.Metadata["openai"]["item"]`, and citations of a text part at
`part.Metadata["openai"]["annotations"]`. The model message keeps the
response's id and the request's `store` value at
`message.Metadata["openai"]["responseId"]` and `["stored"]`. Sending a reply
back in the history rebuilds each item from that metadata and the part's
current content, so item ids, encrypted reasoning, and items with no Genkit
equivalent (web search calls, code interpreter calls, compaction) survive a
round trip, while an edited part is sent as edited. Items Genkit has no part
for become custom parts. An image a built-in tool generates becomes a media
part. Items that ask the app to act, such as a computer call, fail the request
as unimplemented.

With `Store` false, a reasoning model's request asks for
`reasoning.encrypted_content`, which reasoning needs to replay without a stored
response. Only catalogued reasoning models (the o, `gpt-5` and `gpt-6` families)
and the Responses-only models ask for it, since other models reject it; an
uncatalogued reasoning model does not ask, so its reasoning does not replay
under `Store` false. A reply made with `Store`
true has no encrypted reasoning, so sent back with `Store` false it drops its
reasoning and the ids of its other items, which OpenAI cannot resolve without
the stored response; a generated image keeps its id. A generated image replays
only by its id, so one made with `Store` false is not sent back.

Text, reasoning summaries and tool requests stream as they arrive. A tool
request streams as a partial request when the call starts and again once its
arguments are complete. `o1-pro` and `o3-pro` reject streaming, so a streaming
request to them gets the whole reply as one chunk.

## Config

Over Chat Completions, models take the OpenAI SDK's own request type,
`openai.ChatCompletionNewParams`, with the SDK's wire names (see
[Responses API](#responses-api) for the other API). `oai.ModelRef` carries a
config with the model ID:

```go
import "github.com/openai/openai-go"

response, err := g.Generate(ctx,
    genkit.WithModel(oai.ModelRef("gpt-5.4", &openai.ChatCompletionNewParams{
        Temperature:         openai.Float(0.2),
        MaxCompletionTokens: openai.Int(1024),
    })),
    genkit.WithPrompt("Answer concisely."),
)
```

The GPT-5 generation rejects the legacy `max_tokens`, so cap output with
`MaxCompletionTokens`; the older field remains for the models that still
read it.

Set the config's `Model` to a dated snapshot to pin the exact version a
request is served by. The fields Genkit builds from the request (`messages`,
`tools`, and their variants) are not config: a config naming one is rejected.

The advertised schema is reflected from the openai-go version your build
links, so a field OpenAI ships tomorrow becomes usable, and validated, by
bumping `github.com/openai/openai-go` in your own go.mod.

## Embedders

`text-embedding-3-large`, `text-embedding-3-small`, and
`text-embedding-ada-002` are registered, and the `Embedders` field overrides
what the plugin knows the way `Models` does. Embedders take a typed
`oai.TextEmbeddingConfig`:

```go
res, err := g.Embed(ctx,
    genkit.WithEmbedder(oai.NewEmbedderRef("text-embedding-3-small", &oai.TextEmbeddingConfig{
        Dimensions: 256,
    })),
    genkit.WithTextDocs("Genkit is an AI framework."),
)
```

The embedding config also carries the settings Genkit owns: `apiKey`
(settable only from Go code) serves one request with a different credential,
and `extra` forwards request body fields the config does not declare, keyed
by OpenAI's wire names.

## Live tests

Live tests are skipped unless `OPENAI_API_KEY` is set:

```bash
go test -v ./plugins/compat_oai/openai
```
