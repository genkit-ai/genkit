# Genkit Anthropic AI Plugin

`@genkit-ai/anthropic` is Anthropic plugin for [Genkit](https://github.com/genkit-ai/genkit).
It supersedes the earlier community package `genkitx-anthropic` and is now maintained by Google.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

## Supported models

The plugin ships model definitions for every generally available Claude model
on the Claude API. (The Claude Mythos models, which are limited to verified
organizations, aren't listed; you can still use them by ID.)

| Family | Model IDs |
| ------ | --------- |
| Claude Fable | `claude-fable-5-2`, `claude-fable-5-1`, `claude-fable-5` |
| Claude Opus | `claude-opus-5-5`, `claude-opus-5`, `claude-opus-4-8`, `claude-opus-4-7`, `claude-opus-4-6`, `claude-opus-4-5` |
| Claude Sonnet | `claude-sonnet-5-5`, `claude-sonnet-5`, `claude-sonnet-4-6` |
| Claude Haiku | `claude-haiku-5-5`, `claude-haiku-4-5` |

All of them accept text and image input, tools, system prompts and multi-turn
conversations, and support native structured (JSON) output on both the stable
and beta API surfaces. An output schema is sent as `output_config.format`,
together with any other `output_config` fields you set, such as `effort`.

Retired models (Claude Sonnet 4.5, Claude Opus 4.1, Claude Opus 4, Claude
Sonnet 4 and older) are no longer listed. You can still pass any other model
ID, for example `anthropic.model("claude-some-new-model")`; IDs the plugin
doesn't know are
treated as text-only, so schema output for them is done through prompt
instructions. See
[model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations#model-status)
for lifecycle dates.

## Installation

Install the plugin in your project with your favorite package manager:

- `npm install @genkit-ai/anthropic`
- `yarn add @genkit-ai/anthropic`
- `pnpm add @genkit-ai/anthropic`

## Usage

### Initialize

```typescript
import { genkit } from "genkit";
import { anthropic } from "@genkit-ai/anthropic";

const ai = genkit({
  plugins: [anthropic({ apiKey: process.env.ANTHROPIC_API_KEY })],
  // specify a default model for generate here if you wish:
  model: anthropic.model("claude-sonnet-5-5"),
});
```

### Basic examples

The simplest way to generate text is by using the `generate` method:

```typescript
const response = await ai.generate({
  model: anthropic.model("claude-haiku-5-5"),
  prompt: "Tell me a joke.",
});

console.log(response.text);
```

### Multi-modal prompt

```typescript
// ...initialize Genkit instance (as shown above)...

const response = await ai.generate({
  prompt: [
    { text: "What animal is in the photo?" },
    { media: { url: imageUrl } },
  ],
});
console.log(response.text);
```

### Thinking

Claude models can expose a summary of their reasoning. On current models
(Claude Opus 4.6 and later, Claude Sonnet 4.6 and later, the Fable models and
Claude Haiku 5.5), use adaptive thinking and steer how much the model thinks
with `output_config.effort`: `low`, `medium`, `high`, `xhigh` or `max`. See
[effort](https://platform.claude.com/docs/en/build-with-claude/effort) for
per-model support.

```typescript
const response = await ai.generate({
  prompt: "Walk me through your reasoning for Fermat’s little theorem.",
  config: {
    thinking: {
      adaptive: true,
      display: "summarized", // return a readable summary of the reasoning
    },
    output_config: { effort: "high" },
  },
});

console.log(response.text); // Final assistant answer
console.log(response.reasoning); // Summarized thinking steps
```

Older models (Claude Haiku 4.5, Claude Opus 4.5) use a
fixed thinking budget instead: `thinking: { enabled: true, budgetTokens: 2048 }`
(at least 1024 and less than `max_tokens`). Claude Opus 4.7, Claude Sonnet 5
and every later model reject `budgetTokens`.

Streamed responses deliver `reasoning` parts as they arrive so you can render
the reasoning incrementally.

### Document Citations

Claude can cite specific parts of documents you provide, making it easy to trace
where information in the response came from. Use the `anthropicDocument()`
helper to create citable documents. For more details, see the
[Anthropic Citations documentation](https://platform.claude.com/docs/en/build-with-claude/citations).

```typescript
import { anthropic, anthropicDocument } from "@genkit-ai/anthropic";

const response = await ai.generate({
  model: anthropic.model("claude-sonnet-5-5"),
  messages: [
    {
      role: "user",
      content: [
        anthropicDocument({
          source: {
            type: "text",
            data: "The grass is green. The sky is blue. Water is wet.",
          },
          title: "Basic Facts",
          citations: { enabled: true },
        }),
        { text: "What color is the grass? Cite your source." },
      ],
    },
  ],
});

// Access citations from response parts
const citations = response.message?.content?.flatMap(
  (part) => part.metadata?.citations || [],
) ?? [];

console.log("Citations:", citations);
```

**Important:** Citations must be enabled on all documents in a request, or on
none of them. You cannot mix documents with citations enabled and disabled in
the same request.

Supported document source types:

- `text` - Plain text documents (returns `char_location` citations)
- `base64` - Base64-encoded PDFs (returns `page_location` citations)
- `url` - PDFs accessible via URL (returns `page_location` citations)
- `content` - Custom content blocks with text/images (returns
  `content_block_location` citations)
- `file` - File references from Anthropic's Files API, beta API only (returns
  `page_location` citations)

Citations are returned in the response parts' metadata and include information
about the document index, cited text, and location (character indices, page
numbers, or block indices depending on the source type).

### Prompt Caching

You can cache prompts by adding `cache_control` metadata to the prompt. Use the
`cacheControl()` helper for type-safe cache configuration. You can cache system
messages, user messages, tools, and media.

```typescript
import { anthropic, cacheControl } from "@genkit-ai/anthropic";

const response = await ai.generate({
  model: anthropic.model("claude-sonnet-5-5"),
  system: {
    text: longSystemPrompt,
    metadata: { ...cacheControl() }, // default: ephemeral
  },
  messages: [
    {
      role: "user",
      content: [{ text: "What is the main idea of the text?" }],
    },
  ],
});

// Or with explicit TTL:
metadata: { ...cacheControl({ ttl: '1h' }) }

// Or using the type directly:
import { type AnthropicCacheControl } from "@genkit-ai/anthropic";
metadata: { cache_control: { type: 'ephemeral', ttl: '5m' } as AnthropicCacheControl }
```

Note: Caching is only used when the prompt exceeds a certain token length. This
token length is documented in the
[Anthropic API documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

### Beta API Limitations

The beta API surface provides access to experimental features, but some
server-managed tool blocks are not yet supported by this plugin. The following
beta API features will cause an error if encountered:

- `web_fetch_tool_result`
- `code_execution_tool_result`
- `bash_code_execution_tool_result`
- `text_editor_code_execution_tool_result`
- `mcp_tool_result`
- `mcp_tool_use`
- `container_upload`

Note that `server_tool_use` and `web_search_tool_result` ARE supported and work
with both stable and beta APIs.

### Within a flow

```typescript
import { z } from "genkit";

// ...initialize Genkit instance (as shown above)...

export const jokeFlow = ai.defineFlow(
  {
    name: "jokeFlow",
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (subject) => {
    const llmResponse = await ai.generate({
      prompt: `tell me a joke about ${subject}`,
    });
    return llmResponse.text;
  },
);
```

## Claude on Google Cloud (Vertex AI)

The same plugin can serve Claude from your Google Cloud project instead of
the Anthropic API. Model names don't change (`anthropic/claude-sonnet-5-5`),
so moving between the two is a one-line change.

1. Enable the Claude models you want in
   [Model Garden](https://console.cloud.google.com/vertex-ai/model-garden).
2. Install the Anthropic Vertex SDK next to the plugin:
   `npm install @anthropic-ai/vertex-sdk`.
3. Sign in with Application Default Credentials (locally:
   `gcloud auth application-default login`; on Google Cloud the service
   account is used). The account needs the Vertex AI User role
   (`roles/aiplatform.user`).
4. Pass `backend: googleCloud(...)`:

```typescript
import { genkit } from "genkit";
import { anthropic, googleCloud } from "@genkit-ai/anthropic";

const ai = genkit({
  plugins: [
    anthropic({
      backend: googleCloud({ projectId: "my-project", location: "global" }),
    }),
  ],
});

const { text } = await ai.generate({
  model: anthropic.model("claude-sonnet-5-5"),
  prompt: "Hello from Vertex AI",
});
```

- `projectId` defaults to `GOOGLE_CLOUD_PROJECT`, then `GCLOUD_PROJECT`, then
  the SDK's own lookup (`ANTHROPIC_VERTEX_PROJECT_ID`, then the project of
  your credentials).
- `location` defaults to `GOOGLE_CLOUD_LOCATION`, then `GCLOUD_LOCATION`, then
  `global`. Every project that enables Claude gets quota on the global
  endpoint; regional endpoints (for example `us-east5`) need regional quota.
  If one of these variables is set for other models (for example
  `us-central1` for Gemini), Claude goes there too: pass `location` to
  `googleCloud()` (or use `config.location`) to choose Claude's location.
- `config.location` sends one request to another location, for example
  `config: { location: "us-east5" }`. It's refused without the Google Cloud
  backend.
- Locations (from `googleCloud()`, the environment or `config.location`)
  must look like a Vertex AI location: `global`, `us`, `eu`, or a region
  such as `us-east5`. Malformed values are refused.
- No API key is used: `apiKey` (plugin option or request config) is refused
  with the Google Cloud backend, and `ANTHROPIC_API_KEY` isn't needed.
- Model IDs are sent as written, so Vertex AI's versioned IDs such as
  `claude-sonnet-4-5@20250929` work too.
- The Dev UI lists the Claude models Vertex AI Model Garden offers, which may
  include models your project hasn't enabled. Listing needs the project (set
  `projectId` in `googleCloud()` or `GOOGLE_CLOUD_PROJECT`), which is sent as
  the `x-goog-user-project` header.

### What's different on Google Cloud

Requests and responses are the same as on the Anthropic API (caching,
citations, thinking and effort, tools, the beta API), except:

- Images given by URL are rejected by Vertex AI ("URL sources are not
  supported"). Send them as base64 `data:` URLs, or add the
  `downloadRequestMedia()` middleware from `@genkit-ai/middleware`, which
  downloads them for you:
  `use: [downloadRequestMedia({ maxBytes: 5 * 1024 * 1024 })]`.
- `service_tier` and `inference_geo` aren't accepted in the request config.
- Anthropic's web fetch and code execution tools aren't offered.
- The beta API sends only the task budgets beta header by default (Vertex AI
  requires it for `output_config.task_budget`); the Files API, which the
  plugin also enables by default on the Anthropic API, isn't offered there.
  Betas you list in `config.betas` are sent instead, as given.

## Acknowledgements

This plugin builds on the community work published as
[`genkitx-anthropic`](https://github.com/BloomLabsInc/genkit-plugins/blob/main/plugins/anthropic/README.md)
by Bloom Labs Inc. Their Apache 2.0-licensed implementation provided the
foundation for this maintained package.


## Credits

This plugin is maintained by Google with acknowledgement to the community
contributions from [Bloom Labs Inc](https://github.com/BloomLabsInc).
