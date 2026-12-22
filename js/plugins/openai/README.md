# OpenAI Compatible API plugin for Genkit

**`@genkit-ai/openai`** is a plugin for using OpenAI Compatible APIs with [Genkit](https://genkit.dev).

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

This Genkit plugin allows to use OpenAI models through their official APIs.

Official OpenAI-compatible provider documentation:

- [OpenAI](https://genkit.dev/docs/integrations/openai/)
- [xAI (Grok)](https://genkit.dev/docs/integrations/xai/)
- [DeepSeek](https://genkit.dev/docs/integrations/deepseek/)
- [Mistral](#mistral) (in this README)
- [Other compatible APIs](https://genkit.dev/docs/integrations/openai-compatible/)

## Supported models

This plugin also supports OpenAI models, and custom models from other model providers.

Notes on the OpenAI models:

- Models with an announced shutdown date, and aliases that resolve to such a snapshot (for example `gpt-4o`), have `stage: 'deprecated'` in their model reference info (`openAI.model('gpt-4o').info.stage`). A dated snapshot id (for example `gpt-5-2025-08-07`) gets the stage and capabilities of its alias. Move to a current model before the shutdown date.
- `gpt-5.4` and later, except the no-tools models below, take function tools on Chat Completions only at `reasoning_effort: 'none'`. `gpt-5.4*` and `gpt-5.5` default to `none`. The others do not, so set `reasoning_effort: 'none'` in the config when you pass tools.
- `gpt-6-astra` and `gpt-6.1-sol` do not support function tools on Chat Completions.
- `gpt-5-search-api` does not support function tools or media input.

### Responses-only models

OpenAI serves some models only over its Responses API: `gpt-5.2-pro`, `gpt-5.4-pro`, `gpt-5.5-pro`, `gpt-5.3-codex` (registered at startup), and `gpt-5-pro`, `o3-pro`, `gpt-5-codex`, `gpt-5.1-codex`, `gpt-5.1-codex-mini`, `gpt-5.1-codex-max`, `gpt-5.2-codex`, `codex-mini-latest`, `o1-pro`, `gpt-5.6-cyber` (resolved by name). A dated id such as `o3-pro-2025-06-10` routes like its base. The plugin sends these models to `/v1/responses`:

```ts
const { text } = await ai.generate({
  model: openAI.model('gpt-5.4-pro'),
  prompt: 'Prove there are infinitely many primes.',
  config: { timeout: 600_000 },
});
```

- The `transport` config key selects the API: `'chat_completions'` or `'responses'`. An explicit value always wins. When it is unset, these models use `'responses'` only on OpenAI's own host. Behind a custom base URL (a gateway or proxy) they use `'chat_completions'`.
- `store` defaults to `false`. With `store: false`, the plugin adds `reasoning.encrypted_content` to `include` for catalogued reasoning models (such as `o3`, the `gpt-5` and `gpt-6` reasoning models and the Responses-only models), so reasoning can be sent back on the next turn. For other model ids, including fine-tuned `ft:` ids, it is not added, and reasoning without encrypted content is dropped from the next turn. To keep it for such a model, set `include: ['reasoning.encrypted_content']` in config.
- `strict: true` sends a strict output schema, as on Chat Completions.
- `timeout` (ms) is passed to the OpenAI SDK. Long `pro` runs can need more than the default.
- Genkit tools are sent as function tools with `strict: false`, as on Chat Completions. `toolChoice` is sent as on Chat Completions: `required` becomes `auto` after a tool response.
- Streaming sends text, reasoning summaries and partial tool requests as they arrive. A tool call cut off by the token cap streams its partial chunks, but the final response holds no tool request for it. `o1-pro` and `o3-pro` reject streaming: a streaming request to them gets the whole reply as one chunk.
- `config.tools` takes raw OpenAI built-in tools, sent after the Genkit tools: `config: { tools: [{ type: 'web_search' }] }`. A `function` entry is rejected: declare it as a Genkit tool. An `mcp` entry needs `require_approval: 'never'`: the plugin cannot answer an approval request.

#### Responses API for other OpenAI models

Every OpenAI text model can use either API. Pick one per request, per plugin or per reference:

```ts
// Every model of this plugin instance:
openAI({ transport: 'responses' });

// One reference, pinned (withConfig and withVersion keep the pin, and a
// `transport` in the request config overrides it):
await ai.generate({
  model: openAI.responsesModel('gpt-6-astra'),
  prompt: 'Weather in Paris?',
  tools: [getWeather],
});

// One request (a prompt file can set the same config):
await ai.generate({
  model: openAI.model('gpt-5'),
  prompt: 'Hi.',
  config: { transport: 'responses' },
});
```

- The order is: request config, then the plugin option, then the model default.
- Each model advertises what either API supports. A request that the chosen API cannot serve fails with `INVALID_ARGUMENT` before any call: Responses-only keys (`previousResponseId`, `reasoningSummary`) over Chat Completions, built-in tools in `config.tools` over Chat Completions on OpenAI's own host, or tools on `gpt-5-search-api`, `gpt-6-astra`, `gpt-6.1-sol` and their `-healthcare` variants over Chat Completions on OpenAI's own host.
- `reasoningEffort` and `reasoningSummary` set `reasoning.effort` and `reasoning.summary`, over any raw `reasoning` object. Over Chat Completions, `reasoningEffort` is sent as `reasoning_effort`, over any raw `reasoning_effort`.
- `previousResponseId` chains a request onto a stored response, and `store` defaults to `true`. With `store: false` the request still chains, but the new response is not stored. The request chains onto the configured id. If a model message in the history has that id in `message.metadata.openai.responseId` or `message.metadata.openai.previousResponseId` (the id the response was chained onto), the request instead chains onto the newest model message from that one on that has a `message.metadata.openai.responseId` and `message.metadata.openai.stored` set to `true`, because Genkit reuses the request config on every turn of a tool loop. If none does, it searches the same way from the newest model message with the id as its `responseId`, and chains onto that message if it finds none. The plugin then sends the leading system messages and every message after that model message, including later model messages with no stored response id. Otherwise the plugin sends every message. A stored response older than the configured id is never chained onto, so a configured older id branches the conversation when the history ends at it.
- With `store: true` and no `previousResponseId`, the request chains onto the newest model message with a `message.metadata.openai.responseId` and `message.metadata.openai.stored` set to `true`, and sends the leading system messages and every message after it. Without such a message, it sends every message. The API then uses its stored copy of the earlier turns, so edits to, or removal of, that message and the messages before it (other than leading system messages) are not sent. A chained request fails if the stored response has expired, was deleted, or belongs to another API key or project.

#### History and metadata

Each part made from a Responses API output item keeps that item, without its content, at `part.metadata.openai.item`. When the history goes back to the model, the plugin rebuilds each item from that envelope and the part's current content, so reasoning (with its `encrypted_content`), item ids and fields such as `phase` survive, and edits to text or tool input are sent. A chained request sends only the messages after the chain point.

- Output items with no Genkit equivalent (`web_search_call`, `code_interpreter_call`, `file_search_call`, `mcp_call`, reasoning with no summary, ...) become `custom` parts with the payload `{ openai: { type: '<item type>' } }`. They are replayed as they are and never show in `response.text`. Item types the plugin does not know, such as `compaction`, are replayed as stored too. Input-only items such as `function_call_output`, and items with a role other than `assistant`, are never replayed from a model message: they are dropped with a warning. A `message` item always replays with role `assistant`.
- Message content of a kind other than `output_text` or `refusal` becomes a `custom` part with the payload `{ openai: { type: 'message' } }`, replayed in place.
- `image_generation_call` becomes a `media` part (a data URL). It is sent back to the model only from a message made with `store: true` (`message.metadata.openai.stored`), with its id: the API refers to a generated image by id only and keeps none when `store` is `false`. A chained request does not send it: the API already has it. Use `store: true` for multi-turn image work. If the app replaced the data URL with another URL, the image from a stored message is sent by id only, with `result: null`.
- Citations stay on the text part at `metadata.openai.annotations`.
- The model message carries the response id at `message.metadata.openai.responseId`.
- Items that need an action from the caller (`computer_call`, `local_shell_call`, `shell_call`, `apply_patch_call`, `mcp_approval_request`, `custom_tool_call`) throw `UNIMPLEMENTED`.
- A history made with `store: true` and sent with `store: false` drops reasoning that has no `encrypted_content` and the item ids of that model message, except the id of a generated image.
- Parts from other models, or made by hand, are rebuilt from their Genkit fields with no ids.
- Media in a model message that the API cannot take (any media other than a generated image) is not sent, with a warning: assistant input carries text only.
- One request never sends an item id twice. When an edit splits the parts of one item, the later parts are sent with no id.

## Installation

Install the plugin in your project with your favorite package manager:

- `npm install @genkit-ai/openai`
- `yarn add @genkit-ai/openai`
- `pnpm add @genkit-ai/openai`

## Usage

### Initialize

```typescript
import dotenv from 'dotenv';
import { genkit } from 'genkit';
import { openAI } from '@genkit-ai/openai';

dotenv.config();

const ai = genkit({
  plugins: [openAI({ apiKey: process.env.OPENAI_API_KEY })],
  // specify a default model if not provided in generate params:
  model: openAI.model('gpt-5.5'),
});
```

### Basic examples

The simplest way to generate text is by using the `generate` method:

```typescript
const response = await ai.generate({
  model: openAI.model('gpt-5.5'),
  prompt: 'Tell me a joke.',
});

console.log(response.text);
```

### Structured Outputs

Use `config.strict: true` with an output schema on a model that supports OpenAI Structured Outputs:

```typescript
import { z } from 'genkit';
import { openAI } from '@genkit-ai/openai';

const response = await ai.generate({
  model: openAI.model('gpt-5.5'),
  prompt: 'Extract the answer from the text.',
  output: {
    schema: z.object({
      answer: z.string(),
    }),
  },
  config: {
    strict: true,
  },
});

console.log(response.output);
```

With `strict: true`, Genkit sets `additionalProperties: false` on every object in the schema, so `.strict()` is optional. This applies to any host configured through `openAICompatible`, not only OpenAI. It closes `.passthrough()` objects too, since their JSON Schema can't be told apart from a plain object's. Strict mode still rejects some schemas, such as ones with optional fields (`.optional()`, and `.default()`, which also leaves the field out of `required`) or `z.record`.
See the [Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs).

OpenAI only accepts an object at the root of a schema, so `openAI()` sends any other schema (an array, enum or scalar) as the `value` property of an object and unwraps the reply. `response.output` and the streamed chunks hold the value itself, but `response.raw` is the reply as OpenAI sent it, so its message content is still `{"value": ...}`.

### Multi-modal prompt

```typescript
const response = await ai.generate({
  model: openAI.model('gpt-5.5'),
  prompt: [
    { text: 'What animal is in the photo?' },
    { media: { url: imageUrl } },
  ],
  config: {
    // control of the level of visual detail when processing image embeddings
    // Low detail level also decreases the token usage
    visualDetailLevel: 'low',
  },
});
console.log(response.text);
```

### Text Embeddings

```typescript
import { openAI } from '@genkit-ai/openai';

const embedding = await ai.embed({
  embedder: openAI.embedder('text-embedding-3-small'),
  content: 'Hello world',
});

console.log(embedding);
```

### Within a flow

```typescript
import { z } from 'genkit';

export const jokeFlow = ai.defineFlow(
  {
    name: 'jokeFlow',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (subject) => {
    const llmResponse = await ai.generate({
      prompt: `tell me a joke about ${subject}`,
    });
    return llmResponse.text;
  }
);
```

### Tool use

```typescript
import { z } from 'genkit';

// ...initialize genkit (as shown above)

const createReminder = ai.defineTool(
  {
    name: 'createReminder',
    description: 'Use this to create reminders for things in the future',
    inputSchema: z.object({
      time: z
        .string()
        .describe('ISO timestamp string, e.g. 2024-04-03T12:23:00Z'),
      reminder: z.string().describe('the content of the reminder'),
    }),
    outputSchema: z.number().describe('the ID of the created reminder'),
  },
  (reminder) => Promise.resolve(3)
);

const result = await ai.generate({
  tools: [createReminder],
  prompt: `
  You are a reminder assistant.
  If you create a reminder, describe in text the reminder you created as a response.

  Query: I have a meeting with Anna at 3 for dinner - can you set a reminder for the time?
  `,
});

console.log(result.text);
```

### Request and response mapping

- `maxOutputTokens` is sent as `max_completion_tokens` by the `openAI` and
  `xAI` plugins and as `max_tokens` by the `deepSeek` plugin. DeepSeek's
  `maxTokens` wins over it. `openAICompatible` sends it only when
  `tokenCapField` is set in the plugin options: `max_tokens`, or
  `max_completion_tokens` for OpenAI or Azure OpenAI reasoning models.
  Without `tokenCapField`, it logs a warning and drops `maxOutputTokens`.
- `toolChoice` is sent as `tool_choice` when the request has tools.
  `required` applies to the first turn only: after a tool response it is sent
  as `auto`, so the tool loop can end.
- `openAI` and `openAICompatible` forward raw `max_tokens`,
  `max_completion_tokens` and `tool_choice` keys in `config`. `toolChoice`
  wins over a raw `tool_choice`. `maxOutputTokens` wins over a raw token cap
  key only when `tokenCapField` is set, as it is for `openAI`. `xAI`,
  `deepSeek` and `mistral` drop these raw keys.
- A refusal ends the response with `finishReason: 'blocked'` and the refusal
  text in `finishMessage`. `ai.generate` returns this response with `error`
  set. Call `.throwIfError()` on it to throw a `GenerationBlockedError`.

### Mistral

The `mistral` plugin uses Mistral's OpenAI-compatible API at
`https://api.mistral.ai/v1`. Pass `apiKey` or set the `MISTRAL_API_KEY`
environment variable. Set `baseURL` to go through a proxy.

```typescript
import { genkit } from 'genkit';
import { mistral } from '@genkit-ai/openai/mistral';

const ai = genkit({
  plugins: [mistral()],
});

const response = await ai.generate({
  model: mistral.model('mistral-small-latest'),
  prompt: 'Tell me a joke.',
  config: {
    maxOutputTokens: 256,
    seed: 42,
    safe_prompt: true,
  },
});

const embeddings = await ai.embed({
  embedder: mistral.embedder('codestral-embed', { outputDimension: 256 }),
  content: 'Hello world',
});
```

Mistral rejects request fields it doesn't know, so the plugin sends only
Mistral's own field names:

- `maxOutputTokens` is sent as `max_tokens`, and `seed` as `random_seed`.
- `topK` is refused before the request goes out: Mistral's models reject
  `top_k` sampling.
- `reasoningEffort` is sent as `reasoning_effort`. Allowed values vary by
  model: Mistral Small and Medium take `none` and `high`, Mistral Large 4
  (`mistral-large-latest`) takes `low`, `medium` and `high`.
- `temperature` (0 to 1.5), `topP` (above 0, at most 1) and `seed` (0 or
  more) are checked against Mistral's ranges before the request goes out.
- `toolChoice` (`auto`, `required` or `none`) is sent as `tool_choice`.
  After a tool response, `required` is sent as `auto`.
- These Mistral-only fields are passed through as they are, under Mistral's
  names: `safe_prompt`, `parallel_tool_calls`, `min_tokens`, `prompt_mode`,
  `repetition_penalty`, `prediction`, `guardrails`, `prompt_cache_key`,
  `service_tier` and `metadata`. Some models reject some of them, for example
  Mistral Small rejects `min_tokens` and `repetition_penalty`.
- OpenAI's `user` and `max_completion_tokens`, and any other config the plugin
  doesn't map, are ignored.
- The embedder's `outputDimension` is sent as `output_dimension`. Embeddings are
  always requested as floats.
- Streaming requests don't send `stream_options`.
- An unknown or retired model is reported as `NOT_FOUND`, with Mistral's error
  message. Request validation errors (HTTP 422) are reported as
  `INVALID_ARGUMENT`, with Mistral's `detail`.
- Only image media is sent. Other media, such as inline PDFs, is refused
  before the request goes out: Mistral's chat API only takes uploaded files.

With `reasoningEffort` set, the model's thinking comes back as reasoning parts
(`response.reasoning`), one part per `thinking` chunk, with the chunk's
signature in `metadata.thoughtSignature`. Reasoning from earlier turns is sent
back to Mistral as `thinking` content. Only reasoning parts marked
`metadata.reasoningSource: 'mistral'` (as Mistral's replies are, also in the
Python plugin) are sent back; reasoning from other models in the history is
dropped.

Any model returned by `/v1/models` can be used by name, for example
`mistral.model('ministral-14b-2512')` or `'mistral/ministral-14b-2512'`. When
the plugin lists models (for example in the Developer UI), it reads each
entry's `capabilities`: only chat models are listed, and tool and image
support follow `function_calling` and `vision`. Models outside the known list
never get constrained output, and a model that hasn't been listed is treated as
text only.

### Custom models & other Cloud providers

Use `openAICompatible` from `@genkit-ai/openai` to connect to any OpenAI-compatible endpoint. Without a custom `resolver`, any model under the plugin's namespace (for example `'openrouter/z-ai/glm-4.5-air:free'`) is resolved dynamically. Pass an `initializer` to pre-register models with custom `ModelInfo` or config schemas:

```typescript
import { genkit, z } from 'genkit';
import type { ModelInfo } from 'genkit/model';
import {
  compatOaiModelRef,
  defineCompatOpenAIModel,
  openAICompatible,
} from '@genkit-ai/openai';

const modelInfo: ModelInfo = {
  label: 'OpenRouter - GLM 4.5 Air',
  supports: {
    multiturn: true,
    tools: true,
    media: false,
    systemRole: true,
    output: ['json', 'text'],
  },
};

// Only list config the model actually supports. `z.looseObject` forwards any
// other keys to the Chat Completions request body as-is.
const schema = z.looseObject({
  temperature: z.number().min(0).max(1).optional(),
  topP: z.number().optional(),
  stopSequences: z.array(z.string()).optional(),
});

const ai = genkit({
  plugins: [
    openAICompatible({
      name: 'openrouter',
      apiKey: process.env.OPENROUTER_API_KEY,
      baseURL: 'https://openrouter.ai/api/v1',
      // Also applies to the models the initializer defines with `client`.
      tokenCapField: 'max_tokens',
      async initializer(client) {
        return [
          defineCompatOpenAIModel({
            name: 'z-ai/glm-4.5-air:free',
            client,
            modelRef: compatOaiModelRef({
              name: 'openrouter/z-ai/glm-4.5-air:free',
              info: modelInfo,
              configSchema: schema,
            }),
          }),
        ];
      },
    }),
  ],
});

export const customModelFlow = ai.defineFlow(
  {
    name: 'customModelFlow',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (subject) => {
    const llmResponse = await ai.generate({
      prompt: `tell me a joke about ${subject}`,
      model: compatOaiModelRef({ name: 'openrouter/z-ai/glm-4.5-air:free' }),
    });
    return llmResponse.text;
  }
);
```

## Migrating from 1.x to 2.x

- Requires Genkit 2.x, Node.js 22.12+, and ESM (`"type": "module"`).
- Raw provider payloads are on `response.raw` instead of `response.custom`.
- The package is renamed from `@genkit-ai/compat-oai` to `@genkit-ai/openai`. Install the new package and update every import. The rename does not change action names (such as `openai/gpt-5.5`) or config keys.
- The `/openai` subpath is removed. Import `openAI` from the package root: `import { openAI } from '@genkit-ai/openai'`.
- The default export of the package root is now `openAI` instead of `openAICompatible`. Use the named import for the latter: `import { openAICompatible } from '@genkit-ai/openai'`.
- Use subpath imports for the other built-in providers: `@genkit-ai/openai/xai`, `@genkit-ai/openai/deepseek`, and `@genkit-ai/openai/mistral`.

## Contributing

Want to contribute to the project? That's awesome! Head over to our [Contribution Guidelines](https://github.com/genkit-ai/genkit/blob/main/CONTRIBUTING.md).

## Need help?

- [Genkit Discord](https://genkit.dev/discord)
- [Github Issues](https://github.com/genkit-ai/genkit/issues)

## License

This project is licensed under the [Apache 2.0 License](https://github.com/genkit-ai/genkit/blob/main/LICENSE).

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202%2E0-lightgrey.svg)](https://github.com/genkit-ai/genkit/blob/main/LICENSE)
