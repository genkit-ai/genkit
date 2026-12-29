# Genkit

Genkit is a framework for building AI-powered applications. It provides open source libraries for Node.js and Go, along with tools to help you debug and iterate quickly.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

## Quick Start

> **Requirements:** Genkit 2.x requires **Node.js 22.12+** and is **ESM-only** (`"type": "module"` in `package.json`). `zod` (`^4.2.0`) is a peer dependency (Genkit also accepts a library that implements both [Standard Schema](https://standardschema.dev/) and Standard JSON Schema, such as ArkType).

Install the following Genkit dependencies to use Genkit in your project:

- `genkit` - Genkit core capabilities.
- `zod` - Schema validation (peer dependency, v4).
- A model plugin, e.g. `@genkit-ai/google-genai` for Google Gemini models.

```posix-terminal
npm install genkit zod @genkit-ai/google-genai
```

Set up your API key:

```posix-terminal
export GEMINI_API_KEY=your-api-key
```

Make your first request:

```ts
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({ plugins: [googleGenAI()] });

const { text } = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Why is Genkit awesome?',
});

console.log(text);
```

## Key Features

### Structured Output

Generate strongly-typed, schema-validated output using Zod v4 (or another library that implements Standard Schema and Standard JSON Schema):

```ts
import { genkit, z } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({ plugins: [googleGenAI()] });

const RecipeSchema = z.object({
  title: z.string(),
  ingredients: z.array(z.string()),
  instructions: z.array(z.string()),
});

const { output } = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Invent a new pasta recipe',
  output: { schema: RecipeSchema },
});

console.log(output?.title); // fully typed
```

### Streaming

Stream responses in real time with `generateStream`:

```ts
const { response, stream } = ai.generateStream({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Write a short story about a robot',
});

for await (const chunk of stream) {
  process.stdout.write(chunk.text);
}
```

### Tools (Function Calling)

Define tools that models can call automatically to access external data or perform actions:

```ts
const getWeather = ai.defineTool(
  {
    name: 'getWeather',
    description: 'Gets the current weather for a given city',
    inputSchema: z.object({ city: z.string() }),
    outputSchema: z.object({ temperature: z.number(), condition: z.string() }),
  },
  async ({ city }) => {
    // your implementation here
    return { temperature: 72, condition: 'sunny' };
  }
);

const { text } = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'What should I wear in Tokyo today?',
  tools: [getWeather],
});
```

Once the request has resolved, a failed generation resolves with the failure on `res.error` instead of throwing. When the loop failed (`finishReason` `failed`) or was stopped (`aborted`), `res.messages` is the conversation up to the last finished tool round, so you can send it again:

```ts
const opts = {
  model: googleGenAI.model('gemini-flash-latest'),
  tools: [getWeather],
};
let res = await ai.generate({
  ...opts,
  prompt: 'What should I wear in Tokyo today?',
});
if (res.finishReason === 'failed' || res.finishReason === 'aborted') {
  // res.error says what broke. res.messages already includes the prompt;
  // retry from the last completed tool round.
  res = await ai.generate({ ...opts, messages: res.messages });
}
```

If you would rather throw on failure, call `throwIfError()`:

```ts
const { text } = (
  await ai.generate({
    model: googleGenAI.model('gemini-flash-latest'),
    prompt: 'What should I wear in Tokyo today?',
    tools: [getWeather],
  })
).throwIfError();
```

Other failures are not for sending again as they are: a blocked response and structured output that does not match the schema keep the model's own reply beside `res.error` (with `res.output` set to `null`). A restarted tool that interrupts again reports `interrupted` with no error, which you answer with `resume`. An unknown model or tool, invalid options, and a middleware `generate` hook that fails before the first turn still throw, since there is no response to return. A failing `model` hook counts as a failed model call: it resolves with `finishReason: 'failed'` and `res.error`, on the first turn too.

By default, errors thrown by tools during generation are caught and returned to the model as a tool response (`{ error: message }` with `metadata: { isError: true }`, checked with `isToolError(part)`) so the model can recover or adapt, while the tool span still records the error in traces. Pass `failOnToolError: true` to fail the turn with `finishReason: 'failed'` instead.

### Interrupts (Human-in-the-Loop)

> **Beta feature:** Interrupts require importing from `genkit/beta` instead of `genkit`:
>
> ```ts
> import { genkit } from 'genkit/beta';
> ```

Interrupts pause model processing and return control to the caller, enabling human-in-the-loop workflows. There are two patterns:

#### Basic Interrupts

Use `defineInterrupt` to create a tool that always pauses. The caller provides a response with `.respond()`:

```ts
const confirmAction = ai.defineInterrupt({
  name: 'confirmAction',
  description: 'Confirm an action with the user before proceeding',
  inputSchema: z.object({ action: z.string(), reason: z.string() }),
  outputSchema: z.object({ approved: z.boolean() }),
});

let response = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Book a table for 2 at 7pm tonight',
  tools: [confirmAction],
});

// The model triggered an interrupt - get user approval
if (response.interrupts.length) {
  const interrupt = response.interrupts[0];
  console.log(interrupt.toolRequest.input); // { action: '...', reason: '...' }

  // Resume with the user's response (bypasses tool execution)
  response = await ai.generate({
    model: googleGenAI.model('gemini-flash-latest'),
    messages: response.messages,
    tools: [confirmAction],
    resume: {
      respond: confirmAction.respond(interrupt, { approved: true }),
    },
  });
}
```

#### Restartable Tools

Regular tools can conditionally interrupt using `interrupt()` and be re-executed with `.restart()`. The `resumed` flag lets the tool know it's been approved:

```ts
const sendEmail = ai.defineTool(
  {
    name: 'sendEmail',
    description: 'Sends an email',
    inputSchema: z.object({ to: z.string(), body: z.string() }),
    outputSchema: z.object({ sent: z.boolean() }),
  },
  async (input, { interrupt, resumed }) => {
    if (!resumed) {
      interrupt({ message: `Send email to ${input.to}?` });
    }
    // Approved - proceed with sending
    return { sent: true };
  }
);

let response = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Send a hello email to alice@example.com',
  tools: [sendEmail],
});

if (response.interrupts.length) {
  const interrupt = response.interrupts[0];
  // Restart re-executes the tool, this time with resumed=true
  response = await ai.generate({
    model: googleGenAI.model('gemini-flash-latest'),
    messages: response.messages,
    tools: [sendEmail],
    resume: { restart: [sendEmail.restart(interrupt)] },
  });
}
```

A restart can be retried (a double click, a retried HTTP request), which would run the tool's side effect twice. `toolRequest.ref` is the model's tool call id and stays the same across restarts of the same call, so use it to dedupe:

```ts
const sendEmail = ai.defineTool(
  {
    name: 'sendEmail',
    description: 'Sends an email',
    inputSchema: z.object({ to: z.string(), body: z.string() }),
    outputSchema: z.object({ sent: z.boolean() }),
  },
  async (input, { interrupt, resumed, toolRequest, context }) => {
    if (!resumed) {
      interrupt({ message: `Send email to ${input.to}?` });
    }
    // Refs are only unique within a conversation, and some providers send
    // none, so scope the key to the conversation and decide what a missing
    // ref means for you. `conversationId` is whatever id your app passes in
    // `context` on `ai.generate()`.
    if (!toolRequest?.ref || !context.conversationId) {
      throw new Error('cannot dedupe without a conversationId and ref');
    }
    const key = `${context.conversationId}:${toolRequest.ref}`;
    // `outbox` is your own store: it sends once per key and returns the
    // stored result on a repeat.
    return await outbox.sendOnce(key, input);
  }
);
```

The `toolApproval` middleware from `@genkit-ai/middleware` automates this pattern, interrupting any tool not in an approved list:

```ts
import { toolApproval } from '@genkit-ai/middleware';
import { restartTool } from 'genkit';

let response = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Send a hello email to alice@example.com',
  tools: [sendEmail, readInbox],
  use: [toolApproval({ approved: ['readInbox'] })], // sendEmail not approved
});

// sendEmail was interrupted - get user approval, then restart
if (response.interrupts.length) {
  response = await ai.generate({
    model: googleGenAI.model('gemini-flash-latest'),
    messages: response.messages,
    tools: [sendEmail, readInbox],
    resume: {
      restart: response.interrupts.map((i) =>
        restartTool(i, { toolApproved: true })
      ),
    },
    use: [toolApproval({ approved: ['readInbox'] })],
  });
}
```

### Prompts (Dotprompt)

Manage prompts as code with embedded schemas, model configuration, and Handlebars templating:

```
---
model: googlegenai/gemini-flash-latest
input:
  schema:
    topic: string
output:
  schema:
    title: string
    summary: string
---
Write a blog post about {{topic}}.
```

```ts
const blogPrompt = ai.prompt('blog');
const { output } = await blogPrompt({ topic: 'AI safety' });
```

### Flows

Build strongly typed, fully observable workflows that can be served as APIs and accessed from the client:

```ts
import { genkit, z } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
  model: googleGenAI.model('gemini-flash-latest'),
});

const RecipeSchema = z.object({
  title: z.string(),
  ingredients: z.array(z.string()),
  instructions: z.array(z.string()),
});

export const recipeFlow = ai.defineFlow(
  {
    name: 'recipeFlow',
    inputSchema: z.object({ ingredient: z.string() }),
    outputSchema: RecipeSchema,
  },
  async (input) => {
    const { output } = await ai.generate({
      prompt: `Create a recipe using ${input.ingredient}`,
      output: { schema: RecipeSchema },
    });
    if (!output) throw new Error('Failed to generate recipe');
    return output;
  }
);
```

Serve flows as an API:

```ts
import { genkitRouter } from 'genkit/http';
import { serve } from 'genkit/http/node';

// Every route needs a contextProvider (for auth) or an explicit public: true.
const api = genkitRouter().add(recipeFlow, { public: true });

await serve(api); // 0.0.0.0:$PORT, falls back to 3400
```

The handlers are fetch-native (`Request` in, `Response` out), so they also plug
into Next.js route handlers, Hono, Bun, Deno and Workers as is
(`export const POST = api.fetch`), and into Express via `toNodeHandler(api)`.

Access from the client:

```ts
import { streamFlow } from 'genkit/beta/client';

const { stream } = streamFlow({
  url: 'http://localhost:3400/recipeFlow',
  input: { ingredient: 'avocado' },
});

for await (const chunk of stream) {
  console.log(chunk);
}
```

### Agents

> **Beta feature:** Agents require importing from `genkit/beta` instead of `genkit`:
>
> ```ts
> import { genkit } from 'genkit/beta';
> ```

Agents are stateful, multi-turn conversations built on top of prompts and tools. `defineAgent` bundles a system prompt, tools, and (optionally) a session store into a single ergonomic chat API. A `chat` carries state across turns automatically, so you don't have to thread message history by hand:

```ts
import { genkit, z, FileSessionStore } from 'genkit/beta';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
  model: googleGenAI.model('gemini-flash-latest'),
});

const getWeather = ai.defineTool(
  {
    name: 'getWeather',
    description: 'Get the current weather for a given location.',
    inputSchema: z.object({ location: z.string() }),
    outputSchema: z.object({ weather: z.string() }),
  },
  async ({ location }) => ({ weather: `Sunny in ${location}` })
);

const weatherAgent = ai.defineAgent({
  name: 'weatherAgent',
  system: 'You are a helpful weather assistant. Use the getWeather tool.',
  tools: [getWeather],
  // Optional: persist each turn as a resumable snapshot.
  store: new FileSessionStore('./.snapshots'),
});

const chat = weatherAgent.chat();

// First turn (streaming).
const turn = chat.sendStream('What is the weather in London?');
for await (const chunk of turn.stream) {
  process.stdout.write(chunk.text ?? '');
}
await turn.response;

// Follow-up turn reuses the same chat - state is carried automatically.
const res = await chat.send('Now say that in French');
console.log(res.text);
```

A turn that fails keeps the tool rounds it completed: the conversation as it stood at the last turn seam persists as a `failed` snapshot carrying the error, and the `AgentError` names it. A run you stop (aborting the signal you passed to `send`, calling `abort()` on a background task, or reaching the `maxTurns` limit you set) persists an `aborted` snapshot the same way. Both resume like any other snapshot, and an input with no payload runs the turn again on the committed messages, so tool calls that already succeeded are not repeated:

```ts
try {
  await chat.send('Book the full itinerary.');
} catch (err) {
  if (err instanceof AgentError) {
    // The chat already adopted the failed snapshot; re-attempt the turn once.
    await chat.send({});
  }
}
```

Whether a failure is worth another attempt is yours to decide; the framework records the error and leaves the snapshot resumable either way. `err.status` is the model's own status for a model error, and `INTERNAL` for a failed tool whatever the tool threw. Custom agents opt in by throwing `CommittedTurnError`; a bare error rolls the turn back to the previous snapshot. A custom agent that commits failures also has to handle the input with no message or resume that re-attempts a turn, since the runner hands it over as it is.

Agents can be served over HTTP and accessed from the client with `remoteAgent`, which returns the exact same chat API as the server:

```ts
import { remoteAgent } from 'genkit/beta/client';

const AGENT_URL = 'YOUR_AGENT_URL';
const agent = remoteAgent({ url: AGENT_URL });
const chat = agent.chat();
const res = await chat.send('Weather in Tokyo?');
console.log(res.text);
```

On the server, `addAgent` mounts the agent at `url` along with the companion routes its session store supports, so `remoteAgent` can read, wait for, and stop background tasks. Like agents, `addAgent` is beta, so it comes from `genkit/beta/http` (a superset of `genkit/http`):

```ts
import { genkitRouter } from 'genkit/beta/http';

// One context provider covers the turn and all companion routes.
const api = genkitRouter({ basePath: '/api', contextProvider: auth }).addAgent(weatherAgent);
// POST /api/weatherAgent, /api/weatherAgent/getSnapshot, /waitForSnapshot, /abort
```

Without the `waitForSnapshot` route, `remoteAgent` polls `getSnapshot` instead.

Learn more in the [Agents documentation](https://genkit.dev/docs/js/agents/overview/).

## Middleware

Core generate middleware (`retry`, `foldToolResponseContent`, `simulateConstrainedGeneration`) and the `generateMiddleware` authoring helper live in `genkit/middleware`.

The [`@genkit-ai/middleware`](https://www.npmjs.com/package/@genkit-ai/middleware) package provides additional ready-made middleware for model execution, tools, and agentic workflows:

- **`retry`** - Automatically retry failed requests with exponential backoff (also exported from `genkit/middleware`).
- **`fallback`** - Fall back to alternative models on specific error statuses.
- **`downloadRequestMedia`** - Download HTTP(S) media URLs inline before sending them to models that require inline media.
- **`toolApproval`** - Restrict tool execution to an approved list, interrupting unapproved calls for review.
- **`contextCompression`** - Compress long conversation histories via truncation, deduplication, and summarization.
- **`filesystem`** - Give the model sandboxed read/write access to a directory on the filesystem.
- **`skills`** - Scan for skill definitions and inject them as available tools.
- **`agents`** - Delegate to sub-agents by exposing each as a dedicated delegation tool.
- **`artifacts`** - Give the model tools to read, create, and update session artifacts.

```posix-terminal
npm install @genkit-ai/middleware
```

```ts
import { retry } from 'genkit/middleware';

const { text } = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Why is Genkit awesome?',
  use: [
    retry({
      maxRetries: 3,
      initialDelayMs: 1000,
      backoffFactor: 2,
    }),
  ],
});
```

## Developer Tools

Genkit comes with a powerful CLI and Developer UI for locally testing, debugging, and iterating on your AI features:

```posix-terminal
npx genkit start -- npx tsx src/index.ts
```

The Developer UI lets you visually test flows, inspect traces, and experiment with prompts - all in your browser.

## Plugins

Genkit supports a growing ecosystem of plugins for model providers, frameworks, middleware, and observability:

| Category | Plugins |
|---|---|
| **Models** | `@genkit-ai/google-genai`, `@genkit-ai/vertexai` (Model Garden), `@genkit-ai/openai`, `@genkit-ai/anthropic`, `genkitx-ollama` |
| **HTTP & Cloud** | Built-in `genkit/http`, `@genkit-ai/fastify`, `@genkit-ai/firebase` |
| **Middleware & UI** | `@genkit-ai/middleware`, `@genkit-ai/a2ui`, `@genkit-ai/vercel-ai` |
| **Protocols** | `@genkit-ai/mcp` |
| **Observability & Safety** | `@genkit-ai/otel`, `@genkit-ai/google-cloud` |

Browse all plugins: [npmjs.com/search?q=keywords:genkit-plugin](https://www.npmjs.com/search?q=keywords:genkit-plugin)

## Deployment

Genkit flows and agents can be deployed anywhere Node.js or Fetch-standard runtimes run:

- **Fetch / Node / Express / Next.js** - Built-in `genkit/http` (`genkitRouter`, `actionHandler`) and `genkit/http/node` (`serve`, `toNodeHandler`). See [Deploy to Node.js](https://genkit.dev/docs/js/deployment/any-platform/).
- **Fastify** - `@genkit-ai/fastify` (`fastifyHandler`).
- **Firebase** - [Deploy to Firebase](https://genkit.dev/docs/js/deployment/firebase/).
- **Cloud Run** - [Deploy to Cloud Run](https://genkit.dev/docs/js/deployment/cloud-run/).

## Migrating from 1.x to 2.x

Key breaking changes when upgrading from Genkit 1.x:

- **Node.js 22.12+ and ESM-only:** All Genkit JS packages now require Node.js 22.12 or later and ship ES modules only (no CommonJS builds).
- **Zod v4 peer dependency & Standard Schema:** `zod` (`^4.2.0`) is now a peer dependency of `genkit`, so install `zod` alongside `genkit` (`npm install genkit zod`). Schemas also accept a library that implements both [Standard Schema](https://standardschema.dev/) and Standard JSON Schema, such as ArkType (the JSON Schema half is what models and tooling are sent, so a validation-only library is rejected), and actions parse inputs and outputs through the schema.
- **Consolidated `genkit` package:** `@genkit-ai/core` and `@genkit-ai/ai` have been merged into `genkit`. Replace `@genkit-ai/core/*` and `@genkit-ai/ai/*` imports with `genkit` and its subpaths (`genkit/model`, `genkit/plugin`, `genkit/registry`, `genkit/middleware`, `genkit/tracing`, `genkit/context`, `genkit/http`, `genkit/schema`, `genkit/tool`).
- **Unified `googleGenAI` plugin:** In `@genkit-ai/google-genai`, use `googleGenAI()` (or `googleGenAI({ enterprise: true })` for Gemini Enterprise Agent Platform / Vertex AI). `googleAI()` and `vertexAI()` remain available as deprecated aliases.
- **OpenAI plugin renamed:** `@genkit-ai/compat-oai` is now `@genkit-ai/openai`. Import `openAI` from the package root; the `/openai` subpath was removed. See the [plugin README](https://github.com/genkit-ai/genkit/blob/main/js/plugins/openai/README.md#migrating-from-1x-to-2x).
- **Options-only `generate` / `generateStream`:** String shorthand (`ai.generate('hello')`) was removed; always pass an options object (`ai.generate({ prompt: 'hello' })`).
- **Generation errors returned on response:** Failed generations resolve with `res.error` and `res.finishReason` (`'failed'`, `'aborted'`, or `'blocked'`) instead of throwing. Call `(await ai.generate(...)).throwIfError()` for throw-on-error behavior.
- **Tool errors soft-fail by default:** Errors thrown by tools during generation are caught and returned to the model as tool error responses so the model can recover. Pass `failOnToolError: true` on `generate` to fail the turn with `finishReason: 'failed'` instead.
- **Calling a tool directly returns an envelope:** `await myTool(input)` resolves with `{ output, content?, metadata? }` instead of the bare output. Read `.output` where 1.x code used the result as is.
- **Response fields:** `response.custom` was replaced by `response.raw`, and `response.metadata` was added.
- **Background models & operation handles:** Long-running models require explicit `background: true` on `ai.generate(...)` and return an `OperationHandle` with `.wait()`, `.check()`, `.cancel()`, and `ai.operation(saved)` for cross-process resumption.
- **Built-in HTTP handlers:** `@genkit-ai/express` and `@genkit-ai/next` were removed. Use `genkit/http` (`actionHandler`, `genkitRouter`), `genkit/http/node` (`serve`, `toNodeHandler`), and `genkit/beta/http` (`genkitRouter` with `.addAgent()`). Routes require a `contextProvider` or explicit `public: true`.
- **OpenTelemetry via `@genkit-ai/otel`:** OpenTelemetry was removed from core, and `enableFirebaseTelemetry()` / `enableGoogleCloudTelemetry()` were removed. Configure your OTel SDK and call `configureInstrumentation(new GenAiInstrumentation())` from `genkit/tracing` and `@genkit-ai/otel`.
- **Unified generate middleware & plugin API:** Use `generateMiddleware` from `genkit/middleware` (legacy `ModelMiddleware` and action-level middleware were removed) and `genkitPlugin({ name, init, resolve, list, middleware })` from `genkit/plugin`.
- **Removed legacy APIs:** Retrievers, indexers, rerankers, vector store plugins, evaluators, `docs` / `augmentWithContext`, `ExecutablePrompt.asTool()`, `genkitx-langchain`, and the old `Chat` API (use `defineAgent` from `genkit/beta`) were removed. Flow functions now receive a plain `{ sendChunk, context, ... }` argument object instead of a callable side-channel function.

## Next Steps

- [Developer tools](https://genkit.dev/docs/js/devtools/): Set up and use Genkit's CLI and developer UI.
- [Generating content](https://genkit.dev/docs/js/models/): Use Genkit's unified generation API.
- [Building agents](https://genkit.dev/docs/js/agents/overview/): Build stateful, multi-turn agents.
- [Creating flows](https://genkit.dev/docs/js/flows/): Build observable workflows with rich debugging.
- [Managing prompts](https://genkit.dev/docs/js/dotprompt/): Manage prompts and configuration as code.

Learn more at [genkit.dev](https://genkit.dev)

License: Apache 2.0
