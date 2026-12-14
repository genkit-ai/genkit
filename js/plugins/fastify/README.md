# Genkit Fastify Plugin

Serves Genkit flows, models and agents from a [Fastify](https://fastify.dev/) app. It's a thin adapter over `genkit/http`: the protocol (body parsing, context providers, streaming, durable streams, errors) is implemented once in `genkit`, and this package bridges Fastify's `request` / `reply` to it.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

See the [official documentation](https://genkit.dev/docs/frameworks/) for more.

## Installation

```bash
npm i @genkit-ai/fastify
```

## Usage

```ts
import { fastifyHandler } from '@genkit-ai/fastify';
import { googleGenAI } from '@genkit-ai/google-genai';
import Fastify from 'fastify';
import { genkit, z } from 'genkit';

const ai = genkit({ plugins: [googleGenAI()] });

const storyFlow = ai.defineFlow(
  { name: 'story', inputSchema: z.string(), streamSchema: z.string() },
  async (topic, { sendChunk }) => {
    const { stream, response } = ai.generateStream({
      model: googleGenAI.model('gemini-flash-latest'),
      prompt: `Write a short story about ${topic}`,
    });
    for await (const chunk of stream) sendChunk(chunk.text);
    return (await response).text;
  }
);

const app = Fastify();

// A single action on its own route.
app.post('/story', fastifyHandler(storyFlow, { public: true }));

await app.listen({ port: 8080 });
```

Every route has to say who may call it: pass a `contextProvider`, or opt out explicitly with `public: true`. Leaving both out is a type error (and a throw for plain JS callers).

Call it with the Genkit client:

```ts
import { streamFlow } from 'genkit/beta/client';

const { stream, output } = streamFlow<string, string>({
  url: 'http://localhost:8080/story',
  input: 'a lighthouse',
});
for await (const chunk of stream) process.stdout.write(chunk);
console.log(await output);
```

### Auth with context providers

```ts
import { UserFacingError } from 'genkit';
import type { ContextProvider } from 'genkit/context';

const bearerAuth: ContextProvider<{ auth: { userId: string } }> = async ({
  headers,
}) => {
  const userId = await verifyToken(headers['authorization']);
  if (!userId) throw new UserFacingError('UNAUTHENTICATED', 'Sign in first'); // 401
  return { auth: { userId } };
};

app.post('/story', fastifyHandler(storyFlow, { contextProvider: bearerAuth }));
```

The returned context is available to the flow as `context.auth`.

### Many actions and agents with a router

Build a `genkitRouter` and mount it on a wildcard route. Fastify keeps the full URL, so give the router a `basePath` that matches the route prefix. `addAgent` is beta, so this example imports the router from `genkit/beta/http`; for flows and models only, `genkit/http` works the same way:

```ts
import { genkitRouter } from 'genkit/beta/http';

const api = genkitRouter({ basePath: '/api', contextProvider: bearerAuth })
  .add(helloFlow, { public: true }) // POST /api/hello
  .add(storyFlow) // POST /api/story (bearerAuth)
  .addAgent(weatherAgent); // /api/weatherAgent and its companion routes

app.all('/api/*', fastifyHandler(api));
```

Paths the router doesn't serve go to Fastify's not-found handler.

### Durable streams

Pass a `StreamManager` so clients can reconnect to an in-flight stream with `x-genkit-stream-id`:

```ts
import { InMemoryStreamManager } from 'genkit/beta';

app.post(
  '/story',
  fastifyHandler(storyFlow, {
    contextProvider: bearerAuth,
    streamManager: new InMemoryStreamManager(),
  })
);
```

### Notes

- Headers set by hooks (for example `@fastify/cors`) are kept on both regular and streaming responses.
- Streaming responses take over the socket (`reply.hijack()`) so headers reach the client before the first chunk; `onSend` / `onResponse` hooks don't run for them.
- A client disconnect aborts the action.

## Migrating to Genkit 2.x

- `genkitFastify` and `withFlowOptions` were removed. Mount a single action with `fastifyHandler(flow, { contextProvider })` (or `{ public: true }`), or mount multiple flows and agents with `fastifyHandler(genkitRouter(...))`.
- Every route requires an explicit `contextProvider` or `public: true`.
- Requires Genkit 2.x, Fastify 5, Node.js 22.12+, and ESM.

The sources for this package are in the main [Genkit](https://github.com/genkit-ai/genkit) repo. Please file issues and pull requests against that repo.

Usage information and reference details can be found in [Genkit documentation](https://genkit.dev/docs/get-started).

License: Apache 2.0
