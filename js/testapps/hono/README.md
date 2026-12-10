# Genkit + Hono

This sample runs a [Hono](https://hono.dev) server and exposes Genkit flows and a model over HTTP with `genkitRouter` and `actionHandler` from `genkit/http`. They use the Web API `Request`/`Response`, so the same code can run on Node, Cloudflare Workers, Deno, or Bun.

## Setup

1. Set `GEMINI_API_KEY`.
2. Install and build:

   ```bash
   pnpm install
   pnpm run build
   ```

3. Start the server:

   ```bash
   pnpm start
   ```

   Or run with Genkit Dev UI:

   ```bash
   pnpm run genkit:dev
   ```

   By default the server listens on http://localhost:3780.

## Usage

- **GET /**: info and the list of mounted routes.
- **POST /api/hello**: flow with string input. Body: `{ "data": "World" }`.
- **POST /api/greeting**: flow with object input. Body: `{ "data": { "name": "Alice" } }`.
- **POST /api/streaming**: streaming flow. Body: `{ "data": { "prompt": "Say hi in 3 words" } }`. Use `Accept: text/event-stream` or `?stream=true` to stream.
- **POST /api/secureGreeting**: same as greeting but requires auth. Header: `Authorization: Bearer open-sesame`.
- **POST /models/gemini-flash**: the Gemini model as a single action (for `genkit/beta/client` callers), also behind auth.

Example:

```bash
curl -X POST http://localhost:3780/api/hello \
  -H "Content-Type: application/json" \
  -d '{"data": "Hono"}'

# With auth (secureGreeting):
curl -X POST http://localhost:3780/api/secureGreeting \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer open-sesame" \
  -d '{"data": {"name": "Alice"}}'
```

## How it works

```ts
import { actionHandler, genkitRouter } from 'genkit/http';

// Every route is either public or names a context provider.
const api = genkitRouter({ basePath: '/api' })
  .add(helloFlow, { public: true })
  .add(secureGreetingFlow, { contextProvider: authContextProvider });

app.all('/api/*', (c) => api.fetch(c.req.raw));

// A single action on its own route
const flashHandler = actionHandler(flash, { contextProvider: authContextProvider });
app.post('/models/gemini-flash', (c) => flashHandler(c.req.raw));
```

Routes are `POST <path>` with body `{ "data": <input> }`, matching the [Genkit callable protocol](https://firebase.google.com/docs/genkit/reference/js/client).
