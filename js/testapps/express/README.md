# Express Integration

Demonstrates serving Genkit flows from an Express.js server with `genkit/http`
and `toNodeHandler` from `genkit/http/node`, including authentication context
and streaming responses.

## Features Demonstrated

| Feature | Endpoint | Description |
|---------|----------|-------------|
| Router as middleware | `POST /jokeFlow` | `genkitRouter` with a default context provider, mounted with `app.use(toNodeHandler(api))` |
| Single action route | `POST /jokeHandler` | `actionHandler` on its own Express route; the flow checks the user itself |
| Direct flow invocation | `GET /jokeWithFlow` | Call a flow directly from a route handler |
| Raw streaming | `GET /jokeStream` | Chunked transfer encoding with `ai.generate` |
| Auth context | `Authorization` header | Token-based auth with context validation |
| Context providers | `auth()` factory | Reusable auth context provider pattern |

## Setup

### Prerequisites

- **Node.js** (v18 or higher)
- **pnpm** package manager

### API Keys

```bash
export GEMINI_API_KEY='<your-api-key>'
```

### Build and Install

From the repo root:

```bash
pnpm install
pnpm run setup
```

## Run the Sample

```bash
pnpm build && pnpm start
```

The Express server starts on port `5000` (or `$PORT`).

## Testing This Demo

1. **Test with auth** (requires `Authorization: open sesame` header):
   ```bash
   curl http://localhost:5000/jokeFlow?stream=true \
     -d '{"data": "banana"}' \
     -H "Content-Type: application/json" \
     -H "Authorization: open sesame"
   ```

2. **Test the single action route** (the flow rejects anyone but `open sesame`):
   ```bash
   curl http://localhost:5000/jokeHandler?stream=true \
     -d '{"data": "banana"}' \
     -H "Content-Type: application/json"
   ```

3. **Test direct flow invocation**:
   ```bash
   curl "http://localhost:5000/jokeWithFlow?subject=banana"
   ```

4. **Test raw streaming**:
   ```bash
   curl "http://localhost:5000/jokeStream?subject=banana"
   ```

5. **Expected behavior**:
   - Authenticated requests (`open sesame`) succeed
   - Unauthenticated requests return `PERMISSION_DENIED`
   - Streaming endpoints deliver text incrementally
   - `?stream=true` (or `Accept: text/event-stream`) streams Genkit routes as SSE
