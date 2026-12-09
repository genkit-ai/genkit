# Next.js Integration

Demonstrates serving Genkit flows from Next.js App Router route handlers with
`actionHandler` from `genkit/http`, with streaming support.

## Features Demonstrated

| Feature | Flow | Description |
|---------|------|-------------|
| Joke Generation | `tellJoke` | Streaming joke generation via Next.js API route |
| Next.js App Router | `actionHandler()` | `export const POST = actionHandler(flow, { public: true })` in `src/app/api/joke/route.ts` |
| Streaming | `generateStream` | Token-by-token streaming in Next.js |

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
pnpm run dev
```

The Next.js dev server starts on http://localhost:3000.

## Testing This Demo

1. **Test the joke flow** in the browser, or with curl:
   ```bash
   curl http://localhost:3000/api/joke?stream=true \
     -H "Content-Type: application/json" \
     -d '{"data": "knock-knock"}'
   ```

2. **Expected behavior**:
   - Genkit flows work as Next.js API route handlers
   - Streaming responses deliver tokens incrementally
