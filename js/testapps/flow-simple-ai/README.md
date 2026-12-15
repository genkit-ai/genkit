# Flow + AI Kitchen Sink

A test app for Genkit's core generate features: one flow per feature, run by
hand in the Dev UI. The model is Gemini on the Gemini Developer API
(`googleGenAI({ enterprise: false })`); the flows are about Genkit, not the
model.

## Features Demonstrated

| Feature | Flows |
|---------|-------|
| Generation | `jokeFlow` (model name as input) |
| Streaming | `streamText` (`generateStream`), `streamTextWithOnChunk` (`onChunk`), `streamFromCustomModel` |
| Structured output | `streamJsonFlow`, `jokeWithOutputFlow`, `simpleDataExtractor`, `geminiEnum` |
| Output formats | `formatJson`, `formatJsonManualSchema`, `testArray`, `arrayStreamTester`, `formatEnum`, `formatJsonl` |
| Tools | `toolCaller`, `toolTester`, `jokeWithToolsFlow`, `dynamicToolCaller`, `forcedToolCaller` (`toolChoice: 'required'` with an exit tool), `toolCallerCharacterGenerator` (`returnToolRequests`), `math` (plugin tools) |
| Interrupts | `transferFlowWithRestart`, `transferFlowManual` |
| Error handling | `toolFailureRetry` (checks `res.error` and sends `res.messages` again); every other flow throws `error` directly or calls `throwIfError()` |
| Multimodal input | `multimodalFlow` (image URL), `youtube`, `fileApi` (Files API upload) |
| Media generation | `imageGeneration`, `imageGenerationStreaming`, `audioSimple`, `audioMultipleSpeakers`, `meme-of-the-day`, `photo-move` |
| Reasoning | `reasoning` |
| Google Search | `googleSearch` (`config.tools`), `googleSearch-config-field` |
| Embeddings and RAG | `embed`, `searchDestinations` (Firestore vector search) |
| Prompts | `dotpromptContext` (`prompts/dotpromptContext.prompt`); `prompts/TellJoke.prompt` runs from the Dev UI |
| Resources | `resource` |
| Middleware and custom models | `blockingMiddleware`, `contextCompression` |
| Cancellation | `abort-signal` |
| Other | `echo` (no model) |

The `filesystem`, `skills` and `toolApproval` middleware plugins are
registered so they can be picked in the Dev UI's model runner.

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
pnpm run genkit:dev
```

Or:

```bash
pnpm start
```

## Testing This Demo

1. **Open DevUI** at http://localhost:4000

2. **Test basic flows**:
   - [ ] `jokeFlow` — Joke generation (input: `{"modelName": "googlegenai/gemini-4-carbon", "subject": "cats"}`)
   - [ ] `streamText` — Streaming response
   - [ ] `streamJsonFlow` — Streaming JSON (RPG characters)

3. **Test structured output**:
   - [ ] `jokeWithOutputFlow`: JSON output with schema

4. **Test tools**:
   - [ ] `toolTester`: Tool-assisted joke generation
   - [ ] `dynamicToolCaller`: Gablorken calculator (a tool defined at runtime)

5. **Test multimodal + RAG**:
   - [ ] `multimodalFlow`: Image description
   - [ ] `searchDestinations`: retrieval-augmented generation (needs a Firestore `destinations` collection with a vector index on `embedding`)

6. **Expected behavior**:
   - All flows complete without errors, except `blockingMiddleware`
     (blocked response); `forcedToolCaller` ends with an interrupt (its exit
     tool); `abort-signal` returns the aborted response;
     `toolFailureRetry` returns `attempts: 2`
   - Streaming shows incremental output
   - Structured output matches Zod schemas
   - Tools are called and responses integrated
