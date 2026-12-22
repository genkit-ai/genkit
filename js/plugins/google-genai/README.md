# Google GenAI plugin for Genkit

This plugin provides a unified interface to connect with Google's generative AI models through both the **Gemini Developer API** and the **Gemini Enterprise Agent Platform** (formerly Vertex AI).

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

> **Note on Naming:** In April 2026, Google Cloud rebranded Vertex AI to the **Gemini Enterprise Agent Platform**. The unified `googleGenAI()` plugin targets the Gemini Developer API by default and the Gemini Enterprise Agent Platform when `enterprise: true` (or `GOOGLE_GENAI_USE_ENTERPRISE=true`) is set. The legacy `googleAI()` and `vertexAI()` plugins remain exported as deprecated aliases.

Official documentation:

- [Genkit + Gemini API](https://genkit.dev/docs/integrations/google-genai/)
- [Genkit + Gemini Enterprise Agent Platform](https://genkit.dev/docs/integrations/vertex-ai/)

## Installation

```bash
npm i --save @genkit-ai/google-genai
```

## Configuration

Use `googleGenAI()` for both backends. Actions are registered under the `googlegenai/...` namespace, so you can switch between the Gemini Developer API and the Gemini Enterprise Agent Platform without changing model references in your code:

- **Gemini Developer API (default):** `googleGenAI()` (or `googleGenAI({ enterprise: false })`). Uses API key authentication.
- **Gemini Enterprise Agent Platform:** `googleGenAI({ enterprise: true })` (or set `GOOGLE_GENAI_USE_ENTERPRISE=true`). Uses Google Cloud Application Default Credentials (ADC) or an API key for Express Mode.

### Using the Gemini Developer API (default)

Ideal for quick prototyping and access to models available in Google AI Studio.

**Authentication:** Requires a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). Set `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `GOOGLE_GENAI_API_KEY`, or pass `apiKey` in the plugin options.

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [
    googleGenAI(),
    // Or with an explicit API key:
    // googleGenAI({ apiKey: 'your-api-key' }),
  ],
});
```

### Using Gemini Enterprise Agent Platform (`enterprise: true`)

Suitable for applications leveraging Google Cloud's AI infrastructure.

**Authentication Methods:**

- **Application Default Credentials (ADC):** The standard method for most platform use cases, especially in production. It uses credentials from the environment (e.g., service account on GCP, or `gcloud auth application-default login` locally). Requires a Google Cloud project with billing enabled and the Gemini Enterprise Agent Platform API enabled.
- **Platform Express Mode:** Try features with just an API key (`VERTEX_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_GENAI_API_KEY`, or `apiKey`), without setting `projectId`, `location`, or `googleAuth`. [Learn More about Express Mode](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/start/express-mode/overview).

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [
    // Using Application Default Credentials (Recommended for full features)
    googleGenAI({ enterprise: true }), // Defaults to 'global' endpoint
    // googleGenAI({ enterprise: true, location: 'us-central1' }), // Regional endpoint

    // OR using Express Mode (omit projectId, location, and googleAuth):
    // googleGenAI({ enterprise: true, apiKey: process.env.VERTEX_API_KEY }),
  ],
});
```

You can also omit `enterprise` in code and toggle the backend via `GOOGLE_GENAI_USE_ENTERPRISE=true` in the environment.

### Using Both Backends Simultaneously

If you need both the Gemini Developer API and the Gemini Enterprise Agent Platform in the same Genkit instance, the deprecated `googleAI()` and `vertexAI()` plugins register under separate namespaces (`googleai/...` and `vertexai/...`):

```typescript
import { genkit } from 'genkit';
import { googleAI, vertexAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleAI(), vertexAI()],
});
```

## Usage Examples

Access models and embedders through `googleGenAI.model(...)` and `googleGenAI.embedder(...)`.

### Text Generation (Gemini)

**With Gemini Developer API:**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
});

const response = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Tell me something interesting about Google AI.',
});

console.log(response.text);
```

**With Gemini Enterprise Agent Platform (`enterprise: true`):**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI({ enterprise: true })],
});

const response = await ai.generate({
  model: googleGenAI.model('gemini-4-argon'),
  prompt: 'Explain Gemini Enterprise Agent Platform in simple terms.',
});

console.log(response.text);
```

### Text Embedding

**With Gemini Developer API:**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
});

const embeddings = await ai.embed({
  embedder: googleGenAI.embedder('gemini-embedding-2'),
  content: 'Embed this text.',
});
```

**With Gemini Enterprise Agent Platform:**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI({ enterprise: true })],
});

const embeddings = await ai.embed({
  embedder: googleGenAI.embedder('text-embedding-005'),
  content: 'Embed this text.',
});
```

### Video Understanding (agentic processing)

On the Gemini Developer API, newer models (e.g. `gemini-4-argon`, `gemini-3.8-flash`) can
explore a video and load only the parts they need, instead of reading frames
at a fixed rate. This works better for long videos. Set it per video with
`metadata.processing` (`'agentic'`, or `'static'`, the default):

```typescript
const response = await ai.generate({
  model: googleGenAI.model('gemini-4-argon'),
  prompt: [
    {
      media: { url: 'https://www.youtube.com/watch?v=QO30-W3b_vw' },
      metadata: { processing: 'agentic' },
    },
    {
      text: 'What happens in this video? List the main moments with timestamps.',
    },
  ],
});
```

The model's loading steps come back as `custom.processingCall` and
`custom.processingResult` parts. Keep them in the history for follow-up
questions. `response.usage.custom.toolUseTokens` counts the tokens loaded.

### Image Generation

**With Gemini Developer API (Gemini Image):**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
});

const response = await ai.generate({
  model: googleGenAI.model('gemini-nano-banana-2.1'),
  prompt: 'A beautiful watercolor painting of a castle in the mountains.',
});

const generatedImage = response.media;
```

**With Gemini Enterprise Agent Platform (Gemini Image):**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI({ enterprise: true })],
});

const response = await ai.generate({
  model: googleGenAI.model('gemini-3.1-flash-image'),
  prompt: 'A beautiful watercolor painting of a castle in the mountains.',
});

const generatedImage = response.media;
```

### Video Generation

**With Gemini Developer API (Gemini Omni):**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
});

const response = await ai.generate({
  model: googleGenAI.model('gemini-omni-1.2-flash'),
  prompt:
    'An origami butterfly flaps its wings and flies out of the french doors into the garden.',
  config: {
    videoFormat: { aspectRatio: '16:9', resolution: '720p' },
  },
});

// An MP4 video (video/mp4), returned inline.
const video = response.media;
```

- Gemini Omni replaces the Veo 3.1 preview models on the Gemini API, which
  shut down on October 22, 2026. Unlike Veo, it isn't a long-running
  operation: `ai.generate()` returns the video directly.
- Images and videos in the prompt are used as inputs (image to video, first
  and last frame, subject references, editing or extending a video).
- `config.videoFormat` sets `aspectRatio` (`16:9`, the default, or `9:16`)
  and `resolution` (`360p`, `720p` (the default), `1080p` or `4k`).
  `delivery: 'uri'` returns a Files API URI instead of inline data, which is
  recommended for large videos (a 10 s 4k video is about 50 MB); it requires
  `store: true`. Download the file with your API key (`x-goog-api-key`
  header). It can take a few seconds after the response to become `ACTIVE`,
  and it expires after 48 hours. `duration` sets the length in whole seconds
  (e.g. `'8s'`; 3s to 15s on `gemini-omni-1.2-flash`, 10s by default).
- `config.videoConfig.task` (`text_to_video`, `image_to_video`,
  `reference_to_video`, `edit`, `extend`) tells the model which kind of
  generation to do; without it, the model infers it from the prompt.
- To edit a generated video in a follow-up turn, set `store: true` and pass
  the previous response's messages: the plugin continues the stored
  interaction.
- Tools aren't supported.

**With Gemini Enterprise Agent Platform (Veo):**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI({ enterprise: true })],
});

const { operation } = await ai.generate({
  model: googleGenAI.model('veo-3.1-lite-generate-001'),
  background: true,
  prompt:
    'An origami butterfly flaps its wings and flies out of the french doors into the garden.',
});

// The generation is asynchronous: `operation` is a handle to poll it.
// wait() checks every 5 seconds until it completes, then returns the
// response. A failed operation does not throw: the response has
// `finishReason: 'failed'` and `error`. throwIfError() turns that into a throw.
const response = await operation!.wait({ timeoutMs: 10 * 60_000 });
const { media } = response.throwIfError();
```

### Music Generation (Lyria)

Works on both backends (add `{ enterprise: true }` for the Gemini Enterprise Agent Platform):

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
});

const response = await ai.generate({
  model: googleGenAI.model('lyria-3-clip-preview'),
  prompt: 'A cheerful acoustic folk song with guitar and harmonica.',
});

const generatedAudio = response.media;
```

### Text-to-Speech

**With Gemini Developer API:**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({
  plugins: [googleGenAI()],
});

const response = await ai.generate({
  model: googleGenAI.model('gemini-3.8-flash-tts'),
  prompt: [
    {
      text: 'Have a wonderful day! <laugh>',
      // Delivery goes in metadata: the text itself is read verbatim.
      metadata: { speechMetadata: { style: 'cheerful and friendly' } },
    },
  ],
  config: {
    speechConfig: {
      voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Kore' } },
    },
  },
});

// A complete WAV file (audio/wav), ready to play or save.
const audio = response.media;
```

**Audio format and streaming (`gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`):**

- Without `audioFormat`, a non-streamed request returns one `audio/wav` file,
  and a streamed request returns raw PCM: `audio/l16`, 24 kHz, mono, 16-bit,
  with no header.
- Set `config.audioFormat.mimeType` to choose the format: `audio/wav`,
  `audio/l16`, `audio/mulaw` or `audio/alaw`. `audioFormat.sampleRate` is also
  sent, but the models currently return 24 kHz regardless.
- When streaming, audio chunks arrive as the speech is generated, so you can
  start playing before it's finished. The final response joins them into one
  media part in the requested format. Request `audio/wav` when streaming to
  get a playable WAV file at the end (the chunks themselves are still mostly
  raw PCM).

```typescript
const { stream, response } = ai.generateStream({
  model: googleGenAI.model('gemini-3.8-flash-lite-tts'),
  prompt: 'Have a wonderful day!',
  config: {
    speechConfig: {
      voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Kore' } },
    },
    audioFormat: { mimeType: 'audio/wav' },
  },
});

for await (const chunk of stream) {
  // chunk.media: the next piece of audio.
}

// One complete WAV file.
const audio = (await response).media;
```

### Speech-to-Text

**With Gemini Developer API (`gemini-3.5-transcribe`):**

```typescript
const { text, message } = await ai.generate({
  model: googleGenAI.model('gemini-3.5-transcribe'),
  prompt: [{ media: { url: audioUrl, contentType: 'audio/wav' } }],
  config: {
    transcriptionConfig: {
      languageCodes: ['en-US'], // optional; detected automatically otherwise
      mode: {
        type: 'verbatim',
        timestampGranularities: ['word'],
        diarizationMode: 'speaker',
      },
    },
  },
});

// The transcript is `text`. With word timestamps or diarization, each word
// (text, start_offset, end_offset, speaker) is a `word_info` annotation in
// the text part's `metadata.annotations`.
```

`mode` can also be `'smart'` (removes disfluencies and applies formatting) or
`{ type: 'smart', sourceText }` to edit existing text with spoken
instructions. `customVocabulary` biases recognition toward your terms; it
can't be combined with word timestamps or diarization.

### Autonomous Agents (Deep Research & Antigravity)

**Deep Research:**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({ plugins: [googleGenAI()] });

const { operation } = await ai.generate({
  model: googleGenAI.model('deep-research-preview-04-2026'),
  background: true,
  prompt:
    'Analyze global semiconductor market trends. Include graphics showing market share changes.',
});

// Deep Research runs asynchronously. wait() polls until it completes.
const { text } = await operation!.wait({ intervalMs: 30_000 });

// To poll manually instead (e.g. to report progress), check() returns a
// new snapshot:
//   let op = operation!;
//   while (!op.done) {
//     await new Promise((resolve) => setTimeout(resolve, 30_000));
//     op = await op.check();
//   }
//
// To resume in another process, store `operation.toJSON()` and restore it
// with `ai.operation(saved)`.
```

**Antigravity:**

```typescript
import { genkit } from 'genkit';
import { googleGenAI } from '@genkit-ai/google-genai';

const ai = genkit({ plugins: [googleGenAI()] });

const response = await ai.generate({
  model: googleGenAI.model('antigravity-preview-09-2026'),
  prompt: 'Read Hacker News, summarize the top 10 stories.',
  // Required: the sandbox the agent works in.
  config: { environment: 'remote' },
});
```

**On Gemini Enterprise Agent Platform (`enterprise: true`):** Deep Research is
available as `googleGenAI.model('deep-research-preview-04-2026')` and is used the
same way. It runs on the `global` location (used when you don't set one). It
uses the server's default for `store` unless you set it (in the request config
or `googleGenAI({ enterprise: true, store })`); `store: false` is sent as is, and the agent rejects
it.

## Interactions API Architecture & `response.raw`

For newer Gemini models accessed through `@genkit-ai/google-genai`, requests are routed through Google's modern **Interactions API** (`/v1beta/interactions`) rather than the legacy `generateContent` API.

### Model Routing (Gemini Developer API)

Gemini and Gemma models use the Interactions API, including the `-latest`
aliases, agents (Deep Research, Antigravity) and any model not listed below.
Only these older models still use `generateContent`, until they are retired:

- `gemini-3.5-flash`
- `gemini-3.1-flash-lite`
- `gemini-3.1-pro-preview`
- `gemini-3.1-pro-preview-customtools`
- `gemini-3-flash-preview`
- `gemini-2.5-pro`
- `gemini-2.5-flash`
- `gemini-2.5-flash-lite`
- `gemini-3.1-flash-image`
- `gemini-3-pro-image`
- `gemini-2.5-flash-image`
- `gemini-2.5-flash-preview-tts`
- `gemini-2.5-pro-preview-tts`
- `gemini-3.1-flash-tts-preview`
- `gemma-4-26b-a4b-it`
- `gemma-4-31b-it`

### Model Routing (Gemini Enterprise Agent Platform)

On Gemini Enterprise Agent Platform, newer Gemini models (for example
`gemini-4-argon`, `gemini-3.8-flash`), Gemini Omni video models and any Gemini
model not listed below use the Interactions API (`.../interactions`). These
models still use `generateContent`:

- `gemini-3.8-flash-cyber`
- `gemini-3.5-flash`
- `gemini-3.1-flash-lite`
- `gemini-3.1-pro-preview`, `gemini-3.1-pro-preview-customtools`
- `gemini-3-flash-preview`
- `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`
- image models (`gemini-*-image*`, `gemini-nano-banana-*`) and text-to-speech
  models (`gemini-*-tts*`): the platform's Interactions API doesn't support
  them
- tuned model endpoints

Deep Research also uses the Interactions API.

The Interactions API is available on the `global` location (and on the `us`
and `eu` multi-regions with CMEK), and in Express mode. If you don't set a
location (no `googleGenAI({ enterprise: true, location })`, no `GOOGLE_CLOUD_LOCATION` / `GCLOUD_LOCATION`, no
`config.location`), these models use `global`. A location you set is used as
is, and the server returns an error if the model isn't available there. Interactions are stateless
by default (`store: false`), as with the Gemini Developer API; set `config: { store: true }`
(or `googleGenAI({ enterprise: true, store: true })` for every request; a request's `store` wins)
to store them and continue a conversation from the previous response's
messages. On models that use
`generateContent`, `store: true` is ignored with a warning. `safetySettings`
(sent as is, including `BLOCK_NONE`) and `labels` are supported on these
models.

In a stateless conversation (`store: false`), earlier results of server-side
tools other than code execution (Google Search, URL context, Google Maps, file
search, MCP servers) are not sent back with the history, because
the platform's Interactions API rejects them. The model may call those tools
again; set `store: true` to keep the full tool history on the server.

### Standard Genkit Output vs. `response.raw`

For common use cases, the Genkit abstraction is completely unified: `response.text`, `response.reasoning`, `response.message`, streaming (`for await (const chunk of stream)`), and tool calling work identically regardless of which API backend is used.

Grounding sources and citations are also available without `response.raw`, but in different places depending on the API:

- **Interactions API models:** citations (Google Search, Google Maps, URL context, file search) are annotations on the text parts, in `part.metadata.annotations`.
- **`generateContent` models:** the candidate's data is copied, as the server sends it, to `response.message.metadata`:
  - `grounding`: the grounding metadata (`groundingChunks`, `groundingSupports`, `webSearchQueries`, `searchEntryPoint`, `googleMapsWidgetContextToken`, ...).
  - `urlContext`: the URLs the URL context tool retrieved (`urlMetadata`).
  - `citations`: sources the response recited from (empty values left out).
  - `safetyRatings`: the safety ratings, when the server returns them (the Agent Platform does when `safetySettings` set a threshold other than `OFF`).

  The offsets in these fields don't follow the API docs (seen live, Dec 2026): `groundingSupports[].segment` offsets are UTF-8 bytes into the answer text (all non-thought text parts joined; there is no `partIndex`), while `citations` offsets are UTF-16 code units (JavaScript string indices) into all text parts joined, thought summaries included.

If your code directly inspects the underlying provider payload via `response.raw`, be aware of the architectural difference:

- **`generateContent` payload:**
  Returns a `GenerateContentResponse` with `candidates[]`. Grounding metadata and citations are located on `candidates[0].groundingMetadata` and `candidates[0].citationMetadata`.
- **`Interactions API` payload:**
  Returns a `GeminiInteraction` object with `id`, `status`, and an execution timeline array: `steps[]`.
  - **Tool Invocations:** Intermediate server-side tool calls (such as Google Search and Code Execution) and tool results are always represented as explicit steps (`google_search_call`, `code_execution_call`, etc.).
  - **Grounding Citations:** Search/Maps grounding citations are located inside content annotations within the `model_output` step:
    ```typescript
    import type { GeminiInteraction } from '@genkit-ai/google-genai';

    const raw = response.raw as GeminiInteraction;
    const annotations = raw.steps
      ?.flatMap((step) => (step.type === 'model_output' ? step.content : []))
      .flatMap((c) => (c.type === 'text' ? (c.annotations ?? []) : []));
    ```

### Key Differences on the Interactions Path

1. **Safety Settings:** `safetySettings` are sent to these models in the Interactions format. The Gemini API has no `BLOCK_NONE` threshold on the Interactions API, so `BLOCK_NONE` is sent as `off` (same meaning: the filter is off). These models apply no additional safety filters by default ([Gemini API safety settings](https://ai.google.dev/gemini-api/docs/safety-settings)); built-in protections against core harms always apply. A blocked prompt is returned as an error (`FAILED_PRECONDITION`), a blocked response as `finishReason: 'blocked'`.
2. **Sampling Settings:** `topK` isn't sent to these models (the Interactions API has no `top_k`); it's dropped with a warning. `temperature` and `topP` are still sent, although newer models (Gemini 3.6 Flash, 3.5 Flash-Lite and later) ignore them.
3. **Server-Side Tool Invocations:** The Interactions API always includes intermediate tool invocations in the execution steps, so `toolConfig.includeServerSideToolInvocations` is unnecessary.
4. **Stateless by Default (Explicit Store Opt-In):** The upstream Interactions API defaults to storing conversations on Google's servers (`store: true`). To preserve the stateless, privacy-preserving behavior of Genkit's `generateContent`, the plugin explicitly defaults `store: false`. For Gemini models, server-side storage is an explicit opt-in: `store: true` must be specified via request config (`config: { store: true }`) or plugin configuration (`googleGenAI({ store: true })`); a request's `store` takes precedence, so `config: { store: false }` turns off a plugin-wide `store: true` for that request. When an interaction is stored, its ID is accessible on `response.message?.metadata?.interactionId`. In multi-turn calls, passing `messages: previousResponse.messages` with `config: { store: true }` will automatically extract the previous interaction ID from message metadata and continue the session statefully. If setting `config: { previousInteractionId: "..." }` manually, `store: true` is also required (omitting `store` or passing `store: false` will throw an `INVALID_ARGUMENT` error). On models that use `generateContent`, `store` only controls whether the server logs the request for your project (viewable in AI Studio's Logs and Datasets): it's sent as is when you set it (request config or `googleGenAI({ store })`), and otherwise your project's logging setting applies.
5. **Streaming:** Text, media and thought summaries stream as they arrive. A server-side tool step (Google Search, code execution, URL context, ...) is streamed as one complete part when the step ends, the same part as in the final response. A function call is streamed as a complete `toolRequest` when the response ends. Grounding tool use is counted in `response.usage.custom` (e.g. `googleSearchCount`).
6. **Antigravity Requires Storage:** The Antigravity agent doesn't work with `store: false` (the server rejects it), so unlike Gemini models it doesn't default to `store: false`; `store` is only sent when you set it. If you set `store: false` (in the request config or `googleGenAI({ store: false })`), it's passed through and the server returns an error; to use Antigravity with plugin-level `store: false`, set `store: true` in the request config. The agent's work (files, installed packages) lives in a sandbox environment that persists across turns, so passing `messages: previousResponse.messages` continues the stored interaction automatically, in the same environment, sending only the new messages. Function tools work the same way: a tool result is sent as a continuation of the interaction that asked for it.
7. **JSON Output:** JSON output without a schema (`output: { format: 'json' }`, or `config: { responseMimeType: 'application/json' }`) is sent with an empty schema, so the model answers in JSON of any shape. Other `responseMimeType` values have no equivalent on the Interactions API and are dropped with a warning.
8. **Usage:** `response.usage` has the token totals (`inputTokens`, `outputTokens`, `thoughtsTokens`, ...). Token counts per modality are in `response.usage.custom` (e.g. `inputTextTokens`, `inputImageTokens`, `outputAudioTokens`), and tool-use tokens in `response.usage.custom.toolUseTokens` (also on `generateContent` models). Character and media-part counts (`inputCharacters`, `inputImages`, ...) are counted from the request and response, the same way as on `generateContent` models (Deep Research, a background model, doesn't have them).
9. **Thinking:** The Interactions API has no thinking budget: use `thinkingConfig.thinkingLevel` (`'LOW'`, `'MEDIUM'`, `'HIGH'`, and `'MINIMAL'` on models that support it) instead of `thinkingBudget`, which is dropped with a warning. `thinkingBudget: 0` turned thinking off on `generateContent` models; these models can't turn thinking off, so for the least thinking set the model's lowest `thinkingLevel`.

## Key Differences Between Backends

- **Gemini Developer API (`googleGenAI()`):** Easier setup for smaller projects, great for prototyping with Google AI Studio. Uses API keys.
- **Gemini Enterprise Agent Platform (`googleGenAI({ enterprise: true })`):** Enterprise-ready, integrates with Google Cloud IAM and other core enterprise security features. Offers a broader range of models and enterprise capabilities, fine-tuning, and more robust governance. Express Mode provides a low-friction entry point using an API key.

Choose the backend based on your project's scale, infrastructure, and feature requirements.

## Migrating from 1.x to 2.x

- **Unified `googleGenAI()` plugin:** Replace `googleAI()` with `googleGenAI()` and `vertexAI()` with `googleGenAI({ enterprise: true })` (models move from `googleai/...` and `vertexai/...` to `googlegenai/...`, also in `.prompt` files). `googleAI()` and `vertexAI()` remain available as deprecated aliases and log a deprecation warning once per process.
- **Backend checks:** `googleGenAI()` checks that what you use exists on the selected backend:
  - Plugin options for the other backend throw `INVALID_ARGUMENT` when the plugin is created: `baseUrl` and `customHeaders` are only for the Gemini Developer API; `projectId`, `location` and `googleAuth` need `enterprise: true`. `apiKey` works on both.
  - Models and embedders that only exist on the other backend fail with `NOT_FOUND` when used: Imagen, Veo, `lyria-002` and platform-only embedders (such as `text-embedding-005` and `multimodalembedding@001`) need `enterprise: true`; Gemma, Antigravity and transcribe models need the Gemini Developer API.
  - Config fields for the other backend (for example `location` or `vertexRetrieval` on the Gemini Developer API, `baseUrl` on the Gemini Enterprise Agent Platform) fail with `INVALID_ARGUMENT` before the request is sent.

  The deprecated `googleAI()` and `vertexAI()` plugins don't make these checks. To pick the backend from the environment, set `GOOGLE_GENAI_USE_ENTERPRISE=true`; `GOOGLE_GENAI_USE_VERTEXAI` isn't read.

- **Default location:** On the Gemini Enterprise Agent Platform (including when using `vertexAI()`), requests without a location now go to `global` instead of `us-central1`. Set `location` (or `GOOGLE_CLOUD_LOCATION`) to keep using a region. `GOOGLE_CLOUD_LOCATION` and `GOOGLE_CLOUD_PROJECT` are now read, and take precedence over `GCLOUD_LOCATION` and `GCLOUD_PROJECT`.
- **Credentials:** A `googleAuth` plugin option now takes precedence over the `GCLOUD_SERVICE_ACCOUNT_CREDS` environment variable (1.x used the variable when both were set). The variable still applies when `googleAuth` isn't set.
- **Deep Research built-in tools:** Configure built-in tools (Google Search, URL context, code execution, file search, MCP servers) via `config.tools` (for example `config: { tools: [{ codeExecution: {} }] }`) instead of top-level booleans or `mcpServers`.
- **Tool config keys:** In `config.tools` (on Interactions API models), only each tool's own keys are converted to snake_case, except `retrieval`, whose nested keys are still converted recursively aside from `custom_config`. Other nested values, such as MCP server headers and function parameter schemas, are sent as given (1.x converted every nested key, so an `Authorization` header was sent as `_authorization`).
- **Cleaned-up config fields:** These config fields were removed:
  - `googleSearchRetrieval` and `google_search`: use `googleSearch` (on the Gemini Enterprise Agent Platform it takes the same fields as `googleSearchRetrieval` did, except `disableAttribution`).
  - `disableAttribution` (on `vertexRetrieval` and `googleSearchRetrieval`): the API no longer supports it.
  - `contextCache`: it had no effect; remove it so it isn't forwarded to the server as an unknown field.
  - `thinkingConfig.thinkingBudget`, from the typed config: use `thinkingConfig.thinkingLevel`. A `thinkingBudget` you pass is still sent to `generateContent` models.
- **Background models:** Long-running models (Veo, Deep Research) require `background: true` on `ai.generate(...)` and return an `OperationHandle` (`operation.wait()`, `operation.check()`, `operation.cancel()`).
- **Provider payloads:** Inspect the raw API response on `response.raw` instead of `response.custom`.

## Feedback

The sources for this package are in the main [Genkit](https://github.com/genkit-ai/genkit) repo. Please file issues and pull requests against that repo.

## Links

- **Documentation:** [https://genkit.dev/docs/plugins/google-genai/](https://genkit.dev/docs/plugins/google-genai)
- **Source Code:** [https://github.com/genkit-ai/genkit/tree/main/js/plugins/google-genai](https://github.com/genkit-ai/genkit/tree/main/js/plugins/google-genai)
- **Google AI Studio:** [https://aistudio.google.com/](https://aistudio.google.com/)
- **Gemini Enterprise Agent Platform:** [https://docs.cloud.google.com/gemini-enterprise-agent-platform](https://docs.cloud.google.com/gemini-enterprise-agent-platform)
- **Express Mode Overview:** [https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/start/express-mode/overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/start/express-mode/overview)

## License

Apache-2.0
