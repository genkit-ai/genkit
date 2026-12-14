# Vertex AI plugin for Genkit

This package provides Vertex AI Model Garden integrations for [Genkit](https://github.com/genkit-ai/genkit).

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

> **Looking for Gemini, Imagen, Veo, Lyria, or Vertex AI embedders?** Use [`@genkit-ai/google-genai`](https://www.npmjs.com/package/@genkit-ai/google-genai) with `enterprise: true`. The `vertexAI` plugin previously exported from this package's root has been removed:
>
> ```ts
> import { googleGenAI } from '@genkit-ai/google-genai';
>
> const ai = genkit({
>   plugins: [googleGenAI({ enterprise: true })],
> });
> ```

## Installation

```bash
npm i --save @genkit-ai/vertexai
```

## Sub-packages

This package has no root export; import from the sub-package:

| Import | Description |
|---|---|
| `@genkit-ai/vertexai/modelgarden` | Third-party models (Claude, Mistral, Llama) via Vertex AI Model Garden |

### Model Garden

Access third-party models (Anthropic Claude, Mistral, Llama) hosted on Vertex AI Model Garden:

```ts
import { genkit } from 'genkit';
import { vertexModelGarden } from '@genkit-ai/vertexai/modelgarden';

const ai = genkit({
  plugins: [
    vertexModelGarden({ projectId: 'my-project', location: 'us-central1' }),
  ],
});

const { text } = await ai.generate({
  model: vertexModelGarden.model('claude-sonnet-5'),
  prompt: 'Write a haiku about cloud computing',
});

console.log(text);
```

## Migrating from 1.x to 2.x

- **Root `vertexAI` export removed:** Use `googleGenAI({ enterprise: true })` from `@genkit-ai/google-genai` for Gemini, Imagen, Veo, Lyria, and Vertex AI embedders.
- **Rerankers and Vector Search removed:** `@genkit-ai/vertexai/rerankers` and `@genkit-ai/vertexai/vectorsearch` were removed in Genkit 2.x.
- **Model Garden only:** Import `vertexModelGarden` from `@genkit-ai/vertexai/modelgarden`. Requires Genkit 2.x, Node.js 22.12+, and ESM.

## More information

The sources for this package are in the main [Genkit](https://github.com/genkit-ai/genkit) repo. Please file issues and pull requests against that repo.

Usage information and reference details can be found in [official Genkit documentation](https://genkit.dev/docs/get-started/).

License: Apache 2.0
