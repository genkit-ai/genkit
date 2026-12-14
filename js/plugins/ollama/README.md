# Ollama plugin for Genkit

See [official documentation](https://genkit.dev/docs/integrations/ollama/) for more.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

## Installing the plugin

```bash
npm i --save genkitx-ollama
```

## Using the plugin

```ts
import { genkit } from 'genkit';
import { ollama } from 'genkitx-ollama';

const ai = genkit({
  plugins: [
    ollama({
      serverAddress: 'http://127.0.0.1:11434', // default local address
      // Optional: pre-declare models (models are also resolved dynamically on demand)
      models: [{ name: 'gemma3', supports: { tools: true } }],
      // Optional: declare embedders with their output dimensions
      embedders: [{ name: 'nomic-embed-text', dimensions: 768 }],
    }),
  ],
});

const { text } = await ai.generate({
  model: ollama.model('gemma3'),
  prompt: 'Say hello!',
});
console.log(text);

const embeddings = await ai.embed({
  embedder: ollama.embedder('nomic-embed-text'),
  content: 'Embed this text.',
});
```

## Migrating from 1.x to 2.x

- Requires Genkit 2.x, Node.js 22.12+, and ESM (`"type": "module"`).
- Use `ollama.model('<name>')` and `ollama.embedder('<name>')` for typed references; models can also be resolved dynamically without pre-declaring `models`.

The sources for this package are in the main [Genkit](https://github.com/genkit-ai/genkit) repo. Please file issues and pull requests against that repo.

Usage information and reference details can be found in [Genkit documentation](https://genkit.dev/docs/plugins/ollama/).

License: Apache 2.0
