/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { GenerationBlockedError, genkit, z, type Genkit } from 'genkit';
import type { GenkitPluginInstance } from 'genkit/plugin';
import type { Fetch } from 'openai/core';
import 'openai/shims/web';
import { describe, expect, it } from 'vitest';
import { deepSeek } from '../src/deepseek/index.js';
import {
  compatOaiModelRef,
  defineCompatOpenAIModel,
  openAICompatible,
  type PluginOptions,
} from '../src/index.js';
import { mistral } from '../src/mistral/index.js';
import { openAI } from '../src/openai/index.js';
import { xAI } from '../src/xai/index.js';

type Completion = Record<string, unknown>;

const TEXT: Completion = {
  id: 'chatcmpl-1',
  object: 'chat.completion',
  created: 0,
  model: 'm',
  choices: [
    {
      index: 0,
      finish_reason: 'stop',
      message: { role: 'assistant', content: 'ok' },
    },
  ],
};

const TOOL_CALL: Completion = {
  ...TEXT,
  choices: [
    {
      index: 0,
      finish_reason: 'tool_calls',
      message: {
        role: 'assistant',
        content: null,
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: { name: 'getWeather', arguments: '{"city":"Oslo"}' },
          },
        ],
      },
    },
  ],
};

const REFUSAL: Completion = {
  ...TEXT,
  choices: [
    {
      index: 0,
      finish_reason: 'stop',
      message: { role: 'assistant', content: null, refusal: 'I cannot.' },
    },
  ],
};

/** A fetch that records request bodies and answers with `replies` in order. */
function recordingFetch(replies: Completion[]) {
  const bodies: Record<string, unknown>[] = [];
  const fetch: Fetch = async (_url, init) => {
    bodies.push(JSON.parse(String(init?.body)));
    return new Response(JSON.stringify(replies[bodies.length - 1] ?? TEXT), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  return { bodies, fetch };
}

interface Provider {
  name: string;
  model: string;
  plugin: (fetch: Fetch) => GenkitPluginInstance;
  tokenCapField?: 'max_tokens' | 'max_completion_tokens';
}

const PROVIDERS: Provider[] = [
  {
    name: 'openAI',
    model: 'openai/gpt-5-nano',
    plugin: (fetch) => openAI({ apiKey: 'k', fetch }),
    tokenCapField: 'max_completion_tokens',
  },
  {
    name: 'openAICompatible',
    model: 'local/llama',
    plugin: (fetch) =>
      openAICompatible({
        name: 'local',
        apiKey: 'k',
        baseURL: 'http://localhost:1/v1',
        fetch,
      }),
  },
  {
    name: 'xAI',
    model: 'xai/grok-3',
    plugin: (fetch) => xAI({ apiKey: 'k', fetch }),
    tokenCapField: 'max_completion_tokens',
  },
  {
    name: 'deepSeek',
    model: 'deepseek/deepseek-chat',
    plugin: (fetch) => deepSeek({ apiKey: 'k', fetch }),
    tokenCapField: 'max_tokens',
  },
];

function setup(provider: Provider, replies: Completion[]) {
  const { bodies, fetch } = recordingFetch(replies);
  const ai = genkit({ plugins: [provider.plugin(fetch)] });
  return { ai, bodies };
}

function defineWeatherTool(ai: Genkit) {
  return ai.defineTool(
    {
      name: 'getWeather',
      description: 'Gets the weather for a city',
      inputSchema: z.object({ city: z.string() }),
      outputSchema: z.string(),
    },
    async () => 'sunny'
  );
}

describe.each(PROVIDERS)('$name chat wire', (provider) => {
  it('sends maxOutputTokens as the provider token cap field, if any', async () => {
    const { ai, bodies } = setup(provider, [TEXT]);
    await ai.generate({
      model: provider.model,
      prompt: 'hi',
      config: { maxOutputTokens: 64 },
    });
    for (const field of ['max_tokens', 'max_completion_tokens']) {
      if (field === provider.tokenCapField) {
        expect(bodies[0][field]).toBe(64);
      } else {
        expect(bodies[0]).not.toHaveProperty(field);
      }
    }
  });

  it('sends toolChoice with tools and auto for required after a tool response', async () => {
    const { ai, bodies } = setup(provider, [TOOL_CALL, TEXT]);
    const response = await ai.generate({
      model: provider.model,
      prompt: 'Weather in Oslo?',
      tools: [defineWeatherTool(ai)],
      toolChoice: 'required',
    });
    expect(response.text).toBe('ok');
    expect(bodies.map((b) => b.tool_choice)).toEqual(['required', 'auto']);
  });

  it('sends no tool_choice without tools', async () => {
    const { ai, bodies } = setup(provider, [TEXT]);
    await ai.generate({
      model: provider.model,
      prompt: 'hi',
      toolChoice: 'none',
    });
    expect(bodies[0]).not.toHaveProperty('tool_choice');
  });

  it('maps a refusal to a blocked response with its finishMessage', async () => {
    const { ai } = setup(provider, [REFUSAL]);
    const response = await ai.generate({ model: provider.model, prompt: 'hi' });
    expect(response.finishReason).toBe('blocked');
    expect(response.finishMessage).toBe('I cannot.');
    expect(response.text).toBe('');
    expect(() => response.throwIfError()).toThrow(GenerationBlockedError);
  });
});

describe('openAICompatible tokenCapField', () => {
  it.each([
    ['max_completion_tokens', 'max_tokens'],
    ['max_tokens', 'max_completion_tokens'],
  ] as const)(
    'sends maxOutputTokens as %s when configured',
    async (field, other) => {
      const { bodies, fetch } = recordingFetch([TEXT]);
      const ai = genkit({
        plugins: [
          openAICompatible({
            name: 'azure',
            apiKey: 'k',
            baseURL: 'http://localhost:1/v1',
            tokenCapField: field,
            fetch,
          }),
        ],
      });
      await ai.generate({
        model: 'azure/o4-mini',
        prompt: 'hi',
        config: { maxOutputTokens: 64 },
      });
      expect(bodies[0][field]).toBe(64);
      expect(bodies[0]).not.toHaveProperty(other);
    }
  );
});

describe('openAICompatible tokenCapField with an initializer', () => {
  /** Registers `azure/o4-mini` the way the README's custom-model example does. */
  function setup(pluginOptions?: PluginOptions) {
    const { bodies, fetch } = recordingFetch([TEXT]);
    const ai = genkit({
      plugins: [
        openAICompatible({
          name: 'azure',
          apiKey: 'k',
          baseURL: 'http://localhost:1/v1',
          tokenCapField: 'max_completion_tokens',
          fetch,
          async initializer(client) {
            return [
              defineCompatOpenAIModel({
                name: 'o4-mini',
                client,
                modelRef: compatOaiModelRef({ name: 'azure/o4-mini' }),
                pluginOptions,
              }),
            ];
          },
        }),
      ],
    });
    const generate = () =>
      ai.generate({
        model: 'azure/o4-mini',
        prompt: 'hi',
        config: { maxOutputTokens: 64 },
      });
    return { bodies, generate };
  }

  it('applies the plugin tokenCapField to models the initializer defines', async () => {
    const { bodies, generate } = setup();
    await generate();
    expect(bodies[0].max_completion_tokens).toBe(64);
    expect(bodies[0]).not.toHaveProperty('max_tokens');
  });

  it('lets explicit pluginOptions win', async () => {
    const { bodies, generate } = setup({
      name: 'azure',
      tokenCapField: 'max_tokens',
    });
    await generate();
    expect(bodies[0].max_tokens).toBe(64);
    expect(bodies[0]).not.toHaveProperty('max_completion_tokens');
  });
});

describe.each([
  ['xAI', 'xai/grok-3', (fetch: Fetch) => xAI({ apiKey: 'k', fetch })],
  [
    'xAI grok-2-vision-1212',
    'xai/grok-2-vision-1212',
    (fetch: Fetch) => xAI({ apiKey: 'k', fetch }),
  ],
  [
    'deepSeek',
    'deepseek/deepseek-chat',
    (fetch: Fetch) => deepSeek({ apiKey: 'k', fetch }),
  ],
])('%s model info', (_name, model, plugin) => {
  it('advertises toolChoice', async () => {
    const ai = genkit({ plugins: [plugin(recordingFetch([]).fetch)] });
    const action = await ai.registry.lookupAction(`/model/${model}`);
    expect(action?.__action.metadata?.model?.supports?.toolChoice).toBe(true);
  });
});

describe('deepSeek token cap', () => {
  it('lets maxTokens win over maxOutputTokens', async () => {
    const { ai, bodies } = setup(PROVIDERS[3], [TEXT]);
    await ai.generate({
      model: 'deepseek/deepseek-chat',
      prompt: 'hi',
      config: { maxOutputTokens: 64, maxTokens: 32 },
    });
    expect(bodies[0].max_tokens).toBe(32);
  });
});

describe('mistral chat wire', () => {
  it('sends auto for required after a tool response and maxOutputTokens as max_tokens', async () => {
    const { bodies, fetch } = recordingFetch([TOOL_CALL, TEXT]);
    const ai = genkit({ plugins: [mistral({ apiKey: 'k', fetch })] });
    await ai.generate({
      model: mistral.model('mistral-small-latest'),
      prompt: 'Weather in Oslo?',
      tools: [defineWeatherTool(ai)],
      toolChoice: 'required',
      config: { maxOutputTokens: 64 },
    });
    expect(bodies.map((b) => [b.tool_choice, b.max_tokens])).toEqual([
      ['required', 64],
      ['auto', 64],
    ]);
  });
});
