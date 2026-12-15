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

import { genkit, z, type MessageData } from 'genkit';
import type { ModelInfo } from 'genkit/model';
import type { Fetch } from 'openai/core';
import 'openai/shims/web';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  OpenAIDualTransportConfigSchema,
  dualTransportInfo,
  unionSupports,
} from '../src/openai/dual-transport.js';
import { SUPPORTED_GPT_MODELS, gptModelRef } from '../src/openai/gpt.js';
import { openAI } from '../src/openai/index.js';
import { RESPONSES_MODEL_INFO } from '../src/openai/responses.js';
import { toOpenAIResponsesRequestBody } from '../src/responses.js';

type Supports = NonNullable<ModelInfo['supports']>;

function responseOf(id: string, text = 'ok') {
  return {
    id,
    object: 'response',
    created_at: 0,
    status: 'completed',
    model: 'm',
    output: [
      {
        id: `msg_${id}`,
        type: 'message',
        role: 'assistant',
        status: 'completed',
        content: [{ type: 'output_text', text, annotations: [] }],
      },
    ],
  };
}

const CHAT_COMPLETION = {
  id: 'chatcmpl-1',
  object: 'chat.completion',
  created: 0,
  model: 'm',
  choices: [
    {
      index: 0,
      finish_reason: 'stop',
      message: { role: 'assistant', content: '{"answer":"ok"}' },
    },
  ],
};

interface Recorded {
  url: string;
  body: Record<string, unknown>;
}

function fakeFetch() {
  const requests: Recorded[] = [];
  const fetch: Fetch = async (url, init) => {
    requests.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    const body = String(url).endsWith('/responses')
      ? responseOf(`resp_${requests.length}`, '{"answer":"ok"}')
      : CHAT_COMPLETION;
    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  return { fetch, requests };
}

function setup(transport?: 'chat_completions' | 'responses') {
  const { fetch, requests } = fakeFetch();
  const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch, transport })] });
  ai.defineTool(
    {
      name: 'getWeather',
      description: 'Weather for a city',
      inputSchema: z.object({ city: z.string() }),
    },
    async () => 'sun'
  );
  return { ai, requests };
}

const INVALID = expect.objectContaining({ status: 'INVALID_ARGUMENT' });

describe('unionSupports', () => {
  it.each<[string, Supports, Supports, Supports]>([
    ['ORs booleans', { tools: false }, { tools: true }, { tools: true }],
    [
      'keeps a boolean only one side sets',
      { systemRole: false },
      {},
      { systemRole: false },
    ],
    [
      'unions output',
      { output: ['text'] },
      { output: ['text', 'json'] },
      { output: ['text', 'json'] },
    ],
    [
      'takes the stronger constrained',
      { constrained: 'no-tools' },
      { constrained: 'all' },
      { constrained: 'all' },
    ],
    [
      'keeps the stronger constrained of the first',
      { constrained: 'all' },
      { constrained: 'none' },
      { constrained: 'all' },
    ],
    [
      'adds unset constrained',
      {},
      { constrained: 'all' },
      { constrained: 'all' },
    ],
  ])('%s', (_, a, b, expected) => {
    expect(unionSupports(a, b)).toEqual(expected);
  });
});

describe('dual-transport registration', () => {
  it.each<[string, ModelInfo]>([
    ['gpt-5', SUPPORTED_GPT_MODELS['gpt-5'].info!],
    ['gpt-6-astra', SUPPORTED_GPT_MODELS['gpt-6-astra'].info!],
    ['o3-pro', RESPONSES_MODEL_INFO],
    ['gpt-4.1-nano-2099-01-01', gptModelRef('gpt-4.1-nano-2099-01-01').info!],
  ])('registers %s with the union info and schema', async (id, catalogInfo) => {
    const { ai } = setup();
    const action = await ai.registry.lookupAction(`/model/openai/${id}`);
    const metadata = action?.__action.metadata?.model as ModelInfo & {
      customOptions?: unknown;
    };
    expect(metadata.supports).toEqual(dualTransportInfo(catalogInfo).supports);
    expect(metadata.supports?.tools).toBe(true);
    expect(metadata.supports?.constrained).toBe('all');
    expect(
      Object.keys(
        (metadata.customOptions as { properties: object }).properties
      ).sort()
    ).toEqual(Object.keys(OpenAIDualTransportConfigSchema.shape).sort());
  });
});

describe('Chat Completions limits', () => {
  const savedBaseUrl = process.env.OPENAI_BASE_URL;
  afterEach(() => {
    vi.restoreAllMocks();
    if (savedBaseUrl === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = savedBaseUrl;
  });

  it.each([
    'gpt-6-astra',
    'gpt-6.1-sol',
    'gpt-6-astra-healthcare',
    'gpt-6.1-sol-healthcare',
    'gpt-5-search-api',
  ])('rejects tools on %s over Chat Completions with no call', async (id) => {
    const { ai, requests } = setup();
    await expect(
      ai
        .generate({
          model: openAI.model(id),
          prompt: 'Weather in Paris?',
          tools: ['getWeather'],
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(INVALID);
    expect(requests).toEqual([]);
  });

  it('rejects a raw function tool in config.tools on gpt-6-astra over Chat Completions with no call', async () => {
    const { ai, requests } = setup();
    await expect(
      ai
        .generate({
          model: openAI.model('gpt-6-astra'),
          prompt: 'Weather in Paris?',
          config: {
            tools: [{ type: 'function', function: { name: 'getWeather' } }],
          },
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(
      expect.objectContaining({
        status: 'INVALID_ARGUMENT',
        message: expect.stringContaining('gpt-6-astra does not support tools'),
      })
    );
    expect(requests).toEqual([]);
  });

  it.each([
    [
      'gpt-6-astra',
      "gpt-6-astra does not support tools on the 'chat_completions' transport. Use transport 'responses'.",
    ],
    ['gpt-5-search-api', 'gpt-5-search-api does not support tools.'],
  ])('rejects tools on %s with the message %j', async (id, message) => {
    const { ai } = setup();
    await expect(
      ai
        .generate({
          model: openAI.model(id),
          prompt: 'Weather in Paris?',
          tools: ['getWeather'],
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(expect.objectContaining({ originalMessage: message }));
  });

  it('rejects a built-in tool on gpt-5-search-api without a transport hint', async () => {
    const { ai } = setup();
    await expect(
      ai
        .generate({
          model: openAI.model('gpt-5-search-api'),
          prompt: 'Weather in Paris?',
          config: { tools: [{ type: 'web_search' }] },
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(
      expect.objectContaining({
        originalMessage: 'gpt-5-search-api does not support tools.',
      })
    );
  });

  it('sends a raw function tool in config.tools on gpt-6-astra behind a custom base URL', async () => {
    process.env.OPENAI_BASE_URL = 'https://gateway.example.com/v1';
    const { ai, requests } = setup();
    const tool = { type: 'function', function: { name: 'getWeather' } };
    await ai.generate({
      model: openAI.model('gpt-6-astra'),
      prompt: 'Weather in Paris?',
      config: { tools: [tool] },
    });
    expect(requests[0].url).toBe(
      'https://gateway.example.com/v1/chat/completions'
    );
    expect(requests[0].body.tools).toEqual([tool]);
  });

  it('sends media to gpt-5-search-api over Chat Completions', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.model('gpt-5-search-api'),
      prompt: [
        { text: 'What color is this?' },
        { media: { url: 'data:image/png;base64,iVBORw0KGgo=' } },
      ],
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(JSON.stringify(requests[0].body.messages)).toContain('image_url');
  });

  it('sends tools on gpt-6-astra over the Responses API', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.responsesModel('gpt-6-astra'),
      prompt: 'Weather in Paris?',
      tools: ['getWeather'],
    });
    expect(requests[0].url).toMatch(/\/responses$/);
    expect(requests[0].body.tools).toEqual([
      expect.objectContaining({ type: 'function', name: 'getWeather' }),
    ]);
  });

  it('sends tools on gpt-6-astra unchanged behind a custom base URL', async () => {
    process.env.OPENAI_BASE_URL = 'https://gateway.example.com/v1';
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.model('gpt-6-astra'),
      prompt: 'Weather in Paris?',
      tools: ['getWeather'],
      returnToolRequests: true,
    });
    expect(requests[0].url).toBe(
      'https://gateway.example.com/v1/chat/completions'
    );
    expect(requests[0].body.tools).toHaveLength(1);
  });

  it('sends tools on gpt-6-astra over the Responses API behind a custom base URL', async () => {
    process.env.OPENAI_BASE_URL = 'https://gateway.example.com/v1';
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.model('gpt-6-astra'),
      prompt: 'Weather in Paris?',
      tools: ['getWeather'],
      returnToolRequests: true,
      config: { transport: 'responses' },
    });
    expect(requests[0].url).toBe('https://gateway.example.com/v1/responses');
    expect(requests[0].body.tools).toEqual([
      expect.objectContaining({ type: 'function', name: 'getWeather' }),
    ]);
  });

  it.each([
    ['previousResponseId', 'resp_1'],
    ['reasoningSummary', 'auto'],
  ])('rejects %s over Chat Completions with no call', async (key, value) => {
    const { ai, requests } = setup();
    await expect(
      ai
        .generate({
          model: 'openai/gpt-5',
          prompt: 'hi',
          config: { [key]: value },
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(INVALID);
    expect(requests).toEqual([]);
  });

  it.each<[string, unknown]>([
    ['previousResponseId', null],
    ['previousResponseId', ''],
    ['reasoningSummary', null],
  ])('accepts %s: %j over Chat Completions', async (key, value) => {
    const { ai, requests } = setup();
    await ai.generate({
      model: 'openai/gpt-5',
      prompt: 'hi',
      config: { [key]: value },
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body).not.toHaveProperty(key);
  });

  it('rejects a built-in tool in config.tools over Chat Completions with no call', async () => {
    const { ai, requests } = setup();
    await expect(
      ai
        .generate({
          model: 'openai/gpt-5',
          prompt: 'hi',
          config: { tools: [{ type: 'web_search' }] },
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(INVALID);
    expect(requests).toEqual([]);
  });

  it('sends a built-in tool in config.tools to Chat Completions behind a custom base URL', async () => {
    process.env.OPENAI_BASE_URL = 'https://gateway.example.com/v1';
    const { ai, requests } = setup();
    await ai.generate({
      model: 'openai/gpt-5',
      prompt: 'hi',
      config: { tools: [{ type: 'web_search' }] },
    });
    expect(requests[0].url).toBe(
      'https://gateway.example.com/v1/chat/completions'
    );
    expect(requests[0].body.tools).toEqual([{ type: 'web_search' }]);
  });

  it.each([null, []])(
    'accepts config.tools: %j over Chat Completions',
    async (tools) => {
      const { ai, requests } = setup();
      await ai.generate({
        model: 'openai/gpt-5',
        prompt: 'hi',
        config: { tools },
      });
      expect(requests[0].url).toMatch(/\/chat\/completions$/);
      expect(requests[0].body).not.toHaveProperty('tools');
    }
  );

  it('sends reasoningEffort as reasoning_effort over Chat Completions, over a raw reasoning_effort', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: 'openai/gpt-5',
      prompt: 'hi',
      config: { reasoningEffort: 'low', reasoning_effort: 'high' },
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body.reasoning_effort).toBe('low');
    expect(requests[0].body).not.toHaveProperty('reasoningEffort');
  });

  it.each([null, ''])(
    'keeps a raw reasoning_effort when reasoningEffort is %j over Chat Completions',
    async (value) => {
      const { ai, requests } = setup();
      await ai.generate({
        model: 'openai/gpt-5',
        prompt: 'hi',
        config: { reasoningEffort: value, reasoning_effort: 'high' },
      });
      expect(requests[0].url).toMatch(/\/chat\/completions$/);
      expect(requests[0].body.reasoning_effort).toBe('high');
      expect(requests[0].body).not.toHaveProperty('reasoningEffort');
    }
  );

  it('sends timeout as an SDK request option over Chat Completions', async () => {
    const { Completions } =
      await import('openai/resources/chat/completions/completions.mjs');
    const create = vi.spyOn(Completions.prototype, 'create');
    const { ai, requests } = setup();
    await ai.generate({
      model: 'openai/gpt-5',
      prompt: 'hi',
      config: { timeout: 1000 },
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body).not.toHaveProperty('timeout');
    expect(create.mock.calls[0][1]).toMatchObject({ timeout: 1000 });
  });
});

describe('transport selection', () => {
  it('sends every text model over the plugin transport option', async () => {
    const { ai, requests } = setup('responses');
    await ai.generate({ model: openAI.model('gpt-5'), prompt: 'hi' });
    expect(requests[0].url).toMatch(/\/responses$/);
  });

  it('lets request config override the plugin option', async () => {
    const { ai, requests } = setup('responses');
    await ai.generate({
      model: openAI.model('gpt-5'),
      prompt: 'hi',
      config: { transport: 'chat_completions' },
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
  });

  it('sends a Responses-only model over Chat Completions when the option says so', async () => {
    const { ai, requests } = setup('chat_completions');
    await ai.generate({ model: openAI.model('o3-pro'), prompt: 'hi' });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
  });

  it('rejects an unknown plugin transport when the plugin is made', () => {
    expect(() =>
      openAI({
        apiKey: 'key',
        transport: 'auto' as unknown as 'responses',
      })
    ).toThrow(INVALID);
  });

  it('takes transport from config given by model name, as a prompt file does', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: 'openai/gpt-5',
      prompt: 'hi',
      config: { transport: 'responses', reasoningEffort: 'low' },
    });
    expect(requests[0].url).toMatch(/\/responses$/);
    expect(requests[0].body.reasoning).toEqual({ effort: 'low' });
  });

  it('sends a native output schema for an uncatalogued id over the Responses API', async () => {
    const { ai, requests } = setup();
    const res = await ai.generate({
      model: openAI.responsesModel('gpt-4.1-nano-2099-01-01'),
      prompt: 'Answer.',
      output: { schema: z.object({ answer: z.string() }) },
    });
    expect(requests[0].body.text).toEqual({
      format: expect.objectContaining({ type: 'json_schema' }),
    });
    expect(JSON.stringify(requests[0].body.input)).not.toContain(
      'Output should be in JSON format'
    );
    expect(res.output).toEqual({ answer: 'ok' });
  });
});

describe('responsesModel', () => {
  it('pins the Responses transport', () => {
    expect(openAI.responsesModel('gpt-5').config).toEqual({
      transport: 'responses',
    });
  });

  it('keeps the pin through withConfig and withVersion', () => {
    const ref = openAI.responsesModel('gpt-5', { store: true });
    expect(ref.withConfig({ temperature: 0 }).config).toEqual({
      temperature: 0,
      transport: 'responses',
    });
    expect(ref.withVersion('gpt-5-2025-08-07').config).toEqual({
      store: true,
      transport: 'responses',
    });
    expect(
      ref.withVersion('gpt-5-2025-08-07').withConfig({ store: false }).config
    ).toEqual({ store: false, transport: 'responses' });
  });

  it('keeps the pin over a transport in its config', () => {
    expect(
      // @ts-expect-error transport is not a responsesModel config key
      openAI.responsesModel('gpt-5', { transport: 'chat_completions' }).config
    ).toEqual({ transport: 'responses' });
  });

  it('yields to a transport in the request config', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.responsesModel('gpt-5'),
      prompt: 'hi',
      config: { transport: 'chat_completions' },
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
  });

  it('names the same action as model()', () => {
    expect(openAI.responsesModel('gpt-5').name).toBe(
      openAI.model('gpt-5').name
    );
  });
});

describe('version override', () => {
  const savedBaseUrl = process.env.OPENAI_BASE_URL;
  afterEach(() => {
    if (savedBaseUrl === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = savedBaseUrl;
  });

  it('sends a Responses-only version over the Responses API without streaming', async () => {
    const { ai, requests } = setup();
    const chunks: unknown[] = [];
    await ai.generate({
      model: openAI.model('gpt-5').withVersion('o3-pro'),
      prompt: 'hi',
      onChunk: (chunk) => chunks.push(chunk),
    });
    expect(requests).toHaveLength(1);
    expect(requests[0].url).toMatch(/\/v1\/responses$/);
    expect(requests[0].body.model).toBe('o3-pro');
    expect(requests[0].body).not.toHaveProperty('stream');
    expect(chunks).toHaveLength(1);
  });

  it('sends a chat version of a Responses-only model over Chat Completions', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.model('gpt-5.2-pro').withVersion('gpt-5'),
      prompt: 'hi',
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body.model).toBe('gpt-5');
  });

  it('keeps a Responses-only version on Chat Completions behind a custom base URL', async () => {
    process.env.OPENAI_BASE_URL = 'https://gateway.example.com/v1';
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.model('gpt-5').withVersion('o3-pro'),
      prompt: 'hi',
    });
    expect(requests[0].url).toBe(
      'https://gateway.example.com/v1/chat/completions'
    );
    expect(requests[0].body.model).toBe('o3-pro');
  });

  it('lets config transport win over the version default', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI
        .model('gpt-5', { transport: 'chat_completions' })
        .withVersion('o3-pro'),
      prompt: 'hi',
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body.model).toBe('o3-pro');
  });

  it('lets the plugin option win over the version default', async () => {
    const { ai, requests } = setup('chat_completions');
    await ai.generate({
      model: openAI.model('gpt-5').withVersion('o3-pro'),
      prompt: 'hi',
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
  });

  it('checks Chat Completions tool limits against the version', async () => {
    const { ai, requests } = setup();
    await expect(
      ai
        .generate({
          model: openAI.model('gpt-5').withVersion('gpt-6-astra'),
          prompt: 'Weather in Paris?',
          tools: ['getWeather'],
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(INVALID);
    expect(requests).toEqual([]);
  });
});

describe('previousResponseId threading', () => {
  const history: MessageData[] = [
    { role: 'system', content: [{ text: 'Be terse.' }] },
    { role: 'user', content: [{ text: 'one' }] },
    {
      role: 'model',
      content: [{ text: 'first' }],
      metadata: { openai: { responseId: 'resp_old', stored: true } },
    },
    { role: 'user', content: [{ text: 'two' }] },
    {
      role: 'model',
      content: [{ text: 'second' }],
      metadata: { openai: { responseId: 'resp_new', stored: true } },
    },
    { role: 'user', content: [{ text: 'three' }] },
  ];

  it('sends only the turns after the newest stored model message from the configured id on, and that id', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: history,
      config: { previousResponseId: 'resp_old' },
    });
    expect(body.previous_response_id).toBe('resp_new');
    expect(body.instructions).toBe('Be terse.');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'three' }] },
    ]);
  });

  it('sends a system message right after the chain point as a developer item', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        { role: 'system', content: [{ text: 'Be terse.' }] },
        { role: 'user', content: [{ text: 'u1' }] },
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: true } },
        },
        { role: 'system', content: [{ text: 'Now be verbose.' }] },
        { role: 'user', content: [{ text: 'u2' }] },
      ],
      config: { previousResponseId: 'resp_1' },
    });
    expect(body.previous_response_id).toBe('resp_1');
    expect(body.instructions).toBe('Be terse.');
    expect(body.input).toEqual([
      { role: 'developer', content: 'Now be verbose.' },
      { role: 'user', content: [{ type: 'input_text', text: 'u2' }] },
    ]);
  });

  it('does not resend a non-leading system message from before the chain point', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        { role: 'system', content: [{ text: 'Be terse.' }] },
        { role: 'user', content: [{ text: 'u1' }] },
        { role: 'system', content: [{ text: 'Answer with A or B.' }] },
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: true } },
        },
        { role: 'system', content: [{ text: 'Now be verbose.' }] },
        { role: 'user', content: [{ text: 'u2' }] },
      ],
      config: { previousResponseId: 'resp_1' },
    });
    expect(body.previous_response_id).toBe('resp_1');
    expect(body.instructions).toBe('Be terse.');
    expect(body.input).toEqual([
      { role: 'developer', content: 'Now be verbose.' },
      { role: 'user', content: [{ type: 'input_text', text: 'u2' }] },
    ]);
  });

  it('replays model messages without an id after the chain point', () => {
    const user = (text: string): MessageData => ({
      role: 'user',
      content: [{ text }],
    });
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        user('u1'),
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: true } },
        },
        user('u2'),
        { role: 'model', content: [{ text: 'm2' }] },
        user('u3'),
      ],
      config: { previousResponseId: 'resp_1' },
    });
    expect(body.previous_response_id).toBe('resp_1');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'u2' }] },
      { role: 'assistant', content: [{ type: 'output_text', text: 'm2' }] },
      { role: 'user', content: [{ type: 'input_text', text: 'u3' }] },
    ]);
  });

  it('chains onto the newest stored response, skipping unstored ids', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        { role: 'user', content: [{ text: 'u1' }] },
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: true } },
        },
        { role: 'user', content: [{ text: 'u2' }] },
        {
          role: 'model',
          content: [{ text: 'm2' }],
          metadata: { openai: { responseId: 'resp_2', stored: false } },
        },
        { role: 'user', content: [{ text: 'u3' }] },
      ],
      config: { previousResponseId: 'resp_1' },
    });
    expect(body.previous_response_id).toBe('resp_1');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'u2' }] },
      { role: 'assistant', content: [{ type: 'output_text', text: 'm2' }] },
      { role: 'user', content: [{ type: 'input_text', text: 'u3' }] },
    ]);
  });

  it('chains onto the configured id when a later message chained onto it was not stored', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        { role: 'user', content: [{ text: 'u1' }] },
        {
          role: 'model',
          content: [{ text: 'm0' }],
          metadata: { openai: { responseId: 'resp_0', stored: true } },
        },
        { role: 'user', content: [{ text: 'u2' }] },
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: {
            openai: {
              responseId: 'resp_1',
              previousResponseId: 'resp_0',
              stored: false,
            },
          },
        },
        { role: 'user', content: [{ text: 'u3' }] },
      ],
      config: { previousResponseId: 'resp_0' },
    });
    expect(body.previous_response_id).toBe('resp_0');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'u2' }] },
      { role: 'assistant', content: [{ type: 'output_text', text: 'm1' }] },
      { role: 'user', content: [{ type: 'input_text', text: 'u3' }] },
    ]);
  });

  it('chains onto the configured id and sends every message when no model message has it', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: history,
      config: { previousResponseId: 'resp_config' },
    });
    expect(body.previous_response_id).toBe('resp_config');
    expect(body.instructions).toBe('Be terse.');
    expect(body.input).toHaveLength(5);
  });

  it('never chains onto a stored response older than the configured id', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        ...history.slice(0, 4),
        {
          role: 'model',
          content: [{ text: 'second' }],
          metadata: { openai: { responseId: 'resp_new' } },
        },
        { role: 'user', content: [{ text: 'three' }] },
      ],
      config: { previousResponseId: 'resp_new' },
    });
    expect(body.previous_response_id).toBe('resp_new');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'three' }] },
    ]);
  });

  it('sends the whole history with the configured id when no model message has a stored id', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        { role: 'user', content: [{ text: 'u1' }] },
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: false } },
        },
        { role: 'user', content: [{ text: 'u2' }] },
      ],
      config: { previousResponseId: 'resp_config' },
    });
    expect(body.previous_response_id).toBe('resp_config');
    expect(body.input).toHaveLength(3);
  });

  it('sends the whole history with the configured id when no model message has an id', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        { role: 'user', content: [{ text: 'u1' }] },
        { role: 'model', content: [{ text: 'm1' }] },
        { role: 'user', content: [{ text: 'u2' }] },
      ],
      config: { previousResponseId: 'resp_config' },
    });
    expect(body.previous_response_id).toBe('resp_config');
    expect(body.input).toHaveLength(3);
  });

  it('uses the configured id when the history has none', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
      config: { previousResponseId: 'resp_config' },
    });
    expect(body.previous_response_id).toBe('resp_config');
    expect(body.store).toBe(true);
  });

  it('sends previousResponseId with store: false', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.responsesModel('gpt-5', {
        previousResponseId: 'resp_0',
        store: false,
      }),
      prompt: 'hi',
    });
    expect(requests[0].body.previous_response_id).toBe('resp_0');
    expect(requests[0].body.store).toBe(false);
  });

  it('treats previousResponseId: "" as unset', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: history,
      config: { previousResponseId: '' },
    });
    expect(body).not.toHaveProperty('previous_response_id', expect.anything());
    expect(body.store).toBe(false);
    expect(body.input).toHaveLength(5);
  });

  it('sends the whole history and no id when none is configured', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', { messages: history });
    expect(body).not.toHaveProperty('previous_response_id', expect.anything());
    expect(body.store).toBe(false);
    expect(body.input).toHaveLength(5);
  });

  it('advances a tool loop that chains onto a response in the history', async () => {
    const { fetch, requests } = fakeFetch();
    let call = 0;
    const loopFetch: Fetch = async (url, init) => {
      call++;
      if (call === 1) {
        await fetch(url, init);
        return new Response(
          JSON.stringify({
            ...responseOf('resp_1'),
            output: [
              {
                id: 'fc_1',
                type: 'function_call',
                call_id: 'call_1',
                name: 'getWeather',
                arguments: '{"city":"Paris"}',
                status: 'completed',
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } }
        );
      }
      return fetch(url, init);
    };
    const ai = genkit({
      plugins: [openAI({ apiKey: 'key', fetch: loopFetch })],
    });
    ai.defineTool(
      {
        name: 'getWeather',
        description: 'Weather',
        inputSchema: z.object({ city: z.string() }),
      },
      async () => 'sun'
    );
    await ai.generate({
      model: openAI.responsesModel('gpt-5', { previousResponseId: 'resp_0' }),
      messages: [
        { role: 'user', content: [{ text: 'Hi' }] },
        {
          role: 'model',
          content: [{ text: 'Hello' }],
          metadata: { openai: { responseId: 'resp_0', stored: true } },
        },
      ],
      prompt: 'Weather?',
      tools: ['getWeather'],
    });
    expect(requests.map((r) => r.body.previous_response_id)).toEqual([
      'resp_0',
      'resp_1',
    ]);
    expect(requests[0].body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'Weather?' }] },
    ]);
    expect(requests[1].body.input).toEqual([
      { type: 'function_call_output', call_id: 'call_1', output: 'sun' },
    ]);
  });

  it('advances a tool loop that chains onto an id not in the history', async () => {
    const requests: Recorded[] = [];
    const loopFetch: Fetch = async (url, init) => {
      const body = JSON.parse(String(init?.body));
      requests.push({ url: String(url), body });
      const id = `resp_${requests.length}`;
      const output =
        requests.length === 1
          ? [
              {
                id: 'fc_1',
                type: 'function_call',
                call_id: 'call_1',
                name: 'getWeather',
                arguments: '{"city":"Paris"}',
                status: 'completed',
              },
            ]
          : responseOf(id).output;
      return new Response(
        JSON.stringify({
          ...responseOf(id),
          previous_response_id: body.previous_response_id ?? null,
          output,
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      );
    };
    const ai = genkit({
      plugins: [openAI({ apiKey: 'key', fetch: loopFetch })],
    });
    ai.defineTool(
      {
        name: 'getWeather',
        description: 'Weather',
        inputSchema: z.object({ city: z.string() }),
      },
      async () => 'sun'
    );
    const response = await ai.generate({
      model: openAI.responsesModel('gpt-5', { previousResponseId: 'resp_0' }),
      prompt: 'Weather?',
      tools: ['getWeather'],
    });
    expect(requests.map((r) => r.body.previous_response_id)).toEqual([
      'resp_0',
      'resp_1',
    ]);
    expect(requests[1].body.input).toEqual([
      { type: 'function_call_output', call_id: 'call_1', output: 'sun' },
    ]);
    expect(response.message?.metadata?.openai).toMatchObject({
      responseId: 'resp_2',
      previousResponseId: 'resp_1',
    });
  });
});

describe('store: true chaining', () => {
  const user = (text: string): MessageData => ({
    role: 'user',
    content: [{ text }],
  });

  it('chains onto the newest stored response in the history', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        { role: 'system', content: [{ text: 'Be terse.' }] },
        user('u1'),
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: true } },
        },
        user('u2'),
        {
          role: 'model',
          content: [{ text: 'm2' }],
          metadata: { openai: { responseId: 'resp_2', stored: true } },
        },
        user('u3'),
      ],
      config: { store: true },
    });
    expect(body.previous_response_id).toBe('resp_2');
    expect(body.store).toBe(true);
    expect(body.instructions).toBe('Be terse.');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'u3' }] },
    ]);
  });

  it('skips model messages that were not stored and replays them', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        user('u1'),
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: true } },
        },
        user('u2'),
        {
          role: 'model',
          content: [{ text: 'm2' }],
          metadata: { openai: { responseId: 'resp_2', stored: false } },
        },
        user('u3'),
        { role: 'model', content: [{ text: 'm3' }] },
        user('u4'),
      ],
      config: { store: true },
    });
    expect(body.previous_response_id).toBe('resp_1');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'u2' }] },
      { role: 'assistant', content: [{ type: 'output_text', text: 'm2' }] },
      { role: 'user', content: [{ type: 'input_text', text: 'u3' }] },
      { role: 'assistant', content: [{ type: 'output_text', text: 'm3' }] },
      { role: 'user', content: [{ type: 'input_text', text: 'u4' }] },
    ]);
  });

  it('sends the whole history and no id when no model message was stored', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        user('u1'),
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: false } },
        },
        user('u2'),
      ],
      config: { store: true },
    });
    expect(body).not.toHaveProperty('previous_response_id', expect.anything());
    expect(body.store).toBe(true);
    expect(body.input).toHaveLength(3);
  });

  it.each([
    ['unset', undefined],
    ['false', false],
  ])('does not chain when store is %s', (_, store) => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [
        user('u1'),
        {
          role: 'model',
          content: [{ text: 'm1' }],
          metadata: { openai: { responseId: 'resp_1', stored: true } },
        },
        user('u2'),
      ],
      config: { store },
    });
    expect(body).not.toHaveProperty('previous_response_id', expect.anything());
    expect(body.store).toBe(false);
    expect(body.input).toHaveLength(3);
  });

  it('advances a tool loop onto each new response', async () => {
    const requests: Recorded[] = [];
    const loopFetch: Fetch = async (url, init) => {
      const body = JSON.parse(String(init?.body));
      requests.push({ url: String(url), body });
      const id = `resp_${requests.length}`;
      const output =
        requests.length === 1
          ? [
              {
                id: 'fc_1',
                type: 'function_call',
                call_id: 'call_1',
                name: 'getWeather',
                arguments: '{"city":"Paris"}',
                status: 'completed',
              },
            ]
          : responseOf(id).output;
      return new Response(
        JSON.stringify({
          ...responseOf(id),
          previous_response_id: body.previous_response_id ?? null,
          output,
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      );
    };
    const ai = genkit({
      plugins: [openAI({ apiKey: 'key', fetch: loopFetch })],
    });
    ai.defineTool(
      {
        name: 'getWeather',
        description: 'Weather',
        inputSchema: z.object({ city: z.string() }),
      },
      async () => 'sun'
    );
    await ai.generate({
      model: openAI.responsesModel('gpt-5', { store: true }),
      prompt: 'Weather?',
      tools: ['getWeather'],
    });
    expect(requests.map((r) => r.body.previous_response_id)).toEqual([
      undefined,
      'resp_1',
    ]);
    expect(requests[1].body.input).toEqual([
      { type: 'function_call_output', call_id: 'call_1', output: 'sun' },
    ]);
  });
});

describe('reasoning config', () => {
  it('composes reasoningEffort and reasoningSummary over a raw reasoning object', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5', {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
      config: {
        reasoning: { effort: 'high', generate_summary: 'auto' },
        reasoningEffort: 'low',
        reasoningSummary: 'concise',
      },
    });
    expect(body.reasoning).toEqual({
      effort: 'low',
      generate_summary: 'auto',
      summary: 'concise',
    });
  });

  it.each<[string, unknown]>([
    ['reasoningEffort', null],
    ['reasoningEffort', ''],
    ['reasoningSummary', null],
    ['reasoningSummary', ''],
  ])('treats %s: %j as unset', (key, value) => {
    const messages: MessageData[] = [
      { role: 'user', content: [{ text: 'hi' }] },
    ];
    expect(
      toOpenAIResponsesRequestBody('gpt-5', {
        messages,
        config: { reasoning: { effort: 'high' }, [key]: value },
      }).reasoning
    ).toEqual({ effort: 'high' });
    expect(
      toOpenAIResponsesRequestBody('gpt-5', {
        messages,
        config: { [key]: value },
      })
    ).not.toHaveProperty('reasoning');
  });
});

describe('encrypted reasoning include', () => {
  it.each([
    ['gpt-4.1-mini', 'a non-reasoning model', undefined],
    ['gpt-4o-mini', 'a non-reasoning model', undefined],
    ['my-model-1', 'an uncatalogued id', undefined],
    ['gpt-5.4-nano', 'a reasoning model', ['reasoning.encrypted_content']],
    ['o3', 'a reasoning model', ['reasoning.encrypted_content']],
    ['gpt-6-astra', 'a reasoning model', ['reasoning.encrypted_content']],
    ['gpt-6.1-sol', 'a reasoning model', ['reasoning.encrypted_content']],
    ['o3-pro', 'a Responses-only model', ['reasoning.encrypted_content']],
    [
      'gpt-5.4-nano-2026-03-17',
      'a snapshot of a reasoning model',
      ['reasoning.encrypted_content'],
    ],
  ])(
    'sets include for %s (%s) when store is false',
    async (model, _, include) => {
      const { ai, requests } = setup();
      await ai.generate({
        model: openAI.model(model),
        prompt: 'hi',
        config: { transport: 'responses' },
      });
      expect(requests[0].url).toMatch(/\/responses$/);
      expect(requests[0].body.include).toEqual(include);
    }
  );

  it('asks for no encrypted reasoning from a reasoning model with store true', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.model('gpt-5.4-nano'),
      prompt: 'hi',
      config: { transport: 'responses', store: true },
    });
    expect(requests[0].body).not.toHaveProperty('include');
  });

  it('keeps a caller include on a non-reasoning model', async () => {
    const { ai, requests } = setup();
    await ai.generate({
      model: openAI.model('gpt-4.1-mini'),
      prompt: 'hi',
      config: {
        transport: 'responses',
        include: ['message.output_text.logprobs'],
      },
    });
    expect(requests[0].body.include).toEqual(['message.output_text.logprobs']);
  });

  it.each([
    ['gpt-4.1-mini', 'gpt-5.4-nano', ['reasoning.encrypted_content']],
    ['gpt-5.4-nano', 'gpt-4.1-mini', undefined],
  ])(
    'follows config.version on %s set to %s',
    async (model, version, include) => {
      const { ai, requests } = setup();
      await ai.generate({
        model: openAI.model(model),
        prompt: 'hi',
        config: { transport: 'responses', version },
      });
      expect(requests[0].body.model).toBe(version);
      expect(requests[0].body.include).toEqual(include);
    }
  );
});
