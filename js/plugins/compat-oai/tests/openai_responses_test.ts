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

import { genkit, z } from 'genkit';
import { logger } from 'genkit/logging';
import type { ModelAction } from 'genkit/model';
import type { Fetch } from 'openai/core';
import type { Response as OpenAIResponse } from 'openai/resources/responses/responses.mjs';
import 'openai/shims/web';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { openAICompatible } from '../src/index.js';
import { openAI } from '../src/openai/index.js';
import { SERVED_RESPONSES_ONLY_MODELS } from '../src/openai/transport-data.js';
import {
  fromOpenAIResponse,
  toOpenAIResponsesRequestBody,
} from '../src/responses.js';

/** Builds a Response with the given fields over a completed, empty base. */
function fakeResponse(overrides: Partial<OpenAIResponse> = {}): OpenAIResponse {
  return {
    id: 'resp_1',
    created_at: 0,
    output_text: '',
    error: null,
    incomplete_details: null,
    instructions: null,
    metadata: null,
    model: 'o3-pro',
    object: 'response',
    output: [],
    parallel_tool_calls: false,
    temperature: null,
    tool_choice: 'auto',
    tools: [],
    top_p: null,
    status: 'completed',
    ...overrides,
  };
}

/** A Response whose only output item is an assistant text message. */
function textResponse(text: string): OpenAIResponse {
  return fakeResponse({
    output: [
      {
        id: 'msg_1',
        type: 'message',
        role: 'assistant',
        status: 'completed',
        content: [{ type: 'output_text', text, annotations: [] }],
      },
    ],
  });
}

const CHAT_COMPLETION = {
  id: 'chatcmpl-1',
  object: 'chat.completion',
  created: 0,
  model: 'o3-pro',
  choices: [
    {
      index: 0,
      finish_reason: 'stop',
      message: { role: 'assistant', content: 'from chat' },
    },
  ],
};

interface Recorded {
  url: string;
  body: Record<string, unknown>;
  timeout?: unknown;
}

/**
 * A `fetch` for the OpenAI client that records each request and answers
 * `/responses` with the queued Response and `/chat/completions` with a fixed
 * completion.
 */
function fakeFetch(queue: unknown[] = []) {
  const requests: Recorded[] = [];
  const fetch: Fetch = async (url, init) => {
    requests.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    const body = String(url).endsWith('/responses')
      ? (queue.shift() ?? textResponse('ok'))
      : CHAT_COMPLETION;
    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  return { fetch, requests };
}

const USER_HI = [{ role: 'user' as const, content: [{ text: 'hi' }] }];

describe('toOpenAIResponsesRequestBody', () => {
  it('hoists leading system messages into instructions', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        { role: 'system', content: [{ text: 'one' }] },
        { role: 'system', content: [{ text: 'two' }] },
        { role: 'user', content: [{ text: 'hi' }] },
        { role: 'system', content: [{ text: 'later' }] },
      ],
      config: { instructions: 'from config' },
    });
    expect(body.instructions).toBe('one\n\ntwo\n\nfrom config');
    expect(body.input).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'hi' }] },
      { role: 'developer', content: 'later' },
    ]);
  });

  it('omits instructions when there are none', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', { messages: USER_HI });
    expect(body).not.toHaveProperty('instructions');
  });

  it('rejects non-text parts in a system message', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: [
          { role: 'system', content: [{ media: { url: 'https://x/y.png' } }] },
        ],
      })
    ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });

  it('converts user media into input content', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        {
          role: 'user',
          content: [
            { media: { url: 'https://example.com/cat.png' } },
            {
              media: {
                url: 'data:application/pdf;base64,QUJD',
                contentType: 'application/pdf',
              },
            },
          ],
        },
      ],
      config: { visualDetailLevel: 'high' },
    });
    expect(body.input).toEqual([
      {
        role: 'user',
        content: [
          {
            type: 'input_image',
            detail: 'high',
            image_url: 'https://example.com/cat.png',
          },
          {
            type: 'input_file',
            filename: 'file.pdf',
            file_data: 'data:application/pdf;base64,QUJD',
          },
        ],
      },
    ]);
  });

  it('names a file by its explicit content type over the data URL type', () => {
    const url = 'data:application/octet-stream;base64,QUJD';
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        {
          role: 'user',
          content: [{ media: { url, contentType: 'application/pdf' } }],
        },
      ],
    });
    expect(body.input).toEqual([
      {
        role: 'user',
        content: [{ type: 'input_file', filename: 'file.pdf', file_data: url }],
      },
    ]);
  });

  it('replays each text and data part of a model message as its own entry', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        {
          role: 'model',
          content: [
            { reasoning: 'thinking' },
            { text: 'First.' },
            { data: { colour: 'blue' } },
            { custom: { anything: true } },
          ],
        },
        { role: 'model', content: [{ reasoning: 'only thoughts' }] },
      ],
    });
    expect(body.input).toEqual([
      {
        role: 'assistant',
        content: [
          { type: 'output_text', text: 'First.' },
          { type: 'output_text', text: '{"colour":"blue"}' },
        ],
      },
    ]);
  });

  it('drops media in a model message, with a warning', () => {
    const warn = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        { role: 'model', content: [{ media: { url: 'https://x/y.png' } }] },
      ],
    });
    expect(body.input).toEqual([]);
    expect(warn).toHaveBeenCalledWith(
      expect.stringMatching(/^Not sending media from a model message/)
    );
    warn.mockRestore();
  });

  it('accepts media types with parameters', () => {
    const pdf = 'data:application/pdf;charset=binary;base64,QUJD';
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        {
          role: 'user',
          content: [
            { media: { url: pdf } },
            {
              media: {
                url: pdf,
                contentType: 'Application/PDF; charset=binary',
              },
            },
            {
              media: {
                url: 'https://example.com/cat.png',
                contentType: 'Image/PNG; q=1',
              },
            },
          ],
        },
      ],
    });
    const file = { type: 'input_file', filename: 'file.pdf', file_data: pdf };
    expect(body.input).toEqual([
      {
        role: 'user',
        content: [
          file,
          file,
          {
            type: 'input_image',
            detail: 'auto',
            image_url: 'https://example.com/cat.png',
          },
        ],
      },
    ]);
  });

  it.each([
    [{ url: 'data:audio/wav;base64,QUJD' }],
    [{ url: 'https://example.com/clip.mp4', contentType: 'video/mp4' }],
    [
      {
        url: 'data:audio/wav;base64,QUJD',
        contentType: 'Audio/WAV; rate=8000',
      },
    ],
  ])('rejects audio and video user media %j', (media) => {
    expect(() =>
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: [{ role: 'user', content: [{ media }] }],
      })
    ).toThrow(
      expect.objectContaining({
        status: 'INVALID_ARGUMENT',
        message: expect.stringMatching(/audio or video input/),
      })
    );
  });

  it('maps declared config onto Responses fields and keeps zero values', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: {
        version: 'o3-pro-2025-06-10',
        temperature: 0,
        topP: 0,
        maxOutputTokens: 128,
      },
    });
    expect(body).toStrictEqual({
      model: 'o3-pro-2025-06-10',
      input: [],
      max_output_tokens: 128,
      temperature: 0,
      top_p: 0,
      store: false,
    });
  });

  it('lets declared fields win over raw passthrough keys', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: {
        maxOutputTokens: 10,
        max_output_tokens: 99,
        topP: 0.5,
        top_p: 0.9,
        temperature: 0.2,
        model: 'other',
      },
    });
    expect(body.max_output_tokens).toBe(10);
    expect(body.top_p).toBe(0.5);
    expect(body.temperature).toBe(0.2);
    expect(body.model).toBe('o3-pro');
  });

  it('sends raw max_output_tokens and top_p when the declared fields are unset', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: { max_output_tokens: 77, top_p: 0.3 },
    });
    expect(body.max_output_tokens).toBe(77);
    expect(body.top_p).toBe(0.3);
  });

  it('sends store: false unless set', () => {
    expect(toOpenAIResponsesRequestBody('o3-pro', { messages: [] }).store).toBe(
      false
    );
    expect(
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: [],
        config: { store: true },
      }).store
    ).toBe(true);
  });

  it('sends no include', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', { messages: [] });
    expect(body).not.toHaveProperty('include');
  });

  it('drops config keys with no Responses equivalent', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: {
        topK: 3,
        stopSequences: ['x'],
        frequencyPenalty: 1,
        presencePenalty: 1,
        logProbs: true,
        visualDetailLevel: 'low',
        apiKey: 'secret',
        timeout: 1000,
        transport: 'responses',
      },
    });
    expect(Object.keys(body).sort()).toEqual(['input', 'model', 'store']);
  });

  it('warns once, naming the keys it drops', () => {
    const warn = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: {
        topK: 3,
        stopSequences: ['x'],
        frequencyPenalty: 1,
        presencePenalty: 1,
        logProbs: true,
      },
    });
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledWith(
      expect.stringContaining(
        'topK, stopSequences, frequencyPenalty, presencePenalty, logProbs'
      )
    );
    warn.mockRestore();
  });

  it('does not warn for unset, zero, empty or logprob keys it sends', () => {
    const warn = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: {
        topK: 0,
        frequencyPenalty: 0,
        presencePenalty: 0,
        stopSequences: [],
        logProbs: true,
        topLogProbs: 2,
      },
    });
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  it('sends topLogProbs as top_logprobs and asks for the logprobs', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: { topLogProbs: 2, logProbs: true },
    });
    expect(body).toHaveProperty('top_logprobs', 2);
    expect(body.include).toEqual(['message.output_text.logprobs']);
    expect(body).not.toHaveProperty('logprobs');
  });

  it('keeps caller include entries once when top_logprobs is set', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: {
        top_logprobs: 3,
        include: [
          'reasoning.encrypted_content',
          'message.output_text.logprobs',
        ],
      },
    });
    expect(body).toHaveProperty('top_logprobs', 3);
    expect(body.include).toEqual([
      'message.output_text.logprobs',
      'reasoning.encrypted_content',
    ]);
  });

  it('leaves include alone without top_logprobs', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: { include: ['reasoning.encrypted_content'] },
    });
    expect(body.include).toEqual(['reasoning.encrypted_content']);
  });

  it('passes undeclared keys through', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: { reasoning: { effort: 'high' }, previous_response_id: 'r_0' },
    });
    expect(body.reasoning).toEqual({ effort: 'high' });
    expect(body.previous_response_id).toBe('r_0');
  });

  it.each([
    [{ stream: true }, 'INVALID_ARGUMENT'],
    [{ background: true }, 'INVALID_ARGUMENT'],
    [{ tools: [{ type: 'web_search' }] }, 'UNIMPLEMENTED'],
  ])('rejects config %j', (config, status) => {
    expect(() =>
      toOpenAIResponsesRequestBody('o3-pro', { messages: [], config })
    ).toThrow(expect.objectContaining({ status }));
  });

  it('rejects Genkit tools until tool calling is supported', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: [],
        tools: [{ name: 'lookup', description: 'looks things up' }],
      })
    ).toThrow(expect.objectContaining({ status: 'UNIMPLEMENTED' }));
  });

  describe('output format', () => {
    const schema = {
      type: 'object',
      properties: { a: { type: 'string' } },
    };

    it('sends a json schema with strict: false when strict is unset', () => {
      const body = toOpenAIResponsesRequestBody('o3-pro', {
        messages: [],
        output: { format: 'json', schema },
      });
      expect(body.text).toEqual({
        format: { type: 'json_schema', name: 'output', strict: false, schema },
      });
    });

    it('closes object schemas under strict: true', () => {
      const body = toOpenAIResponsesRequestBody('o3-pro', {
        messages: [],
        output: { format: 'json', schema },
        config: { strict: true },
      });
      expect(body.text?.format).toEqual({
        type: 'json_schema',
        name: 'output',
        strict: true,
        schema: {
          type: 'object',
          properties: { a: { type: 'string' } },
          additionalProperties: false,
        },
      });
      expect(body).not.toHaveProperty('strict');
    });

    it('passes strict: false through', () => {
      const body = toOpenAIResponsesRequestBody('o3-pro', {
        messages: [],
        output: { format: 'json', schema },
        config: { strict: false },
      });
      expect(body.text?.format).toMatchObject({ strict: false, schema });
    });

    it('rejects strict: true without a json schema', () => {
      expect(() =>
        toOpenAIResponsesRequestBody('o3-pro', {
          messages: [],
          config: { strict: true },
        })
      ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
    });

    it('wraps a scalar root when the host needs an object root', () => {
      const body = toOpenAIResponsesRequestBody(
        'o3-pro',
        {
          messages: [],
          output: { format: 'json', schema: { type: 'number' } },
        },
        { objectSchemaRoot: true }
      );
      expect(body.text?.format).toMatchObject({
        schema: {
          type: 'object',
          properties: { value: { type: 'number' } },
          required: ['value'],
          additionalProperties: false,
        },
      });
    });

    it('maps schemaless json and text output', () => {
      expect(
        toOpenAIResponsesRequestBody('o3-pro', {
          messages: [],
          output: { format: 'json' },
          config: { text: { verbosity: 'low' } },
        }).text
      ).toEqual({ verbosity: 'low', format: { type: 'json_object' } });
      expect(
        toOpenAIResponsesRequestBody('o3-pro', {
          messages: [],
          output: { format: 'text' },
        }).text
      ).toEqual({ format: { type: 'text' } });
    });
  });
});

describe('fromOpenAIResponse', () => {
  it('converts text, reasoning summaries and usage', () => {
    const result = fromOpenAIResponse(
      fakeResponse({
        output: [
          {
            id: 'rs_1',
            type: 'reasoning',
            summary: [
              { type: 'summary_text', text: 'a' },
              { type: 'summary_text', text: 'b' },
            ],
          },
          ...textResponse('hello').output,
        ],
        usage: {
          input_tokens: 10,
          output_tokens: 20,
          total_tokens: 30,
          input_tokens_details: { cached_tokens: 4 },
          output_tokens_details: { reasoning_tokens: 7 },
        },
      })
    );
    expect(result.finishReason).toBe('stop');
    expect(result.message?.content).toEqual([
      { reasoning: 'a' },
      { reasoning: 'b' },
      { text: 'hello' },
    ]);
    expect(result.usage).toEqual({
      inputTokens: 10,
      outputTokens: 20,
      totalTokens: 30,
      thoughtsTokens: 7,
      cachedContentTokens: 4,
    });
  });

  it('parses json output, including truncated json', () => {
    expect(
      fromOpenAIResponse(textResponse('{"a":1}'), { jsonMode: true }).message
        ?.content
    ).toEqual([{ data: { a: 1 } }]);
    expect(
      fromOpenAIResponse(textResponse('{"a":[1,2'), { jsonMode: true }).message
        ?.content
    ).toEqual([{ data: { a: [1, 2] } }]);
  });

  it('unwraps a wrapped scalar root', () => {
    expect(
      fromOpenAIResponse(textResponse('{"value":3}'), {
        jsonMode: true,
        unwrapRoot: true,
      }).message?.content
    ).toEqual([{ data: 3 }]);
  });

  it('maps a refusal to blocked with the refusal as finishMessage', () => {
    const result = fromOpenAIResponse(
      fakeResponse({
        output: [
          {
            id: 'msg_1',
            type: 'message',
            role: 'assistant',
            status: 'completed',
            content: [{ type: 'refusal', refusal: 'I cannot help.' }],
          },
        ],
      })
    );
    expect(result.finishReason).toBe('blocked');
    expect(result.finishMessage).toBe('I cannot help.');
    expect(result.message?.content).toEqual([]);
  });

  it.each<['max_output_tokens' | 'content_filter', string]>([
    ['max_output_tokens', 'length'],
    ['content_filter', 'blocked'],
  ])('maps incomplete reason %s to %s', (reason, finishReason) => {
    const result = fromOpenAIResponse(
      fakeResponse({ status: 'incomplete', incomplete_details: { reason } })
    );
    expect(result.finishReason).toBe(finishReason);
  });

  it('explains a cancelled response', () => {
    const result = fromOpenAIResponse(fakeResponse({ status: 'cancelled' }));
    expect(result.finishReason).toBe('aborted');
    expect(result.finishMessage).toBe('Response cancelled.');
  });

  it('throws the error of a failed response', () => {
    expect(() =>
      fromOpenAIResponse(
        fakeResponse({
          status: 'failed',
          error: { code: 'server_error', message: 'boom' },
        })
      )
    ).toThrow(/server_error.*boom/);
  });

  it.each([
    ['rate_limit_exceeded', 'RESOURCE_EXHAUSTED'],
    ['insufficient_quota', 'RESOURCE_EXHAUSTED'],
    ['context_length_exceeded', 'INVALID_ARGUMENT'],
    ['server_error', 'INTERNAL'],
    ['vector_store_timeout', 'DEADLINE_EXCEEDED'],
    ['invalid_prompt', 'INVALID_ARGUMENT'],
    ['invalid_image_format', 'INVALID_ARGUMENT'],
    ['image_too_large', 'INVALID_ARGUMENT'],
    ['something_new', 'UNKNOWN'],
  ])('maps failure code %s to %s', (code, status) => {
    const error = { code, message: 'boom' } as OpenAIResponse['error'];
    expect(() =>
      fromOpenAIResponse(fakeResponse({ status: 'failed', error }))
    ).toThrow(expect.objectContaining({ status }));
  });

  it('maps a failure without an error payload to UNKNOWN', () => {
    expect(() =>
      fromOpenAIResponse(fakeResponse({ status: 'failed' }))
    ).toThrow(expect.objectContaining({ status: 'UNKNOWN' }));
  });

  it.each([
    'function_call',
    'web_search_call',
    'code_interpreter_call',
    'image_generation_call',
    'computer_call',
    'future_call',
  ])('rejects a %s output item', (type) => {
    const item = { id: 'x_1', type } as unknown as OpenAIResponse['output'][0];
    expect(() => fromOpenAIResponse(fakeResponse({ output: [item] }))).toThrow(
      expect.objectContaining({ status: 'UNIMPLEMENTED' })
    );
  });
});

describe('openAI plugin with Responses-only models', () => {
  const savedBaseUrl = process.env.OPENAI_BASE_URL;
  beforeEach(() => {
    delete process.env.OPENAI_BASE_URL;
  });
  afterEach(() => {
    vi.restoreAllMocks();
    if (savedBaseUrl === undefined) delete process.env.OPENAI_BASE_URL;
    else process.env.OPENAI_BASE_URL = savedBaseUrl;
  });

  it('registers the served Responses-only models at startup', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const names = (await plugin.init!()).map(
      (a) => (a as ModelAction).__action.name
    );
    for (const id of SERVED_RESPONSES_ONLY_MODELS) {
      expect(names).toContain(`openai/${id}`);
    }
    expect(names).not.toContain('openai/o1-pro');
    expect(names).not.toContain('openai/o3-pro');
    expect(names).not.toContain('openai/gpt-5-pro');
    expect(names).not.toContain('openai/gpt-5.6-cyber');
  });

  it('gives Responses-only refs the Responses config schema', () => {
    const keys = Object.keys(openAI.model('o3-pro').configSchema!.shape);
    expect(keys).toEqual(
      expect.arrayContaining(['transport', 'store', 'strict', 'timeout'])
    );
    expect(keys).not.toContain('topK');
    expect(keys).not.toContain('frequencyPenalty');
  });

  it('sends a Responses-only model to /v1/responses on the OpenAI host', async () => {
    const { fetch, requests } = fakeFetch([textResponse('hello')]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const res = await ai.generate({
      model: openAI.model('o3-pro'),
      prompt: 'hi',
    });
    expect(res.text).toBe('hello');
    expect(requests.map((r) => r.url)).toEqual([
      'https://api.openai.com/v1/responses',
    ]);
    expect(requests[0].body).toEqual({
      model: 'o3-pro',
      input: [{ role: 'user', content: [{ type: 'input_text', text: 'hi' }] }],
      store: false,
    });
  });

  it('sends no request for audio or video user media', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await expect(
      ai
        .generate({
          model: openAI.model('o3-pro'),
          prompt: [{ media: { url: 'data:audio/wav;base64,QUJD' } }],
        })
        .then((r) => r.throwIfError())
    ).rejects.toMatchObject({ status: 'INVALID_ARGUMENT' });
    expect(requests).toEqual([]);
  });

  it('routes an unregistered Responses-only id by name', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await ai.generate({ model: 'openai/gpt-5.1-codex-mini', prompt: 'hi' });
    expect(requests[0].url).toMatch(/\/responses$/);
  });

  it('routes on config.version', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await ai.generate({
      model: openAI.model('gpt-5.2-pro').withVersion('gpt-5'),
      prompt: 'hi',
    });
    await ai.generate({
      model: openAI.model('gpt-5.2-pro').withVersion('o3-pro-2025-06-10'),
      prompt: 'hi',
    });
    expect(requests.map((r) => [r.url, r.body.model])).toEqual([
      ['https://api.openai.com/v1/chat/completions', 'gpt-5'],
      ['https://api.openai.com/v1/responses', 'o3-pro-2025-06-10'],
    ]);
  });

  it('defaults to Chat Completions behind a custom base URL', async () => {
    process.env.OPENAI_BASE_URL = 'https://gateway.example.com/v1';
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const res = await ai.generate({ model: 'openai/o3-pro', prompt: 'hi' });
    expect(res.text).toBe('from chat');
    expect(requests[0].url).toBe(
      'https://gateway.example.com/v1/chat/completions'
    );
  });

  it('honours an explicit transport in both directions', async () => {
    process.env.OPENAI_BASE_URL = 'https://gateway.example.com/v1';
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await ai.generate({
      model: 'openai/o3-pro',
      prompt: 'hi',
      config: { transport: 'responses' },
    });
    delete process.env.OPENAI_BASE_URL;
    const other = fakeFetch();
    const ai2 = genkit({
      plugins: [openAI({ apiKey: 'key', fetch: other.fetch })],
    });
    await ai2.generate({
      model: 'openai/o3-pro',
      prompt: 'hi',
      config: { transport: 'chat_completions' },
    });
    expect(requests[0].url).toMatch(/\/responses$/);
    expect(other.requests[0].url).toMatch(/\/chat\/completions$/);
    expect(other.requests[0].body).not.toHaveProperty('transport');
  });

  it('sends timeout as an SDK request option on the chat transport', async () => {
    const { Completions } =
      await import('openai/resources/chat/completions/completions.mjs');
    const create = vi.spyOn(Completions.prototype, 'create');
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await ai.generate({
      model: 'openai/o3-pro',
      prompt: 'hi',
      config: { transport: 'chat_completions', timeout: 1000 },
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body).not.toHaveProperty('timeout');
    expect(create.mock.calls[0][1]).toMatchObject({ timeout: 1000 });
  });

  it.each([null, '', '600000'])(
    'ignores a non-number timeout %j on both transports',
    async (timeout) => {
      const { fetch, requests } = fakeFetch();
      const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
      for (const transport of ['chat_completions', 'responses']) {
        const res = await ai.generate({
          model: 'openai/o3-pro',
          prompt: 'hi',
          config: { transport, timeout },
        });
        expect(res.finishReason).toBe('stop');
      }
      expect(requests.map((r) => r.url)).toEqual([
        'https://api.openai.com/v1/chat/completions',
        'https://api.openai.com/v1/responses',
      ]);
    }
  );

  it('sends maxOutputTokens on the chat transport', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await ai.generate({
      model: 'openai/o3-pro',
      prompt: 'hi',
      config: { transport: 'chat_completions', maxOutputTokens: 100 },
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body.max_completion_tokens).toBe(100);
  });

  it('rejects an unknown transport value', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await expect(
      ai
        .generate({
          model: 'openai/o3-pro',
          prompt: 'hi',
          config: { transport: 'Responses' },
        })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
    expect(requests).toEqual([]);
  });

  it('treats transport: null as unset', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await ai.generate({
      model: 'openai/o3-pro',
      prompt: 'hi',
      config: { transport: null },
    });
    expect(requests[0].url).toMatch(/\/responses$/);
    expect(requests[0].body).not.toHaveProperty('transport');
  });

  it('sends an output schema natively through text.format', async () => {
    const { fetch, requests } = fakeFetch([textResponse('{"value":7}')]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const { output } = await ai.generate({
      model: openAI.model('o3-pro'),
      prompt: 'pick',
      output: { schema: z.number() },
    });
    expect(output).toBe(7);
    expect(requests[0].body.text).toMatchObject({
      format: {
        type: 'json_schema',
        strict: false,
        schema: { properties: { value: { type: 'number' } } },
      },
    });
    expect(JSON.stringify(requests[0].body.input)).not.toContain('schema');
  });

  it('answers a streaming caller with one chunk', async () => {
    const { fetch } = fakeFetch([textResponse('whole reply')]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const { stream, response } = ai.generateStream({
      model: openAI.model('o3-pro'),
      prompt: 'hi',
    });
    const chunks: string[] = [];
    for await (const chunk of stream) chunks.push(chunk.text);
    expect(chunks).toEqual(['whole reply']);
    expect((await response).text).toBe('whole reply');
  });

  it('forwards config.timeout as an SDK request option', async () => {
    const { Responses } =
      await import('openai/resources/responses/responses.mjs');
    const create = vi.spyOn(Responses.prototype, 'create');
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const res = await ai.generate({
      model: openAI.model('o3-pro', { timeout: 5000 }),
      prompt: 'hi',
    });
    expect(res.text).toBe('ok');
    expect(requests[0].body).not.toHaveProperty('timeout');
    expect(create.mock.calls[0][1]).toMatchObject({ timeout: 5000 });
  });

  it('maps an API error to a GenkitError status', async () => {
    const fetch: Fetch = async () =>
      new Response(
        JSON.stringify({ error: { message: 'bad', type: 'invalid' } }),
        { status: 400, headers: { 'content-type': 'application/json' } }
      );
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await expect(
      ai
        .generate({ model: openAI.model('o3-pro'), prompt: 'hi' })
        .then((r) => r.throwIfError())
    ).rejects.toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });
});

describe('client timeouts and aborts', () => {
  /** A `fetch` that never answers and rejects when its signal aborts. */
  const hangingFetch: Fetch = (_url, init) =>
    new Promise((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () =>
        reject(new DOMException('aborted', 'AbortError'))
      );
    });

  const ai = genkit({
    plugins: [openAI({ apiKey: 'key', fetch: hangingFetch, maxRetries: 0 })],
  });

  it('maps a client timeout to DEADLINE_EXCEEDED', async () => {
    const res = await ai.generate({
      model: 'openai/o3-pro',
      prompt: 'hi',
      config: { timeout: 5 },
    });
    expect(res.error?.status).toBe('DEADLINE_EXCEEDED');
  });

  it('maps a caller abort to CANCELLED', async () => {
    const res = await ai.generate({
      model: 'openai/o3-pro',
      prompt: 'hi',
      abortSignal: AbortSignal.timeout(5),
    });
    expect(res.error?.status).toBe('CANCELLED');
  });
});

describe('Chat Completions transport key', () => {
  it('strips transport: chat_completions from the chat wire', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    await ai.generate({
      model: openAI.model('gpt-5'),
      prompt: 'hi',
      config: { transport: 'chat_completions' } as Record<string, unknown>,
    });
    expect(requests[0].url).toMatch(/\/chat\/completions$/);
    expect(requests[0].body).not.toHaveProperty('transport');
  });

  it.each(['responses', 'auto', 'Responses'])(
    'rejects transport %s on a chat-only model',
    async (transport) => {
      const { fetch, requests } = fakeFetch();
      const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
      await expect(
        ai
          .generate({
            model: openAI.model('gpt-5'),
            prompt: 'hi',
            config: { transport } as Record<string, unknown>,
          })
          .then((r) => r.throwIfError())
      ).rejects.toThrow(
        expect.objectContaining({ status: 'INVALID_ARGUMENT' })
      );
      expect(requests).toEqual([]);
    }
  );

  it('sends transport as a raw key on other providers', async () => {
    const { fetch, requests } = fakeFetch();
    const ai = genkit({
      plugins: [
        openAICompatible({
          name: 'local',
          apiKey: 'key',
          baseURL: 'http://localhost:1/v1',
          fetch,
        }),
      ],
    });
    await ai.generate({
      model: 'local/llama',
      prompt: 'hi',
      config: { transport: 'responses' },
    });
    expect(requests[0].body.transport).toBe('responses');
  });
});
