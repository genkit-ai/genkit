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

import { genkit, z, type Part } from 'genkit';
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
 * `/responses` with the queued Response (or, for a streaming request, the
 * queued list of SSE events) and `/chat/completions` with a fixed completion.
 * `eventHeader: false` sends SSE events with no `event:` line; `holdOpen`
 * keeps the stream open after its events until the request is aborted.
 */
function fakeFetch(
  queue: unknown[] = [],
  { eventHeader = true, holdOpen = false } = {}
) {
  const requests: Recorded[] = [];
  const fetch: Fetch = async (url, init) => {
    const sent = JSON.parse(String(init?.body));
    requests.push({ url: String(url), body: sent });
    const body = String(url).endsWith('/responses')
      ? (queue.shift() ?? textResponse('ok'))
      : CHAT_COMPLETION;
    if (sent.stream) {
      const events = (body as { type: string }[])
        .map(
          (e) =>
            `${eventHeader ? `event: ${e.type}\n` : ''}data: ${JSON.stringify(e)}\n\n`
        )
        .join('');
      const signal = init?.signal;
      const sseBody = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(events));
          if (!holdOpen) return controller.close();
          signal?.addEventListener('abort', () =>
            controller.error(
              new DOMException('This operation was aborted', 'AbortError')
            )
          );
        },
      });
      return new Response(sseBody, {
        status: 200,
        headers: { 'content-type': 'text/event-stream' },
      });
    }
    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  return { fetch, requests };
}

/** The parts of a result without their `metadata`. */
function bareContent(result: { message?: { content: Part[] } }) {
  return (result.message?.content ?? []).map(
    ({ metadata: _m, ...part }) => part
  );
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

  it('asks for encrypted reasoning only when store is false', () => {
    const reasoning = { reasoning: true };
    expect(
      toOpenAIResponsesRequestBody('o3-pro', { messages: [] }, {}, reasoning)
        .include
    ).toEqual(['reasoning.encrypted_content']);
    expect(
      toOpenAIResponsesRequestBody(
        'o3-pro',
        { messages: [], config: { store: true } },
        {},
        reasoning
      )
    ).not.toHaveProperty('include');
  });

  it('asks for no encrypted reasoning for a model not marked reasoning', () => {
    expect(
      toOpenAIResponsesRequestBody('gpt-4.1-mini', { messages: [] })
    ).not.toHaveProperty('include');
  });

  it('merges caller include entries with encrypted reasoning once', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [],
      config: {
        include: ['file_search_call.results', 'reasoning.encrypted_content'],
      },
    });
    expect(body.include).toEqual([
      'file_search_call.results',
      'reasoning.encrypted_content',
    ]);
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
    const body = toOpenAIResponsesRequestBody(
      'o3-pro',
      { messages: [], config: { topLogProbs: 2, logProbs: true } },
      {},
      { reasoning: true }
    );
    expect(body).toHaveProperty('top_logprobs', 2);
    expect(body.include).toEqual([
      'message.output_text.logprobs',
      'reasoning.encrypted_content',
    ]);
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

  it('rejects a caller include that is not an array', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: [],
        config: { include: 'reasoning.encrypted_content' },
      })
    ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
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
  ])('rejects config %j', (config, status) => {
    expect(() =>
      toOpenAIResponsesRequestBody('o3-pro', { messages: [], config })
    ).toThrow(expect.objectContaining({ status }));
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
    expect(bareContent(result)).toEqual([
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
      bareContent(
        fromOpenAIResponse(textResponse('{"a":1}'), { jsonMode: true })
      )
    ).toEqual([{ data: { a: 1 } }]);
    expect(
      bareContent(
        fromOpenAIResponse(textResponse('{"a":[1,2'), { jsonMode: true })
      )
    ).toEqual([{ data: { a: [1, 2] } }]);
  });

  it('unwraps a wrapped scalar root', () => {
    expect(
      bareContent(
        fromOpenAIResponse(textResponse('{"value":3}'), {
          jsonMode: true,
          unwrapRoot: true,
        })
      )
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
    'computer_call',
    'local_shell_call',
    'shell_call',
    'apply_patch_call',
    'mcp_approval_request',
    'custom_tool_call',
  ])('rejects a %s output item, which needs the caller to act', (type) => {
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
      include: ['reasoning.encrypted_content'],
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

  it('answers a streaming caller of a non-streaming model with one chunk', async () => {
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

  it('does not stream a non-streaming config.version', async () => {
    const { fetch, requests } = fakeFetch([textResponse('whole reply')]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const { stream, response } = ai.generateStream({
      model: openAI.model('gpt-5.2-pro').withVersion('o3-pro'),
      prompt: 'hi',
    });
    const chunks: string[] = [];
    for await (const chunk of stream) chunks.push(chunk.text);
    expect(chunks).toEqual(['whole reply']);
    expect((await response).text).toBe('whole reply');
    expect(requests[0].body).not.toHaveProperty('stream');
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

  it.each(['auto', 'Responses'])(
    'rejects the unknown transport %s',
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

/** SSE events of a streamed reply, ending in the given terminal response. */
function sse(
  events: Record<string, unknown>[],
  terminal: OpenAIResponse | undefined
) {
  const all = [...events];
  if (terminal) {
    const type =
      terminal.status === 'failed'
        ? 'response.failed'
        : terminal.status === 'incomplete'
          ? 'response.incomplete'
          : 'response.completed';
    all.push({ type, response: terminal });
  }
  return all;
}

function textDelta(delta: string) {
  return {
    type: 'response.output_text.delta',
    item_id: 'msg_1',
    output_index: 0,
    content_index: 0,
    delta,
  };
}

const WEATHER_TOOL = {
  name: 'getWeather',
  description: 'Weather for a city',
  inputSchema: {
    type: 'object',
    properties: { city: { type: 'string' } },
  },
};

function functionCallResponse(): OpenAIResponse {
  return fakeResponse({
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
  });
}

describe('Responses function tools', () => {
  it('converts a Genkit tool into a non-strict function tool', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: USER_HI,
      tools: [WEATHER_TOOL],
    });
    expect(body.tools).toEqual([
      {
        type: 'function',
        name: 'getWeather',
        description: 'Weather for a city',
        parameters: WEATHER_TOOL.inputSchema,
        strict: false,
      },
    ]);
  });

  it('omits a blank tool description', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: USER_HI,
      tools: [
        { ...WEATHER_TOOL, description: '' },
        { ...WEATHER_TOOL, description: '  ' },
      ],
    });
    expect(body.tools).toHaveLength(2);
    for (const tool of body.tools ?? []) {
      expect(tool).not.toHaveProperty('description');
    }
  });

  it('sends tool_choice only with tools', () => {
    expect(
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: USER_HI,
        tools: [WEATHER_TOOL],
        toolChoice: 'none',
      }).tool_choice
    ).toBe('none');
    expect(
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: USER_HI,
        toolChoice: 'required',
      })
    ).not.toHaveProperty('tool_choice');
  });

  it('lets toolChoice win over a raw config.tool_choice', () => {
    expect(
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: USER_HI,
        tools: [WEATHER_TOOL],
        toolChoice: 'none',
        config: { tool_choice: 'required' },
      }).tool_choice
    ).toBe('none');
    expect(
      toOpenAIResponsesRequestBody('o3-pro', {
        messages: USER_HI,
        toolChoice: 'required',
        config: { tool_choice: 'required' },
      })
    ).not.toHaveProperty('tool_choice');
  });

  it('sends auto for required once the tools have answered', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        ...USER_HI,
        {
          role: 'model',
          content: [
            { toolRequest: { name: 'getWeather', ref: 'call_1', input: {} } },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: { name: 'getWeather', ref: 'call_1', output: 'x' },
            },
          ],
        },
      ],
      tools: [WEATHER_TOOL],
      toolChoice: 'required',
    });
    expect(body.tool_choice).toBe('auto');
  });

  it('replays tool requests and tool responses in order', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        {
          role: 'model',
          content: [
            { text: 'Checking.' },
            {
              toolRequest: {
                name: 'getWeather',
                ref: 'call_1',
                input: { city: 'Paris' },
              },
            },
            { toolRequest: { name: 'getTime', ref: 'call_2' } },
            { text: 'Done.' },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'getWeather',
                ref: 'call_1',
                output: 'sun',
              },
            },
            {
              toolResponse: {
                name: 'getTime',
                ref: 'call_2',
                output: { h: 12 },
              },
            },
            {
              toolResponse: { name: 'noop', ref: 'call_3', output: undefined },
            },
          ],
        },
      ],
    });
    expect(body.input).toEqual([
      {
        role: 'assistant',
        content: [{ type: 'output_text', text: 'Checking.' }],
      },
      {
        type: 'function_call',
        call_id: 'call_1',
        name: 'getWeather',
        arguments: '{"city":"Paris"}',
      },
      {
        type: 'function_call',
        call_id: 'call_2',
        name: 'getTime',
        arguments: '{}',
      },
      { role: 'assistant', content: [{ type: 'output_text', text: 'Done.' }] },
      { type: 'function_call_output', call_id: 'call_1', output: 'sun' },
      { type: 'function_call_output', call_id: 'call_2', output: '{"h":12}' },
      { type: 'function_call_output', call_id: 'call_3', output: '' },
    ]);
  });

  it('folds tool response content into the output and sends media after the outputs', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'search',
                ref: 'call_1',
                output: undefined,
                content: [
                  { text: 'found' },
                  { resource: { uri: 'file:///a.txt' } },
                  {
                    media: {
                      url: 'data:text/plain;base64,aGVsbG8=',
                      contentType: 'text/plain',
                    },
                  },
                ],
              },
            },
            {
              toolResponse: {
                name: 'render',
                ref: 'call_2',
                output: { ok: true },
                content: [
                  { media: { url: 'https://x.test/a.png' } },
                  {
                    media: {
                      url: 'data:application/pdf;base64,JVBERg==',
                      contentType: 'application/pdf',
                    },
                  },
                  {
                    media: {
                      url: 'data:audio/wav;base64,UklGRg==',
                      contentType: 'audio/wav',
                    },
                  },
                ],
              },
            },
          ],
        },
      ],
      config: { visualDetailLevel: 'low' },
    });
    expect(body.input).toEqual([
      {
        type: 'function_call_output',
        call_id: 'call_1',
        output: 'found\n\nResource: file:///a.txt\n\nhello',
      },
      {
        type: 'function_call_output',
        call_id: 'call_2',
        output:
          '{"ok":true}\n\n[audio/wav content omitted: not supported by the model]\n\n[2 media part(s) follow in the next message]',
      },
      {
        role: 'user',
        content: [
          { type: 'input_text', text: 'Media returned by tool "render":' },
          {
            type: 'input_image',
            detail: 'low',
            image_url: 'https://x.test/a.png',
          },
          {
            type: 'input_file',
            filename: 'file.pdf',
            file_data: 'data:application/pdf;base64,JVBERg==',
          },
        ],
      },
    ]);
  });

  it('reads the media type of tool response media from a data URL with parameters', () => {
    const body = toOpenAIResponsesRequestBody('o3-pro', {
      messages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'fetch',
                ref: 'call_1',
                output: undefined,
                content: [
                  {
                    media: {
                      url: 'data:text/plain;charset=utf-8;base64,aGVsbG8=',
                    },
                  },
                  {
                    media: {
                      url: 'data:audio/wav;charset=utf-8;base64,UklGRg==',
                    },
                  },
                  {
                    media: {
                      url: 'data:application/pdf;name=a.pdf;base64,JVBERg==',
                      contentType: 'Application/PDF',
                    },
                  },
                ],
              },
            },
          ],
        },
      ],
    });
    expect(body.input).toEqual([
      {
        type: 'function_call_output',
        call_id: 'call_1',
        output:
          'hello\n\n[audio/wav content omitted: not supported by the model]\n\n[1 media part(s) follow in the next message]',
      },
      {
        role: 'user',
        content: [
          { type: 'input_text', text: 'Media returned by tool "fetch":' },
          {
            type: 'input_file',
            filename: 'file.pdf',
            file_data: 'data:application/pdf;name=a.pdf;base64,JVBERg==',
          },
        ],
      },
    ]);
  });

  it('keeps text beside a function_call as text in JSON mode', () => {
    const response = fakeResponse({
      output: [
        ...textResponse('{"value":1}').output,
        ...functionCallResponse().output,
      ],
    });
    const content =
      fromOpenAIResponse(response, { jsonMode: true }).message?.content ?? [];
    expect(content[0]).toMatchObject({ text: '{"value":1}' });
    expect(content[0]).not.toHaveProperty('data');
    expect(content[1]).toHaveProperty('toolRequest');
  });

  it('maps a function_call item to a tool request', () => {
    expect(bareContent(fromOpenAIResponse(functionCallResponse()))).toEqual([
      {
        toolRequest: {
          name: 'getWeather',
          ref: 'call_1',
          input: { city: 'Paris' },
        },
      },
    ]);
  });

  /** A Response cut by the token cap inside a function call. */
  function truncatedCallResponse(): OpenAIResponse {
    return fakeResponse({
      status: 'incomplete',
      incomplete_details: { reason: 'max_output_tokens' },
      output: [
        {
          id: 'fc_1',
          type: 'function_call',
          call_id: 'call_1',
          name: 'getWeather',
          arguments: '{"city":"Par',
          status: 'incomplete',
        },
      ],
    });
  }

  it.each<[string, OpenAIResponse]>([
    ['the response and the item are incomplete', truncatedCallResponse()],
    [
      'the item is incomplete',
      fakeResponse({
        output: [{ ...functionCallResponse().output[0], status: 'incomplete' }],
      }),
    ],
    [
      'the response is incomplete',
      fakeResponse({
        ...functionCallResponse(),
        status: 'incomplete',
        incomplete_details: { reason: 'max_output_tokens' },
      }),
    ],
    [
      'the arguments are not JSON',
      fakeResponse({
        output: [{ ...functionCallResponse().output[0], arguments: '{"ci' }],
      }),
    ],
  ])('keeps a function call as a custom part when %s', (_case, response) => {
    expect(fromOpenAIResponse(response).message?.content).toEqual([
      {
        custom: { openai: { type: 'function_call' } },
        metadata: { openai: { item: response.output[0] } },
      },
    ]);
  });

  it('does not run a function call cut by the token cap', async () => {
    const { fetch, requests } = fakeFetch([truncatedCallResponse()]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const run = vi.fn(async () => 'sun');
    const getWeather = ai.defineTool(
      {
        name: 'getWeather',
        description: 'Weather for a city',
        inputSchema: z.object({ city: z.string() }),
      },
      run
    );
    const res = await ai.generate({
      model: openAI.model('o3-pro'),
      prompt: 'Weather in Paris?',
      tools: [getWeather],
      config: { maxOutputTokens: 16 },
    });
    expect(run).not.toHaveBeenCalled();
    expect(requests).toHaveLength(1);
    expect(res.finishReason).toBe('length');
    expect(res.toolRequests).toEqual([]);
  });

  it('runs a required tool loop to the end', async () => {
    const { fetch, requests } = fakeFetch([
      functionCallResponse(),
      textResponse('Sunny in Paris.'),
    ]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const getWeather = ai.defineTool(
      {
        name: 'getWeather',
        description: 'Weather for a city',
        inputSchema: z.object({ city: z.string() }),
      },
      async ({ city }) => `sun in ${city}`
    );
    const res = await ai.generate({
      model: openAI.model('o3-pro'),
      prompt: 'Weather in Paris?',
      tools: [getWeather],
      toolChoice: 'required',
    });
    expect(res.text).toBe('Sunny in Paris.');
    expect(requests).toHaveLength(2);
    expect(requests[0].body.tool_choice).toBe('required');
    expect(requests[1].body.tool_choice).toBe('auto');
    expect(requests[1].body.input).toEqual([
      {
        role: 'user',
        content: [{ type: 'input_text', text: 'Weather in Paris?' }],
      },
      {
        id: 'fc_1',
        type: 'function_call',
        call_id: 'call_1',
        status: 'completed',
        name: 'getWeather',
        arguments: '{"city":"Paris"}',
      },
      {
        type: 'function_call_output',
        call_id: 'call_1',
        output: 'sun in Paris',
      },
    ]);
  });
});

describe('Responses streaming', () => {
  async function stream(
    events: Record<string, unknown>[],
    request: Record<string, unknown> = {}
  ) {
    const { fetch, requests } = fakeFetch([events]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const { stream, response } = ai.generateStream({
      model: openAI.model('gpt-5.3-codex'),
      prompt: 'hi',
      ...request,
    });
    const chunks: unknown[][] = [];
    for await (const chunk of stream) chunks.push(chunk.content);
    return { chunks, response: await response, requests };
  }

  it('streams text and reasoning deltas', async () => {
    const { chunks, response, requests } = await stream(
      sse(
        [
          {
            type: 'response.reasoning_summary_text.delta',
            item_id: 'rs_1',
            output_index: 0,
            summary_index: 0,
            delta: 'thinking',
          },
          textDelta('Hel'),
          textDelta('lo'),
          {
            type: 'response.refusal.delta',
            item_id: 'msg_1',
            output_index: 0,
            content_index: 0,
            delta: 'no',
          },
        ],
        textResponse('Hello')
      )
    );
    expect(requests[0].body.stream).toBe(true);
    expect(chunks).toEqual([
      [{ reasoning: 'thinking' }],
      [{ text: 'Hel' }],
      [{ text: 'lo' }],
    ]);
    expect(response.text).toBe('Hello');
  });

  it('streams function call arguments as partial tool requests', async () => {
    const { chunks } = await stream(
      sse(
        [
          {
            type: 'response.output_item.added',
            output_index: 0,
            item: {
              id: 'fc_1',
              type: 'function_call',
              call_id: 'call_1',
              name: 'getWeather',
              arguments: '',
            },
          },
          {
            type: 'response.function_call_arguments.delta',
            item_id: 'fc_1',
            output_index: 0,
            delta: '{"city":"Pa',
          },
          {
            type: 'response.function_call_arguments.delta',
            item_id: 'fc_1',
            output_index: 0,
            delta: 'ris"}',
          },
        ],
        textResponse('done')
      )
    );
    const tr = (input: unknown) => [
      {
        toolRequest: {
          name: 'getWeather',
          ref: 'call_1',
          input,
          partial: true,
        },
      },
    ];
    expect(chunks).toEqual([tr({}), tr({ city: 'Pa' }), tr({ city: 'Paris' })]);
  });

  it('sends held preamble text before a tool request when unwrapping a root', async () => {
    const { chunks } = await stream(
      sse(
        [
          textDelta('{"val'),
          {
            type: 'response.output_item.added',
            output_index: 1,
            item: {
              id: 'fc_1',
              type: 'function_call',
              call_id: 'call_1',
              name: 'getWeather',
              arguments: '',
            },
          },
        ],
        textResponse('{"value":42}')
      ),
      { output: { schema: z.number() } }
    );
    expect(chunks).toEqual([
      [
        { text: '{"val' },
        {
          toolRequest: {
            name: 'getWeather',
            ref: 'call_1',
            input: {},
            partial: true,
          },
        },
      ],
    ]);
  });

  it('unwraps a scalar root across chunk boundaries', async () => {
    const { chunks, response } = await stream(
      sse(
        [textDelta('{"val'), textDelta('ue":4'), textDelta('2}')],
        textResponse('{"value":42}')
      ),
      { output: { schema: z.number() } }
    );
    expect(
      chunks
        .flat()
        .map((p) => (p as { text: string }).text)
        .join('')
    ).toBe('42');
    expect(response.output).toBe(42);
  });

  it('reports an incomplete terminal response', async () => {
    const { response } = await stream(
      sse(
        [textDelta('Hel')],
        fakeResponse({
          ...textResponse('Hel'),
          status: 'incomplete',
          incomplete_details: { reason: 'max_output_tokens' },
        })
      )
    );
    expect(response.finishReason).toBe('length');
  });

  it('throws a failed terminal response', async () => {
    await expect(
      stream(
        sse(
          [],
          fakeResponse({
            status: 'failed',
            error: { code: 'server_error', message: 'boom' },
          })
        )
      ).then((r) => r.response.throwIfError())
    ).rejects.toThrow(/boom/);
  });

  it('sends no held unwrapper text before throwing a failed response', async () => {
    const { fetch } = fakeFetch([
      sse(
        [textDelta('{"val')],
        fakeResponse({
          status: 'failed',
          error: { code: 'server_error', message: 'boom' },
        })
      ),
    ]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const { stream: s, response } = ai.generateStream({
      model: openAI.model('gpt-5.3-codex'),
      prompt: 'hi',
      output: { schema: z.number() },
    });
    const chunks: unknown[][] = [];
    const drained = (async () => {
      for await (const chunk of s) chunks.push(chunk.content);
    })();
    await expect(response.then((r) => r.throwIfError())).rejects.toThrow(
      /boom/
    );
    await drained;
    expect(chunks).toEqual([]);
  });

  it('streams function call arguments sent only on output_item.done', async () => {
    const item = {
      id: 'fc_1',
      type: 'function_call',
      call_id: 'call_1',
      name: 'getWeather',
      arguments: '',
    };
    const { chunks } = await stream(
      sse(
        [
          { type: 'response.output_item.added', output_index: 0, item },
          {
            type: 'response.output_item.done',
            output_index: 0,
            item: {
              ...item,
              arguments: '{"city":"Paris"}',
              status: 'completed',
            },
          },
        ],
        textResponse('done')
      )
    );
    const tr = (input: unknown) => [
      {
        toolRequest: {
          name: 'getWeather',
          ref: 'call_1',
          input,
          partial: true,
        },
      },
    ];
    expect(chunks).toEqual([tr({}), tr({ city: 'Paris' })]);
  });

  it('does not resend streamed arguments on output_item.done', async () => {
    const item = {
      id: 'fc_1',
      type: 'function_call',
      call_id: 'call_1',
      name: 'getWeather',
      arguments: '',
    };
    const { chunks } = await stream(
      sse(
        [
          { type: 'response.output_item.added', output_index: 0, item },
          {
            type: 'response.function_call_arguments.delta',
            item_id: 'fc_1',
            output_index: 0,
            delta: '{"city":"Paris"}',
          },
          {
            type: 'response.output_item.done',
            output_index: 0,
            item: {
              ...item,
              arguments: '{"city":"Paris"}',
              status: 'completed',
            },
          },
        ],
        textResponse('done')
      )
    );
    expect(chunks).toHaveLength(2);
  });

  it('ends with length and runs no tool when the token cap cuts a function call', async () => {
    const item = {
      id: 'fc_1',
      type: 'function_call' as const,
      call_id: 'call_1',
      name: 'save_essay',
      arguments: '',
      status: 'in_progress' as const,
    };
    const cut = {
      ...item,
      arguments: '{"essay":"',
      status: 'incomplete' as const,
    };
    const { fetch } = fakeFetch([
      sse(
        [
          { type: 'response.output_item.added', output_index: 0, item },
          ...['{"', 'essay', '":"'].map((delta) => ({
            type: 'response.function_call_arguments.delta',
            item_id: 'fc_1',
            output_index: 0,
            delta,
          })),
          {
            type: 'response.function_call_arguments.done',
            item_id: 'fc_1',
            output_index: 0,
            arguments: '{"essay":"',
          },
          { type: 'response.output_item.done', output_index: 0, item: cut },
        ],
        fakeResponse({
          status: 'incomplete',
          incomplete_details: { reason: 'max_output_tokens' },
          output: [cut],
        })
      ),
    ]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const run = vi.fn(async () => 'saved');
    const saveEssay = ai.defineTool(
      {
        name: 'save_essay',
        description: 'Saves an essay',
        inputSchema: z.object({ essay: z.string() }),
      },
      run
    );
    const { stream: s, response } = ai.generateStream({
      model: openAI.model('gpt-5.3-codex'),
      prompt: 'Write an essay and save it.',
      tools: [saveEssay],
      config: { maxOutputTokens: 16 },
    });
    for await (const _ of s) {
      // drain
    }
    const res = await response;
    expect(run).not.toHaveBeenCalled();
    expect(res.finishReason).toBe('length');
    expect(res.toolRequests).toEqual([]);
    expect(res.message?.content).toEqual([
      {
        custom: { openai: { type: 'function_call' } },
        metadata: { openai: { item: cut } },
      },
    ]);
  });

  it('throws when the stream ends without a terminal event', async () => {
    await expect(
      stream(sse([textDelta('Hel')], undefined)).then((r) =>
        r.response.throwIfError()
      )
    ).rejects.toThrow(expect.objectContaining({ status: 'UNAVAILABLE' }));
  });

  it('throws an SSE error event', async () => {
    await expect(
      stream([
        { type: 'error', code: 'server_error', message: 'stream boom' },
      ]).then((r) => r.response.throwIfError())
    ).rejects.toThrow(/stream boom/);
  });

  it('throws an error event sent without an SSE event header', async () => {
    const { fetch } = fakeFetch(
      [[{ type: 'error', code: 'rate_limit_exceeded', message: 'slow down' }]],
      { eventHeader: false }
    );
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const { response } = ai.generateStream({
      model: openAI.model('gpt-5.3-codex'),
      prompt: 'hi',
    });
    await expect(response.then((r) => r.throwIfError())).rejects.toThrow(
      expect.objectContaining({
        status: 'RESOURCE_EXHAUSTED',
        message: expect.stringContaining('slow down'),
      })
    );
  });

  describe('aborted mid-stream', () => {
    async function abortedStream(abortSignal: AbortSignal, abort = () => {}) {
      const { fetch } = fakeFetch([[textDelta('Hel')]], { holdOpen: true });
      const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
      const { stream: s, response } = ai.generateStream({
        model: openAI.model('gpt-5.3-codex'),
        prompt: 'hi',
        abortSignal,
      });
      const drained = (async () => {
        for await (const _ of s) abort();
      })();
      await drained;
      return (await response).error;
    }

    it('reports the abort of the caller signal as CANCELLED', async () => {
      const controller = new AbortController();
      expect(
        await abortedStream(controller.signal, () => controller.abort())
      ).toMatchObject({ status: 'CANCELLED' });
    });

    it('reports a timeout reason of the caller signal as DEADLINE_EXCEEDED', async () => {
      const controller = new AbortController();
      expect(
        await abortedStream(controller.signal, () =>
          controller.abort(new DOMException('timed out', 'TimeoutError'))
        )
      ).toMatchObject({ status: 'DEADLINE_EXCEEDED' });
    });
  });

  it('keeps a completed response when the caller aborts before the stream closes', async () => {
    const { fetch } = fakeFetch(
      [sse([textDelta('Hel')], textResponse('Hel'))],
      { holdOpen: true }
    );
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const controller = new AbortController();
    const { stream: s, response } = ai.generateStream({
      model: openAI.model('gpt-5.3-codex'),
      prompt: 'hi',
      abortSignal: controller.signal,
    });
    (async () => {
      for await (const _ of s) controller.abort();
    })().catch(() => {});
    expect((await response).text).toBe('Hel');
  });

  it('does not stream to a model that rejects streaming', async () => {
    const { fetch, requests } = fakeFetch([textResponse('whole')]);
    const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
    const { stream: s, response } = ai.generateStream({
      model: openAI.model('o3-pro'),
      prompt: 'hi',
    });
    for await (const _ of s) {
      // drain
    }
    await response;
    expect(requests[0].body).not.toHaveProperty('stream');
  });
});
