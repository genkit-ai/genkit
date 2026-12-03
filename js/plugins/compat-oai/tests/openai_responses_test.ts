/**
 * Copyright 2025 Google LLC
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

import {
  afterAll,
  beforeAll,
  describe,
  expect,
  jest,
  test,
} from '@jest/globals';
import { genkit, z, type GenerateRequest } from 'genkit';
import type { ModelAction } from 'genkit/model';
import OpenAI, { APIError } from 'openai';
import type { Response as OpenAIResponse } from 'openai/resources/responses/responses.mjs';
import { openAIModelRunner } from '../src/model';
import { openAI } from '../src/openai/index';
import {
  RESPONSES_ONLY_MODELS,
  isResponsesOnlyModelName,
  openAIResponsesModelRef,
} from '../src/openai/responses';
import {
  defineCompatOpenAIResponsesModel,
  fromOpenAIResponse,
  openAIResponsesModelRunner,
  toOpenAIResponsesRequestBody,
} from '../src/responses';
import { FakeOpenAIServer } from './fake_openai_server';

/** Builds a minimal Response object with the given output items. */
function fakeResponse(overrides: Partial<OpenAIResponse> = {}): OpenAIResponse {
  return {
    id: 'resp_1',
    created_at: 0,
    output_text: '',
    error: null,
    incomplete_details: null,
    instructions: null,
    metadata: null,
    model: 'gpt-5-pro',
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

/** Builds a Response whose only output item is an assistant text message. */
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

describe('isResponsesOnlyModelName', () => {
  test('matches every curated base name exactly', () => {
    for (const name of RESPONSES_ONLY_MODELS) {
      expect(isResponsesOnlyModelName(name)).toBe(true);
    }
  });

  test('matches any suffixed form of a base name', () => {
    expect(isResponsesOnlyModelName('o3-pro-2025-06-10')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5-pro-2025-10-06')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5.4-pro-2026-03-05')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5.1-codex-max-2026-01-01')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5-pro-preview')).toBe(true);
    expect(isResponsesOnlyModelName('o3-pro-anything')).toBe(true);
  });

  test('does not match dual-transport or unrelated models', () => {
    expect(isResponsesOnlyModelName('gpt-5')).toBe(false);
    expect(isResponsesOnlyModelName('o3')).toBe(false);
    expect(isResponsesOnlyModelName('o3-mini')).toBe(false);
    expect(isResponsesOnlyModelName('o1')).toBe(false);
    expect(isResponsesOnlyModelName('gpt-5-mini')).toBe(false);
    expect(isResponsesOnlyModelName('gpt-5.1')).toBe(false);
    expect(isResponsesOnlyModelName('gpt-4o')).toBe(false);
    expect(isResponsesOnlyModelName('')).toBe(false);
    expect(isResponsesOnlyModelName(undefined)).toBe(false);
  });

  test('covers the codex models the model filter now lets through', () => {
    expect(isResponsesOnlyModelName('codex-mini-latest')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5-codex')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5.1-codex')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5.1-codex-mini')).toBe(true);
    expect(isResponsesOnlyModelName('gpt-5.1-codex-max')).toBe(true);
  });
});

describe('toOpenAIResponsesRequestBody', () => {
  test('hoists system messages into instructions and keeps the rest as input', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [
        { role: 'system', content: [{ text: 'be terse' }] },
        { role: 'user', content: [{ text: 'hi' }] },
        { role: 'model', content: [{ text: 'hello' }] },
        { role: 'user', content: [{ text: 'bye' }] },
      ],
    });

    expect(body.instructions).toBe('be terse');
    expect(body.input).toStrictEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'hi' }] },
      { role: 'assistant', content: 'hello' },
      { role: 'user', content: [{ type: 'input_text', text: 'bye' }] },
    ]);
  });

  test('replays a structured-output model turn instead of an empty message', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [
        { role: 'user', content: [{ text: 'name a colour' }] },
        { role: 'model', content: [{ data: { colour: 'blue' } }] },
        { role: 'user', content: [{ text: 'another one' }] },
      ],
      output: { format: 'json' },
    });

    expect(body.input).toStrictEqual([
      {
        role: 'user',
        content: [{ type: 'input_text', text: 'name a colour' }],
      },
      { role: 'assistant', content: '{"colour":"blue"}' },
      { role: 'user', content: [{ type: 'input_text', text: 'another one' }] },
    ]);
  });

  test('preserves order across a mixed text and data model turn', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [
        {
          role: 'model',
          content: [
            { text: 'here you go: ' },
            { data: { colour: 'blue' } },
            { text: ' (done)' },
          ],
        },
      ],
    });

    expect(body.input).toStrictEqual([
      {
        role: 'assistant',
        content: 'here you go: \n{"colour":"blue"}\n (done)',
      },
    ]);
  });

  test('skips reasoning parts in history and drops turns left empty', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [
        {
          role: 'model',
          content: [{ reasoning: 'thinking' }, { text: 'answer' }],
        },
        { role: 'model', content: [{ reasoning: 'thinking harder' }] },
      ],
    });

    expect(body.input).toStrictEqual([
      { role: 'assistant', content: 'answer' },
    ]);
  });

  test('rejects model-turn parts it cannot replay', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [
          {
            role: 'model',
            content: [{ media: { url: 'https://example.com/cat.png' } }],
          },
        ],
      })
    ).toThrow(/Media in a model turn/);
  });

  test('rejects non-text parts in a system message', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [
          {
            role: 'system',
            content: [{ media: { url: 'https://x/y.png' } }],
          },
        ],
      })
    ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });

  test('keeps a mid-conversation system message in place as a developer item', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [
        { role: 'system', content: [{ text: 'first' }] },
        { role: 'user', content: [{ text: 'hi' }] },
        { role: 'system', content: [{ text: 'later' }] },
        { role: 'user', content: [{ text: 'bye' }] },
      ],
    });
    expect(body.instructions).toBe('first');
    expect(body.input).toStrictEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'hi' }] },
      { role: 'developer', content: 'later' },
      { role: 'user', content: [{ type: 'input_text', text: 'bye' }] },
    ]);
  });

  test('keeps empty-string text parts', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [{ role: 'user', content: [{ text: '' }] }],
    });
    expect(body.input).toStrictEqual([
      { role: 'user', content: [{ type: 'input_text', text: '' }] },
    ]);
  });

  test('rejects media in a model turn', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [
          {
            role: 'model',
            content: [{ media: { url: 'https://x/y.png' } }],
          },
        ],
      })
    ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });

  test('accepts transport auto and never serializes it', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
      config: { transport: 'auto' },
    });
    expect(body).not.toHaveProperty('transport');
  });

  test('passes previous_response_id, tool_choice and max_output_tokens through', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
      config: {
        previous_response_id: 'resp_0',
        tool_choice: 'none',
        maxOutputTokens: 77,
        store: true,
      },
    });
    expect(body.previous_response_id).toBe('resp_0');
    expect(body.tool_choice).toBe('none');
    expect(body.max_output_tokens).toBe(77);
    expect(body.store).toBe(true);
  });

  test('joins multiple system messages and omits instructions when there are none', () => {
    const withSystem = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [
        { role: 'system', content: [{ text: 'one' }] },
        { role: 'system', content: [{ text: 'two' }] },
      ],
    });
    expect(withSystem.instructions).toBe('one\n\ntwo');

    const withoutSystem = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
    });
    expect(withoutSystem).not.toHaveProperty('instructions');
  });

  test('composes the output format over a raw text config passthrough', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
      config: { text: { verbosity: 'low' } },
      output: { format: 'json' },
    });

    expect(body.text).toStrictEqual({
      verbosity: 'low',
      format: { type: 'json_object' },
    });
  });

  test('rejects stream in config instead of passing it to the wire', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [{ role: 'user', content: [{ text: 'hi' }] }],
        config: { stream: true },
      })
    ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });

  test('rejects background in config instead of passing it to the wire', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [{ role: 'user', content: [{ text: 'hi' }] }],
        config: { background: true },
      })
    ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });

  test('joins config instructions with system messages instead of clobbering them', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [{ role: 'system', content: [{ text: 'You are X' }] }],
      config: { instructions: 'formatting hint' },
    });

    expect(body.instructions).toBe('You are X\n\nformatting hint');
  });

  test('maps generation config onto Responses API field names', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [],
      config: {
        version: 'gpt-5-pro-2025-10-06',
        temperature: 0.5,
        topP: 0.9,
        maxOutputTokens: 128,
      },
    });

    expect(body).toStrictEqual({
      model: 'gpt-5-pro-2025-10-06',
      input: [],
      max_output_tokens: 128,
      temperature: 0.5,
      top_p: 0.9,
      store: false,
    });
  });

  test('drops config keys the Responses API has no equivalent for', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [],
      config: { topK: 3, stopSequences: ['stop'], visualDetailLevel: 'low' },
    });

    expect(body).not.toHaveProperty('topK');
    expect(body).not.toHaveProperty('stopSequences');
    expect(body).not.toHaveProperty('stop');
    expect(body).not.toHaveProperty('visualDetailLevel');
  });

  test('never serializes the transport routing key', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [],
      config: { transport: 'responses', apiKey: 'secret' },
    });

    expect(body).not.toHaveProperty('transport');
    expect(body).not.toHaveProperty('apiKey');
    expect(JSON.stringify(body)).not.toContain('transport');
  });

  test('rejects a transport this model cannot speak', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [],
        config: { transport: 'chat_completions' },
      })
    ).toThrow(
      expect.objectContaining({
        status: 'INVALID_ARGUMENT',
        message: expect.stringContaining('chat_completions'),
      })
    );
  });

  test('pins store to false unless the caller sets it', () => {
    expect(
      toOpenAIResponsesRequestBody('gpt-5-pro', { messages: [] }).store
    ).toBe(false);
    expect(
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [],
        config: { store: true },
      }).store
    ).toBe(true);
  });

  test('passes unrecognized config keys through to the body', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [],
      config: {
        reasoning: { effort: 'high' },
        tools: [{ type: 'web_search_preview' }],
      },
    });

    expect(body.reasoning).toStrictEqual({ effort: 'high' });
    expect(body.tools).toStrictEqual([{ type: 'web_search_preview' }]);
  });

  test('maps json output with a schema onto text.format', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [],
      output: {
        format: 'json',
        schema: { type: 'object', properties: { a: { type: 'string' } } },
      },
    });

    expect(body.text).toStrictEqual({
      format: {
        type: 'json_schema',
        name: 'output',
        // The Responses API validates schemas under strict mode by default,
        // which genkit schemas do not satisfy.
        strict: false,
        schema: { type: 'object', properties: { a: { type: 'string' } } },
      },
    });
  });

  test('maps schemaless json output onto json_object', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [],
      output: { format: 'json' },
    });

    expect(body.text).toStrictEqual({ format: { type: 'json_object' } });
  });

  test('maps text output onto text.format', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
      messages: [],
      output: { format: 'text' },
    });

    expect(body.text).toStrictEqual({ format: { type: 'text' } });
  });

  test('converts media parts into Responses input content', () => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', {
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

    expect(body.input).toStrictEqual([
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

  test('rejects genkit tools rather than dropping them', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [],
        tools: [{ name: 'lookup', description: 'looks things up' }],
      })
    ).toThrow(
      expect.objectContaining({
        status: 'INVALID_ARGUMENT',
        message: expect.stringContaining('Tool calling is not yet supported'),
      })
    );
  });

  test('rejects roles the transport does not support yet', () => {
    expect(() =>
      toOpenAIResponsesRequestBody('gpt-5-pro', {
        messages: [
          {
            role: 'tool',
            content: [
              { toolResponse: { name: 'f', ref: '1', output: 'done' } },
            ],
          },
        ],
      })
    ).toThrow(/not supported by the OpenAI Responses API transport/);
  });
});

describe('fromOpenAIResponse', () => {
  test('converts output text, usage and finish reason', () => {
    const response = textResponse('hello');
    response.usage = {
      input_tokens: 10,
      output_tokens: 4,
      total_tokens: 14,
      input_tokens_details: { cached_tokens: 0 },
      output_tokens_details: { reasoning_tokens: 0 },
    };

    expect(fromOpenAIResponse(response)).toStrictEqual({
      finishReason: 'stop',
      message: { role: 'model', content: [{ text: 'hello' }] },
      usage: {
        inputTokens: 10,
        outputTokens: 4,
        totalTokens: 14,
        thoughtsTokens: 0,
        cachedContentTokens: 0,
      },
      raw: response,
    });
  });

  test('maps reasoning and cached token details into usage', () => {
    const response = textResponse('hello');
    response.usage = {
      input_tokens: 10,
      output_tokens: 20,
      total_tokens: 30,
      input_tokens_details: { cached_tokens: 4 },
      output_tokens_details: { reasoning_tokens: 15 },
    };

    expect(fromOpenAIResponse(response).usage).toStrictEqual({
      inputTokens: 10,
      outputTokens: 20,
      totalTokens: 30,
      thoughtsTokens: 15,
      cachedContentTokens: 4,
    });
  });

  test('parses output text as data in json mode', () => {
    const converted = fromOpenAIResponse(textResponse('{"a":1}'), true);
    expect(converted.message?.content).toStrictEqual([{ data: { a: 1 } }]);
  });

  test('maps reasoning summaries to reasoning parts, preserving order', () => {
    const response = fakeResponse({
      output: [
        {
          id: 'rs_1',
          type: 'reasoning',
          summary: [
            { type: 'summary_text', text: 'thinking' },
            { type: 'summary_text', text: 'more' },
          ],
        },
        {
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          status: 'completed',
          content: [{ type: 'output_text', text: 'answer', annotations: [] }],
        },
      ],
    });

    expect(fromOpenAIResponse(response).message?.content).toStrictEqual([
      { reasoning: 'thinking' },
      { reasoning: 'more' },
      { text: 'answer' },
    ]);
  });

  test('maps a refusal to a blocked finish reason', () => {
    const response = fakeResponse({
      output: [
        {
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          status: 'completed',
          content: [{ type: 'refusal', refusal: 'I cannot help with that' }],
        },
      ],
    });

    const converted = fromOpenAIResponse(response);
    expect(converted.finishReason).toBe('blocked');
    expect(converted.message?.content).toStrictEqual([
      { text: 'I cannot help with that' },
    ]);
  });

  test('refusal in json mode stays text and blocks', () => {
    const converted = fromOpenAIResponse(
      fakeResponse({
        output: [
          {
            id: 'msg_1',
            type: 'message',
            role: 'assistant',
            status: 'completed',
            content: [{ type: 'refusal', refusal: 'no' }],
          },
        ],
      }),
      true
    );
    expect(converted.finishReason).toBe('blocked');
    expect(converted.message?.content).toStrictEqual([{ text: 'no' }]);
  });

  test('tolerates a response with undefined usage', () => {
    const converted = fromOpenAIResponse(fakeResponse({ usage: undefined }));
    expect(converted.usage?.totalTokens).toBeUndefined();
    expect(converted.finishReason).toBe('stop');
  });

  test('maps incomplete_details.reason to a finish reason', () => {
    expect(
      fromOpenAIResponse(
        fakeResponse({
          status: 'incomplete',
          incomplete_details: { reason: 'max_output_tokens' },
        })
      ).finishReason
    ).toBe('length');

    expect(
      fromOpenAIResponse(
        fakeResponse({
          status: 'incomplete',
          incomplete_details: { reason: 'content_filter' },
        })
      ).finishReason
    ).toBe('blocked');
  });

  test('rejects a response that asks for a tool call', () => {
    const response = fakeResponse({
      output: [
        {
          id: 'fc_1',
          type: 'function_call',
          call_id: 'call_1',
          name: 'lookup',
          arguments: '{}',
        },
      ],
    });

    expect(() => fromOpenAIResponse(response)).toThrow(
      expect.objectContaining({
        status: 'UNIMPLEMENTED',
        message: expect.stringContaining('function_call'),
      })
    );
  });

  test.each([
    {
      id: 'lsc_1',
      type: 'local_shell_call',
      call_id: 'call_1',
      status: 'completed',
      action: { type: 'exec', command: ['ls'], env: {} },
    },
    {
      id: 'cu_1',
      type: 'computer_call',
      call_id: 'call_1',
      status: 'completed',
      action: { type: 'screenshot' },
      pending_safety_checks: [],
    },
    {
      id: 'mcpr_1',
      type: 'mcp_approval_request',
      server_label: 'docs',
      name: 'search',
      arguments: '{}',
    },
    {
      id: 'ig_1',
      type: 'image_generation_call',
      status: 'completed',
      result: 'aGVsbG8=',
    },
    { id: 'x_1', type: 'some_future_call' },
  ])('rejects a response with a $type item', (item) => {
    const response = fakeResponse({ output: [item as any] });

    expect(() => fromOpenAIResponse(response)).toThrow(
      expect.objectContaining({
        status: 'UNIMPLEMENTED',
        message: expect.stringContaining(item.type),
      })
    );
  });

  test.each([
    'web_search_call',
    'file_search_call',
    'code_interpreter_call',
    'mcp_call',
    'mcp_list_tools',
  ])('skips a %s record', (type) => {
    const response = fakeResponse({
      output: [{ id: 'x_1', type } as any, ...textResponse('done').output],
    });

    expect(fromOpenAIResponse(response).message?.content).toStrictEqual([
      { text: 'done' },
    ]);
  });

  test('skips records of tools OpenAI ran itself', () => {
    const response = fakeResponse({
      output: [
        { id: 'ws_1', type: 'web_search_call', status: 'completed' },
        {
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          status: 'completed',
          content: [{ type: 'output_text', text: 'searched', annotations: [] }],
        },
      ],
    });

    const converted = fromOpenAIResponse(response);
    expect(converted.finishReason).toBe('stop');
    expect(converted.message?.content).toStrictEqual([{ text: 'searched' }]);
  });

  test('maps non-terminal statuses', () => {
    expect(
      fromOpenAIResponse(fakeResponse({ status: 'in_progress' })).finishReason
    ).toBe('unknown');
  });

  test('rejects a failed response even without an error payload', () => {
    expect(() =>
      fromOpenAIResponse(fakeResponse({ status: 'failed' }))
    ).toThrow(
      expect.objectContaining({
        status: 'INTERNAL',
        message: expect.stringContaining('without an error payload'),
      })
    );
  });

  test('survives truncated json output and reports length', () => {
    const response = fakeResponse({
      status: 'incomplete',
      incomplete_details: { reason: 'max_output_tokens' },
      output: [
        {
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          status: 'incomplete',
          content: [
            { type: 'output_text', text: '{"colour":', annotations: [] },
          ],
        },
      ],
    });

    const converted = fromOpenAIResponse(response, true);
    expect(converted.finishReason).toBe('length');
    expect(converted.message?.content).toHaveLength(1);
  });

  test('surfaces the error of a failed response', () => {
    const response = fakeResponse({
      status: 'failed',
      error: { code: 'server_error', message: 'upstream exploded' },
    });

    expect(() => fromOpenAIResponse(response)).toThrow(
      expect.objectContaining({
        status: 'INTERNAL',
        message: expect.stringContaining('upstream exploded'),
      })
    );
  });

  test('explains a cancelled or unexplained incomplete response', () => {
    expect(
      fromOpenAIResponse(fakeResponse({ status: 'cancelled' })).finishMessage
    ).toBe('Response cancelled.');

    const incomplete = fromOpenAIResponse(
      fakeResponse({ status: 'incomplete', incomplete_details: {} })
    );
    expect(incomplete.finishReason).toBe('other');
    expect(incomplete.finishMessage).toBe(
      'Response incomplete: no reason given.'
    );
  });
});

describe('openAIResponsesModelRunner', () => {
  let server: FakeOpenAIServer;

  beforeAll(async () => {
    server = new FakeOpenAIServer();
    await server.start();
  });

  afterAll(() => {
    server.stop();
  });

  test('posts to the Responses endpoint with a stateless body', async () => {
    server.setNextResponse({ body: textResponse('hi there') });
    const client = new OpenAI({ apiKey: 'key', baseURL: server.baseUrl });
    const runner = openAIResponsesModelRunner('gpt-5-pro', client);

    const response = await runner({
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
    });

    const request = server.requests[server.requests.length - 1];
    expect(request.url).toBe('/v1/responses');
    expect(request.body).toStrictEqual({
      model: 'gpt-5-pro',
      input: [{ role: 'user', content: [{ type: 'input_text', text: 'hi' }] }],
      store: false,
    });
    expect(response.message?.content).toStrictEqual([{ text: 'hi there' }]);
  });

  test('uses a request-scoped client when config.apiKey is set', async () => {
    server.setNextResponse({ body: textResponse('ok') });
    const client = new OpenAI({
      apiKey: 'default-key',
      baseURL: server.baseUrl,
    });
    const runner = openAIResponsesModelRunner('gpt-5-pro', client);

    await runner({
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
      config: { apiKey: 'scoped-key' },
    });

    const request = server.requests[server.requests.length - 1];
    expect(request.body).not.toHaveProperty('apiKey');
    expect(JSON.stringify(request.headers)).toContain('scoped-key');
    expect(JSON.stringify(request.headers)).not.toContain('default-key');
  });

  test('forwards abortSignal and timeout to the SDK', async () => {
    const create = jest.fn(async () => textResponse('ok'));
    const client = { responses: { create } } as unknown as OpenAI;
    const runner = openAIResponsesModelRunner('gpt-5-pro', client);
    const controller = new AbortController();

    await runner(
      {
        messages: [{ role: 'user', content: [{ text: 'hi' }] }],
        config: { timeout: 1234 },
      },
      { abortSignal: controller.signal }
    );

    const [body, options] = create.mock.calls[0] as unknown as [any, any];
    expect(options.signal).toBe(controller.signal);
    expect(options.timeout).toBe(1234);
    expect(body).not.toHaveProperty('timeout');
  });

  test('rejects a chat-completions transport value', async () => {
    const client = new OpenAI({ apiKey: 'key', baseURL: server.baseUrl });
    const runner = openAIResponsesModelRunner('gpt-5-pro', client);
    await expect(
      runner({
        messages: [{ role: 'user', content: [{ text: 'hi' }] }],
        config: { transport: 'chat-completions' },
      })
    ).rejects.toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });

  test('delivers the completed response as a single chunk when streaming', async () => {
    server.setNextResponse({ body: textResponse('streamed') });
    const client = new OpenAI({ apiKey: 'key', baseURL: server.baseUrl });
    const runner = openAIResponsesModelRunner('gpt-5-pro', client);
    const sendChunk = jest.fn();

    await runner(
      { messages: [{ role: 'user', content: [{ text: 'hi' }] }] },
      { streamingRequested: true, sendChunk }
    );

    expect(sendChunk).toHaveBeenCalledTimes(1);
    expect(sendChunk).toHaveBeenCalledWith({
      index: 0,
      content: [{ text: 'streamed' }],
    });
  });

  test('converts an APIError into a GenkitError', async () => {
    const client = {
      responses: {
        create: jest.fn(async () => {
          throw new APIError(
            429,
            { error: { message: 'Rate limit exceeded' } },
            '',
            {}
          );
        }),
      },
    };
    const runner = openAIResponsesModelRunner(
      'gpt-5-pro',
      client as unknown as OpenAI
    );

    await expect(runner({ messages: [] })).rejects.toThrow(
      expect.objectContaining({ status: 'RESOURCE_EXHAUSTED' })
    );
  });
});

describe('defineCompatOpenAIResponsesModel', () => {
  test('declares the Responses model info and config schema', () => {
    const action = defineCompatOpenAIResponsesModel({
      name: 'openai/gpt-5-pro',
      client: {} as OpenAI,
      modelRef: openAIResponsesModelRef({ name: 'gpt-5-pro' }),
    });

    expect(action.__action.name).toBe('openai/gpt-5-pro');
    expect(action.__action.metadata?.model.supports).toStrictEqual({
      multiturn: true,
      tools: false,
      media: true,
      systemRole: true,
      output: ['text', 'json'],
      constrained: 'all',
    });
  });
});

describe('openAI plugin routing', () => {
  let server: FakeOpenAIServer;
  let previousBaseUrl: string | undefined;

  beforeAll(async () => {
    server = new FakeOpenAIServer();
    await server.start();
    // The openAI plugin does not accept a baseURL, so the fake server is
    // injected the way a user would point the SDK at a proxy.
    previousBaseUrl = process.env.OPENAI_BASE_URL;
    process.env.OPENAI_BASE_URL = server.baseUrl;
  });

  afterAll(() => {
    if (previousBaseUrl === undefined) {
      delete process.env.OPENAI_BASE_URL;
    } else {
      process.env.OPENAI_BASE_URL = previousBaseUrl;
    }
    server.stop();
  });

  test('resolves Responses-only names through the Responses runner', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const action = await plugin.model('o3-pro-2025-06-10');

    expect(action.__action.name).toBe('openai/o3-pro-2025-06-10');
    expect(action.__action.metadata?.model.supports?.tools).toBe(false);
  });

  test('leaves dual-transport names on Chat Completions', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const action = await plugin.model('gpt-5');

    expect(action.__action.metadata?.model.supports?.tools).toBe(true);
  });

  test('gives Responses-only refs the transport-aware config schema', () => {
    const ref = openAI.model('gpt-5-pro');
    const keys = Object.keys(ref.configSchema!.shape);

    expect(keys).toContain('transport');
    expect(keys).toContain('store');
    // Neither has a Responses API equivalent, so the schema must not offer them.
    expect(keys).not.toContain('topK');
    expect(keys).not.toContain('stopSequences');
  });

  test('registers every curated Responses-only model', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const registered = (await plugin.init!()).map(
      (action) => (action as ModelAction).__action.name
    );

    for (const name of RESPONSES_ONLY_MODELS) {
      expect(registered).toContain(`openai/${name}`);
    }
  });

  test('sends Responses-only models to the Responses endpoint', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const action = await plugin.model('gpt-5-pro');
    server.setNextResponse({ body: textResponse('ok') });

    await action({ messages: [{ role: 'user', content: [{ text: 'hi' }] }] });

    expect(server.requests[server.requests.length - 1].url).toBe(
      '/v1/responses'
    );
  });

  test('sends an output schema to the wire rather than into the prompt', async () => {
    const ai = genkit({ plugins: [openAI({ apiKey: 'key' })] });
    server.setNextResponse({ body: textResponse('{"colour":"blue"}') });

    await ai.generate({
      model: openAI.model('gpt-5-pro'),
      prompt: 'pick one',
      output: { schema: z.object({ colour: z.string() }) },
    });

    const sent = server.requests[server.requests.length - 1];
    expect(sent.body.text.format.type).toBe('json_schema');
    expect(sent.body.text.format.schema.properties).toHaveProperty('colour');
    // Constrained generation is native here, so the schema must not have been
    // simulated by appending it to the prompt.
    expect(JSON.stringify(sent.body.input)).not.toContain('colour');
  });

  test('sends gpt-5.4-pro to the Responses endpoint', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const action = await plugin.model('gpt-5.4-pro');
    server.setNextResponse({ body: textResponse('ok') });

    await action({ messages: [{ role: 'user', content: [{ text: 'hi' }] }] });

    expect(server.requests[server.requests.length - 1].url).toBe(
      '/v1/responses'
    );
    expect(
      Object.keys(openAI.model('gpt-5.4-pro').configSchema!.shape)
    ).toContain('transport');
  });

  test('rejects a reply that only asks the caller to run a shell command', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const action = await plugin.model('codex-mini-latest');
    server.setNextResponse({
      body: fakeResponse({
        model: 'codex-mini-latest',
        output: [
          {
            id: 'lsc_1',
            type: 'local_shell_call',
            call_id: 'call_1',
            status: 'completed',
            action: { type: 'exec', command: ['ls'], env: {} },
          },
        ],
      }),
    });

    await expect(
      action({
        messages: [{ role: 'user', content: [{ text: 'list files' }] }],
        config: { tools: [{ type: 'local_shell' }] },
      })
    ).rejects.toMatchObject({
      status: 'UNIMPLEMENTED',
      message: expect.stringContaining('local_shell_call'),
    });
    expect(server.requests[server.requests.length - 1].body.tools).toEqual([
      { type: 'local_shell' },
    ]);
  });

  test('sends dual-transport models to the Chat Completions endpoint', async () => {
    const plugin = openAI({ apiKey: 'key' });
    const action = await plugin.model('gpt-4o');
    server.setNextResponse({
      body: {
        choices: [
          {
            message: { role: 'assistant', content: 'ok' },
            finish_reason: 'stop',
          },
        ],
      },
    });

    await action({ messages: [{ role: 'user', content: [{ text: 'hi' }] }] });

    expect(server.requests[server.requests.length - 1].url).toBe(
      '/v1/chat/completions'
    );
  });

  test('lists Responses-only models with the transport-aware config schema', async () => {
    const plugin = openAI({ apiKey: 'key' });
    server.setNextResponse({
      body: {
        object: 'list',
        data: [
          { id: 'gpt-5-pro', object: 'model', created: 0, owned_by: 'openai' },
        ],
      },
    });

    const [metadata] = await plugin.list!();

    expect(metadata.name).toBe('openai/gpt-5-pro');
    expect(metadata.metadata?.model.supports.tools).toBe(false);
    expect(
      Object.keys(metadata.metadata?.model.customOptions.properties)
    ).toContain('transport');
  });
});

describe('Responses output schema roots', () => {
  const arraySchema = { type: 'array', items: { type: 'string' } };
  const enumSchema = { type: 'string', enum: ['red', 'blue'] };

  function jsonRequest(schema: Record<string, unknown>): GenerateRequest {
    return {
      messages: [{ role: 'user', content: [{ text: 'pick' }] }],
      output: { format: 'json', schema },
    };
  }

  test.each([
    ['array', arraySchema],
    ['enum', enumSchema],
  ])('wraps an %s root in an object', (_, schema) => {
    const body = toOpenAIResponsesRequestBody(
      'gpt-5-pro',
      jsonRequest(schema),
      {
        objectSchemaRoot: true,
      }
    );

    expect((body.text?.format as any).schema).toEqual({
      type: 'object',
      properties: { value: schema },
      required: ['value'],
      additionalProperties: false,
    });
  });

  test.each([
    ['array', arraySchema],
    ['enum', enumSchema],
  ])('leaves an %s root alone without objectSchemaRoot', (_, schema) => {
    const body = toOpenAIResponsesRequestBody('gpt-5-pro', jsonRequest(schema));

    expect((body.text?.format as any).schema).toEqual(schema);
  });

  test('leaves an object root alone', () => {
    const schema = {
      type: 'object',
      properties: { colour: { type: 'string' } },
    };
    const body = toOpenAIResponsesRequestBody(
      'gpt-5-pro',
      jsonRequest(schema),
      {
        objectSchemaRoot: true,
      }
    );

    expect((body.text?.format as any).schema).toEqual(schema);
  });

  test.each([
    ['array', '{"value":["a","b"]}', ['a', 'b']],
    ['enum', '{"value":"red"}', 'red'],
    ['truncated array', '{"value":["a","b', ['a', 'b']],
  ])('unwraps a wrapped %s reply', (_, text, expected) => {
    const result = fromOpenAIResponse(textResponse(text), true, true);

    expect(result.message?.content).toEqual([{ data: expected }]);
  });

  test('does not unwrap unless asked', () => {
    const result = fromOpenAIResponse(
      textResponse('{"value":"red"}'),
      true,
      false
    );

    expect(result.message?.content).toEqual([{ data: { value: 'red' } }]);
  });

  describe('through the openAI plugin', () => {
    let server: FakeOpenAIServer;
    let previousBaseUrl: string | undefined;

    beforeAll(async () => {
      server = new FakeOpenAIServer();
      await server.start();
      previousBaseUrl = process.env.OPENAI_BASE_URL;
      process.env.OPENAI_BASE_URL = server.baseUrl;
    });

    afterAll(() => {
      if (previousBaseUrl === undefined) {
        delete process.env.OPENAI_BASE_URL;
      } else {
        process.env.OPENAI_BASE_URL = previousBaseUrl;
      }
      server.stop();
    });

    test.each([
      ['array', z.array(z.string()), '{"value":["a","b"]}', ['a', 'b']],
      ['enum', z.enum(['red', 'blue']), '{"value":"red"}', 'red'],
    ])(
      'wraps an %s root on the wire and unwraps the reply',
      async (_, schema, reply, expected) => {
        const ai = genkit({ plugins: [openAI({ apiKey: 'key' })] });
        server.setNextResponse({ body: textResponse(reply) });

        const { output } = await ai.generate({
          model: openAI.model('gpt-5-pro'),
          prompt: 'pick',
          output: { schema },
        });

        const sent = server.requests[server.requests.length - 1];
        expect(sent.url).toBe('/v1/responses');
        expect(sent.body.text.format.schema.type).toBe('object');
        expect(sent.body.text.format.schema.required).toEqual(['value']);
        expect(output).toEqual(expected);
      }
    );
  });
});

describe('chat completions transport handling', () => {
  let server: FakeOpenAIServer;

  beforeAll(async () => {
    server = new FakeOpenAIServer();
    await server.start();
  });

  afterAll(() => {
    server.stop();
  });

  test('transport never reaches the Chat Completions wire', async () => {
    const client = new OpenAI({ apiKey: 'key', baseURL: server.baseUrl });
    const runner = openAIModelRunner('gpt-4o', client);
    const request: GenerateRequest = {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
      config: { transport: 'auto' },
    };

    await runner(request);

    const sent = server.requests[server.requests.length - 1];
    expect(sent.url).toBe('/v1/chat/completions');
    expect(sent.body).not.toHaveProperty('transport');
  });

  test('rejects an opt-in to the responses transport', async () => {
    const client = new OpenAI({ apiKey: 'key', baseURL: server.baseUrl });
    const runner = openAIModelRunner('gpt-4o', client);

    await expect(
      runner({
        messages: [{ role: 'user', content: [{ text: 'hi' }] }],
        config: { transport: 'responses' },
      })
    ).rejects.toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });
});
