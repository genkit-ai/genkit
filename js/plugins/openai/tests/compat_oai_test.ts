/**
 * Copyright 2024 The Fire Company
 * Copyright 2024 Google LLC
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

import type {
  GenerateRequest,
  GenerateResponseChunkData,
  GenerateResponseData,
  MessageData,
  Part,
  Role,
} from 'genkit';
import { logger } from 'genkit/logging';
import OpenAI, {
  APIConnectionTimeoutError,
  APIError,
  APIUserAbortError,
} from 'openai';
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionMessageToolCall,
  ChatCompletionRole,
} from 'openai/resources/index.mjs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { defineCompatOpenAIEmbedder } from '../src/embedder.js';
import {
  ChatCompletionCommonConfigSchema,
  ModelRequestBuilder,
  fromOpenAIChoice,
  fromOpenAIChunkChoice,
  fromOpenAIToolCall,
  openAIModelRunner,
  toOpenAIMessages,
  toOpenAIRequestBody,
  toOpenAIRole,
  toOpenAITextAndMedia,
  toOpenAITool,
} from '../src/model.js';
import { FakeOpenAIServer } from './fake_openai_server.js';

vi.mock('genkit/model', async () => {
  const originalModule =
    await vi.importActual<typeof import('genkit/model')>('genkit/model');
  return {
    ...originalModule,
    defineModel: vi.fn((_, runner) => {
      return runner;
    }),
  };
});

describe('toOpenAIRole', () => {
  const testCases: {
    genkitRole: Role;
    expectedOpenAiRole: ChatCompletionRole;
  }[] = [
    {
      genkitRole: 'user',
      expectedOpenAiRole: 'user',
    },
    {
      genkitRole: 'model',
      expectedOpenAiRole: 'assistant',
    },
    {
      genkitRole: 'system',
      expectedOpenAiRole: 'system',
    },
    {
      genkitRole: 'tool',
      expectedOpenAiRole: 'tool',
    },
  ];

  for (const test of testCases) {
    it(`should map Genkit "${test.genkitRole}" role to OpenAI "${test.expectedOpenAiRole}" role`, () => {
      const actualOutput = toOpenAIRole(test.genkitRole);
      expect(actualOutput).toBe(test.expectedOpenAiRole);
    });
  }

  it('should throw an error for unknown roles', () => {
    expect(() => toOpenAIRole('unknown' as Role)).toThrowError(
      "role unknown doesn't map to an OpenAI role."
    );
  });
});

describe('toOpenAiTextAndMedia', () => {
  it('should transform text content correctly', () => {
    const part: Part = { text: 'hi' };
    const actualOutput = toOpenAITextAndMedia(part, 'low');
    expect(actualOutput).toStrictEqual({ type: 'text', text: 'hi' });
  });

  it('should transform image media content correctly', () => {
    const part: Part = {
      media: {
        contentType: 'image/jpeg',
        url: 'https://example.com/image.jpg',
      },
    };
    const actualOutput = toOpenAITextAndMedia(part, 'low');
    expect(actualOutput).toStrictEqual({
      type: 'image_url',
      image_url: {
        url: 'https://example.com/image.jpg',
        detail: 'low',
      },
    });
  });

  it('should transform PDF file content correctly with base64 data', () => {
    const part: Part = {
      media: {
        contentType: 'application/pdf',
        url: 'data:application/pdf;base64,JVBERi0xLjQKJeLjz9MK',
      },
    };
    const actualOutput = toOpenAITextAndMedia(part, 'low');
    expect(actualOutput).toStrictEqual({
      type: 'file',
      file: {
        filename: 'file.pdf',
        file_data: 'data:application/pdf;base64,JVBERi0xLjQKJeLjz9MK',
      },
    });
  });

  it('should transform PDF file without explicit contentType from data URL', () => {
    const part: Part = {
      media: {
        url: 'data:application/pdf;base64,JVBERi0xLjQKJeLjz9MK',
      },
    };
    const actualOutput = toOpenAITextAndMedia(part, 'low');
    expect(actualOutput).toStrictEqual({
      type: 'file',
      file: {
        filename: 'file.pdf',
        file_data: 'data:application/pdf;base64,JVBERi0xLjQKJeLjz9MK',
      },
    });
  });

  it('should transform image from data URL without explicit contentType', () => {
    const part: Part = {
      media: {
        url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA',
      },
    };
    const actualOutput = toOpenAITextAndMedia(part, 'high');
    expect(actualOutput).toStrictEqual({
      type: 'image_url',
      image_url: {
        url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA',
        detail: 'high',
      },
    });
  });

  it('should transform image from signed URLs', () => {
    const part: Part = {
      media: {
        url: 'https://storage.googleapis.com/bucket/image.png?X-Goog-Signature=fake',
      },
    };
    expect(toOpenAITextAndMedia(part, 'low')).toStrictEqual({
      type: 'image_url',
      image_url: {
        url: 'https://storage.googleapis.com/bucket/image.png?X-Goog-Signature=fake',
        detail: 'low',
      },
    });
  });

  it('should throw error for file URLs (non-base64 PDFs)', () => {
    const part: Part = {
      media: {
        contentType: 'application/pdf',
        url: 'https://example.com/document.pdf',
      },
    };
    expect(() => toOpenAITextAndMedia(part, 'low')).toThrowError(
      'File URLs are not supported for chat completions'
    );
  });

  it('should throw an error for unknown parts', () => {
    const part: Part = { data: 'hi' };
    expect(() => toOpenAITextAndMedia(part, 'low')).toThrowError(
      `Unsupported genkit part fields encountered for current message role: {"data":"hi"}`
    );
  });
});

describe('toOpenAiMessages', () => {
  const testCases = [
    {
      should: 'transform tool request content correctly',
      inputMessages: [
        {
          role: 'model',
          content: [
            {
              toolRequest: {
                ref: 'call_SVDpFV2l2fW88QRFtv85FWwM',
                name: 'tellAFunnyJoke',
                input: { topic: 'bob' },
              },
            },
          ],
        },
      ],
      expectedOutput: [
        {
          role: 'assistant',
          tool_calls: [
            {
              id: 'call_SVDpFV2l2fW88QRFtv85FWwM',
              type: 'function',
              function: {
                name: 'tellAFunnyJoke',
                arguments: '{"topic":"bob"}',
              },
            },
          ],
        },
      ],
    },
    {
      should: 'keep text alongside tool request content',
      inputMessages: [
        {
          role: 'model',
          content: [
            { text: 'Let me look that up.' },
            {
              toolRequest: {
                ref: 'call_1',
                name: 'lookup',
                input: {},
              },
            },
          ],
        },
      ],
      expectedOutput: [
        {
          role: 'assistant',
          content: 'Let me look that up.',
          tool_calls: [
            {
              id: 'call_1',
              type: 'function',
              function: { name: 'lookup', arguments: '{}' },
            },
          ],
        },
      ],
    },
    {
      should: 'echo reasoning alongside tool request content',
      inputMessages: [
        {
          role: 'model',
          content: [
            { reasoning: 'I should call the tool.' },
            { text: 'Let me look that up.' },
            {
              toolRequest: {
                ref: 'call_1',
                name: 'lookup',
                input: {},
              },
            },
          ],
        },
      ],
      expectedOutput: [
        {
          role: 'assistant',
          content: 'Let me look that up.',
          reasoning_content: 'I should call the tool.',
          tool_calls: [
            {
              id: 'call_1',
              type: 'function',
              function: { name: 'lookup', arguments: '{}' },
            },
          ],
        },
      ],
    },
    {
      should: 'echo reasoning on a text-only assistant message',
      inputMessages: [
        {
          role: 'model',
          content: [{ reasoning: 'Simple greeting.' }, { text: 'Hi there!' }],
        },
      ],
      expectedOutput: [
        {
          role: 'assistant',
          content: 'Hi there!',
          reasoning_content: 'Simple greeting.',
        },
      ],
    },
    {
      should: 'transform tool response text content correctly',
      inputMessages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_SVDpFV2l2fW88QRFtv85FWwM',
                name: 'tellAFunnyJoke',
                output: 'Why did the bob cross the road?',
              },
            },
          ],
        },
      ],
      expectedOutput: [
        {
          role: 'tool',
          tool_call_id: 'call_SVDpFV2l2fW88QRFtv85FWwM',
          content: 'Why did the bob cross the road?',
        },
      ],
    },
    {
      should: 'transform tool response json content correctly',
      inputMessages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_SVDpFV2l2fW88QRFtv85FWwM',
                name: 'tellAFunnyJoke',
                output: { test: 'example' },
              },
            },
          ],
        },
      ],
      expectedOutput: [
        {
          role: 'tool',
          tool_call_id: 'call_SVDpFV2l2fW88QRFtv85FWwM',
          content: JSON.stringify({ test: 'example' }),
        },
      ],
    },
    {
      should: 'transform tool response multipart content correctly',
      inputMessages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_1',
                name: 'screenshot',
                output: { title: 'Home' },
                content: [
                  { text: 'caption' },
                  {
                    media: {
                      url: 'data:image/png;base64,AAA',
                      contentType: 'image/png',
                    },
                  },
                  {
                    media: {
                      url: 'data:application/gzip;base64,H4sI',
                      contentType: 'application/gzip',
                    },
                  },
                  { resource: { uri: 'demo://resource/1' } },
                ],
              },
            },
          ],
        },
      ],
      expectedOutput: [
        {
          role: 'tool',
          tool_call_id: 'call_1',
          content: [
            '{"title":"Home"}',
            'caption',
            '[application/gzip content omitted: not supported by the model]',
            'Resource: demo://resource/1',
            '[1 media part(s) follow in the next message]',
          ].join('\n\n'),
        },
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Media returned by tool "screenshot":' },
            {
              type: 'image_url',
              image_url: { url: 'data:image/png;base64,AAA', detail: 'auto' },
            },
          ],
        },
      ],
    },
    {
      should: 'transform text content correctly',
      inputMessages: [
        { role: 'user', content: [{ text: 'hi' }] },
        { role: 'model', content: [{ text: 'how can I help you?' }] },
        { role: 'user', content: [{ text: 'I am testing' }] },
      ],
      expectedOutput: [
        { role: 'user', content: 'hi' },
        { role: 'assistant', content: 'how can I help you?' },
        { role: 'user', content: 'I am testing' },
      ],
    },
    {
      should: 'transform multi-modal (text + media) content correctly',
      inputMessages: [
        {
          role: 'user',
          content: [
            { text: 'describe the following image:' },
            {
              media: {
                contentType: 'image/jpeg',
                url: 'https://img.freepik.com/free-photo/abstract-autumn-beauty-multi-colored-leaf-vein-pattern-generated-by-ai_188544-9871.jpg?size=626&ext=jpg&ga=GA1.1.735520172.1710720000&semt=ais',
              },
            },
          ],
        },
      ],
      expectedOutput: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'describe the following image:' },
            {
              type: 'image_url',
              image_url: {
                url: 'https://img.freepik.com/free-photo/abstract-autumn-beauty-multi-colored-leaf-vein-pattern-generated-by-ai_188544-9871.jpg?size=626&ext=jpg&ga=GA1.1.735520172.1710720000&semt=ais',
                detail: 'auto',
              },
            },
          ],
        },
      ],
    },
    {
      should: 'transform system messages correctly',
      inputMessages: [
        { role: 'system', content: [{ text: 'system message' }] },
      ],
      expectedOutput: [{ role: 'system', content: 'system message' }],
    },
  ];

  for (const test of testCases) {
    it(test.should, () => {
      const actualOutput = toOpenAIMessages(
        test.inputMessages as MessageData[]
      );
      expect(actualOutput).toStrictEqual(test.expectedOutput);
    });
  }

  it('orders parallel tool messages before a single trailing user message for media', () => {
    const actualOutput = toOpenAIMessages([
      {
        role: 'tool',
        content: [
          {
            toolResponse: {
              ref: 'call_1',
              name: 'firstShot',
              output: { ok: true },
              content: [
                {
                  media: {
                    url: 'data:image/png;base64,AAA',
                    contentType: 'image/png',
                  },
                },
              ],
            },
          },
          {
            toolResponse: {
              ref: 'call_2',
              name: 'secondShot',
              output: { ok: true },
              content: [
                {
                  media: {
                    url: 'data:image/jpeg;base64,BBB',
                    contentType: 'image/jpeg',
                  },
                },
              ],
            },
          },
        ],
      },
    ]);

    expect(actualOutput).toStrictEqual([
      {
        role: 'tool',
        tool_call_id: 'call_1',
        content: '{"ok":true}\n\n[1 media part(s) follow in the next message]',
      },
      {
        role: 'tool',
        tool_call_id: 'call_2',
        content: '{"ok":true}\n\n[1 media part(s) follow in the next message]',
      },
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Media returned by tool "firstShot":' },
          {
            type: 'image_url',
            image_url: { url: 'data:image/png;base64,AAA', detail: 'auto' },
          },
          { type: 'text', text: 'Media returned by tool "secondShot":' },
          {
            type: 'image_url',
            image_url: { url: 'data:image/jpeg;base64,BBB', detail: 'auto' },
          },
        ],
      },
    ]);
  });

  it('degrades tool response images to notes when media is disabled', () => {
    const actualOutput = toOpenAIMessages(
      [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_1',
                name: 'screenshot',
                output: { ok: true },
                content: [
                  {
                    media: {
                      url: 'data:image/png;base64,AAA',
                      contentType: 'image/png',
                    },
                  },
                ],
              },
            },
          ],
        },
      ],
      'auto',
      { media: false }
    );

    expect(actualOutput).toStrictEqual([
      {
        role: 'tool',
        tool_call_id: 'call_1',
        content:
          '{"ok":true}\n\n[image/png content omitted: not supported by the model]',
      },
    ]);
  });
});

describe('fromOpenAiToolCall', () => {
  it('should transform tool call correctly', () => {
    const toolCall: ChatCompletionMessageToolCall = {
      id: 'call_SVDpFV2l2fW88QRFtv85FWwM',
      type: 'function',
      function: {
        name: 'tellAFunnyJoke',
        arguments: '{"topic":"bob"}',
      },
    };
    const actualOutput = fromOpenAIToolCall(toolCall, {
      message: { tool_calls: [toolCall] },
      finish_reason: 'tool_calls',
    } as ChatCompletion.Choice);
    expect(actualOutput).toStrictEqual({
      toolRequest: {
        ref: 'call_SVDpFV2l2fW88QRFtv85FWwM',
        name: 'tellAFunnyJoke',
        input: { topic: 'bob' },
      },
    });
  });

  it('should proxy null-ish arguments', () => {
    const toolCall: ChatCompletionMessageToolCall = {
      id: 'call_SVDpFV2l2fW88QRFtv85FWwM',
      type: 'function',
      function: {
        name: 'tellAFunnyJoke',
        arguments: '',
      },
    };
    const actualOutput = fromOpenAIToolCall(toolCall, {
      message: { tool_calls: [toolCall] },
      finish_reason: 'tool_calls',
    } as ChatCompletion.Choice);
    expect(actualOutput).toStrictEqual({
      toolRequest: {
        ref: 'call_SVDpFV2l2fW88QRFtv85FWwM',
        name: 'tellAFunnyJoke',
        input: '',
      },
    });
  });

  it('should throw an error if tool call is missing required fields', () => {
    const toolCall: ChatCompletionMessageToolCall = {
      id: 'call_SVDpFV2l2fW88QRFtv85FWwM',
      type: 'function',
      function: undefined as any,
    };

    expect(() =>
      fromOpenAIToolCall(toolCall, {
        message: { tool_calls: [toolCall] },
        finish_reason: 'tool_calls',
      } as ChatCompletion.Choice)
    ).toThrowError(
      'Unexpected openAI chunk choice. tool_calls was provided but one or more tool_calls is missing.'
    );
  });
});

describe('fromOpenAiChoice', () => {
  const testCases: {
    should: string;
    choice: ChatCompletion.Choice;
    jsonMode?: boolean;
    expectedOutput: GenerateResponseData;
  }[] = [
    {
      should: 'work with text',
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: 'Tell a joke about dogs.',
          refusal: null,
        },
        finish_reason: 'whatever' as any,
        logprobs: null,
      },
      expectedOutput: {
        finishReason: 'other',
        message: {
          role: 'model',
          content: [{ text: 'Tell a joke about dogs.' }],
        },
      },
    },
    {
      should: 'work with json',
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: JSON.stringify({ json: 'test' }),
          refusal: null,
        },
        finish_reason: 'content_filter',
        logprobs: null,
      },
      jsonMode: true,
      expectedOutput: {
        finishReason: 'blocked',
        message: {
          role: 'model',
          content: [{ data: { json: 'test' } }],
        },
      },
    },
    {
      should: 'work with tools',
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: 'Tool call',
          refusal: null,
          tool_calls: [
            {
              id: 'ref123',
              type: 'function',
              function: {
                name: 'exampleTool',
                arguments: JSON.stringify({ param: 'value' }),
              },
            },
          ],
        },
        finish_reason: 'tool_calls',
        logprobs: null,
      },
      expectedOutput: {
        message: {
          role: 'model',
          content: [
            { text: 'Tool call' },
            {
              toolRequest: {
                name: 'exampleTool',
                input: { param: 'value' },
                ref: 'ref123',
              },
            },
          ],
        },
        finishReason: 'stop',
      },
    },
    {
      should: 'work with reasoning_content',
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: null,
          reasoning_content: 'Let me think about this step by step...',
          refusal: null,
        } as any,
        finish_reason: 'stop',
        logprobs: null,
      },
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [{ reasoning: 'Let me think about this step by step...' }],
        },
      },
    },
    {
      should: 'work with both reasoning_content and content',
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: 'Final answer',
          reasoning_content: 'Let me think...',
          refusal: null,
        } as any,
        finish_reason: 'stop',
        logprobs: null,
      },
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [{ reasoning: 'Let me think...' }, { text: 'Final answer' }],
        },
      },
    },
    {
      should: 'keep reasoning_content and content alongside tool_calls',
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: 'Let me look that up.',
          reasoning_content: 'Need to call lookup.',
          refusal: null,
          tool_calls: [
            {
              id: 'ref123',
              type: 'function',
              function: { name: 'lookup', arguments: '{}' },
            },
          ],
        } as any,
        finish_reason: 'tool_calls',
        logprobs: null,
      },
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [
            { reasoning: 'Need to call lookup.' },
            { text: 'Let me look that up.' },
            { toolRequest: { name: 'lookup', input: {}, ref: 'ref123' } },
          ],
        },
      },
    },
    {
      should: 'not parse preamble text as json when tool_calls are present',
      jsonMode: true,
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: 'Let me look that up.',
          refusal: null,
          tool_calls: [
            {
              id: 'ref123',
              type: 'function',
              function: { name: 'lookup', arguments: '{}' },
            },
          ],
        },
        finish_reason: 'tool_calls',
        logprobs: null,
      },
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [
            { text: 'Let me look that up.' },
            { toolRequest: { name: 'lookup', input: {}, ref: 'ref123' } },
          ],
        },
      },
    },
    {
      should: 'not ignore content when tool_calls is an empty array',
      choice: {
        index: 0,
        message: {
          role: 'assistant',
          content: 'I have the answer.',
          tool_calls: [],
          refusal: null,
        },
        finish_reason: 'stop',
        logprobs: null,
      },
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [{ text: 'I have the answer.' }],
        },
      },
    },
  ];

  for (const test of testCases) {
    it(test.should, () => {
      const actualOutput = fromOpenAIChoice(test.choice, test.jsonMode);
      expect(actualOutput).toStrictEqual(test.expectedOutput);
    });
  }
});

describe('fromOpenAiChunkChoice', () => {
  const testCases: {
    should: string;
    chunkChoice: ChatCompletionChunk.Choice;
    jsonMode?: boolean;
    expectedOutput: GenerateResponseData;
  }[] = [
    {
      should: 'work with text',
      chunkChoice: {
        index: 0,
        delta: {
          role: 'assistant',
          content: 'Tell a joke about dogs.',
        },
        finish_reason: 'whatever' as any,
      },
      expectedOutput: {
        finishReason: 'other',
        message: {
          role: 'model',
          content: [{ text: 'Tell a joke about dogs.' }],
        },
      },
    },
    {
      should: 'emit a complete json delta as text in json mode',
      chunkChoice: {
        index: 0,
        delta: {
          role: 'assistant',
          content: JSON.stringify({ json: 'test' }),
        },
        finish_reason: null,
        logprobs: null,
      },
      jsonMode: true,
      expectedOutput: {
        finishReason: 'unknown',
        message: {
          role: 'model',
          content: [{ text: '{"json":"test"}' }],
        },
      },
    },
    {
      // OpenAI streams `{}` and `[]` as standalone tokens inside larger
      // documents, so a delta that parses on its own must stay text.
      should: 'emit a standalone empty object delta as text in json mode',
      chunkChoice: {
        index: 0,
        delta: { role: 'assistant', content: '{}' },
        finish_reason: null,
      },
      jsonMode: true,
      expectedOutput: {
        finishReason: 'unknown',
        message: { role: 'model', content: [{ text: '{}' }] },
      },
    },
    {
      should: 'work with tools',
      chunkChoice: {
        index: 0,
        delta: {
          role: 'assistant',
          content: 'Tool call',
          tool_calls: [
            {
              index: 0,
              id: 'ref123',
              function: {
                name: 'exampleTool',
                arguments: JSON.stringify({ param: 'value' }),
              },
            },
          ],
        },
        finish_reason: 'tool_calls',
      },
      expectedOutput: {
        message: {
          role: 'model',
          content: [
            { text: 'Tool call' },
            {
              toolRequest: {
                name: 'exampleTool',
                input: { param: 'value' },
                ref: 'ref123',
              },
            },
          ],
        },
        finishReason: 'stop',
      },
    },
    {
      should: 'emit a partial json fragment as text in json mode',
      chunkChoice: {
        index: 0,
        delta: { role: 'assistant', content: '{"json"' },
        finish_reason: null,
      },
      jsonMode: true,
      expectedOutput: {
        finishReason: 'unknown',
        message: { role: 'model', content: [{ text: '{"json"' }] },
      },
    },
    {
      should: 'emit a scalar json fragment as text in json mode',
      chunkChoice: {
        index: 0,
        delta: { role: 'assistant', content: '12' },
        finish_reason: null,
      },
      jsonMode: true,
      expectedOutput: {
        finishReason: 'unknown',
        message: { role: 'model', content: [{ text: '12' }] },
      },
    },
    {
      should: 'emit a preamble-only delta as text in json mode',
      chunkChoice: {
        index: 0,
        delta: { role: 'assistant', content: 'Let me look' },
        finish_reason: null,
      },
      jsonMode: true,
      expectedOutput: {
        finishReason: 'unknown',
        message: { role: 'model', content: [{ text: 'Let me look' }] },
      },
    },
    {
      should: 'not parse text that accompanies tool calls in json mode',
      chunkChoice: {
        index: 0,
        delta: {
          role: 'assistant',
          content: '{"not":"output"}',
          tool_calls: [
            {
              index: 0,
              id: 'ref123',
              function: {
                name: 'exampleTool',
                arguments: JSON.stringify({ param: 'value' }),
              },
            },
          ],
        },
        finish_reason: 'tool_calls',
      },
      jsonMode: true,
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [
            { text: '{"not":"output"}' },
            {
              toolRequest: {
                name: 'exampleTool',
                input: { param: 'value' },
                ref: 'ref123',
              },
            },
          ],
        },
      },
    },
    {
      should: 'work with tool calls only',
      chunkChoice: {
        index: 0,
        delta: {
          role: 'assistant',
          tool_calls: [
            {
              index: 0,
              id: 'ref123',
              function: {
                name: 'exampleTool',
                arguments: JSON.stringify({ param: 'value' }),
              },
            },
          ],
        },
        finish_reason: 'tool_calls',
      },
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [
            {
              toolRequest: {
                name: 'exampleTool',
                input: { param: 'value' },
                ref: 'ref123',
              },
            },
          ],
        },
      },
    },
    {
      should: 'work with reasoning_content',
      chunkChoice: {
        index: 0,
        delta: {
          role: 'assistant',
          reasoning_content: 'Let me think about this step by step...',
        } as any,
        finish_reason: null,
      },
      expectedOutput: {
        finishReason: 'unknown',
        message: {
          role: 'model',
          content: [{ reasoning: 'Let me think about this step by step...' }],
        },
      },
    },
    {
      should: 'work with both reasoning_content and content',
      chunkChoice: {
        index: 0,
        delta: {
          role: 'assistant',
          reasoning_content: 'Let me think...',
          content: 'Final answer',
        } as any,
        finish_reason: 'stop',
      },
      expectedOutput: {
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [{ reasoning: 'Let me think...' }, { text: 'Final answer' }],
        },
      },
    },
  ];

  for (const test of testCases) {
    it(test.should, () => {
      const actualOutput = fromOpenAIChunkChoice(
        test.chunkChoice,
        test.jsonMode
      );
      expect(actualOutput).toStrictEqual(test.expectedOutput);
    });
  }
});

describe('toOpenAITool', () => {
  const inputSchema = {
    type: 'object',
    properties: { a: { type: 'number' } },
  };

  it('sends the description', () => {
    expect(
      toOpenAITool({
        name: 'add',
        description: 'Adds two numbers',
        inputSchema,
      })
    ).toEqual({
      type: 'function',
      function: {
        name: 'add',
        description: 'Adds two numbers',
        parameters: inputSchema,
      },
    });
  });

  it('leaves out an empty or blank description', () => {
    for (const description of ['', '  \n']) {
      expect(
        toOpenAITool({ name: 'add', description, inputSchema }).function
      ).not.toHaveProperty('description');
    }
  });
});

describe('toOpenAiRequestBody', () => {
  const testCases = [
    {
      should: '(gpt-3.5-turbo) handles request with text messages',
      modelName: 'gpt-3.5-turbo',
      genkitRequest: {
        messages: [
          { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
        ],
        tools: [],
        output: { format: 'text' },
        config: {
          topP: 1,
          frequency_penalty: 0.7,
          logit_bias: {
            science: 12,
            technology: 8,
            politics: -5,
            sports: 3,
          },
          logprobs: true,
          presence_penalty: -0.3,
          seed: 42,
          top_logprobs: 10,
          user: 'exampleUser123',
        },
      },
      expectedOutput: {
        messages: [
          {
            role: 'user',
            content: 'Tell a joke about dogs.',
          },
        ],
        model: 'gpt-3.5-turbo',
        response_format: { type: 'text' },
        top_p: 1,
        frequency_penalty: 0.7,
        logit_bias: {
          science: 12,
          technology: 8,
          politics: -5,
          sports: 3,
        },
        logprobs: true,
        presence_penalty: -0.3,
        seed: 42,
        top_logprobs: 10,
        user: 'exampleUser123',
      },
    },
    {
      should: '(gpt-3.5-turbo) handles request with text messages and tools',
      modelName: 'gpt-3.5-turbo',
      genkitRequest: {
        messages: [
          { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
          {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  input: { topic: 'dogs' },
                },
              },
            ],
          },
          {
            role: 'tool',
            content: [
              {
                toolResponse: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  output: 'Why did the dogs cross the road?',
                },
              },
            ],
          },
        ],
        tools: [
          {
            name: 'tellAFunnyJoke',
            description:
              'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
            inputSchema: {
              type: 'object',
              properties: { topic: { type: 'string' } },
              required: ['topic'],
              additionalProperties: false,
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            outputSchema: {
              type: 'string',
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
          },
        ],
        output: { format: 'text' },
      },
      expectedOutput: {
        messages: [
          {
            role: 'user',
            content: 'Tell a joke about dogs.',
          },
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                type: 'function',
                function: {
                  name: 'tellAFunnyJoke',
                  arguments: '{"topic":"dogs"}',
                },
              },
            ],
          },
          {
            role: 'tool',
            tool_call_id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
            content: 'Why did the dogs cross the road?',
          },
        ],
        tools: [
          {
            type: 'function',
            function: {
              name: 'tellAFunnyJoke',
              description:
                'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
              parameters: {
                type: 'object',
                properties: { topic: { type: 'string' } },
                required: ['topic'],
                additionalProperties: false,
                $schema: 'http://json-schema.org/draft-07/schema#',
              },
            },
          },
        ],
        model: 'gpt-3.5-turbo',
        response_format: {
          type: 'text',
        },
      },
    },
    {
      should: '(gpt-3.5-turbo) sets response_format if output.format=json',
      modelName: 'gpt-3.5-turbo',
      genkitRequest: {
        messages: [
          { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
          {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  input: { topic: 'dogs' },
                },
              },
            ],
          },
          {
            role: 'tool',
            content: [
              {
                toolResponse: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  output: 'Why did the dogs cross the road?',
                },
              },
            ],
          },
        ],
        tools: [
          {
            name: 'tellAFunnyJoke',
            description:
              'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
            inputSchema: {
              type: 'object',
              properties: { topic: { type: 'string' } },
              required: ['topic'],
              additionalProperties: false,
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            outputSchema: {
              type: 'string',
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
          },
        ],
        output: { format: 'json' },
      },
      expectedOutput: {
        messages: [
          {
            role: 'user',
            content: 'Tell a joke about dogs.',
          },
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                type: 'function',
                function: {
                  name: 'tellAFunnyJoke',
                  arguments: '{"topic":"dogs"}',
                },
              },
            ],
          },
          {
            role: 'tool',
            tool_call_id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
            content: 'Why did the dogs cross the road?',
          },
        ],
        tools: [
          {
            type: 'function',
            function: {
              name: 'tellAFunnyJoke',
              description:
                'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
              parameters: {
                type: 'object',
                properties: { topic: { type: 'string' } },
                required: ['topic'],
                additionalProperties: false,
                $schema: 'http://json-schema.org/draft-07/schema#',
              },
            },
          },
        ],
        model: 'gpt-3.5-turbo',
        response_format: { type: 'json_object' },
      },
    },
    {
      should: '(gpt-4-turbo) sets response_format if output.format=json',
      modelName: 'gpt-4-turbo',
      genkitRequest: {
        messages: [
          { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
          {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  input: { topic: 'dogs' },
                },
              },
            ],
          },
          {
            role: 'tool',
            content: [
              {
                toolResponse: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  output: 'Why did the dogs cross the road?',
                },
              },
            ],
          },
        ],
        tools: [
          {
            name: 'tellAFunnyJoke',
            description:
              'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
            inputSchema: {
              type: 'object',
              properties: { topic: { type: 'string' } },
              required: ['topic'],
              additionalProperties: false,
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            outputSchema: {
              type: 'string',
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
          },
        ],
        output: { format: 'json' },
      },
      expectedOutput: {
        messages: [
          {
            role: 'user',
            content: 'Tell a joke about dogs.',
          },
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                type: 'function',
                function: {
                  name: 'tellAFunnyJoke',
                  arguments: '{"topic":"dogs"}',
                },
              },
            ],
          },
          {
            role: 'tool',
            tool_call_id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
            content: 'Why did the dogs cross the road?',
          },
        ],
        tools: [
          {
            type: 'function',
            function: {
              name: 'tellAFunnyJoke',
              description:
                'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
              parameters: {
                type: 'object',
                properties: { topic: { type: 'string' } },
                required: ['topic'],
                additionalProperties: false,
                $schema: 'http://json-schema.org/draft-07/schema#',
              },
            },
          },
        ],
        model: 'gpt-4-turbo',
        response_format: { type: 'json_object' },
      },
    },
    {
      should: '(gpt-4o) sets response_format if output.format=json',
      modelName: 'gpt-4o',
      genkitRequest: {
        messages: [
          { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
          {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  input: { topic: 'dogs' },
                },
              },
            ],
          },
          {
            role: 'tool',
            content: [
              {
                toolResponse: {
                  ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                  name: 'tellAFunnyJoke',
                  output: 'Why did the dogs cross the road?',
                },
              },
            ],
          },
        ],
        tools: [
          {
            name: 'tellAFunnyJoke',
            description:
              'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
            inputSchema: {
              type: 'object',
              properties: { topic: { type: 'string' } },
              required: ['topic'],
              additionalProperties: false,
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            outputSchema: {
              type: 'string',
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
          },
        ],
        output: { format: 'json' },
      },
      expectedOutput: {
        messages: [
          {
            role: 'user',
            content: 'Tell a joke about dogs.',
          },
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                type: 'function',
                function: {
                  name: 'tellAFunnyJoke',
                  arguments: '{"topic":"dogs"}',
                },
              },
            ],
          },
          {
            role: 'tool',
            tool_call_id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
            content: 'Why did the dogs cross the road?',
          },
        ],
        tools: [
          {
            type: 'function',
            function: {
              name: 'tellAFunnyJoke',
              description:
                'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
              parameters: {
                type: 'object',
                properties: { topic: { type: 'string' } },
                required: ['topic'],
                additionalProperties: false,
                $schema: 'http://json-schema.org/draft-07/schema#',
              },
            },
          },
        ],
        model: 'gpt-4o',
        response_format: { type: 'json_object' },
      },
    },
  ];
  for (const test of testCases) {
    it(test.should, () => {
      const actualOutput = toOpenAIRequestBody(
        test.modelName,
        test.genkitRequest as GenerateRequest
      );
      expect(actualOutput).toStrictEqual(test.expectedOutput);
    });
  }

  it('(gpt4) does NOT set response_format in openai request body', () => {
    // In either case - output.format='json' or output.format='text' - do NOT set response_format in the OpenAI request body explicitly.
    const modelName = 'gpt-4';
    const genkitRequestTextFormat = {
      messages: [
        { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                input: { topic: 'dogs' },
              },
            },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                output: 'Why did the dogs cross the road?',
              },
            },
          ],
        },
      ],
      tools: [
        {
          name: 'tellAFunnyJoke',
          description:
            'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
          inputSchema: {
            type: 'object',
            properties: { topic: { type: 'string' } },
            required: ['topic'],
            additionalProperties: false,
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
          outputSchema: {
            type: 'string',
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
        },
      ],
      output: { format: 'text' },
    };
    const genkitRequestJsonFormat = {
      messages: [
        { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                input: { topic: 'dogs' },
              },
            },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                output: 'Why did the dogs cross the road?',
              },
            },
          ],
        },
      ],
      tools: [
        {
          name: 'tellAFunnyJoke',
          description:
            'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
          inputSchema: {
            type: 'object',
            properties: { topic: { type: 'string' } },
            required: ['topic'],
            additionalProperties: false,
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
          outputSchema: {
            type: 'string',
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
        },
      ],
      output: { format: 'json' },
    };
    const expectedOutput = {
      messages: [
        {
          role: 'user',
          content: 'Tell a joke about dogs.',
        },
        {
          role: 'assistant',
          tool_calls: [
            {
              id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
              type: 'function',
              function: {
                name: 'tellAFunnyJoke',
                arguments: '{"topic":"dogs"}',
              },
            },
          ],
        },
        {
          role: 'tool',
          tool_call_id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
          content: 'Why did the dogs cross the road?',
        },
      ],
      tools: [
        {
          type: 'function',
          function: {
            name: 'tellAFunnyJoke',
            description:
              'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
            parameters: {
              type: 'object',
              properties: { topic: { type: 'string' } },
              required: ['topic'],
              additionalProperties: false,
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
          },
        },
      ],
      model: 'gpt-4',
    };
    const actualOutput1 = toOpenAIRequestBody(
      modelName,
      genkitRequestTextFormat as GenerateRequest
    );
    const actualOutput2 = toOpenAIRequestBody(
      modelName,
      genkitRequestJsonFormat as GenerateRequest
    );
    expect(actualOutput1).toStrictEqual({
      ...expectedOutput,
      response_format: {
        type: 'text',
      },
    });
    expect(actualOutput2).toStrictEqual({
      ...expectedOutput,
      response_format: {
        type: 'json_object',
      },
    });
  });
  it('(gpt4-vision) sets response_format in openai request body', () => {
    // In either case - output.format='json' or output.format='text' - do NOT set response_format in the OpenAI request body explicitly.
    const modelName = 'gpt-4-vision';
    const genkitRequestTextFormat = {
      messages: [
        { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                input: { topic: 'dogs' },
              },
            },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                output: 'Why did the dogs cross the road?',
              },
            },
          ],
        },
      ],
      tools: [
        {
          name: 'tellAFunnyJoke',
          description:
            'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
          inputSchema: {
            type: 'object',
            properties: { topic: { type: 'string' } },
            required: ['topic'],
            additionalProperties: false,
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
          outputSchema: {
            type: 'string',
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
        },
      ],
      output: { format: 'text' },
    };
    const genkitRequestJsonFormat = {
      messages: [
        { role: 'user', content: [{ text: 'Tell a joke about dogs.' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                input: { topic: 'dogs' },
              },
            },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'call_yTnDw3xY3KH3pkvDvccCizn1',
                name: 'tellAFunnyJoke',
                output: 'Why did the dogs cross the road?',
              },
            },
          ],
        },
      ],
      tools: [
        {
          name: 'tellAFunnyJoke',
          description:
            'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
          inputSchema: {
            type: 'object',
            properties: { topic: { type: 'string' } },
            required: ['topic'],
            additionalProperties: false,
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
          outputSchema: {
            type: 'string',
            $schema: 'http://json-schema.org/draft-07/schema#',
          },
        },
      ],
      output: { format: 'json' },
    };
    const expectedOutput = {
      messages: [
        {
          role: 'user',
          content: 'Tell a joke about dogs.',
        },
        {
          role: 'assistant',
          tool_calls: [
            {
              id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
              type: 'function',
              function: {
                name: 'tellAFunnyJoke',
                arguments: '{"topic":"dogs"}',
              },
            },
          ],
        },
        {
          role: 'tool',
          tool_call_id: 'call_yTnDw3xY3KH3pkvDvccCizn1',
          content: 'Why did the dogs cross the road?',
        },
      ],
      tools: [
        {
          type: 'function',
          function: {
            name: 'tellAFunnyJoke',
            description:
              'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
            parameters: {
              type: 'object',
              properties: { topic: { type: 'string' } },
              required: ['topic'],
              additionalProperties: false,
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
          },
        },
      ],
      model: 'gpt-4-vision',
    };
    const actualOutput1 = toOpenAIRequestBody(
      modelName,
      genkitRequestTextFormat as GenerateRequest
    );
    const actualOutput2 = toOpenAIRequestBody(
      modelName,
      genkitRequestJsonFormat as GenerateRequest
    );
    expect(actualOutput1).toStrictEqual({
      ...expectedOutput,
      response_format: {
        type: 'text',
      },
    });
    expect(actualOutput2).toStrictEqual({
      ...expectedOutput,
      response_format: {
        type: 'json_object',
      },
    });
  });
  it('sets json_schema response_format when an output schema is provided', () => {
    const schema = {
      type: 'object',
      properties: { foo: { type: 'string' } },
      required: ['foo'],
      additionalProperties: false,
    };
    const request = {
      messages: [{ role: 'user', content: [{ text: 'hello' }] }],
      output: { format: 'json', schema },
    } as unknown as GenerateRequest;

    const actualOutput = toOpenAIRequestBody('gpt-4o', request) as unknown as {
      response_format?: {
        type: string;
        json_schema?: { name: string; schema: unknown };
      };
    };

    expect(actualOutput.response_format).toStrictEqual({
      type: 'json_schema',
      json_schema: {
        name: 'output',
        schema,
      },
    });
  });

  it('sets strict inside json_schema when configured', () => {
    const schema = {
      type: 'object',
      properties: { foo: { type: 'string' } },
      required: ['foo'],
      additionalProperties: false,
    };
    const request = {
      messages: [{ role: 'user', content: [{ text: 'hello' }] }],
      config: { strict: true },
      output: { format: 'json', schema },
    } as unknown as GenerateRequest;

    const actualOutput = toOpenAIRequestBody('gpt-5', request) as any;

    expect(actualOutput.response_format).toStrictEqual({
      type: 'json_schema',
      json_schema: {
        name: 'output',
        schema,
        strict: true,
      },
    });
    expect(actualOutput.strict).toBeUndefined();
  });

  it('preserves strict false inside json_schema', () => {
    const schema = {
      type: 'object',
      properties: { foo: { type: 'string' } },
      required: ['foo'],
      additionalProperties: false,
    };
    const request = {
      messages: [{ role: 'user', content: [{ text: 'hello' }] }],
      config: { strict: false },
      output: { format: 'json', schema },
    } as unknown as GenerateRequest;

    const actualOutput = toOpenAIRequestBody('gpt-5', request) as any;

    expect(actualOutput.response_format.json_schema.strict).toBe(false);
    expect(actualOutput.strict).toBeUndefined();
  });

  it('keeps falsy config values and drops unset ones', () => {
    const request = {
      messages: [{ role: 'user', content: [{ text: 'hello' }] }],
      config: {
        temperature: 0,
        presencePenalty: 0,
        frequencyPenalty: 0,
        logProbs: false,
        parallel_tool_calls: false,
        topP: undefined,
        reasoning_effort: '',
        top_logprobs: NaN,
      },
      tools: [],
    } as unknown as GenerateRequest;

    const actualOutput = toOpenAIRequestBody('gpt-4o', request) as any;

    expect(actualOutput.temperature).toBe(0);
    expect(actualOutput.presence_penalty).toBe(0);
    expect(actualOutput.frequency_penalty).toBe(0);
    expect(actualOutput.logprobs).toBe(false);
    expect(actualOutput.parallel_tool_calls).toBe(false);
    expect(actualOutput).not.toHaveProperty('top_p');
    expect(actualOutput).not.toHaveProperty('reasoning_effort');
    expect(actualOutput).not.toHaveProperty('top_logprobs');
    expect(actualOutput).not.toHaveProperty('stop');
    expect(actualOutput).not.toHaveProperty('tools');
  });

  it('rejects strict output without a JSON schema', () => {
    const request = {
      messages: [{ role: 'user', content: [{ text: 'hello' }] }],
      config: { strict: true },
      output: { format: 'json' },
    } as unknown as GenerateRequest;

    expect(() => toOpenAIRequestBody('gpt-5', request)).toThrow(
      'OpenAI strict output requires output.format="json" and an output schema.'
    );
  });

  it('sets image_url.detail from visualDetailLevel without leaking visualDetailLevel to the request body', () => {
    const request = {
      messages: [
        {
          role: 'user',
          content: [
            {
              media: {
                contentType: 'image/jpeg',
                url: 'data:image/jpeg;base64,/9j/4AAQ',
              },
            },
          ],
        },
      ],
      config: { visualDetailLevel: 'high' },
    } as unknown as GenerateRequest;

    const actualOutput = toOpenAIRequestBody('gpt-4o', request) as any;

    expect(actualOutput.messages).toStrictEqual([
      {
        role: 'user',
        content: [
          {
            type: 'image_url',
            image_url: {
              url: 'data:image/jpeg;base64,/9j/4AAQ',
              detail: 'high',
            },
          },
        ],
      },
    ]);
    expect(actualOutput.visualDetailLevel).toBeUndefined();
  });
});

describe('openAIModelRunner', () => {
  it('should correctly run non-streaming requests', async () => {
    const openaiClient = {
      chat: {
        completions: {
          create: vi.fn(async () => ({
            choices: [{ message: { content: 'response' } }],
          })),
        },
      },
    };
    const runner = openAIModelRunner(
      'gpt-4o',
      openaiClient as unknown as OpenAI
    );
    await runner({ messages: [] });
    expect(openaiClient.chat.completions.create).toHaveBeenCalledWith(
      {
        model: 'gpt-4o',
      },
      { signal: undefined }
    );
  });

  it('marks reasoning parts only when reasoningSource is set', async () => {
    const reply = {
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: [
              {
                type: 'thinking',
                thinking: [{ type: 'text', text: 'hm' }],
                signature: 'sig',
              },
              { type: 'text', text: 'ok' },
            ],
          },
          finish_reason: 'stop',
        },
      ],
    };
    const openaiClient = {
      chat: { completions: { create: vi.fn(async () => reply) } },
    } as unknown as OpenAI;

    const unmarked = await openAIModelRunner(
      'm',
      openaiClient
    )({
      messages: [],
    });
    expect(unmarked.message?.content[0]).toEqual({
      reasoning: 'hm',
      metadata: { thoughtSignature: 'sig' },
    });

    const marked = await openAIModelRunner(
      'm',
      openaiClient,
      undefined,
      undefined,
      { reasoningSource: 'mistral' }
    )({ messages: [] });
    expect(marked.message?.content[0]).toEqual({
      reasoning: 'hm',
      metadata: { thoughtSignature: 'sig', reasoningSource: 'mistral' },
    });
  });

  it('should correctly run streaming requests', async () => {
    const openaiClient = {
      beta: {
        chat: {
          completions: {
            stream: vi.fn(
              () =>
                // Simulate OpenAI SDK request streaming
                new (class {
                  isFirstRequest = true;
                  [Symbol.asyncIterator]() {
                    return {
                      next: async () => {
                        const returnValue = this.isFirstRequest
                          ? {
                              value: {
                                choices: [{ delta: { content: 'response' } }],
                              },
                              done: false,
                            }
                          : { done: true };
                        this.isFirstRequest = false;
                        return returnValue;
                      },
                    };
                  }
                  async finalChatCompletion() {
                    return { choices: [{ message: { content: 'response' } }] };
                  }
                })()
            ),
          },
        },
      },
    };
    const sendChunk = vi.fn();
    const abortSignal = vi.fn();
    const runner = openAIModelRunner(
      'gpt-4o',
      openaiClient as unknown as OpenAI
    );
    await runner(
      { messages: [] },
      {
        sendChunk,
        streamingRequested: true,
        abortSignal: abortSignal as unknown as AbortSignal,
      }
    );
    expect(openaiClient.beta.chat.completions.stream).toHaveBeenCalledWith(
      {
        model: 'gpt-4o',
        stream: true,
        stream_options: {
          include_usage: true,
        },
      },
      { signal: abortSignal }
    );
  });

  it('should accumulate streamed tool call arguments into partial tool requests', async () => {
    // Simulate how OpenAI streams tool calls: the first delta carries the tool
    // name and id, subsequent deltas carry only fragments of the arguments JSON.
    const deltas: any[] = [
      {
        index: 0,
        delta: {
          tool_calls: [
            {
              index: 0,
              id: 'call_abc',
              function: { name: 'getWeather', arguments: '' },
            },
          ],
        },
        finish_reason: null,
      },
      {
        index: 0,
        delta: {
          tool_calls: [{ index: 0, function: { arguments: '{"city":' } }],
        },
        finish_reason: null,
      },
      {
        index: 0,
        delta: {
          tool_calls: [{ index: 0, function: { arguments: '"Tokyo"}' } }],
        },
        finish_reason: null,
      },
    ];
    const openaiClient = {
      beta: {
        chat: {
          completions: {
            stream: vi.fn(
              () =>
                new (class {
                  i = 0;
                  [Symbol.asyncIterator]() {
                    return {
                      next: async () => {
                        if (this.i < deltas.length) {
                          return {
                            value: { choices: [deltas[this.i++]] },
                            done: false,
                          };
                        }
                        return { done: true };
                      },
                    };
                  }
                  async finalChatCompletion() {
                    return {
                      choices: [
                        {
                          message: {
                            role: 'assistant',
                            tool_calls: [
                              {
                                id: 'call_abc',
                                type: 'function',
                                function: {
                                  name: 'getWeather',
                                  arguments: '{"city":"Tokyo"}',
                                },
                              },
                            ],
                          },
                          finish_reason: 'tool_calls',
                        },
                      ],
                    };
                  }
                })()
            ),
          },
        },
      },
    };
    const chunks: any[] = [];
    const runner = openAIModelRunner(
      'gpt-4o',
      openaiClient as unknown as OpenAI
    );
    await runner(
      { messages: [] },
      {
        streamingRequested: true,
        sendChunk: (chunk) => chunks.push(chunk),
      }
    );

    // Every emitted tool-request chunk should carry the tool name, ref and be
    // marked partial. No chunk should contain an empty-string input.
    const toolRequestChunks = chunks.filter((c) =>
      c.content.some((p: any) => p.toolRequest)
    );
    expect(toolRequestChunks.length).toBe(3);
    for (const chunk of toolRequestChunks) {
      const part = chunk.content[0];
      expect(part.toolRequest.name).toBe('getWeather');
      expect(part.toolRequest.ref).toBe('call_abc');
      expect(part.toolRequest.partial).toBe(true);
      expect(part.toolRequest.input).not.toBe('');
    }
    // The last chunk should have the fully accumulated, parsed input.
    const lastPart = toolRequestChunks.at(-1)!.content[0];
    expect(lastPart.toolRequest.input).toStrictEqual({ city: 'Tokyo' });
  });

  it('should stream json deltas as text so accumulated text stays valid json', async () => {
    // Real OpenAI tokenization of `{"query":"boots","filters":{},"limit":10}`:
    // `{}` arrives as its own delta and must not be dropped from the text.
    const deltas = [
      '{"',
      'query',
      '":"',
      'boots',
      '","',
      'filters',
      '":',
      '{}',
      ',"',
      'limit',
      '":',
      '10',
      '}',
    ];
    const fullText = deltas.join('');
    const openaiClient = {
      beta: {
        chat: {
          completions: {
            stream: vi.fn(
              () =>
                new (class {
                  i = 0;
                  [Symbol.asyncIterator]() {
                    return {
                      next: async () =>
                        this.i < deltas.length
                          ? {
                              value: {
                                choices: [
                                  {
                                    index: 0,
                                    delta: { content: deltas[this.i++] },
                                    finish_reason: null,
                                  },
                                ],
                              },
                              done: false,
                            }
                          : { done: true },
                    };
                  }
                  async finalChatCompletion() {
                    return {
                      choices: [
                        {
                          message: { role: 'assistant', content: fullText },
                          finish_reason: 'stop',
                        },
                      ],
                    };
                  }
                })()
            ),
          },
        },
      },
    };
    const chunks: GenerateResponseChunkData[] = [];
    const runner = openAIModelRunner(
      'gpt-4o',
      openaiClient as unknown as OpenAI
    );
    const response = await runner(
      { messages: [], output: { format: 'json' } },
      {
        streamingRequested: true,
        sendChunk: (chunk) => chunks.push(chunk),
      }
    );

    expect(
      chunks.every((c) => c.content.every((p) => p.data === undefined))
    ).toBe(true);
    expect(
      chunks.flatMap((c) => c.content.map((p) => p.text ?? '')).join('')
    ).toBe(fullText);
    expect(response.message?.content).toStrictEqual([
      { data: { query: 'boots', filters: {}, limit: 10 } },
    ]);
  });

  it('should stream preamble text then tool calls in json mode and keep both in the final message', async () => {
    const deltas: any[] = [
      { index: 0, delta: { content: 'Let me look' }, finish_reason: null },
      { index: 0, delta: { content: ' that up.' }, finish_reason: null },
      {
        index: 0,
        delta: {
          tool_calls: [
            {
              index: 0,
              id: 'call_abc',
              function: { name: 'getWeather', arguments: '{"city":"Tokyo"}' },
            },
          ],
        },
        finish_reason: null,
      },
    ];
    const openaiClient = {
      beta: {
        chat: {
          completions: {
            stream: vi.fn(
              () =>
                new (class {
                  i = 0;
                  [Symbol.asyncIterator]() {
                    return {
                      next: async () => {
                        if (this.i < deltas.length) {
                          return {
                            value: { choices: [deltas[this.i++]] },
                            done: false,
                          };
                        }
                        return { done: true };
                      },
                    };
                  }
                  async finalChatCompletion() {
                    return {
                      choices: [
                        {
                          message: {
                            role: 'assistant',
                            content: 'Let me look that up.',
                            tool_calls: [
                              {
                                id: 'call_abc',
                                type: 'function',
                                function: {
                                  name: 'getWeather',
                                  arguments: '{"city":"Tokyo"}',
                                },
                              },
                            ],
                          },
                          finish_reason: 'tool_calls',
                        },
                      ],
                    };
                  }
                })()
            ),
          },
        },
      },
    };
    const chunks: any[] = [];
    const runner = openAIModelRunner(
      'gpt-4o',
      openaiClient as unknown as OpenAI
    );
    const response = await runner(
      { messages: [], output: { format: 'json' } },
      {
        streamingRequested: true,
        sendChunk: (chunk) => chunks.push(chunk),
      }
    );

    // Preamble arrives as plain text chunks (not parsed as JSON), followed by
    // the tool request chunk.
    expect(chunks.map((c) => c.content[0])).toStrictEqual([
      { text: 'Let me look' },
      { text: ' that up.' },
      {
        toolRequest: {
          name: 'getWeather',
          ref: 'call_abc',
          input: { city: 'Tokyo' },
          partial: true,
        },
      },
    ]);
    // The final message keeps the text next to the tool request.
    expect(response.message?.content).toStrictEqual([
      { text: 'Let me look that up.' },
      {
        toolRequest: {
          name: 'getWeather',
          ref: 'call_abc',
          input: { city: 'Tokyo' },
        },
      },
    ]);
  });

  it('should skip tool-call deltas received before the tool name', async () => {
    // Simulate an (unusual) ordering where an arguments fragment arrives before
    // the delta that carries the tool name. Such nameless deltas should be
    // skipped entirely rather than emitting a tool request with no name.
    const deltas: any[] = [
      {
        index: 0,
        delta: {
          tool_calls: [{ index: 0, function: { arguments: '{"city":' } }],
        },
        finish_reason: null,
      },
      {
        index: 0,
        delta: {
          tool_calls: [
            {
              index: 0,
              id: 'call_abc',
              function: { name: 'getWeather', arguments: '"Tokyo"}' },
            },
          ],
        },
        finish_reason: null,
      },
    ];
    const openaiClient = {
      beta: {
        chat: {
          completions: {
            stream: vi.fn(
              () =>
                new (class {
                  i = 0;
                  [Symbol.asyncIterator]() {
                    return {
                      next: async () => {
                        if (this.i < deltas.length) {
                          return {
                            value: { choices: [deltas[this.i++]] },
                            done: false,
                          };
                        }
                        return { done: true };
                      },
                    };
                  }
                  async finalChatCompletion() {
                    return {
                      choices: [
                        {
                          message: {
                            role: 'assistant',
                            tool_calls: [
                              {
                                id: 'call_abc',
                                type: 'function',
                                function: {
                                  name: 'getWeather',
                                  arguments: '{"city":"Tokyo"}',
                                },
                              },
                            ],
                          },
                          finish_reason: 'tool_calls',
                        },
                      ],
                    };
                  }
                })()
            ),
          },
        },
      },
    };
    const chunks: any[] = [];
    const runner = openAIModelRunner(
      'gpt-4o',
      openaiClient as unknown as OpenAI
    );
    await runner(
      { messages: [] },
      {
        streamingRequested: true,
        sendChunk: (chunk) => chunks.push(chunk),
      }
    );

    const toolRequestChunks = chunks.filter((c) =>
      c.content.some((p: any) => p.toolRequest)
    );
    // The first (nameless) delta is skipped, so only one tool-request chunk is
    // emitted once the name arrives.
    expect(toolRequestChunks.length).toBe(1);
    const part = toolRequestChunks[0].content[0];
    expect(part.toolRequest.name).toBe('getWeather');
    expect(part.toolRequest.ref).toBe('call_abc');
    expect(part.toolRequest.partial).toBe(true);
    expect(part.toolRequest.input).toStrictEqual({ city: 'Tokyo' });
  });

  it('should run with requestBuilder', async () => {
    const openaiClient = {
      chat: {
        completions: {
          create: vi.fn(async () => ({
            choices: [{ message: { content: 'response' } }],
          })),
        },
      },
    };
    const requestBuilder: ModelRequestBuilder = (req, params) => {
      (params as any).foo = 'bar';
    };
    const runner = openAIModelRunner(
      'gpt-4o',
      openaiClient as unknown as OpenAI,
      requestBuilder
    );
    await runner({ messages: [], config: { temperature: 0.1 } });
    expect(openaiClient.chat.completions.create).toHaveBeenCalledWith(
      {
        model: 'gpt-4o',
        foo: 'bar',
        temperature: 0.1,
      },
      { signal: undefined }
    );
  });

  describe('request scoping with fake server', () => {
    let server: FakeOpenAIServer;
    const savedBaseUrl = process.env.OPENAI_BASE_URL;

    beforeEach(async () => {
      delete process.env.OPENAI_BASE_URL;
      server = new FakeOpenAIServer('scoped-key');
      await server.start();
    });

    afterEach(() => {
      server.stop();
      if (savedBaseUrl === undefined) delete process.env.OPENAI_BASE_URL;
      else process.env.OPENAI_BASE_URL = savedBaseUrl;
    });

    it('should use request scoped client when apiKey is provided', async () => {
      server.setNextResponse({
        body: {
          choices: [
            {
              message: { role: 'assistant', content: 'scoped response' },
              finish_reason: 'stop',
            },
          ],
        },
      });

      const defaultClient = new OpenAI({ apiKey: 'default-key' });
      const runner = openAIModelRunner('gpt-4o', defaultClient, undefined, {
        name: 'openai',
        baseURL: server.baseUrl,
      });

      const result = await runner({
        messages: [{ role: 'user', content: [{ text: 'hi' }] }],
        config: { apiKey: 'scoped-key' },
      });

      expect(result.message?.content[0].text).toBe('scoped response');
      // Verify server received correct key
      expect(server.requests.length).toBe(1);
      expect(server.requests[0].headers['authorization']).toBe(
        'Bearer scoped-key'
      );
    });

    it('should handle streaming response with scoped client', async () => {
      server.setNextResponse({
        stream: true,
        chunks: [
          {
            id: '1',
            choices: [
              {
                index: 0,
                delta: { role: 'assistant', content: 'chunk1' },
                finish_reason: null,
              },
            ],
          },
          {
            id: '2',
            choices: [
              { index: 0, delta: { content: 'chunk2' }, finish_reason: null },
            ],
          },
          {
            id: '3',
            choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          },
        ],
      });

      const defaultClient = new OpenAI({ apiKey: 'default-key' });
      const runner = openAIModelRunner('gpt-4o', defaultClient, undefined, {
        name: 'openai',
        baseURL: server.baseUrl,
      });

      let streamedContent = '';
      const result = await runner(
        {
          messages: [{ role: 'user', content: [{ text: 'hi' }] }],
          config: { apiKey: 'scoped-key' },
        },
        {
          streamingRequested: true,
          sendChunk: (chunk) => {
            if (chunk.content.length > 0) {
              streamedContent += chunk.content[0].text;
            }
          },
        }
      );

      expect(streamedContent).toBe('chunk1chunk2');
      expect(result.message?.content[0].text).toBe('chunk1chunk2');
    });

    it('should fail when invalid apiKey is provided in request', async () => {
      const defaultClient = new OpenAI({ apiKey: 'default-key' });
      const runner = openAIModelRunner('gpt-4o', defaultClient, undefined, {
        name: 'openai',
        baseURL: server.baseUrl,
      });

      await expect(
        runner({
          messages: [{ role: 'user', content: [{ text: 'hi' }] }],
          config: { apiKey: 'wrong-key' },
        })
      ).rejects.toThrow(
        expect.objectContaining({
          status: 'UNAUTHENTICATED',
          message: expect.stringContaining('Incorrect API key provided'),
        })
      );
    });

    it('should fail when invalid apiKey is provided in plugin options', async () => {
      const defaultClient = new OpenAI({ apiKey: 'default-key' });
      const runner = openAIModelRunner('gpt-4o', defaultClient, undefined, {
        name: 'openai',
        baseURL: server.baseUrl,
      });

      await expect(
        runner({
          messages: [{ role: 'user', content: [{ text: 'hi' }] }],
        })
      ).rejects.toThrow(
        expect.objectContaining({
          status: 'UNAUTHENTICATED',
          message: expect.stringContaining('Incorrect API key provided'),
        })
      );
    });
  });

  describe('error handling', () => {
    const testCases = [
      {
        name: '429',
        error: new APIError(
          429,
          { error: { message: 'Rate limit exceeded' } },
          '',
          {}
        ),
        expectedStatus: 'RESOURCE_EXHAUSTED',
      },
      {
        name: '401',
        error: new APIError(
          401,
          { error: { message: 'Incorrect API key provided' } },
          '',
          {}
        ),
        expectedStatus: 'UNAUTHENTICATED',
      },
      {
        name: '403',
        error: new APIError(
          403,
          { error: { message: 'Project does not have access' } },
          '',
          {}
        ),
        expectedStatus: 'PERMISSION_DENIED',
      },
      {
        name: '400',
        error: new APIError(
          400,
          { error: { message: 'Invalid request' } },
          '',
          {}
        ),
        expectedStatus: 'INVALID_ARGUMENT',
      },
      {
        name: '422',
        error: new APIError(
          422,
          { detail: [{ type: 'extra_forbidden', loc: ['body', 'foo'] }] },
          '',
          {}
        ),
        expectedStatus: 'INVALID_ARGUMENT',
      },
      {
        name: '500',
        error: new APIError(
          500,
          { error: { message: 'Internal server error' } },
          '',
          {}
        ),
        expectedStatus: 'INTERNAL',
      },
      {
        name: '503',
        error: new APIError(
          503,
          { error: { message: 'Service unavailable' } },
          '',
          {}
        ),
        expectedStatus: 'UNAVAILABLE',
      },
      {
        name: 'client timeout',
        error: new APIConnectionTimeoutError(),
        expectedStatus: 'DEADLINE_EXCEEDED',
      },
      {
        name: 'caller abort',
        error: new APIUserAbortError(),
        expectedStatus: 'CANCELLED',
      },
    ];

    for (const tc of testCases) {
      it(`should convert ${tc.name} error to GenkitError`, async () => {
        const openaiClient = {
          chat: {
            completions: {
              create: vi.fn(async () => {
                throw tc.error;
              }),
            },
          },
        };
        const runner = openAIModelRunner(
          'gpt-4o',
          openaiClient as unknown as OpenAI
        );
        await expect(runner({ messages: [] })).rejects.toThrow(
          expect.objectContaining({
            status: tc.expectedStatus,
          })
        );
      });
    }

    it('should re-throw non-APIError', async () => {
      const error = new Error('Some other error');
      const openaiClient = {
        chat: {
          completions: {
            create: vi.fn(async () => {
              throw error;
            }),
          },
        },
      };
      const runner = openAIModelRunner(
        'gpt-4o',
        openaiClient as unknown as OpenAI
      );
      await expect(runner({ messages: [] })).rejects.toThrow(
        'Some other error'
      );
    });
  });
});

describe('finish reasons', () => {
  it('maps model_length to length', () => {
    const choice = {
      index: 0,
      message: { role: 'assistant', content: 'cut off' },
      finish_reason: 'model_length',
    } as unknown as ChatCompletion.Choice;
    expect(fromOpenAIChoice(choice).finishReason).toBe('length');
  });

  it('maps model_length to length when streaming', () => {
    const choice = {
      index: 0,
      delta: { content: 'cut off' },
      finish_reason: 'model_length',
    } as unknown as ChatCompletionChunk.Choice;
    expect(fromOpenAIChunkChoice(choice).finishReason).toBe('length');
  });

  it('maps error to other', () => {
    const choice = {
      index: 0,
      message: { role: 'assistant', content: '' },
      finish_reason: 'error',
    } as unknown as ChatCompletion.Choice;
    expect(fromOpenAIChoice(choice).finishReason).toBe('other');
  });
});

describe('content chunk arrays', () => {
  // Mistral sends `content` as an array of `ContentChunk`s.
  const chunks = [
    {
      type: 'thinking',
      thinking: [
        { type: 'text', text: 'Two plus ' },
        { type: 'text', text: 'two.' },
      ],
    },
    { type: 'image_url', image_url: 'https://example.com/cat.png' },
    { type: 'text', text: '{"answer":' },
    { type: 'reference', reference_ids: [1] },
    { type: 'text', text: '4}' },
  ];

  it('fromOpenAIChoice keeps text and thinking chunks and drops others', () => {
    const choice = {
      index: 0,
      message: { role: 'assistant', content: chunks },
      finish_reason: 'stop',
    } as unknown as ChatCompletion.Choice;

    expect(fromOpenAIChoice(choice).message?.content).toEqual([
      { reasoning: 'Two plus two.' },
      { text: '{"answer":4}' },
    ]);
  });

  it('fromOpenAIChoice parses joined text chunks in JSON mode', () => {
    const choice = {
      index: 0,
      message: { role: 'assistant', content: chunks },
      finish_reason: 'stop',
    } as unknown as ChatCompletion.Choice;

    expect(fromOpenAIChoice(choice, true).message?.content).toEqual([
      { reasoning: 'Two plus two.' },
      { data: { answer: 4 } },
    ]);
  });

  it('fromOpenAIChunkChoice keeps text and thinking chunks and drops others', () => {
    const choice = {
      index: 0,
      delta: { content: chunks },
      finish_reason: null,
    } as unknown as ChatCompletionChunk.Choice;

    expect(fromOpenAIChunkChoice(choice, true).message?.content).toEqual([
      { reasoning: 'Two plus two.' },
      { text: '{"answer":4}' },
    ]);
  });
});

describe('openAIModelRunner runner options', () => {
  let server: FakeOpenAIServer;
  let client: OpenAI;

  beforeEach(async () => {
    server = new FakeOpenAIServer();
    await server.start();
    client = new OpenAI({ apiKey: 'key', baseURL: server.baseUrl });
  });

  afterEach(() => {
    server.stop();
  });

  const request: GenerateRequest = {
    messages: [{ role: 'user', content: [{ text: 'hi' }] }],
  };
  const stream = (runner: ReturnType<typeof openAIModelRunner>) =>
    runner(request, { streamingRequested: true, sendChunk: () => {} });

  function queueTextStream() {
    server.setNextResponse({
      stream: true,
      chunks: [
        {
          id: '1',
          choices: [
            {
              index: 0,
              delta: { role: 'assistant', content: 'ok' },
              finish_reason: 'stop',
            },
          ],
        },
      ],
    });
  }

  function queueChunkArrayStream() {
    server.setNextResponse({
      stream: true,
      chunks: [
        {
          id: '1',
          choices: [
            {
              index: 0,
              delta: {
                role: 'assistant',
                content: [
                  {
                    type: 'thinking',
                    thinking: [{ type: 'text', text: 'hm' }],
                  },
                ],
              },
              finish_reason: null,
            },
          ],
        },
        {
          id: '1',
          choices: [
            { index: 0, delta: { content: 'ok' }, finish_reason: 'stop' },
          ],
        },
      ],
    });
  }

  it('sends stream_options with include_usage by default', async () => {
    queueTextStream();
    await stream(openAIModelRunner('gpt-4o', client));
    expect(server.requests[0].body.stream_options).toEqual({
      include_usage: true,
    });
  });

  it('sends a custom streamOptions value', async () => {
    queueTextStream();
    await stream(
      openAIModelRunner('gpt-4o', client, undefined, undefined, {
        streamOptions: { include_usage: false },
      })
    );
    expect(server.requests[0].body.stream_options).toEqual({
      include_usage: false,
    });
  });

  it('omits stream_options when streamOptions is false', async () => {
    queueTextStream();
    await stream(
      openAIModelRunner('gpt-4o', client, undefined, undefined, {
        streamOptions: false,
      })
    );
    expect(server.requests[0].body).not.toHaveProperty('stream_options');
  });

  it('leaves the final completion to the SDK by default', async () => {
    queueChunkArrayStream();
    const result = await stream(openAIModelRunner('gpt-4o', client));
    // Without `contentChunks` the final message is whatever the SDK built,
    // so the thinking chunk is not restored as reasoning.
    expect(result.message?.content).not.toContainEqual({ reasoning: 'hm' });
  });

  it('restores streamed content chunks when contentChunks is set', async () => {
    queueChunkArrayStream();
    const result = await stream(
      openAIModelRunner('gpt-4o', client, undefined, undefined, {
        contentChunks: true,
      })
    );
    expect(result.message?.content).toEqual([
      { reasoning: 'hm' },
      { text: 'ok' },
    ]);
  });
});

describe('defineCompatOpenAIEmbedder', () => {
  function fakeEmbeddingsClient() {
    const create = vi.fn(async (_body: unknown) => ({
      data: [{ embedding: [0.1, 0.2] }],
    }));
    return {
      create,
      client: { embeddings: { create } } as unknown as OpenAI,
    };
  }
  const input = [{ content: [{ text: 'hello' }] }];

  it('passes options through without a requestBuilder', async () => {
    const { create, client } = fakeEmbeddingsClient();
    const embedder = defineCompatOpenAIEmbedder({ name: 'test/e', client });

    await embedder({
      input,
      options: { encodingFormat: 'float', dimensions: 8 },
    });

    expect(create).toHaveBeenCalledWith({
      model: 'test/e',
      input: ['hello'],
      encoding_format: 'float',
      dimensions: 8,
    });
  });

  it('lets the requestBuilder replace the passthrough', async () => {
    const { create, client } = fakeEmbeddingsClient();
    const embedder = defineCompatOpenAIEmbedder({
      name: 'test/e',
      client,
      requestBuilder: (req, params) => {
        (params as unknown as Record<string, unknown>).output_dimension =
          req.options.dimensions;
      },
    });

    const result = await embedder({
      input,
      options: { encodingFormat: 'float', dimensions: 8 },
    });

    expect(create).toHaveBeenCalledWith({
      model: 'test/e',
      input: ['hello'],
      encoding_format: 'float',
      output_dimension: 8,
    });
    expect(result.embeddings).toEqual([{ embedding: [0.1, 0.2] }]);
  });
});

describe('toOpenAIRequestBody token cap', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  const messages: MessageData[] = [{ role: 'user', content: [{ text: 'hi' }] }];
  const body = (
    config: Record<string, unknown>,
    tokenCapField?: 'max_tokens' | 'max_completion_tokens',
    requestBuilder?: ModelRequestBuilder
  ) =>
    toOpenAIRequestBody(
      'gpt-4o',
      { messages, config } as GenerateRequest,
      requestBuilder,
      tokenCapField ? { tokenCapField } : undefined
    ) as unknown as Record<string, unknown>;

  it('sends no token cap and keeps raw keys without tokenCapField', () => {
    const actual = body({ maxOutputTokens: 64, max_tokens: 32 });
    expect(actual.max_tokens).toBe(32);
    expect(actual).not.toHaveProperty('max_completion_tokens');
    expect(actual).not.toHaveProperty('maxOutputTokens');
  });

  it('sends no token cap with a requestBuilder and no tokenCapField', () => {
    const actual = body({ maxOutputTokens: 64 }, undefined, () => {});
    expect(actual).not.toHaveProperty('max_tokens');
    expect(actual).not.toHaveProperty('max_completion_tokens');
  });

  it('sends maxOutputTokens as the configured tokenCapField', () => {
    const actual = body({ maxOutputTokens: 64 }, 'max_completion_tokens');
    expect(actual.max_completion_tokens).toBe(64);
    expect(actual).not.toHaveProperty('max_tokens');
  });

  it.each(['max_tokens', 'max_completion_tokens'])(
    'keeps a raw %s when maxOutputTokens is unset',
    (key) => {
      expect(body({ [key]: 32 }, 'max_completion_tokens')[key]).toBe(32);
    }
  );

  it('lets maxOutputTokens win over raw token cap keys', () => {
    const actual = body(
      { maxOutputTokens: 64, max_tokens: 32, max_completion_tokens: 16 },
      'max_completion_tokens'
    );
    expect(actual.max_completion_tokens).toBe(64);
    expect(actual).not.toHaveProperty('max_tokens');
  });

  it('sends only the token cap key a requestBuilder sets', () => {
    const actual = body(
      { maxOutputTokens: 64 },
      'max_tokens',
      (req, params) => {
        params.max_completion_tokens = req.config.maxOutputTokens;
      }
    );
    expect(actual.max_completion_tokens).toBe(64);
    expect(actual).not.toHaveProperty('max_tokens');
  });

  it('sends no token cap when the requestBuilder clears max_tokens', () => {
    const actual = body(
      { maxOutputTokens: 64 },
      'max_tokens',
      (_req, params) => {
        params.max_tokens = undefined;
      }
    );
    expect(actual.max_tokens).toBeUndefined();
    expect(actual).not.toHaveProperty('max_completion_tokens');
  });

  it('sends maxOutputTokens when the requestBuilder sets no token cap', () => {
    const actual = body({ maxOutputTokens: 64 }, 'max_tokens', () => {});
    expect(actual.max_tokens).toBe(64);
    expect(actual).not.toHaveProperty('max_completion_tokens');
  });

  it('warns when maxOutputTokens is dropped without tokenCapField', () => {
    const warn = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    body({ maxOutputTokens: 64 });
    body({ maxOutputTokens: 64 }, undefined, () => {});
    expect(warn).toHaveBeenCalledTimes(2);
    expect(warn.mock.calls[0][0]).toContain('tokenCapField');
  });

  it.each([
    ['tokenCapField is set', { maxOutputTokens: 64 }, 'max_tokens'],
    ['a raw max_tokens is sent', { maxOutputTokens: 64, max_tokens: 32 }],
    ['maxOutputTokens is unset', {}],
  ] as const)('does not warn when %s', (_label, config, tokenCapField?) => {
    const warn = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    body(config, tokenCapField);
    expect(warn).not.toHaveBeenCalled();
  });

  it('does not warn when a requestBuilder sets the token cap', () => {
    const warn = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    body({ maxOutputTokens: 64 }, undefined, (req, params) => {
      params.max_tokens = req.config.maxOutputTokens;
    });
    expect(warn).not.toHaveBeenCalled();
  });

  it('declares maxOutputTokens as a number in the chat config schema', () => {
    expect(
      ChatCompletionCommonConfigSchema.safeParse({ maxOutputTokens: 64 })
        .success
    ).toBe(true);
    expect(
      ChatCompletionCommonConfigSchema.safeParse({ maxOutputTokens: '64' })
        .success
    ).toBe(false);
  });
});

describe('toOpenAIRequestBody tool_choice', () => {
  const tool = {
    name: 'getWeather',
    description: 'Gets the weather',
    inputSchema: { type: 'object', properties: {} },
  };
  const request = (extra: Partial<GenerateRequest>): GenerateRequest => ({
    messages: [{ role: 'user', content: [{ text: 'weather?' }] }],
    ...extra,
  });

  it.each(['auto', 'required', 'none'] as const)(
    'sends toolChoice %s as tool_choice with tools',
    (toolChoice) => {
      const actual = toOpenAIRequestBody(
        'gpt-4o',
        request({ tools: [tool], toolChoice })
      );
      expect(actual.tool_choice).toBe(toolChoice);
    }
  );

  it('sends no tool_choice without tools', () => {
    const actual = toOpenAIRequestBody(
      'gpt-4o',
      request({ toolChoice: 'required' })
    );
    expect(actual).not.toHaveProperty('tool_choice');
  });

  it('counts tools from config as tools', () => {
    const actual = toOpenAIRequestBody(
      'gpt-4o',
      request({
        toolChoice: 'auto',
        config: { tools: [{ type: 'function', function: { name: 'x' } }] },
      })
    );
    expect(actual.tool_choice).toBe('auto');
  });

  it('lets toolChoice win over a raw tool_choice after a tool response', () => {
    const actual = toOpenAIRequestBody(
      'gpt-4o',
      request({
        tools: [tool],
        toolChoice: 'required',
        config: { tool_choice: 'none' },
        messages: [
          { role: 'user', content: [{ text: 'weather?' }] },
          {
            role: 'model',
            content: [
              { toolRequest: { name: 'getWeather', ref: 'c1', input: {} } },
            ],
          },
          {
            role: 'tool',
            content: [
              {
                toolResponse: { name: 'getWeather', ref: 'c1', output: 'sun' },
              },
            ],
          },
        ],
      })
    );
    expect(actual.tool_choice).toBe('auto');
  });

  it('keeps a raw tool_choice when toolChoice is unset', () => {
    const actual = toOpenAIRequestBody(
      'gpt-4o',
      request({ tools: [tool], config: { tool_choice: 'none' } })
    );
    expect(actual.tool_choice).toBe('none');
  });

  it('sets tool_choice before the requestBuilder runs', () => {
    const seen: unknown[] = [];
    toOpenAIRequestBody(
      'gpt-4o',
      request({ tools: [tool], toolChoice: 'auto' }),
      (_req, params) => {
        seen.push(params.tool_choice);
      }
    );
    expect(seen).toEqual(['auto']);
  });

  it('sends no tool_choice when toolChoice is unset', () => {
    const actual = toOpenAIRequestBody('gpt-4o', request({ tools: [tool] }));
    expect(actual).not.toHaveProperty('tool_choice');
  });
});

describe('refusals', () => {
  it('fromOpenAIChoice maps a refusal to blocked with no text part', () => {
    const choice = {
      index: 0,
      finish_reason: 'stop',
      logprobs: null,
      message: { role: 'assistant', content: null, refusal: 'I cannot.' },
    } as ChatCompletion.Choice;
    expect(fromOpenAIChoice(choice, true)).toEqual({
      finishReason: 'blocked',
      finishMessage: 'I cannot.',
      message: { role: 'model', content: [] },
    });
  });

  it('fromOpenAIChoice ignores a null refusal', () => {
    const choice = {
      index: 0,
      finish_reason: 'stop',
      logprobs: null,
      message: { role: 'assistant', content: 'hello', refusal: null },
    } as ChatCompletion.Choice;
    expect(fromOpenAIChoice(choice)).toEqual({
      finishReason: 'stop',
      message: { role: 'model', content: [{ text: 'hello' }] },
    });
  });

  describe('with fake server', () => {
    let server: FakeOpenAIServer;
    let client: OpenAI;

    beforeEach(async () => {
      server = new FakeOpenAIServer();
      await server.start();
      client = new OpenAI({ apiKey: 'key', baseURL: server.baseUrl });
    });

    afterEach(() => {
      server.stop();
    });

    const request: GenerateRequest = {
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
    };

    it('maps a non-streaming refusal to blocked', async () => {
      server.setNextResponse({
        body: {
          id: 'chatcmpl-1',
          object: 'chat.completion',
          choices: [
            {
              index: 0,
              message: { role: 'assistant', content: null, refusal: 'No.' },
              finish_reason: 'stop',
            },
          ],
        },
      });
      const result = await openAIModelRunner('gpt-4o', client)(request);
      expect(result.finishReason).toBe('blocked');
      expect(result.finishMessage).toBe('No.');
      expect(result.message?.content).toEqual([]);
    });

    it('maps a streamed refusal to blocked and streams no refusal text', async () => {
      server.setNextResponse({
        stream: true,
        chunks: [
          {
            id: '1',
            object: 'chat.completion.chunk',
            choices: [
              {
                index: 0,
                delta: { role: 'assistant', content: null, refusal: 'No' },
                finish_reason: null,
              },
            ],
          },
          {
            id: '1',
            object: 'chat.completion.chunk',
            choices: [
              { index: 0, delta: { refusal: '.' }, finish_reason: 'stop' },
            ],
          },
        ],
      });
      const chunks: GenerateResponseChunkData[] = [];
      const result = await openAIModelRunner('gpt-4o', client)(request, {
        streamingRequested: true,
        sendChunk: (c) => chunks.push(c),
      });
      expect(chunks.flatMap((c) => c.content)).toEqual([]);
      expect(result.finishReason).toBe('blocked');
      expect(result.finishMessage).toBe('No.');
      expect(result.message?.content).toEqual([]);
    });
  });
});
