/**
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
import * as assert from 'assert';
import { genkit, z, type Genkit } from 'genkit';
import { beforeEach, describe, it } from 'node:test';
import { ollama } from '../src/index.js';
import type {
  OllamaPluginParams,
  RequestHeaderFunction,
} from '../src/types.js';

const MOCK_TOOL_CALL_RESPONSE = {
  model: 'llama3.2',
  created_at: '2024-07-22T20:33:28.123648Z',
  message: {
    role: 'assistant',
    content: '',
    tool_calls: [
      {
        function: {
          name: 'get_current_weather',
          arguments: {
            format: 'celsius',
            location: 'Paris, FR',
          },
        },
      },
    ],
  },
  done_reason: 'stop',
  done: true,
};

const MOCK_END_RESPONSE = {
  model: 'llama3.2',
  created_at: '2024-07-22T20:33:28.123648Z',
  message: {
    role: 'assistant',
    content: 'The weather is sunny',
  },
  done_reason: 'stop',
  done: true,
};

const MAGIC_WORD = 'sunnnnnnny';

// Mock fetch to simulate API responses
global.fetch = async (input: RequestInfo | URL, options?: RequestInit) => {
  const url = typeof input === 'string' ? input : input.toString();
  if (url.includes('/api/chat')) {
    if (options?.body && JSON.stringify(options.body).includes(MAGIC_WORD)) {
      return new Response(JSON.stringify(MOCK_END_RESPONSE));
    }
    return new Response(JSON.stringify(MOCK_TOOL_CALL_RESPONSE));
  }
  throw new Error('Unknown API endpoint');
};

describe('ollama models', () => {
  const options: OllamaPluginParams = {
    models: [{ name: 'test-model', supports: { tools: true } }],
    serverAddress: 'http://localhost:3000',
  };

  let ai: Genkit;
  beforeEach(() => {
    ai = genkit({
      plugins: [ollama(options)],
    });
  });

  it('should successfully return tool call response', async () => {
    const get_current_weather = ai.defineTool(
      {
        name: 'get_current_weather',
        description: 'gets weather',
        inputSchema: z.object({ format: z.string(), location: z.string() }),
      },
      async () => {
        return MAGIC_WORD;
      }
    );

    const result = await ai.generate({
      model: 'ollama/test-model',
      prompt: 'Hello',
      tools: [get_current_weather],
    });
    assert.ok(result.text === 'The weather is sunny');
  });

  it('should successfully return tool call response when streaming', async () => {
    const get_current_weather = ai.defineTool(
      {
        name: 'get_current_weather',
        description: 'gets weather',
        inputSchema: z.object({ format: z.string(), location: z.string() }),
      },
      async () => {
        return MAGIC_WORD;
      }
    );

    const { response, stream } = ai.generateStream({
      model: 'ollama/test-model',
      prompt: 'Hello',
      tools: [get_current_weather],
    });

    const chunks: string[] = [];
    for await (const chunk of stream) {
      if (chunk.text) {
        chunks.push(chunk.text);
      }
    }

    const result = await response;
    assert.strictEqual(result.text, 'The weather is sunny');
    assert.ok(chunks.join('').includes('The weather is sunny'));
  });

  it('should gracefully ignore final metadata-only chunk when streaming', async () => {
    const originalFetch = global.fetch;
    global.fetch = async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.includes('/api/chat')) {
        const ndjson =
          JSON.stringify({
            model: 'llama3.2',
            message: { role: 'assistant', content: 'Hello ' },
            done: false,
          }) +
          '\n' +
          JSON.stringify({
            model: 'llama3.2',
            message: { role: 'assistant', content: 'world' },
            done: false,
          }) +
          '\n' +
          JSON.stringify({
            model: 'llama3.2',
            done: true,
            done_reason: 'stop',
            total_duration: 123456,
          }) +
          '\n';
        return new Response(ndjson);
      }
      throw new Error('Unknown API endpoint');
    };

    try {
      const { response, stream } = ai.generateStream({
        model: 'ollama/test-model',
        prompt: 'Hi',
      });

      const chunks: string[] = [];
      for await (const chunk of stream) {
        if (chunk.text) {
          chunks.push(chunk.text);
        }
      }

      const result = await response;
      assert.strictEqual(result.text, 'Hello world');
      assert.strictEqual(chunks.join(''), 'Hello world');
    } finally {
      global.fetch = originalFetch;
    }
  });

  it('should buffer partial NDJSON lines split across stream chunks', async () => {
    const originalFetch = global.fetch;
    global.fetch = async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.includes('/api/chat')) {
        const line1 = JSON.stringify({
          model: 'llama3.2',
          message: { role: 'assistant', content: 'Hello ' },
          done: false,
        });
        const line2 = JSON.stringify({
          model: 'llama3.2',
          message: { role: 'assistant', content: 'from split chunks' },
          done: false,
        });
        const line3 = JSON.stringify({
          model: 'llama3.2',
          done: true,
          done_reason: 'stop',
        });
        const fullPayload = `${line1}\n${line2}\n${line3}\n`;
        const splitAt1 = Math.floor(line1.length / 2);
        const splitAt2 = line1.length + 1 + Math.floor(line2.length / 2);
        const encoder = new TextEncoder();

        const body = new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode(fullPayload.slice(0, splitAt1)));
            controller.enqueue(
              encoder.encode(fullPayload.slice(splitAt1, splitAt2))
            );
            controller.enqueue(encoder.encode(fullPayload.slice(splitAt2)));
            controller.close();
          },
        });
        return new Response(body);
      }
      throw new Error('Unknown API endpoint');
    };

    try {
      const { response, stream } = ai.generateStream({
        model: 'ollama/test-model',
        prompt: 'Hi',
      });

      const chunks: string[] = [];
      for await (const chunk of stream) {
        if (chunk.text) {
          chunks.push(chunk.text);
        }
      }

      const result = await response;
      assert.strictEqual(result.text, 'Hello from split chunks');
      assert.strictEqual(chunks.join(''), 'Hello from split chunks');
    } finally {
      global.fetch = originalFetch;
    }
  });

  it('should preserve text alongside tool_calls in the same message', async () => {
    const originalFetch = global.fetch;
    const capturedRequests: any[] = [];
    global.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.includes('/api/chat')) {
        const body = init?.body ? JSON.parse(init.body as string) : undefined;
        capturedRequests.push(body);
        if (init?.body && JSON.stringify(init.body).includes(MAGIC_WORD)) {
          return new Response(JSON.stringify(MOCK_END_RESPONSE));
        }
        return new Response(
          JSON.stringify({
            ...MOCK_TOOL_CALL_RESPONSE,
            message: {
              ...MOCK_TOOL_CALL_RESPONSE.message,
              content: 'Checking the weather...',
            },
          })
        );
      }
      throw new Error('Unknown API endpoint');
    };

    try {
      const get_current_weather = ai.defineTool(
        {
          name: 'get_current_weather',
          description: 'gets weather',
          inputSchema: z.object({ format: z.string(), location: z.string() }),
        },
        async () => {
          return MAGIC_WORD;
        }
      );

      const result = await ai.generate({
        model: 'ollama/test-model',
        prompt: 'Hello',
        tools: [get_current_weather],
      });

      assert.strictEqual(result.text, 'The weather is sunny');
      assert.strictEqual(capturedRequests.length, 2);

      const assistantToolMsg = capturedRequests[1].messages.find(
        (m: any) => m.role === 'assistant' && m.tool_calls?.length > 0
      );
      assert.ok(assistantToolMsg);
      assert.strictEqual(assistantToolMsg.content, 'Checking the weather...');
    } finally {
      global.fetch = originalFetch;
    }
  });

  it('sends multipart tool responses as text and an image message', async () => {
    const bodies: any[] = [];
    const originalFetch = global.fetch;
    global.fetch = async (_input: RequestInfo | URL, init?: RequestInit) => {
      bodies.push(JSON.parse(init!.body as string));
      return new Response(
        JSON.stringify(
          bodies.length === 1 ? MOCK_TOOL_CALL_RESPONSE : MOCK_END_RESPONSE
        )
      );
    };
    try {
      const get_current_weather = ai.defineTool(
        {
          name: 'get_current_weather',
          description: 'gets weather',
          inputSchema: z.object({ format: z.string(), location: z.string() }),
          multipart: true,
        },
        async () => ({
          output: 'sunny',
          content: [
            { text: 'map attached' },
            {
              media: {
                url: 'data:image/png;base64,AAA',
                contentType: 'image/png',
              },
            },
            { media: { url: 'data:application/pdf;base64,JVBERi0=' } },
          ],
        })
      );
      await ai.generate({
        model: 'ollama/test-model',
        prompt: 'Hello',
        tools: [get_current_weather],
      });
    } finally {
      global.fetch = originalFetch;
    }
    assert.deepStrictEqual(bodies[1].messages.slice(-2), [
      {
        role: 'tool',
        content:
          'sunny\n\nmap attached\n\n[application/pdf content omitted: not supported by the model]',
        tool_name: 'get_current_weather',
      },
      {
        role: 'user',
        content: 'Images returned by the tool calls above:',
        images: ['AAA'],
      },
    ]);
  });

  it('should report error for primitive tools', async () => {
    const get_current_weather = ai.defineTool(
      {
        name: 'get_current_weather',
        description: 'gets weather',
        inputSchema: z.object({ format: z.string(), location: z.string() }),
      },
      async () => {
        return MAGIC_WORD;
      }
    );
    const fooz = ai.defineTool(
      {
        name: 'fooz',
        description: 'gets fooz',
        inputSchema: z.string(),
      },
      async () => {
        return 1;
      }
    );

    const res = await ai.generate({
      model: 'ollama/test-model',
      prompt: 'Hello',
      tools: [get_current_weather, fooz],
    });
    assert.strictEqual(res.finishReason, 'failed');
    assert.ok(res.error);
  });
});

describe('ollama request headers', () => {
  it('passes the model request to the headers function', async () => {
    let seen: Parameters<RequestHeaderFunction>[0] | undefined;
    const ai = genkit({
      plugins: [
        ollama({
          models: [{ name: 'test-model' }],
          serverAddress: 'http://localhost:3000',
          requestHeaders: async (params) => {
            seen = params;
            return { Authorization: 'Bearer token' };
          },
        }),
      ],
    });

    await ai.generate({ model: 'ollama/test-model', prompt: MAGIC_WORD });

    assert.strictEqual(seen?.serverAddress, 'http://localhost:3000');
    assert.strictEqual(seen?.model?.name, 'test-model');
    assert.deepStrictEqual(seen?.modelRequest?.messages[0].content, [
      { text: MAGIC_WORD },
    ]);
  });
});
