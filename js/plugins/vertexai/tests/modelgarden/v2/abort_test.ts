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

import * as assert from 'assert';
import { GenerateRequest, ModelAction } from 'genkit/model';
import { GoogleAuth } from 'google-auth-library';
import { createRequire } from 'node:module';
import { after, before, describe, it, mock } from 'node:test';
import * as anthropic from '../../../src/modelgarden/v2/anthropic.js';
import * as llama from '../../../src/modelgarden/v2/llama.js';
import * as mistral from '../../../src/modelgarden/v2/mistral.js';

const FIRST_EVENTS = {
  anthropic: [
    {
      type: 'message_start',
      message: {
        id: 'msg',
        type: 'message',
        role: 'assistant',
        model: 'claude',
        content: [],
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 1, output_tokens: 0 },
      },
    },
    {
      type: 'content_block_start',
      index: 0,
      content_block: { type: 'text', text: '' },
    },
    {
      type: 'content_block_delta',
      index: 0,
      delta: { type: 'text_delta', text: 'Hel' },
    },
  ],
  chat: [
    {
      id: 'chunk',
      object: 'chat.completion.chunk',
      created: 0,
      model: 'model',
      choices: [
        {
          index: 0,
          delta: { role: 'assistant', content: 'Hel' },
          finish_reason: null,
        },
      ],
    },
  ],
};

let markFetched = () => {};

const fakeAuthClient = {
  getAccessToken: async () => 'token',
} as unknown as GoogleAuth;

function whenAborted(signal: AbortSignal): Promise<never> {
  return new Promise((_, reject) => {
    signal.throwIfAborted();
    signal.addEventListener('abort', () => reject(signal.reason));
  });
}

function hangingStream(events: object[], signal: AbortSignal): Response {
  const body = new ReadableStream({
    start(controller) {
      const encoder = new TextEncoder();
      for (const event of events) {
        const name = 'type' in event ? `event: ${event.type}\n` : '';
        const data = `data: ${JSON.stringify(event)}\n\n`;
        controller.enqueue(encoder.encode(name + data));
      }
      signal.addEventListener('abort', () => controller.error(signal.reason));
    },
  });
  return new Response(body, {
    headers: { 'content-type': 'text/event-stream' },
  });
}

async function fakeFetch(
  input: RequestInfo | URL,
  init?: RequestInit
): Promise<Response> {
  const request = new Request(input, init);
  const { stream } = await request.clone().json();
  markFetched();
  request.signal.throwIfAborted();
  if (!stream) return whenAborted(request.signal);
  const wire = request.url.includes('/publishers/anthropic/')
    ? 'anthropic'
    : 'chat';
  return hangingStream(FIRST_EVENTS[wire], request.signal);
}

function installFakeVertex() {
  const authClient = {
    getRequestHeaders: async () => new Headers({ authorization: 'Bearer t' }),
  };
  for (const sdk of ['@anthropic-ai/vertex-sdk', '@mistralai/mistralai-gcp']) {
    const auth = createRequire(import.meta.resolve(sdk))('google-auth-library');
    mock.method(auth.GoogleAuth.prototype, 'getClient', async () => authClient);
  }
  mock.method(globalThis, 'fetch', fakeFetch);
}

const request: GenerateRequest = {
  messages: [{ role: 'user', content: [{ text: 'Hi' }] }],
};

const clientOptions = {
  location: 'us-east5',
  projectId: 'project',
  authClient: fakeAuthClient,
};

const runners: Record<string, () => ModelAction> = {
  anthropic: () => anthropic.defineModel('claude-sonnet-4-6', clientOptions),
  mistral: () => mistral.defineModel('mistral-medium-3', clientOptions),
  llama: () =>
    llama.defineModel('meta/llama-3.3-70b-instruct-maas', clientOptions),
};

describe('Model Garden v2 abortSignal', () => {
  before(installFakeVertex);
  after(() => mock.restoreAll());

  for (const [family, define] of Object.entries(runners)) {
    describe(family, () => {
      it('rejects when aborted before the request', async () => {
        const controller = new AbortController();
        controller.abort();
        await assert.rejects(
          define().run(request, { abortSignal: controller.signal }),
          /abort/i
        );
      });

      it('rejects when aborted while waiting for a response', async () => {
        const controller = new AbortController();
        const requested = new Promise<void>((resolve) => {
          markFetched = resolve;
        });
        const result = define().run(request, {
          abortSignal: controller.signal,
        });
        await requested;
        controller.abort();
        await assert.rejects(result, /abort/i);
      });

      it('stops streaming when aborted mid stream', async () => {
        const controller = new AbortController();
        const chunks: unknown[] = [];
        const result = define().run(request, {
          abortSignal: controller.signal,
          onChunk: (chunk) => {
            chunks.push(chunk);
            controller.abort();
          },
        });
        await assert.rejects(result, /abort/i);
        assert.strictEqual(chunks.length, 1);
      });
    });
  }
});
