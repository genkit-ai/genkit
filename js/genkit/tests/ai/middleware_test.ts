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
import { afterEach, beforeEach, describe, it } from 'node:test';
import { configureFormats } from '../../src/ai/formats/index.js';
import { generate } from '../../src/ai/generate.js';
import {
  TEST_ONLY,
  foldToolResponseContent,
  retry,
  simulateConstrainedGeneration,
} from '../../src/ai/middleware.js';
import {
  defineModel,
  type GenerateRequest,
  type MessageData,
} from '../../src/ai/model.js';
import { GenkitError, z } from '../../src/core/index.js';
import { initNodeFeatures } from '../../src/core/node.js';
import { Registry } from '../../src/core/registry.js';
import { defineProgrammableModel } from './helpers.js';

initNodeFeatures();

describe('retry', () => {
  const immediateTimeout = (callback: (...args: any[]) => void) => {
    callback();
    return 0 as unknown as NodeJS.Timeout;
  };

  // Several tests stub the retry timer; restore it so stubs don't leak.
  afterEach(() => {
    TEST_ONLY.setRetryTimeout(setTimeout);
  });

  it('does not retry on success', async () => {
    const registry = new Registry();
    let requestCount = 0;
    const pm = defineModel(registry, { name: 'retryModel' }, async () => {
      requestCount++;
      return { message: { role: 'model', content: [{ text: 'success' }] } };
    });

    const result = await generate(registry, {
      model: pm,
      prompt: 'test',
      use: [retry()],
    });

    assert.strictEqual(requestCount, 1);
    assert.strictEqual(result.text, 'success');
  });

  it('retries on a retryable GenkitError', async () => {
    const registry = new Registry();
    let requestCount = 0;
    const pm = defineModel(registry, { name: 'retryModel' }, async () => {
      requestCount++;
      if (requestCount < 3) {
        throw new GenkitError({ status: 'UNAVAILABLE', message: 'transient' });
      }
      return { message: { role: 'model', content: [{ text: 'success' }] } };
    });

    TEST_ONLY.setRetryTimeout(immediateTimeout);
    const result = await generate(registry, {
      model: pm,
      prompt: 'test',
      use: [retry({ maxRetries: 3 })],
    });

    assert.strictEqual(requestCount, 3);
    assert.strictEqual(result.text, 'success');
  });

  it('does not retry on a non-retryable GenkitError status', async () => {
    const registry = new Registry();
    let requestCount = 0;
    const pm = defineModel(registry, { name: 'retryModel' }, async () => {
      requestCount++;
      throw new GenkitError({ status: 'INVALID_ARGUMENT', message: 'bad' });
    });

    const res = await generate(registry, {
      model: pm,
      prompt: 'test',
      use: [retry({ maxRetries: 3 })],
    });
    assert.strictEqual(res.error?.status, 'INVALID_ARGUMENT');
    assert.strictEqual(requestCount, 1);
  });

  for (const name of ['AbortError', 'ToolInterruptError']) {
    it(`does not retry ${name}`, async () => {
      const registry = new Registry();
      let requestCount = 0;
      const pm = defineModel(registry, { name: 'retryModel' }, async () => {
        requestCount++;
        const err = new Error(`non-retryable ${name}`);
        err.name = name;
        throw err;
      });

      const res = await generate(registry, {
        model: pm,
        prompt: 'test',
        use: [retry({ maxRetries: 3 })],
      });
      assert.match(
        res.error?.message ?? '',
        new RegExp(`non-retryable ${name}`)
      );
      assert.strictEqual(requestCount, 1);
    });
  }

  it('honors Retry-After metadata and exponential backoff without jitter', async () => {
    const registry = new Registry();
    const delays: number[] = [];
    let requestCount = 0;
    const pm = defineModel(registry, { name: 'retryModel' }, async () => {
      requestCount++;
      if (requestCount === 1) {
        throw new GenkitError({
          status: 'RESOURCE_EXHAUSTED',
          message: 'rate limited',
          responseMetadata: { retryAfterMs: 5000 },
        });
      }
      if (requestCount === 2) {
        throw new GenkitError({ status: 'UNAVAILABLE', message: 'busy' });
      }
      return { message: { role: 'model', content: [{ text: 'ok' }] } };
    });

    TEST_ONLY.setRetryTimeout((callback, ms) => {
      delays.push(ms ?? 0);
      callback();
      return 0 as unknown as NodeJS.Timeout;
    });

    const result = await generate(registry, {
      model: pm,
      prompt: 'test',
      use: [
        retry({
          maxRetries: 3,
          initialDelayMs: 1000,
          backoffFactor: 2,
          noJitter: true,
        }),
      ],
    });

    assert.strictEqual(result.text, 'ok');
    assert.deepStrictEqual(delays, [5000, 2000]);
  });

  it('caps jittered delay at maxDelayMs', async () => {
    const registry = new Registry();
    const delays: number[] = [];
    let requestCount = 0;
    const pm = defineModel(registry, { name: 'retryModel' }, async () => {
      requestCount++;
      if (requestCount <= 3) {
        throw new GenkitError({ status: 'UNAVAILABLE', message: 'busy' });
      }
      return { message: { role: 'model', content: [{ text: 'ok' }] } };
    });

    TEST_ONLY.setRetryTimeout((callback, ms) => {
      delays.push(ms ?? 0);
      callback();
      return 0 as unknown as NodeJS.Timeout;
    });

    const result = await generate(registry, {
      model: pm,
      prompt: 'test',
      use: [
        retry({
          maxRetries: 4,
          initialDelayMs: 500,
          maxDelayMs: 1200,
          backoffFactor: 2,
          noJitter: false,
        }),
      ],
    });

    assert.strictEqual(result.text, 'ok');
    assert.strictEqual(delays.length, 3);
    for (const d of delays) {
      assert.ok(d <= 1200, `Expected delay ${d} to be <= 1200`);
    }
  });

  it('reports error after exhausting maxRetries', async () => {
    const registry = new Registry();
    let requestCount = 0;
    const pm = defineModel(registry, { name: 'retryModel' }, async () => {
      requestCount++;
      throw new GenkitError({ status: 'UNAVAILABLE', message: 'always down' });
    });

    TEST_ONLY.setRetryTimeout(immediateTimeout);
    const res = await generate(registry, {
      model: pm,
      prompt: 'test',
      use: [retry({ maxRetries: 2 })],
    });
    assert.strictEqual(res.finishReason, 'failed');
    assert.strictEqual(res.error?.status, 'UNAVAILABLE');
    assert.match(res.error?.message ?? '', /always down/);
    assert.strictEqual(requestCount, 3);
  });
});

describe('simulateConstrainedGeneration', () => {
  let registry: Registry;

  beforeEach(() => {
    registry = new Registry();
    configureFormats(registry);
  });

  it('injects schema instructions into the prompt and disables native constrained output', async () => {
    const pm = defineProgrammableModel(registry);
    pm.handleResponse = async () => ({
      message: {
        role: 'model',
        content: [{ text: '```\n{"foo": "bar"}\n```' }],
      },
    });

    const { output } = await generate(registry, {
      model: 'programmableModel',
      prompt: 'generate json',
      output: {
        schema: z.object({ foo: z.string() }),
        format: 'json',
        constrained: true,
      },
      use: [simulateConstrainedGeneration()],
    });
    assert.deepStrictEqual(output, { foo: 'bar' });
    assert.deepStrictEqual(pm.lastRequest, {
      config: {},
      messages: [
        {
          role: 'user',
          content: [
            { text: 'generate json' },
            {
              metadata: { purpose: 'output' },
              text:
                'Output should be in JSON format and conform to the following schema:\n' +
                '\n' +
                '```\n' +
                '{"$schema":"http://json-schema.org/draft-07/schema#","type":"object","properties":{"foo":{"type":"string"}},"required":["foo"]}\n' +
                '```\n',
            },
          ],
        },
      ],
      output: { constrained: false },
      tools: [],
    });
    assert.strictEqual('schema' in (pm.lastRequest?.output ?? {}), false);
    assert.strictEqual('format' in (pm.lastRequest?.output ?? {}), false);
    assert.strictEqual('contentType' in (pm.lastRequest?.output ?? {}), false);
  });

  it('supports a custom instructionsTemplate', async () => {
    const pm = defineProgrammableModel(registry);
    pm.handleResponse = async () => ({
      message: {
        role: 'model',
        content: [{ text: '{"foo": "bar"}' }],
      },
    });

    const { output } = await generate(registry, {
      model: 'programmableModel',
      prompt: 'generate json',
      output: {
        schema: z.object({ foo: z.string() }),
        format: 'json',
        constrained: true,
      },
      use: [
        simulateConstrainedGeneration({
          instructionsTemplate: 'must be json: {{schema}}',
        }),
      ],
    });
    assert.deepStrictEqual(output, { foo: 'bar' });
    assert.deepStrictEqual(pm.lastRequest?.messages[0].content[1], {
      metadata: { purpose: 'output' },
      text: 'must be json: {"$schema":"http://json-schema.org/draft-07/schema#","type":"object","properties":{"foo":{"type":"string"}},"required":["foo"]}',
    });
  });

  it('leaves native constrained output untouched when not installed', async () => {
    const pm = defineProgrammableModel(registry, {
      supports: { constrained: 'all' },
    });
    pm.handleResponse = async () => ({
      message: {
        role: 'model',
        content: [{ text: '{"foo": "bar"}' }],
      },
    });

    const { output } = await generate(registry, {
      model: 'programmableModel',
      prompt: 'generate json',
      output: { schema: z.object({ foo: z.string() }) },
    });
    assert.deepStrictEqual(output, { foo: 'bar' });
    assert.strictEqual(pm.lastRequest?.output?.constrained, true);
    assert.ok(pm.lastRequest?.output?.schema);
  });

  it('is a no-op when output.constrained is false', async () => {
    const pm = defineProgrammableModel(registry);
    pm.handleResponse = async () => ({
      message: {
        role: 'model',
        content: [{ text: '{"foo": "bar"}' }],
      },
    });

    const { output } = await generate(registry, {
      model: 'programmableModel',
      prompt: 'generate json',
      output: {
        schema: z.object({ foo: z.string() }),
        constrained: false,
        instructions: false,
      },
      use: [simulateConstrainedGeneration()],
    });
    assert.deepStrictEqual(output, { foo: 'bar' });
    assert.strictEqual(pm.lastRequest?.messages[0].content.length, 1);
    assert.ok(pm.lastRequest?.output?.schema);
  });
});

describe('foldToolResponseContent', () => {
  const png = 'data:image/png;base64,iVBORw0KGgo=';
  const request = (content: MessageData['content']): GenerateRequest => ({
    messages: [
      { role: 'user', content: [{ text: 'hi' }] },
      {
        role: 'model',
        content: [{ toolRequest: { name: 'shot', ref: '1', input: {} } }],
      },
      { role: 'tool', content },
    ],
  });
  const run = async (
    req: GenerateRequest,
    options?: Parameters<typeof foldToolResponseContent>[0]
  ): Promise<MessageData[]> => {
    const registry = new Registry();
    configureFormats(registry);
    let seen: GenerateRequest | undefined;
    defineModel(registry, { name: 'spy' }, async (r) => {
      seen = r;
      return { message: { role: 'model', content: [{ text: 'done' }] } };
    });
    await generate(registry, {
      model: 'spy',
      messages: req.messages,
      use: [foldToolResponseContent(options)],
    });
    return seen!.messages;
  };

  it('passes requests without tool response content through', async () => {
    const req = request([
      { toolResponse: { name: 'shot', ref: '1', output: 'ok' } },
    ]);
    assert.deepStrictEqual(await run(req), req.messages);
  });

  it('folds text and resources into output and moves media to a user message', async () => {
    const messages = await run(
      request([
        {
          toolResponse: {
            name: 'shot',
            ref: '1',
            output: 'ok',
            content: [
              { text: 'caption' },
              { resource: { uri: 'my://res' } },
              { media: { url: png, contentType: 'image/png' } },
            ],
          },
        },
      ])
    );
    assert.deepStrictEqual(messages.slice(2), [
      {
        role: 'tool',
        content: [
          {
            toolResponse: {
              name: 'shot',
              ref: '1',
              output:
                'ok\n\ncaption\nResource: my://res\n[1 media part(s) follow in the next message]',
            },
          },
        ],
      },
      {
        role: 'user',
        content: [
          { text: 'Media returned by tool "shot":' },
          { media: { url: png, contentType: 'image/png' } },
        ],
      },
    ]);
  });

  it('strips empty content and ignores an empty output string', async () => {
    const messages = await run(
      request([
        { toolResponse: { name: 'a', output: 'ok', content: [] } },
        { toolResponse: { name: 'b', output: '', content: [{ text: 'hi' }] } },
      ])
    );
    assert.deepStrictEqual(messages[2].content, [
      { toolResponse: { name: 'a', output: 'ok' } },
      { toolResponse: { name: 'b', output: 'hi' } },
    ]);
  });

  it('keeps structured output next to folded text', async () => {
    const messages = await run(
      request([
        {
          toolResponse: {
            name: 'shot',
            output: { title: 'x' },
            content: [{ text: 'caption' }],
          },
        },
      ])
    );
    assert.deepStrictEqual(messages[2].content[0].toolResponse?.output, {
      output: { title: 'x' },
      text: 'caption',
    });
  });

  it('replaces media with a note when the model does not accept media', async () => {
    const messages = await run(
      request([
        {
          toolResponse: {
            name: 'shot',
            content: [{ media: { url: png, contentType: 'image/png' } }],
          },
        },
      ]),
      { media: false }
    );
    assert.strictEqual(messages.length, 3);
    assert.deepStrictEqual(messages[2].content[0].toolResponse, {
      name: 'shot',
      output: '[image/png omitted: the model does not accept media]',
    });
  });

  it('leaves toolResponse.content untouched unless installed via use', async () => {
    const registry = new Registry();
    configureFormats(registry);
    const seen: GenerateRequest[] = [];
    defineModel(registry, { name: 'spy' }, async (req) => {
      seen.push(req);
      return { message: { role: 'model', content: [{ text: 'done' }] } };
    });
    const messages = request([
      {
        toolResponse: {
          name: 'shot',
          ref: '1',
          content: [{ text: 'caption' }],
        },
      },
    ]).messages;
    await generate(registry, { model: 'spy', messages });
    await generate(registry, {
      model: 'spy',
      messages,
      use: [foldToolResponseContent()],
    });
    assert.deepStrictEqual(seen[0].messages[2].content[0].toolResponse, {
      name: 'shot',
      ref: '1',
      content: [{ text: 'caption' }],
    });
    assert.deepStrictEqual(seen[1].messages[2].content[0].toolResponse, {
      name: 'shot',
      ref: '1',
      output: 'caption',
    });
  });
});
