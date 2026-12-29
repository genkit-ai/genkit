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

import assert from 'assert';
import { describe, it, mock } from 'node:test';
import { z } from 'zod';
import { z as z3 } from 'zod/v3';
import {
  GenerateResponseChunkData,
  GenerateResponseData,
  defineModel,
  model,
  resolveModel,
} from '../../../src/ai/model.js';
import {
  ActionFnArg,
  sentinelNoopStreamingCallback,
} from '../../../src/core/index.js';
import { logger } from '../../../src/core/logging.js';
import { initNodeFeatures } from '../../../src/core/node.js';
import { Registry } from '../../../src/core/registry.js';

initNodeFeatures();

const GENERATE_RESPONSE = {
  finishReason: 'stop',
  message: {
    role: 'model',
    content: [{ text: 'hi' }],
  },
} as GenerateResponseData;

describe('model', () => {
  it('defines a model', async () => {
    const registry = new Registry();
    let calledWithOptions: ActionFnArg<GenerateResponseChunkData> | undefined;
    const model = defineModel(
      registry,
      {
        name: 'foo',
      },
      async (_, opts) => {
        calledWithOptions = opts;
        opts.sendChunk({
          content: [{ text: 'success' }],
        });
        return GENERATE_RESPONSE;
      }
    );
    let response = await model({ messages: [] });

    assert.ok(calledWithOptions!);
    assert.strictEqual(
      calledWithOptions.sendChunk,
      sentinelNoopStreamingCallback
    );
    assert.strictEqual(calledWithOptions.streamingRequested, false);
    delete response.latencyMs;
    assert.deepStrictEqual(response, GENERATE_RESPONSE);

    const { output, stream } = model.stream({ messages: [] });

    const chunks = [] as GenerateResponseChunkData[];
    for await (const chunk of stream) {
      chunks.push(chunk);
    }

    response = await output;

    assert.ok(calledWithOptions!);
    assert.ok(calledWithOptions.sendChunk);
    assert.notStrictEqual(
      calledWithOptions.sendChunk,
      sentinelNoopStreamingCallback
    );
    assert.strictEqual(calledWithOptions.streamingRequested, true);
    delete response.latencyMs;
    assert.deepStrictEqual(response, GENERATE_RESPONSE);
    assert.deepStrictEqual(chunks, [{ content: [{ text: 'success' }] }]);
  });

  it('defines a dynamic model', async () => {
    let calledWithOptions: ActionFnArg<GenerateResponseChunkData> | undefined;
    const testModel = model(
      {
        name: 'foo',
      },
      async (_, opts) => {
        calledWithOptions = opts;
        opts.sendChunk({
          content: [{ text: 'success' }],
        });
        return GENERATE_RESPONSE;
      }
    );
    let response = await testModel({ messages: [] });

    assert.ok(calledWithOptions!);
    assert.strictEqual(
      calledWithOptions.sendChunk,
      sentinelNoopStreamingCallback
    );
    assert.strictEqual(calledWithOptions.streamingRequested, false);
    delete response.latencyMs;
    assert.deepStrictEqual(response, GENERATE_RESPONSE);

    const { output, stream } = testModel.stream({ messages: [] });

    const chunks = [] as GenerateResponseChunkData[];
    for await (const chunk of stream) {
      chunks.push(chunk);
    }

    response = await output;

    assert.ok(calledWithOptions!);
    assert.ok(calledWithOptions.sendChunk);
    assert.notStrictEqual(
      calledWithOptions.sendChunk,
      sentinelNoopStreamingCallback
    );
    assert.strictEqual(calledWithOptions.streamingRequested, true);
    delete response.latencyMs;
    assert.deepStrictEqual(response, GENERATE_RESPONSE);
    assert.deepStrictEqual(chunks, [{ content: [{ text: 'success' }] }]);
  });
});

describe('model configSchema checks', () => {
  it('names the model when its config schema mixes in zod v3', () => {
    const registry = new Registry();
    assert.throws(
      () =>
        defineModel(
          registry,
          {
            name: 'legacy',
            // A plugin mixing its own zod v3 into a zod v4 schema.
            configSchema: z.object({
              temperature: z.number().optional(),
              seed: z3
                .number()
                .optional() as unknown as z.ZodOptional<z.ZodNumber>,
            }),
          },
          async () => GENERATE_RESPONSE
        ),
      /configSchema of model "legacy" is not supported: found a zod v3 schema/
    );
  });
});

describe('model wire schemas', () => {
  // Request and response are parsed with their schemas. Keys the schemas
  // don't know (from a plugin, or a newer runtime) must survive, at every
  // level.
  it('keeps unknown keys in the request and the response', async () => {
    const registry = new Registry();
    const request = {
      messages: [
        {
          role: 'user' as const,
          content: [
            { text: 'hi', extraPartKey: 1 },
            { media: { url: 'http://x', extraMediaKey: 1 } },
            {
              toolResponse: { name: 't', output: {}, extraToolResponseKey: 1 },
            },
          ],
          extraMessageKey: 1,
        },
      ],
      tools: [{ name: 't', description: 'd', extraToolKey: 1 }],
      output: { format: 'json', extraOutputKey: 1 },
      extraRequestKey: 1,
    };
    const response = {
      finishReason: 'stop',
      message: {
        role: 'model',
        content: [
          { text: 'hi', extraPartKey: 1 },
          { toolRequest: { name: 't', input: {}, extraToolRequestKey: 1 } },
          { futurePartKind: { x: 1 } },
        ],
        extraMessageKey: 1,
      },
      usage: { inputTokens: 1, extraUsageKey: 1 },
      extraResponseKey: 1,
    };
    let seenRequest: unknown;
    const echo = defineModel(registry, { name: 'echo' }, async (req) => {
      seenRequest = req;
      // Deliberately not a GenerateResponseData: it carries keys the type
      // doesn't declare.
      return response as GenerateResponseData;
    });

    const { latencyMs: _, ...result } = await echo(request);

    assert.deepStrictEqual(seenRequest, request);
    assert.deepStrictEqual(result, response);
  });
});

describe('model stage', () => {
  it('keeps stage in model metadata', () => {
    const registry = new Registry();
    const defined = defineModel(
      registry,
      { name: 'defined', stage: 'legacy' },
      async () => GENERATE_RESPONSE
    );
    const dynamic = model(
      { name: 'dynamic', stage: 'unstable' },
      async () => GENERATE_RESPONSE
    );
    const unset = model({ name: 'unset' }, async () => GENERATE_RESPONSE);

    assert.strictEqual(defined.__action.metadata?.model?.stage, 'legacy');
    assert.strictEqual(dynamic.__action.metadata?.model?.stage, 'unstable');
    assert.strictEqual(unset.__action.metadata?.model?.stage, undefined);
  });

  for (const [stage, warns] of [
    ['deprecated', true],
    ['legacy', false],
    ['stable', false],
    ['unstable', false],
    [undefined, false],
  ] as const) {
    it(`${warns ? 'warns' : 'does not warn'} when resolving a ${stage ?? 'stageless'} model`, async () => {
      const registry = new Registry();
      defineModel(
        registry,
        { name: 'a/m', stage },
        async () => GENERATE_RESPONSE
      );
      const warn = mock.method(logger, 'warn', () => {});
      try {
        await resolveModel(registry, 'a/m', { warnDeprecated: true });
      } finally {
        warn.mock.restore();
      }
      assert.deepStrictEqual(
        warn.mock.calls.map((c) => c.arguments),
        warns
          ? [
              [
                "Model 'a/m' is deprecated and may be removed in a future release.",
              ],
            ]
          : []
      );
    });
  }

  it('warns once per deprecated model action', async () => {
    const registry = new Registry();
    defineModel(
      registry,
      { name: 'a/m', stage: 'deprecated' },
      async () => GENERATE_RESPONSE
    );
    defineModel(
      registry,
      { name: 'a/other', stage: 'deprecated' },
      async () => GENERATE_RESPONSE
    );
    const warn = mock.method(logger, 'warn', () => {});
    try {
      await resolveModel(registry, 'a/m', { warnDeprecated: true });
      await resolveModel(registry, 'a/m', { warnDeprecated: true });
      await resolveModel(registry, 'a/other', { warnDeprecated: true });
    } finally {
      warn.mock.restore();
    }
    assert.deepStrictEqual(
      warn.mock.calls.map((c) => c.arguments[0]),
      [
        "Model 'a/m' is deprecated and may be removed in a future release.",
        "Model 'a/other' is deprecated and may be removed in a future release.",
      ]
    );
  });
});
