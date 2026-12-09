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

import assert from 'node:assert';
import { beforeEach, describe, it } from 'node:test';
import { configureFormats } from '../../../src/ai/formats/index.js';
import { jsonFormatter } from '../../../src/ai/formats/json.js';
import {
  GenerateResponseChunk,
  generate,
  generateStream,
} from '../../../src/ai/generate.js';
import { Message } from '../../../src/ai/message.js';
import type {
  GenerateResponseChunkData,
  MessageData,
} from '../../../src/ai/model.js';
import { z } from '../../../src/core/index.js';
import { initNodeFeatures } from '../../../src/core/node.js';
import { Registry } from '../../../src/core/registry.js';
import { defineProgrammableModel, runAsync } from '../helpers.js';

initNodeFeatures();

describe('jsonFormat', () => {
  const streamingTests = [
    {
      desc: 'parses complete JSON object',
      chunks: [
        {
          text: '{"id": 1, "name": "test"}',
          want: { id: 1, name: 'test' },
        },
      ],
    },
    {
      desc: 'handles partial JSON',
      chunks: [
        {
          text: '{"id": 1',
          want: { id: 1 },
        },
        {
          text: ', "name": "test"}',
          want: { id: 1, name: 'test' },
        },
      ],
    },
    {
      desc: 'handles preamble with code fence',
      chunks: [
        {
          text: 'Here is the JSON:\n\n```json\n',
          want: null,
        },
        {
          text: '{"id": 1}\n```',
          want: { id: 1 },
        },
      ],
    },
  ];

  for (const st of streamingTests) {
    it(st.desc, () => {
      const parser = jsonFormatter.handler();
      const chunks: GenerateResponseChunkData[] = [];

      for (const chunk of st.chunks) {
        const newChunk: GenerateResponseChunkData = {
          index: 0,
          role: 'model',
          content: [{ text: chunk.text }],
        };

        const result = parser.parseChunk!(
          new GenerateResponseChunk(newChunk, {
            index: 0,
            role: 'model',
            previousChunks: [...chunks],
          })
        );
        chunks.push(newChunk);

        assert.deepStrictEqual(result, chunk.want);
      }
    });
  }

  const messageTests = [
    {
      desc: 'parses complete JSON response',
      message: {
        role: 'model',
        content: [{ text: '{"id": 1, "name": "test"}' }],
      },
      want: { id: 1, name: 'test' },
    },
    {
      desc: 'handles empty response',
      message: {
        role: 'model',
        content: [{ text: '' }],
      },
      want: null,
    },
    {
      desc: 'parses JSON with preamble and code fence',
      message: {
        role: 'model',
        content: [{ text: 'Here is the JSON:\n\n```json\n{"id": 1}\n```' }],
      },
      want: { id: 1 },
    },
  ];

  for (const rt of messageTests) {
    it(rt.desc, () => {
      const parser = jsonFormatter.handler();
      assert.deepStrictEqual(
        parser.parseMessage(new Message(rt.message as MessageData)),
        rt.want
      );
    });
  }
});

describe('jsonFormat with a scalar root', () => {
  const scalarTests: { desc: string; schema: any; text: string; want: any }[] =
    [
      { desc: 'integer', schema: { type: 'integer' }, text: '42', want: 42 },
      { desc: 'zero', schema: { type: 'integer' }, text: '0', want: 0 },
      {
        desc: 'false',
        schema: { type: 'boolean' },
        text: 'false',
        want: false,
      },
      {
        desc: 'number in a code fence',
        schema: { type: 'number' },
        text: '```json\n3.5\n```',
        want: 3.5,
      },
      {
        desc: 'number in a json5 code fence',
        schema: { type: 'number' },
        text: '```json5\n3.5\n```',
        want: 3.5,
      },
      {
        desc: 'boolean in a one-line fence',
        schema: { type: 'boolean' },
        text: '```true```',
        want: true,
      },
      {
        desc: 'enum without a type',
        schema: { enum: ['ready', 'done'] },
        text: '"done"',
        want: 'done',
      },
      {
        desc: 'const without a type',
        schema: { const: 42 },
        text: '42',
        want: 42,
      },
      {
        desc: 'const object',
        schema: { const: { a: 1 } },
        text: '42',
        want: null,
      },
      {
        desc: 'boolean with whitespace',
        schema: { type: 'boolean' },
        text: ' true\n',
        want: true,
      },
      {
        desc: 'string enum',
        schema: { type: 'string', enum: ['ready', 'done'] },
        text: '"ready"',
        want: 'ready',
      },
      {
        desc: 'string holding braces',
        schema: { type: 'string' },
        text: '"a {b} [c]"',
        want: 'a {b} [c]',
      },
      {
        desc: 'single-quoted string holding array',
        schema: { type: 'string' },
        text: "'[1,2]'",
        want: '[1,2]',
      },
      {
        desc: 'single-quoted string holding braces',
        schema: { type: 'string' },
        text: "'a {b}'",
        want: 'a {b}',
      },
      {
        desc: 'nullable number',
        schema: { type: ['number', 'null'] },
        text: '7',
        want: 7,
      },
      {
        desc: 'nullable enum',
        schema: {
          anyOf: [{ type: 'string', enum: ['a', 'b'] }, { type: 'null' }],
        },
        text: '"b"',
        want: 'b',
      },
      {
        desc: 'optional number',
        schema: { anyOf: [{ not: {} }, { type: 'number' }] },
        text: '5',
        want: 5,
      },
      {
        desc: 'union with an object',
        schema: { anyOf: [{ type: 'object' }, { type: 'number' }] },
        text: '5',
        want: null,
      },
      {
        desc: 'NaN',
        schema: { type: 'number' },
        text: 'NaN',
        want: null,
      },
      {
        desc: 'Infinity',
        schema: { type: 'number' },
        text: '-Infinity',
        want: null,
      },
      {
        desc: 'prose holding an array',
        schema: { type: ['string', 'null'] },
        text: 'see [1,2]',
        want: null,
      },
      {
        desc: 'prose',
        schema: { type: 'number' },
        text: 'The answer is 42.',
        want: null,
      },
      {
        desc: 'unquoted string',
        schema: { type: 'string' },
        text: 'ready',
        want: null,
      },
      {
        desc: 'scalar text for an object root',
        schema: { type: 'object' },
        text: '42',
        want: null,
      },
      {
        desc: 'scalar text without a schema',
        schema: undefined,
        text: '42',
        want: null,
      },
    ];

  for (const st of scalarTests) {
    it(`parses a message: ${st.desc}`, () => {
      const parser = jsonFormatter.handler(st.schema);
      assert.deepStrictEqual(
        parser.parseMessage(
          new Message({ role: 'model', content: [{ text: st.text }] })
        ),
        st.want
      );
    });
  }

  it('rejects an unclosed fence in linear time', () => {
    const parser = jsonFormatter.handler({ type: 'number' });
    // Whitespace then text with no closing fence backtracked cubically.
    const text = '```json' + ' '.repeat(20_000) + 'x';
    const start = Date.now();
    const got = parser.parseMessage(
      new Message({ role: 'model', content: [{ text }] })
    );
    assert.strictEqual(got, null);
    assert.ok(Date.now() - start < 500, `took ${Date.now() - start}ms`);
  });

  for (const [desc, schema, text] of [
    ['a partial number', { type: 'number' }, '4'],
    ['brackets in a string answer', { type: 'string' }, "'[1,2]'"],
  ] as const) {
    it(`leaves chunks to the final message: ${desc}`, () => {
      const parser = jsonFormatter.handler(schema);
      const chunk = new GenerateResponseChunk(
        { index: 0, role: 'model', content: [{ text }] },
        { index: 0, role: 'model', previousChunks: [] }
      );
      assert.strictEqual(parser.parseChunk!(chunk), null);
    });
  }
});

describe('jsonFormat e2e', () => {
  let registry: Registry;

  beforeEach(() => {
    registry = new Registry();
    configureFormats(registry);
  });

  it('injects the instructions into the request', async () => {
    const pm = defineProgrammableModel(registry);
    pm.handleResponse = async (req, sc) => {
      await runAsync(() => sc?.({ content: [{ text: '```\n{' }] }));
      await runAsync(() => sc?.({ content: [{ text: '"foo": "b' }] }));
      await runAsync(() => sc?.({ content: [{ text: 'ar"' }] }));
      await runAsync(() => sc?.({ content: [{ text: '}\n```"' }] }));
      return await runAsync(() => ({
        message: {
          role: 'model',
          content: [{ text: '```\n{"foo": "bar"}\n```' }],
        },
      }));
    };

    const { response, stream } = await generateStream(registry, {
      model: 'programmableModel',
      prompt: 'generate json',
      output: {
        format: 'json',
        schema: z.object({
          foo: z.string(),
        }),
      },
    });
    const chunks: any = [];
    for await (const chunk of stream) {
      chunks.push(chunk.output);
    }
    assert.deepEqual((await response).output, { foo: 'bar' });
    assert.deepStrictEqual(chunks, [
      {},
      { foo: 'b' },
      { foo: 'bar' },
      { foo: 'bar' },
    ]);
  });

  for (const [desc, schema, text, want] of [
    ['a number', z.number(), '42', 42],
    ['an enum', z.enum(['ready', 'done']), '"done"', 'done'],
    ['zero', z.number(), '0', 0],
    ['false', z.boolean(), 'false', false],
    ['an empty string', z.string(), '""', ''],
    [
      'a nullable enum',
      z.enum(['ready', 'done']).nullable(),
      '"ready"',
      'ready',
    ],
  ] as const) {
    it(`returns ${desc} answered in text`, async () => {
      const pm = defineProgrammableModel(registry);
      pm.handleResponse = async (req, sc) => {
        await runAsync(() => sc?.({ content: [{ text: text.slice(0, 1) }] }));
        await runAsync(() => sc?.({ content: [{ text: text.slice(1) }] }));
        return { message: { role: 'model', content: [{ text }] } };
      };
      const request = {
        model: 'programmableModel',
        prompt: '?',
        output: { schema },
      };

      const response = await generate(registry, request);
      assert.deepStrictEqual(response.output, want);

      const streamed = await generateStream(registry, request);
      for await (const _ of streamed.stream) {
        // Drain the stream.
      }
      assert.deepStrictEqual((await streamed.response).output, want);
    });
  }
});
