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
import { beforeEach, describe, it } from 'node:test';
import { genkit, type GenkitBeta } from '../src/beta.js';
import type {
  GenerateResponseChunkData,
  Part,
  ToolRequestPart,
} from '../src/model.js';

/** One streamed chunk, reduced to what these tests compare. */
interface SeenChunk {
  role: string;
  index: number;
  content: Part[];
}

function toolRequest(name: string, ref?: string): ToolRequestPart {
  return { toolRequest: { name, input: {}, ...(ref ? { ref } : {}) } };
}

describe('streaming tool requests', () => {
  let ai: GenkitBeta;

  beforeEach(() => {
    ai = genkit({});
    for (const name of ['toolA', 'toolB']) {
      ai.defineTool({ name, description: name }, async () => `${name} ran`);
    }
    ai.defineInterrupt({ name: 'ask', description: 'asks the user' });
  });

  /**
   * A model whose first turn streams `streamed` and returns `final`, and whose
   * second turn answers with text (not streamed).
   */
  function defineModel(options: {
    streamed?: GenerateResponseChunkData[];
    final: Part[];
  }) {
    let calls = 0;
    return ai.defineModel(
      { name: 'toolModel', supports: { tools: true } },
      async (_req, { sendChunk }) => {
        if (++calls > 1) {
          return {
            message: { role: 'model', content: [{ text: 'done' }] },
            finishReason: 'stop',
          };
        }
        for (const chunk of options.streamed ?? []) sendChunk(chunk);
        return {
          message: { role: 'model', content: options.final },
          finishReason: 'stop',
        };
      }
    );
  }

  async function collect(
    options: { tools?: string[]; returnToolRequests?: boolean } = {}
  ): Promise<SeenChunk[]> {
    const { stream, response } = ai.generateStream({
      model: 'toolModel',
      prompt: 'go',
      tools: options.tools ?? ['toolA', 'toolB'],
      returnToolRequests: options.returnToolRequests,
    });
    const chunks: SeenChunk[] = [];
    for await (const chunk of stream) {
      chunks.push({
        role: chunk.role ?? 'model',
        index: chunk.index ?? 0,
        content: chunk.content,
      });
    }
    await response;
    return chunks;
  }

  it('streams a tool request the model only returned in its final message', async () => {
    defineModel({ final: [toolRequest('toolA', 'r1')] });

    assert.deepStrictEqual(await collect(), [
      { role: 'model', index: 0, content: [toolRequest('toolA', 'r1')] },
      {
        role: 'tool',
        index: 1,
        content: [
          { toolResponse: { name: 'toolA', ref: 'r1', output: 'toolA ran' } },
        ],
      },
    ]);
  });

  it('does not repeat a tool request the model streamed', async () => {
    defineModel({
      streamed: [{ content: [toolRequest('toolA', 'r1')] }],
      final: [toolRequest('toolA', 'r1')],
    });

    const chunks = await collect();
    assert.deepStrictEqual(
      chunks.map((c) => c.role),
      ['model', 'tool']
    );
    assert.deepStrictEqual(chunks[0].content, [toolRequest('toolA', 'r1')]);
  });

  it('matches a request streamed without the ref its final message has', async () => {
    defineModel({
      streamed: [{ content: [toolRequest('toolA')] }],
      final: [toolRequest('toolA', 'r1')],
    });

    const chunks = await collect();
    assert.deepStrictEqual(
      chunks.map((c) => c.role),
      ['model', 'tool']
    );
  });

  it('streams only the requests the model left out', async () => {
    defineModel({
      streamed: [
        { content: [{ text: 'calling tools' }] },
        { content: [toolRequest('toolA', 'r1')] },
      ],
      final: [
        { text: 'calling tools' },
        toolRequest('toolA', 'r1'),
        toolRequest('toolB', 'r2'),
      ],
    });

    const chunks = await collect();
    assert.deepStrictEqual(
      chunks.map((c) => [c.role, c.index]),
      [
        ['model', 0],
        ['model', 0],
        ['model', 0],
        ['tool', 1],
      ]
    );
    // Text is not replayed, only the missing tool request.
    assert.deepStrictEqual(chunks[2].content, [toolRequest('toolB', 'r2')]);
  });

  it('treats an empty ref as no ref', async () => {
    const emptyRef = (name: string): ToolRequestPart => ({
      toolRequest: { name, input: {}, ref: '' },
    });
    defineModel({
      streamed: [{ content: [emptyRef('toolA')] }],
      final: [emptyRef('toolA'), emptyRef('toolB')],
    });

    const chunks = await collect();
    // toolB shares the empty ref with the streamed toolA, but was not streamed.
    assert.strictEqual(chunks[1].role, 'model');
    assert.deepStrictEqual(
      chunks[1].content.map((part) => part.toolRequest?.name),
      ['toolB']
    );
  });

  it('keeps the model response on the failure when the callback throws', async () => {
    let calls = 0;
    ai.defineModel(
      { name: 'usageModel', supports: { tools: true } },
      async () => {
        calls++;
        return {
          message: { role: 'model', content: [toolRequest('toolA', 'r1')] },
          finishReason: 'stop',
          usage: { inputTokens: 3, outputTokens: 4 },
        };
      }
    );

    const res = await ai.generate({
      model: 'usageModel',
      prompt: 'go',
      tools: ['toolA'],
      onChunk: () => {
        throw new Error('callback failed');
      },
    });

    assert.strictEqual(calls, 1);
    assert.strictEqual(res.finishReason, 'failed');
    assert.match(res.error?.message ?? '', /callback failed/);
    assert.strictEqual(res.usage.inputTokens, 3);
    assert.strictEqual(res.usage.outputTokens, 4);
  });

  it('streams requests that are returned to the caller instead of run', async () => {
    defineModel({ final: [toolRequest('toolA', 'r1')] });

    assert.deepStrictEqual(await collect({ returnToolRequests: true }), [
      { role: 'model', index: 0, content: [toolRequest('toolA', 'r1')] },
    ]);
  });

  it('streams a request that interrupts', async () => {
    defineModel({ final: [toolRequest('ask', 'r1')] });

    assert.deepStrictEqual(await collect({ tools: ['ask'] }), [
      { role: 'model', index: 0, content: [toolRequest('ask', 'r1')] },
    ]);
  });

  it('adds nothing to a turn without tool requests', async () => {
    defineModel({ final: [{ text: 'no tools needed' }] });

    assert.deepStrictEqual(await collect(), []);
  });
});
