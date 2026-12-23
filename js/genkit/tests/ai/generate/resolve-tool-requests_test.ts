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
import { describe, it } from 'node:test';
import {
  assertValidToolNames,
  resolveRestartedTools,
  resolveResumeOption,
  resolveToolRequests,
} from '../../../src/ai/generate/resolve-tool-requests.js';
import {
  ToolInterruptError,
  defineTool,
  type ToolAction,
  type ToolRunOptions,
} from '../../../src/ai/tool.js';
import { z } from '../../../src/core/index.js';
import { initNodeFeatures } from '../../../src/core/node.js';
import { Registry } from '../../../src/core/registry.js';

initNodeFeatures();

describe('resolveRestartedTools', () => {
  it('should handle ToolInterruptError from a restarted tool', async () => {
    const registry = new Registry();
    const interruptTool = defineTool(
      registry,
      {
        name: 'interruptTool',
        description: 'interrupt tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        throw new ToolInterruptError({ reason: 'testing' });
      }
    );

    const rawRequest = {
      tools: [interruptTool],
      messages: [
        {
          role: 'model',
          content: [
            {
              toolRequest: {
                name: 'interruptTool',
                input: {},
              },
              metadata: { resumed: true },
            },
          ],
        },
      ],
    } as any;

    const result = await resolveRestartedTools(registry, rawRequest);

    assert.strictEqual(result.length, 1);
    assert.deepStrictEqual(result[0].metadata?.interrupt, {
      reason: 'testing',
    });
  });
});

describe('resolveResumeOption', () => {
  it('should resolve provided tool response', async () => {
    const registry = new Registry();
    const tool = defineTool(
      registry,
      {
        name: 'testTool',
        description: 'test tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => 'test'
    );

    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'hi' }] },
        {
          role: 'model',
          content: [{ toolRequest: { name: 'testTool', ref: '123' } }],
        },
      ],
      resume: {
        respond: [
          {
            toolResponse: {
              name: 'testTool',
              ref: '123',
              output: 'manual answer',
            },
          },
        ],
      },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, [tool]);

    assert.ok(result.revisedRequest);
    assert.strictEqual(result.revisedRequest.messages.length, 3);
    assert.strictEqual(result.revisedRequest.messages[2].role, 'tool');
    assert.deepStrictEqual(
      (result.toolMessage?.content[0] as any).toolResponse.output,
      'manual answer'
    );
  });

  it('should handle ToolInterruptError from a restarted tool during resume', async () => {
    const registry = new Registry();
    const interruptTool = defineTool(
      registry,
      {
        name: 'interruptTool',
        description: 'interrupt tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        throw new ToolInterruptError({ reason: 'testing-resume' });
      }
    );

    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'hi' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'interruptTool', ref: '123', input: {} },
            },
          ],
        },
      ],
      resume: {
        restart: [
          { toolRequest: { name: 'interruptTool', ref: '123', input: {} } },
        ],
      },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, [
      interruptTool,
    ]);

    assert.ok(result.interruptedResponse);
    assert.strictEqual(result.interruptedResponse.finishReason, 'interrupted');
    assert.deepStrictEqual(
      (result.interruptedResponse.message?.content[0] as any).metadata
        .interrupt,
      { reason: 'testing-resume' }
    );
  });

  it('replays a pending output with its content and metadata, stripping the pending keys', async () => {
    const registry = new Registry();
    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'hi' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'multiTool', ref: 'm1', input: {} },
              metadata: {
                pendingOutput: 'main output',
                pendingContent: [{ text: 'part 1' }],
                pendingMetadata: { custom: 'data' },
                other: 'kept',
              },
            },
          ],
        },
      ],
      resume: {},
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, []);

    assert.deepStrictEqual(result.toolMessage?.content[0], {
      toolResponse: {
        name: 'multiTool',
        ref: 'm1',
        output: 'main output',
        content: [{ text: 'part 1' }],
      },
      metadata: { other: 'kept', source: 'pending', custom: 'data' },
    });
    assert.deepStrictEqual(
      result.revisedRequest?.messages[1].content[0].metadata,
      { other: 'kept' }
    );
  });

  it('replays a pending output that is falsy', async () => {
    const registry = new Registry();
    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'hi' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'countTool', ref: 'c1', input: {} },
              metadata: { pendingOutput: 0 },
            },
          ],
        },
      ],
      resume: {},
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, []);

    assert.strictEqual(
      (result.toolMessage?.content[0] as any).toolResponse.output,
      0
    );
  });

  it('replays a void output after a JSON round trip', async () => {
    const registry = new Registry();
    const voidTool = defineTool(
      registry,
      { name: 'voidTool', description: 'returns nothing' },
      async () => {}
    );
    const ask = defineTool(
      registry,
      {
        name: 'ask',
        description: 'asks',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        throw new ToolInterruptError({ q: 1 });
      }
    );

    const { revisedModelMessage } = await resolveToolRequests(
      { messages: [] } as any,
      {
        role: 'model',
        content: [
          { toolRequest: { name: 'voidTool', ref: 'v1', input: {} } },
          { toolRequest: { name: 'ask', ref: 'a1', input: {} } },
        ],
      },
      [voidTool, ask]
    );
    // Stashed as null: a session store's JSON drops a key holding undefined.
    assert.strictEqual(
      revisedModelMessage?.content[0].metadata?.pendingOutput,
      null
    );

    const persisted = JSON.parse(JSON.stringify(revisedModelMessage));
    const result = await resolveResumeOption(
      registry,
      {
        messages: [{ role: 'user', content: [{ text: 'hi' }] }, persisted],
        resume: {
          respond: [
            { toolResponse: { name: 'ask', ref: 'a1', output: 'yes' } },
          ],
        },
      } as any,
      [voidTool, ask]
    );
    assert.deepStrictEqual(
      result.toolMessage?.content.map((p: any) => [
        p.toolResponse.ref,
        p.toolResponse.output,
      ]),
      [
        ['v1', null],
        ['a1', 'yes'],
      ]
    );
  });

  it('emits resumed tool responses in request order', async () => {
    const registry = new Registry();
    const slowTool = defineTool(
      registry,
      {
        name: 'slowTool',
        description: 'slow tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        await new Promise((r) => setTimeout(r, 20));
        return 'slow done';
      }
    );

    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'hi' }] },
        {
          role: 'model',
          content: [
            { toolRequest: { name: 'slowTool', ref: 's1', input: {} } },
            { toolRequest: { name: 'fastTool', ref: 'f1', input: {} } },
          ],
        },
      ],
      resume: {
        restart: [{ toolRequest: { name: 'slowTool', ref: 's1', input: {} } }],
        respond: [
          { toolResponse: { name: 'fastTool', ref: 'f1', output: 'fast' } },
        ],
      },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, [slowTool]);

    assert.deepStrictEqual(
      result.toolMessage?.content.map((p: any) => p.toolResponse.ref),
      ['s1', 'f1']
    );
  });

  it('gives each ref-less request for the same tool its own reply', async () => {
    const registry = new Registry();
    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'pay' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'approve', input: { amount: 100 } },
              metadata: { interrupt: true },
            },
            {
              toolRequest: { name: 'approve', input: { amount: 5000 } },
              metadata: { interrupt: true },
            },
          ],
        },
      ],
      resume: {
        respond: [
          { toolResponse: { name: 'approve', output: 'approved' } },
          { toolResponse: { name: 'approve', output: 'denied' } },
        ],
      },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, []);

    assert.deepStrictEqual(
      result.toolMessage?.content.map((p: any) => p.toolResponse.output),
      ['approved', 'denied']
    );
  });

  it('gives each ref-less request for the same tool its own restart', async () => {
    const registry = new Registry();
    const ran: number[] = [];
    const transfer = defineTool(
      registry,
      {
        name: 'transfer',
        description: 'transfer',
        inputSchema: z.object({ amount: z.number() }),
        outputSchema: z.string(),
      },
      async ({ amount }, { interrupt, resumed }) => {
        if (!resumed) interrupt();
        ran.push(amount);
        return `sent ${amount}`;
      }
    );
    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'pay' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'transfer', input: { amount: 100 } },
              metadata: { interrupt: true },
            },
            {
              toolRequest: { name: 'transfer', input: { amount: 5000 } },
              metadata: { interrupt: true },
            },
          ],
        },
      ],
      resume: {
        restart: [
          {
            toolRequest: { name: 'transfer', input: { amount: 100 } },
            metadata: { resumed: true },
          },
          {
            toolRequest: { name: 'transfer', input: { amount: 5000 } },
            metadata: { resumed: true },
          },
        ],
      },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, [transfer]);

    assert.deepStrictEqual(
      ran.sort((a, b) => a - b),
      [100, 5000]
    );
    assert.deepStrictEqual(
      result.toolMessage?.content.map((p: any) => p.toolResponse.output),
      ['sent 100', 'sent 5000']
    );
  });

  it('gives each ref-less request for the same tool its own restart, in either order', async () => {
    const registry = new Registry();
    const ran: number[] = [];
    const transfer = defineTool(
      registry,
      {
        name: 'transfer',
        description: 'transfer',
        inputSchema: z.object({ amount: z.number() }),
        outputSchema: z.string(),
      },
      async ({ amount }, { interrupt, resumed }) => {
        if (!resumed) interrupt();
        ran.push(amount);
        return `sent ${amount}`;
      }
    );
    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'pay' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'transfer', input: { amount: 100 } },
              metadata: { interrupt: true },
            },
            {
              toolRequest: { name: 'transfer', input: { amount: 5000 } },
              metadata: { interrupt: true },
            },
          ],
        },
      ],
      resume: {
        restart: [
          {
            toolRequest: { name: 'transfer', input: { amount: 5000 } },
            metadata: { resumed: true },
          },
          {
            toolRequest: { name: 'transfer', input: { amount: 100 } },
            metadata: { resumed: true },
          },
        ],
      },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, [transfer]);

    assert.deepStrictEqual(
      ran.sort((a, b) => a - b),
      [100, 5000]
    );
    assert.deepStrictEqual(
      result.toolMessage?.content.map((p: any) => p.toolResponse.output),
      ['sent 100', 'sent 5000']
    );
  });

  function defineTransfer(registry: Registry, ran: number[]) {
    return defineTool(
      registry,
      {
        name: 'transfer',
        description: 'transfer',
        inputSchema: z.object({ amount: z.number() }),
        outputSchema: z.string(),
      },
      async ({ amount }, { interrupt, resumed }) => {
        if (!resumed) interrupt();
        ran.push(amount);
        return `sent ${amount}`;
      }
    );
  }

  function transferTurn(resume: any) {
    return {
      messages: [
        { role: 'user', content: [{ text: 'pay' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'transfer', input: { amount: 100 } },
              metadata: { interrupt: true },
            },
            {
              toolRequest: { name: 'transfer', input: { amount: 5000 } },
              metadata: { interrupt: true },
            },
          ],
        },
      ],
      resume,
    } as any;
  }

  it('pairs a ref-less restart with its own request when mixed with a reply', async () => {
    for (const [restartAmount, expected] of [
      [100, ['sent 100', 'denied']],
      [5000, ['denied', 'sent 5000']],
    ] as const) {
      const registry = new Registry();
      const ran: number[] = [];
      const transfer = defineTransfer(registry, ran);
      const result = await resolveResumeOption(
        registry,
        transferTurn({
          restart: [
            {
              toolRequest: {
                name: 'transfer',
                input: { amount: restartAmount },
              },
              metadata: { resumed: true },
            },
          ],
          respond: [{ toolResponse: { name: 'transfer', output: 'denied' } }],
        }),
        [transfer]
      );

      assert.deepStrictEqual(ran, [restartAmount]);
      assert.deepStrictEqual(
        result.toolMessage?.content.map((p: any) => p.toolResponse.output),
        expected
      );
    }
  });

  it('pairs a ref-less restart with replaced input by its original input', async () => {
    const registry = new Registry();
    const ran: number[] = [];
    const transfer = defineTransfer(registry, ran);
    const result = await resolveResumeOption(
      registry,
      transferTurn({
        restart: [
          {
            toolRequest: { name: 'transfer', input: { amount: 5000 } },
            metadata: { resumed: true },
          },
          {
            toolRequest: { name: 'transfer', input: { amount: 150 } },
            metadata: { resumed: true, replacedInput: { amount: 100 } },
          },
        ],
      }),
      [transfer]
    );

    assert.deepStrictEqual(
      ran.sort((a, b) => a - b),
      [150, 5000]
    );
    assert.deepStrictEqual(
      result.toolMessage?.content.map((p: any) => p.toolResponse.output),
      ['sent 150', 'sent 5000']
    );
  });

  it('uses the same reply object passed twice for two ref-less requests', async () => {
    const registry = new Registry();
    const reply = { toolResponse: { name: 'approve', output: 'ok' } };
    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'pay' }] },
        {
          role: 'model',
          content: [
            { toolRequest: { name: 'approve', input: { amount: 100 } } },
            { toolRequest: { name: 'approve', input: { amount: 5000 } } },
          ],
        },
      ],
      resume: { respond: [reply, reply] },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, []);

    assert.deepStrictEqual(
      result.toolMessage?.content.map((p: any) => p.toolResponse.output),
      ['ok', 'ok']
    );
  });

  it('does not reuse one ref-less reply for two requests for the same tool', async () => {
    const registry = new Registry();
    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'pay' }] },
        {
          role: 'model',
          content: [
            { toolRequest: { name: 'approve', input: { amount: 100 } } },
            { toolRequest: { name: 'approve', input: { amount: 5000 } } },
          ],
        },
      ],
      resume: {
        respond: [{ toolResponse: { name: 'approve', output: 'approved' } }],
      },
    } as any;

    await assert.rejects(
      resolveResumeOption(registry, rawRequest, []),
      /Unresolved tool request 'approve'/
    );
  });

  it('keeps resolved siblings as pending outputs when a restarted tool interrupts again', async () => {
    const registry = new Registry();
    const interruptTool = defineTool(
      registry,
      {
        name: 'interruptTool',
        description: 'interrupt tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        throw new ToolInterruptError({ reason: 'again' });
      }
    );

    const rawRequest = {
      messages: [
        { role: 'user', content: [{ text: 'hi' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'interruptTool', ref: 'i1', input: {} },
              metadata: { interrupt: true },
            },
            {
              toolRequest: { name: 'otherTool', ref: 'o1', input: {} },
              metadata: { interrupt: true },
            },
          ],
        },
      ],
      resume: {
        restart: [
          { toolRequest: { name: 'interruptTool', ref: 'i1', input: {} } },
        ],
        respond: [
          {
            toolResponse: { name: 'otherTool', ref: 'o1', output: 'answered' },
          },
        ],
      },
    } as any;

    const result = await resolveResumeOption(registry, rawRequest, [
      interruptTool,
    ]);

    assert.ok(result.interruptedResponse);
    const content = result.interruptedResponse.message!.content as any[];
    assert.deepStrictEqual(content[0].metadata.interrupt, { reason: 'again' });
    // The answered sibling is replayed on the next resume rather than demanded
    // again: its response rides on its request as a pending output.
    assert.strictEqual(content[1].metadata.pendingOutput, 'answered');
    assert.strictEqual(content[1].metadata.interrupt, undefined);
    assert.strictEqual(content[1].metadata.resolvedInterrupt, true);
  });

  it('passes the toolRequest to a restartable tool on initial execution and on restart', async () => {
    const registry = new Registry();
    registry.apiStability = 'beta';
    const seen: Pick<ToolRunOptions, 'toolRequest' | 'resumed'>[] = [];
    const restartableTool = defineTool(
      registry,
      {
        name: 'transferMoney',
        description: 'transfers money',
        inputSchema: z.object({ amount: z.number() }),
        outputSchema: z.string(),
      },
      async (_input, options) => {
        seen.push({
          toolRequest: options.toolRequest,
          resumed: options.resumed,
        });
        if (!options.resumed) {
          options.interrupt({ confirm: true });
        }
        return 'transferred';
      }
    );

    const { revisedModelMessage } = await resolveToolRequests(
      { messages: [] } as any,
      {
        role: 'model',
        content: [
          {
            toolRequest: {
              name: 'transferMoney',
              ref: 'call_1',
              input: { amount: 100 },
            },
          },
        ],
      },
      [restartableTool]
    );

    assert.ok(revisedModelMessage);
    const interruptPart = revisedModelMessage.content[0] as any;
    assert.deepStrictEqual(interruptPart.metadata?.interrupt, {
      confirm: true,
    });

    const resumed = await resolveResumeOption(
      registry,
      {
        messages: [
          { role: 'user', content: [{ text: 'transfer' }] },
          revisedModelMessage,
        ],
        resume: {
          restart: [
            restartableTool.restart(interruptPart, { status: 'APPROVED' }),
          ],
        },
      } as any,
      [restartableTool]
    );

    assert.strictEqual(
      (resumed.toolMessage?.content[0] as any).toolResponse.output,
      'transferred'
    );
    assert.deepStrictEqual(seen, [
      {
        toolRequest: {
          name: 'transferMoney',
          ref: 'call_1',
          input: { amount: 100 },
        },
        resumed: undefined,
      },
      {
        toolRequest: {
          name: 'transferMoney',
          ref: 'call_1',
          input: { amount: 100 },
        },
        resumed: { status: 'APPROVED' },
      },
    ]);
  });
});

describe('resolveToolRequests', () => {
  it('passes the toolRequest in tool options, without a ref when the model sent none', async () => {
    const registry = new Registry();
    const seen: ToolRunOptions['toolRequest'][] = [];
    const echoTool = defineTool(
      registry,
      {
        name: 'echoTool',
        description: 'echo tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async (_input, options) => {
        seen.push(options.toolRequest);
        return 'ok';
      }
    );

    await resolveToolRequests(
      { messages: [] } as any,
      {
        role: 'model',
        content: [
          { toolRequest: { name: 'echoTool', ref: 'call_1', input: {} } },
          { toolRequest: { name: 'echoTool', input: {} } },
        ],
      },
      [echoTool]
    );

    assert.deepStrictEqual(seen, [
      { name: 'echoTool', ref: 'call_1', input: {} },
      { name: 'echoTool', input: {} },
    ]);
  });

  it('passes the toolRequest that middleware handed to next, even with fresh options', async () => {
    const registry = new Registry();
    const seen: ToolRunOptions['toolRequest'][] = [];
    const echoTool = defineTool(
      registry,
      {
        name: 'echoTool',
        description: 'echo tool',
        inputSchema: z.object({ text: z.string() }),
        outputSchema: z.string(),
      },
      async (_input, options) => {
        seen.push(options.toolRequest);
        return 'ok';
      }
    );

    await resolveToolRequests(
      { messages: [] },
      {
        role: 'model',
        content: [
          {
            toolRequest: {
              name: 'echoTool',
              ref: 'call_1',
              input: { text: 'original' },
            },
          },
        ],
      },
      [echoTool],
      [
        {
          tool: async (req, _ctx, next) =>
            next(
              {
                toolRequest: {
                  ...req.toolRequest,
                  input: { text: 'rewritten' },
                },
              },
              {}
            ),
        },
      ]
    );

    assert.deepStrictEqual(seen, [
      { name: 'echoTool', ref: 'call_1', input: { text: 'rewritten' } },
    ]);
  });

  it('keeps the original request on an interrupt when middleware rewrote it', async () => {
    const registry = new Registry();
    const interruptTool = defineTool(
      registry,
      {
        name: 'interruptTool',
        description: 'interrupt tool',
        inputSchema: z.object({ text: z.string() }),
        outputSchema: z.string(),
      },
      async () => {
        throw new ToolInterruptError({ confirm: true });
      }
    );
    const original = {
      name: 'interruptTool',
      ref: 'call_1',
      input: { text: 'original' },
    };

    const { revisedModelMessage } = await resolveToolRequests(
      { messages: [] },
      { role: 'model', content: [{ toolRequest: original }] },
      [interruptTool],
      [
        {
          tool: async (req, ctx, next) =>
            next(
              {
                toolRequest: {
                  ...req.toolRequest,
                  input: { text: 'rewritten' },
                },
              },
              ctx
            ),
        },
      ]
    );

    assert.deepStrictEqual(revisedModelMessage?.content, [
      { toolRequest: original, metadata: { interrupt: { confirm: true } } },
    ]);
  });

  it('emits tool responses in request order', async () => {
    const registry = new Registry();
    const slowTool = defineTool(
      registry,
      {
        name: 'slowTool',
        description: 'slow tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        await new Promise((r) => setTimeout(r, 20));
        return 'slow done';
      }
    );
    const fastTool = defineTool(
      registry,
      {
        name: 'fastTool',
        description: 'fast tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => 'fast done'
    );

    const { toolMessage, revisedModelMessage } = await resolveToolRequests(
      { messages: [] } as any,
      {
        role: 'model',
        content: [
          { toolRequest: { name: 'slowTool', ref: 's1', input: {} } },
          { toolRequest: { name: 'fastTool', ref: 'f1', input: {} } },
        ],
      },
      [slowTool, fastTool]
    );

    assert.strictEqual(revisedModelMessage, undefined);
    assert.deepStrictEqual(
      toolMessage?.content.map((p: any) => p.toolResponse.ref),
      ['s1', 'f1']
    );
  });

  it('stashes a multipart response beside pendingOutput on an interrupt', async () => {
    const registry = new Registry();
    const multiTool = defineTool(
      registry,
      {
        name: 'multiTool',
        description: 'multipart tool',
        multipart: true,
      },
      async () => ({
        output: 'main output',
        content: [{ text: 'part 1' }],
        metadata: { custom: 'data' },
      })
    );
    const interruptTool = defineTool(
      registry,
      {
        name: 'interruptTool',
        description: 'interrupt tool',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        throw new ToolInterruptError({ reason: 'testing' });
      }
    );

    const { toolMessage, revisedModelMessage } = await resolveToolRequests(
      { messages: [] } as any,
      {
        role: 'model',
        content: [
          { toolRequest: { name: 'multiTool', ref: 'm1', input: {} } },
          { toolRequest: { name: 'interruptTool', ref: 'i1', input: {} } },
        ],
      },
      [multiTool as unknown as ToolAction, interruptTool]
    );

    assert.strictEqual(toolMessage, undefined);
    assert.deepStrictEqual(revisedModelMessage?.content[0].metadata, {
      pendingOutput: 'main output',
      pendingContent: [{ text: 'part 1' }],
      pendingMetadata: { custom: 'data' },
    });
  });

  it('returns an error tool response by default and throws when failOnToolError is true', async () => {
    const registry = new Registry();
    const failingTool = defineTool(
      registry,
      {
        name: 'failingTool',
        description: 'always fails',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => {
        throw new Error('tool exploded');
      }
    );

    const modelMessage = {
      role: 'model' as const,
      content: [{ toolRequest: { name: 'failingTool', ref: 'f1', input: {} } }],
    };

    const { toolMessage } = await resolveToolRequests(
      { messages: [] } as any,
      modelMessage,
      [failingTool]
    );
    assert.deepStrictEqual(toolMessage, {
      role: 'tool',
      content: [
        {
          toolResponse: {
            name: 'failingTool',
            ref: 'f1',
            output: { error: 'tool exploded' },
          },
          metadata: { isError: true },
        },
      ],
    });

    await assert.rejects(
      resolveToolRequests(
        { messages: [], failOnToolError: true } as any,
        modelMessage,
        [failingTool]
      ),
      /tool "failingTool" failed: tool exploded/
    );
  });
});

describe('assertValidToolNames', () => {
  it('should throw GenkitError on duplicate tool names', () => {
    const registry = new Registry();
    const tool1 = defineTool(
      registry,
      {
        name: 'test/tool',
        description: 'desc',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => ''
    );
    const tool2 = defineTool(
      registry,
      {
        name: 'other/tool',
        description: 'desc',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => ''
    );

    assert.throws(() => assertValidToolNames([tool1, tool2]), {
      name: 'GenkitError',
      status: 'INVALID_ARGUMENT',
    });
  });

  it('should pass on unique tool names', () => {
    const registry = new Registry();
    const tool1 = defineTool(
      registry,
      {
        name: 'test/tool1',
        description: 'desc',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => ''
    );
    const tool2 = defineTool(
      registry,
      {
        name: 'other/tool2',
        description: 'desc',
        inputSchema: z.object({}),
        outputSchema: z.string(),
      },
      async () => ''
    );

    assert.doesNotThrow(() => assertValidToolNames([tool1, tool2]));
  });
});
