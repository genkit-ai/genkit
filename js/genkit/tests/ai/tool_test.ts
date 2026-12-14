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

import * as assert from 'assert';
import { afterEach, describe, it } from 'node:test';
import {
  defineInterrupt,
  defineTool,
  interrupt,
  isDynamicTool,
  isToolAction,
  resolveTools,
  respondTool,
  restartTool,
  toToolDefinition,
  tool,
  type MultipartToolFn,
} from '../../src/ai/tool.js';
import { action, z, type GenkitSchema } from '../../src/core/index.js';
import { initNodeFeatures } from '../../src/core/node.js';
import { Registry } from '../../src/core/registry.js';

initNodeFeatures();

describe('defineInterrupt', () => {
  let registry = new Registry();
  registry.apiStability = 'beta';

  afterEach(() => {
    registry = new Registry();
    registry.apiStability = 'beta';
  });

  function expectInterrupt(fn: () => any, metadata?: Record<string, any>) {
    return assert.rejects(fn, { name: 'ToolInterruptError', metadata });
  }

  it('should throw a simple interrupt with no metadata', async () => {
    const simple = defineInterrupt(registry, {
      name: 'simple',
      description: 'simple interrupt',
    });
    await expectInterrupt(async () => {
      await simple({});
    });
  });

  it('should throw a simple interrupt with fixed metadata', async () => {
    const simple = defineInterrupt(registry, {
      name: 'simple',
      description: 'simple interrupt',
      requestMetadata: { foo: 'bar' },
    });
    await expectInterrupt(
      async () => {
        await simple({});
      },
      { foo: 'bar' }
    );
  });

  it('should throw a simple interrupt with function-returned metadata', async () => {
    const simple = defineInterrupt(registry, {
      name: 'simple',
      description: 'simple interrupt',
      inputSchema: z.string(),
      requestMetadata: (foo) => ({ foo }),
    });
    await expectInterrupt(
      async () => {
        await simple('bar');
      },
      { foo: 'bar' }
    );
  });

  it('should throw a simple interrupt with async function-returned metadata', async () => {
    const simple = defineInterrupt(registry, {
      name: 'simple',
      description: 'simple interrupt',
      inputSchema: z.string(),
      requestMetadata: async (foo) => ({ foo }),
    });
    await expectInterrupt(
      async () => {
        await simple('bar');
      },
      { foo: 'bar' }
    );
  });

  it('should set restartable to false in metadata for interrupts and preserve other metadata', () => {
    const registered = defineInterrupt(registry, {
      name: 'registered',
      description: 'registered interrupt',
      metadata: { custom: 'value', tool: { existing: 'prop' } },
    });
    assert.strictEqual(registered.__action.metadata.tool?.restartable, false);
    assert.strictEqual(registered.__action.metadata.tool?.existing, 'prop');
    assert.strictEqual(registered.__action.metadata.custom, 'value');

    const dynamic = interrupt({
      name: 'dynamic',
      description: 'dynamic interrupt',
      metadata: { custom: 'value', tool: { existing: 'prop' } },
    });
    assert.strictEqual(dynamic.__action.metadata.tool?.restartable, false);
    assert.strictEqual(dynamic.__action.metadata.tool?.existing, 'prop');
    assert.strictEqual(dynamic.__action.metadata.custom, 'value');
  });

  it('should register the reply schema / json schema as the output schema of the tool', () => {
    const ResponseSchema = z.object({ foo: z.string() });
    const simple = defineInterrupt(registry, {
      name: 'simple',
      description: 'simple',
      outputSchema: ResponseSchema,
    });
    // The action returns the tool response envelope; the declared schema is
    // what manifests and tool definitions advertise.
    assert.equal(simple.__action.outputSchema, undefined);
    assert.deepStrictEqual(toToolDefinition(simple).outputSchema?.properties, {
      foo: { type: 'string' },
    });
    const simple2 = defineInterrupt(registry, {
      name: 'simple2',
      description: 'simple2',
      outputJsonSchema: { type: 'string' },
    });
    assert.deepStrictEqual(simple2.__action.outputJsonSchema, {
      type: 'string',
    });
  });

  describe('schema parsing', () => {
    it('restart() validates replaceInput but keeps it raw (parsed when the tool runs)', () => {
      const t = defineTool(
        registry,
        {
          name: 'test',
          description: 'test',
          inputSchema: z.string().transform((s) => s.toUpperCase()),
        },
        async (input, { interrupt }) => interrupt()
      );
      assert.deepStrictEqual(
        t.restart({ toolRequest: { name: 'test', input: 'a' } }, undefined, {
          replaceInput: 'b',
        }).toolRequest.input,
        'b'
      );
    });

    it('respond() returns the parsed output', () => {
      const t = defineTool(
        registry,
        {
          name: 'test',
          description: 'test',
          outputSchema: z.object({ ok: z.boolean().default(true) }),
        },
        async (input, { interrupt }) => interrupt()
      );
      assert.deepStrictEqual(
        t.respond({ toolRequest: { name: 'test', input: {} } }, {}).toolResponse
          .output,
        { ok: true }
      );
    });

    it('parses tool input and output, including the v2 tool action', async () => {
      const t = defineTool(
        registry,
        {
          name: 'parsed',
          description: 'test',
          inputSchema: z.object({ n: z.number().default(2) }),
          outputSchema: z.object({
            doubled: z.number(),
            note: z.string().default('ok'),
          }),
        },
        async ({ n }) => ({ doubled: n * 2 })
      );
      assert.deepStrictEqual(await t({}), {
        output: { doubled: 4, note: 'ok' },
      });
      const registered = await registry.lookupAction('/tool.v2/parsed');
      assert.strictEqual(registered, t);
    });

    it('parses an undefined regular tool output', async () => {
      const t = defineTool(
        registry,
        {
          name: 'defaulted',
          description: 'test',
          outputSchema: z.string().default('fallback'),
        },
        async () => undefined
      );
      assert.deepStrictEqual(await t({}), { output: 'fallback' });
    });
  });

  describe('multipart tools', () => {
    it('should define a multipart tool', async () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test', multipart: true },
        async () => {
          return {
            output: 'main output',
            content: [{ text: 'part 1' }],
          };
        }
      );
      assert.equal(t.__action.metadata.type, 'tool.v2');
      assert.equal(t.__action.actionType, 'tool.v2');
      const result = await t({});
      assert.deepStrictEqual(result, {
        output: 'main output',
        content: [{ text: 'part 1' }],
      });
    });

    it('validates multipart output against the tool outputJsonSchema only for `output`', async () => {
      const t = defineTool(
        registry,
        {
          name: 'jsonOut',
          description: 'test',
          multipart: true,
          outputJsonSchema: { type: 'string' },
        },
        async () => ({ output: 'main output', content: [{ text: 'part 1' }] })
      );
      assert.deepStrictEqual(await t({}), {
        output: 'main output',
        content: [{ text: 'part 1' }],
      });
    });

    it('should define a multipart tool returning metadata', async () => {
      const t = defineTool(
        registry,
        { name: 'test_meta', description: 'test', multipart: true },
        async () => {
          return {
            output: 'main output',
            content: [{ text: 'part 1' }],
            metadata: { customField: 123 },
          };
        }
      );
      assert.equal(t.__action.metadata.type, 'tool.v2');
      assert.equal(t.__action.actionType, 'tool.v2');
      const result = await t({});
      assert.deepStrictEqual(result, {
        output: 'main output',
        content: [{ text: 'part 1' }],
        metadata: { customField: 123 },
      });
    });

    it('should handle fallback output', async () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test', multipart: true },
        async () => {
          return {
            content: [{ text: 'part 1' }],
          };
        }
      );
      const result = await t({});
      assert.deepStrictEqual(result, {
        content: [{ text: 'part 1' }],
      });
    });

    it('should preserve existing metadata.tool properties on multipart tools', () => {
      // registered multipart with prior tool metadata
      const registered = defineTool(
        registry,
        {
          name: 'test_preserve',
          description: 'test',
          multipart: true,
          metadata: { tool: { restartable: false } },
        },
        async () => ({})
      );
      assert.strictEqual(registered.__action.metadata.tool.multipart, true);
      assert.strictEqual(registered.__action.metadata.tool.restartable, false);

      // registered multipart without prior tool metadata
      const noMeta = defineTool(
        registry,
        { name: 'test_no_meta', description: 'test', multipart: true },
        async () => ({})
      );
      assert.deepStrictEqual(noMeta.__action.metadata.tool, {
        multipart: true,
      });

      // dynamic multipart with prior tool metadata
      const dynamic = tool({
        name: 'dynamic_preserve',
        description: 'test',
        multipart: true,
        metadata: { tool: { restartable: false, custom: 'value' } },
      });
      assert.strictEqual(dynamic.__action.metadata.tool.multipart, true);
      assert.strictEqual(dynamic.__action.metadata.tool.restartable, false);
      assert.strictEqual(dynamic.__action.metadata.tool.custom, 'value');
    });
  });
});

describe('isDynamicTool', () => {
  let registry = new Registry();
  registry.apiStability = 'beta';
  afterEach(() => {
    registry = new Registry();
    registry.apiStability = 'beta';
  });

  it('should return true for a dynamic tool', () => {
    const dynamic = tool({ name: 'dynamic', description: 'test' });
    assert.strictEqual(isDynamicTool(dynamic), true);
  });

  it('should return true for a dynamic multipart tool', () => {
    const dynamic = tool({
      name: 'dynamic',
      description: 'test',
      multipart: true,
    });
    assert.strictEqual(isDynamicTool(dynamic), true);
  });

  it('should remain dynamic after registration', () => {
    const dynamic = tool({ name: 'dynamic', description: 'test' });
    assert.strictEqual(isDynamicTool(dynamic), true);

    registry.registerAction('tool.v2', dynamic);

    assert.strictEqual(isDynamicTool(dynamic), true);
  });

  it('should return false for a registered tool', () => {
    const regular = defineTool(
      registry,
      { name: 'regular', description: 'test' },
      async () => {}
    );
    assert.strictEqual(isDynamicTool(regular), false);
  });

  it('should return false for a registered interrupt', () => {
    const interrupt = defineInterrupt(registry, {
      name: 'myInterrupt',
      description: 'test interrupt',
    });
    assert.strictEqual(isDynamicTool(interrupt), false);
  });

  it('should return false for a non-tool action', () => {
    const regularAction = action(
      { actionType: 'util', name: 'regularAction', description: 'test' },
      async () => {}
    );
    assert.strictEqual(isDynamicTool(regularAction), false);
  });

  it('should return false for a non-action', () => {
    assert.strictEqual(isDynamicTool({}), false);
    assert.strictEqual(isDynamicTool('tool'), false);
    assert.strictEqual(isDynamicTool(123), false);
  });
});

describe('isToolAction', () => {
  let registry = new Registry();
  registry.apiStability = 'beta';
  afterEach(() => {
    registry = new Registry();
    registry.apiStability = 'beta';
  });

  it('should return true for regular and multipart tools', () => {
    const multipart = defineTool(
      registry,
      { name: 'multipart', description: 'test', multipart: true },
      async () => ({})
    );
    const regular = defineTool(
      registry,
      { name: 'regular', description: 'test' },
      async () => {}
    );
    assert.strictEqual(isToolAction(multipart), true);
    assert.strictEqual(isToolAction(regular), true);
    assert.strictEqual(
      isToolAction(tool({ name: 'd', description: 'd' })),
      true
    );
  });

  it('should return false for a non-tool action', () => {
    const regularAction = action(
      { actionType: 'util', name: 'regularAction', description: 'test' },
      async () => {}
    );
    assert.strictEqual(isToolAction(regularAction), false);
  });

  it('should return false for a non-action', () => {
    assert.strictEqual(isToolAction({}), false);
    assert.strictEqual(isToolAction('tool'), false);
    assert.strictEqual(isToolAction(123), false);
  });
});

describe('defineTool', () => {
  let registry = new Registry();
  registry.apiStability = 'beta';
  afterEach(() => {
    registry = new Registry();
    registry.apiStability = 'beta';
  });

  describe('.respond()', () => {
    it('constructs a ToolResponsePart', () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test' },
        async () => {}
      );
      assert.deepStrictEqual(
        t.respond({ toolRequest: { name: 'test', input: {} } }, 'output'),
        {
          toolResponse: {
            name: 'test',
            output: 'output',
          },
          metadata: {
            interruptResponse: true,
          },
        }
      );
    });

    it('includes metadata', () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test' },
        async () => {}
      );
      assert.deepStrictEqual(
        t.respond({ toolRequest: { name: 'test', input: {} } }, 'output', {
          metadata: { extra: 'data' },
        }),
        {
          toolResponse: {
            name: 'test',
            output: 'output',
          },
          metadata: {
            interruptResponse: { extra: 'data' },
          },
        }
      );
    });

    it('validates schema', () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test', outputSchema: z.number() },
        async (input, { interrupt }) => interrupt()
      );
      assert.throws(
        () => {
          t.respond(
            { toolRequest: { name: 'test', input: {} } },
            'not_a_number' as any
          );
        },
        { name: 'GenkitError', status: 'INVALID_ARGUMENT' }
      );

      assert.deepStrictEqual(
        t.respond({ toolRequest: { name: 'test', input: {} } }, 55),
        {
          toolResponse: {
            name: 'test',
            output: 55,
          },
          metadata: {
            interruptResponse: true,
          },
        }
      );
    });
  });

  describe('.restart()', () => {
    it('constructs a ToolRequestPart', () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test' },
        async () => {}
      );
      assert.deepStrictEqual(
        t.restart({ toolRequest: { name: 'test', input: {} } }),
        {
          toolRequest: {
            name: 'test',
            input: {},
          },
          metadata: {
            resumed: true,
          },
        }
      );
    });

    it('includes metadata', () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test' },
        async () => {}
      );
      assert.deepStrictEqual(
        t.restart(
          { toolRequest: { name: 'test', input: {} } },
          { extra: 'data' }
        ),
        {
          toolRequest: {
            name: 'test',
            input: {},
          },
          metadata: {
            resumed: { extra: 'data' },
          },
        }
      );
    });

    it('validates schema', () => {
      const t = defineTool(
        registry,
        { name: 'test', description: 'test', inputSchema: z.number() },
        async (input, { interrupt }) => interrupt()
      );
      assert.throws(
        () => {
          t.restart({ toolRequest: { name: 'test', input: {} } }, undefined, {
            replaceInput: 'not_a_number' as any,
          });
        },
        { name: 'GenkitError', status: 'INVALID_ARGUMENT' }
      );

      assert.deepStrictEqual(
        t.restart({ toolRequest: { name: 'test', input: {} } }, undefined, {
          replaceInput: 55,
        }),
        {
          toolRequest: {
            name: 'test',
            input: 55,
          },
          metadata: {
            resumed: true,
            replacedInput: {},
          },
        }
      );
    });
  });

  it('should preserve metadata.tool properties on non-multipart tools', () => {
    const registered = defineTool(
      registry,
      {
        name: 'test_restartable',
        description: 'test',
        metadata: { tool: { restartable: false } },
      },
      async () => {}
    );
    assert.strictEqual(registered.__action.metadata.tool.restartable, false);
    assert.strictEqual(registered.__action.metadata.type, 'tool.v2');

    const dynamic = tool({
      name: 'dynamic_restartable',
      description: 'test',
      metadata: { tool: { restartable: false, custom: 'val' } },
    });
    assert.strictEqual(dynamic.__action.metadata.tool.restartable, false);
    assert.strictEqual(dynamic.__action.metadata.tool.custom, 'val');
    assert.strictEqual(dynamic.__action.metadata.type, 'tool.v2');
  });

  it('should register a regular tool only as tool.v2', async () => {
    const t = defineTool(
      registry,
      { name: 'test', description: 'test' },
      async () => {}
    );
    assert.strictEqual(await registry.lookupAction('/tool.v2/test'), t);
    assert.equal(await registry.lookupAction('/tool/test'), undefined);
  });

  it('should only register a multipart tool as tool.v2', async () => {
    defineTool(
      registry,
      { name: 'test', description: 'test', multipart: true },
      async () => ({})
    );
    assert.ok(await registry.lookupAction('/tool.v2/test'));
    assert.equal(await registry.lookupAction('/tool/test'), undefined);
  });

  it('should only register an interrupt as tool.v2', async () => {
    defineInterrupt(registry, { name: 'ask', description: 'ask' });
    assert.ok(await registry.lookupAction('/tool.v2/ask'));
    assert.equal(await registry.lookupAction('/tool/ask'), undefined);
  });

  it('should wrap a regular tool result as the tool response output', async () => {
    const t = defineTool(
      registry,
      { name: 'test', description: 'test' },
      async () => 'foo'
    );
    assert.deepStrictEqual(await t({}), { output: 'foo' });
  });

  it('tolerates a multipart tool that returns nothing', async () => {
    const t = defineTool(
      registry,
      { name: 'voidMultipart', description: 'test', multipart: true },
      (async () => {}) as unknown as MultipartToolFn<GenkitSchema, GenkitSchema>
    );
    assert.deepStrictEqual(await t({}), {});
  });

  it('advertises the declared output schema, not the envelope', async () => {
    const t = defineTool(
      registry,
      {
        name: 'typed',
        description: 'test',
        multipart: true,
        outputSchema: z.object({ title: z.string() }),
      },
      async () => ({ output: { title: 'x' } })
    );
    const def = toToolDefinition(t);
    assert.deepStrictEqual(def.outputSchema?.properties, {
      title: { type: 'string' },
    });
    assert.strictEqual(t.__action.outputSchema, undefined);
  });

  it('types the tool response output by the output schema', async () => {
    const t = defineTool(
      registry,
      {
        name: 'typedOutput',
        description: 'test',
        inputSchema: z.object({ city: z.string() }),
        outputSchema: z.object({ temp: z.number() }),
      },
      async () => ({ temp: 21 })
    );
    const r = await t({ city: 'Paris' });
    const temp: number | undefined = r.output?.temp;
    assert.strictEqual(temp, 21);
    // @ts-expect-error output is typed, not any
    const wrong: string | undefined = r.output?.temp;
    assert.ok(wrong !== undefined);
  });
});

describe('respondTool', () => {
  it('constructs a ToolResponsePart standalone', () => {
    const interrupt = { toolRequest: { name: 'test', input: {} } };
    assert.deepStrictEqual(respondTool(interrupt, 'output'), {
      toolResponse: {
        name: 'test',
        output: 'output',
      },
      metadata: {
        interruptResponse: true,
      },
    });
  });

  it('includes metadata standalone', () => {
    const interrupt = { toolRequest: { name: 'test', input: {} } };
    assert.deepStrictEqual(
      respondTool(interrupt, 'output', { metadata: { extra: 'data' } }),
      {
        toolResponse: {
          name: 'test',
          output: 'output',
        },
        metadata: {
          interruptResponse: { extra: 'data' },
        },
      }
    );
  });
});

describe('restartTool', () => {
  it('constructs a ToolRequestPart standalone', () => {
    const interrupt = { toolRequest: { name: 'test', input: {} } };
    assert.deepStrictEqual(restartTool(interrupt), {
      toolRequest: {
        name: 'test',
        input: {},
      },
      metadata: {
        resumed: true,
      },
    });
  });

  it('allows replacing input standalone', () => {
    const interrupt = { toolRequest: { name: 'test', input: {} } };
    assert.deepStrictEqual(
      restartTool(interrupt, undefined, { replaceInput: 'new' }),
      {
        toolRequest: {
          name: 'test',
          input: 'new',
        },
        metadata: {
          resumed: true,
          replacedInput: {},
        },
      }
    );
  });
});

describe('resolveTools', () => {
  it('rejects prompts', async () => {
    const registry = new Registry();
    const prompt = action(
      { actionType: 'prompt', name: 'myPrompt' },
      async () => ({ messages: [] })
    );
    registry.registerAction('prompt', prompt);
    await assert.rejects(
      resolveTools(registry, [prompt]),
      /cannot be used as a tool/
    );
    await assert.rejects(
      resolveTools(registry, ['/prompt/myPrompt']),
      /cannot be used as a tool/
    );
  });
});
