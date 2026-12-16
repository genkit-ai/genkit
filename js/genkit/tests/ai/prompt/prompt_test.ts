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
import type { GenerateOptions } from '../../../src/ai/index.js';
import { defineModel } from '../../../src/ai/model.js';
import {
  definePrompt,
  type PromptConfig,
  type PromptGenerateOptions,
} from '../../../src/ai/prompt.js';
import { Session } from '../../../src/ai/session.js';
import { defineTool } from '../../../src/ai/tool.js';
import {
  GenkitError,
  runWithContext,
  z,
  type ActionContext,
} from '../../../src/core/index.js';
import { initNodeFeatures } from '../../../src/core/node.js';
import { Registry } from '../../../src/core/registry.js';
import { toJsonSchema } from '../../../src/core/schema.js';
import {
  configureInstrumentation,
  resetInstrumentation,
} from '../../../src/core/tracing.js';
import { TestInstrumentation } from '../../core/utils.js';
import { defineEchoModel } from '../helpers.js';

initNodeFeatures();

describe('prompt', () => {
  let registry: Registry;

  beforeEach(() => {
    registry = new Registry();

    defineEchoModel(registry);
    defineTool(
      registry,
      {
        name: 'toolA',
        description: 'toolA descr',
      },
      async () => 'a'
    );

    // Define a special model to test AbortSignal preservation
    defineModel(
      registry,
      {
        name: 'abortTestModel',
      },
      async (request, opts) => {
        // Store the abortSignal for verification
        (defineModel as any).__test__lastAbortSignal = opts.abortSignal;
        return {
          message: {
            role: 'model',
            content: [{ text: 'AbortSignal preserved correctly' }],
          },
          finishReason: 'stop',
        };
      }
    );
  });

  let basicTests: {
    name: string;
    prompt: PromptConfig;
    input?: any;
    inputOptions?: PromptGenerateOptions;
    wantTextOutput?: string;
    wantRendered?: GenerateOptions;
    state?: any;
    only?: boolean;
    context?: ActionContext;
  }[] = [
    {
      name: 'renders user prompt',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: 'hello {{name}} ({{@state.name}})',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: hello foo (bar); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [{ content: [{ text: 'hello foo (bar)' }], role: 'user' }],
        model: 'echoModel',
      },
    },
    {
      name: 'renders user prompt with context',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: 'hello {{name}} ({{@state.name}}, {{@auth.email}})',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      context: { auth: { email: 'a@b.c' } },
      wantTextOutput:
        'Echo: hello foo (bar, a@b.c); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { content: [{ text: 'hello foo (bar, a@b.c)' }], role: 'user' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders user prompt with explicit messages override',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: 'hello {{name}} ({{@state.name}})',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: {
        config: { temperature: 11 },
        messages: [
          {
            role: 'user',
            content: [{ text: 'hi' }],
          },
          {
            role: 'model',
            content: [{ text: 'bye' }],
          },
        ],
      },
      wantTextOutput:
        'Echo: hi,bye,hello foo (bar); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'user', content: [{ text: 'hi' }] },
          { content: [{ text: 'bye' }], role: 'model' },
          { content: [{ text: 'hello foo (bar)' }], role: 'user' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders messages prompt with explicit messages override',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        messages: 'hello {{name}} ({{@state.name}})',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: {
        config: { temperature: 11 },
        messages: [
          {
            role: 'user',
            content: [{ text: 'hi' }],
          },
          {
            role: 'model',
            content: [{ text: 'bye' }],
          },
        ],
      },
      wantTextOutput:
        'Echo: hi,bye,hello foo (bar); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'user', content: [{ text: 'hi' }] },
          { content: [{ text: 'bye' }], role: 'model' },
          { content: [{ text: 'hello foo (bar)' }], role: 'user' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders messages {{history}} prompt with explicit messages override',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        messages: 'hello {{name}} ({{@state.name}}){{history}}',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: {
        config: { temperature: 11 },
        messages: [
          {
            role: 'user',
            content: [{ text: 'hi' }],
          },
          {
            role: 'model',
            content: [{ text: 'bye' }],
          },
        ],
      },
      wantTextOutput:
        'Echo: hello foo (bar),hi,bye; config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { content: [{ text: 'hello foo (bar)' }], role: 'user' },
          {
            role: 'user',
            content: [{ text: 'hi' }],
            metadata: { purpose: 'history' },
          },
          {
            content: [{ text: 'bye' }],
            role: 'model',
            metadata: { purpose: 'history' },
          },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders user prompt from function',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: async (input, { state }) => {
          return `hello ${input.name} (${state.name})`;
        },
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: hello foo (bar); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [{ content: [{ text: 'hello foo (bar)' }], role: 'user' }],
        model: 'echoModel',
      },
    },
    {
      name: 'renders user prompt from function with context',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: async (input, { state, context }) => {
          return `hello ${input.name} (${state.name}, ${context.auth?.email})`;
        },
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      context: { auth: { email: 'a@b.c' } },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: hello foo (bar, a@b.c); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { content: [{ text: 'hello foo (bar, a@b.c)' }], role: 'user' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders user prompt from function with context as render option',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: async (input, { state, context }) => {
          return `hello ${input.name} (${state.name}, ${context.auth?.email})`;
        },
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: {
        config: { temperature: 11 },
        context: { auth: { email: 'a@b.c' } },
      },
      wantTextOutput:
        'Echo: hello foo (bar, a@b.c); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        context: {
          auth: {
            email: 'a@b.c',
          },
        },
        messages: [
          { content: [{ text: 'hello foo (bar, a@b.c)' }], role: 'user' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders system prompt',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        system: 'hello {{name}} ({{@state.name}})',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: hello foo (bar); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [{ content: [{ text: 'hello foo (bar)' }], role: 'system' }],
        model: 'echoModel',
      },
    },
    {
      name: 'renders system prompt with context',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        system: 'hello {{name}} ({{@state.name}}, {{@auth.email}})',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      context: { auth: { email: 'a@b.c' } },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: hello foo (bar, a@b.c); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { content: [{ text: 'hello foo (bar, a@b.c)' }], role: 'system' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders system prompt with context as render option',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        system: 'hello {{name}} ({{@state.name}}, {{@auth.email}})',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: {
        config: { temperature: 11 },
        context: { auth: { email: 'a@b.c' } },
      },
      wantTextOutput:
        'Echo: system: hello foo (bar, a@b.c); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        context: { auth: { email: 'a@b.c' } },
        messages: [
          { content: [{ text: 'hello foo (bar, a@b.c)' }], role: 'system' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders system prompt from a function',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        system: async (input, { state }) => {
          return `hello ${input.name} (${state.name})`;
        },
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: hello foo (bar); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [{ content: [{ text: 'hello foo (bar)' }], role: 'system' }],
        model: 'echoModel',
      },
    },
    {
      name: 'renders system prompt from a function with context',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        system: async (input, { state, context }) => {
          return `hello ${input.name} (${state.name}, ${context.auth?.email})`;
        },
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      context: { auth: { email: 'a@b.c' } },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: hello foo (bar, a@b.c); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { content: [{ text: 'hello foo (bar, a@b.c)' }], role: 'system' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders system prompt from a function with context as render option',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        system: async (input, { state, context }) => {
          return `hello ${input.name} (${state.name}, ${context.auth?.email})`;
        },
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: {
        config: { temperature: 11 },
        context: { auth: { email: 'a@b.c' } },
      },
      wantTextOutput:
        'Echo: system: hello foo (bar, a@b.c); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        context: { auth: { email: 'a@b.c' } },
        messages: [
          { content: [{ text: 'hello foo (bar, a@b.c)' }], role: 'system' },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders messages from template',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        messages:
          '{{role "system"}}system {{name}}{{role "user"}}user {{@state.name}}',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: system foo,user bar; config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'system', content: [{ text: 'system foo' }] },
          { role: 'user', content: [{ text: 'user bar' }] },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders messages from template with context',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        messages:
          '{{role "system"}}system {{name}}{{role "user"}}user {{@state.name}}, {{@auth.email}}',
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      context: { auth: { email: 'a@b.c' } },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: system foo,user bar, a@b.c; config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'system', content: [{ text: 'system foo' }] },
          { role: 'user', content: [{ text: 'user bar, a@b.c' }] },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders messages',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        messages: [
          { role: 'system', content: [{ text: 'system instructions' }] },
          { role: 'user', content: [{ text: 'user instructions' }] },
        ],
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: system instructions,user instructions; config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'system', content: [{ text: 'system instructions' }] },
          { role: 'user', content: [{ text: 'user instructions' }] },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders messages from function',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        messages: async (input, { state }) => [
          { role: 'system', content: [{ text: `system ${input.name}` }] },
          { role: 'user', content: [{ text: `user ${state.name}` }] },
        ],
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: system foo,user bar; config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'system', content: [{ text: 'system foo' }] },
          { role: 'user', content: [{ text: 'user bar' }] },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders messages from function with context',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        messages: async (input, { state, context }) => [
          { role: 'system', content: [{ text: `system ${input.name}` }] },
          {
            role: 'user',
            content: [{ text: `user ${state.name}, ${context.auth?.email}` }],
          },
        ],
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      context: { auth: { email: 'a@b.c' } },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: system foo,user bar, a@b.c; config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'system', content: [{ text: 'system foo' }] },
          { role: 'user', content: [{ text: 'user bar, a@b.c' }] },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'renders system, message and prompt in the same order',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: 'hi {{@state.name}}',
        system: 'hi {{name}}',
        messages: [
          { role: 'user', content: [{ text: `hi` }] },
          { role: 'model', content: [{ text: `bye` }] },
        ],
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: system: hi foo,hi,bye,hi bar; config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [
          { role: 'system', content: [{ text: 'hi foo' }] },
          { role: 'user', content: [{ text: 'hi' }] },
          { role: 'model', content: [{ text: 'bye' }] },
          { role: 'user', content: [{ text: 'hi bar' }] },
        ],
        model: 'echoModel',
      },
    },
    {
      name: 'includes tools',
      prompt: {
        model: 'echoModel',
        name: 'prompt1',
        config: { banana: 'ripe' },
        input: { schema: z.object({ name: z.string() }) },
        prompt: 'hello {{name}} ({{@state.name}})',
        tools: ['toolA'],
      },
      input: { name: 'foo' },
      state: { name: 'bar' },
      inputOptions: { config: { temperature: 11 } },
      wantTextOutput:
        'Echo: hello foo (bar); config: {"banana":"ripe","temperature":11}',
      wantRendered: {
        config: {
          banana: 'ripe',
          temperature: 11,
        },
        messages: [{ content: [{ text: 'hello foo (bar)' }], role: 'user' }],
        model: 'echoModel',
        tools: ['toolA'],
      },
    },
  ];

  basicTests = basicTests.find((t) => t.only)
    ? basicTests.filter((t) => t.only)
    : basicTests;

  for (const test of basicTests) {
    it(test.name, async () => {
      let session: Session | undefined;
      if (test.state) {
        session = new Session({ custom: test.state } as any);
      }
      const p = definePrompt(registry, test.prompt);

      const sessionFn = () =>
        session
          ? session.run(() => p(test.input, test.inputOptions))
          : p(test.input, test.inputOptions);

      const { text } = await runWithContext(test.context, sessionFn);

      assert.strictEqual(text, test.wantTextOutput);

      const sessionRenderFn = () =>
        session
          ? session.run(() => p.render(test.input, test.inputOptions))
          : p.render(test.input, test.inputOptions);

      assert.deepStrictEqual(
        stripUndefined(await runWithContext(test.context, sessionRenderFn)),
        test.wantRendered
      );
    });
  }

  it('parses input with the schema on direct calls and via the action', async () => {
    const greet = definePrompt(registry, {
      name: 'greetParsed',
      model: 'echoModel',
      input: {
        schema: z.object({
          name: z.string().trim(),
          style: z.string().default('casual'),
        }),
      },
      prompt: 'Greet {{name}} in a {{style}} way',
    });
    const want = [{ text: 'Greet Pavel in a casual way' }];

    const rendered = await greet.render({ name: ' Pavel ' });
    assert.deepStrictEqual(rendered.messages?.[0].content, want);

    const action = await registry.lookupAction('/prompt/greetParsed');
    const request = await action({ name: ' Pavel ' });
    assert.deepStrictEqual(request.messages[0].content, want);

    await assert.rejects(
      greet.render({ name: 1 } as never),
      /Schema validation failed/
    );
  });

  it('rejects the removed docs option', async () => {
    const docs = [{ content: [{ text: 'Paris is the capital of France.' }] }];
    // Config built in a variable skips the excess property check.
    const config = { name: 'withDocs', model: 'echoModel', prompt: 'hi', docs };
    assert.throws(
      () => definePrompt(registry, config),
      (e: GenkitError) => {
        assert.strictEqual(e.status, 'INVALID_ARGUMENT');
        assert.match(
          e.message,
          /'docs' is no longer supported in definePrompt/
        );
        return true;
      }
    );

    // Call-time options reach generate, which rejects them too.
    const prompt = definePrompt(registry, {
      name: 'callTimeDocs',
      model: 'echoModel',
      prompt: 'hi',
    });
    const callOptions = { config: { temperature: 0.5 }, docs };
    await assert.rejects(prompt({}, callOptions), (e: GenkitError) => {
      assert.strictEqual(e.status, 'INVALID_ARGUMENT');
      assert.match(e.message, /'docs' is no longer supported in generate/);
      return true;
    });
  });

  it('metadata is correctly populated', async () => {
    definePrompt(registry, {
      name: 'metadataTest',
      model: 'echoModel',
      tools: ['toolA'],
      toolChoice: 'auto',
      use: ['myMiddleware'],
      prompt: 'hello',
    });

    const action = await registry.lookupAction('/prompt/metadataTest');
    const metadata = (action as any).__action.metadata.prompt;
    assert.deepStrictEqual(metadata.tools, ['toolA']);
    assert.strictEqual(metadata.toolChoice, 'auto');
    assert.deepStrictEqual(metadata.use, [{ name: 'myMiddleware' }]);
  });

  it('respects output schema in the definition', async () => {
    const schema1 = z.object({
      puppyName: z.string().describe('A cute name for a puppy'),
    });
    const prompt1 = definePrompt(registry, {
      name: 'prompt1',
      input: { schema: z.string().describe('Dog breed') },
      output: {
        format: 'json',
        schema: schema1,
      },
      messages: (breed) => {
        return [
          {
            role: 'user',
            content: [{ text: `Pick a name for a ${breed} puppy` }],
          },
        ];
      },
    });
    const generateRequest = await prompt1.render('poodle', {
      model: 'geminiPro',
    });
    assert.deepStrictEqual(
      toJsonSchema({ schema: generateRequest.output?.schema }),
      toJsonSchema({ schema: schema1 })
    );
  });

  it('preserves AbortSignal objects through the rendering pipeline', async () => {
    // Test AbortSignal.timeout()
    const timeoutSignal = AbortSignal.timeout(1000);
    const prompt = definePrompt(registry, {
      name: 'abortTestPrompt',
      model: 'abortTestModel',
      prompt: 'test message',
    });

    const rendered = await prompt.render(undefined, {
      abortSignal: timeoutSignal,
    });

    // Verify the AbortSignal is preserved in the rendered options
    assert.ok(rendered.abortSignal, 'AbortSignal should be preserved');
    assert.strictEqual(
      rendered.abortSignal,
      timeoutSignal,
      'Should be the exact same AbortSignal instance'
    );
    assert.ok(
      rendered.abortSignal instanceof AbortSignal,
      'Should be an AbortSignal instance'
    );

    // Test manual AbortController
    const controller = new AbortController();
    const rendered2 = await prompt.render(undefined, {
      abortSignal: controller.signal,
    });

    assert.ok(rendered2.abortSignal, 'Manual AbortSignal should be preserved');
    assert.strictEqual(
      rendered2.abortSignal,
      controller.signal,
      'Should be the exact same manual AbortSignal instance'
    );
    assert.ok(
      rendered2.abortSignal instanceof AbortSignal,
      'Manual AbortSignal should be an AbortSignal instance'
    );
  });

  it('marks the prompt span failed when generation returns an error', async () => {
    defineModel(registry, { name: 'censor' }, async () => ({
      finishReason: 'blocked',
      finishMessage: 'safety',
    }));
    const prompt = definePrompt(registry, {
      name: 'blockedPrompt',
      model: 'censor',
      prompt: 'go',
    });
    const recorder = new TestInstrumentation();
    configureInstrumentation(recorder);
    try {
      const res = await prompt();
      assert.strictEqual(res.finishReason, 'blocked');
      const promptSpan = recorder.exportedSpans.find(
        (s) => s.attributes['genkit:type'] === 'dotprompt'
      );
      assert.ok(promptSpan, 'expected dotprompt span');
      assert.strictEqual(promptSpan.attributes['genkit:state'], 'error');
      assert.strictEqual(promptSpan.status, 'error');
    } finally {
      resetInstrumentation();
    }
  });

  it('forwards failOnToolError from prompt config and call options', async () => {
    const prompt = definePrompt(registry, {
      name: 'strictPrompt',
      model: 'echoModel',
      prompt: 'go',
      failOnToolError: true,
    });
    const rendered = await prompt.render();
    assert.strictEqual(rendered.failOnToolError, true);

    const overridden = await prompt.render(undefined, {
      failOnToolError: false,
    });
    assert.strictEqual(overridden.failOnToolError, false);
  });

  describe('plain text templates', () => {
    // Stands in for a runtime that disallows code generation from strings.
    // Handlebars compiles on first render, so that is where it throws.
    function disallowCodegen() {
      registry.dotprompt.compile = async () => {
        const render = async () => {
          throw new EvalError('Code generation from strings disallowed');
        };
        return Object.assign(render, { prompt: { template: '' } });
      };
    }

    it('renders plain system and prompt text without the compiler', async () => {
      disallowCodegen();
      const prompt = definePrompt(registry, {
        name: 'plain',
        model: 'echoModel',
        system: '  Reply terse.\n',
        prompt: 'Say hi.',
      });

      const rendered = await prompt.render();
      assert.deepStrictEqual(rendered.messages, [
        { role: 'system', content: [{ text: '  Reply terse.\n' }] },
        { role: 'user', content: [{ text: 'Say hi.' }] },
      ]);
    });

    it('renders plain text the same way the compiler does', async () => {
      const config = {
        model: 'echoModel',
        system: '  Line one.\n\nLine two with a { brace } and a - dash.\n',
        prompt: '\tSay hi.  ',
      };
      const viaShortcut = await definePrompt(registry, {
        name: 'viaShortcut',
        ...config,
      }).render();
      // A mid-word comment forces the compiler path and renders to nothing.
      const viaCompiler = await definePrompt(registry, {
        name: 'viaCompiler',
        ...config,
        system: config.system.replace('Line', 'Li{{! }}ne'),
        prompt: config.prompt.replace('Say', 'Sa{{! }}y'),
      }).render();

      assert.deepStrictEqual(viaShortcut.messages, viaCompiler.messages);
    });

    it('treats Markdown rules as plain text', async () => {
      disallowCodegen();
      for (const text of [
        'Rules:\n\n---\n\nBe nice.\n\n---\n\nEnd',
        '| a |\n| --- |\n| 1 |',
      ]) {
        const prompt = definePrompt(registry, {
          name: `markdown-${text.length}`,
          model: 'echoModel',
          prompt: text,
        });
        assert.deepStrictEqual((await prompt.render()).messages, [
          { role: 'user', content: [{ text }] },
        ]);
      }
    });

    it('explains the failure for text that needs the compiler', async () => {
      disallowCodegen();
      for (const text of [
        'Hi {{name}}.',
        '---\nmodel: echoModel\n---\nHi.',
        // Frontmatter may follow comment lines.
        '# header\n---\nmodel: echoModel\n---\nHi.',
        '   ',
      ]) {
        const prompt = definePrompt(registry, {
          name: `compiled-${text.length}`,
          model: 'echoModel',
          prompt: text,
        });
        await assert.rejects(
          prompt.render({ name: 'x' }),
          (e: unknown) =>
            e instanceof GenkitError &&
            e.status === 'FAILED_PRECONDITION' &&
            /compiled at runtime/.test(e.message) &&
            e.cause instanceof EvalError
        );
      }
    });
  });
});

function stripUndefined(input: any) {
  if (
    input === undefined ||
    Array.isArray(input) ||
    typeof input !== 'object'
  ) {
    return input;
  }
  const out: Record<string, any> = {};
  for (const key in input) {
    if (input[key] !== undefined) {
      out[key] = stripUndefined(input[key]);
    }
  }
  return out;
}
