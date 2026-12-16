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
import { readFileSync } from 'fs';
import { beforeEach, describe, it } from 'node:test';
import { parse } from 'yaml';
import {
  defineGenerateAction,
  type GenerateAction,
} from '../../../src/ai/generate/action.js';
import { generateMiddleware } from '../../../src/ai/generate/middleware.js';
import {
  GenerateActionOptionsSchema,
  GenerateResponseChunkSchema,
  GenerateResponseSchema,
  type GenerateResponseChunkData,
} from '../../../src/ai/model.js';
import { defineTool, tool } from '../../../src/ai/tool.js';
import { stripUndefinedProps, z } from '../../../src/core/index.js';
import { initNodeFeatures } from '../../../src/core/node.js';
import { Registry } from '../../../src/core/registry.js';
import { defineProgrammableModel, type ProgrammableModel } from '../helpers.js';

initNodeFeatures();

const SpecSuiteSchema = z
  .object({
    tests: z.array(
      z
        .object({
          name: z.string(),
          input: GenerateActionOptionsSchema,
          streamChunks: z
            .array(z.array(GenerateResponseChunkSchema))
            .optional(),
          modelResponses: z.array(GenerateResponseSchema),
          expectResponse: GenerateResponseSchema.optional(),
          stream: z.boolean().optional(),
          expectChunks: z.array(GenerateResponseChunkSchema).optional(),
        })
        .strict()
    ),
  })
  .strict();

describe('spec', () => {
  let registry: Registry;
  let pm: ProgrammableModel;

  beforeEach(() => {
    registry = new Registry();
    defineGenerateAction(registry);
    pm = defineProgrammableModel(registry);
    defineTool(
      registry,
      { name: 'testTool', description: 'description' },
      async () => 'tool called'
    );
  });

  SpecSuiteSchema.parse(
    parse(readFileSync('../../tests/specs/generate.yaml', 'utf-8'))
  ).tests.forEach((test) => {
    it(test.name, async () => {
      if (test.modelResponses || test.streamChunks) {
        let reqCounter = 0;
        pm.handleResponse = async (req, sc) => {
          if (test.streamChunks && sc) {
            test.streamChunks[reqCounter].forEach(sc);
          }
          return test.modelResponses?.[reqCounter++]!;
        };
      }
      const action = (await registry.lookupAction(
        '/util/generate'
      )) as GenerateAction;

      // Patch the expected response to include key for tools if needed,
      // as the yaml file shouldn't be updated until all languages support it.
      if (test.expectResponse?.request?.tools) {
        test.expectResponse.request.tools =
          test.expectResponse.request.tools.map((t: any) => ({
            ...t,
            key: `/tool.v2/${t.name}`,
          }));
      }
      // The shared spec still expects the deprecated response `custom`, which
      // the JS response no longer has. Drop it here until all languages have
      // removed it and the yaml file can be updated.
      if (test.expectResponse) {
        Reflect.deleteProperty(test.expectResponse, 'custom');
      }

      if (test.stream) {
        const { output, stream } = action.stream(test.input);

        const chunks = [] as GenerateResponseChunkData[];
        for await (const chunk of stream) {
          chunks.push(stripUndefinedProps(chunk));
        }

        assert.deepStrictEqual(chunks, test.expectChunks);

        assert.deepStrictEqual(
          stripUndefinedProps(await output),
          test.expectResponse
        );
      } else {
        const response = await action(test.input);

        assert.deepStrictEqual(
          stripUndefinedProps(response),
          test.expectResponse
        );
      }
    });
  });
});

describe('generateAction middleware injection', () => {
  let registry: Registry;
  let pm: ProgrammableModel;

  beforeEach(() => {
    registry = new Registry();
    defineGenerateAction(registry);
    pm = defineProgrammableModel(registry);
  });

  it('supports injecting tools through middleware definitions directly via action route', async () => {
    const injectedTool = tool(
      {
        name: 'injectedTool',
        description: 'desc',
        inputSchema: z.object({ arg: z.string() }),
      },
      async (input) => `Result: ${input.arg}`
    );

    let toolsSeen = false;
    pm.handleResponse = async (req) => {
      if (req.tools?.find((t) => t.name === 'injectedTool')) {
        toolsSeen = true;
      }
      return {
        message: { role: 'model', content: [{ text: 'done' }] },
        finishReason: 'stop',
      } as any;
    };

    const dummyMw = generateMiddleware({ name: 'dummyMw' }, () => ({
      tools: [injectedTool],
    }));

    const action = await registry.lookupAction('/util/generate');
    await action({
      model: 'programmableModel',
      messages: [{ role: 'user', content: [{ text: 'test' }] }],
      use: [dummyMw()],
    } as any);

    assert.ok(
      toolsSeen,
      'Tool was not successfully passed to the model from action generated route.'
    );
  });

  it('forwards abortSignal to generateActionImpl and skips model calls when aborted', async () => {
    let modelCalls = 0;
    pm.handleResponse = async () => {
      modelCalls++;
      return {
        message: { role: 'model', content: [{ text: 'unreachable' }] },
        finishReason: 'stop',
      } as any;
    };

    const action = (await registry.lookupAction(
      '/util/generate'
    )) as GenerateAction;
    const controller = new AbortController();
    controller.abort(new Error('cancelled'));

    const { result: runResult } = await action.run(
      {
        model: 'programmableModel',
        messages: [{ role: 'user', content: [{ text: 'test' }] }],
      },
      { abortSignal: controller.signal }
    );
    assert.strictEqual(runResult.finishReason, 'aborted');
    assert.strictEqual(runResult.error?.status, 'CANCELLED');
    assert.strictEqual(runResult.error?.message, 'cancelled');
    assert.strictEqual(modelCalls, 0);

    const { output } = action.stream(
      {
        model: 'programmableModel',
        messages: [{ role: 'user', content: [{ text: 'test' }] }],
      },
      { abortSignal: controller.signal }
    );
    const streamResult = await output;
    assert.strictEqual(streamResult.finishReason, 'aborted');
    assert.strictEqual(streamResult.error?.status, 'CANCELLED');
    assert.strictEqual(streamResult.error?.message, 'cancelled');
    assert.strictEqual(modelCalls, 0);
  });
});
