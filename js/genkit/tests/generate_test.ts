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
import { beforeEach, describe, it } from 'node:test';
import {
  generateMiddleware,
  interrupt,
  modelRef,
  type GenerateResponseChunkData,
  type MessageData,
} from '../src/ai/index.js';
import { ModelAction } from '../src/ai/model.js';
import { genkit, resource, tool, type GenkitBeta } from '../src/beta.js';
import {
  GenkitError,
  Operation,
  z,
  type JSONSchema7,
} from '../src/core/index.js';
import {
  defineEchoModel,
  defineProgrammableModel,
  runAsync,
  type ProgrammableModel,
} from './helpers.js';

describe('generate', () => {
  describe('default model', () => {
    let ai: GenkitBeta;

    beforeEach(() => {
      ai = genkit({
        model: 'echoModel',
      });
      defineEchoModel(ai);
    });

    it('calls the default model', async () => {
      const response = await ai.generate({
        prompt: 'hi',
      });
      assert.strictEqual(response.text, 'Echo: hi; config: {}');
    });

    it('calls the default model with a parts prompt', async () => {
      const response = await ai.generate({ prompt: [{ text: 'hi' }] });
      assert.strictEqual(response.text, 'Echo: hi; config: {}');
    });

    it('calls the default model system', async () => {
      const response = await ai.generate({
        prompt: 'hi',
        system: 'talk like a pirate',
      });
      assert.strictEqual(
        response.text,
        'Echo: system: talk like a pirate,hi; config: {}'
      );
      assert.deepStrictEqual(response.request, {
        config: {
          version: undefined,
        },
        messages: [
          {
            role: 'system',
            content: [{ text: 'talk like a pirate' }],
          },
          {
            role: 'user',
            content: [{ text: 'hi' }],
          },
        ],
        output: {},
        tools: [],
      });
    });

    it('calls the default model with tool choice', async () => {
      const response = await ai.generate({
        prompt: 'hi',
        toolChoice: 'required',
      });
      assert.strictEqual(response.text, 'Echo: hi; config: {}');
      assert.deepStrictEqual(response.request, {
        config: {
          version: undefined,
        },
        messages: [
          {
            role: 'user',
            content: [{ text: 'hi' }],
          },
        ],
        output: {},
        tools: [],
        toolChoice: 'required',
      });
    });

    it('works with a middleware plugin', async () => {
      let middlewareExecuted = false;
      const myMiddleware = generateMiddleware(
        { name: 'myMiddleware', configSchema: z.string() },
        ({ config }) => {
          return {
            model: async (req, ctx, next) => {
              middlewareExecuted = true;
              return {
                request: req,
                finishReason: 'stop',
                message: {
                  role: 'model',
                  content: [{ text: `${config}: hi` }],
                },
              };
            },
          };
        }
      );

      const aiWithPlugin = genkit({
        model: 'echoModel',
        plugins: [myMiddleware.plugin()],
      });
      defineEchoModel(aiWithPlugin);

      const response = await aiWithPlugin.generate({
        prompt: 'hi',
        use: [myMiddleware('z-prefix')],
      });

      assert.strictEqual(response.text, 'z-prefix: hi');
      assert.strictEqual(middlewareExecuted, true);
    });

    it('streams the default model', async () => {
      const { response, stream } = ai.generateStream({ prompt: 'hi' });

      const chunks: string[] = [];
      for await (const chunk of stream) {
        chunks.push(chunk.text);
      }
      assert.strictEqual((await response).text, 'Echo: hi; config: {}');
      assert.deepStrictEqual(chunks, ['3', '2', '1']);
    });
  });

  describe('explicit model', () => {
    let ai: GenkitBeta;

    beforeEach(() => {
      ai = genkit({});
      defineEchoModel(ai);
    });

    it('calls the explicitly passed in model', async () => {
      const response = await ai.generate({
        model: 'echoModel',
        prompt: 'hi',
      });
      assert.strictEqual(response.text, 'Echo: hi; config: {}');
    });

    it('rejects on invalid model', async () => {
      const response = ai.generate({
        model: 'modelThatDoesNotExist',
        prompt: 'hi',
      });
      await assert.rejects(response, 'Model modelThatDoesNotExist not found');
    });
  });

  describe('streaming', () => {
    let ai: GenkitBeta;

    beforeEach(() => {
      ai = genkit({});
    });

    it('reports response errors on the final response', async () => {
      ai.defineModel(
        {
          name: 'blockingModel',
        },
        async (request, { sendChunk, streamingRequested }) => {
          if (streamingRequested) {
            await runAsync(() => {
              sendChunk({
                content: [
                  {
                    text: '3',
                  },
                ],
              });
            });
            await runAsync(() => {
              sendChunk({
                content: [
                  {
                    text: '2',
                  },
                ],
              });
            });
            await runAsync(() => {
              sendChunk({
                content: [
                  {
                    text: '1',
                  },
                ],
              });
            });
          }
          return await runAsync(() => ({
            message: {
              role: 'model',
              content: [],
            },
            finishReason: 'blocked',
          }));
        }
      );

      const { response, stream } = ai.generateStream({
        prompt: 'hi',
        model: 'blockingModel',
      });
      for await (const _ of stream) {
      }
      const res = await response;
      assert.strictEqual(res.finishReason, 'blocked');
      assert.strictEqual(res.error?.status, 'FAILED_PRECONDITION');
      assert.throws(() => res.throwIfError(), /blocked/i);
    });

    it('rethrows initialization errors', async () => {
      await assert.rejects(
        async () => {
          const { stream } = ai.generateStream({
            prompt: 'hi',
            model: 'modelNotFound',
          });
          for await (const _ of stream) {
          }
        },
        { status: 'NOT_FOUND' }
      );
    });

    it('passes the streaming callback to the model', async () => {
      const model = defineEchoModel(ai);
      const flow = ai.defineFlow('wrapper', async () => {
        const response = await ai.generate({
          model: model,
          prompt: 'hi',
          onChunk: console.log,
        });
        return response.text;
      });
      await flow();
      assert.ok((model as any).__test__lastStreamingRequested);
    });

    it('strips out the noop streaming callback', async () => {
      const model = defineEchoModel(ai);
      // A non-streamed flow's `sendChunk` is the noop sentinel.
      const flow = ai.defineFlow('wrapper', async (_, { sendChunk }) => {
        const response = await ai.generate({
          model: model,
          prompt: 'hi',
          onChunk: sendChunk,
        });
        return response.text;
      });
      await flow();
      assert.ok(!(model as any).__test__lastStreamingRequested);
    });
  });

  describe('config', () => {
    let ai: GenkitBeta;

    beforeEach(() => {
      ai = genkit({});
      defineEchoModel(ai);
    });

    it('takes config passed to generate', async () => {
      const response = await ai.generate({
        prompt: 'hi',
        model: 'echoModel',
        config: {
          temperature: 11,
        },
      });
      assert.strictEqual(response.text, 'Echo: hi; config: {"temperature":11}');
    });

    it('merges config from the ref', async () => {
      const response = await ai.generate({
        prompt: 'hi',
        model: modelRef({ name: 'echoModel' }).withConfig({
          version: 'abc',
        }),
        config: {
          temperature: 11,
        },
      });
      assert.strictEqual(
        response.text,
        'Echo: hi; config: {"version":"abc","temperature":11}'
      );
    });

    it('picks up the top-level version from the ref', async () => {
      const response = await ai.generate({
        prompt: 'hi',
        model: modelRef({ name: 'echoModel' }).withVersion('bcd'),
        config: {
          temperature: 11,
        },
      });
      assert.strictEqual(
        response.text,
        'Echo: hi; config: {"version":"bcd","temperature":11}'
      );
    });
  });

  describe('tools', () => {
    let ai: GenkitBeta;
    let pm: ProgrammableModel;
    let echo: ModelAction;

    beforeEach(() => {
      class Extra {
        toJSON() {
          return 'extra';
        }
      }
      ai = genkit({
        model: 'programmableModel',
        // testing with a non-serializable data in the context
        context: { something: new Extra() },
      });
      pm = defineProgrammableModel(ai);
      echo = defineEchoModel(ai);
    });

    it('call the tool', async () => {
      ai.defineTool(
        { name: 'testTool', description: 'description' },
        async () => 'tool called'
      );

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content: [
              reqCounter++ === 0
                ? {
                    toolRequest: {
                      name: 'testTool',
                      input: {},
                      ref: 'ref123',
                    },
                  }
                : { text: 'done' },
            ],
          },
        };
      };

      const { text } = await ai.generate({
        prompt: 'call the tool',
        tools: ['testTool'],
      });

      assert.strictEqual(text, 'done');
      assert.deepStrictEqual(
        pm.lastRequest,

        {
          config: {},
          messages: [
            {
              role: 'user',
              content: [{ text: 'call the tool' }],
            },
            {
              role: 'model',
              content: [
                {
                  toolRequest: {
                    input: {},
                    name: 'testTool',
                    ref: 'ref123',
                  },
                },
              ],
            },
            {
              role: 'tool',
              content: [
                {
                  toolResponse: {
                    name: 'testTool',
                    output: 'tool called',
                    ref: 'ref123',
                  },
                },
              ],
            },
          ],
          output: {},
          tools: [
            {
              description: 'description',
              inputSchema: {
                $schema: 'http://json-schema.org/draft-07/schema#',
              },
              name: 'testTool',
              outputSchema: {
                $schema: 'http://json-schema.org/draft-07/schema#',
              },
              key: '/tool.v2/testTool',
            },
          ],
        }
      );
    });

    it('call the tool with context', async () => {
      ai.defineTool(
        { name: 'testTool', description: 'description' },
        async (_, { context }) => JSON.stringify(context)
      );

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content: [
              reqCounter++ === 0
                ? {
                    toolRequest: {
                      name: 'testTool',
                      input: {},
                      ref: 'ref123',
                    },
                  }
                : { text: 'done' },
            ],
          },
        };
      };

      const { messages } = await ai.generate({
        prompt: 'call the tool',
        tools: ['testTool'],
      });

      assert.deepStrictEqual(messages[2], {
        role: 'tool',
        content: [
          {
            toolResponse: {
              name: 'testTool',
              output: '{"something":"extra"}',
              ref: 'ref123',
            },
          },
        ],
      });
    });

    it('calls the dynamic tool', async () => {
      const schema = {
        properties: {
          foo: { type: 'string' },
        },
      } as JSONSchema7;
      const dynamicTestTool1 = tool(
        {
          name: 'dynamicTestTool1',
          inputJsonSchema: schema,
          description: 'description',
        },
        async () => 'tool called 1'
      );
      const dynamicTestTool2 = tool(
        {
          name: 'dynamicTestTool2',
          inputJsonSchema: schema,
          description: 'description 2',
        },
        async () => 'tool called 2'
      );
      const dynamicMultipartTool = tool(
        {
          multipart: true,
          name: 'dynamicMultipartTool',
          inputJsonSchema: schema,
          description: 'description',
        },
        async () => {
          return {
            output: 'main output',
            content: [{ text: 'part 1' }],
          };
        }
      );

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content:
              reqCounter++ === 0
                ? [
                    {
                      toolRequest: {
                        name: 'dynamicTestTool1',
                        input: { foo: 'bar' },
                        ref: 'ref123',
                      },
                    },
                    {
                      toolRequest: {
                        name: 'dynamicTestTool2',
                        input: { foo: 'baz' },
                        ref: 'ref234',
                      },
                    },
                    {
                      toolRequest: {
                        name: 'dynamicMultipartTool',
                        input: { foo: 'baz' },
                        ref: 'ref234',
                      },
                    },
                  ]
                : [{ text: 'done' }],
          },
        };
      };

      const { text } = await ai.generate({
        prompt: 'call the tool',
        tools: [dynamicTestTool1, dynamicTestTool2, dynamicMultipartTool],
      });

      assert.strictEqual(text, 'done');
      // remove properties from outputSchema -- too verbose, not important for the test
      delete pm.lastRequest?.tools?.[2]?.outputSchema?.properties;
      assert.deepStrictEqual(pm.lastRequest, {
        config: {},
        messages: [
          {
            role: 'user',
            content: [{ text: 'call the tool' }],
          },
          {
            role: 'model',
            content: [
              {
                toolRequest: {
                  input: { foo: 'bar' },
                  name: 'dynamicTestTool1',
                  ref: 'ref123',
                },
              },
              {
                toolRequest: {
                  input: { foo: 'baz' },
                  name: 'dynamicTestTool2',
                  ref: 'ref234',
                },
              },
              {
                toolRequest: {
                  input: {
                    foo: 'baz',
                  },
                  name: 'dynamicMultipartTool',
                  ref: 'ref234',
                },
              },
            ],
          },
          {
            role: 'tool',
            content: [
              {
                toolResponse: {
                  name: 'dynamicTestTool1',
                  output: 'tool called 1',
                  ref: 'ref123',
                },
              },
              {
                toolResponse: {
                  name: 'dynamicTestTool2',
                  output: 'tool called 2',
                  ref: 'ref234',
                },
              },
              {
                toolResponse: {
                  content: [
                    {
                      text: 'part 1',
                    },
                  ],
                  name: 'dynamicMultipartTool',
                  output: 'main output',
                  ref: 'ref234',
                },
              },
            ],
          },
        ],
        output: {},
        tools: [
          {
            description: 'description',
            inputSchema: schema,
            name: 'dynamicTestTool1',
            outputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            key: '/tool.v2/dynamicTestTool1',
          },
          {
            description: 'description 2',
            inputSchema: schema,
            name: 'dynamicTestTool2',
            outputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            key: '/tool.v2/dynamicTestTool2',
          },
          {
            description: 'description',
            inputSchema: {
              properties: {
                foo: {
                  type: 'string',
                },
              },
            },
            name: 'dynamicMultipartTool',
            outputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            key: '/tool.v2/dynamicMultipartTool',
          },
        ],
      });
    });

    it('calls the dynamic resource', async () => {
      const dynamicTestResource = resource(
        {
          name: 'dynamicTestTool',
          uri: 'foo://foo',
          description: 'description',
        },
        async () => ({ content: [{ text: 'dynamic text' }] })
      );
      ai.defineResource(
        {
          name: 'regularResource',
          template: 'bar://{value}',
          description: 'description 2',
        },
        async () => ({ content: [{ text: 'regular text' }] })
      );

      const { text } = await ai.generate({
        model: 'echoModel',
        prompt: [
          { text: 'some text' },
          { resource: { uri: 'foo://foo' } },
          { resource: { uri: 'bar://bar' } },
        ],
        resources: [dynamicTestResource],
      });
      assert.strictEqual(
        text,
        'Echo: some text,dynamic text,regular text; config: {}'
      );
      assert.deepStrictEqual((echo as any).__test__lastRequest.messages, [
        {
          role: 'user',
          content: [
            { text: 'some text' },
            {
              metadata: {
                resource: {
                  uri: 'foo://foo',
                },
              },
              text: 'dynamic text',
            },
            {
              metadata: {
                resource: {
                  template: 'bar://{value}',
                  uri: 'bar://bar',
                },
              },
              text: 'regular text',
            },
          ],
        },
      ]);
    });

    it('interrupts the dynamic tool with no impl', async () => {
      const schema = {
        properties: {
          foo: { type: 'string' },
        },
      } as JSONSchema7;
      const dynamicTestTool = tool({
        name: 'dynamicTestTool',
        inputJsonSchema: schema,
        description: 'description',
      });

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content: [
              reqCounter++ === 0
                ? {
                    toolRequest: {
                      name: 'dynamicTestTool',
                      input: { foo: 'bar' },
                      ref: 'ref123',
                    },
                  }
                : { text: 'done' },
            ],
          },
        };
      };

      const response = await ai.generate({
        prompt: 'call the tool',
        tools: [dynamicTestTool],
      });

      assert.deepStrictEqual(response.interrupts, [
        {
          metadata: {
            interrupt: true,
          },
          toolRequest: {
            input: {
              foo: 'bar',
            },
            name: 'dynamicTestTool',
            ref: 'ref123',
          },
        },
      ]);
    });

    it('call the tool with output schema', async () => {
      const schema = z.object({
        foo: z.string(),
      });

      ai.defineTool(
        {
          name: 'testTool',
          description: 'description',
          inputSchema: schema,
          outputSchema: schema,
        },
        async () => {
          return {
            foo: 'bar',
          };
        }
      );

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content: [
              reqCounter++ === 0
                ? {
                    toolRequest: {
                      name: 'testTool',
                      input: { foo: 'fromTool' },
                      ref: 'ref123',
                    },
                  }
                : {
                    text: "```\n{foo: 'fromModel'}\n```",
                  },
            ],
          },
        };
      };
      const { text, output } = await ai.generate({
        output: { schema },
        prompt: 'call the tool',
        tools: ['testTool'],
      });
      assert.strictEqual(text, "```\n{foo: 'fromModel'}\n```");
      assert.deepStrictEqual(output, {
        foo: 'fromModel',
      });
    });

    it('should propagate context to the tool', async () => {
      const schema = z.object({
        foo: z.string(),
      });

      ai.defineTool(
        {
          name: 'testTool',
          description: 'description',
          inputSchema: schema,
          outputSchema: schema,
        },
        async (_, { context }) => {
          return {
            foo: `bar ${context.auth?.email}`,
          };
        }
      );

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content: [
              reqCounter++ === 0
                ? {
                    toolRequest: {
                      name: 'testTool',
                      input: { foo: 'fromTool' },
                      ref: 'ref123',
                    },
                  }
                : {
                    text: req.messages
                      .splice(-1)
                      .map((m) =>
                        m.content
                          .map(
                            (c) =>
                              c.text || JSON.stringify(c.toolResponse?.output)
                          )
                          .join()
                      )
                      .join(),
                  },
            ],
          },
        };
      };
      const { text } = await ai.generate({
        prompt: 'call the tool',
        tools: ['testTool'],
        context: { auth: { email: 'a@b.c' } },
      });
      assert.strictEqual(text, '{"foo":"bar a@b.c"}');
    });

    it('calls the multipart tool', async () => {
      const t = ai.defineTool(
        { name: 'testTool', description: 'description', multipart: true },
        async () => ({
          output: 'tool called',
          content: [{ text: 'part 1' }],
        })
      );

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content: [
              reqCounter++ === 0
                ? {
                    toolRequest: {
                      name: 'testTool',
                      input: {},
                      ref: 'ref123',
                    },
                  }
                : { text: 'done' },
            ],
          },
        };
      };

      const { text, messages } = await ai.generate({
        prompt: 'call the tool',
        tools: [t],
      });

      assert.strictEqual(text, 'done');
      assert.strictEqual(messages.length, 4);
      const toolMessage = messages[2];
      assert.strictEqual(toolMessage.role, 'tool');
      assert.deepStrictEqual(toolMessage.content, [
        {
          toolResponse: {
            name: 'testTool',
            ref: 'ref123',
            output: 'tool called',
            content: [{ text: 'part 1' }],
          },
        },
      ]);
    });

    it('streams the tool responses', async () => {
      ai.defineTool(
        { name: 'testTool', description: 'description' },
        async () => 'tool called'
      );

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        if (sc) {
          sc({
            content: [
              reqCounter === 0
                ? {
                    toolRequest: {
                      name: 'testTool',
                      input: {},
                      ref: 'ref123',
                    },
                  }
                : { text: 'done' },
            ],
          });
        }
        return {
          message: {
            role: 'model',
            content: [
              reqCounter++ === 0
                ? {
                    toolRequest: {
                      name: 'testTool',
                      input: {},
                      ref: 'ref123',
                    },
                  }
                : { text: 'done' },
            ],
          },
        };
      };

      const { stream, response } = await ai.generateStream({
        prompt: 'call the tool',
        tools: ['testTool'],
      });

      const chunks: any[] = [];
      for await (const chunk of stream) {
        chunks.push(chunk.toJSON());
      }

      assert.strictEqual((await response).text, 'done');
      assert.deepStrictEqual(chunks, [
        {
          content: [
            {
              toolRequest: {
                input: {},
                name: 'testTool',
                ref: 'ref123',
              },
            },
          ],
          index: 0,
          role: 'model',
        },
        {
          content: [
            {
              toolResponse: {
                name: 'testTool',
                output: 'tool called',
                ref: 'ref123',
              },
            },
          ],
          index: 1,
          role: 'tool',
        },
        {
          content: [{ text: 'done' }],
          index: 2,
          role: 'model',
        },
      ]);
    });

    it('reports aborted when exceeding max tool call iterations', async () => {
      ai.defineTool(
        { name: 'testTool', description: 'description' },
        async () => 'tool called'
      );

      // this will result in the tool getting called infinitely in a loop.
      pm.handleResponse = async () => {
        return {
          message: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  name: 'testTool',
                  input: {},
                  ref: 'ref123',
                },
              },
            ],
          },
        };
      };

      const res = await ai.generate({
        prompt: 'call the tool',
        tools: ['testTool'],
        maxTurns: 17,
      });
      assert.strictEqual(res.finishReason, 'aborted');
      assert.strictEqual(res.error?.status, 'ABORTED');
      assert.ok(
        res.error?.message.includes(
          'Exceeded maximum tool call iterations (17)'
        )
      );
      assert.throws(
        () => res.throwIfError(),
        /Exceeded maximum tool call iterations \(17\)/
      );
    });

    it('interrupts tool execution', async () => {
      ai.defineTool(
        { name: 'simpleTool', description: 'description' },
        async (input) => `response: ${input.name}`
      );
      ai.defineTool(
        { name: 'interruptingTool', description: 'description' },
        async (input, { interrupt }) =>
          interrupt({ confirm: 'is it a banana?' })
      );
      ai.defineTool(
        { name: 'resumableTool', description: 'description' },
        async (input, { interrupt, resumed }) => {
          if ((resumed as any)?.status === 'ok') return true;
          return interrupt();
        }
      );
      const dynamicInterrupt = interrupt({
        name: 'dynamicInterrupt',
        description: 'description',
      });

      // first response is a tool call, the subsequent responses are just text response from agent b.
      let reqCounter = 0;
      pm.handleResponse = async (req, sc) => {
        return {
          message: {
            role: 'model',
            content:
              reqCounter++ === 0
                ? [
                    {
                      text: 'reasoning',
                    },
                    {
                      toolRequest: {
                        name: 'interruptingTool',
                        input: {},
                        ref: 'ref123',
                      },
                    },
                    {
                      toolRequest: {
                        name: 'simpleTool',
                        input: { name: 'foo' },
                        ref: 'ref456',
                      },
                    },
                    {
                      toolRequest: {
                        name: 'resumableTool',
                        input: { doIt: true },
                        ref: 'ref789',
                      },
                    },
                    {
                      toolRequest: {
                        name: 'dynamicInterrupt',
                        input: { doIt: true },
                        ref: 'ref890',
                      },
                    },
                  ]
                : [{ text: 'done' }],
          },
        };
      };

      const response = await ai.generate({
        prompt: 'call the tool',
        tools: [
          'interruptingTool',
          'simpleTool',
          'resumableTool',
          dynamicInterrupt,
        ],
      });

      assert.strictEqual(reqCounter, 1);
      assert.deepStrictEqual(response.toolRequests, [
        {
          toolRequest: {
            input: {},
            name: 'interruptingTool',
            ref: 'ref123',
          },
          metadata: {
            interrupt: {
              confirm: 'is it a banana?',
            },
          },
        },
        {
          toolRequest: {
            input: {
              name: 'foo',
            },
            name: 'simpleTool',
            ref: 'ref456',
          },
          metadata: {
            pendingOutput: 'response: foo',
          },
        },
        {
          metadata: {
            interrupt: true,
          },
          toolRequest: {
            name: 'resumableTool',
            ref: 'ref789',
            input: {
              doIt: true,
            },
          },
        },
        {
          metadata: { interrupt: true },
          toolRequest: {
            input: {
              doIt: true,
            },
            name: 'dynamicInterrupt',
            ref: 'ref890',
          },
        },
      ]);
      assert.deepStrictEqual(response.message?.toJSON(), {
        role: 'model',
        content: [
          {
            text: 'reasoning',
          },
          {
            metadata: {
              interrupt: {
                confirm: 'is it a banana?',
              },
            },
            toolRequest: {
              input: {},
              name: 'interruptingTool',
              ref: 'ref123',
            },
          },
          {
            toolRequest: {
              input: {
                name: 'foo',
              },
              name: 'simpleTool',
              ref: 'ref456',
            },
            metadata: {
              pendingOutput: 'response: foo',
            },
          },
          {
            metadata: {
              interrupt: true,
            },
            toolRequest: {
              name: 'resumableTool',
              ref: 'ref789',
              input: {
                doIt: true,
              },
            },
          },
          {
            metadata: { interrupt: true },
            toolRequest: {
              input: {
                doIt: true,
              },
              name: 'dynamicInterrupt',
              ref: 'ref890',
            },
          },
        ],
      });
      assert.deepStrictEqual(pm.lastRequest, {
        config: {},
        messages: [
          {
            role: 'user',
            content: [{ text: 'call the tool' }],
          },
        ],
        output: {},
        tools: [
          {
            description: 'description',
            inputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            name: 'interruptingTool',
            outputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            key: '/tool.v2/interruptingTool',
          },
          {
            description: 'description',
            inputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            name: 'simpleTool',
            outputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            key: '/tool.v2/simpleTool',
          },
          {
            description: 'description',
            inputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            name: 'resumableTool',
            outputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            key: '/tool.v2/resumableTool',
          },
          {
            description: 'description',
            inputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            name: 'dynamicInterrupt',
            outputSchema: {
              $schema: 'http://json-schema.org/draft-07/schema#',
            },
            key: '/tool.v2/dynamicInterrupt',
          },
        ],
      });
    });

    it('can resume generation', async () => {
      const interrupter = ai.defineInterrupt({
        name: 'interrupter',
        description: 'always interrupts',
      });
      const truth = ai.defineTool(
        { name: 'truth', description: 'always returns true' },
        async () => true
      );
      const resumable = ai.defineTool(
        {
          name: 'resumable',
          description: 'interrupts unless resumed with {status: "ok"}',
        },
        async (_input, { interrupt, resumed }) => {
          console.log('RESUMABLE TOOL CALLED WITH:', resumed);
          if ((resumed as any)?.status === 'ok') return true;
          return interrupt();
        }
      );

      const messages: MessageData[] = [
        { role: 'user', content: [{ text: 'hello' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: { name: 'interrupter', input: {} },
              metadata: { interrupt: true },
            },
            {
              toolRequest: { name: 'truth', input: {} },
              metadata: { pendingOutput: true },
            },
            {
              toolRequest: { name: 'resumable', input: {} },
              metadata: { interrupt: true },
            },
          ],
        },
      ];

      const response = await ai.generate({
        model: 'echoModel',
        messages,
        tools: [interrupter, resumable, truth],
        resume: {
          respond: interrupter.respond(
            {
              toolRequest: { name: 'interrupter', input: {} },
              metadata: { interrupt: true },
            },
            23
          ),
          restart: resumable.restart(
            {
              toolRequest: { name: 'resumable', input: {} },
              metadata: { interrupt: true },
            },
            { status: 'ok' }
          ),
        },
      });

      const revisedModelMessage = response.messages.at(-3);
      const toolMessage = response.messages.at(-2);

      assert.deepStrictEqual(
        revisedModelMessage?.content,
        [
          {
            metadata: {
              resolvedInterrupt: true,
            },
            toolRequest: {
              input: {},
              name: 'interrupter',
            },
          },
          {
            metadata: {},
            toolRequest: {
              input: {},
              name: 'truth',
            },
          },
          {
            metadata: {
              resolvedInterrupt: true,
            },
            toolRequest: {
              input: {},
              name: 'resumable',
            },
          },
        ],
        'resuming amends the model message to resolve interrupts'
      );
      assert.deepStrictEqual(
        toolMessage?.content,
        [
          {
            metadata: {
              interruptResponse: true,
            },
            toolResponse: {
              name: 'interrupter',
              output: 23,
            },
          },
          {
            metadata: {
              source: 'pending',
            },
            toolResponse: {
              name: 'truth',
              output: true,
            },
          },
          {
            toolResponse: {
              name: 'resumable',
              output: true,
            },
          },
        ],
        'resuming generates a tool message containing all expected responses'
      );
    });

    it('streams a generated tool message when resumed', async () => {
      pm.handleResponse = async (request, sendChunk) => {
        sendChunk?.({
          role: 'model',
          index: 0,
          content: [{ text: 'final response' }],
        });
        return {
          message: { role: 'model', content: [{ text: 'final response' }] },
        };
      };

      const chunks: GenerateResponseChunkData[] = [];
      await ai.generate({
        onChunk: (chunk) => chunks.push(chunk.toJSON()),
        messages: [
          { role: 'user', content: [{ text: 'use the doThing tool' }] },
          {
            role: 'model',
            content: [
              {
                toolRequest: { name: 'doThing', input: {} },
                metadata: { interrupt: true },
              },
            ],
          },
        ],
        resume: {
          respond: { toolResponse: { name: 'doThing', output: 'did thing' } },
        },
      });

      assert.deepStrictEqual(chunks, [
        {
          content: [
            {
              toolResponse: {
                name: 'doThing',
                output: 'did thing',
              },
            },
          ],
          index: 0,
          role: 'tool',
        },
        {
          content: [
            {
              text: 'final response',
            },
          ],
          index: 1,
          role: 'model',
        },
      ]);
    });
  });

  describe('long running', () => {
    let ai: GenkitBeta;

    beforeEach(() => {
      ai = genkit({
        model: 'programmableModel',
      });
      defineProgrammableModel(ai);
    });

    it('starts the operation', async () => {
      ai.defineTool(
        { name: 'testTool', description: 'description' },
        async () => 'tool called'
      );

      ai.defineBackgroundModel({
        name: 'bkg-model',
        async start(_) {
          return {
            id: '123',
          };
        },
        async check(operation) {
          return {
            id: '123',
          };
        },
      });

      const { operation } = await ai.generate({
        model: 'bkg-model',
        background: true,
        prompt: 'call the tool',
        tools: ['testTool'],
      });

      assert.strictEqual(operation?.id, '123');
      assert.strictEqual(operation?.action, '/background-model/bkg-model');
      assert.strictEqual(operation?.done, false);
    });

    describe('explicit background mode', () => {
      const startedOp = { id: '123' };

      function defineBkgModel(name = 'bkg-model') {
        return ai.defineBackgroundModel({
          name,
          async start() {
            return { ...startedOp };
          },
          async check(operation) {
            return operation;
          },
        });
      }

      it('does not fall back to a background model without the flag', async () => {
        defineBkgModel();

        await assert.rejects(
          ai.generate({ model: 'bkg-model', prompt: 'hi' }),
          (e: GenkitError) => {
            assert.strictEqual(e.status, 'NOT_FOUND');
            assert.match(e.message, /pass `background: true`/);
            return true;
          }
        );
      });

      it('does not fall back to a regular model with the flag', async () => {
        await assert.rejects(
          ai.generate({
            model: 'programmableModel',
            prompt: 'hi',
            background: true,
          }),
          (e: GenkitError) => {
            assert.strictEqual(e.status, 'NOT_FOUND');
            assert.match(e.message, /drop `background: true`/);
            return true;
          }
        );
      });

      it('resolves a name registered as both kinds per the flag', async () => {
        ai.defineModel({ name: 'dual' }, async () => ({
          message: { role: 'model', content: [{ text: 'regular' }] },
          finishReason: 'stop',
        }));
        defineBkgModel('dual');

        const regular = await ai.generate({ model: 'dual', prompt: 'hi' });
        assert.strictEqual(regular.text, 'regular');
        assert.strictEqual(regular.operation, undefined);

        const { operation, text } = await ai.generate({
          model: 'dual',
          prompt: 'hi',
          background: true,
        });
        assert.strictEqual(operation?.id, '123');
        assert.strictEqual(operation?.action, '/background-model/dual');
        assert.strictEqual(text, '');
      });

      it('accepts a background model action', async () => {
        const bkg = defineBkgModel();

        const { operation } = await ai.generate({
          model: bkg,
          prompt: 'hi',
          background: true,
        });
        assert.strictEqual(operation?.id, '123');
      });

      it('accepts a model reference', async () => {
        let startConfig: Record<string, unknown> | undefined;
        ai.defineBackgroundModel({
          name: 'bkg-model',
          async start(request) {
            startConfig = request.config;
            return { ...startedOp };
          },
          async check(operation) {
            return operation;
          },
        });

        const { operation } = await ai.generate({
          model: modelRef({ name: 'bkg-model', config: { temperature: 1 } }),
          prompt: 'hi',
          background: true,
        });
        assert.strictEqual(operation?.id, '123');
        assert.strictEqual(startConfig?.temperature, 1);

        await assert.rejects(
          ai.generate({
            model: modelRef({ name: 'no-such-model' }),
            prompt: 'hi',
            background: true,
          }),
          { status: 'NOT_FOUND', message: /Background model 'no-such-model'/ }
        );
      });

      it('accepts a background model looked up by key', async () => {
        defineBkgModel();
        // A background model's registry entry is its start action.
        const startAction: ModelAction = await ai.registry.lookupAction(
          '/background-model/bkg-model'
        );

        const { operation } = await ai.generate({
          model: startAction,
          prompt: 'hi',
          background: true,
        });
        assert.strictEqual(operation?.id, '123');
        await assert.rejects(
          ai.generate({ model: startAction, prompt: 'hi' }),
          {
            status: 'INVALID_ARGUMENT',
          }
        );
      });

      it('rejects a model action used in the wrong mode', async () => {
        const bkg = defineBkgModel();
        const regular = ai.defineModel({ name: 'regular' }, async () => ({
          message: { role: 'model', content: [{ text: 'regular' }] },
        }));

        await assert.rejects(ai.generate({ model: bkg, prompt: 'hi' }), {
          status: 'INVALID_ARGUMENT',
        });
        await assert.rejects(
          ai.generate({ model: regular, prompt: 'hi', background: true }),
          { status: 'INVALID_ARGUMENT' }
        );
      });

      it('rejects streaming a background call', async () => {
        defineBkgModel();

        await assert.rejects(
          ai.generate({
            model: 'bkg-model',
            prompt: 'hi',
            background: true,
            onChunk: () => {},
          }),
          { status: 'INVALID_ARGUMENT' }
        );
        // Excluded by the types too; the runtime check covers JS callers.
        const { response } = ai.generateStream({
          model: 'bkg-model',
          prompt: 'hi',
          // @ts-expect-error `background` is not a stream option
          background: true,
        });
        await assert.rejects(response, { status: 'INVALID_ARGUMENT' });
        // Checked before the model resolves, so a missing model reports the
        // bad combination rather than NOT_FOUND.
        await assert.rejects(
          ai.generate({
            model: 'no-such-model',
            prompt: 'hi',
            background: true,
            onChunk: () => {},
          }),
          { status: 'INVALID_ARGUMENT', message: /does not stream/ }
        );
      });

      it('runs a prompt in background mode per call', async () => {
        defineBkgModel();
        const prompt = ai.definePrompt({
          name: 'bkgPrompt',
          model: 'bkg-model',
          prompt: 'hi',
        });

        const { operation } = await prompt({}, { background: true });
        assert.strictEqual(operation?.id, '123');

        // @ts-expect-error `background` is not a stream option
        const { response } = prompt.stream({}, { background: true });
        await assert.rejects(response, { status: 'INVALID_ARGUMENT' });
      });
    });

    it('checks operation status', async () => {
      const newOp = {
        id: '123',
        done: true,
        output: {
          finishReason: 'stop',
          message: {
            role: 'model',
            content: [{ text: 'done' }],
          },
        },
      } as Operation;

      ai.defineBackgroundModel({
        name: 'bkg-model',
        async start(_) {
          return {
            id: '123',
          };
        },
        async check(operation) {
          return { ...newOp };
        },
      });

      const operation = await ai.checkOperation({
        action: '/background-model/bkg-model',
        id: '123',
      });

      assert.deepStrictEqual(operation, {
        ...newOp,
        action: '/background-model/bkg-model',
      });
    });

    it('cancels operation', async () => {
      const newOp = {
        id: '123',
        done: true,
        output: {
          finishReason: 'stop',
          message: {
            role: 'model',
            content: [{ text: 'cancelled' }],
          },
        },
      } as Operation;

      ai.defineBackgroundModel({
        name: 'bkg-model',
        async start(_) {
          return {
            id: '123',
          };
        },
        async check(operation) {
          return operation;
        },
        async cancel(operation) {
          return { ...newOp };
        },
      });

      const operation = await ai.cancelOperation({
        action: '/background-model/bkg-model',
        id: '123',
      });

      assert.deepStrictEqual(operation, {
        ...newOp,
        action: '/background-model/bkg-model',
      });
    });
  });

  describe('truncated tool requests (finishReason length)', () => {
    let ai: GenkitBeta;
    let pm: ProgrammableModel;
    let toolCalls: number;
    let modelCalls: number;

    const transferRequest = (ref: string) => ({
      toolRequest: {
        name: 'transfer',
        ref,
        input: { to: 'acct_42' },
      },
    });
    const truncatedContent: MessageData['content'] = [
      { text: 'Sending now' },
      transferRequest('toolu_1'),
      transferRequest('toolu_2'),
    ];

    beforeEach(() => {
      ai = genkit({ model: 'programmableModel' });
      pm = defineProgrammableModel(ai);
      toolCalls = 0;
      modelCalls = 0;
      ai.defineTool(
        {
          name: 'transfer',
          description: 'transfer money',
          inputSchema: z.object({
            to: z.string(),
            amount: z.number().optional(),
          }),
        },
        async () => {
          toolCalls++;
          return 'transferred';
        }
      );
    });

    function respondFirstWith(
      content: MessageData['content'],
      finishReason: 'length' | 'stop'
    ) {
      pm.handleResponse = async () => {
        modelCalls++;
        if (modelCalls === 1) {
          return {
            message: { role: 'model', content },
            finishReason,
          };
        }
        return {
          message: { role: 'model', content: [{ text: 'done' }] },
          finishReason: 'stop',
        };
      };
    }

    function hasToolRequest(messages: MessageData[] | undefined) {
      return (messages ?? []).some((m) =>
        m.content.some((p) => !!p.toolRequest)
      );
    }

    for (const mode of ['generate', 'generateStream'] as const) {
      async function run(returnToolRequests?: boolean) {
        const opts = {
          prompt: 'send 100 to acct_42',
          tools: ['transfer'],
          returnToolRequests,
        };
        if (mode === 'generate') return ai.generate(opts);
        const { response, stream } = ai.generateStream(opts);
        for await (const _ of stream) {
          // drain
        }
        return response;
      }

      it(`${mode}: drops tool requests and keeps text when finishReason is length`, async () => {
        respondFirstWith(truncatedContent, 'length');
        const response = await run();
        assert.strictEqual(toolCalls, 0, 'tool must not be executed');
        assert.strictEqual(modelCalls, 1, 'model must be called exactly once');
        assert.strictEqual(response.finishReason, 'length');
        assert.strictEqual(response.error, undefined);
        assert.deepStrictEqual(response.message?.content, [
          { text: 'Sending now' },
        ]);
        assert.strictEqual(response.text, 'Sending now');
        assert.strictEqual(response.toolRequests.length, 0);
        assert.ok(
          !hasToolRequest(response.messages),
          'messages must not end in an unanswered tool request'
        );
      });

      it(`${mode}: fails with no message when a length response holds only tool requests`, async () => {
        respondFirstWith([transferRequest('toolu_1')], 'length');
        const response = await run();
        assert.strictEqual(toolCalls, 0, 'tool must not be executed');
        assert.strictEqual(modelCalls, 1, 'model must be called exactly once');
        assert.strictEqual(response.finishReason, 'failed');
        assert.ok(response.error, 'error must be set');
        assert.strictEqual(response.message, undefined);
        assert.deepStrictEqual(response.messages, response.request?.messages);
        assert.ok(!hasToolRequest(response.messages));
        assert.throws(() => response.throwIfError());
      });

      it(`${mode}: returns tool requests as is when returnToolRequests is set`, async () => {
        respondFirstWith(truncatedContent, 'length');
        const response = await run(true);
        assert.strictEqual(toolCalls, 0);
        assert.strictEqual(modelCalls, 1);
        assert.strictEqual(response.finishReason, 'length');
        assert.deepStrictEqual(response.message?.content, truncatedContent);
        assert.strictEqual(response.toolRequests.length, 2);
      });

      it(`${mode}: still runs tools when finishReason is stop`, async () => {
        respondFirstWith(truncatedContent, 'stop');
        const response = await run();
        assert.strictEqual(toolCalls, 2);
        assert.strictEqual(modelCalls, 2);
        assert.strictEqual(response.finishReason, 'stop');
        assert.strictEqual(response.text, 'done');
      });

      it(`${mode}: returns length response without tool requests unchanged`, async () => {
        respondFirstWith([{ text: 'partial answ' }], 'length');
        const response = await run();
        assert.strictEqual(toolCalls, 0);
        assert.strictEqual(modelCalls, 1);
        assert.strictEqual(response.finishReason, 'length');
        assert.deepStrictEqual(response.message?.content, [
          { text: 'partial answ' },
        ]);
      });
    }
  });
});
