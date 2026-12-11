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

import Anthropic from '@anthropic-ai/sdk';
import * as assert from 'assert';
import { genkit, z } from 'genkit';
import { logger } from 'genkit/logging';
import { simulateConstrainedGeneration } from 'genkit/middleware';
import { describe, test } from 'node:test';
import { anthropic } from '../src/index.js';
import { __testClient } from '../src/types.js';
import {
  createMockAnthropicClient,
  createMockAnthropicMessage,
  mockTextChunk,
} from './mocks/anthropic-client.js';

/**
 * Test constants for consistent test setup
 */
const TEST_API_KEY = 'test-key';
const SUPPORTING_MODEL = 'anthropic/claude-sonnet-5-5';
// Not in KNOWN_MODELS, so it resolves through the generic fallback.
const UNLISTED_MODEL = 'anthropic/claude-unlisted-6';

/**
 * Options for creating a plugin with a mock client
 */
interface CreatePluginOptions {
  apiVersion?: 'beta' | 'stable';
  mockClient: Anthropic;
}

/**
 * Creates an Anthropic plugin configured with a mock client for testing
 */
function createPlugin(options: CreatePluginOptions) {
  return anthropic({
    apiKey: TEST_API_KEY,
    apiVersion: options.apiVersion,
    // @ts-ignore
    [__testClient]: options.mockClient,
  });
}

/**
 * Creates a Genkit instance with the given plugin
 */
function createGenkitInstance(plugin: ReturnType<typeof anthropic>) {
  return genkit({
    plugins: [plugin],
  });
}

/**
 * Helper to get the proper create stub from the mock client for a given API version.
 */
function getCreateStub(mockClient: Anthropic, apiVersion: 'beta' | 'stable') {
  return apiVersion === 'beta'
    ? (mockClient.beta.messages.create as any)
    : (mockClient.messages.create as any);
}

/**
 * Extracts the API request object from the mock for verification
 * @param apiVersion - 'beta' or 'stable' to determine which API endpoint to check
 */
function getApiRequest(
  mockClient: Anthropic,
  apiVersion: 'beta' | 'stable',
  callIndex: number = 0
) {
  const stub = getCreateStub(mockClient, apiVersion);
  return stub.mock.calls[callIndex]?.arguments[0];
}

/**
 * Extracts the request body of the single stream call from the mock
 * @param apiVersion - 'beta' or 'stable' to determine which stream stub to read
 */
function getStreamRequest(
  mockClient: Anthropic,
  apiVersion: 'beta' | 'stable'
) {
  const stub = (
    apiVersion === 'beta'
      ? mockClient.beta.messages.stream
      : mockClient.messages.stream
  ) as any;
  assert.strictEqual(stub.mock.calls.length, 1);
  return stub.mock.calls[0]?.arguments[0];
}

/**
 * Creates a real Anthropic SDK client whose fetch records each request body
 * and returns a non-streaming message with the given text
 */
function createRecordingClient(text: string) {
  const requestBodies: any[] = [];
  const fetch = async (_url: string | URL | Request, init?: RequestInit) => {
    requestBodies.push(JSON.parse(init?.body as string));
    return new Response(
      JSON.stringify({
        id: 'msg_test',
        type: 'message',
        role: 'assistant',
        model: 'claude-sonnet-5-5',
        content: [{ type: 'text', text }],
        stop_reason: 'end_turn',
        stop_sequence: null,
        usage: { input_tokens: 10, output_tokens: 5 },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } }
    );
  };
  return {
    client: new Anthropic({ apiKey: TEST_API_KEY, fetch }),
    requestBodies,
  };
}

/**
 * Verifies that the API was called the expected number of times
 * @param apiVersion - 'beta' or 'stable' to determine which API endpoint to verify
 */
function verifyApiCalled(
  mockClient: Anthropic,
  apiVersion: 'beta' | 'stable',
  expectedCalls: number = 1
) {
  const stub = getCreateStub(mockClient, apiVersion);
  assert.strictEqual(
    stub.mock.calls.length,
    expectedCalls,
    `${apiVersion === 'beta' ? 'Beta' : 'Stable'} API should be called ${expectedCalls} time(s)`
  );
}

/**
 * Tests for structured output (constrained generation) functionality.
 * These tests verify that output_config.format is correctly passed to the Anthropic API
 * when using the beta API with constrained output, and that it's NOT passed
 * in various edge cases (stable API, non-json format, missing schema, etc.)
 */
describe('Structured Output Tests', () => {
  test('should pass output_config.format to API when using beta API with constrained output', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice","age":30,"city":"New York","isStudent":false,"isEmployee":true,"isRetired":false,"isUnemployed":false,"isDisabled":false}',
      }),
    });

    // Set up plugin with beta API enabled
    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    // Call generate with sonnet 5.5 (supports native constrained output)
    const response = await ai.generate({
      model: SUPPORTING_MODEL,
      prompt:
        'Generate a fictional person with name "Alice", age 30, and city "New York". Return only the JSON.',
      output: {
        schema: z.object({
          name: z.string(),
          age: z.number(),
          city: z.string(),
          isStudent: z.boolean(),
          isEmployee: z.boolean(),
          isRetired: z.boolean(),
          isUnemployed: z.boolean(),
          isDisabled: z.boolean(),
        }),
        format: 'json',
        constrained: true,
      },
    });

    // Verify the beta API was called
    verifyApiCalled(mockClient, 'beta');

    // Verify output_config.format was included in the API request
    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.ok(
      apiRequest.output_config?.format,
      'Request should have output_config.format'
    );
    assert.strictEqual(
      apiRequest.output_config.format.type,
      'json_schema',
      'output_config.format type should be json_schema'
    );
    assert.ok(
      apiRequest.output_config.format.schema,
      'output_config.format should have schema'
    );
    // Verify schema transformation: additionalProperties should be false for constrained output
    assert.strictEqual(
      apiRequest.output_config.format.schema.additionalProperties,
      false,
      'Schema should have additionalProperties: false'
    );
    assert.strictEqual(apiRequest.output_format, undefined);
    assert.ok(
      !apiRequest.betas.includes('structured-outputs-2025-11-13'),
      'Request should not send the structured-outputs beta header'
    );

    // Verify the JSON text response is parsed into Genkit output
    assert.deepStrictEqual(response.output, {
      name: 'Alice',
      age: 30,
      city: 'New York',
      isStudent: false,
      isEmployee: true,
      isRetired: false,
      isUnemployed: false,
      isDisabled: false,
    });
  });

  test('should merge output_config.format with user output_config', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const response = await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_config: {
          effort: 'low',
          task_budget: { type: 'tokens', total: 20000 },
        },
      },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({
          name: z.string(),
        }),
      },
    });

    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.deepStrictEqual(apiRequest.output_config, {
      effort: 'low',
      task_budget: { type: 'tokens', total: 20000 },
      format: {
        type: 'json_schema',
        schema: {
          type: 'object',
          properties: {
            name: { type: 'string' },
          },
          required: ['name'],
          additionalProperties: false,
        },
      },
    });
    assert.deepStrictEqual(response.output, { name: 'Alice' });
  });

  test('should pass output_config.format in streaming requests', async () => {
    const mockClient = createMockAnthropicClient({
      streamChunks: [mockTextChunk('{"name":"Alice"}')],
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const response = await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_config: {
          effort: 'low',
        },
      },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({
          name: z.string(),
        }),
      },
      onChunk: () => {},
    });

    const requestBody = getStreamRequest(mockClient, 'beta');

    assert.strictEqual(requestBody.output_config?.effort, 'low');
    assert.strictEqual(requestBody.output_config.format?.type, 'json_schema');
    assert.strictEqual(
      requestBody.output_config.format.schema.additionalProperties,
      false
    );
    assert.strictEqual(requestBody.output_format, undefined);
    assert.ok(!requestBody.betas.includes('structured-outputs-2025-11-13'));
    assert.deepStrictEqual(response.output, { name: 'Alice' });
  });

  test('should prefer the request output schema over a user output_config.format', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_config: {
          format: {
            type: 'json_schema',
            schema: { type: 'object', properties: {} },
          },
        },
      },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({
          name: z.string(),
        }),
      },
    });

    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.deepStrictEqual(
      Object.keys(apiRequest.output_config.format.schema.properties),
      ['name']
    );
  });

  test('should forward a passthrough output_format when output is not constrained', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const outputFormat = {
      type: 'json_schema',
      schema: {
        type: 'object',
        properties: { name: { type: 'string' } },
        required: ['name'],
        additionalProperties: false,
      },
    };

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_format: outputFormat,
      },
    });

    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.deepStrictEqual(apiRequest.output_format, outputFormat);
    assert.strictEqual(apiRequest.output_config, undefined);
    assert.ok(!apiRequest.betas.includes('structured-outputs-2025-11-13'));
  });

  test('should forward a passthrough output_format when output is not constrained and streaming', async () => {
    const mockClient = createMockAnthropicClient({
      streamChunks: [mockTextChunk('{"name":"Alice"}')],
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const outputFormat = {
      type: 'json_schema',
      schema: {
        type: 'object',
        properties: { name: { type: 'string' } },
        required: ['name'],
        additionalProperties: false,
      },
    };

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_format: outputFormat,
      },
      onChunk: () => {},
    });

    const requestBody = getStreamRequest(mockClient, 'beta');
    assert.deepStrictEqual(requestBody.output_format, outputFormat);
    assert.strictEqual(requestBody.output_config, undefined);
    assert.ok(!requestBody.betas.includes('structured-outputs-2025-11-13'));
  });

  test('should not send a passthrough output_format with constrained output', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_format: {
          type: 'json_schema',
          schema: { type: 'object', properties: {} },
        },
      },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({
          name: z.string(),
        }),
      },
    });

    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.strictEqual('output_format' in apiRequest, false);
    assert.deepStrictEqual(apiRequest.output_config, {
      format: {
        type: 'json_schema',
        schema: {
          type: 'object',
          properties: {
            name: { type: 'string' },
          },
          required: ['name'],
          additionalProperties: false,
        },
      },
    });
  });

  test('should not send a passthrough output_format with constrained output when streaming', async () => {
    const mockClient = createMockAnthropicClient({
      streamChunks: [mockTextChunk('{"name":"Alice"}')],
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_format: {
          type: 'json_schema',
          schema: { type: 'object', properties: {} },
        },
      },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({
          name: z.string(),
        }),
      },
      onChunk: () => {},
    });

    const requestBody = getStreamRequest(mockClient, 'beta');

    assert.strictEqual('output_format' in requestBody, false);
    assert.deepStrictEqual(requestBody.output_config, {
      format: {
        type: 'json_schema',
        schema: {
          type: 'object',
          properties: {
            name: { type: 'string' },
          },
          required: ['name'],
          additionalProperties: false,
        },
      },
    });
  });

  test('should send output_config.format from the request schema through the real SDK client', async (t) => {
    t.mock.method(logger, 'warn', () => {});
    const ignoredFormat = {
      type: 'json_schema',
      schema: { type: 'object', properties: {} },
    };
    const cases = [
      { config: { output_format: ignoredFormat }, expectedExtra: {} },
      {
        config: { output_config: { effort: 'low', format: ignoredFormat } },
        expectedExtra: { effort: 'low' },
      },
    ] as const;

    for (const { config, expectedExtra } of cases) {
      const { client, requestBodies } =
        createRecordingClient('{"name":"Alice"}');
      const ai = createGenkitInstance(
        createPlugin({ apiVersion: 'beta', mockClient: client })
      );

      const response = await ai.generate({
        model: SUPPORTING_MODEL,
        prompt: 'Generate JSON',
        config,
        output: {
          format: 'json',
          constrained: true,
          schema: z.object({ name: z.string() }),
        },
      });

      assert.strictEqual(requestBodies.length, 1);
      const wireBody = requestBodies[0];
      assert.strictEqual('output_format' in wireBody, false);
      assert.deepStrictEqual(wireBody.output_config, {
        ...expectedExtra,
        format: {
          type: 'json_schema',
          schema: {
            type: 'object',
            properties: { name: { type: 'string' } },
            required: ['name'],
            additionalProperties: false,
          },
        },
      });
      assert.deepStrictEqual(response.output, { name: 'Alice' });
    }
  });

  test('should warn when a user output format is ignored for constrained output', async (t) => {
    const ignoredFormat = {
      type: 'json_schema',
      schema: { type: 'object', properties: {} },
    };
    const cases = [
      {
        config: { output_config: { format: ignoredFormat } },
        expectedField: 'config.output_config.format',
      },
      {
        config: { output_format: ignoredFormat },
        expectedField: 'config.output_format',
      },
      { config: { output_config: { effort: 'low' } } },
    ] as const;

    for (const testCase of cases) {
      const warn = t.mock.method(logger, 'warn', () => {});
      const mockClient = createMockAnthropicClient({
        messageResponse: createMockAnthropicMessage({
          text: '{"name":"Alice"}',
        }),
      });
      const ai = createGenkitInstance(
        createPlugin({ apiVersion: 'beta', mockClient })
      );

      await ai.generate({
        model: SUPPORTING_MODEL,
        prompt: 'Generate JSON',
        config: testCase.config,
        output: {
          format: 'json',
          constrained: true,
          schema: z.object({ name: z.string() }),
        },
      });

      const ignoredWarnings = warn.mock.calls.filter((call) =>
        String(call.arguments[0]).includes('Ignoring Anthropic')
      );
      if ('expectedField' in testCase) {
        assert.strictEqual(ignoredWarnings.length, 1);
        assert.ok(
          String(ignoredWarnings[0].arguments[0]).includes(
            testCase.expectedField
          )
        );
      } else {
        assert.strictEqual(ignoredWarnings.length, 0);
      }
      warn.mock.restore();
    }
  });

  test('should rewrite oneOf (discriminated union) to anyOf in output_config.format schema', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"shape":{"kind":"circle","radius":1}}',
      }),
    });
    const plugin = createPlugin({ apiVersion: 'beta', mockClient });
    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate a shape',
      output: {
        schema: z.object({
          shape: z.discriminatedUnion('kind', [
            z.object({ kind: z.literal('circle'), radius: z.number() }),
            z.object({ kind: z.literal('square'), side: z.number() }),
          ]),
        }),
        format: 'json',
        constrained: true,
      },
    });

    const shape = getApiRequest(mockClient, 'beta').output_config.format.schema
      .properties.shape;
    assert.strictEqual(shape.oneOf, undefined);
    assert.strictEqual(shape.anyOf.length, 2);
    assert.strictEqual(shape.anyOf[0].additionalProperties, false);
  });

  test('should NOT pass output_config.format to API when constrained is false and using beta API', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    // Set up plugin with beta API enabled
    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    // Call generate with constrained: false
    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      output: {
        format: 'json',
        constrained: false,
        schema: z.object({
          name: z.string(),
        }),
      },
    });

    // Verify the beta API was called
    verifyApiCalled(mockClient, 'beta');

    // Verify output_config.format was NOT included when constrained is false
    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.strictEqual(
      apiRequest.output_config?.format,
      undefined,
      'Request should NOT have output_config.format when constrained is false'
    );
    assert.strictEqual(apiRequest.output_format, undefined);
  });

  test('should NOT pass output_config.format to API when format is not json and using beta API', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: 'Some text response',
      }),
    });

    // Set up plugin with beta API enabled
    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    // Call generate with format: 'text' (not 'json')
    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate text',
      output: {
        format: 'text',
        constrained: true,
        schema: z.string(),
      },
    });

    // Verify the beta API was called
    verifyApiCalled(mockClient, 'beta');

    // Verify output_config.format was NOT included when format is not json
    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.strictEqual(
      apiRequest.output_config?.format,
      undefined,
      'Request should NOT have output_config.format when format is text'
    );
    assert.strictEqual(apiRequest.output_format, undefined);
  });

  test('should NOT pass output_config.format to API when schema is not provided and using beta API', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"anything": "goes"}',
      }),
    });

    // Set up plugin with beta API enabled
    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    // Call generate with constrained: true but no schema
    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      output: {
        format: 'json',
        constrained: true,
        // No schema provided
      },
    });

    // Verify the beta API was called
    verifyApiCalled(mockClient, 'beta');

    // Verify output_config.format was NOT included when schema is missing
    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.strictEqual(
      apiRequest.output_config?.format,
      undefined,
      'Request should NOT have output_config.format when schema is not provided'
    );
    assert.strictEqual(apiRequest.output_format, undefined);
  });

  test('should NOT pass output_config.format to API when simulateConstrainedGeneration middleware is used', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'beta',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: UNLISTED_MODEL,
      prompt: 'Generate JSON',
      output: {
        schema: z.object({ name: z.string() }),
        format: 'json',
        constrained: true,
      },
      use: [simulateConstrainedGeneration()],
    });

    verifyApiCalled(mockClient, 'beta');

    const apiRequest = getApiRequest(mockClient, 'beta');
    assert.strictEqual(
      apiRequest.output_config?.format,
      undefined,
      'Request should NOT have output_config.format when constrained generation is simulated'
    );
    assert.strictEqual(apiRequest.output_format, undefined);
    assert.ok(
      JSON.stringify(apiRequest.messages).includes(
        'Output should be in JSON format'
      ),
      'Prompt should carry the schema instructions'
    );
  });

  test('should return schema output with simulateConstrainedGeneration middleware on the stable API', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'stable',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const response = await ai.generate({
      model: UNLISTED_MODEL,
      prompt: 'Generate JSON',
      output: {
        schema: z.object({ name: z.string() }),
      },
      use: [simulateConstrainedGeneration()],
    });

    verifyApiCalled(mockClient, 'stable');

    const apiRequest = getApiRequest(mockClient, 'stable');
    assert.ok(
      JSON.stringify(apiRequest.messages).includes(
        'Output should be in JSON format'
      ),
      'Prompt should carry the schema instructions'
    );
    assert.strictEqual(
      apiRequest.output_config,
      undefined,
      'Request should NOT have output_config when constrained generation is simulated'
    );
    assert.deepStrictEqual(response.output, { name: 'Alice' });
  });

  test('should pass output_config.format to API when using stable API with constrained output', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice","age":30,"city":"New York"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'stable',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const response = await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({
          name: z.string(),
          age: z.number(),
          city: z.string(),
        }),
      },
    });

    verifyApiCalled(mockClient, 'stable');

    const apiRequest = getApiRequest(mockClient, 'stable');
    assert.deepStrictEqual(apiRequest.output_config, {
      format: {
        type: 'json_schema',
        schema: {
          type: 'object',
          properties: {
            name: { type: 'string' },
            age: { type: 'number' },
            city: { type: 'string' },
          },
          required: ['name', 'age', 'city'],
          additionalProperties: false,
        },
      },
    });
    assert.deepStrictEqual(response.output, {
      name: 'Alice',
      age: 30,
      city: 'New York',
    });
  });

  test('should merge user output_config with the schema format on the stable API', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'stable',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const response = await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: { output_config: { effort: 'low' } },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({ name: z.string() }),
      },
    });

    const apiRequest = getApiRequest(mockClient, 'stable');
    assert.deepStrictEqual(apiRequest.output_config, {
      effort: 'low',
      format: {
        type: 'json_schema',
        schema: {
          type: 'object',
          properties: { name: { type: 'string' } },
          required: ['name'],
          additionalProperties: false,
        },
      },
    });
    assert.deepStrictEqual(response.output, { name: 'Alice' });
  });

  test('should prefer the request output schema over a user output_config.format on the stable API', async (t) => {
    const warn = t.mock.method(logger, 'warn', () => {});
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'stable',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: {
        output_config: {
          format: {
            type: 'json_schema',
            schema: { type: 'object', properties: {} },
          },
        },
      },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({ name: z.string() }),
      },
    });

    const apiRequest = getApiRequest(mockClient, 'stable');
    assert.deepStrictEqual(
      Object.keys(apiRequest.output_config.format.schema.properties),
      ['name']
    );
    const ignoredWarnings = warn.mock.calls.filter((call) =>
      String(call.arguments[0]).includes('Ignoring Anthropic')
    );
    assert.strictEqual(ignoredWarnings.length, 1);
    assert.ok(
      String(ignoredWarnings[0].arguments[0]).includes(
        'config.output_config.format'
      )
    );
  });

  test('should pass output_config.format in streaming requests on the stable API', async () => {
    const mockClient = createMockAnthropicClient({
      streamChunks: [mockTextChunk('{"name":"Alice"}')],
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'stable',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    const response = await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      config: { output_config: { effort: 'low' } },
      output: {
        format: 'json',
        constrained: true,
        schema: z.object({ name: z.string() }),
      },
      onChunk: () => {},
    });

    const apiRequest = getStreamRequest(mockClient, 'stable');
    assert.strictEqual(apiRequest.stream, true);
    assert.strictEqual(apiRequest.output_config.effort, 'low');
    assert.strictEqual(apiRequest.output_config.format.type, 'json_schema');
    assert.strictEqual(
      apiRequest.output_config.format.schema.additionalProperties,
      false
    );
    assert.deepStrictEqual(response.output, { name: 'Alice' });
  });

  test('should NOT pass output_config.format when constrained is false on the stable API', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"name":"Alice"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'stable',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      output: {
        format: 'json',
        constrained: false,
        schema: z.object({ name: z.string() }),
      },
    });

    verifyApiCalled(mockClient, 'stable');

    const apiRequest = getApiRequest(mockClient, 'stable');
    assert.strictEqual(
      apiRequest.output_config,
      undefined,
      'Request should NOT have output_config when constrained is false'
    );
  });

  test('should NOT pass output_config.format when schema is not provided on the stable API', async () => {
    const mockClient = createMockAnthropicClient({
      messageResponse: createMockAnthropicMessage({
        text: '{"anything": "goes"}',
      }),
    });

    const plugin = createPlugin({
      apiVersion: 'stable',
      mockClient,
    });

    const ai = createGenkitInstance(plugin);

    await ai.generate({
      model: SUPPORTING_MODEL,
      prompt: 'Generate JSON',
      output: {
        format: 'json',
        constrained: true,
      },
    });

    verifyApiCalled(mockClient, 'stable');

    const apiRequest = getApiRequest(mockClient, 'stable');
    assert.strictEqual(
      apiRequest.output_config,
      undefined,
      'Request should NOT have output_config when schema is not provided'
    );
  });
});
