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
import { GenerateRequest } from 'genkit/model';
import { afterEach, beforeEach, describe, it } from 'node:test';
import * as sinon from 'sinon';
import { GeminiInteraction } from '../../src/common/interaction-types.js';
import {
  DeepResearchConfigSchema,
  TEST_ONLY,
  defineModel,
  listActions,
  listKnownModels,
  model,
} from '../../src/googleai/deep-research.js';
import { GoogleAIPluginOptions, Model } from '../../src/googleai/types.js';

describe('Deep Research', () => {
  const ORIGINAL_ENV = { ...process.env };
  let fetchStub: sinon.SinonStub;

  beforeEach(() => {
    process.env = { ...ORIGINAL_ENV };
    delete process.env.GEMINI_API_KEY;
    delete process.env.GOOGLE_API_KEY;
    delete process.env.GOOGLE_GENAI_API_KEY;

    fetchStub = sinon.stub(global, 'fetch');
  });

  afterEach(() => {
    sinon.restore();
    process.env = { ...ORIGINAL_ENV };
  });

  function mockFetchResponse(body: any, status = 200) {
    fetchStub.callsFake(() => {
      return Promise.resolve(
        new Response(JSON.stringify(body), {
          status: status,
          statusText: status === 200 ? 'OK' : 'Error',
          headers: { 'Content-Type': 'application/json' },
        })
      );
    });
  }

  const defaultPluginOptions: GoogleAIPluginOptions = {
    apiKey: 'test-api-key-plugin',
  };

  const minimalRequest: GenerateRequest<typeof DeepResearchConfigSchema> = {
    messages: [
      { role: 'user', content: [{ text: 'Research quantum computing' }] },
    ],
  };

  const mockInteractionResponse: GeminiInteraction = {
    id: 'interaction-123',
    status: 'completed',
    steps: [
      {
        type: 'model_output',
        content: [{ type: 'text', text: 'Here is the report...' }],
      },
    ],
  };

  describe('model list', () => {
    it('resolves a removed (shut down) model name with the generic info', () => {
      const ref = model('deep-research-pro-preview-12-2025');
      assert.strictEqual(
        ref.name,
        'googleai/deep-research-pro-preview-12-2025'
      );
      assert.deepStrictEqual(ref.info, TEST_ONLY.GENERIC_MODEL.info);
      assert.strictEqual(ref.info?.stage, undefined);
    });

    it('registers every known model', () => {
      const names = listKnownModels(defaultPluginOptions).map(
        (m) => m.__action.name
      );
      assert.ok(!names.includes('googleai/deep-research-pro-preview-12-2025'));
      for (const name of Object.keys(TEST_ONLY.KNOWN_MODELS)) {
        assert.ok(names.includes(`googleai/${name}`), name);
      }
    });
  });

  describe('namespace', () => {
    it('names known and unlisted models under the given namespace', () => {
      for (const name of ['deep-research-preview-04-2026', 'deep-research-9']) {
        const ref = model(name, {}, 'googlegenai');
        assert.strictEqual(ref.name, `googlegenai/${name}`);
        assert.strictEqual(ref.configSchema, DeepResearchConfigSchema);
        assert.deepStrictEqual(ref.info, model(name).info);
      }
    });

    it('registers known models under the given namespace', () => {
      const names = listKnownModels(defaultPluginOptions, 'googlegenai').map(
        (m) => m.__action.name
      );
      for (const name of Object.keys(TEST_ONLY.KNOWN_MODELS)) {
        assert.ok(names.includes(`googlegenai/${name}`), name);
      }
    });

    it('sends the bare agent name under another namespace', async () => {
      const deepResearch = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions,
        'googlegenai'
      );
      mockFetchResponse(mockInteractionResponse);
      await deepResearch.start(minimalRequest);
      const body = JSON.parse(fetchStub.lastCall.args[1].body);
      assert.strictEqual(body.agent, 'deep-research-preview-04-2026');
    });

    it('refuses the Gemini platform API location under googlegenai', async () => {
      const deepResearch = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions,
        'googlegenai'
      );
      await assert.rejects(
        deepResearch.start({
          ...minimalRequest,
          config: { location: 'global' },
        }),
        {
          status: 'INVALID_ARGUMENT',
          message:
            /config\.location is not supported on the Gemini Developer API\. It needs the Gemini platform API/,
        }
      );
      sinon.assert.notCalled(fetchStub);
    });
  });

  describe('listActions', () => {
    it('lists only Deep Research models that support generateContent', () => {
      // deep-research-preview-04-2026 as ListModels returns it (Dec 2026).
      const preview: Model = {
        name: 'models/deep-research-preview-04-2026',
        version: 'deepthink-exp-05-20',
        displayName: 'Deep Research Preview (Apr-21-2026)',
        description: 'Preview release (April 21th, 2026) of Deep Research',
        inputTokenLimit: 1048576,
        outputTokenLimit: 65536,
        supportedGenerationMethods: ['generateContent', 'countTokens'],
        temperature: 1,
        topP: 0.95,
        topK: 64,
        modelStage: 'UNSTABLE_EXPERIMENTAL',
        maxTemperature: 2,
        thinking: true,
      };
      // Not seen live: the same model without generateContent.
      const noGenerate: Model = {
        ...preview,
        name: 'models/deep-research-streaming-preview',
        supportedGenerationMethods: ['bidiGenerateContent'],
      };
      const actions = listActions([preview, noGenerate]);
      assert.deepStrictEqual(
        actions.map((a) => ({ name: a.name, actionType: a.actionType })),
        [
          {
            name: 'googleai/deep-research-preview-04-2026',
            actionType: 'background-model',
          },
        ]
      );
    });
  });

  describe('defineModel', () => {
    it('sends responseModalities as response_format entries', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        config: {
          responseModalities: ['TEXT', 'IMAGE'],
        },
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const fetchArgs = fetchStub.lastCall.args;
      const options = fetchArgs[1];
      const body = JSON.parse(options.body);

      assert.deepStrictEqual(body.response_format, [
        { type: 'text' },
        { type: 'image' },
      ]);
      assert.strictEqual(body.response_modalities, undefined);
    });

    it('passes agent_config options to the API', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        config: {
          thinkingSummaries: 'AUTO',
          visualization: 'AUTO',
          collaborativePlanning: true,
        },
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.deepStrictEqual(body.agent_config, {
        type: 'deep-research',
        thinking_summaries: 'auto',
        visualization: 'auto',
        collaborative_planning: true,
      });
    });

    it('passes previousInteractionId and store to the API', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        config: {
          previousInteractionId: 'prev-123',
          store: true,
        },
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.strictEqual(body.previous_interaction_id, 'prev-123');
      assert.strictEqual(body.store, true);
    });

    it('converts system instructions to user role', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        messages: [
          { role: 'system', content: [{ text: 'Be concise' }] },
          { role: 'user', content: [{ text: 'Hello' }] },
        ],
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.strictEqual(body.system_instruction, undefined);
      assert.deepStrictEqual(body.input, [
        {
          type: 'user_input',
          content: [
            {
              type: 'text',
              text: 'Be concise',
            },
          ],
        },
        {
          type: 'user_input',
          content: [
            {
              type: 'text',
              text: 'Hello',
            },
          ],
        },
      ]);
    });

    it('handles JSON output format', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        output: {
          format: 'json',
          schema: { type: 'object', properties: { foo: { type: 'string' } } },
        },
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.strictEqual(body.response_mime_type, undefined);
      assert.deepStrictEqual(body.response_format, {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: { foo: { type: 'string' } },
        },
      });
    });

    it('handles tools', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        tools: [
          {
            name: 'myFunc',
            description: 'desc',
            inputSchema: {
              type: 'object',
              properties: { arg: { type: 'string' } },
            },
          },
        ],
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.strictEqual(body.tools.length, 1);
      assert.strictEqual(body.tools[0].type, 'function');
      assert.strictEqual(body.tools[0].name, 'myFunc');
    });

    it('applies request-level apiKey and baseUrl overrides to start', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        config: {
          apiKey: 'request-api-key',
          baseUrl: 'https://custom.url',
        },
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const url = fetchStub.lastCall.args[0] as string;
      const options = fetchStub.lastCall.args[1];
      assert.ok(url.startsWith('https://custom.url'));
      assert.strictEqual(options.headers['x-goog-api-key'], 'request-api-key');
    });

    it('applies apiKey override from options.context on check', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse); // For start
      mockFetchResponse(mockInteractionResponse); // For check

      const operation = await model.start(minimalRequest);

      await model.check!(operation, {
        context: { secrets: { apiKey: 'context-api-key' } },
      });

      // fetchStub should be called twice: once for start, once for check
      sinon.assert.calledTwice(fetchStub);

      const checkCall = fetchStub.getCall(1);
      const options = checkCall.args[1];
      assert.strictEqual(options.headers['x-goog-api-key'], 'context-api-key');
    });

    it('maps usage statistics', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      const usageResponse: GeminiInteraction = {
        ...mockInteractionResponse,
        usage: {
          total_input_tokens: 100,
          total_output_tokens: 200,
          total_tokens: 300,
          total_cached_tokens: 60,
          total_thought_tokens: 10,
          input_tokens_by_modality: [
            { modality: 'text', tokens: 80 },
            { modality: 'image', tokens: 20 },
          ],
          output_tokens_by_modality: [
            { modality: 'text', tokens: 150 },
            { modality: 'audio', tokens: 50 },
          ],
        },
      };
      mockFetchResponse(usageResponse);

      const operation = await model.start(minimalRequest);

      assert.deepStrictEqual(operation.output?.usage, {
        inputTokens: 100,
        outputTokens: 200,
        totalTokens: 300,
        cachedContentTokens: 60,
        thoughtsTokens: 10,
        custom: {
          inputTextTokens: 80,
          inputImageTokens: 20,
          outputTextTokens: 150,
          outputAudioTokens: 50,
        },
      });
    });

    it('passes through arbitrary config', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        config: {
          someArbitraryConfig: {
            foo: 'bar',
          },
        } as any,
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.deepStrictEqual(body.someArbitraryConfig, {
        foo: 'bar',
      });
    });

    it('maps built-in tools into the tools array', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        config: {
          tools: [
            { googleSearch: {} },
            { urlContext: {} },
            { codeExecution: {} },
            { fileSearch: { fileSearchStoreNames: ['stores/123'] } },
            {
              mcpServer: {
                name: 'MyServer',
                url: 'http://localhost:8080',
                headers: { Authorization: 'Bearer token' },
                allowedTools: ['tool1', 'tool2'],
              },
            },
          ],
        },
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.strictEqual(body.fileSearch, undefined);
      assert.deepStrictEqual(body.tools, [
        { type: 'google_search' },
        { type: 'url_context' },
        { type: 'code_execution' },
        {
          type: 'file_search',
          file_search_store_names: ['stores/123'],
        },
        {
          type: 'mcp_server',
          name: 'MyServer',
          url: 'http://localhost:8080',
          headers: { Authorization: 'Bearer token' },
          allowed_tools: [{ tools: ['tool1', 'tool2'] }],
        },
      ]);
    });

    it('supports allowedTools with mode on an mcpServer tool', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof DeepResearchConfigSchema> = {
        ...minimalRequest,
        config: {
          tools: [
            {
              mcpServer: {
                name: 'MyServer',
                url: 'http://localhost:8080',
                allowedTools: [{ mode: 'validated', tools: ['tool1'] }],
              },
            },
          ],
        },
      };

      await model.start(request);

      sinon.assert.calledOnce(fetchStub);
      const options = fetchStub.lastCall.args[1];
      const body = JSON.parse(options.body);

      assert.deepStrictEqual(body.tools, [
        {
          type: 'mcp_server',
          name: 'MyServer',
          url: 'http://localhost:8080',
          allowed_tools: [{ mode: 'validated', tools: ['tool1'] }],
        },
      ]);
    });

    it('sends config.tools as built-in tools, followed by function tools', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      mockFetchResponse(mockInteractionResponse);

      await model.start({
        ...minimalRequest,
        tools: [
          {
            name: 'myFunc',
            description: 'desc',
            inputSchema: { type: 'object' },
          },
        ],
        config: {
          tools: [
            { googleSearch: {} },
            { fileSearch: { fileSearchStoreNames: ['stores/123'] } },
          ],
        },
      });

      const body = JSON.parse(fetchStub.lastCall.args[1].body);
      assert.deepStrictEqual(body.tools, [
        { type: 'google_search' },
        { type: 'file_search', file_search_store_names: ['stores/123'] },
        {
          type: 'function',
          name: 'myFunc',
          description: 'desc',
          parameters: { type: 'object' },
        },
      ]);
    });

    it('handles 200 response for cancellation request', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      // Mock 200 OK response
      mockFetchResponse({});

      const operation = await model.cancel!({
        id: '123',
        action: 'foo',
      });

      assert.strictEqual(operation.done, true);
      assert.strictEqual(operation.output?.finishReason, 'aborted');
      assert.strictEqual(
        operation.output?.finishMessage,
        'Operation cancelled'
      );
    });

    it('handles 499 response for cancellation request', async () => {
      const model = defineModel(
        'deep-research-preview-04-2026',
        defaultPluginOptions
      );
      // Mock 499 response
      mockFetchResponse({ error: { message: 'Operation cancelled.' } }, 499);

      const operation = await model.cancel!({
        id: '123',
        action: 'foo',
      });

      assert.strictEqual(operation.done, true);
      assert.strictEqual(operation.output?.finishReason, 'aborted');
      assert.strictEqual(
        operation.output?.finishMessage,
        'Operation cancelled'
      );
    });
  });
});
