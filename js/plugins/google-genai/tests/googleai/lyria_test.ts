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
  LyriaConfigSchema,
  defineModel,
  listActions,
  model,
} from '../../src/googleai/lyria.js';
import { GoogleAIPluginOptions, Model } from '../../src/googleai/types.js';

describe('Lyria 3', () => {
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

  const minimalRequest: GenerateRequest<typeof LyriaConfigSchema> = {
    messages: [
      { role: 'user', content: [{ text: 'Create an acoustic folk song' }] },
    ],
  };

  const mockInteractionResponse: GeminiInteraction = {
    id: 'interaction-123',
    status: 'completed',
    steps: [
      {
        type: 'model_output',
        content: [
          { type: 'text', text: 'Here are the lyrics...' },
          { type: 'audio', mime_type: 'audio/mpeg', data: 'audio-data' },
        ],
      },
    ],
  };

  describe('namespace', () => {
    it('names refs googleai/ by default', () => {
      assert.strictEqual(model('lyria-3.5').name, 'googleai/lyria-3.5');
    });

    it('names known and unlisted models under the given namespace', () => {
      for (const name of ['lyria-3.5', 'lyria-9']) {
        const ref = model(name, {}, 'googlegenai');
        assert.strictEqual(ref.name, `googlegenai/${name}`);
        assert.strictEqual(ref.configSchema, LyriaConfigSchema);
        assert.deepStrictEqual(ref.info, model(name).info);
      }
    });

    it('defines the model under the given namespace, sending the bare name', async () => {
      const lyria = defineModel(
        'lyria-3.5',
        defaultPluginOptions,
        'googlegenai'
      );
      assert.strictEqual(lyria.__action.name, 'googlegenai/lyria-3.5');
      mockFetchResponse(mockInteractionResponse);
      await lyria.run(minimalRequest);
      const body = JSON.parse(fetchStub.lastCall.args[1].body);
      assert.strictEqual(body.model, 'lyria-3.5');
    });
  });

  describe('Gemini platform API fields', () => {
    it('refuses location under googlegenai', async () => {
      const lyria = defineModel(
        'lyria-3.5',
        defaultPluginOptions,
        'googlegenai'
      );
      await assert.rejects(
        lyria.run({ ...minimalRequest, config: { location: 'global' } }),
        {
          status: 'INVALID_ARGUMENT',
          message:
            /config\.location is not supported on the Gemini Developer API\. It needs the Gemini platform API/,
        }
      );
      sinon.assert.notCalled(fetchStub);
    });

    it('passes fields it does not know through under googlegenai', async () => {
      const lyria = defineModel(
        'lyria-3.5',
        defaultPluginOptions,
        'googlegenai'
      );
      mockFetchResponse(mockInteractionResponse);
      await lyria.run({ ...minimalRequest, config: { seed: 1 } });
      const body = JSON.parse(fetchStub.lastCall.args[1].body);
      assert.strictEqual(body.seed, 1);
    });

    it('passes them through under googleai', async () => {
      const lyria = defineModel('lyria-3.5', defaultPluginOptions);
      mockFetchResponse(mockInteractionResponse);
      await lyria.run({
        ...minimalRequest,
        config: { location: 'global', seed: 1 },
      });
      const body = JSON.parse(fetchStub.lastCall.args[1].body);
      assert.strictEqual(body.location, 'global');
      assert.strictEqual(body.seed, 1);
    });
  });

  describe('listActions', () => {
    it('lists only Lyria models that support generateContent', () => {
      // As ListModels returns them (Dec 2026).
      const models: Model[] = [
        {
          name: 'models/lyria-3-clip-preview',
          version: 'lyria-3-clip-preview',
          displayName: 'Lyria 3 Clip Preview',
          description: 'Lyria 3 30s model Preview',
          inputTokenLimit: 1048576,
          outputTokenLimit: 65536,
          supportedGenerationMethods: ['generateContent', 'countTokens'],
          temperature: 1,
          topP: 0.95,
          topK: 64,
          maxTemperature: 2,
        },
        {
          // Streaming only: not callable through this plugin.
          name: 'models/lyria-realtime-exp',
          version: 'lyria-realtime-exp',
          displayName: 'Lyria Realtime Experimental',
          description: 'Lyria Realtime Experimental',
          inputTokenLimit: 1048576,
          outputTokenLimit: 65536,
          supportedGenerationMethods: ['bidiGenerateMusic'],
          modelStage: 'UNSTABLE_EXPERIMENTAL',
        },
      ];
      assert.deepStrictEqual(
        listActions(models).map((a) => a.name),
        ['googleai/lyria-3-clip-preview']
      );
    });
  });

  describe('defineModel', () => {
    it('asks for audio and text by default, as response_format entries', async () => {
      const model = defineModel('lyria-3-clip-preview', defaultPluginOptions);
      mockFetchResponse(mockInteractionResponse);

      await model(minimalRequest, {} as any);

      sinon.assert.calledOnce(fetchStub);
      const fetchArgs = fetchStub.lastCall.args;
      const options = fetchArgs[1];
      const body = JSON.parse(options.body);

      assert.deepStrictEqual(body.response_format, [
        { type: 'audio' },
        { type: 'text' },
      ]);
      assert.strictEqual(body.response_modalities, undefined);
      assert.strictEqual(body.model, 'lyria-3-clip-preview');
    });

    it('sends lyria-3.5 to the Interactions API', async () => {
      const model = defineModel('lyria-3.5', defaultPluginOptions);
      mockFetchResponse(mockInteractionResponse);

      await model(minimalRequest, {} as any);

      sinon.assert.calledOnce(fetchStub);
      const [url, options] = fetchStub.lastCall.args;
      assert.ok(String(url).endsWith('/interactions'), String(url));
      const body = JSON.parse(options.body);
      assert.strictEqual(body.model, 'lyria-3.5');
      assert.deepStrictEqual(body.response_format, [
        { type: 'audio' },
        { type: 'text' },
      ]);
    });

    it('sends explicit responseModalities as response_format entries', async () => {
      const model = defineModel('lyria-3-clip-preview', defaultPluginOptions);
      mockFetchResponse(mockInteractionResponse);

      const request: GenerateRequest<typeof LyriaConfigSchema> = {
        ...minimalRequest,
        config: {
          responseModalities: ['AUDIO'],
        },
      };

      await model(request, {} as any);

      sinon.assert.calledOnce(fetchStub);
      const fetchArgs = fetchStub.lastCall.args;
      const options = fetchArgs[1];
      const body = JSON.parse(options.body);

      assert.deepStrictEqual(body.response_format, { type: 'audio' });
    });

    it('maps usage statistics correctly', async () => {
      const model = defineModel('lyria-3-pro-preview', defaultPluginOptions);
      const usageResponse: GeminiInteraction = {
        ...mockInteractionResponse,
        usage: {
          total_input_tokens: 15,
          total_output_tokens: 500,
          total_tokens: 515,
          total_cached_tokens: 0,
          total_thought_tokens: 0,
          input_tokens_by_modality: [{ modality: 'text', tokens: 15 }],
          output_tokens_by_modality: [
            { modality: 'text', tokens: 100 },
            { modality: 'audio', tokens: 400 },
          ],
        },
      };
      mockFetchResponse(usageResponse);

      const response = await model(minimalRequest, {} as any);

      // Token counts from the API; character and media-part counts from the
      // request and response, as on generateContent models.
      assert.deepStrictEqual(response.usage, {
        inputCharacters: 'Create an acoustic folk song'.length,
        inputImages: 0,
        inputVideos: 0,
        inputAudioFiles: 0,
        outputCharacters: 'Here are the lyrics...'.length,
        outputImages: 0,
        outputVideos: 0,
        outputAudioFiles: 1,
        inputTokens: 15,
        outputTokens: 500,
        totalTokens: 515,
        cachedContentTokens: 0,
        thoughtsTokens: 0,
        custom: {
          inputTextTokens: 15,
          outputTextTokens: 100,
          outputAudioTokens: 400,
        },
      });
    });

    it('returns structured audio and text response', async () => {
      const model = defineModel('lyria-3-pro-preview', defaultPluginOptions);
      mockFetchResponse(mockInteractionResponse);

      const response = await model(minimalRequest, {} as any);

      assert.strictEqual(response.message?.content.length, 2);
      assert.strictEqual(
        response.message.content[0].text,
        'Here are the lyrics...'
      );
      assert.strictEqual(
        response.message.content[1].media?.contentType,
        'audio/mpeg'
      );
      assert.strictEqual(
        response.message.content[1].media?.url,
        'data:audio/mpeg;base64,audio-data'
      );
    });

    it('throws error for failed interaction status', async () => {
      const model = defineModel('lyria-3-pro-preview', defaultPluginOptions);
      const failedResponse: GeminiInteraction = {
        id: 'interaction-123',
        status: 'failed',
      };
      mockFetchResponse(failedResponse);

      await assert.rejects(
        model(minimalRequest, {} as any),
        /Interaction failed/
      );
    });
  });
});
