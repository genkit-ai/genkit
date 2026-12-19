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
import { genkit } from 'genkit';
import { logger } from 'genkit/logging';
import { GoogleAuth } from 'google-auth-library';
import { afterEach, beforeEach, describe, it } from 'node:test';
import * as sinon from 'sinon';
import { TEST_ONLY as COMMON_TEST_ONLY } from '../../src/common/utils.js';
import { GemmaConfigSchema } from '../../src/googleai/gemini.js';
import {
  GoogleGenAIDeepResearchConfigSchema,
  GoogleGenAIEmbeddingConfigSchema,
  GoogleGenAIGeminiConfigSchema,
  GoogleGenAIImageConfigSchema,
  GoogleGenAILyriaConfigSchema,
  GoogleGenAITtsConfigSchema,
  GoogleGenAIVideoConfigSchema,
  googleGenAI,
} from '../../src/googlegenai/index.js';
import { LyriaConfigSchema } from '../../src/vertexai/lyria.js';
import type { GlobalClientOptions } from '../../src/vertexai/types.js';
import { TEST_ONLY as VERTEX_UTILS_TEST_ONLY } from '../../src/vertexai/utils.js';
import { VeoConfigSchema } from '../../src/vertexai/veo.js';

const globalOptions: GlobalClientOptions = {
  kind: 'global',
  location: 'global',
  projectId: 'test-project',
  authClient: {
    getAccessToken: async () => 'fake-test-token',
  } as unknown as GoogleAuth,
};

const VEO_PATH = '/background-model/googlegenai/veo-3.1-generate-001';
const GEMMA_PATH = '/model/googlegenai/gemma-4-31b-it';

describe('googleGenAI plugin', () => {
  let originalEnv: NodeJS.ProcessEnv;

  beforeEach(() => {
    originalEnv = { ...process.env };
    process.env.GEMINI_API_KEY = 'test-api-key';
    delete process.env.GOOGLE_GENAI_USE_ENTERPRISE;
    delete process.env.GOOGLE_GENAI_USE_VERTEXAI;
    VERTEX_UTILS_TEST_ONLY.setMockDerivedOptions(globalOptions);
  });

  afterEach(() => {
    process.env = originalEnv;
    VERTEX_UTILS_TEST_ONLY.setMockDerivedOptions(undefined);
  });

  describe('backend', () => {
    it('uses the Gemini Developer API by default, under googlegenai/', async () => {
      const ai = genkit({ plugins: [googleGenAI()] });
      const gemma = await ai.registry.lookupAction(GEMMA_PATH);
      assert.strictEqual(gemma?.__action.name, 'googlegenai/gemma-4-31b-it');
    });

    it('uses the Gemini platform API with enterprise: true', async () => {
      const ai = genkit({ plugins: [googleGenAI({ enterprise: true })] });
      const veo = await ai.registry.lookupAction(VEO_PATH);
      assert.strictEqual(
        veo?.__action.name,
        'googlegenai/veo-3.1-generate-001'
      );
    });

    it('uses the Gemini platform API with GOOGLE_GENAI_USE_ENTERPRISE=true', async () => {
      process.env.GOOGLE_GENAI_USE_ENTERPRISE = 'TRUE';
      const ai = genkit({ plugins: [googleGenAI()] });
      const veo = await ai.registry.lookupAction(VEO_PATH);
      assert.strictEqual(
        veo?.__action.name,
        'googlegenai/veo-3.1-generate-001'
      );
    });

    it('lets enterprise: false win over GOOGLE_GENAI_USE_ENTERPRISE', async () => {
      process.env.GOOGLE_GENAI_USE_ENTERPRISE = 'true';
      const ai = genkit({ plugins: [googleGenAI({ enterprise: false })] });
      await assert.rejects(
        ai.registry.lookupAction(VEO_PATH),
        /only available on the Gemini platform API/
      );
    });

    it('does not read the legacy GOOGLE_GENAI_USE_VERTEXAI', async () => {
      process.env.GOOGLE_GENAI_USE_VERTEXAI = 'true';
      const ai = genkit({ plugins: [googleGenAI()] });
      assert.ok(await ai.registry.lookupAction(GEMMA_PATH));
    });

    it('lists publisher models under googlegenai/ with enterprise: true', async () => {
      const fetchStub = sinon.stub(global, 'fetch').resolves({
        ok: true,
        json: async () => ({
          publisherModels: [
            { name: 'publishers/google/models/gemini-4-carbon' },
            { name: 'publishers/google/models/imagen-3.0-generate-001' },
            { name: 'publishers/google/models/lyria-002' },
            { name: 'publishers/google/models/veo-3.1-generate-001' },
            { name: 'publishers/google/models/deep-research-preview-04-2026' },
            { name: 'publishers/google/models/gemini-embedding-001' },
          ],
        }),
      } as unknown as Response);
      try {
        const actions = await googleGenAI({ enterprise: true }).list!();
        assert.deepStrictEqual(
          actions
            .map((a) => ({ name: a.name, actionType: a.actionType }))
            .sort((a, b) => a.name.localeCompare(b.name)),
          [
            {
              name: 'googlegenai/deep-research-preview-04-2026',
              actionType: 'background-model',
            },
            { name: 'googlegenai/gemini-4-carbon', actionType: 'model' },
            {
              name: 'googlegenai/imagen-3.0-generate-001',
              actionType: 'model',
            },
            { name: 'googlegenai/lyria-002', actionType: 'model' },
            {
              name: 'googlegenai/veo-3.1-generate-001',
              actionType: 'background-model',
            },
          ]
        );
      } finally {
        fetchStub.restore();
      }
    });
  });

  describe('models the selected backend does not serve', () => {
    it('refuses Veo and Imagen on the Gemini Developer API', async () => {
      const ai = genkit({ plugins: [googleGenAI()] });
      await assert.rejects(ai.registry.lookupAction(VEO_PATH), {
        status: 'NOT_FOUND',
        message: /use googleGenAI\(\{ enterprise: true \}\)/,
      });
      await assert.rejects(
        ai.generate({ model: 'googlegenai/virtual-try-on-001', prompt: 'hi' }),
        /only available on the Gemini platform API/
      );
    });

    it('refuses Gemma, Antigravity and transcribe on the Gemini platform API', async () => {
      const ai = genkit({ plugins: [googleGenAI({ enterprise: true })] });
      for (const name of [
        'gemma-4-31b-it',
        'antigravity-preview-09-2026',
        'gemini-3.5-transcribe',
      ]) {
        await assert.rejects(
          ai.generate({ model: `googlegenai/${name}`, prompt: 'hi' }),
          /needs the Gemini Developer API \(enterprise: false\)/
        );
      }
    });

    it('refuses lyria-002 on the Gemini Developer API', async () => {
      const ai = genkit({ plugins: [googleGenAI()] });
      await assert.rejects(
        ai.generate({ model: 'googlegenai/lyria-002', prompt: 'hi' }),
        {
          status: 'NOT_FOUND',
          message: /only available on the Gemini platform API/,
        }
      );
    });

    it('refuses platform-only embedders on the Gemini Developer API', async () => {
      const ai = genkit({ plugins: [googleGenAI()] });
      for (const name of ['text-embedding-005', 'multimodalembedding@001']) {
        await assert.rejects(
          ai.embed({ embedder: `googlegenai/${name}`, content: 'hi' }),
          {
            status: 'NOT_FOUND',
            message: /use googleGenAI\(\{ enterprise: true \}\)/,
          }
        );
      }
    });

    it('serves gemini-embedding-* on the Gemini Developer API', async () => {
      const ai = genkit({ plugins: [googleGenAI()] });
      assert.ok(
        await ai.registry.lookupAction(
          '/embedder/googlegenai/gemini-embedding-2'
        )
      );
    });
  });

  describe('plugin options', () => {
    it('refuses platform options without enterprise', () => {
      assert.throws(() => googleGenAI({ location: 'us-central1' }), {
        status: 'INVALID_ARGUMENT',
        message: /'location' needs enterprise: true/,
      });
      assert.throws(() => googleGenAI({ projectId: 'p' }), /'projectId'/);
    });

    it('refuses Developer API options with GOOGLE_GENAI_USE_ENTERPRISE=true', () => {
      process.env.GOOGLE_GENAI_USE_ENTERPRISE = 'true';
      assert.throws(
        () => googleGenAI({ baseUrl: 'https://example.com' }),
        /'baseUrl' is only used by the Gemini Developer API/
      );
    });

    it('refuses an apiVersion the Gemini platform API does not have', () => {
      process.env.GOOGLE_GENAI_USE_ENTERPRISE = 'true';
      assert.throws(
        () => googleGenAI({ apiVersion: 'v1beta' }),
        /'v1beta' isn't a Gemini platform API version/
      );
    });

    it('accepts the options of the selected backend', () => {
      assert.doesNotThrow(() =>
        googleGenAI({ enterprise: true, location: 'global', projectId: 'p' })
      );
      assert.doesNotThrow(() =>
        googleGenAI({ enterprise: false, baseUrl: 'https://example.com' })
      );
    });
  });

  describe('deprecation warnings', () => {
    it('logs none for googleGenAI on either backend', () => {
      COMMON_TEST_ONLY.resetDeprecationWarnings();
      const warnStub = sinon.stub(logger, 'warn');
      try {
        googleGenAI();
        googleGenAI({ enterprise: true });
        googleGenAI.model('gemini-3.8-flash');
        googleGenAI.model('veo-3.1-generate-001');
        googleGenAI.embedder('gemini-embedding-2');
        const warnings = warnStub
          .getCalls()
          .filter((c) => String(c.args[0]).includes('is deprecated'));
        assert.deepStrictEqual(warnings, []);
      } finally {
        warnStub.restore();
        COMMON_TEST_ONLY.resetDeprecationWarnings();
      }
    });
  });

  describe('googleGenAI.model', () => {
    it('names refs googlegenai/ with the combined config for shared families', () => {
      const cases = [
        ['gemini-3.8-flash', GoogleGenAIGeminiConfigSchema],
        ['gemini-3.8-flash-tts', GoogleGenAITtsConfigSchema],
        ['gemini-nano-banana-2.1', GoogleGenAIImageConfigSchema],
        ['gemini-omni-1.2-flash', GoogleGenAIVideoConfigSchema],
        ['lyria-3-pro-preview', GoogleGenAILyriaConfigSchema],
        ['deep-research-preview-04-2026', GoogleGenAIDeepResearchConfigSchema],
      ] as const;
      for (const [name, schema] of cases) {
        const ref = googleGenAI.model(name);
        assert.strictEqual(ref.name, `googlegenai/${name}`);
        assert.strictEqual(ref.configSchema, schema, name);
      }
    });

    it("uses the backend's config for families on one backend", () => {
      assert.strictEqual(
        googleGenAI.model('gemma-4-31b-it').configSchema,
        GemmaConfigSchema
      );
      assert.strictEqual(
        googleGenAI.model('veo-3.1-generate-001').configSchema,
        VeoConfigSchema
      );
      assert.strictEqual(
        googleGenAI.model('veo-9-new').name,
        'googlegenai/veo-9-new'
      );
      const lyria002 = googleGenAI.model('lyria-002', { seed: 1 });
      assert.strictEqual(lyria002.name, 'googlegenai/lyria-002');
      assert.strictEqual(lyria002.configSchema, LyriaConfigSchema);
      assert.deepStrictEqual(lyria002.config, { seed: 1 });
    });

    it('keeps the config and accepts fields of both backends', () => {
      const ref = googleGenAI.model('gemini-3.8-flash', {
        location: 'global',
        serviceTier: 'flex',
      });
      assert.deepStrictEqual(ref.config, {
        location: 'global',
        serviceTier: 'flex',
      });
      assert.ok(GoogleGenAIGeminiConfigSchema.safeParse(ref.config).success);
    });

    it('strips other namespaces from the name', () => {
      assert.strictEqual(
        googleGenAI.model('googleai/gemini-3.8-flash').name,
        'googlegenai/gemini-3.8-flash'
      );
    });
  });

  describe('googleGenAI.embedder', () => {
    it('names embedders googlegenai/ with the combined config', () => {
      for (const ref of [
        googleGenAI.embedder('gemini-embedding-2'),
        googleGenAI.embedder('text-embedding-005'),
      ]) {
        assert.match(ref.name, /^googlegenai\/(gemini|text)-embedding-/);
        assert.strictEqual(ref.configSchema, GoogleGenAIEmbeddingConfigSchema);
      }
      assert.deepStrictEqual(
        googleGenAI.embedder('multimodalembedding@001').info?.supports?.input,
        ['text', 'image', 'video']
      );
    });
  });
});
