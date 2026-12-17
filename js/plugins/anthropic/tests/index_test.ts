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
import { GenkitError, genkit, type ActionMetadata } from 'genkit';
import { logger } from 'genkit/logging';
import type { ModelInfo } from 'genkit/model';
import { afterEach, beforeEach, describe, it } from 'node:test';
import type { ModelGardenPageFetcher } from '../src/google-cloud.js';
import anthropic, { googleCloud } from '../src/index.js';
import { TEST_ONLY, type KnownClaudeModels } from '../src/models.js';
import {
  PluginOptions,
  __testClient,
  __testModelGardenPages,
  type InternalPluginOptions,
} from '../src/types.js';
import { createRecordingClient, isRecord } from './mocks/recording-client.js';

import { createMockAnthropicClient } from './mocks/anthropic-client.js';

const { KNOWN_MODELS } = TEST_ONLY;

function getModelInfo(
  metadata: ActionMetadata | undefined
): ModelInfo | undefined {
  return metadata?.metadata?.model as ModelInfo | undefined;
}

describe('Anthropic Plugin', () => {
  it('should register all supported Claude models', async () => {
    const mockClient = createMockAnthropicClient();

    const ai = genkit({
      plugins: [anthropic({ [__testClient]: mockClient } as PluginOptions)],
    });

    for (const modelName of Object.keys(KNOWN_MODELS)) {
      const modelPath = `/model/anthropic/${modelName}`;
      const expectedBaseName = `anthropic/${modelName}`;
      const model = await ai.registry.lookupAction(modelPath);
      assert.ok(model, `${modelName} should be registered at ${modelPath}`);
      assert.strictEqual(model?.__action.name, expectedBaseName);
    }
  });

  it('should throw error when API key is missing', () => {
    // Save original env var if it exists
    const originalApiKey = process.env.ANTHROPIC_API_KEY;
    delete process.env.ANTHROPIC_API_KEY;

    try {
      assert.throws(() => {
        anthropic({} as PluginOptions);
      }, /Please pass in the API key or set the ANTHROPIC_API_KEY environment variable/);
    } finally {
      // Restore original env var
      if (originalApiKey !== undefined) {
        process.env.ANTHROPIC_API_KEY = originalApiKey;
      }
    }
  });

  it('should use API key from environment variable', () => {
    // Save original env var if it exists
    const originalApiKey = process.env.ANTHROPIC_API_KEY;
    const testApiKey = 'test-api-key-from-env';

    try {
      // Set test API key
      process.env.ANTHROPIC_API_KEY = testApiKey;

      // Plugin should initialize without throwing
      const plugin = anthropic({} as PluginOptions);
      assert.ok(plugin);
      assert.strictEqual(plugin.name, 'anthropic');
    } finally {
      // Restore original env var
      if (originalApiKey !== undefined) {
        process.env.ANTHROPIC_API_KEY = originalApiKey;
      } else {
        delete process.env.ANTHROPIC_API_KEY;
      }
    }
  });

  it('should resolve models dynamically via resolve function', async () => {
    const mockClient = createMockAnthropicClient();
    const plugin = anthropic({ [__testClient]: mockClient } as PluginOptions);

    assert.ok(plugin.resolve, 'Plugin should have resolve method');

    // Test resolving a valid model
    const validModel = plugin.resolve!('model', 'claude-haiku-4-5');
    assert.ok(validModel, 'Should resolve valid model');
    assert.strictEqual(typeof validModel, 'function');

    // Test resolving an unknown model name - should return a model action
    // (following Google GenAI pattern: accept any model name, let API validate)
    const unknownModel = plugin.resolve!('model', 'unknown-model-xyz');
    assert.ok(unknownModel, 'Should resolve unknown model name');
    assert.strictEqual(
      typeof unknownModel,
      'function',
      'Should return a model action'
    );

    // Test resolving with invalid action type (using 'tool' as invalid for this context)
    const invalidActionType = plugin.resolve!('tool', 'claude-haiku-4-5');
    assert.strictEqual(
      invalidActionType,
      undefined,
      'Should return undefined for invalid action type'
    );
  });

  it('should list available models from API', async () => {
    const mockClient = createMockAnthropicClient({
      modelList: [
        { id: 'claude-haiku-4-5', display_name: 'Claude 4.5 Haiku' },
        {
          id: 'claude-haiku-4-5-latest',
          display_name: 'Claude 4.5 Haiku Latest',
        },
        { id: 'claude-sonnet-4-6', display_name: 'Claude Sonnet 4.6' },
        { id: 'claude-opus-5-5', display_name: 'Claude Opus 5.5' },
        { id: 'claude-new-5-20251212', display_name: 'Claude New 5' },
        { id: 'claude-experimental-latest' },
      ],
    });

    const plugin = anthropic({ [__testClient]: mockClient } as PluginOptions);
    assert.ok(plugin.list, 'Plugin should have list method');

    const models = await plugin.list!();

    assert.ok(Array.isArray(models), 'Should return an array');
    assert.ok(models.length > 0, 'Should return at least one model');

    const names = models.map((model) => model.name).sort();
    // Models are listed with their full IDs from the API (no normalization)
    assert.ok(
      names.includes('anthropic/claude-haiku-4-5'),
      'Known model should be listed with full model ID from API'
    );
    assert.ok(
      names.includes('anthropic/claude-haiku-4-5-latest'),
      'Latest variant should be listed separately'
    );
    assert.ok(
      names.includes('anthropic/claude-sonnet-4-6'),
      'Known Claude Sonnet 4.6 model should be listed with full model ID'
    );
    assert.ok(
      names.includes('anthropic/claude-opus-5-5'),
      'Known Claude Opus 5.5 model should be listed with full model ID'
    );
    assert.ok(
      names.includes('anthropic/claude-new-5-20251212'),
      'Unknown model IDs should surface as-is'
    );
    assert.ok(
      names.includes('anthropic/claude-experimental-latest'),
      'Latest-suffixed unknown models should be surfaced'
    );

    const haikuMetadata = models.find(
      (model) => model.name === 'anthropic/claude-haiku-4-5'
    );
    assert.ok(haikuMetadata, 'Haiku metadata should exist');
    const haikuInfo = getModelInfo(haikuMetadata);
    assert.ok(haikuInfo, 'Haiku model info should exist');

    const newModelMetadata = models.find(
      (model) => model.name === 'anthropic/claude-new-5-20251212'
    );
    assert.ok(newModelMetadata, 'New model metadata should exist');
    const newModelInfo = getModelInfo(newModelMetadata);
    assert.deepStrictEqual(
      newModelInfo?.supports?.output,
      ['text'],
      'Unknown models should fall back to text-only output'
    );
    assert.strictEqual(newModelInfo?.supports?.constrained, undefined);

    const experimentalMetadata = models.find(
      (model) => model.name === 'anthropic/claude-experimental-latest'
    );
    assert.ok(experimentalMetadata, 'Experimental model metadata should exist');

    // Verify mock was called
    const listStub = mockClient.beta.models.list as any;
    assert.strictEqual(
      listStub.mock.calls.length,
      1,
      'beta.models.list should be called once'
    );
  });

  it('should cache list results on subsequent calls?', async () => {
    const mockClient = createMockAnthropicClient({
      modelList: [{ id: 'claude-haiku-4-5', display_name: 'Claude 4.5 Haiku' }],
    });

    const plugin = anthropic({ [__testClient]: mockClient } as PluginOptions);
    assert.ok(plugin.list, 'Plugin should have list method');

    // First call
    const firstResult = await plugin.list!();
    assert.ok(firstResult, 'First call should return results');

    // Second call
    const secondResult = await plugin.list!();
    assert.ok(secondResult, 'Second call should return results');

    // Verify both results are the same (reference equality for cache)
    assert.strictEqual(
      firstResult,
      secondResult,
      'Results should be cached (same reference)'
    );

    // Verify models.list was only called once due to caching
    const listStub = mockClient.beta.models.list as any;
    assert.strictEqual(
      listStub.mock.calls.length,
      1,
      'beta.models.list should only be called once due to caching'
    );
  });
});

describe('Known model list', () => {
  const CURRENT_MODELS: KnownClaudeModels[] = [
    'claude-fable-5-2',
    'claude-fable-5-1',
    'claude-fable-5',
    'claude-opus-5-5',
    'claude-opus-5',
    'claude-opus-4-8',
    'claude-opus-4-7',
    'claude-opus-4-6',
    'claude-opus-4-5',
    'claude-sonnet-5-5',
    'claude-sonnet-5',
    'claude-sonnet-4-6',
    'claude-haiku-5-5',
    'claude-haiku-4-5',
  ];

  it('lists exactly the current models', () => {
    assert.deepStrictEqual(
      Object.keys(KNOWN_MODELS).sort(),
      [...CURRENT_MODELS].sort()
    );
  });
});

describe('Per-request API key support', () => {
  it('should not throw when initialized with apiKey: false', () => {
    const originalApiKey = process.env.ANTHROPIC_API_KEY;
    delete process.env.ANTHROPIC_API_KEY;

    try {
      const plugin = anthropic({ apiKey: false });
      assert.ok(plugin, 'Plugin should be created with apiKey: false');
      assert.strictEqual(plugin.name, 'anthropic');
    } finally {
      if (originalApiKey !== undefined) {
        process.env.ANTHROPIC_API_KEY = originalApiKey;
      }
    }
  });

  it('should throw specific error when apiKey: false and no config.apiKey provided at request time', async () => {
    const originalApiKey = process.env.ANTHROPIC_API_KEY;
    delete process.env.ANTHROPIC_API_KEY;

    try {
      const plugin = anthropic({ apiKey: false });
      const modelAction = plugin.resolve!('model', 'claude-3-5-haiku') as any;

      await assert.rejects(
        async () => {
          await modelAction(
            { messages: [{ role: 'user', content: [{ text: 'Hi' }] }] },
            {
              streamingRequested: false,
              sendChunk: () => {},
              abortSignal: new AbortController().signal,
            }
          );
        },
        /API key must be provided via config\.apiKey when plugin is initialized with apiKey: false/,
        'Should throw specific error about missing per-request API key'
      );
    } finally {
      if (originalApiKey !== undefined) {
        process.env.ANTHROPIC_API_KEY = originalApiKey;
      }
    }
  });
});

describe('Anthropic resolve helpers', () => {
  it('should resolve model names without anthropic/ prefix', () => {
    const mockClient = createMockAnthropicClient();
    const plugin = anthropic({ [__testClient]: mockClient } as PluginOptions);

    const action = plugin.resolve?.('model', 'claude-haiku-4-5');
    assert.ok(action, 'Should resolve model without prefix');
    assert.strictEqual(typeof action, 'function');
  });

  it('anthropic.model should return model reference with config', () => {
    const reference = anthropic.model('claude-haiku-4-5', {
      temperature: 0.25,
    });

    const referenceAny = reference as any;
    assert.ok(referenceAny, 'Model reference should be created');
    assert.ok(referenceAny.name.includes('claude-haiku-4-5'));
    assert.strictEqual(referenceAny.config?.temperature, 0.25);
  });

  it('should apply system prompt caching when caching is enabled', async () => {
    const mockClient = createMockAnthropicClient();
    const plugin = anthropic({
      [__testClient]: mockClient,
    } as PluginOptions);

    const action = plugin.resolve?.('model', 'claude-haiku-4-5');
    assert.ok(action, 'Action should be resolved');

    const abortSignal = new AbortController().signal;
    await (action as any)(
      {
        messages: [
          {
            role: 'system',
            content: [
              {
                text: 'You are helpful.',
                metadata: { cache_control: { type: 'ephemeral', ttl: '5m' } },
              },
            ],
          },
        ],
      },
      { streamingRequested: false, sendChunk: () => {}, abortSignal }
    );

    const createStub = mockClient.messages.create as any;
    assert.strictEqual(createStub.mock.calls.length, 1);
    const requestBody = createStub.mock.calls[0].arguments[0];
    assert.ok(Array.isArray(requestBody.system));
    assert.strictEqual(requestBody.system[0].cache_control?.type, 'ephemeral');
  });
});

describe('Google Cloud backend', () => {
  const savedApiKey = process.env.ANTHROPIC_API_KEY;
  beforeEach(() => {
    delete process.env.ANTHROPIC_API_KEY;
  });
  afterEach(() => {
    if (savedApiKey === undefined) delete process.env.ANTHROPIC_API_KEY;
    else process.env.ANTHROPIC_API_KEY = savedApiKey;
  });

  /** A plugin on the Google Cloud backend whose requests are recorded. */
  function recordedGoogleCloudApp(apiVersion?: 'stable' | 'beta') {
    const { client, requests } = createRecordingClient();
    const options: InternalPluginOptions = {
      backend: googleCloud({ projectId: 'my-project' }),
      apiVersion,
      [__testClient]: client,
    };
    return { ai: genkit({ plugins: [anthropic(options)] }), requests };
  }

  it('needs no ANTHROPIC_API_KEY', () => {
    const plugin = anthropic({ backend: googleCloud() });
    assert.strictEqual(plugin.name, 'anthropic');
  });

  it('refuses a plugin apiKey', () => {
    assert.throws(
      () => anthropic({ apiKey: 'key', backend: googleCloud() }),
      /apiKey is not used with the Google Cloud backend/
    );
  });

  it('refuses googleCloud() options it does not know', () => {
    // As made by another package's googleCloud(): the extra keys type-check.
    const backend = { ...googleCloud(), googleAuth: {}, apiVersion: 'v1' };
    assert.throws(
      () => anthropic({ backend }),
      /Unknown Google Cloud backend options googleAuth, apiVersion: the anthropic plugin's googleCloud\(\) takes projectId and location/
    );
  });

  it('refuses a misspelled googleCloud() option', () => {
    // Plain JavaScript can pass any key; this object type-checks as well.
    const backend = { ...googleCloud(), projectID: 'p' };
    assert.throws(
      () => anthropic({ backend }),
      /Unknown Google Cloud backend option projectID:/
    );
  });

  it('refuses apiKey: false', () => {
    assert.throws(
      () => anthropic({ apiKey: false, backend: googleCloud() }),
      /apiKey is not used with the Google Cloud backend/
    );
  });

  it('accepts unknown options left undefined', () => {
    const backend = {
      ...googleCloud(),
      googleAuth: undefined,
      apiVersion: undefined,
    };
    assert.strictEqual(anthropic({ backend }).name, 'anthropic');
  });

  /** Expects `generate` to be refused for the malformed `location`. */
  async function assertLocationRefused(
    generate: () => Promise<unknown>,
    location: string
  ) {
    await assert.rejects(
      generate,
      (e: unknown) =>
        e instanceof GenkitError &&
        e.status === 'INVALID_ARGUMENT' &&
        e.message.includes(
          `${JSON.stringify(location)} is not a valid Vertex AI location`
        )
    );
  }

  // No test client here, so the real Vertex AI client provider runs; the
  // location is refused before any client is made, so nothing goes out.
  it('refuses a malformed per-request config.location', async () => {
    const ai = genkit({
      plugins: [anthropic({ backend: googleCloud({ projectId: 'p' }) })],
    });
    const location = 'evil.example.com/';
    await assertLocationRefused(
      async () =>
        (
          await ai.generate({
            model: 'anthropic/claude-haiku-4-5',
            prompt: 'Hi',
            config: { location },
          })
        ).throwIfError(),
      location
    );
  });

  it('refuses a malformed plugin location at request time', async () => {
    const location = 'us-east5.evil.example.com#';
    const ai = genkit({
      plugins: [
        anthropic({ backend: googleCloud({ projectId: 'p', location }) }),
      ],
    });
    await assertLocationRefused(
      async () =>
        (
          await ai.generate({
            model: 'anthropic/claude-haiku-4-5',
            prompt: 'Hi',
          })
        ).throwIfError(),
      location
    );
  });

  it('registers the known models under the same names', async () => {
    const { ai } = recordedGoogleCloudApp();
    for (const modelName of Object.keys(KNOWN_MODELS)) {
      const model = await ai.registry.lookupAction(
        `/model/anthropic/${modelName}`
      );
      assert.ok(model, `${modelName} should be registered`);
    }
  });

  /** A Google Cloud plugin whose Model Garden list comes from `fetchPage`. */
  function modelGardenPlugin(fetchPage: ModelGardenPageFetcher) {
    const options: InternalPluginOptions = {
      backend: googleCloud({ projectId: 'my-project' }),
      [__testModelGardenPages]: fetchPage,
    };
    return anthropic(options);
  }

  it('lists the Claude models Model Garden offers', async () => {
    const tokens: Array<string | undefined> = [];
    const plugin = modelGardenPlugin(async (pageToken) => {
      tokens.push(pageToken);
      return pageToken
        ? {
            publisherModels: [
              { name: 'publishers/anthropic/models/claude-new-6' },
            ],
          }
        : {
            publisherModels: [
              {
                name: 'publishers/anthropic/models/claude-haiku-4-5',
                versionId: '20251001',
                launchStage: 'GA',
              },
            ],
            nextPageToken: 'page-2',
          };
    });
    const models = await plugin.list?.();
    assert.ok(models);
    assert.deepStrictEqual(
      models.map((model) => model.name),
      ['anthropic/claude-haiku-4-5', 'anthropic/claude-new-6']
    );
    assert.deepStrictEqual(tokens, [undefined, 'page-2']);
    // Known models get their own info, others the generic info.
    assert.deepStrictEqual(
      getModelInfo(models[0])?.supports,
      KNOWN_MODELS['claude-haiku-4-5'].info?.supports
    );
    assert.deepStrictEqual(getModelInfo(models[1])?.supports?.output, ['text']);
    // The list is cached.
    assert.strictEqual(await plugin.list?.(), models);
    assert.strictEqual(tokens.length, 2);
  });

  it('lists nothing when Model Garden fails, and tries again next time', async () => {
    let calls = 0;
    const plugin = modelGardenPlugin(async () => {
      calls++;
      if (calls === 1) throw new Error('PERMISSION_DENIED');
      return {
        publisherModels: [
          { name: 'publishers/anthropic/models/claude-haiku-4-5' },
        ],
      };
    });
    assert.deepStrictEqual(await plugin.list?.(), []);
    const models = await plugin.list?.();
    assert.deepStrictEqual(
      models?.map((model) => model.name),
      ['anthropic/claude-haiku-4-5']
    );
    assert.strictEqual(calls, 2);
  });

  it('warns only once when Model Garden keeps failing', async (t) => {
    const warn = t.mock.method(logger, 'warn', () => {});
    const plugin = modelGardenPlugin(async () => {
      throw new Error('PERMISSION_DENIED');
    });
    assert.deepStrictEqual(await plugin.list?.(), []);
    assert.deepStrictEqual(await plugin.list?.(), []);
    assert.strictEqual(warn.mock.callCount(), 1);
    assert.match(
      String(warn.mock.calls[0].arguments[0]),
      /Couldn't list the Claude models from Vertex AI Model Garden.*PERMISSION_DENIED/
    );
  });

  it('refuses a per-request config.apiKey', async () => {
    const { ai, requests } = recordedGoogleCloudApp();
    // generate() reports model errors on the response; throwIfError() throws.
    await assert.rejects(
      async () =>
        (
          await ai.generate({
            model: 'anthropic/claude-haiku-4-5',
            prompt: 'Hi',
            config: { apiKey: 'key' },
          })
        ).throwIfError(),
      (e: unknown) =>
        e instanceof GenkitError &&
        e.status === 'INVALID_ARGUMENT' &&
        /config\.apiKey is not used with the Google Cloud backend/.test(
          e.message
        )
    );
    assert.strictEqual(requests.length, 0);
  });

  const apiVersions: Array<'stable' | 'beta'> = ['stable', 'beta'];
  for (const apiVersion of apiVersions) {
    it(`never sends config.location in the body (${apiVersion})`, async () => {
      const { ai, requests } = recordedGoogleCloudApp(apiVersion);
      await ai.generate({
        model: 'anthropic/claude-haiku-4-5',
        prompt: 'Hi',
        config: { location: 'us-east5' },
      });
      assert.strictEqual(requests.length, 1);
      const body = requests[0].body;
      assert.ok(isRecord(body));
      assert.ok(!('location' in body));
    });
  }

  it('refuses config.location without the Google Cloud backend', async () => {
    const { client, requests } = createRecordingClient();
    const options: InternalPluginOptions = { [__testClient]: client };
    const ai = genkit({ plugins: [anthropic(options)] });
    await assert.rejects(
      async () =>
        (
          await ai.generate({
            model: 'anthropic/claude-haiku-4-5',
            prompt: 'Hi',
            config: { location: 'us-east5' },
          })
        ).throwIfError(),
      (e: unknown) =>
        e instanceof GenkitError &&
        e.status === 'INVALID_ARGUMENT' &&
        /config\.location is only used with the Google Cloud backend/.test(
          e.message
        )
    );
    assert.strictEqual(requests.length, 0);
  });

  it('sends the model name as written', async () => {
    const { ai, requests } = recordedGoogleCloudApp();
    await ai.generate({
      model: 'anthropic/claude-sonnet-4-5@20250929',
      prompt: 'Hi',
    });
    const body = requests[0]?.body;
    assert.ok(isRecord(body));
    assert.strictEqual(body.model, 'claude-sonnet-4-5@20250929');
  });

  it('sends only the task-budgets beta header by default on the beta API', async () => {
    const { ai, requests } = recordedGoogleCloudApp('beta');
    await ai.generate({ model: 'anthropic/claude-haiku-4-5', prompt: 'Hi' });
    assert.strictEqual(requests.length, 1);
    assert.strictEqual(
      requests[0].headers.get('anthropic-beta'),
      'task-budgets-2026-03-13'
    );
  });

  it('still sends the betas a request asks for', async () => {
    const { ai, requests } = recordedGoogleCloudApp('beta');
    await ai.generate({
      model: 'anthropic/claude-haiku-4-5',
      prompt: 'Hi',
      config: { betas: ['context-1m-2025-08-07'] },
    });
    assert.strictEqual(
      requests[0].headers.get('anthropic-beta'),
      'context-1m-2025-08-07'
    );
  });

  it('keeps the default betas on the Anthropic API', async () => {
    const { client, requests } = createRecordingClient();
    const options: InternalPluginOptions = {
      apiVersion: 'beta',
      [__testClient]: client,
    };
    const ai = genkit({ plugins: [anthropic(options)] });
    await ai.generate({ model: 'anthropic/claude-haiku-4-5', prompt: 'Hi' });
    assert.ok(
      requests[0].headers
        .get('anthropic-beta')
        ?.includes('files-api-2025-04-14')
    );
  });
});
