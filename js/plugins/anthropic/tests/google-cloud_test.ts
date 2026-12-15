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

import { AnthropicVertex } from '@anthropic-ai/vertex-sdk';
import * as assert from 'assert';
import { afterEach, before, beforeEach, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  createGoogleCloudClient,
  googleCloud,
  googleCloudClientProvider,
  listModelGardenModelIds,
  modelGardenPageFetcher,
  resolveGoogleCloud,
  type ModelGardenPageFetcher,
} from '../src/google-cloud.js';
import { createRecordingClient } from './mocks/recording-client.js';

const ENV_KEYS = [
  'GOOGLE_CLOUD_PROJECT',
  'GCLOUD_PROJECT',
  'GOOGLE_CLOUD_LOCATION',
  'ANTHROPIC_VERTEX_PROJECT_ID',
  'ANTHROPIC_VERTEX_BASE_URL',
  'CLOUD_ML_REGION',
] as const;

/** Clears the env vars these tests read, and restores them afterwards. */
function isolateEnv() {
  const saved = new Map<string, string | undefined>();
  beforeEach(() => {
    for (const key of ENV_KEYS) {
      saved.set(key, process.env[key]);
      delete process.env[key];
    }
  });
  afterEach(() => {
    for (const key of ENV_KEYS) {
      const value = saved.get(key);
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });
}

describe('googleCloud', () => {
  it('returns a tagged backend with the given options', () => {
    assert.deepStrictEqual(
      googleCloud({ projectId: 'my-project', location: 'us-east5' }),
      { kind: 'googleCloud', projectId: 'my-project', location: 'us-east5' }
    );
  });

  it('works without options', () => {
    assert.deepStrictEqual(googleCloud(), { kind: 'googleCloud' });
  });
});

describe('resolveGoogleCloud', () => {
  isolateEnv();

  it('defaults to the global location and leaves the project to the SDK', () => {
    assert.deepStrictEqual(resolveGoogleCloud(googleCloud()), {
      projectId: undefined,
      location: 'global',
    });
  });

  it('reads GOOGLE_CLOUD_PROJECT before GCLOUD_PROJECT', () => {
    process.env.GCLOUD_PROJECT = 'gcloud-project';
    assert.strictEqual(
      resolveGoogleCloud(googleCloud()).projectId,
      'gcloud-project'
    );
    process.env.GOOGLE_CLOUD_PROJECT = 'google-cloud-project';
    assert.strictEqual(
      resolveGoogleCloud(googleCloud()).projectId,
      'google-cloud-project'
    );
  });

  it('reads GOOGLE_CLOUD_LOCATION', () => {
    process.env.GOOGLE_CLOUD_LOCATION = 'europe-west1';
    assert.strictEqual(
      resolveGoogleCloud(googleCloud()).location,
      'europe-west1'
    );
  });

  it('prefers explicit options over the environment', () => {
    process.env.GOOGLE_CLOUD_PROJECT = 'env-project';
    process.env.GOOGLE_CLOUD_LOCATION = 'europe-west1';
    assert.deepStrictEqual(
      resolveGoogleCloud(
        googleCloud({ projectId: 'my-project', location: 'us-east5' })
      ),
      { projectId: 'my-project', location: 'us-east5' }
    );
  });
});

describe('createGoogleCloudClient', () => {
  isolateEnv();

  before(() => {
    // The SDK starts loading credentials as soon as the client is made, and
    // may finish after the test. A fake credentials file keeps that offline
    // (no token is fetched until a request is sent). Left set on purpose:
    // each test file runs in its own process.
    process.env.GOOGLE_APPLICATION_CREDENTIALS = fileURLToPath(
      new URL('./fixtures/fake-adc.json', import.meta.url)
    );
  });

  it('makes an AnthropicVertex client for the resolved place', async () => {
    const client = await createGoogleCloudClient({
      projectId: 'my-project',
      location: 'us-east5',
    });
    assert.ok(client instanceof AnthropicVertex);
    assert.strictEqual(client.region, 'us-east5');
    assert.strictEqual(client.projectId, 'my-project');
    assert.strictEqual(
      client.baseURL,
      'https://us-east5-aiplatform.googleapis.com/v1'
    );
  });

  it('uses the global endpoint for the global location', async () => {
    const client = await createGoogleCloudClient({ location: 'global' });
    assert.ok(client instanceof AnthropicVertex);
    assert.strictEqual(client.baseURL, 'https://aiplatform.googleapis.com/v1');
  });

  it('gives the same client on every call', async () => {
    const getClient = googleCloudClientProvider(
      googleCloud({ projectId: 'my-project' })
    );
    const first = await getClient();
    const second = await getClient();
    assert.strictEqual(first, second);
  });

  it('uses the plugin location when the request gives none', async () => {
    const getClient = googleCloudClientProvider(
      googleCloud({ projectId: 'my-project', location: 'europe-west1' })
    );
    const client = await getClient();
    assert.ok(client instanceof AnthropicVertex);
    assert.strictEqual(client.region, 'europe-west1');
    assert.strictEqual(await getClient('europe-west1'), client);
  });

  it('keeps one client per requested location', async () => {
    const getClient = googleCloudClientProvider(
      googleCloud({ projectId: 'my-project' })
    );
    const east = await getClient('us-east5');
    const europe = await getClient('europe-west1');
    assert.ok(east instanceof AnthropicVertex);
    assert.ok(europe instanceof AnthropicVertex);
    assert.notStrictEqual(east, europe);
    assert.strictEqual(east.region, 'us-east5');
    assert.strictEqual(east.projectId, 'my-project');
    assert.strictEqual(
      east.baseURL,
      'https://us-east5-aiplatform.googleapis.com/v1'
    );
    assert.strictEqual(europe.region, 'europe-west1');
    assert.strictEqual(
      europe.baseURL,
      'https://europe-west1-aiplatform.googleapis.com/v1'
    );
    assert.strictEqual(await getClient('us-east5'), east);
    // The plugin location (global) is a separate client again.
    const global = await getClient();
    assert.ok(global instanceof AnthropicVertex);
    assert.strictEqual(global.region, 'global');
  });
});

/** A Model Garden entry as Vertex AI lists it. */
function publisherModel(name: string, versionId = 'default') {
  return {
    name,
    versionId,
    openSourceCategory: 'PROPRIETARY',
    launchStage: 'GA',
    supportedActions: {},
  };
}

/** Serves the given pages, keyed by page token ('' for the first page). */
function fakePages(pages: Record<string, unknown>): {
  fetchPage: ModelGardenPageFetcher;
  tokens: Array<string | undefined>;
} {
  const tokens: Array<string | undefined> = [];
  return {
    tokens,
    fetchPage: async (pageToken) => {
      tokens.push(pageToken);
      return pages[pageToken ?? ''];
    },
  };
}

describe('listModelGardenModelIds', () => {
  it('lists the model IDs from every page', async () => {
    const { fetchPage, tokens } = fakePages({
      '': {
        publisherModels: [
          publisherModel(
            'publishers/anthropic/models/claude-haiku-4-5',
            '20251001'
          ),
          publisherModel('publishers/anthropic/models/claude-opus-4-6'),
        ],
        nextPageToken: 'page-2',
      },
      'page-2': {
        publisherModels: [
          publisherModel('publishers/anthropic/models/claude-sonnet-5-5'),
        ],
      },
    });
    assert.deepStrictEqual(await listModelGardenModelIds(fetchPage), [
      'claude-haiku-4-5',
      'claude-opus-4-6',
      'claude-sonnet-5-5',
    ]);
    assert.deepStrictEqual(tokens, [undefined, 'page-2']);
  });

  it('ignores names that are not Anthropic models', async () => {
    const { fetchPage } = fakePages({
      '': {
        publisherModels: [
          publisherModel('publishers/google/models/gemini-2.5-flash'),
          publisherModel('publishers/anthropic/models/claude-haiku-4-5'),
          publisherModel('publishers/anthropic/models/'),
          publisherModel('publishers/anthropic/models/claude/extra'),
          publisherModel('claude-opus-4-6'),
        ],
      },
    });
    assert.deepStrictEqual(await listModelGardenModelIds(fetchPage), [
      'claude-haiku-4-5',
    ]);
  });

  it('lists nothing when the response has no models', async () => {
    const { fetchPage } = fakePages({ '': {} });
    assert.deepStrictEqual(await listModelGardenModelIds(fetchPage), []);
  });

  it('refuses an unexpected response', async () => {
    const { fetchPage } = fakePages({
      '': { publisherModels: [{ versionId: 'default' }] },
    });
    await assert.rejects(
      listModelGardenModelIds(fetchPage),
      /Unexpected response from the Vertex AI Model Garden models list/
    );
  });

  it('stops when a page token repeats', async () => {
    const { fetchPage } = fakePages({
      '': { publisherModels: [], nextPageToken: 'again' },
      again: { publisherModels: [], nextPageToken: 'again' },
    });
    await assert.rejects(
      listModelGardenModelIds(fetchPage),
      /repeated the page token again/
    );
  });
});

describe('modelGardenPageFetcher', () => {
  it('asks the global Model Garden for the first page, billed to the project', async () => {
    const reply = { publisherModels: [] };
    const { client, requests } = createRecordingClient(reply);
    const fetchPage = modelGardenPageFetcher(async () => client, 'my-project');
    assert.deepStrictEqual(await fetchPage(), reply);
    assert.strictEqual(requests.length, 1);
    assert.strictEqual(
      requests[0].url,
      'https://aiplatform.googleapis.com/v1beta1/publishers/anthropic/models?pageSize=100'
    );
    assert.strictEqual(
      requests[0].headers.get('x-goog-user-project'),
      'my-project'
    );
  });

  it('asks for the next page with its token', async () => {
    const { client, requests } = createRecordingClient({});
    const fetchPage = modelGardenPageFetcher(async () => client, 'my-project');
    await fetchPage('page-2');
    assert.strictEqual(
      requests[0].url,
      'https://aiplatform.googleapis.com/v1beta1/publishers/anthropic/models?pageSize=100&pageToken=page-2'
    );
  });

  it('sends no x-goog-user-project when the project is unknown', async () => {
    const { client, requests } = createRecordingClient({});
    const fetchPage = modelGardenPageFetcher(async () => client, undefined);
    await fetchPage();
    assert.strictEqual(requests[0].headers.get('x-goog-user-project'), null);
  });
});
