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

import { genkit } from 'genkit';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  dataConnectTools,
  type DataConnectToolsOptions,
  type ToolsConfig,
} from '../src/beta/data-connect.js';

const TOOLS: ToolsConfig = {
  connector: 'tools',
  location: 'us-central1',
  service: 'svc',
  tools: [
    {
      name: 'ListOrders',
      type: 'query',
      description: 'Lists orders',
      parameters: { type: 'object' },
    },
  ],
};

async function toolNames(options: DataConnectToolsOptions): Promise<string[]> {
  const ai = genkit({ plugins: [dataConnectTools(options)] });
  const actions = await ai.registry.listActions();
  // Keys are `/<action type>/<name>`, and the tool action type is versioned.
  return Object.keys(actions)
    .filter((key) => key.startsWith('/tool'))
    .map((key) => key.replace(/^\/[^/]+\//, ''));
}

describe('dataConnectTools', () => {
  it('takes tool definitions from config alone', async () => {
    expect(await toolNames({ name: 'dc', config: TOOLS })).toEqual([
      'dc/ListOrders',
    ]);
  });

  it('takes tool definitions from configFile alone', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dc-tools-'));
    try {
      const configFile = join(dir, 'tools.json');
      writeFileSync(configFile, JSON.stringify(TOOLS));
      expect(await toolNames({ name: 'dc', configFile })).toEqual([
        'dc/ListOrders',
      ]);
    } finally {
      rmSync(dir, { recursive: true });
    }
  });

  it('rejects options with neither', () => {
    // @ts-expect-error one of config and configFile is required
    expect(() => dataConnectTools({ name: 'dc' })).toThrow(
      /Must supply `config` or `configFile`/
    );
  });
});
