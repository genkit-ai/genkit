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
import { describe, it } from 'node:test';
import { GenkitMcpClient } from '../src/index.js';
import { FakeTransport } from './fakes.js';

/** A transport that records whether a connection was attempted. */
class TrackingTransport extends FakeTransport {
  started = 0;

  async start(): Promise<void> {
    this.started++;
  }
}

function transportWithTool(): TrackingTransport {
  const transport = new TrackingTransport();
  transport.tools.push({
    name: 'testTool',
    inputSchema: {
      type: 'object',
      $schema: 'http://json-schema.org/draft-07/schema#',
    },
    description: 'test tool',
  });
  return transport;
}

describe('GenkitMcpClient', () => {
  describe('disabled server', () => {
    it('does not connect on construction', async () => {
      const ai = genkit({});
      const transport = transportWithTool();
      const client = new GenkitMcpClient({
        name: 'test-mcp-client',
        mcpServer: { transport, disabled: true },
      });

      await client.ready();

      assert.strictEqual(transport.started, 0);
      assert.strictEqual(client.isEnabled(), false);
      assert.deepStrictEqual(await client.getActiveTools(ai), []);
    });

    it('connects when enabled', async () => {
      const ai = genkit({});
      const transport = transportWithTool();
      const client = new GenkitMcpClient({
        name: 'test-mcp-client',
        mcpServer: { transport, disabled: true },
      });
      await client.ready();

      await client.enable();
      try {
        assert.strictEqual(transport.started, 1);
        assert.strictEqual(client.isEnabled(), true);
        const tools = await client.getActiveTools(ai);
        assert.deepStrictEqual(
          tools.map((t) => t.__action.name),
          ['mock-server/testTool']
        );
      } finally {
        await client.disable();
      }
    });
  });

  describe('server whose transport cannot be created', () => {
    // An empty command: there is nothing to connect with.
    const noTransport = { command: '' };

    it('stays disabled when enabled, without hanging later calls', async () => {
      const ai = genkit({});
      const client = new GenkitMcpClient({
        name: 'test-mcp-client',
        mcpServer: { ...noTransport, disabled: true },
      });

      await client.enable();

      assert.strictEqual(client.isEnabled(), false);
      await client.ready();
      assert.deepStrictEqual(await client.getActiveTools(ai), []);
    });

    it('rejects ready() once on startup, then behaves as disabled', async () => {
      const ai = genkit({});
      const client = new GenkitMcpClient({
        name: 'test-mcp-client',
        mcpServer: noTransport,
      });

      await assert.rejects(client.ready(), /valid transport config/);

      assert.strictEqual(client.isEnabled(), false);
      await client.ready();
      assert.deepStrictEqual(await client.getActiveTools(ai), []);
    });
  });
});
