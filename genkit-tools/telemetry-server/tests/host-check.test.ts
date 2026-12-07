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

import type { LogStore } from '@genkit-ai/tools-common';
import getPort from 'get-port';
import * as http from 'http';
import * as net from 'net';
import { afterEach, describe, expect, it } from 'vitest';
import { startTelemetryServer, stopTelemetryApi } from '../src/index.js';
import type { TraceStore } from '../src/types.js';

const traceStore: TraceStore = {
  init: async () => {},
  save: async () => {},
  load: async (traceId) => ({ traceId, spans: {} }),
  list: async () => ({ traces: [] }),
};
const logStore = { init: async () => {} } as unknown as LogStore;

function get(
  port: number,
  path: string,
  headers: http.OutgoingHttpHeaders
): Promise<http.IncomingMessage> {
  return new Promise((resolve, reject) => {
    const request = http.get(
      { host: '127.0.0.1', port, path, headers },
      (response) => {
        resolve(response);
        request.destroy();
      }
    );
    request.on('error', reject);
  });
}

async function start(host?: string): Promise<number> {
  const port = await getPort();
  await startTelemetryServer({ port, host, traceStore, logStore });
  return port;
}

describe('Host header check', () => {
  afterEach(async () => {
    await stopTelemetryApi();
  });

  it.each(['localhost', 'LocalHost', '127.0.0.1', '127.1.2.3', '[::1]'])(
    'accepts loopback Host %s with and without a port',
    async (name) => {
      const port = await start();
      for (const host of [name, `${name}:${port}`]) {
        const response = await get(port, '/api/__health', { host });
        expect(response.statusCode).toBe(200);
      }
    }
  );

  it.each([
    'evil.test',
    'localhost.evil.test',
    '127.0.0.1.evil.test',
    '[::2]',
    '0.0.0.0',
  ])('refuses Host %s on a loopback server', async (name) => {
    const port = await start();
    for (const host of [name, `${name}:${port}`]) {
      const response = await get(port, '/api/traces', { host });
      expect(response.statusCode).toBe(403);
    }
  });

  it('refuses an HTTP/1.0 request without a Host header on a loopback server', async () => {
    const port = await start();
    const socket = net.connect(port, '127.0.0.1');
    socket.end('GET /api/traces HTTP/1.0\r\n\r\n');
    let raw = '';
    for await (const chunk of socket) raw += chunk;
    expect(raw).toMatch(/^HTTP\/1\.1 403 /);
  });

  it('skips the check when bound to a non loopback host', async () => {
    const port = await start('0.0.0.0');
    const response = await get(port, '/api/traces', {
      host: `devbox.example:${port}`,
    });
    expect(response.statusCode).toBe(200);
  });
});

describe('trace stream CORS', () => {
  afterEach(async () => {
    await stopTelemetryApi();
  });

  it('allows a localhost origin', async () => {
    const port = await start();
    const response = await get(port, '/api/traces/abc/stream', {
      origin: 'http://localhost:4000',
    });
    expect(response.statusCode).toBe(200);
    expect(response.headers['access-control-allow-origin']).toBe(
      'http://localhost:4000'
    );
  });

  it('gives no CORS grant to other origins', async () => {
    const port = await start();
    const response = await get(port, '/api/traces/abc/stream', {
      origin: 'https://evil.test',
    });
    expect(response.headers['access-control-allow-origin']).toBeUndefined();
  });
});
