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
import http from 'http';
import type { AddressInfo } from 'net';
import { onTestFinished, vi } from 'vitest';
import {
  createTelemetryApp,
  type TelemetryAppParams,
  type TraceStore,
} from '../../src/index.js';

export interface TestHttpResponse {
  status: number;
  headers: http.IncomingHttpHeaders;
  body: Buffer;
  text: string;
  json: <T = any>() => T;
}

export interface TestRequestOptions {
  headers?: http.OutgoingHttpHeaders;
}

export interface StubStoresOverrides {
  traceStore?: Partial<TraceStore>;
  logStore?: Partial<LogStore>;
}

export interface TelemetryServerHarness {
  server: http.Server;
  port: number;
  url: string;
  traceStore: TraceStore;
  logStore: LogStore;
  get: (
    path: string,
    options?: TestRequestOptions
  ) => Promise<TestHttpResponse>;
  post: (
    path: string,
    body?: unknown,
    options?: TestRequestOptions
  ) => Promise<TestHttpResponse>;
  close: () => Promise<void>;
}

async function closeServer(server: http.Server): Promise<void> {
  if (!server.listening) return;
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
}

/**
 * Lightweight native `http.request` client backing `get`/`post` on the harness.
 * Uses `http.request` (rather than `fetch` or `axios`) so tests can send
 * arbitrary headers (including `Host` / `Origin` for middleware checks), avoid
 * pooled keep-alive sockets (`agent: false`), and assert 4xx/5xx responses
 * without throwing.
 */
function httpRequest(
  port: number,
  method: 'GET' | 'POST',
  reqPath: string,
  body?: unknown,
  options?: TestRequestOptions
): Promise<TestHttpResponse> {
  return new Promise((resolve, reject) => {
    const headers: http.OutgoingHttpHeaders = { ...options?.headers };
    let payload: string | Buffer | undefined;

    if (body !== undefined) {
      if (typeof body === 'string' || Buffer.isBuffer(body)) {
        payload = body;
      } else {
        payload = JSON.stringify(body);
        const hasContentType = Object.keys(headers).some(
          (k) => k.toLowerCase() === 'content-type'
        );
        if (!hasContentType) {
          headers['content-type'] = 'application/json';
        }
      }
      headers['content-length'] = Buffer.byteLength(payload);
    }

    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: reqPath,
        method,
        headers,
        agent: false,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('error', reject);
        res.on('data', (chunk: Buffer) => chunks.push(chunk));
        res.on('end', () => {
          const body = Buffer.concat(chunks);
          const text = body.toString('utf8');
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body,
            text,
            json: <T = any>() => JSON.parse(text) as T,
          });
        });
      }
    );

    req.on('error', reject);
    if (payload !== undefined) {
      req.write(payload);
    }
    req.end();
  });
}

/**
 * Creates stubbed `TraceStore` and `LogStore` instances backed by `vi.fn()`
 * with sensible empty defaults and optional method overrides.
 */
export function createStubStores(overrides?: StubStoresOverrides): {
  traceStore: TraceStore;
  logStore: LogStore;
} {
  const traceStore: TraceStore = {
    init: vi.fn(async () => {}),
    save: vi.fn(async () => {}),
    load: vi.fn(async () => undefined),
    list: vi.fn(async () => ({ traces: [] })),
    ...overrides?.traceStore,
  };
  const logStore: LogStore = {
    init: vi.fn(async () => {}),
    save: vi.fn(async () => {}),
    list: vi.fn(async () => ({ logs: [] })),
    ...overrides?.logStore,
  };
  return { traceStore, logStore };
}

/**
 * Starts an ephemeral `createTelemetryApp` server on `127.0.0.1:0` backed by
 * stub stores (or caller-provided stores), with lightweight native-`http`
 * helpers (`get` / `post`) and automatic `closeAllConnections()` teardown via
 * `onTestFinished`.
 */
export async function setupTelemetryServer(
  overrides?: Partial<TelemetryAppParams>
): Promise<TelemetryServerHarness> {
  const defaults = createStubStores();
  const traceStore = overrides?.traceStore ?? defaults.traceStore;
  const logStore = overrides?.logStore ?? defaults.logStore;

  await traceStore.init();
  await logStore.init();

  const app = createTelemetryApp({
    ...overrides,
    traceStore,
    logStore,
  });

  const server = http.createServer(app);
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      resolve();
    });
  });
  const close = () => closeServer(server);
  onTestFinished(close);

  const { port } = server.address() as AddressInfo;
  const url = `http://127.0.0.1:${port}`;

  return {
    server,
    port,
    url,
    traceStore,
    logStore,
    get: (reqPath, options) =>
      httpRequest(port, 'GET', reqPath, undefined, options),
    post: (reqPath, body, options) =>
      httpRequest(port, 'POST', reqPath, body, options),
    close,
  };
}
