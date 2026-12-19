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

import type { TraceData } from '@genkit-ai/tools-common';
import http from 'http';
import { describe, expect, it, vi } from 'vitest';
import { BroadcastManager } from '../src/index.js';
import {
  createStubStores,
  setupTelemetryServer,
} from './fixtures/telemetry-server.js';
import { span } from './fixtures/trace.js';

function createDeferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function readSseMessages(
  body: ReadableStream<Uint8Array>,
  count: number
): Promise<unknown[]> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const messages: unknown[] = [];
  let buffer = '';

  try {
    while (messages.length < count) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';
      for (const frame of frames) {
        if (frame.startsWith('data: ')) {
          messages.push(JSON.parse(frame.slice('data: '.length)));
        }
      }
    }
  } finally {
    await reader.cancel();
  }

  return messages;
}

async function waitForCondition(
  predicate: () => boolean,
  timeoutMs = 2000
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) {
      throw new Error('Timed out waiting for condition');
    }
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

describe('createTelemetryApp', () => {
  it('responds 200 OK on /api/__health', async () => {
    const telemetry = await setupTelemetryServer();

    const res = await telemetry.get('/api/__health');

    expect(res.status).toBe(200);
    expect(res.text).toBe('OK');
  });

  it('saves traces via POST /api/traces', async () => {
    const traceData: TraceData = {
      traceId: 'trace-1',
      displayName: 'my-flow',
      spans: { 'span-1': span('trace-1', 'span-1', 10, 10) },
    };
    const telemetry = await setupTelemetryServer();

    const res = await telemetry.post('/api/traces', traceData);

    expect(res.status).toBe(200);
    expect(telemetry.traceStore.save).toHaveBeenCalledWith(
      'trace-1',
      expect.objectContaining({ traceId: 'trace-1' })
    );
  });

  it('loads a trace via GET /api/traces/:traceId', async () => {
    const traceData: TraceData = {
      traceId: 'trace-1',
      displayName: 'my-flow',
      spans: { 'span-1': span('trace-1', 'span-1', 10, 10) },
    };
    const telemetry = await setupTelemetryServer(
      createStubStores({
        traceStore: {
          load: vi.fn(async (id) => (id === 'trace-1' ? traceData : undefined)),
        },
      })
    );

    const res = await telemetry.get('/api/traces/trace-1');

    expect(res.status).toBe(200);
    expect(res.json()).toEqual(traceData);
  });

  it('forwards list query parameters to TraceStore.list', async () => {
    const telemetry = await setupTelemetryServer();
    const filter = encodeURIComponent(
      JSON.stringify({ eq: { 'genkit:type': 'flow' } })
    );

    const res = await telemetry.get(
      `/api/traces?limit=25&continuationToken=tok-1&filter=${filter}`
    );

    expect(res.status).toBe(200);
    expect(telemetry.traceStore.list).toHaveBeenCalledWith({
      limit: 25,
      continuationToken: 'tok-1',
      filter: { eq: { 'genkit:type': 'flow' } },
    });
  });

  it.each([
    {
      name: 'top-level logs query',
      path: '/api/logs?limit=50&severityText=ERROR',
      expected: {
        limit: 50,
        severityText: 'ERROR',
        continuationToken: undefined,
        severityNumber: undefined,
        traceId: undefined,
        spanId: undefined,
      },
    },
    {
      name: 'trace-scoped logs query',
      path: '/api/traces/trace-1/logs?limit=20',
      expected: {
        limit: 20,
        traceId: 'trace-1',
        continuationToken: undefined,
        severityText: undefined,
        severityNumber: undefined,
        spanId: undefined,
      },
    },
    {
      name: 'span-scoped logs query',
      path: '/api/traces/trace-1/spans/span-2/logs',
      expected: {
        limit: 100,
        traceId: 'trace-1',
        spanId: 'span-2',
        continuationToken: undefined,
        severityText: undefined,
        severityNumber: undefined,
      },
    },
  ])(
    'forwards $name parameters to LogStore.list',
    async ({ path, expected }) => {
      const telemetry = await setupTelemetryServer();

      const res = await telemetry.get(path);

      expect(res.status).toBe(200);
      expect(telemetry.logStore.list).toHaveBeenCalledWith(expected);
    }
  );

  it('returns 500 JSON error payload when a store throws', async () => {
    const stores = createStubStores({
      traceStore: {
        load: vi.fn(async () => {
          throw new Error('disk failure');
        }),
      },
    });
    const telemetry = await setupTelemetryServer(stores);

    const res = await telemetry.get('/api/traces/trace-err');

    expect(res.status).toBe(500);
    expect(res.json()).toMatchObject({
      code: 13,
      message: 'disk failure',
    });
  });

  it('isolates BroadcastManager SSE streams across telemetry server instances', async () => {
    const initialTrace: TraceData = {
      traceId: 'shared-trace',
      displayName: 'initial',
      spans: {},
    };
    const serverA = await setupTelemetryServer(
      createStubStores({
        traceStore: { load: vi.fn(async () => initialTrace) },
      })
    );
    const serverB = await setupTelemetryServer(
      createStubStores({
        traceStore: { load: vi.fn(async () => initialTrace) },
      })
    );

    const openSse = (port: number, traceId: string) =>
      new Promise<{
        chunks: string[];
        waitForChunkCount: (count: number) => Promise<void>;
        close: () => void;
      }>((resolve, reject) => {
        const chunks: string[] = [];
        let waiter: { count: number; resolve: () => void } | undefined;
        const req = http.get(
          `http://127.0.0.1:${port}/api/traces/${traceId}/stream`,
          (res) => {
            res.setEncoding('utf8');
            res.on('data', (chunk: string) => {
              chunks.push(chunk);
              if (waiter && chunks.length >= waiter.count) {
                const done = waiter.resolve;
                waiter = undefined;
                done();
              }
            });
            resolve({
              chunks,
              waitForChunkCount: (count) =>
                chunks.length >= count
                  ? Promise.resolve()
                  : new Promise((r) => {
                      waiter = { count, resolve: r };
                    }),
              close: () => req.destroy(),
            });
          }
        );
        req.on('error', reject);
      });

    const streamA = await openSse(serverA.port, 'shared-trace');
    const streamB = await openSse(serverB.port, 'shared-trace');

    try {
      // Wait for both SSE streams to receive their initial snapshot so both
      // are subscribed before broadcasting.
      await Promise.all([
        streamA.waitForChunkCount(1),
        streamB.waitForChunkCount(1),
      ]);

      const traceData: TraceData = {
        traceId: 'shared-trace',
        displayName: 'flow-a',
        spans: { 'span-1': span('shared-trace', 'span-1', 10, 10) },
      };
      const postRes = await serverA.post('/api/traces', traceData);
      expect(postRes.status).toBe(200);

      await streamA.waitForChunkCount(2);
      expect(streamA.chunks.join('')).toContain('"spanId":"span-1"');
      expect(streamB.chunks.join('')).not.toContain('"spanId":"span-1"');
    } finally {
      streamA.close();
      streamB.close();
    }
  });

  describe('GET /api/traces/:traceId/stream', () => {
    it('delivers span_end posted while traceStore.load() is in flight after the initial snapshot', async () => {
      const traceId = 'trace-race';
      const spanId = 'span-1';
      const inProgressSpan = {
        ...span(traceId, spanId, undefined, undefined, 1000),
        endTime: 0,
      };
      const completedSpan = span(
        traceId,
        spanId,
        undefined,
        undefined,
        1000,
        2000
      );
      const initialSnapshot: TraceData = {
        traceId,
        displayName: 'race-trace',
        spans: { [spanId]: inProgressSpan },
      };

      const loadStarted = createDeferred();
      const releaseLoad = createDeferred();
      const telemetry = await setupTelemetryServer(
        createStubStores({
          traceStore: {
            load: vi.fn(async () => {
              loadStarted.resolve();
              await releaseLoad.promise;
              return initialSnapshot;
            }),
          },
        })
      );

      const controller = new AbortController();
      const streamPromise = fetch(
        `${telemetry.url}/api/traces/${traceId}/stream`,
        { signal: controller.signal }
      );

      await loadStarted.promise;

      const postRes = await telemetry.post('/api/traces', {
        traceId,
        displayName: 'race-trace',
        spans: { [spanId]: completedSpan },
      } satisfies TraceData);
      expect(postRes.status).toBe(200);

      releaseLoad.resolve();

      const streamRes = await streamPromise;
      // Expect initial snapshot, followed by the buffered span_start and span_end.
      const messages = await readSseMessages(streamRes.body!, 3);
      controller.abort();

      expect(messages).toEqual([
        initialSnapshot,
        { type: 'span_start', traceId, span: completedSpan },
        { type: 'span_end', traceId, span: completedSpan },
      ]);
    });

    it('cleans up subscription without throwing when client disconnects while traceStore.load() is in flight', async () => {
      const traceId = 'trace-disconnect';
      const spanId = 'span-1';
      const initialSnapshot: TraceData = {
        traceId,
        displayName: 'disconnect-trace',
        spans: {
          [spanId]: {
            ...span(traceId, spanId, undefined, undefined, 1000),
            endTime: 0,
          },
        },
      };

      const loadStarted = createDeferred();
      const releaseLoad = createDeferred();
      const broadcastManager = new BroadcastManager();
      const telemetry = await setupTelemetryServer({
        broadcastManager,
        ...createStubStores({
          traceStore: {
            load: vi.fn(async () => {
              loadStarted.resolve();
              await releaseLoad.promise;
              return initialSnapshot;
            }),
          },
        }),
      });

      const controller = new AbortController();
      const streamPromise = fetch(
        `${telemetry.url}/api/traces/${traceId}/stream`,
        { signal: controller.signal }
      ).catch(() => undefined);

      await loadStarted.promise;
      expect(broadcastManager.getConnectionCount(traceId)).toBe(1);

      controller.abort();
      await streamPromise;
      await waitForCondition(
        () => broadcastManager.getConnectionCount(traceId) === 0
      );

      releaseLoad.resolve();
      // Let the resumed route handler complete after load() resolves.
      await new Promise((resolve) => setTimeout(resolve, 25));

      expect(broadcastManager.hasConnections(traceId)).toBe(false);
    });
  });
});
