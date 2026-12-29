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

import type { SpanData, TraceData } from '@genkit-ai/tools-common';
import { logger } from '@genkit-ai/tools-common/utils';
import {
  SeverityNumber,
  SpanKind,
  SpanStatusCode,
  context,
  trace,
} from '@opentelemetry/api';
import {
  ProtobufLogsSerializer,
  ProtobufTraceSerializer,
} from '@opentelemetry/otlp-transformer';
import {
  InMemoryLogRecordExporter,
  LoggerProvider,
  SimpleLogRecordProcessor,
} from '@opentelemetry/sdk-logs';
import {
  InMemorySpanExporter,
  SimpleSpanProcessor,
  TracerProvider,
} from '@opentelemetry/sdk-trace';
import http from 'http';
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import { spanBroadcastEvents } from '../src/index.js';
import {
  otlpProtobufLogsRequest,
  otlpProtobufMetricsRequest,
  otlpProtobufTraceRequest,
  otlpTracePayload,
  sendBodylessPost,
} from './fixtures/otlp.js';
import {
  createStubStores,
  setupTelemetryServer,
} from './fixtures/telemetry-server.js';
import { span } from './fixtures/trace.js';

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

  describe('OTLP routes', () => {
    it('saves a single JSON trace on /api/otlp', async () => {
      const telemetry = await setupTelemetryServer();
      const traceId = 'childTraceId';

      const res = await telemetry.post(
        '/api/otlp',
        otlpTracePayload([{ traceId, spanId: 'childSpanId1', name: 'span1' }])
      );

      expect(res.status).toBe(200);
      expect(telemetry.traceStore.save).toHaveBeenCalledWith(
        traceId,
        expect.objectContaining({
          traceId,
          spans: {
            childSpanId1: expect.objectContaining({
              traceId,
              spanId: 'childSpanId1',
            }),
          },
        })
      );
    });

    it('saves a JSON trace with multiple spans on /api/otlp', async () => {
      const telemetry = await setupTelemetryServer();
      const traceId = 'childTraceId';

      const res = await telemetry.post(
        '/api/otlp',
        otlpTracePayload([
          { traceId, spanId: 'childSpanId1', name: 'span1' },
          {
            traceId,
            spanId: 'childSpanId2',
            name: 'span2',
            startTimeUnixNano: '3000000',
            endTimeUnixNano: '4000000',
          },
        ])
      );

      expect(res.status).toBe(200);
      expect(telemetry.traceStore.save).toHaveBeenCalledWith(
        traceId,
        expect.objectContaining({
          traceId,
          spans: {
            childSpanId1: expect.objectContaining({ traceId }),
            childSpanId2: expect.objectContaining({ traceId }),
          },
        })
      );
    });

    it('returns 500 on malformed JSON', async () => {
      const telemetry = await setupTelemetryServer();

      const res = await telemetry.post('/api/otlp', 'invalid json', {
        headers: { 'content-type': 'application/json' },
      });

      expect(res.status).toBe(500);
    });

    it('saves protobuf traces on /api/otlp/v1/traces', async () => {
      const telemetry = await setupTelemetryServer();
      const traceIdHex = '0102030405060708090a0b0c0d0e0f10';
      const spanIdHex = '1112131415161718';

      const res = await telemetry.post(
        '/api/otlp/v1/traces',
        otlpProtobufTraceRequest({ traceIdHex, spanIdHex }),
        { headers: { 'content-type': 'application/x-protobuf' } }
      );

      expect(res.status).toBe(200);
      expect(res.headers['content-type'] ?? '').toMatch(
        /^application\/x-protobuf\b/
      );
      expect(res.body).toHaveLength(0);
      expect(telemetry.traceStore.save).toHaveBeenCalledWith(
        traceIdHex,
        expect.objectContaining({
          traceId: traceIdHex,
          spans: {
            [spanIdHex]: expect.objectContaining({
              spanId: spanIdHex,
              displayName: 'span1',
              startTime: 1760827335359,
              endTime: 1760827336695,
            }),
          },
        })
      );
    });

    it('saves protobuf logs on /api/otlp/v1/logs', async () => {
      const telemetry = await setupTelemetryServer();
      const traceIdHex = '0102030405060708090a0b0c0d0e0f10';
      const spanIdHex = '1112131415161718';

      const res = await telemetry.post(
        '/api/otlp/v1/logs',
        otlpProtobufLogsRequest({ traceIdHex, spanIdHex }),
        { headers: { 'content-type': 'application/x-protobuf' } }
      );

      expect(res.status).toBe(200);
      expect(res.headers['content-type'] ?? '').toMatch(
        /^application\/x-protobuf\b/
      );
      expect(res.body).toHaveLength(0);
      expect(telemetry.logStore.save).toHaveBeenCalledWith([
        expect.objectContaining({
          traceId: traceIdHex,
          spanId: spanIdHex,
          body: 'hello log',
          severityText: 'INFO',
          severityNumber: 9,
        }),
      ]);
    });

    it('acknowledges /api/otlp/v1/metrics for json and protobuf including trailing slash', async () => {
      const telemetry = await setupTelemetryServer();
      const metricsReqBuf = otlpProtobufMetricsRequest();

      for (const metricsPath of [
        '/api/otlp/v1/metrics',
        '/api/otlp/v1/metrics/',
      ]) {
        const protoRes = await telemetry.post(metricsPath, metricsReqBuf, {
          headers: { 'content-type': 'application/x-protobuf' },
        });
        expect(protoRes.status).toBe(200);
        expect(protoRes.headers['content-type'] ?? '').toMatch(
          /^application\/x-protobuf\b/
        );
        expect(protoRes.body).toHaveLength(0);
      }

      const jsonRes = await telemetry.post('/api/otlp/v1/metrics', {
        resourceMetrics: [{ scopeMetrics: [] }],
      });
      expect(jsonRes.status).toBe(200);
      expect(jsonRes.json()).toEqual({});
      expect(telemetry.traceStore.save).not.toHaveBeenCalled();
      expect(telemetry.logStore.save).not.toHaveBeenCalled();
    });

    it('acknowledges bodyless POSTs with supported content types as 200', async () => {
      const telemetry = await setupTelemetryServer();
      const warnMock = vi
        .spyOn(logger, 'warn')
        .mockImplementation(() => logger);
      onTestFinished(() => warnMock.mockRestore());

      const protoRes = await sendBodylessPost(
        telemetry.port,
        '/api/otlp/v1/traces',
        'application/x-protobuf'
      );
      expect(protoRes.statusCode).toBe(200);
      expect(protoRes.headers).toContain(
        'content-type: application/x-protobuf'
      );
      expect(protoRes.body).toHaveLength(0);

      const jsonRes = await sendBodylessPost(
        telemetry.port,
        '/api/otlp/v1/traces',
        'application/json'
      );
      expect(jsonRes.statusCode).toBe(200);
      expect(jsonRes.headers).toContain('content-type: application/json');
      expect(jsonRes.body.toString('utf8')).toBe('{}');
      expect(warnMock).not.toHaveBeenCalled();
    });

    it('returns 415 and logs a one-time warning for unsupported content types', async () => {
      const telemetry = await setupTelemetryServer();
      const warnMock = vi
        .spyOn(logger, 'warn')
        .mockImplementation(() => logger);
      onTestFinished(() => warnMock.mockRestore());

      const res1 = await telemetry.post('/api/otlp/v1/traces', 'hello', {
        headers: { 'content-type': 'text/plain' },
      });
      expect(res1.status).toBe(415);
      expect(warnMock).toHaveBeenCalledTimes(1);

      const res2 = await telemetry.post('/api/otlp/v1/logs', Buffer.from([0]), {
        headers: { 'content-type': 'application/grpc' },
      });
      expect(res2.status).toBe(415);
      // Warning is logged only once per server instance.
      expect(warnMock).toHaveBeenCalledTimes(1);
    });

    it('rejects protobuf on /api/otlp without a signal path', async () => {
      const telemetry = await setupTelemetryServer();

      const res = await telemetry.post('/api/otlp', Buffer.from([0x0a, 0x00]), {
        headers: { 'content-type': 'application/x-protobuf' },
      });

      expect(res.status).toBe(400);
    });

    it('ingests spans and logs encoded by @opentelemetry/otlp-transformer Protobuf serializers', async () => {
      const telemetry = await setupTelemetryServer();
      const spanExporter = new InMemorySpanExporter();
      const tracerProvider = new TracerProvider({
        spanProcessors: [new SimpleSpanProcessor({ exporter: spanExporter })],
      });
      const tracer = tracerProvider.getTracer('otel-sdk-tracer', '1.2.3');

      const logExporter = new InMemoryLogRecordExporter();
      const loggerProvider = new LoggerProvider({
        processors: [new SimpleLogRecordProcessor({ exporter: logExporter })],
      });
      const otelLogger = loggerProvider.getLogger('otel-sdk-logger', '1.2.3');

      const rootSpan = tracer.startSpan('root-flow', {
        kind: SpanKind.SERVER,
        attributes: {
          'genkit:name': 'root-flow',
          'genkit:isRoot': true,
        },
      });
      const rootCtx = trace.setSpan(context.active(), rootSpan);

      const childSpan = tracer.startSpan(
        'model-call',
        {
          kind: SpanKind.CLIENT,
          attributes: {
            'gen_ai.request.model': 'gemini-flash-latest',
            'gen_ai.usage.input_tokens': 42,
            'gen_ai.response.finish_reasons': ['stop'],
          },
        },
        rootCtx
      );
      childSpan.setStatus({
        code: SpanStatusCode.ERROR,
        message: 'rate limited',
      });

      otelLogger.emit({
        severityNumber: SeverityNumber.INFO,
        severityText: 'INFO',
        body: 'inference operation details',
        attributes: {
          'gen_ai.system': 'google_genai',
          'gen_ai.request.temperature': 0.5,
        },
        context: trace.setSpan(context.active(), childSpan),
      });

      const childSpanContext = childSpan.spanContext();
      const rootSpanContext = rootSpan.spanContext();
      childSpan.end();
      rootSpan.end();

      await tracerProvider.forceFlush();
      await loggerProvider.forceFlush();

      const finishedSpans = spanExporter.getFinishedSpans();
      expect(finishedSpans).toHaveLength(2);
      const traceBytes =
        ProtobufTraceSerializer.serializeRequest(finishedSpans);
      if (!traceBytes) throw new Error('serializeRequest returned undefined');

      const traceRes = await telemetry.post(
        '/api/otlp/v1/traces',
        Buffer.from(traceBytes),
        { headers: { 'content-type': 'application/x-protobuf' } }
      );
      expect(traceRes.status).toBe(200);
      expect(traceRes.headers['content-type'] ?? '').toMatch(
        /^application\/x-protobuf\b/
      );
      expect(
        ProtobufTraceSerializer.deserializeResponse(
          new Uint8Array(traceRes.body)
        )
      ).toEqual({});

      const finishedLogs = logExporter.getFinishedLogRecords();
      expect(finishedLogs).toHaveLength(1);
      const logBytes = ProtobufLogsSerializer.serializeRequest(finishedLogs);
      if (!logBytes) throw new Error('serializeRequest returned undefined');

      const logRes = await telemetry.post(
        '/api/otlp/v1/logs',
        Buffer.from(logBytes),
        { headers: { 'content-type': 'application/x-protobuf' } }
      );
      expect(logRes.status).toBe(200);
      expect(logRes.headers['content-type'] ?? '').toMatch(
        /^application\/x-protobuf\b/
      );
      expect(
        ProtobufLogsSerializer.deserializeResponse(new Uint8Array(logRes.body))
      ).toEqual({});

      expect(telemetry.traceStore.save).toHaveBeenCalledWith(
        rootSpanContext.traceId,
        expect.objectContaining({
          traceId: rootSpanContext.traceId,
          spans: {
            [rootSpanContext.spanId]: expect.objectContaining({
              displayName: 'root-flow',
              spanKind: 'SERVER',
              parentSpanId: undefined,
              attributes: expect.objectContaining({
                'genkit:name': 'root-flow',
                'genkit:isRoot': true,
              }),
              instrumentationLibrary: {
                name: 'otel-sdk-tracer',
                version: '1.2.3',
              },
            }),
            [childSpanContext.spanId]: expect.objectContaining({
              displayName: 'model-call',
              spanKind: 'CLIENT',
              parentSpanId: rootSpanContext.spanId,
              attributes: expect.objectContaining({
                'gen_ai.request.model': 'gemini-flash-latest',
                'gen_ai.usage.input_tokens': 42,
                'gen_ai.response.finish_reasons': ['stop'],
              }),
              status: {
                code: 2,
                message: 'rate limited',
              },
            }),
          },
        })
      );

      expect(telemetry.logStore.save).toHaveBeenCalledWith([
        expect.objectContaining({
          traceId: childSpanContext.traceId,
          spanId: childSpanContext.spanId,
          severityNumber: SeverityNumber.INFO,
          severityText: 'INFO',
          body: 'inference operation details',
          attributes: expect.objectContaining({
            'gen_ai.system': 'google_genai',
            'gen_ai.request.temperature': 0.5,
          }),
          instrumentationLibrary: {
            name: 'otel-sdk-logger',
            version: '1.2.3',
          },
        }),
      ]);
    });

    describe('with parent trace and span', () => {
      it('rewrites traceId and attaches parentSpanId for a single span', async () => {
        const telemetry = await setupTelemetryServer();

        const res = await telemetry.post(
          '/api/otlp/parentTraceId/parentSpanId',
          otlpTracePayload([
            { traceId: 'childTraceId', spanId: 'childSpanId1', name: 'span1' },
          ])
        );

        expect(res.status).toBe(200);
        expect(telemetry.traceStore.save).toHaveBeenCalledWith(
          'parentTraceId',
          expect.objectContaining({
            traceId: 'parentTraceId',
            spans: {
              childSpanId1: expect.objectContaining({
                traceId: 'parentTraceId',
                parentSpanId: 'parentSpanId',
                spanId: 'childSpanId1',
                attributes: expect.objectContaining({
                  'genkit:otlp-traceId': 'childTraceId',
                }),
              }),
            },
          })
        );
      });

      it('rewrites traceId and attaches parentSpanId for multiple spans', async () => {
        const telemetry = await setupTelemetryServer();

        const res = await telemetry.post(
          '/api/otlp/parentTraceId/parentSpanId',
          otlpTracePayload([
            { traceId: 'childTraceId', spanId: 'childSpanId1', name: 'span1' },
            {
              traceId: 'childTraceId',
              spanId: 'childSpanId2',
              name: 'span2',
              startTimeUnixNano: '3000000',
              endTimeUnixNano: '4000000',
            },
          ])
        );

        expect(res.status).toBe(200);
        expect(telemetry.traceStore.save).toHaveBeenCalledWith(
          'parentTraceId',
          expect.objectContaining({
            traceId: 'parentTraceId',
            spans: {
              childSpanId1: expect.objectContaining({
                traceId: 'parentTraceId',
                parentSpanId: 'parentSpanId',
              }),
              childSpanId2: expect.objectContaining({
                traceId: 'parentTraceId',
                parentSpanId: 'parentSpanId',
              }),
            },
          })
        );
      });

      it('saves multiple batches under the same parent trace', async () => {
        const telemetry = await setupTelemetryServer();

        const res1 = await telemetry.post(
          '/api/otlp/parentTraceId/parentSpanId',
          otlpTracePayload([
            { traceId: 'childTraceId', spanId: 'childSpanId1', name: 'span1' },
          ])
        );
        const res2 = await telemetry.post(
          '/api/otlp/parentTraceId/parentSpanId',
          otlpTracePayload([
            {
              traceId: 'childTraceId',
              spanId: 'childSpanId2',
              name: 'span2',
              startTimeUnixNano: '3000000',
              endTimeUnixNano: '4000000',
            },
          ])
        );

        expect(res1.status).toBe(200);
        expect(res2.status).toBe(200);
        expect(telemetry.traceStore.save).toHaveBeenNthCalledWith(
          1,
          'parentTraceId',
          expect.objectContaining({
            traceId: 'parentTraceId',
            spans: {
              childSpanId1: expect.objectContaining({
                traceId: 'parentTraceId',
                parentSpanId: 'parentSpanId',
              }),
            },
          })
        );
        expect(telemetry.traceStore.save).toHaveBeenNthCalledWith(
          2,
          'parentTraceId',
          expect.objectContaining({
            traceId: 'parentTraceId',
            spans: {
              childSpanId2: expect.objectContaining({
                traceId: 'parentTraceId',
                parentSpanId: 'parentSpanId',
              }),
            },
          })
        );
      });

      it('returns 500 on malformed JSON', async () => {
        const telemetry = await setupTelemetryServer();

        const res = await telemetry.post(
          '/api/otlp/parentTraceId/parentSpanId',
          'invalid json',
          { headers: { 'content-type': 'application/json' } }
        );

        expect(res.status).toBe(500);
      });
    });
  });
});

function broadcastSpan(
  spanId: string,
  startTime: number,
  endTime: number
): SpanData {
  return {
    spanId,
    traceId: 't',
    startTime,
    endTime,
    attributes: {},
    displayName: spanId,
    spanKind: 'INTERNAL',
    sameProcessAsParentSpan: { value: true },
    status: { code: 0 },
    instrumentationLibrary: { name: 'test' },
    timeEvents: { timeEvent: [] },
  };
}

describe('spanBroadcastEvents', () => {
  it('emits span_start then span_end for a completed span', () => {
    const s = broadcastSpan('a', 100, 200);
    const events = spanBroadcastEvents('t', [s], { a: s });
    expect(events.map((e) => e.type)).toEqual(['span_start', 'span_end']);
  });

  it('emits only span_start for an in-progress span', () => {
    const s = broadcastSpan('a', 100, 0);
    const events = spanBroadcastEvents('t', [s], { a: s });
    expect(events.map((e) => e.type)).toEqual(['span_start']);
  });

  it('suppresses a stale start for a span the store already has as ended', () => {
    // The merged store has the span ended (a prior end save won the merge); a
    // late in-progress start arrives for the same span. It must NOT re-open it.
    const incoming = broadcastSpan('a', 100, 0); // start payload, no endTime
    const merged = { a: broadcastSpan('a', 100, 200) }; // already ended on disk
    const events = spanBroadcastEvents('t', [incoming], merged);
    expect(events).toEqual([]);
  });

  it('still emits span_start for a genuinely new in-progress span', () => {
    // Merged reflects the just-saved in-progress span (endTime 0): not stale.
    const incoming = broadcastSpan('a', 100, 0);
    const merged = { a: broadcastSpan('a', 100, 0) };
    const events = spanBroadcastEvents('t', [incoming], merged);
    expect(events.map((e) => e.type)).toEqual(['span_start']);
  });

  it('orders events chronologically, start before end on ties', () => {
    const parent = broadcastSpan('parent', 100, 400);
    const child = broadcastSpan('child', 150, 150);
    const events = spanBroadcastEvents('t', [parent, child], {
      parent,
      child,
    });
    expect(events.map((e) => `${e.type}:${e.span.spanId}`)).toEqual([
      'span_start:parent',
      'span_start:child',
      'span_end:child',
      'span_end:parent',
    ]);
  });
});
