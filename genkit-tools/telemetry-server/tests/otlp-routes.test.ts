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
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import {
  otlpProtobufLogsRequest,
  otlpProtobufMetricsRequest,
  otlpProtobufTraceRequest,
  otlpTracePayload,
  sendBodylessPost,
} from './fixtures/otlp.js';
import { setupTelemetryServer } from './fixtures/telemetry-server.js';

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
    const warnMock = vi.spyOn(logger, 'warn').mockImplementation(() => logger);
    onTestFinished(() => warnMock.mockRestore());

    const protoRes = await sendBodylessPost(
      telemetry.port,
      '/api/otlp/v1/traces',
      'application/x-protobuf'
    );
    expect(protoRes.statusCode).toBe(200);
    expect(protoRes.headers).toContain('content-type: application/x-protobuf');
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
    const warnMock = vi.spyOn(logger, 'warn').mockImplementation(() => logger);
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
    const traceBytes = ProtobufTraceSerializer.serializeRequest(finishedSpans);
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
      ProtobufTraceSerializer.deserializeResponse(new Uint8Array(traceRes.body))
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
