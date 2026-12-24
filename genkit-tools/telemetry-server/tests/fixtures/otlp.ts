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

import net from 'net';

export interface OtlpJsonSpanInput {
  traceId?: string;
  spanId?: string;
  parentSpanId?: string;
  name?: string;
  startTimeUnixNano?: string;
  endTimeUnixNano?: string;
  kind?: number;
  attributes?: Array<{ key: string; value: Record<string, unknown> }>;
}

/**
 * Builds an OTLP JSON ExportTraceServiceRequest payload with sensible defaults.
 */
export function otlpTracePayload(spans: OtlpJsonSpanInput[]) {
  return {
    resourceSpans: [
      {
        resource: {
          attributes: [{ key: 'service.name', value: { stringValue: 'test' } }],
        },
        scopeSpans: [
          {
            scope: { name: 'test-scope' },
            spans: spans.map((s, idx) => ({
              traceId: 'childTraceId',
              spanId: `childSpanId${idx + 1}`,
              name: `span${idx + 1}`,
              startTimeUnixNano: '1000000',
              endTimeUnixNano: '2000000',
              kind: 1,
              attributes: [],
              ...s,
            })),
          },
        ],
      },
    ],
  };
}

/**
 * Builds a minimal OTLP ExportTraceServiceRequest protobuf buffer.
 */
export function otlpProtobufTraceRequest(opts?: {
  traceIdHex?: string;
  spanIdHex?: string;
  name?: string;
  startTimeUnixNano?: bigint;
  endTimeUnixNano?: bigint;
}): Buffer {
  const traceIdHex = opts?.traceIdHex ?? '0102030405060708090a0b0c0d0e0f10';
  const spanIdHex = opts?.spanIdHex ?? '1112131415161718';
  const name = opts?.name ?? 'span1';
  const startTimeBuf = Buffer.alloc(8);
  startTimeBuf.writeBigUInt64LE(
    opts?.startTimeUnixNano ?? 1760827335359000000n,
    0
  );
  const endTimeBuf = Buffer.alloc(8);
  endTimeBuf.writeBigUInt64LE(opts?.endTimeUnixNano ?? 1760827336695000000n, 0);

  const nameBuf = Buffer.from(name, 'utf8');
  const spanBuf = Buffer.concat([
    Buffer.from([0x0a, 0x10]),
    Buffer.from(traceIdHex, 'hex'),
    Buffer.from([0x12, 0x08]),
    Buffer.from(spanIdHex, 'hex'),
    Buffer.from([0x2a, nameBuf.length]),
    nameBuf,
    Buffer.from([0x30, 0x01]),
    Buffer.from([0x39]),
    startTimeBuf,
    Buffer.from([0x41]),
    endTimeBuf,
  ]);
  const scopeBuf = Buffer.concat([
    Buffer.from([0x0a, 0x0a]),
    Buffer.from('test-scope'),
  ]);
  const scopeSpansBuf = Buffer.concat([
    Buffer.from([0x0a, scopeBuf.length]),
    scopeBuf,
    Buffer.from([0x12, spanBuf.length]),
    spanBuf,
  ]);
  const resourceSpansBuf = Buffer.concat([
    Buffer.from([0x12, scopeSpansBuf.length]),
    scopeSpansBuf,
  ]);
  return Buffer.concat([
    Buffer.from([0x0a, resourceSpansBuf.length]),
    resourceSpansBuf,
  ]);
}

/**
 * Builds a minimal OTLP ExportLogsServiceRequest protobuf buffer.
 */
export function otlpProtobufLogsRequest(opts?: {
  traceIdHex?: string;
  spanIdHex?: string;
  timeUnixNano?: bigint;
  severityNumber?: number;
  severityText?: string;
  body?: string;
}): Buffer {
  const traceIdHex = opts?.traceIdHex ?? '0102030405060708090a0b0c0d0e0f10';
  const spanIdHex = opts?.spanIdHex ?? '1112131415161718';
  const severityNumber = opts?.severityNumber ?? 9;
  const severityTextBuf = Buffer.from(opts?.severityText ?? 'INFO', 'utf8');
  const bodyBuf = Buffer.from(opts?.body ?? 'hello log', 'utf8');
  const timeBuf = Buffer.alloc(8);
  timeBuf.writeBigUInt64LE(opts?.timeUnixNano ?? 1760827335359000000n, 0);
  const bodyValueBuf = Buffer.concat([
    Buffer.from([0x0a, bodyBuf.length]),
    bodyBuf,
  ]);

  const logRecordBuf = Buffer.concat([
    Buffer.from([0x09]),
    timeBuf,
    Buffer.from([0x10, severityNumber]),
    Buffer.from([0x1a, severityTextBuf.length]),
    severityTextBuf,
    Buffer.from([0x2a, bodyValueBuf.length]),
    bodyValueBuf,
    Buffer.from([0x4a, 0x10]),
    Buffer.from(traceIdHex, 'hex'),
    Buffer.from([0x52, 0x08]),
    Buffer.from(spanIdHex, 'hex'),
  ]);
  const scopeBuf = Buffer.concat([
    Buffer.from([0x0a, 0x0a]),
    Buffer.from('test-scope'),
  ]);
  const scopeLogsBuf = Buffer.concat([
    Buffer.from([0x0a, scopeBuf.length]),
    scopeBuf,
    Buffer.from([0x12, logRecordBuf.length]),
    logRecordBuf,
  ]);
  const resourceLogsBuf = Buffer.concat([
    Buffer.from([0x12, scopeLogsBuf.length]),
    scopeLogsBuf,
  ]);
  return Buffer.concat([
    Buffer.from([0x0a, resourceLogsBuf.length]),
    resourceLogsBuf,
  ]);
}

/**
 * Builds a minimal non-empty OTLP ExportMetricsServiceRequest protobuf buffer.
 */
export function otlpProtobufMetricsRequest(): Buffer {
  // Metric.name (field 1, wire type 2) = "count"
  const metricBuf = Buffer.from([0x0a, 0x05, 0x63, 0x6f, 0x75, 0x6e, 0x74]);
  const scopeMetricsBuf = Buffer.concat([
    Buffer.from([0x12, metricBuf.length]),
    metricBuf,
  ]);
  const resourceMetricsBuf = Buffer.concat([
    Buffer.from([0x12, scopeMetricsBuf.length]),
    scopeMetricsBuf,
  ]);
  return Buffer.concat([
    Buffer.from([0x0a, resourceMetricsBuf.length]),
    resourceMetricsBuf,
  ]);
}

/**
 * Sends a raw HTTP/1.1 POST with no Content-Length or Transfer-Encoding header
 * so body-parsing middleware observes a truly bodyless request.
 */
export function sendBodylessPost(
  port: number,
  reqPath: string,
  contentType: string
): Promise<{ statusCode: number; headers: string; body: Buffer }> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    const socket = net.connect(port, '127.0.0.1', () => {
      socket.write(
        `POST ${reqPath} HTTP/1.1\r\n` +
          `Host: localhost:${port}\r\n` +
          `Content-Type: ${contentType}\r\n` +
          `Connection: close\r\n\r\n`
      );
    });
    socket.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
    socket.on('end', () => {
      const raw = Buffer.concat(chunks);
      const sep = raw.indexOf('\r\n\r\n');
      const headerPart = raw.subarray(0, sep).toString('utf8');
      const statusLine = headerPart.split('\r\n')[0];
      const statusCode = Number(statusLine.split(' ')[1]);
      resolve({
        statusCode,
        headers: headerPart.toLowerCase(),
        body: raw.subarray(sep + 4),
      });
    });
    socket.on('error', reject);
  });
}
