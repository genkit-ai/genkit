/**
 * Copyright 2024 Google LLC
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

import type { LogQuery, LogStore } from '@genkit-ai/tools-common';
import {
  TraceDataSchema,
  TraceQueryFilterSchema,
  type SpanData,
} from '@genkit-ai/tools-common';
import {
  isRecord,
  logger,
  removeTelemetryServerInfoFile,
  writeTelemetryServerInfoFile,
} from '@genkit-ai/tools-common/utils';
import cors from 'cors';
import express from 'express';
import type * as http from 'http';
import { BroadcastManager } from './broadcast-manager.js';
import type { TraceStore } from './types.js';
import {
  decodeOtlpProtobuf,
  logDataFromOtlp,
  traceDataFromOtlp,
} from './utils/otlp.js';

export { LocalFileLogStore } from './file-log-store.js';
export { LocalFileTraceStore } from './file-trace-store.js';
export { TraceQuerySchema, type TraceQuery, type TraceStore } from './types.js';

// Discovery file bookkeeping for the "reuse a running telemetry server"
// behavior. Populated by startTelemetryServer and consumed by
// stopTelemetryApi. Both live at module scope so the SIGTERM handler — which
// fires outside the start call's stack — can still find the right file.
let telemetryServerInfoFileName: string | undefined;
let telemetryServerProjectRoot: string | undefined;

let server: http.Server;

/** A live-trace event streamed to dev UI clients over SSE. */
export interface SpanBroadcastEvent {
  type: 'span_start' | 'span_end';
  traceId: string;
  span: SpanData;
}

/**
 * Parses an integer parameter from query parameters with an optional fallback/default value.
 */
export function parseIntParam(value: unknown): number | undefined;
export function parseIntParam(value: unknown, defaultValue: number): number;
export function parseIntParam(
  value: unknown,
  defaultValue?: number
): number | undefined {
  if (typeof value !== 'string' && typeof value !== 'number') {
    return defaultValue;
  }
  if (value === '') return defaultValue;
  const parsed = Number.parseInt(String(value), 10);
  return Number.isNaN(parsed) ? defaultValue : parsed;
}

function parseStringParam(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined;
}

/**
 * Extracts and normalizes LogQuery parameters from request query and route path params.
 */
export function parseLogQuery(
  query: express.Request['query'],
  params?: { traceId?: string; spanId?: string }
): LogQuery {
  return {
    limit: parseIntParam(query.limit, 100),
    continuationToken: parseStringParam(query.continuationToken),
    severityText: parseStringParam(query.severityText),
    severityNumber: parseIntParam(query.severityNumber),
    traceId: params?.traceId ?? parseStringParam(query.traceId),
    spanId: params?.spanId ?? parseStringParam(query.spanId),
  };
}

/**
 * spanBroadcastEvents decides which span_start / span_end events to broadcast
 * for an incoming /api/traces save, given the trace's merged (post-save) spans.
 *
 * Live traces export each span twice — once as it starts (no endTime) and again
 * as it ends — and the senders do not guarantee start-before-end delivery. A
 * stale, still-in-progress "start" for a span the store already has as ended is
 * dropped, so it cannot re-open a finished span in the live view (which would
 * leave it spinning forever); this mirrors the merge in the file trace store
 * that already ignores such a start on disk. Events are returned in
 * chronological order, with span_start before span_end when times tie.
 */
export function spanBroadcastEvents(
  traceId: string,
  incomingSpans: SpanData[],
  mergedSpans: Record<string, SpanData> = {}
): SpanBroadcastEvent[] {
  const events: SpanBroadcastEvent[] = [];
  for (const span of incomingSpans) {
    const incomingEnded = span.endTime > 0;
    const mergedSpan = mergedSpans[span.spanId];
    const alreadyEnded = !!mergedSpan && mergedSpan.endTime > 0;
    if (!incomingEnded && alreadyEnded) {
      continue;
    }
    events.push({ type: 'span_start', traceId, span });
    if (incomingEnded) {
      events.push({ type: 'span_end', traceId, span });
    }
  }
  events.sort((a, b) => {
    const aTime = a.type === 'span_start' ? a.span.startTime : a.span.endTime;
    const bTime = b.type === 'span_start' ? b.span.startTime : b.span.endTime;
    if (aTime !== bTime) {
      return aTime - bTime;
    }
    return a.type === 'span_start' ? -1 : 1;
  });
  return events;
}

export interface TelemetryAppParams {
  traceStore: TraceStore;
  logStore: LogStore;
  /**
   * Controls the maximum request body size. If this is a number,
   * then the value specifies the number of bytes; if it is a string,
   * the value is passed to the bytes library for parsing.
   *
   * Defaults to '100mb'.
   */
  maxRequestBodySize?: string | number;
  corsOrigin?: string | RegExp;
}

export interface StartTelemetryServerParams extends TelemetryAppParams {
  port: number;
  /**
   * The network interface to bind to. Defaults to '127.0.0.1' so the
   * telemetry server is only reachable from the local machine. This is a
   * developer-facing tool with no authentication, so it should not be exposed
   * to other hosts by default.
   */
  host?: string;
  /**
   * Project root whose `.genkit/servers/` directory should be advertised in
   * (via a `telemetry-<pid>.json` file) while this server is running. When
   * set, telemetry-consumer commands (e.g. `genkit trace list`, `genkit log
   * list`) in the same project will discover and reuse this server instead of
   * starting a second one against the same `.genkit/` directory.
   *
   * When unset, no discovery file is written and the server runs in the
   * original "start fresh on each call" mode.
   */
  projectRoot?: string;
}

/**
 * Creates the Express app for the telemetry API without initializing stores,
 * binding a socket, or registering process signal handlers.
 */
export function createTelemetryApp(
  params: TelemetryAppParams
): express.Express {
  const broadcastManager = new BroadcastManager();
  const api = express();
  // Allow all origins and expose trace ID header
  api.use(
    cors({
      // By default, allow connections from localhost on any port.
      origin: params.corsOrigin || /^http:\/\/localhost:\d+$/,
      allowedHeaders: ['Content-Type'],
      exposedHeaders: ['X-Genkit-Trace-Id'],
    })
  );

  const bodyLimit = params.maxRequestBodySize ?? '100mb';
  api.use(express.json({ limit: bodyLimit }));
  api.use(
    '/api/otlp',
    express.raw({
      type: 'application/x-protobuf',
      limit: bodyLimit,
    })
  );

  api.get('/api/__health', async (_, response) => {
    response.status(200).send('OK');
  });

  api.get('/api/traces/:traceId', async (request, response, next) => {
    try {
      const { traceId } = request.params;
      response.json(await params.traceStore.load(traceId));
    } catch (e) {
      next(e);
    }
  });

  // SSE endpoint for live trace streaming
  api.get('/api/traces/:traceId/stream', async (request, response, next) => {
    try {
      const { traceId } = request.params;

      // Set SSE headers
      response.setHeader('Content-Type', 'text/event-stream');
      response.setHeader('Cache-Control', 'no-cache');
      response.setHeader('Connection', 'keep-alive');
      response.setHeader('Access-Control-Allow-Origin', '*');
      response.setHeader('Access-Control-Allow-Headers', 'Content-Type');

      // Send initial snapshot of current trace data
      const currentTrace = await params.traceStore.load(traceId);
      if (currentTrace) {
        const snapshot = JSON.stringify(currentTrace);
        response.write(`data: ${snapshot}\n\n`);
      }

      // Register this connection for broadcasts
      broadcastManager.subscribe(traceId, response);

      // Clean up on disconnect
      response.on('close', () => {
        broadcastManager.unsubscribe(traceId, response);
      });
    } catch (e) {
      next(e);
    }
  });

  api.post('/api/traces', async (request, response, next) => {
    try {
      const traceData = TraceDataSchema.parse(request.body);
      await params.traceStore.save(traceData.traceId, traceData);

      // Decide what to broadcast against the merged store so a stale in-progress
      // "start" cannot re-open an already-finished span in the live view (see
      // spanBroadcastEvents). Only an in-progress span can be a stale start, so
      // the extra read is skipped for the common all-ended save (e.g. the
      // non-realtime exporter, which sends each span only once, on end).
      const spans = Object.values(traceData.spans);
      const hasInProgress = spans.some((s) => !(s.endTime > 0));
      const merged = hasInProgress
        ? await params.traceStore.load(traceData.traceId)
        : undefined;
      const events = spanBroadcastEvents(
        traceData.traceId,
        spans,
        merged?.spans
      );
      for (const event of events) {
        broadcastManager.broadcast(traceData.traceId, event);
      }

      response.status(200).send('OK');
    } catch (e) {
      next(e);
    }
  });

  api.get('/api/traces', async (request, response, next) => {
    try {
      const { limit, continuationToken, filter } = request.query;
      response.json(
        await params.traceStore.list({
          limit: parseIntParam(limit, 10),
          continuationToken: parseStringParam(continuationToken),
          filter: filter
            ? TraceQueryFilterSchema.parse(JSON.parse(filter as string))
            : undefined,
        })
      );
    } catch (e) {
      next(e);
    }
  });

  api.get('/api/logs', async (request, response, next) => {
    try {
      response.json(await params.logStore.list(parseLogQuery(request.query)));
    } catch (e) {
      next(e);
    }
  });

  api.get('/api/traces/:traceId/logs', async (request, response, next) => {
    try {
      response.json(
        await params.logStore.list(parseLogQuery(request.query, request.params))
      );
    } catch (e) {
      next(e);
    }
  });

  api.get(
    '/api/traces/:traceId/spans/:spanId/logs',
    async (request, response, next) => {
      try {
        response.json(
          await params.logStore.list(
            parseLogQuery(request.query, request.params)
          )
        );
      } catch (e) {
        next(e);
      }
    }
  );

  let warnedUnsupportedContentType = false;
  api.post<{ parentTraceId?: string; parentSpanId?: string }>(
    [
      '/api/otlp',
      '/api/otlp/v1/traces',
      '/api/otlp/v1/logs',
      '/api/otlp/v1/metrics',
      '/api/otlp/:parentTraceId/:parentSpanId',
    ],
    async (request, response) => {
      try {
        const contentTypeHeader = request.headers['content-type'];
        const mediaType =
          typeof contentTypeHeader === 'string'
            ? contentTypeHeader.split(';')[0].trim().toLowerCase()
            : '';
        const isProtobuf = mediaType === 'application/x-protobuf';
        const isJson = mediaType === 'application/json';
        if (!isJson && !isProtobuf) {
          if (!warnedUnsupportedContentType) {
            warnedUnsupportedContentType = true;
            logger.warn(
              `Unsupported OTLP Content-Type "${contentTypeHeader ?? 'none'}" on ${request.path}; expected application/json or application/x-protobuf.`
            );
          }
          response.status(415).json({
            code: 3, // INVALID_ARGUMENT
            message:
              'Unsupported Content-Type. Expected application/json or application/x-protobuf.',
          });
          return;
        }

        const sendOtlpOk = () => {
          if (isProtobuf) {
            response
              .status(200)
              .type('application/x-protobuf')
              .send(Buffer.alloc(0));
          } else {
            response.status(200).json({});
          }
        };

        const normalizedPath = request.path.replace(/\/+$/, '');
        if (normalizedPath === '/api/otlp/v1/metrics') {
          sendOtlpOk();
          return;
        }

        const { parentTraceId, parentSpanId } = request.params;
        const signal: 'traces' | 'logs' | undefined =
          normalizedPath === '/api/otlp/v1/logs'
            ? 'logs'
            : normalizedPath === '/api/otlp/v1/traces' || parentTraceId
              ? 'traces'
              : undefined;
        if (isProtobuf && !signal) {
          response.status(400).json({
            code: 3, // INVALID_ARGUMENT
            message:
              'Protobuf payloads require a signal-specific endpoint (/api/otlp/v1/traces or /api/otlp/v1/logs).',
          });
          return;
        }

        const payload =
          Buffer.isBuffer(request.body) && signal
            ? decodeOtlpProtobuf(request.body, signal)
            : request.body;

        if (!payload?.resourceSpans?.length && !payload?.resourceLogs?.length) {
          // Acknowledge and ignore empty payloads.
          sendOtlpOk();
          return;
        }
        const traces = traceDataFromOtlp(payload);
        for (const trace of traces) {
          if (parentTraceId) {
            trace.traceId = parentTraceId;
            for (const span of Object.values(trace.spans)) {
              span.attributes['genkit:otlp-traceId'] = span.traceId;
              span.traceId = parentTraceId;
              if (!span.parentSpanId && parentSpanId) {
                span.parentSpanId = parentSpanId;
              }
            }
          }
          const traceData = TraceDataSchema.parse(trace);
          await params.traceStore.save(traceData.traceId, traceData);

          // Convert each span to an event and broadcast individually
          for (const [_, span] of Object.entries(traceData.spans)) {
            const event: {
              type: 'span_start' | 'span_end';
              traceId: string;
              span: SpanData;
            } = {
              type: span.endTime > 0 ? 'span_end' : 'span_start',
              traceId: traceData.traceId,
              span,
            };
            broadcastManager.broadcast(traceData.traceId, event);
          }
        }

        // TODO: Add real time support and broadcast log events
        if (payload.resourceLogs?.length) {
          const logs = logDataFromOtlp(payload);
          if (logs.length > 0) {
            await params.logStore.save(logs);
          }
        }

        sendOtlpOk();
      } catch (err) {
        logger.error(`Error processing OTLP payload: ${String(err)}`);
        response.status(500).json({
          code: 13, // INTERNAL
          message:
            'An internal error occurred while processing the OTLP payload.',
        });
      }
    }
  );

  api.use(
    (
      err: unknown,
      _req: express.Request,
      res: express.Response,
      _next: express.NextFunction
    ) => {
      const error = err instanceof Error ? err : new Error(String(err));
      logger.error(error.stack);
      const { message, stack } = error;
      const traceId = isRecord(err) ? err.traceId : undefined;
      const errorResponse = {
        code: 13, // StatusCodes.INTERNAL,
        message,
        details: {
          stack,
          traceId,
        },
      };
      res.status(500).json(errorResponse);
    }
  );

  return api;
}

/**
 * Starts the telemetry server with the provided params
 */
export async function startTelemetryServer(params: StartTelemetryServerParams) {
  await params.traceStore.init();
  await params.logStore.init();

  const api = createTelemetryApp(params);

  const host = params.host ?? '127.0.0.1';
  // Track projectRoot + the discovery file we plan to write so SIGTERM and
  // stopTelemetryApi can clean up exactly one file per start, regardless of
  // which signals fire first.
  telemetryServerProjectRoot = params.projectRoot;
  telemetryServerInfoFileName = params.projectRoot
    ? `telemetry-${process.pid}.json`
    : undefined;
  server = api.listen(params.port, host, () => {
    logger.info(`Telemetry API running on http://${host}:${params.port}`);
    // Advertise the running server in `.genkit/servers/` so subsequent
    // telemetry-consumer commands in this project can discover and reuse it
    // instead of starting a second server. Only write the file after the
    // listener is actually up, so we never advertise a dead port.
    if (telemetryServerProjectRoot) {
      void writeTelemetryServerInfoFile(
        `http://${host}:${params.port}`,
        telemetryServerProjectRoot
      );
    }
  });

  server.on('error', (error) => {
    logger.error(error);
  });

  process.on('SIGTERM', () => {
    void stopTelemetryApi();
  });
}

/**
 * Stops Telemetry API and any running dependencies.
 */
export async function stopTelemetryApi() {
  // Remove the discovery file before closing the listener so a concurrent
  // consumer that scans the directory mid-shutdown does not hand out a URL
  // we are about to tear down. The file path and project root are snapshotted
  // into module-level vars at start time so the cleanup target is stable
  // across multiple stop calls (e.g. SIGTERM + a graceful shutdown).
  if (
    telemetryServerInfoFileName &&
    telemetryServerProjectRoot
  ) {
    const fileName = telemetryServerInfoFileName;
    const projectRoot = telemetryServerProjectRoot;
    telemetryServerInfoFileName = undefined;
    telemetryServerProjectRoot = undefined;
    await removeTelemetryServerInfoFile(fileName, projectRoot);
  }
  await Promise.all([
    new Promise<void>((resolve) => {
      if (server) {
        server.close(() => {
          logger.debug('Telemetry API has succesfully shut down.');
          resolve();
        });
      } else {
        resolve();
      }
    }),
  ]);
}
