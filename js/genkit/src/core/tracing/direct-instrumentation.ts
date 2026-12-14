/**
 * Copyright 2025 Google LLC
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

import { randomBytes } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { getAsyncContext } from '../async-context.js';
import { logger } from '../logging.js';
import {
  getErrorMessage,
  metadataToAttributes,
  toSpanAttributes,
  type GenkitLogRecord,
  type GenkitSpanContext,
  type Instrumentation,
  type InstrumentationNext,
  type InstrumentationSpanInfo,
  type LogRecordingInstrumentation,
  type SpanAttributes,
} from './instrumentation-api.js';
import { postToTelemetryServer } from './telemetry-server.js';
import type { SpanData, TraceData } from './types.js';

const directAlsKey = 'core.tracing.direct.span';
const INSTRUMENTATION_LIBRARY = { name: 'genkit-tracer', version: 'v1' };

// OTLP span status codes, which the Dev UI expects.
const STATUS_UNSET = 0;
const STATUS_ERROR = 2;

interface DirectParent {
  traceId: string;
  spanId: string;
}

/**
 * A self-contained instrumentation that feeds the Developer UI directly, with
 * no OpenTelemetry SDK. It mints its own ids, tracks parentage via Genkit's
 * async context, builds the `SpanData`/`TraceData` shape the telemetry server
 * expects, and POSTs to `${server}/api/traces`.
 *
 * Auto-prepended in dev when a telemetry server is configured.
 *
 * @hidden
 */
export class DirectTelemetryInstrumentation
  implements Instrumentation, LogRecordingInstrumentation
{
  async runInNewSpan<T>(
    info: InstrumentationSpanInfo,
    next: InstrumentationNext<T>
  ): Promise<T> {
    // An explicit root starts a new trace even under an active parent.
    const parent = info.metadata.isRoot
      ? undefined
      : getAsyncContext().getStore<DirectParent>(directAlsKey);
    const traceId = parent?.traceId ?? genId(16);
    const spanId = genId(8);
    const startTime = Date.now();
    const startPerf = performance.now();

    // Custom attributes written via the callback span; picked up by every
    // subsequent export of this span.
    const customAttributes: SpanAttributes = {};

    const exceptions: Array<Record<string, string>> = [];
    let status: { code: number; message?: string } = {
      code: STATUS_UNSET,
    };
    // Errors already recorded as exception events.
    const recordedErrors = new Set<unknown>();
    // The thrown error failed the span, so it owns the status; otherwise the
    // first recorded one does (later ones are usually its consequences). Each
    // error is one exception event, even if recorded and then rethrown.
    const recordError = (e: unknown, thrown = false) => {
      if (thrown || status.code !== STATUS_ERROR) {
        status = { code: STATUS_ERROR, message: getErrorMessage(e) };
      }
      if (recordedErrors.has(e)) return;
      recordedErrors.add(e);
      if (e instanceof Error) {
        const exception = toExceptionAttributes(e);
        if (exception) exceptions.push(exception);
      }
    };

    // Ids surfaced to the composite and to log correlation.
    const spanCtx: GenkitSpanContext = {
      traceId,
      spanId,
      setMetadata(values) {
        Object.assign(customAttributes, toSpanAttributes(values));
      },
      // Picked up by the final export when the body returns.
      recordError: (e) => recordError(e),
    };

    const exportSpan = (final: boolean) => {
      // Telemetry must never block or fail the operation, and this runs
      // inline with it (on start, and inside the try/catch around `next`).
      try {
        exportSpanUnsafe(final);
      } catch (e) {
        logger.debug(`Failed to export span ${spanId} of trace ${traceId}`, e);
      }
    };
    const exportSpanUnsafe = (final: boolean) => {
      // In-progress spans report endTime 0. This matches the old OTel realtime
      // path (an open span's endTime is [0,0], and hrTimeToMilliseconds([0,0])
      // is 0). The telemetry server and Dev UI treat a falsy endTime as "still
      // running"; a real endTime here would render the span as already complete
      // and suppress the pending state.
      const endTime = final ? startTime + (performance.now() - startPerf) : 0;
      const spanData = buildSpanData({
        info,
        customAttributes,
        traceId,
        spanId,
        parentSpanId: parent?.spanId,
        startTime,
        endTime,
        status,
        exceptions,
      });
      const traceData: TraceData = {
        traceId,
        spans: { [spanId]: spanData },
      };
      if (!spanData.parentSpanId) {
        traceData.displayName = spanData.displayName;
        traceData.startTime = spanData.startTime;
        // Leave the trace endTime unset until the root span finishes.
        if (final) {
          traceData.endTime = spanData.endTime;
        }
      }
      // Fire-and-forget; telemetry must never block or fail the operation.
      postToTelemetryServer('/api/traces', traceData).catch((e) =>
        logger.debug(`Failed to save trace ${traceId}`, e)
      );
    };

    // Real-time updates: export the in-progress span on start too, so the Dev
    // UI can show running traces. Gated on GENKIT_ENABLE_REALTIME_TELEMETRY;
    // the on-end export below is unconditional.
    if (process.env.GENKIT_ENABLE_REALTIME_TELEMETRY === 'true') {
      exportSpan(false);
    }

    try {
      const output = await getAsyncContext().run(
        directAlsKey,
        { traceId, spanId } as DirectParent,
        () => next(spanCtx)
      );
      exportSpan(true);
      return output;
    } catch (e) {
      recordError(e, true);
      exportSpan(true);
      throw e;
    }
  }

  /**
   * Correlates via Genkit async context (the span the Dev UI actually shows),
   * lowers to the OTLP-log shape, and POSTs to `${server}/api/otlp`.
   */
  recordLog(record: GenkitLogRecord): void {
    const parent = getAsyncContext().getStore<DirectParent>(directAlsKey);
    const attributes: any[] = [];
    for (const [k, v] of Object.entries(record.attributes ?? {})) {
      if (typeof v === 'string')
        attributes.push({ key: k, value: { stringValue: v } });
      else if (typeof v === 'number')
        attributes.push({ key: k, value: { intValue: v } });
      else if (typeof v === 'boolean')
        attributes.push({ key: k, value: { boolValue: v } });
    }
    let bodyValue: Record<string, unknown>;
    if (typeof record.body === 'string')
      bodyValue = { stringValue: record.body };
    else if (typeof record.body === 'number')
      bodyValue = { intValue: record.body };
    else if (typeof record.body === 'boolean')
      bodyValue = { boolValue: record.body };
    else {
      // A circular body would make JSON.stringify throw; keep the log record
      // rather than dropping it.
      try {
        bodyValue = { stringValue: JSON.stringify(record.body) };
      } catch {
        bodyValue = { stringValue: '[unserializable log body]' };
      }
    }

    const payload = {
      resourceLogs: [
        {
          resource: { attributes: [], droppedAttributesCount: 0 },
          scopeLogs: [
            {
              scope: {
                name: INSTRUMENTATION_LIBRARY.name,
                version: INSTRUMENTATION_LIBRARY.version,
              },
              logRecords: [
                {
                  timeUnixNano: (Date.now() * 1_000_000).toString(),
                  severityNumber: toSeverityNumber(record.severity),
                  severityText: record.severity.toUpperCase(),
                  body: bodyValue,
                  attributes,
                  ...(parent
                    ? { traceId: parent.traceId, spanId: parent.spanId }
                    : {}),
                },
              ],
            },
          ],
        },
      ],
    };
    postToTelemetryServer('/api/otlp', payload).catch(() => {
      // Best-effort; log shipping must never throw on the caller thread.
    });
  }
}

interface BuildSpanDataArgs {
  info: InstrumentationSpanInfo;
  customAttributes: SpanAttributes;
  traceId: string;
  spanId: string;
  parentSpanId?: string;
  startTime: number;
  endTime: number;
  status: { code: number; message?: string };
  exceptions: Array<Record<string, string>>;
}

/**
 * Builds the `SpanData` shape the telemetry server and Dev UI expect.
 */
function buildSpanData(args: BuildSpanDataArgs): SpanData {
  const { info, exceptions } = args;
  // Genkit's own attributes win over custom writes.
  const attributes: Record<string, any> = {
    ...info.labels,
    ...args.customAttributes,
    ...metadataToAttributes(info.metadata),
  };
  const spanData: SpanData = {
    spanId: args.spanId,
    traceId: args.traceId,
    startTime: args.startTime,
    endTime: args.endTime,
    attributes,
    displayName: info.metadata.name,
    links: [],
    instrumentationLibrary: { ...INSTRUMENTATION_LIBRARY },
    spanKind: 'INTERNAL',
    sameProcessAsParentSpan: { value: true },
    status: args.status.message
      ? { code: args.status.code, message: args.status.message }
      : { code: args.status.code },
    timeEvents: {
      timeEvent: exceptions.map((attrs) => ({
        time: args.endTime,
        annotation: { attributes: attrs, description: 'exception' },
      })),
    },
  };
  if (args.parentSpanId) {
    spanData.parentSpanId = args.parentSpanId;
  }
  return spanData;
}

/**
 * Encodes an error as OTLP exception event attributes: type prefers `code`
 * over `name`, empty fields are omitted, and nothing is recorded without a
 * type or message. The omission matters: the Dev UI titles interrupts
 * "Interrupted" only when `exception.message` is missing (`ToolInterruptError`
 * has an empty message).
 */
function toExceptionAttributes(
  e: Error & { code?: unknown }
): Record<string, string> | undefined {
  const attrs: Record<string, string> = {};
  if (e.code) {
    attrs['exception.type'] = String(e.code);
  } else if (e.name) {
    attrs['exception.type'] = e.name;
  }
  if (e.message) attrs['exception.message'] = e.message;
  if (e.stack) attrs['exception.stacktrace'] = e.stack;
  if (!attrs['exception.type'] && !attrs['exception.message']) return undefined;
  return attrs;
}

function genId(bytes: number): string {
  return randomBytes(bytes).toString('hex');
}

function toSeverityNumber(level: string): number {
  switch (level) {
    case 'debug':
      return 5;
    case 'info':
      return 9;
    case 'warn':
      return 13;
    case 'error':
      return 17;
    default:
      return 0;
  }
}
