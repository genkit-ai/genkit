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

import type { Part, SpanData, TraceData } from '@genkit-ai/tools-common';

/** Minimal 1x1 PNG data URL for testing base64 media sanitization. */
export const SAMPLE_PNG_DATA_URL =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

/** Builds a minimal valid `SpanData` with sensible defaults and partial overrides. */
export function makeSpan(overrides: Partial<SpanData> = {}): SpanData {
  const spanId = overrides.spanId ?? 'span-1';
  return {
    traceId: 'trace-1',
    spanId,
    startTime: 100,
    endTime: 200,
    attributes: {},
    instrumentationLibrary: { name: 'genkit-tracer', version: 'v1' },
    spanKind: 'INTERNAL',
    status: { code: 0 },
    ...overrides,
    displayName: overrides.displayName ?? spanId,
  };
}

/**
 * Builds a minimal valid `TraceData` record.
 *
 * Accepts either a list of spans (auto-keyed by `spanId`, with `startTime` and
 * `endTime` inferred when not explicitly overridden) plus optional overrides,
 * or partial `TraceData` overrides directly.
 */
export function makeTrace(overrides?: Partial<TraceData>): TraceData;
export function makeTrace(
  spans: SpanData[],
  overrides?: Partial<TraceData>
): TraceData;
export function makeTrace(
  spansOrOverrides: SpanData[] | Partial<TraceData> = [],
  maybeOverrides: Partial<TraceData> = {}
): TraceData {
  const spans = Array.isArray(spansOrOverrides) ? spansOrOverrides : [];
  const overrides = Array.isArray(spansOrOverrides)
    ? maybeOverrides
    : spansOrOverrides;

  const traceId = overrides.traceId ?? spans[0]?.traceId ?? 'trace-1';
  const keyedSpans: Record<string, SpanData> = {};
  let minStart = Number.POSITIVE_INFINITY;
  let maxEnd = 0;

  for (const span of spans) {
    keyedSpans[span.spanId] = overrides.traceId
      ? { ...span, traceId }
      : { ...span };
    if (span.startTime < minStart) minStart = span.startTime;
    if (span.endTime > maxEnd) maxEnd = span.endTime;
  }

  return {
    traceId,
    ...(spans.length > 0
      ? {
          startTime: Number.isFinite(minStart) ? minStart : 0,
          endTime: maxEnd,
        }
      : {}),
    ...overrides,
    spans: overrides.spans ? { ...keyedSpans, ...overrides.spans } : keyedSpans,
  };
}

/** Options for {@link makeAgentTrace}. */
export interface MakeAgentTraceOptions {
  traceId?: string;
  sessionId?: string;
  userText?: string;
  userContent?: Part[];
  modelText?: string;
  startTime?: number;
  endTime?: number;
}

/** Builds a minimal single-turn agent `TraceData` fixture for trace CLI tests. */
export function makeAgentTrace(options: MakeAgentTraceOptions = {}): TraceData {
  const {
    traceId = 't1',
    sessionId,
    userText = 'Hi',
    userContent = [{ text: userText }],
    modelText = 'Hello!',
    startTime = 1_700_000_000_000,
    endTime = 1_700_000_001_000,
  } = options;
  return {
    traceId,
    displayName: '/agent/assistant',
    startTime,
    endTime,
    spans: {
      [`${traceId}-root`]: {
        spanId: `${traceId}-root`,
        traceId,
        displayName: '/agent/assistant',
        startTime,
        endTime,
        instrumentationLibrary: { name: 'genkit-tracer' },
        spanKind: 'INTERNAL',
        attributes: {
          'genkit:type': 'action',
          'genkit:metadata:subtype': 'agent',
          'genkit:name': 'assistant',
          ...(sessionId
            ? { 'genkit:metadata:agent:sessionId': sessionId }
            : {}),
        },
      },
      [`${traceId}-model`]: {
        spanId: `${traceId}-model`,
        parentSpanId: `${traceId}-root`,
        traceId,
        displayName: '/model/googleai/gemini-flash-latest',
        startTime: startTime + 10,
        endTime: endTime - 10,
        instrumentationLibrary: { name: 'genkit-tracer' },
        spanKind: 'INTERNAL',
        attributes: {
          'genkit:type': 'action',
          'genkit:metadata:subtype': 'model',
          'genkit:name': 'googleai/gemini-flash-latest',
          'genkit:input': JSON.stringify({
            messages: [{ role: 'user', content: userContent }],
          }),
          'genkit:output': JSON.stringify({
            message: { role: 'model', content: [{ text: modelText }] },
            finishReason: 'stop',
          }),
        },
      },
    },
  };
}
