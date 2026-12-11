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

import type { Part, TraceData } from '@genkit-ai/tools-common';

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
