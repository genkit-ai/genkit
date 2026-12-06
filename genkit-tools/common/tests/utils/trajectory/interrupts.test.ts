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

import { describe, expect, it } from 'vitest';
import type { NestedSpanData } from '../../../src/types/index.js';
import {
  collectScopeResumeDecisions,
  extractResumeDecisionsFromInput,
  hasCompatibleRef,
  isEnclosingTurnInterrupted,
  resolveToolInterrupt,
  takeMatchingByRefOrName,
} from '../../../src/utils/trajectory/interrupts.js';
import {
  makeAgentSpan,
  makeModelSpan,
  makeSpan,
  makeToolSpan,
  makeTurnSpan,
} from '../../fixtures/trajectory.js';

describe('trajectory interrupt helpers', () => {
  describe('hasCompatibleRef', () => {
    it.each([
      {
        name: 'matching refs',
        reqRef: 'ref-1',
        candidateRef: 'ref-1',
        expected: true,
      },
      {
        name: 'missing candidate ref',
        reqRef: 'ref-1',
        candidateRef: undefined,
        expected: true,
      },
      {
        name: 'conflicting refs',
        reqRef: 'ref-1',
        candidateRef: 'ref-2',
        expected: false,
      },
    ])('returns $expected for $name', ({ reqRef, candidateRef, expected }) => {
      expect(hasCompatibleRef(reqRef, candidateRef)).toBe(expected);
    });
  });

  describe('takeMatchingByRefOrName', () => {
    const makeItems = () => [
      { ref: 'ref-a', name: '/tool/search' },
      { ref: 'ref-b', name: '/tool/search' },
      { ref: undefined, name: '/tool.v2/mcp/lookup' },
    ];

    it('matches by exact ref', () => {
      expect(
        takeMatchingByRefOrName(
          makeItems(),
          'ref-b',
          'search',
          (i) => i.ref,
          (i) => i.name
        )?.ref
      ).toBe('ref-b');
    });

    it('returns undefined on conflicting refs instead of falling back to name', () => {
      expect(
        takeMatchingByRefOrName(
          makeItems(),
          'ref-missing',
          'search',
          (i) => i.ref,
          (i) => i.name
        )
      ).toBeUndefined();
    });

    it('falls back to short tool name when candidate ref is undefined', () => {
      expect(
        takeMatchingByRefOrName(
          makeItems(),
          'ref-c',
          'lookup',
          (i) => i.ref,
          (i) => i.name
        )?.name
      ).toBe('/tool.v2/mcp/lookup');
    });
  });

  describe('extractResumeDecisionsFromInput', () => {
    it('normalizes multipart respond content and omits empty content arrays', () => {
      const decisions = extractResumeDecisionsFromInput({
        resume: {
          respond: [
            {
              toolResponse: {
                ref: 'r-empty',
                name: 'toolA',
                output: { ok: 1 },
                content: [],
              },
            },
            {
              toolResponse: {
                ref: 'r-parts',
                name: 'toolB',
                output: { ok: 2 },
                content: ['raw string' as unknown as { text: string }],
              },
            },
          ],
        },
      });

      expect(decisions).toEqual([
        {
          name: 'toolA',
          ref: 'r-empty',
          strategy: 'respond',
          payload: { ok: 1 },
          output: { ok: 1 },
        },
        {
          name: 'toolB',
          ref: 'r-parts',
          strategy: 'respond',
          payload: { ok: 2 },
          output: { ok: 2 },
          content: [{ text: 'raw string' }],
        },
      ]);
    });
  });

  describe('collectScopeResumeDecisions (message fallbacks)', () => {
    it('extracts message-level respond/restart decisions while ignoring pending siblings and restarted outputs', () => {
      const decisions = collectScopeResumeDecisions([
        {
          messages: [
            {
              role: 'model',
              content: [
                {
                  toolRequest: { ref: 'rst-1', name: 'bookFlight', input: {} },
                  metadata: { resumed: { seat: '14A' } },
                },
              ],
            },
            {
              role: 'tool',
              metadata: { resumed: true },
              content: [
                {
                  toolResponse: {
                    ref: 'sib-1',
                    name: 'completedSibling',
                    output: { done: true },
                  },
                  metadata: { source: 'pending' },
                },
                {
                  toolResponse: {
                    ref: 'rsp-1',
                    name: 'userApproval',
                    output: { approved: true },
                  },
                  metadata: { interruptResponse: true },
                },
                {
                  toolResponse: {
                    ref: 'fb-1',
                    name: 'fallbackApproval',
                    output: { approved: false },
                  },
                },
                {
                  toolResponse: {
                    ref: 'rst-1',
                    name: 'bookFlight',
                    output: { pnr: 'XYZ' },
                  },
                },
              ],
            },
          ],
        },
      ]);

      expect(decisions).toEqual([
        {
          name: 'bookFlight',
          ref: 'rst-1',
          strategy: 'restart',
          payload: { seat: '14A' },
        },
        {
          name: 'userApproval',
          ref: 'rsp-1',
          strategy: 'respond',
          payload: { approved: true },
          output: { approved: true },
        },
        {
          name: 'fallbackApproval',
          ref: 'fb-1',
          strategy: 'respond',
          payload: { approved: false },
          output: { approved: false },
        },
      ]);
    });
  });

  describe('resolveToolInterrupt & ancestor boundaries', () => {
    it.each([
      {
        name: 'part metadata.interrupt',
        reqPart: {
          toolRequest: { ref: 'c1', name: 'approve' },
          metadata: { interrupt: { reason: 'confirm' } },
        },
        expected: { isInterrupted: true, interrupt: { reason: 'confirm' } },
      },
      {
        name: 'part metadata.resolvedInterrupt',
        reqPart: {
          toolRequest: { ref: 'c2', name: 'approve' },
          metadata: { resolvedInterrupt: true },
        },
        expected: { isInterrupted: true, interrupt: true },
      },
      {
        name: 'ToolInterruptError without genkit:metadata:interrupt',
        reqPart: { toolRequest: { ref: 'c3', name: 'approve' } },
        toolSpanErrAttr: 'ToolInterruptError: needs confirmation',
        expected: { isInterrupted: true, interrupt: true },
      },
    ])(
      'detects interrupt via $name',
      ({ reqPart, toolSpanErrAttr, expected }) => {
        const modelSpan = makeModelSpan({ spanId: 'm1' }) as NestedSpanData;
        expect(
          resolveToolInterrupt({
            reqPart,
            modelSpan,
            parentMap: new Map(),
            matchedToolSpan: undefined,
            toolSpanErrAttr,
            finishReason: 'stop',
            actionOutput: undefined,
          })
        ).toEqual(expected);
      }
    );

    it('keeps a succeeded sibling tool non-interrupted inside an interrupted turn', () => {
      const modelSpan = makeModelSpan({ spanId: 'm1' }) as NestedSpanData;
      const okSpan = makeToolSpan({
        spanId: 'ok-1',
        name: 'getWeather',
        output: { tempF: 70 },
      }) as NestedSpanData;

      expect(
        resolveToolInterrupt({
          reqPart: { toolRequest: { ref: 'w1', name: 'getWeather' } },
          modelSpan,
          parentMap: new Map(),
          matchedToolSpan: okSpan,
          toolSpanErrAttr: undefined,
          finishReason: 'interrupted',
          actionOutput: { tempF: 70 },
        })
      ).toEqual({ isInterrupted: false });
    });

    it('reads ancestor interrupt metadata from candidates[0].message', () => {
      const ancestor = makeSpan({
        spanId: 'gen-1',
        attributes: {
          'genkit:output': JSON.stringify({
            candidates: [
              {
                message: {
                  role: 'model',
                  content: [
                    {
                      toolRequest: { ref: 'cand-1', name: 'approve' },
                      metadata: { interrupt: { level: 'high' } },
                    },
                  ],
                },
              },
            ],
          }),
        },
      }) as NestedSpanData;
      const modelSpan = makeModelSpan({
        spanId: 'm1',
        parentSpanId: 'gen-1',
      }) as NestedSpanData;

      expect(
        resolveToolInterrupt({
          reqPart: { toolRequest: { ref: 'cand-1', name: 'approve' } },
          modelSpan,
          parentMap: new Map([['m1', ancestor]]),
          matchedToolSpan: undefined,
          toolSpanErrAttr: undefined,
          finishReason: 'stop',
          actionOutput: undefined,
        })
      ).toEqual({ isInterrupted: true, interrupt: { level: 'high' } });
    });

    it('stops ancestor traversal at a completed turn (finishReason: stop)', () => {
      const rootAgent = makeAgentSpan({
        spanId: 'root-agent',
        output: {
          finishReason: 'interrupted',
          message: {
            role: 'model',
            content: [
              {
                toolRequest: { name: 'transfer' },
                metadata: { interrupt: { fromTurn2: true } },
              },
            ],
          },
        },
      }) as NestedSpanData;
      const completedTurn1 = makeTurnSpan({
        spanId: 'turn-1',
        parentSpanId: 'root-agent',
        turn: 1,
        output: { finishReason: 'stop' },
      }) as NestedSpanData;
      const modelInTurn1 = makeModelSpan({
        spanId: 'm1',
        parentSpanId: 'turn-1',
      }) as NestedSpanData;
      const parentMap = new Map<string, NestedSpanData>([
        ['turn-1', rootAgent],
        ['m1', completedTurn1],
      ]);

      expect(isEnclosingTurnInterrupted(modelInTurn1, parentMap)).toBe(false);
      expect(
        resolveToolInterrupt({
          reqPart: { toolRequest: { name: 'transfer' } },
          modelSpan: modelInTurn1,
          parentMap,
          matchedToolSpan: undefined,
          toolSpanErrAttr: undefined,
          finishReason: 'stop',
          actionOutput: undefined,
        })
      ).toEqual({ isInterrupted: false });
    });
  });
});
