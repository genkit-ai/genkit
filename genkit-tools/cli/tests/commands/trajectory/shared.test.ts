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

import type { TrajectoryBundle } from '@genkit-ai/tools-common';
import { Command } from 'commander';
import { describe, expect, it } from 'vitest';
import {
  addTrajectoryTargetOptions,
  getTrajectoryTarget,
  resolveTrajectoryTarget,
  sanitizeTrajectoryBundle,
  type TrajectoryTargetOptions,
} from '../../../src/commands/trajectory/shared.js';
import type { TrajectoryTarget } from '../../../src/utils/trajectory.js';
import { SAMPLE_PNG_DATA_URL } from '../../fixtures/trace.js';

describe('resolveTrajectoryTarget', () => {
  it.each([
    {
      name: 'single trace ID',
      traceId: 't1',
      session: undefined,
      expected: {
        target: { kind: 'trace', traceId: 't1', expandSession: false },
      },
    },
    {
      name: 'trace ID with --session expansion',
      traceId: 't1',
      session: true,
      expected: {
        target: { kind: 'trace', traceId: 't1', expandSession: true },
      },
    },
    {
      name: 'direct --session <sessionId>',
      traceId: undefined,
      session: 'sess-1',
      expected: { target: { kind: 'session', sessionId: 'sess-1' } },
    },
    {
      name: 'neither trace ID nor --session',
      traceId: undefined,
      session: undefined,
      expected: { error: 'Provide a <traceId> or --session <sessionId>.' },
    },
    {
      name: '--session without trace ID or session ID',
      traceId: undefined,
      session: true,
      expected: {
        error:
          'The --session flag requires either a <traceId> argument or a <sessionId> value.',
      },
    },
    {
      name: 'whitespace-only --session value',
      traceId: undefined,
      session: '   ',
      expected: {
        error: 'The --session flag requires a non-empty session ID.',
      },
    },
    {
      name: 'both trace ID and explicit --session <sessionId>',
      traceId: 't1',
      session: 'sess-1',
      expected: {
        error:
          "Cannot specify both <traceId> and a session ID with --session. Pass either '<traceId> --session' or '--session <sessionId>'.",
      },
    },
  ])('resolves $name', ({ traceId, session, expected }) => {
    expect(resolveTrajectoryTarget(traceId, session)).toEqual(expected);
  });
});

describe('addTrajectoryTargetOptions', () => {
  function createTestCommand() {
    let resolvedTarget: TrajectoryTarget | undefined;
    const errLines: string[] = [];
    const cmd = addTrajectoryTargetOptions(
      new Command('sample').exitOverride().configureOutput({
        writeOut: () => {},
        writeErr: (str) => errLines.push(str),
      })
    ).action(
      (traceId: string | undefined, options: TrajectoryTargetOptions) => {
        resolvedTarget = getTrajectoryTarget(traceId, options);
      }
    );
    return { cmd, getTarget: () => resolvedTarget, errLines };
  }

  it.each([
    {
      name: 'single trace ID',
      argv: ['t1'],
      expected: { kind: 'trace', traceId: 't1', expandSession: false },
    },
    {
      name: 'trace ID with --session',
      argv: ['t1', '--session'],
      expected: { kind: 'trace', traceId: 't1', expandSession: true },
    },
    {
      name: 'direct --session <sessionId>',
      argv: ['--session', 'sess-1'],
      expected: { kind: 'session', sessionId: 'sess-1' },
    },
  ])('passes validated $name to action', async ({ argv, expected }) => {
    const { cmd, getTarget } = createTestCommand();
    await cmd.parseAsync(['node', 'sample', ...argv]);
    expect(getTarget()).toEqual(expected);
  });

  it.each([
    {
      name: 'neither trace ID nor --session',
      argv: [],
      errorPattern: /error: Provide a <traceId> or --session <sessionId>\./,
    },
    {
      name: '--session alone',
      argv: ['--session'],
      errorPattern:
        /error: The --session flag requires either a <traceId> argument or a <sessionId> value\./,
    },
    {
      name: 'whitespace-only --session value',
      argv: ['--session', '   '],
      errorPattern:
        /error: The --session flag requires a non-empty session ID\./,
    },
    {
      name: 'both trace ID and explicit --session <sessionId>',
      argv: ['t1', '--session', 'sess-1'],
      errorPattern:
        /error: Cannot specify both <traceId> and a session ID with --session/,
    },
  ])(
    'rejects $name in preAction before action runs',
    async ({ argv, errorPattern }) => {
      const { cmd, getTarget, errLines } = createTestCommand();
      await expect(cmd.parseAsync(['node', 'sample', ...argv])).rejects.toThrow(
        errorPattern
      );
      expect(getTarget()).toBeUndefined();
      expect(errLines.join('')).toMatch(errorPattern);
    }
  );
});

describe('sanitizeTrajectoryBundle', () => {
  it('preserves long base64-shaped identifier fields while sanitizing media payloads', () => {
    const longRootId = 'A'.repeat(100);
    const longSubId = 'B'.repeat(100);
    const longSessionId = 'C'.repeat(100);
    const longStepId = 'D'.repeat(100);
    const longTraceId = 'E'.repeat(100);
    const longSpanId = 'F'.repeat(100);
    const longActionId = 'G'.repeat(100);
    const longActionSpanId = 'H'.repeat(100);

    const bundle: TrajectoryBundle = {
      rootTrajectoryId: longRootId,
      sessionId: longSessionId,
      trajectories: {
        [longRootId]: {
          trajectoryId: longRootId,
          status: 'success',
          startTime: 1000,
          endTime: 1500,
          tools: [],
          steps: [
            {
              stepId: longStepId,
              stepNumber: 1,
              traceId: longTraceId,
              spanId: longSpanId,
              source: 'agent',
              startTime: 1000,
              endTime: 1500,
              content: [
                {
                  media: {
                    url: SAMPLE_PNG_DATA_URL,
                    contentType: 'image/png',
                  },
                },
              ],
              actions: [
                {
                  actionId: longActionId,
                  spanId: longActionSpanId,
                  name: 'delegate',
                  type: 'subagent',
                  status: 'success',
                  subtrajectoryId: longSubId,
                },
              ],
            },
          ],
        },
        [longSubId]: {
          trajectoryId: longSubId,
          parentTrajectoryId: longRootId,
          status: 'success',
          startTime: 1100,
          endTime: 1200,
          tools: [],
          steps: [],
        },
      },
    };

    const sanitized = sanitizeTrajectoryBundle(bundle);

    expect(sanitized).toMatchObject({
      rootTrajectoryId: longRootId,
      sessionId: longSessionId,
      trajectories: {
        [longRootId]: {
          trajectoryId: longRootId,
          steps: [
            {
              stepId: longStepId,
              traceId: longTraceId,
              spanId: longSpanId,
              content: [
                {
                  media: {
                    url: 'data:image/png;base64,<... 72 B base64 data ...>',
                  },
                },
              ],
              actions: [
                {
                  actionId: longActionId,
                  spanId: longActionSpanId,
                  subtrajectoryId: longSubId,
                },
              ],
            },
          ],
        },
        [longSubId]: {
          trajectoryId: longSubId,
          parentTrajectoryId: longRootId,
        },
      },
    });
  });
});
