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
import {
  TrajectoryBundleSchema,
  type TrajectoryBundle,
} from '../../../src/types/index.js';
import {
  extractTrajectoryFromTraces,
  mergeTrajectoryBundles,
} from '../../../src/utils/index.js';
import {
  MOCK_SESSION_SUBAGENT_TRACE_1,
  MOCK_SESSION_SUBAGENT_TRACE_2,
  MOCK_SESSION_TURN_1_TRACE,
  MOCK_SESSION_TURN_2_TRACE,
  makeAgentSpan,
  makeBundle,
  makeInterruptedBundle,
  makeModelSpan,
  makeStep,
  makeTrace,
} from './mock_data.js';

describe('extractTrajectoryFromTraces', () => {
  it('returns an empty bundle when given no traces', () => {
    expect(extractTrajectoryFromTraces([])).toEqual({
      rootTrajectoryId: '',
      trajectories: {},
    });
  });

  it('extracts a single trace directly', () => {
    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([MOCK_SESSION_TURN_1_TRACE])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-1',
      sessionId: 'sess-multi',
      trajectories: {
        'trace-1': {
          trajectoryId: 'trace-1',
          agentName: 'weatherAgent',
          steps: [
            { stepId: 'turn-1-1', stepNumber: 1, content: [{ text: 'Hi' }] },
            { stepId: 'm1-1', stepNumber: 2, content: [{ text: 'Hello!' }] },
          ],
        },
      },
    });
  });

  it('merges multi-trace session traces chronologically with sequential stepNumber, turnIndex, usage, and tools', () => {
    // Intentionally pass out of chronological order
    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([
        MOCK_SESSION_TURN_2_TRACE,
        MOCK_SESSION_TURN_1_TRACE,
      ])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-1',
      sessionId: 'sess-multi',
      trajectories: {
        'trace-1': {
          trajectoryId: 'trace-1',
          agentName: 'weatherAgent',
          status: 'success',
          finishReason: 'stop',
          systemInstructions: 'Be concise.',
          startTime: 100,
          endTime: 700,
          tools: [
            { name: 'getWeather', description: 'Gets weather' },
            { name: 'getTime', description: 'Gets local time' },
          ],
          usage: { inputTokens: 35, outputTokens: 13, totalTokens: 48 },
          steps: [
            {
              stepId: 'turn-1-1',
              stepNumber: 1,
              traceId: 'trace-1',
              turnIndex: 0,
              source: 'user',
              content: [{ text: 'Hi' }],
            },
            {
              stepId: 'm1-1',
              stepNumber: 2,
              traceId: 'trace-1',
              turnIndex: 0,
              source: 'agent',
              content: [{ text: 'Hello!' }],
            },
            {
              stepId: 'trace-2:turn-1-1',
              stepNumber: 3,
              traceId: 'trace-2',
              turnIndex: 1,
              source: 'user',
              content: [{ text: 'Weather in NYC?' }],
            },
            {
              stepId: 'm2-1',
              stepNumber: 4,
              traceId: 'trace-2',
              turnIndex: 1,
              source: 'agent',
              content: [{ text: 'Sunny in NYC.' }],
            },
          ],
        },
      },
    });
    expect(bundle.trajectories['trace-2']).toBeUndefined();
  });

  it('re-points child subagent parentTrajectoryId to the merged rootTrajectoryId', () => {
    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([
        MOCK_SESSION_SUBAGENT_TRACE_1,
        MOCK_SESSION_SUBAGENT_TRACE_2,
      ])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-1',
      trajectories: {
        'trace-1': {
          steps: [
            { stepNumber: 1, traceId: 'trace-1' },
            { stepNumber: 2, traceId: 'trace-1' },
            { stepNumber: 3, traceId: 'trace-2' },
            {
              stepNumber: 4,
              traceId: 'trace-2',
              actions: [
                {
                  actionId: 'sub-call',
                  type: 'subagent',
                  subtrajectoryId: 'sub-helper',
                },
              ],
            },
          ],
        },
        'sub-helper': {
          parentTrajectoryId: 'trace-1',
          agentName: 'helper',
        },
      },
    });
    expect(bundle.trajectories['trace-2']).toBeUndefined();
  });

  it('orders span-timestamped traces when top-level trace.startTime is omitted', () => {
    const traceLater = makeTrace(
      [
        makeAgentSpan({
          spanId: 'agent-2',
          name: 'agent',
          startTime: 500,
          endTime: 600,
        }),
        makeModelSpan({
          spanId: 'm2',
          parentSpanId: 'agent-2',
          startTime: 510,
          endTime: 590,
          messages: [{ role: 'user', content: [{ text: 'Second' }] }],
          outputMessage: { role: 'model', content: [{ text: '2nd' }] },
        }),
      ],
      { traceId: 'trace-later' }
    );
    delete traceLater.startTime;

    const traceEarlier = makeTrace(
      [
        makeAgentSpan({
          spanId: 'agent-1',
          name: 'agent',
          startTime: 100,
          endTime: 200,
        }),
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: 'agent-1',
          startTime: 110,
          endTime: 190,
          messages: [{ role: 'user', content: [{ text: 'First' }] }],
          outputMessage: { role: 'model', content: [{ text: '1st' }] },
        }),
      ],
      { traceId: 'trace-earlier' }
    );
    delete traceEarlier.startTime;

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([traceLater, traceEarlier])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-earlier',
      trajectories: {
        'trace-earlier': {
          startTime: 100,
          endTime: 600,
          steps: [
            { traceId: 'trace-earlier', content: [{ text: 'First' }] },
            { traceId: 'trace-earlier', content: [{ text: '1st' }] },
            { traceId: 'trace-later', content: [{ text: 'Second' }] },
            { traceId: 'trace-later', content: [{ text: '2nd' }] },
          ],
        },
      },
    });
    expect(bundle.trajectories['trace-later']).toBeUndefined();
  });
});

describe('mergeTrajectoryBundles', () => {
  it('returns an empty bundle when given no bundles', () => {
    expect(mergeTrajectoryBundles([])).toEqual({
      rootTrajectoryId: '',
      trajectories: {},
    });
  });

  it('returns the original bundle unchanged when given a single bundle', () => {
    const single = makeBundle('only', { startTime: 10, endTime: 20 });
    expect(mergeTrajectoryBundles([single])).toBe(single);
  });

  it('returns the first bundle when none contain a root trajectory', () => {
    const first: TrajectoryBundle = {
      rootTrajectoryId: '',
      trajectories: {},
    };
    const second: TrajectoryBundle = {
      rootTrajectoryId: '',
      trajectories: {},
    };
    expect(mergeTrajectoryBundles([first, second])).toBe(first);
  });

  it('skips malformed bundles without corrupting rootTrajectoryId', () => {
    const emptyBundle: TrajectoryBundle = {
      rootTrajectoryId: '',
      trajectories: {},
    };
    const valid = makeBundle('valid-root', {
      startTime: 200,
      endTime: 300,
      agentName: 'myAgent',
    });

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([emptyBundle, valid])
    );

    expect(merged).toMatchObject({
      rootTrajectoryId: 'valid-root',
      trajectories: {
        'valid-root': {
          trajectoryId: 'valid-root',
          agentName: 'myAgent',
          startTime: 200,
          endTime: 300,
        },
      },
    });
    expect(merged.trajectories['']).toBeUndefined();
  });

  it('clamps endTime to startTime when all roots have zero endTime', () => {
    const b1 = makeBundle('t1', { startTime: 200, endTime: 0 });
    const b2 = makeBundle('t2', { startTime: 300, endTime: 0 });

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      trajectories: {
        t1: { startTime: 200, endTime: 200 },
      },
    });
    expect(merged.trajectories['t2']).toBeUndefined();
  });

  it('prefers latest agentName, systemInstructions, tool definitions, and merges root metadata', () => {
    const b1 = makeBundle('t1', {
      agentName: 'agentV1',
      systemInstructions: 'Prompt v1',
      tools: [{ name: 'search', description: 'Search v1' }],
      metadata: { env: 'prod', version: 1 },
      startTime: 100,
      endTime: 200,
    });
    const b2 = makeBundle(
      't2',
      {
        agentName: 'agentV2',
        systemInstructions: 'Prompt v2',
        tools: [
          { name: 'search', description: 'Search v2' },
          { name: 'fetch', description: 'Fetch URL' },
        ],
        metadata: { version: 2, turnTag: 'final' },
        startTime: 300,
        endTime: 400,
      },
      {},
      'sess-late'
    );

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      rootTrajectoryId: 't1',
      sessionId: 'sess-late',
      trajectories: {
        t1: {
          agentName: 'agentV2',
          systemInstructions: 'Prompt v2',
          tools: [
            { name: 'search', description: 'Search v2' },
            { name: 'fetch', description: 'Fetch URL' },
          ],
          metadata: { env: 'prod', version: 2, turnTag: 'final' },
        },
      },
    });
    expect(merged.trajectories['t2']).toBeUndefined();
  });

  it('disambiguates colliding stepIds when traceId is absent', () => {
    const b1 = makeBundle('t1', {
      startTime: 100,
      endTime: 200,
      steps: [makeStep({ stepId: 'dup', content: [{ text: 'First' }] })],
    });
    const b2 = makeBundle('t2', {
      startTime: 300,
      endTime: 400,
      steps: [
        makeStep({
          stepId: 'dup',
          startTime: 310,
          endTime: 390,
          content: [{ text: 'Second' }],
        }),
      ],
    });

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      trajectories: {
        t1: {
          steps: [
            { stepId: 'dup', stepNumber: 1 },
            { stepId: 'dup-2', stepNumber: 2 },
          ],
        },
      },
    });
    expect(merged.trajectories['t2']).toBeUndefined();
  });

  it('re-parents direct child subagents to the merged root while preserving grandchild links', () => {
    const b1 = makeBundle('t1', { startTime: 100, endTime: 200 });
    const b2 = makeBundle(
      't2',
      { startTime: 300, endTime: 400 },
      {
        'child-1': {
          trajectoryId: 'child-1',
          parentTrajectoryId: 't2',
          status: 'success',
          tools: [],
          steps: [],
          startTime: 320,
          endTime: 350,
        },
        'grandchild-1': {
          trajectoryId: 'grandchild-1',
          parentTrajectoryId: 'child-1',
          status: 'success',
          tools: [],
          steps: [],
          startTime: 325,
          endTime: 345,
        },
      }
    );

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      rootTrajectoryId: 't1',
      trajectories: {
        'child-1': { parentTrajectoryId: 't1' },
        'grandchild-1': { parentTrajectoryId: 'child-1' },
      },
    });
    expect(merged.trajectories['t2']).toBeUndefined();
  });

  it('disambiguates colliding child trajectory IDs and remaps parentTrajectoryId and subtrajectoryId references', () => {
    const b1 = makeBundle(
      't1',
      {
        startTime: 100,
        endTime: 200,
        steps: [
          makeStep({
            stepId: 's1',
            actions: [
              {
                actionId: 'call-1',
                name: 'delegate',
                type: 'subagent',
                status: 'success',
                subtrajectoryId: 'sub-1',
              },
            ],
          }),
        ],
      },
      {
        'sub-1': {
          trajectoryId: 'sub-1',
          parentTrajectoryId: 't1',
          agentName: 'helperV1',
          status: 'success',
          tools: [],
          steps: [],
          startTime: 120,
          endTime: 180,
        },
        'leaf-1': {
          trajectoryId: 'leaf-1',
          parentTrajectoryId: 'sub-1',
          agentName: 'leafV1',
          status: 'success',
          tools: [],
          steps: [],
          startTime: 130,
          endTime: 170,
        },
      }
    );

    const b2 = makeBundle(
      't2',
      {
        startTime: 300,
        endTime: 400,
        steps: [
          makeStep({
            stepId: 's2',
            startTime: 310,
            endTime: 390,
            actions: [
              {
                actionId: 'call-2',
                name: 'delegate',
                type: 'subagent',
                status: 'success',
                subtrajectoryId: 'sub-1',
              },
              {
                actionId: 'call-root-collision',
                name: 'delegateRootId',
                type: 'subagent',
                status: 'success',
                subtrajectoryId: 't1',
              },
            ],
          }),
        ],
      },
      {
        'sub-1': {
          trajectoryId: 'sub-1',
          parentTrajectoryId: 't2',
          agentName: 'helperV2',
          status: 'success',
          tools: [],
          steps: [
            makeStep({
              stepId: 'sub-s1',
              actions: [
                {
                  actionId: 'gc-call',
                  name: 'delegateLeaf',
                  type: 'subagent',
                  status: 'success',
                  subtrajectoryId: 'leaf-1',
                },
              ],
            }),
          ],
          startTime: 320,
          endTime: 380,
        },
        'leaf-1': {
          trajectoryId: 'leaf-1',
          parentTrajectoryId: 'sub-1',
          agentName: 'leaf',
          status: 'success',
          tools: [],
          steps: [],
          startTime: 330,
          endTime: 370,
        },
        // Collides with merged rootTrajectoryId ('t1')
        t1: {
          trajectoryId: 't1',
          parentTrajectoryId: 't2',
          agentName: 'collidingChild',
          status: 'success',
          tools: [],
          steps: [],
          startTime: 340,
          endTime: 360,
        },
      }
    );

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      rootTrajectoryId: 't1',
      trajectories: {
        t1: {
          trajectoryId: 't1',
          steps: [
            { actions: [{ actionId: 'call-1', subtrajectoryId: 'sub-1' }] },
            {
              actions: [
                { actionId: 'call-2', subtrajectoryId: 't2:sub-1' },
                { actionId: 'call-root-collision', subtrajectoryId: 't2:t1' },
              ],
            },
          ],
        },
        'sub-1': {
          trajectoryId: 'sub-1',
          parentTrajectoryId: 't1',
          agentName: 'helperV1',
        },
        'leaf-1': {
          trajectoryId: 'leaf-1',
          parentTrajectoryId: 'sub-1',
          agentName: 'leafV1',
        },
        't2:sub-1': {
          trajectoryId: 't2:sub-1',
          parentTrajectoryId: 't1',
          agentName: 'helperV2',
          steps: [
            {
              actions: [{ actionId: 'gc-call', subtrajectoryId: 't2:leaf-1' }],
            },
          ],
        },
        't2:leaf-1': {
          trajectoryId: 't2:leaf-1',
          parentTrajectoryId: 't2:sub-1',
          agentName: 'leaf',
        },
        't2:t1': {
          trajectoryId: 't2:t1',
          parentTrajectoryId: 't1',
          agentName: 'collidingChild',
        },
      },
    });
    expect(merged.trajectories['t2']).toBeUndefined();
  });

  it('preserves explicit non-interrupted finishReason from the latest root', () => {
    const b1 = makeInterruptedBundle();
    const b2 = makeBundle('t2', {
      status: 'success',
      finishReason: 'length',
      startTime: 300,
      endTime: 400,
      steps: [
        makeStep({
          stepId: 's2',
          startTime: 310,
          endTime: 390,
          finishReason: 'length',
          content: [{ text: 'Truncated' }],
        }),
      ],
    });

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      trajectories: {
        t1: { status: 'success', finishReason: 'length' },
      },
    });
    expect(merged.trajectories['t2']).toBeUndefined();
  });

  it('uses latest completed trace outcome even when finishReason is omitted', () => {
    const b1 = makeInterruptedBundle();
    const b2 = makeBundle('t2', {
      status: 'success',
      startTime: 300,
      endTime: 400,
      steps: [
        makeStep({
          stepId: 's2',
          startTime: 310,
          endTime: 390,
          content: [{ text: 'Completed without finishReason' }],
        }),
      ],
    });

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      trajectories: {
        t1: { status: 'success' },
      },
    });
    expect(merged.trajectories['t1'].finishReason).toBeUndefined();
    expect(merged.trajectories['t2']).toBeUndefined();
  });

  it('stays interrupted when a trailing empty bundle has default status success', () => {
    const b1 = makeInterruptedBundle();
    const b2 = makeBundle('t2-empty', {
      status: 'success',
      startTime: 300,
      endTime: 350,
    });

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      trajectories: {
        t1: { status: 'interrupted', finishReason: 'interrupted' },
      },
    });
    expect(merged.trajectories['t2-empty']).toBeUndefined();
  });

  it('preserves error status, finishReason, and error payload from a trailing empty error root', () => {
    const b1 = makeInterruptedBundle();
    const b2 = makeBundle('t2-err', {
      status: 'error',
      finishReason: 'failed',
      error: { message: 'Boom' },
      startTime: 300,
      endTime: 350,
    });

    const merged = TrajectoryBundleSchema.parse(
      mergeTrajectoryBundles([b1, b2])
    );

    expect(merged).toMatchObject({
      trajectories: {
        t1: {
          status: 'error',
          finishReason: 'failed',
          error: { message: 'Boom' },
        },
      },
    });
    expect(merged.trajectories['t2-err']).toBeUndefined();
  });
});
