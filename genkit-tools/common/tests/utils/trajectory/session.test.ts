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
  MOCK_CROSS_TRACE_RESPOND_INT,
  MOCK_CROSS_TRACE_RESPOND_RES,
  MOCK_CROSS_TRACE_RESTART_INT,
  MOCK_CROSS_TRACE_RESTART_RES,
  MOCK_CROSS_TRACE_SUBAGENT_INT,
  MOCK_CROSS_TRACE_SUBAGENT_RES,
  MOCK_SESSION_SUBAGENT_TRACE_1,
  MOCK_SESSION_SUBAGENT_TRACE_2,
  MOCK_SESSION_TURN_1_TRACE,
  MOCK_SESSION_TURN_2_TRACE,
  makeAgentSpan,
  makeBundle,
  makeInterruptedBundle,
  makeModelSpan,
  makeSimpleInterruptTrace,
  makeSimpleResumeTrace,
  makeSpan,
  makeStep,
  makeToolSpan,
  makeTrace,
} from '../../fixtures/trajectory.js';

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

describe('cross-trace HITL interrupt and resume pairing', () => {
  it('pairs cross-trace respond decisions (including multipart content) and preserves latest finishReason', () => {
    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([
        MOCK_CROSS_TRACE_RESPOND_INT,
        MOCK_CROSS_TRACE_RESPOND_RES,
      ])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-int',
      sessionId: 'sess-hitl-cross',
      trajectories: {
        'trace-int': {
          status: 'success',
          finishReason: 'length',
          steps: [
            { traceId: 'trace-int', source: 'user' },
            {
              traceId: 'trace-int',
              finishReason: 'interrupted',
              actions: [
                {
                  actionId: 'call_373433',
                  name: 'userApproval',
                  status: 'interrupted',
                  interrupt: true,
                  output: { approved: false },
                  content: [{ text: 'Denied by approver' }],
                  resume: {
                    strategy: 'respond',
                    payload: { approved: false },
                  },
                },
              ],
            },
            {
              traceId: 'trace-res',
              finishReason: 'length',
              content: [{ text: 'Transfer cancelled.' }],
            },
          ],
        },
      },
    });
    expect(bundle.trajectories['trace-res']).toBeUndefined();
  });

  it('pairs cross-trace restart decisions and restarted tool.v2 outputs and content', () => {
    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([
        MOCK_CROSS_TRACE_RESTART_INT,
        MOCK_CROSS_TRACE_RESTART_RES,
      ])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-int-r',
      trajectories: {
        'trace-int-r': {
          status: 'success',
          finishReason: 'stop',
          steps: [
            {},
            {
              actions: [
                {
                  actionId: 'flt-1',
                  name: 'bookFlight',
                  status: 'interrupted',
                  interrupt: { seatNeeded: true },
                  output: { pnr: 'ABC123', seat: '14C' },
                  content: [{ text: 'Boarding pass issued' }],
                  resume: { strategy: 'restart', payload: { seat: '14C' } },
                },
              ],
            },
            {
              traceId: 'trace-res-r',
              content: [{ text: 'Booked seat 14C.' }],
            },
          ],
        },
      },
    });
    expect(bundle.trajectories['trace-res-r']).toBeUndefined();
  });

  it('pairs ref-less interrupted actions via resumed tool message fallback', () => {
    const interruptTrace = makeSimpleInterruptTrace({
      traceId: 'trace-noref-int',
      agentSpanId: 'agent-1',
      modelSpanId: 'm1',
      toolName: 'confirm',
      input: { item: 'order-1' },
      startTime: 100,
      endTime: 250,
    });
    const resumeTrace = makeSimpleResumeTrace({
      traceId: 'trace-noref-res',
      agentSpanId: 'agent-2',
      modelSpanId: 'm2',
      messages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'confirm',
                ref: 'resumed-ref',
                output: { ok: true },
              },
            },
          ],
          metadata: { resumed: true },
        },
      ],
      outputText: 'Confirmed.',
      startTime: 400,
      endTime: 600,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([interruptTrace, resumeTrace])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-noref-int',
      trajectories: {
        'trace-noref-int': {
          status: 'success',
          finishReason: 'stop',
          steps: [
            { traceId: 'trace-noref-int', source: 'user' },
            {
              traceId: 'trace-noref-int',
              actions: [
                {
                  actionId: 'm1-action-1',
                  name: 'confirm',
                  status: 'interrupted',
                  output: { ok: true },
                  resume: { strategy: 'respond', payload: { ok: true } },
                },
              ],
            },
            { traceId: 'trace-noref-res', content: [{ text: 'Confirmed.' }] },
          ],
        },
      },
    });
    expect(bundle.trajectories['trace-noref-res']).toBeUndefined();
  });

  it('ignores resume decisions inside trajectory-excluded subtrees', () => {
    const interruptTrace = makeSimpleInterruptTrace({
      traceId: 'trace-excl-int',
      agentSpanId: 'agent-1',
      modelSpanId: 'm1',
      toolName: 'confirm',
      ref: 'c-1',
      startTime: 100,
      endTime: 250,
    });
    const resumeTrace = makeSimpleResumeTrace({
      traceId: 'trace-excl-res',
      agentSpanId: 'agent-2',
      modelSpanId: 'm2',
      extraSpans: [
        makeSpan({
          spanId: 'excluded-parent',
          parentSpanId: 'agent-2',
          displayName: 'internal',
          startTime: 405,
          endTime: 410,
          attributes: { 'genkit:metadata:trajectory:exclude': true },
        }),
        makeSpan({
          spanId: 'excluded-child',
          parentSpanId: 'excluded-parent',
          displayName: 'generate',
          startTime: 406,
          endTime: 409,
          attributes: {
            'genkit:input': JSON.stringify({
              resume: {
                respond: [
                  {
                    toolResponse: {
                      name: 'confirm',
                      ref: 'c-1',
                      output: { ok: 'from-excluded' },
                    },
                  },
                ],
              },
            }),
          },
        }),
      ],
      messages: [{ role: 'user', content: [{ text: 'Never mind' }] }],
      startTime: 400,
      endTime: 600,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([interruptTrace, resumeTrace])
    );

    expect(
      bundle.trajectories['trace-excl-int'].steps[1].actions[0].resume
    ).toBeUndefined();
  });

  it('ignores pending sibling tool responses when collecting cross-trace resume fallbacks', () => {
    const interruptTrace = makeSimpleInterruptTrace({
      traceId: 'trace-pend-int',
      agentSpanId: 'agent-1',
      modelSpanId: 'm1',
      toolName: 'confirm',
      startTime: 100,
      endTime: 250,
    });
    const resumeTrace = makeSimpleResumeTrace({
      traceId: 'trace-pend-res',
      agentSpanId: 'agent-2',
      modelSpanId: 'm2',
      messages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'confirm',
                output: { ok: 'pending-sibling' },
              },
              metadata: { source: 'pending' },
            },
            {
              toolResponse: {
                name: 'confirm',
                output: { ok: true },
              },
            },
          ],
          metadata: { resumed: true },
        },
      ],
      startTime: 400,
      endTime: 600,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([interruptTrace, resumeTrace])
    );

    expect(
      bundle.trajectories['trace-pend-int'].steps[1].actions[0]
    ).toMatchObject({
      output: { ok: true },
      resume: { strategy: 'respond', payload: { ok: true } },
    });
  });

  it('does not leak an in-trace resume backward onto an earlier abandoned interrupt', () => {
    const abandonedTrace = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'askUser',
      userText: 'Old request',
      startTime: 100,
      endTime: 200,
    });
    const selfContainedTrace = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a2',
          name: 'agent',
          startTime: 300,
          endTime: 500,
          output: { finishReason: 'stop' },
        }),
        makeModelSpan({
          spanId: 'm2a',
          parentSpanId: 'a2',
          startTime: 310,
          endTime: 350,
          messages: [{ role: 'user', content: [{ text: 'New request' }] }],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: { name: 'askUser', input: { q: 'in-trace?' } },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
        makeModelSpan({
          spanId: 'm2b',
          parentSpanId: 'a2',
          startTime: 360,
          endTime: 480,
          messages: [
            {
              role: 'tool',
              content: [
                {
                  toolResponse: { name: 'askUser', output: 'in-trace-ans' },
                  metadata: { interruptResponse: true },
                },
              ],
            },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Resolved.' }] },
        }),
      ],
      { traceId: 't2', startTime: 300, endTime: 500 }
    );

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([abandonedTrace, selfContainedTrace])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps).toMatchObject([
      { traceId: 't1', source: 'user' },
      { traceId: 't1', actions: [{ name: 'askUser', status: 'interrupted' }] },
      { traceId: 't2', source: 'user' },
      {
        traceId: 't2',
        actions: [
          {
            name: 'askUser',
            output: 'in-trace-ans',
            resume: { strategy: 'respond', payload: 'in-trace-ans' },
          },
        ],
      },
      { traceId: 't2', content: [{ text: 'Resolved.' }] },
    ]);
    expect(steps[1].actions[0].resume).toBeUndefined();
  });

  it('matches a name-only cross-trace resume onto the most recent unresumed interrupt', () => {
    const olderTrace = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'askUser',
      userText: 'Old request',
      startTime: 100,
      endTime: 200,
    });
    const newerTrace = makeSimpleInterruptTrace({
      traceId: 't2',
      agentSpanId: 'a2',
      modelSpanId: 'm2',
      toolName: 'askUser',
      userText: 'Latest request',
      startTime: 300,
      endTime: 400,
    });
    const resumeTrace = makeSimpleResumeTrace({
      traceId: 't3',
      agentSpanId: 'a3',
      modelSpanId: 'm3',
      agentInput: {
        resume: {
          respond: [
            { toolResponse: { name: 'askUser', output: 'latest-ans' } },
          ],
        },
      },
      messages: [
        {
          role: 'tool',
          content: [
            { toolResponse: { name: 'askUser', output: 'latest-ans' } },
          ],
          metadata: { resumed: true },
        },
      ],
      outputText: 'All done.',
      startTime: 500,
      endTime: 600,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([olderTrace, newerTrace, resumeTrace])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps).toMatchObject([
      { traceId: 't1', source: 'user' },
      { traceId: 't1', actions: [{ name: 'askUser', status: 'interrupted' }] },
      { traceId: 't2', source: 'user' },
      {
        traceId: 't2',
        actions: [
          {
            name: 'askUser',
            output: 'latest-ans',
            resume: { strategy: 'respond', payload: 'latest-ans' },
          },
        ],
      },
      { traceId: 't3', content: [{ text: 'All done.' }] },
    ]);
    expect(steps[1].actions[0].resume).toBeUndefined();
  });

  it('pairs cross-trace resume decisions onto interrupted actions inside nested subagents', () => {
    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([
        MOCK_CROSS_TRACE_SUBAGENT_INT,
        MOCK_CROSS_TRACE_SUBAGENT_RES,
      ])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 'trace-sub-int',
      trajectories: {
        'trace-sub-int': { status: 'success', finishReason: 'stop' },
        'sub-1': {
          parentTrajectoryId: 'trace-sub-int',
          steps: [
            { source: 'user' },
            {
              actions: [
                {
                  actionId: 'sub-approval-1',
                  name: 'approveSub',
                  status: 'interrupted',
                  output: { approved: true },
                  resume: { strategy: 'respond', payload: { approved: true } },
                },
              ],
            },
          ],
        },
      },
    });
    expect(bundle.trajectories['trace-sub-res']).toBeUndefined();
  });

  it('prefers exact ref match over a more recent ref-less interrupt of the same tool', () => {
    const refTrace = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'askUser',
      ref: 'ref-1',
      startTime: 100,
      endTime: 200,
    });
    const reflessTrace = makeSimpleInterruptTrace({
      traceId: 't2',
      agentSpanId: 'a2',
      modelSpanId: 'm2',
      toolName: 'askUser',
      startTime: 300,
      endTime: 400,
    });
    const resumeTrace = makeSimpleResumeTrace({
      traceId: 't3',
      agentSpanId: 'a3',
      modelSpanId: 'm3',
      agentInput: {
        resume: {
          respond: [
            {
              toolResponse: {
                name: 'askUser',
                ref: 'ref-1',
                output: 'for-ref-1',
              },
            },
          ],
        },
      },
      messages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'askUser',
                ref: 'ref-1',
                output: 'for-ref-1',
              },
            },
          ],
          metadata: { resumed: true },
        },
      ],
      startTime: 500,
      endTime: 600,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([refTrace, reflessTrace, resumeTrace])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps[1].actions[0]).toMatchObject({
      actionId: 'ref-1',
      output: 'for-ref-1',
      resume: { strategy: 'respond', payload: 'for-ref-1' },
    });
    expect(steps[3].actions[0].resume).toBeUndefined();
  });

  it('consumes only the matching in-trace resume decision without stealing a cross-trace decision for the same tool', () => {
    const earlierTrace = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'askUser',
      ref: 'cross-ref',
      startTime: 100,
      endTime: 200,
    });
    const mixedResumeTrace = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a2',
          name: 'agent',
          startTime: 300,
          endTime: 600,
          input: {
            resume: {
              respond: [
                {
                  toolResponse: {
                    name: 'askUser',
                    ref: 'cross-ref',
                    output: 'cross-ans',
                  },
                },
              ],
            },
          },
          output: { finishReason: 'stop' },
        }),
        makeModelSpan({
          spanId: 'm2a',
          parentSpanId: 'a2',
          startTime: 320,
          endTime: 400,
          messages: [
            {
              role: 'tool',
              content: [
                {
                  toolResponse: {
                    name: 'askUser',
                    ref: 'cross-ref',
                    output: 'cross-ans',
                  },
                },
              ],
              metadata: { resumed: true },
            },
          ],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'in-trace-ref',
                  name: 'askUser',
                  input: { q: 'follow-up?' },
                },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
        makeModelSpan({
          spanId: 'm2b',
          parentSpanId: 'a2',
          startTime: 450,
          endTime: 580,
          messages: [
            {
              role: 'tool',
              content: [
                {
                  toolResponse: { name: 'askUser', output: 'in-trace-ans' },
                  metadata: { interruptResponse: true },
                },
              ],
            },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Finished.' }] },
        }),
      ],
      { traceId: 't2', startTime: 300, endTime: 600 }
    );

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([earlierTrace, mixedResumeTrace])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps).toMatchObject([
      { traceId: 't1', source: 'user' },
      {
        traceId: 't1',
        actions: [
          {
            actionId: 'cross-ref',
            output: 'cross-ans',
            resume: { strategy: 'respond', payload: 'cross-ans' },
          },
        ],
      },
      {
        traceId: 't2',
        actions: [
          {
            actionId: 'in-trace-ref',
            output: 'in-trace-ans',
            resume: { strategy: 'respond', payload: 'in-trace-ans' },
          },
        ],
      },
      { traceId: 't2', content: [{ text: 'Finished.' }] },
    ]);
  });

  it('does not leak stale already-resumed refs from cumulative history onto unresumed ref-less interrupts', () => {
    const t1 = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a1',
          name: 'agent',
          startTime: 100,
          endTime: 250,
          output: { finishReason: 'stop' },
        }),
        makeModelSpan({
          spanId: 'm1a',
          parentSpanId: 'a1',
          startTime: 110,
          endTime: 160,
          messages: [{ role: 'user', content: [{ text: 'First turn' }] }],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: { ref: 'ref-1', name: 'askUser', input: {} },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
        makeModelSpan({
          spanId: 'm1b',
          parentSpanId: 'a1',
          startTime: 180,
          endTime: 240,
          messages: [
            {
              role: 'tool',
              content: [
                {
                  toolResponse: {
                    ref: 'ref-1',
                    name: 'askUser',
                    output: 'ans-1',
                  },
                  metadata: { interruptResponse: true },
                },
              ],
            },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Turn 1 done.' }] },
        }),
      ],
      { traceId: 't1', startTime: 100, endTime: 250 }
    );
    const t2 = makeSimpleInterruptTrace({
      traceId: 't2',
      agentSpanId: 'a2',
      modelSpanId: 'm2',
      toolName: 'askUser',
      userText: 'Second turn',
      startTime: 300,
      endTime: 450,
    });
    const t3 = makeSimpleResumeTrace({
      traceId: 't3',
      agentSpanId: 'a3',
      modelSpanId: 'm3',
      messages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'askUser',
                ref: 'ref-1',
                output: 'ans-1',
              },
            },
          ],
          metadata: { resumed: true },
        },
        { role: 'user', content: [{ text: 'Unrelated follow-up' }] },
      ],
      outputText: 'Moved on.',
      startTime: 500,
      endTime: 600,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([t1, t2, t3])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps[1].actions[0]).toMatchObject({
      actionId: 'ref-1',
      output: 'ans-1',
      resume: { strategy: 'respond', payload: 'ans-1' },
    });
    expect(steps[4].actions[0].resume).toBeUndefined();
  });

  it('prioritizes exact ref match when consuming in-trace resumes with identical payloads', () => {
    const t1 = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'askUser',
      ref: 'cross-ref',
      startTime: 100,
      endTime: 200,
    });
    const t2 = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a2',
          name: 'agent',
          startTime: 300,
          endTime: 600,
          input: {
            resume: {
              respond: [{ toolResponse: { name: 'askUser', output: 'same' } }],
            },
          },
          output: { finishReason: 'stop' },
        }),
        makeModelSpan({
          spanId: 'm2a',
          parentSpanId: 'a2',
          startTime: 320,
          endTime: 400,
          messages: [
            {
              role: 'tool',
              content: [{ toolResponse: { name: 'askUser', output: 'same' } }],
              metadata: { resumed: true },
            },
          ],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'in-trace-ref',
                  name: 'askUser',
                  input: {},
                },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
        makeModelSpan({
          spanId: 'm2b',
          parentSpanId: 'a2',
          startTime: 450,
          endTime: 580,
          messages: [
            {
              role: 'tool',
              content: [
                {
                  toolResponse: {
                    ref: 'in-trace-ref',
                    name: 'askUser',
                    output: 'same',
                  },
                  metadata: { interruptResponse: true },
                },
              ],
            },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Done.' }] },
        }),
      ],
      { traceId: 't2', startTime: 300, endTime: 600 }
    );

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([t1, t2])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps[1].actions[0]).toMatchObject({
      actionId: 'cross-ref',
      output: 'same',
      resume: { strategy: 'respond', payload: 'same' },
    });
    expect(steps[2].actions[0]).toMatchObject({
      actionId: 'in-trace-ref',
      output: 'same',
      resume: { strategy: 'respond', payload: 'same' },
    });
  });

  it('does not leak an in-trace restart decision or restarted tool span backward onto an abandoned interrupt', () => {
    const abandonedTrace = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'bookFlight',
      startTime: 100,
      endTime: 200,
    });
    const inTraceRestart = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a2',
          name: 'agent',
          startTime: 300,
          endTime: 600,
          output: { finishReason: 'stop' },
        }),
        makeModelSpan({
          spanId: 'm2a',
          parentSpanId: 'a2',
          startTime: 320,
          endTime: 380,
          messages: [{ role: 'user', content: [{ text: 'Book again' }] }],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: { name: 'bookFlight', input: { dest: 'SFO' } },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
        makeToolSpan({
          spanId: 'restarted-in-trace',
          parentSpanId: 'a2',
          name: 'bookFlight',
          startTime: 420,
          endTime: 460,
          resumed: { seat: '12A' },
          output: { pnr: 'IN1' },
        }),
        makeModelSpan({
          spanId: 'm2b',
          parentSpanId: 'a2',
          startTime: 480,
          endTime: 580,
          messages: [
            {
              role: 'model',
              content: [
                {
                  toolRequest: { name: 'bookFlight', input: { dest: 'SFO' } },
                  metadata: { resumed: { seat: '12A' } },
                },
              ],
            },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Booked IN1.' }] },
        }),
      ],
      { traceId: 't2', startTime: 300, endTime: 600 }
    );

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([abandonedTrace, inTraceRestart])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps[1].actions[0].resume).toBeUndefined();
    expect(steps[1].actions[0].output).toBeUndefined();
    expect(steps[3].actions[0]).toMatchObject({
      name: 'bookFlight',
      output: { pnr: 'IN1' },
      resume: { strategy: 'restart', payload: { seat: '12A' } },
    });
  });

  it('pairs distinct restarted tool spans when a trace performs both a cross-trace restart and an in-trace restart', () => {
    const t1 = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'bookFlight',
      ref: 'flt-1',
      input: { dest: 'SEA' },
      startTime: 100,
      endTime: 200,
    });
    const t2 = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a2',
          name: 'agent',
          startTime: 400,
          endTime: 650,
          input: {
            resume: {
              restart: [
                {
                  toolRequest: {
                    ref: 'flt-1',
                    name: 'bookFlight',
                    input: { dest: 'SEA' },
                  },
                  metadata: { resumed: { seat: '14C' } },
                },
              ],
            },
          },
          output: { finishReason: 'stop' },
        }),
        makeToolSpan({
          spanId: 'flt-restarted-cross',
          parentSpanId: 'a2',
          name: 'bookFlight',
          startTime: 410,
          endTime: 440,
          resumed: { seat: '14C' },
          output: { pnr: 'CROSS-PNR' },
        }),
        makeModelSpan({
          spanId: 'm2a',
          parentSpanId: 'a2',
          startTime: 450,
          endTime: 490,
          messages: [
            {
              role: 'tool',
              content: [
                {
                  toolResponse: {
                    ref: 'flt-1',
                    name: 'bookFlight',
                    output: { pnr: 'CROSS-PNR' },
                  },
                },
              ],
              metadata: { resumed: true },
            },
          ],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'flt-2',
                  name: 'bookFlight',
                  input: { dest: 'LAX' },
                },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
        makeToolSpan({
          spanId: 'flt-restarted-intrace',
          parentSpanId: 'a2',
          name: 'bookFlight',
          startTime: 510,
          endTime: 540,
          resumed: { seat: '22A' },
          output: { pnr: 'INTRACE-PNR' },
        }),
        makeModelSpan({
          spanId: 'm2b',
          parentSpanId: 'a2',
          startTime: 550,
          endTime: 630,
          messages: [
            {
              role: 'model',
              content: [
                {
                  toolRequest: {
                    ref: 'flt-2',
                    name: 'bookFlight',
                    input: { dest: 'LAX' },
                  },
                  metadata: { resumed: { seat: '22A' } },
                },
              ],
            },
          ],
          outputMessage: {
            role: 'model',
            content: [{ text: 'Booked both flights.' }],
          },
        }),
      ],
      { traceId: 't2', startTime: 400, endTime: 650 }
    );

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([t1, t2])
    );
    const steps = bundle.trajectories['t1'].steps;

    expect(steps[1].actions[0]).toMatchObject({
      actionId: 'flt-1',
      output: { pnr: 'CROSS-PNR' },
      resume: { strategy: 'restart', payload: { seat: '14C' } },
    });
    expect(steps[2].actions[0]).toMatchObject({
      actionId: 'flt-2',
      output: { pnr: 'INTRACE-PNR' },
      resume: { strategy: 'restart', payload: { seat: '22A' } },
    });
  });

  it('pairs sequential cross-trace interrupts and resumes across three traces with cumulative history', () => {
    const t1 = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'askUser',
      ref: 'r1',
      startTime: 100,
      endTime: 200,
    });
    const t2 = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a2',
          name: 'agent',
          startTime: 300,
          endTime: 450,
          input: {
            resume: {
              respond: [
                { toolResponse: { name: 'askUser', ref: 'r1', output: 'a1' } },
              ],
            },
          },
          output: { finishReason: 'interrupted' },
        }),
        makeModelSpan({
          spanId: 'm2',
          parentSpanId: 'a2',
          startTime: 320,
          endTime: 430,
          messages: [
            {
              role: 'tool',
              content: [
                { toolResponse: { name: 'askUser', ref: 'r1', output: 'a1' } },
              ],
              metadata: { resumed: true },
            },
          ],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: { ref: 'r2', name: 'askUser', input: { step: 2 } },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
      ],
      { traceId: 't2', startTime: 300, endTime: 450 }
    );
    const t3 = makeSimpleResumeTrace({
      traceId: 't3',
      agentSpanId: 'a3',
      modelSpanId: 'm3',
      agentInput: {
        resume: {
          respond: [
            { toolResponse: { name: 'askUser', ref: 'r2', output: 'a2' } },
          ],
        },
      },
      messages: [
        {
          role: 'tool',
          content: [
            { toolResponse: { name: 'askUser', ref: 'r1', output: 'a1' } },
          ],
          metadata: { resumed: true },
        },
        {
          role: 'tool',
          content: [
            { toolResponse: { name: 'askUser', ref: 'r2', output: 'a2' } },
          ],
          metadata: { resumed: true },
        },
      ],
      outputText: 'All complete.',
      startTime: 500,
      endTime: 650,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([t1, t2, t3])
    );

    expect(bundle).toMatchObject({
      rootTrajectoryId: 't1',
      trajectories: {
        t1: {
          status: 'success',
          finishReason: 'stop',
          steps: [
            { traceId: 't1', source: 'user' },
            {
              traceId: 't1',
              actions: [
                {
                  actionId: 'r1',
                  output: 'a1',
                  resume: { strategy: 'respond', payload: 'a1' },
                },
              ],
            },
            {
              traceId: 't2',
              actions: [
                {
                  actionId: 'r2',
                  output: 'a2',
                  resume: { strategy: 'respond', payload: 'a2' },
                },
              ],
            },
            { traceId: 't3', content: [{ text: 'All complete.' }] },
          ],
        },
      },
    });
    expect(bundle.trajectories['t2']).toBeUndefined();
    expect(bundle.trajectories['t3']).toBeUndefined();
  });

  it('matches a ref-less cross-trace resume onto a newer subagent interrupt before an older root interrupt', () => {
    const t1 = makeSimpleInterruptTrace({
      traceId: 't1',
      agentSpanId: 'a1',
      modelSpanId: 'm1',
      toolName: 'askUser',
      userText: 'Old root request',
      startTime: 100,
      endTime: 200,
    });
    const t2 = makeTrace(
      [
        makeAgentSpan({
          spanId: 'a2',
          name: 'coordinator',
          startTime: 300,
          endTime: 450,
          output: { finishReason: 'interrupted' },
        }),
        makeModelSpan({
          spanId: 'm2',
          parentSpanId: 'a2',
          startTime: 310,
          endTime: 330,
          messages: [{ role: 'user', content: [{ text: 'Delegate' }] }],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'del-2',
                  name: 'delegate_to_helper',
                  input: {},
                },
              },
            ],
          },
        }),
        makeToolSpan({
          spanId: 'del-tool-2',
          parentSpanId: 'a2',
          name: 'delegate_to_helper',
          startTime: 335,
          endTime: 440,
        }),
        makeAgentSpan({
          spanId: 'sub-2',
          parentSpanId: 'del-tool-2',
          name: 'helper',
          startTime: 340,
          endTime: 430,
          output: { finishReason: 'interrupted' },
        }),
        makeModelSpan({
          spanId: 'sub-m2',
          parentSpanId: 'sub-2',
          startTime: 350,
          endTime: 420,
          messages: [{ role: 'user', content: [{ text: 'Sub prompt' }] }],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: { name: 'askUser', input: { q: 'sub?' } },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
      ],
      { traceId: 't2', startTime: 300, endTime: 450 }
    );
    const t3 = makeSimpleResumeTrace({
      traceId: 't3',
      agentSpanId: 'a3',
      modelSpanId: 'm3',
      agentInput: {
        resume: {
          respond: [{ toolResponse: { name: 'askUser', output: 'sub-ans' } }],
        },
      },
      messages: [
        {
          role: 'tool',
          content: [{ toolResponse: { name: 'askUser', output: 'sub-ans' } }],
          metadata: { resumed: true },
        },
      ],
      outputText: 'Sub resolved.',
      startTime: 500,
      endTime: 600,
    });

    const bundle = TrajectoryBundleSchema.parse(
      extractTrajectoryFromTraces([t1, t2, t3])
    );

    expect(
      bundle.trajectories['t1'].steps[1].actions[0].resume
    ).toBeUndefined();
    expect(bundle.trajectories['sub-2'].steps[1].actions[0]).toMatchObject({
      name: 'askUser',
      output: 'sub-ans',
      resume: { strategy: 'respond', payload: 'sub-ans' },
    });
  });
});
