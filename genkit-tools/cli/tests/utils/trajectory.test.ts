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

import type {
  ListTracesResponse,
  TraceData,
  Trajectory,
  TrajectoryBundle,
  TrajectoryStep,
} from '@genkit-ai/tools-common';
import { describe, expect, it, vi } from 'vitest';
import {
  formatTrajectoryDetail,
  loadTracesBySessionId,
  loadTrajectoryBundle,
  type TrajectoryTraceReader,
} from '../../src/utils/trajectory.js';
import { makeAgentTrace } from '../fixtures/trace.js';

function makeTraceReader(
  overrides: Partial<TrajectoryTraceReader> = {}
): TrajectoryTraceReader {
  return {
    listTraces: vi
      .fn<TrajectoryTraceReader['listTraces']>()
      .mockResolvedValue({ traces: [] }),
    getTrace: vi
      .fn<TrajectoryTraceReader['getTrace']>()
      .mockResolvedValue(undefined as unknown as TraceData),
    ...overrides,
  };
}

function makeTrajectoryStep(
  overrides: Partial<TrajectoryStep> &
    Pick<TrajectoryStep, 'stepNumber' | 'source'>
): TrajectoryStep {
  return {
    stepId: `s${overrides.stepNumber}`,
    startTime: 1000,
    endTime: 1000,
    content: [],
    actions: [],
    ...overrides,
  };
}

function makeTrajectoryBundle(
  rootOverrides: Partial<Trajectory> = {},
  bundleOverrides: {
    sessionId?: string;
    extraTrajectories?: Record<string, Partial<Trajectory>>;
  } = {}
): TrajectoryBundle {
  const rootId = rootOverrides.trajectoryId ?? 't1';
  const trajectories: Record<string, Trajectory> = {
    [rootId]: {
      trajectoryId: rootId,
      status: 'success',
      startTime: 1000,
      endTime: 1500,
      tools: [],
      steps: [],
      ...rootOverrides,
    },
  };
  for (const [id, extra] of Object.entries(
    bundleOverrides.extraTrajectories ?? {}
  )) {
    trajectories[id] = {
      trajectoryId: id,
      status: 'success',
      startTime: 1000,
      endTime: 1100,
      tools: [],
      steps: [],
      ...extra,
    };
  }
  return {
    rootTrajectoryId: rootId,
    ...(bundleOverrides.sessionId !== undefined
      ? { sessionId: bundleOverrides.sessionId }
      : {}),
    trajectories,
  };
}

describe('loadTracesBySessionId', () => {
  it('breaks out of pagination when a continuation token repeats', async () => {
    const trace1 = makeAgentTrace({ traceId: 't1', sessionId: 'sess-loop' });
    const trace2 = makeAgentTrace({ traceId: 't2', sessionId: 'sess-loop' });
    const listTraces = vi
      .fn<TrajectoryTraceReader['listTraces']>()
      .mockResolvedValueOnce({
        traces: [trace1],
        continuationToken: 'tok-loop',
      })
      .mockResolvedValueOnce({
        traces: [trace2],
        continuationToken: 'tok-loop',
      });
    const getTrace = vi.fn<TrajectoryTraceReader['getTrace']>(
      async ({ traceId }) =>
        traceId === 't1'
          ? trace1
          : traceId === 't2'
            ? trace2
            : (undefined as unknown as TraceData)
    );

    const traces = await loadTracesBySessionId(
      makeTraceReader({ listTraces, getTrace }),
      'sess-loop'
    );

    expect(listTraces).toHaveBeenCalledTimes(2);
    expect(listTraces).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({ continuationToken: 'tok-loop' })
    );
    expect(getTrace).toHaveBeenCalledTimes(2);
    expect(traces.map((t) => t.traceId)).toEqual(['t1', 't2']);
  });

  it('bounds concurrent getTrace requests when loading large sessions', async () => {
    const allTraces = Array.from({ length: 25 }, (_, i) =>
      makeAgentTrace({ traceId: `t${i + 1}`, sessionId: 'sess-large' })
    );
    const traceById = new Map(allTraces.map((t) => [t.traceId, t]));
    const listTraces = vi
      .fn<TrajectoryTraceReader['listTraces']>()
      .mockResolvedValueOnce({ traces: allTraces });

    let inFlight = 0;
    let maxInFlight = 0;
    const getTrace = vi.fn<TrajectoryTraceReader['getTrace']>(
      async ({ traceId }) => {
        inFlight += 1;
        maxInFlight = Math.max(maxInFlight, inFlight);
        await new Promise((resolve) => setTimeout(resolve, 0));
        inFlight -= 1;
        return traceById.get(traceId) as TraceData;
      }
    );

    const traces = await loadTracesBySessionId(
      makeTraceReader({ listTraces, getTrace }),
      'sess-large'
    );

    expect(maxInFlight).toBeGreaterThan(1);
    expect(maxInFlight).toBeLessThanOrEqual(10);
    expect(traces.map((t) => t.traceId)).toEqual(
      allTraces.map((t) => t.traceId)
    );
  });

  it('stops paginating cleanly when listTraces returns a nullish page', async () => {
    const trace1 = makeAgentTrace({ traceId: 't1', sessionId: 'sess-null' });
    const listTraces = vi
      .fn<TrajectoryTraceReader['listTraces']>()
      .mockResolvedValueOnce(undefined as unknown as ListTracesResponse);

    const traces = await loadTracesBySessionId(
      makeTraceReader({ listTraces }),
      'sess-null',
      trace1
    );

    expect(listTraces).toHaveBeenCalledTimes(1);
    expect(traces).toEqual([trace1]);
  });
});

describe('loadTrajectoryBundle', () => {
  it('extracts a single trace without calling listTraces when expandSession is false', async () => {
    const trace = makeAgentTrace({
      traceId: 't1',
      sessionId: 'sess-1',
      userText: 'Hello',
      modelText: 'Hi there',
    });
    const listTraces = vi.fn<TrajectoryTraceReader['listTraces']>();
    const getTrace = vi
      .fn<TrajectoryTraceReader['getTrace']>()
      .mockResolvedValue(trace);

    const result = await loadTrajectoryBundle(
      makeTraceReader({ getTrace, listTraces }),
      { kind: 'trace', traceId: 't1', expandSession: false }
    );

    expect(getTrace).toHaveBeenCalledTimes(1);
    expect(getTrace).toHaveBeenCalledWith({ traceId: 't1' });
    expect(listTraces).not.toHaveBeenCalled();
    expect(result).toMatchObject({
      bundle: {
        rootTrajectoryId: 't1',
        sessionId: 'sess-1',
        trajectories: {
          t1: {
            steps: [
              { source: 'user', content: [{ text: 'Hello' }] },
              { source: 'agent', content: [{ text: 'Hi there' }] },
            ],
          },
        },
      },
    });
  });

  it('merges paginated session traces when expanding from a trace ID', async () => {
    const trace1 = makeAgentTrace({
      traceId: 't1',
      sessionId: 'sess-1',
      userText: 'Turn 1',
      modelText: 'Reply 1',
      startTime: 1000,
      endTime: 1200,
    });
    const trace2 = makeAgentTrace({
      traceId: 't2',
      sessionId: 'sess-1',
      userText: 'Turn 2',
      modelText: 'Reply 2',
      startTime: 2000,
      endTime: 2200,
    });
    const listTraces = vi
      .fn<TrajectoryTraceReader['listTraces']>()
      .mockResolvedValueOnce({
        traces: [trace1],
        continuationToken: 'page-2',
      })
      .mockResolvedValueOnce({
        traces: [trace2],
      });
    const getTrace = vi.fn<TrajectoryTraceReader['getTrace']>(
      async ({ traceId }) =>
        traceId === 't1'
          ? trace1
          : traceId === 't2'
            ? trace2
            : (undefined as unknown as TraceData)
    );

    const result = await loadTrajectoryBundle(
      makeTraceReader({ getTrace, listTraces }),
      { kind: 'trace', traceId: 't1', expandSession: true }
    );

    expect(listTraces).toHaveBeenCalledTimes(2);
    expect(listTraces).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({ continuationToken: 'page-2' })
    );
    expect(getTrace).toHaveBeenCalledTimes(2);
    expect(result).toMatchObject({
      bundle: {
        rootTrajectoryId: 't1',
        trajectories: {
          t1: {
            steps: [
              { source: 'user', content: [{ text: 'Turn 1' }] },
              { source: 'agent', content: [{ text: 'Reply 1' }] },
              { source: 'user', content: [{ text: 'Turn 2' }] },
              { source: 'agent', content: [{ text: 'Reply 2' }] },
            ],
          },
        },
      },
    });
  });

  it('loads and merges traces directly for a session target', async () => {
    const trace1 = makeAgentTrace({
      traceId: 't1',
      sessionId: 'sess-direct',
      userText: 'First',
      modelText: 'Ack 1',
      startTime: 1000,
      endTime: 1200,
    });
    const trace2 = makeAgentTrace({
      traceId: 't2',
      sessionId: 'sess-direct',
      userText: 'Second',
      modelText: 'Ack 2',
      startTime: 2000,
      endTime: 2200,
    });
    const listTraces = vi
      .fn<TrajectoryTraceReader['listTraces']>()
      .mockResolvedValue({
        traces: [trace1, trace2],
      });
    const getTrace = vi.fn<TrajectoryTraceReader['getTrace']>(
      async ({ traceId }) =>
        traceId === 't1'
          ? trace1
          : traceId === 't2'
            ? trace2
            : (undefined as unknown as TraceData)
    );

    const result = await loadTrajectoryBundle(
      makeTraceReader({ getTrace, listTraces }),
      { kind: 'session', sessionId: 'sess-direct' }
    );

    expect(listTraces).toHaveBeenCalledWith({
      limit: 100,
      continuationToken: undefined,
      filter: {
        eq: { sessionId: ['sess-direct'] },
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    expect(result).toMatchObject({
      bundle: {
        sessionId: 'sess-direct',
        trajectories: {
          t1: {
            steps: [
              { source: 'user', content: [{ text: 'First' }] },
              { source: 'agent', content: [{ text: 'Ack 1' }] },
              { source: 'user', content: [{ text: 'Second' }] },
              { source: 'agent', content: [{ text: 'Ack 2' }] },
            ],
          },
        },
      },
    });
  });

  it('warns and keeps loaded traces when a sibling trace fails to load', async () => {
    const trace1 = makeAgentTrace({ traceId: 't1', sessionId: 'sess-1' });
    const brokenRef = makeAgentTrace({
      traceId: 't-broken',
      sessionId: 'sess-1',
    });
    const warnings: string[] = [];
    const listTraces = vi
      .fn<TrajectoryTraceReader['listTraces']>()
      .mockResolvedValue({
        traces: [trace1, brokenRef],
      });
    const getTrace = vi.fn<TrajectoryTraceReader['getTrace']>(
      async ({ traceId }) => {
        if (traceId === 't1') return trace1;
        throw new Error('Not found');
      }
    );

    const result = await loadTrajectoryBundle(
      makeTraceReader({ getTrace, listTraces }),
      { kind: 'trace', traceId: 't1', expandSession: true },
      (msg) => warnings.push(msg)
    );

    expect(warnings).toEqual([
      "Warning: Failed to load trace 't-broken': Error: Not found",
    ]);
    expect(result).toMatchObject({ bundle: { rootTrajectoryId: 't1' } });
  });

  it('warns and uses single trace when expandSession is set on a sessionless trace', async () => {
    const trace = makeAgentTrace({ traceId: 't-nosess' });
    const warnings: string[] = [];
    const listTraces = vi.fn<TrajectoryTraceReader['listTraces']>();

    const result = await loadTrajectoryBundle(
      makeTraceReader({
        getTrace: vi
          .fn<TrajectoryTraceReader['getTrace']>()
          .mockResolvedValue(trace),
        listTraces,
      }),
      { kind: 'trace', traceId: 't-nosess', expandSession: true },
      (msg) => warnings.push(msg)
    );

    expect(listTraces).not.toHaveBeenCalled();
    expect(warnings).toEqual([
      "Warning: Trace 't-nosess' has no sessionId; using single trace.",
    ]);
    expect(result).toMatchObject({ bundle: { rootTrajectoryId: 't-nosess' } });
  });

  it('returns notFoundError when trace or session has no matching traces', async () => {
    const missingTrace = await loadTrajectoryBundle(makeTraceReader(), {
      kind: 'trace',
      traceId: 'missing-id',
      expandSession: false,
    });
    const missingSession = await loadTrajectoryBundle(makeTraceReader(), {
      kind: 'session',
      sessionId: 'missing-sess',
    });

    expect({ missingTrace, missingSession }).toEqual({
      missingTrace: { notFoundError: "Trace with ID 'missing-id' not found." },
      missingSession: {
        notFoundError: "No traces found for session 'missing-sess'.",
      },
    });
  });
});

describe('formatTrajectoryDetail', () => {
  it('formats metadata header, steps, and tool/subagent actions', () => {
    const bundle = makeTrajectoryBundle(
      {
        trajectoryId: 't1',
        agentName: 'assistant',
        usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30 },
        steps: [
          makeTrajectoryStep({
            stepNumber: 1,
            source: 'user',
            content: [{ text: 'Check weather' }],
          }),
          makeTrajectoryStep({
            stepNumber: 2,
            source: 'agent',
            model: 'googleai/gemini-flash-latest',
            startTime: 1010,
            endTime: 1490,
            content: [{ text: 'It is sunny.' }],
            actions: [
              {
                actionId: 'a1',
                name: 'getWeather',
                type: 'tool',
                status: 'success',
                input: { city: 'NYC' },
                output: { temp: 72 },
              },
            ],
          }),
        ],
      },
      {
        sessionId: 'sess-1',
        extraTrajectories: {
          'sub-1': { parentTrajectoryId: 't1' },
        },
      }
    );

    expect(formatTrajectoryDetail(bundle)).toBe(
      [
        'Trajectory ID: t1',
        'Session:       sess-1',
        'Agent:         assistant',
        'Status:        success',
        'Duration:      500ms',
        'Tokens:        10 in / 20 out / 30 total',
        'Steps:         2 (1 subagent)',
        '',
        'Steps:',
        '',
        '1. [user]',
        '   Check weather',
        '',
        '2. [agent] (googleai/gemini-flash-latest, 480ms)',
        '   It is sunny.',
        '   [Tool Call] getWeather({"city":"NYC"})',
        '   [Tool Result] {"temp":72}',
      ].join('\n')
    );
  });

  it('falls back cleanly when root trajectory is missing from bundle', () => {
    const bundle: TrajectoryBundle = {
      rootTrajectoryId: 'missing-root',
      trajectories: {},
    };

    expect(formatTrajectoryDetail(bundle)).toBe(
      'Trajectory ID: missing-root\n\nNo root trajectory data found.'
    );
  });

  it('renders root error, system instructions, and empty-steps message', () => {
    const bundle = makeTrajectoryBundle({
      trajectoryId: 't-err',
      status: 'error',
      error: { message: 'Agent initialization failed' },
      systemInstructions: 'Be concise.\nAlways verify.',
      startTime: 0,
      endTime: 0,
    });

    expect(formatTrajectoryDetail(bundle)).toBe(
      [
        'Trajectory ID: t-err',
        'Status:        error',
        'Error:         Agent initialization failed',
        'Steps:         0',
        '',
        'System Instructions:',
        '  Be concise. Always verify.',
        '',
        'No steps recorded in trajectory.',
      ].join('\n')
    );
  });

  it('formats non-text parts, multipart tool content, action error precedence, step error, and omitted markers', () => {
    const longText = 'word '.repeat(45).trim();
    const longResourceUri = `file:///tmp/${'dir/'.repeat(55)}notes.md\nignored`;
    const longSvgDataUrl = `data:image/svg+xml,${'<rect/>'.repeat(35)}`;
    const longToolInput = { svg: '<rect/> '.repeat(250).trim() };
    let omittedCount = 0;
    let omittedBase64Count = 0;
    const bundle = makeTrajectoryBundle({
      trajectoryId: 't-parts',
      status: 'error',
      startTime: 1000,
      endTime: 1100,
      steps: [
        makeTrajectoryStep({
          stepNumber: 1,
          source: 'agent',
          startTime: 1000,
          endTime: 1100,
          content: [
            {
              reasoning: 'Thinking through steps',
              metadata: { thoughtSignature: 'A'.repeat(120) },
            },
            {
              media: {
                url: 'https://example.com/a.png',
                contentType: 'image/png',
              },
            },
            {
              media: {
                url: longSvgDataUrl,
                contentType: 'image/svg+xml',
              },
            },
            { resource: { uri: 'file:///tmp/notes.md' } },
            { resource: { uri: longResourceUri } },
            { text: longText },
          ],
          actions: [
            {
              actionId: 'a-err',
              name: 'failingTool',
              type: 'tool',
              status: 'error',
              input: longToolInput,
              output: { partial: true },
              error: { message: 'Tool timed out' },
            },
            {
              actionId: 'a-content',
              name: 'mcpTool',
              type: 'tool',
              status: 'success',
              content: [
                { text: 'Captured' },
                {
                  media: {
                    url: 'https://example.com/b.png',
                    contentType: 'image/png',
                  },
                },
              ],
            },
            {
              actionId: 'a-sub',
              name: 'delegate',
              type: 'subagent',
              status: 'interrupted',
              subtrajectoryId: 'sub-1',
            },
          ],
          error: { message: 'Step failed' },
        }),
      ],
    });

    const formatted = formatTrajectoryDetail(bundle, {
      onOmitted: () => {
        omittedCount += 1;
      },
      onOmittedBase64: () => {
        omittedBase64Count += 1;
      },
    });

    const singleLineResource = longResourceUri.replace(/\s+/g, ' ').trim();
    const rawToolInput = JSON.stringify(longToolInput);

    expect(omittedCount).toBe(4);
    expect(omittedBase64Count).toBe(0);
    expect(formatted).toBe(
      [
        'Trajectory ID: t-parts',
        'Status:        error',
        'Duration:      100ms',
        'Steps:         1',
        '',
        'Steps:',
        '',
        '1. [agent] (100ms)',
        '   [Reasoning] Thinking through steps',
        '   [Media: image/png https://example.com/a.png]',
        `   [Media: image/svg+xml ${longSvgDataUrl.slice(0, 197)}... <omitted: 67 B>]`,
        '   [Resource: file:///tmp/notes.md]',
        `   [Resource: ${singleLineResource.slice(0, 197)}... <omitted: 51 B>]`,
        `   ${longText.slice(0, 197)}... <omitted: 27 B>`,
        `   [Tool Call] failingTool(${rawToolInput.slice(0, 197)}...) <omitted: 1.8 KB>`,
        '   [Tool Error] Tool timed out',
        '   [Tool Call] mcpTool()',
        '   [Tool Result] Captured [Media: image/png https://example.com/b.png]',
        '   [Tool Call] delegate() [interrupted] [subagent: sub-1]',
        '   [Error] Step failed',
      ].join('\n')
    );
  });

  it('disables text and tool truncation and aligns multiline content and root errors when full is true', () => {
    const longText = `Line one\n${'word '.repeat(50).trim()}`;
    const longInput = { payload: 'chunk '.repeat(45).trim() };
    let omittedCount = 0;
    const bundle = makeTrajectoryBundle({
      trajectoryId: 't-full',
      status: 'error',
      error: { message: 'Init failed\n  at step 1' },
      systemInstructions: 'Rule 1.\nRule 2.',
      startTime: 1000,
      endTime: 1100,
      steps: [
        makeTrajectoryStep({
          stepNumber: 10,
          source: 'agent',
          startTime: 1000,
          endTime: 1100,
          content: [{ text: longText }],
          actions: [
            {
              actionId: 'a1',
              name: 'writeArtifact',
              type: 'tool',
              status: 'success',
              input: longInput,
              output: 'ok',
            },
          ],
        }),
      ],
    });

    const formatted = formatTrajectoryDetail(bundle, {
      full: true,
      onOmitted: () => {
        omittedCount += 1;
      },
    });

    expect(omittedCount).toBe(0);
    expect(formatted).toBe(
      [
        'Trajectory ID: t-full',
        'Status:        error',
        'Error:         Init failed',
        '                 at step 1',
        'Duration:      100ms',
        'Steps:         1',
        '',
        'System Instructions:',
        '  Rule 1.',
        '  Rule 2.',
        '',
        'Steps:',
        '',
        '10. [agent] (100ms)',
        '    Line one',
        `    ${'word '.repeat(50).trim()}`,
        `    [Tool Call] writeArtifact(${JSON.stringify(longInput)})`,
        '    [Tool Result] ok',
      ].join('\n')
    );
  });

  it('omits empty or whitespace-only reasoning carrier parts', () => {
    const bundle = makeTrajectoryBundle({
      trajectoryId: 't-empty-reasoning',
      startTime: 1000,
      endTime: 1100,
      steps: [
        makeTrajectoryStep({
          stepNumber: 1,
          source: 'agent',
          startTime: 1000,
          endTime: 1100,
          content: [
            { reasoning: '', metadata: { thoughtSignature: 'sig-1' } },
            { reasoning: '   \n\t  ' },
            { text: 'Final answer.' },
          ],
          actions: [
            {
              actionId: 'a1',
              name: 'mcpTool',
              type: 'tool',
              status: 'success',
              content: [{ reasoning: '' }, { text: 'Result' }],
            },
            {
              actionId: 'a2',
              name: 'stalledTool',
              type: 'tool',
              status: 'interrupted',
              content: [{ reasoning: '   ' }],
            },
          ],
        }),
      ],
    });

    expect(formatTrajectoryDetail(bundle)).toBe(
      [
        'Trajectory ID: t-empty-reasoning',
        'Status:        success',
        'Duration:      100ms',
        'Steps:         1',
        '',
        'Steps:',
        '',
        '1. [agent] (100ms)',
        '   Final answer.',
        '   [Tool Call] mcpTool()',
        '   [Tool Result] Result',
        '   [Tool Call] stalledTool() [interrupted]',
      ].join('\n')
    );
  });
});
