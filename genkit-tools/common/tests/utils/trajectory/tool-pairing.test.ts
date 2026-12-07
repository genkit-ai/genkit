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
import type { TrajectorySpans } from '../../../src/utils/trajectory/span-parser.js';
import {
  collectToolResponses,
  pairStepToolActions,
} from '../../../src/utils/trajectory/tool-pairing.js';
import {
  makeModelSpan,
  makeToolSpan,
  makeTurnSpan,
} from '../../fixtures/trajectory.js';

function makeTrajectorySpans(
  toolSpans: NestedSpanData[],
  parentMap = new Map<string, NestedSpanData>(),
  subagentByToolSpanId = new Map<string, string>()
): TrajectorySpans {
  return {
    parentMap,
    modelSpans: [],
    toolSpans,
    scopeSpans: toolSpans,
    subagentByToolSpanId,
  };
}

describe('trajectory tool-pairing helpers', () => {
  it('deduplicates multi-turn toolResponse parts across input.messages and single input.message', () => {
    const respPart = {
      toolResponse: { ref: 'c1', name: 'getWeather', output: { tempF: 62 } },
    };
    const singleMsgResp = {
      toolResponse: { ref: 'c2', name: 'getTime', output: '10:00' },
    };
    const entries = collectToolResponses([
      { messages: [{ role: 'tool', content: [respPart] }] },
      { messages: [{ role: 'tool', content: [respPart] }] },
      { message: { role: 'tool', content: [singleMsgResp] } },
    ]);

    expect(entries.map((e) => e.part)).toEqual([respPart, singleMsgResp]);
  });

  it('pairs parallel tool spans in chronological order by short tool name', () => {
    const modelSpan = makeModelSpan({
      spanId: 'm1',
      startTime: 110,
      endTime: 200,
    }) as NestedSpanData;
    const toolSpans = [
      makeToolSpan({
        spanId: 'read-a',
        name: 'readFile',
        startTime: 205,
        output: 'A',
      }),
      makeToolSpan({
        spanId: 'read-b',
        name: 'readFile',
        startTime: 210,
        output: 'B',
      }),
      makeToolSpan({
        spanId: 'search-1',
        name: 'search',
        startTime: 215,
        output: ['s1'],
      }),
      makeToolSpan({
        spanId: 'search-2',
        name: 'search',
        startTime: 220,
        output: ['s2'],
      }),
    ] as NestedSpanData[];

    const actions = pairStepToolActions(
      [
        { toolRequest: { ref: 'ref-a', name: 'readFile', input: { p: 'a' } } },
        { toolRequest: { ref: 'ref-b', name: 'readFile', input: { p: 'b' } } },
        { toolRequest: { name: 'search', input: { q: 1 } } },
        { toolRequest: { name: 'search', input: { q: 2 } } },
      ],
      modelSpan,
      undefined,
      0,
      'stop',
      {
        trajectorySpans: makeTrajectorySpans(toolSpans),
        claimedToolSpanIds: new Set(),
        resumeDecisions: [],
        toolResponses: [],
      }
    );

    expect(actions.map((a) => [a.actionId, a.spanId, a.output])).toEqual([
      ['ref-a', 'read-a', 'A'],
      ['ref-b', 'read-b', 'B'],
      ['m1-action-3', 'search-1', ['s1']],
      ['m1-action-4', 'search-2', ['s2']],
    ]);
  });

  it('unwraps MultipartToolResponse .output on tool.v2 spans to match toolResponse.output', () => {
    const modelSpan = makeModelSpan({
      spanId: 'm1',
      startTime: 100,
      endTime: 150,
    }) as NestedSpanData;
    const v2Tool = makeToolSpan({
      spanId: 'mcp-v2',
      name: '/tool.v2/mcp/screenshot',
      startTime: 155,
      endTime: 190,
      output: {
        output: { width: 800, height: 600 },
        content: [{ media: { url: 'data:image/png;base64,AAA' } }],
      },
    }) as NestedSpanData;

    const actions = pairStepToolActions(
      [{ toolRequest: { ref: 'v2-1', name: 'mcp/screenshot', input: {} } }],
      modelSpan,
      undefined,
      0,
      'stop',
      {
        trajectorySpans: makeTrajectorySpans([v2Tool]),
        claimedToolSpanIds: new Set(),
        resumeDecisions: [],
        toolResponses: [],
      }
    );

    expect(actions[0]).toMatchObject({
      actionId: 'v2-1',
      spanId: 'mcp-v2',
      status: 'success',
      output: { width: 800, height: 600 },
      content: [{ media: { url: 'data:image/png;base64,AAA' } }],
    });
  });

  it('falls back to turnIndex matching on skewed clocks and lookahead toolResponse output', () => {
    const turn1 = makeTurnSpan({ spanId: 'turn-1', turn: 1 }) as NestedSpanData;
    const modelSpan = makeModelSpan({
      spanId: 'm1',
      parentSpanId: 'turn-1',
      startTime: 120,
      endTime: 160,
    }) as NestedSpanData;
    const skewedTool = makeToolSpan({
      spanId: 'tool-skewed',
      parentSpanId: 'turn-1',
      name: 'lookupCache',
      startTime: 115,
      endTime: 175,
    }) as NestedSpanData;
    const parentMap = new Map<string, NestedSpanData>([
      ['m1', turn1],
      ['tool-skewed', turn1],
    ]);

    const actions = pairStepToolActions(
      [{ toolRequest: { name: 'lookupCache', input: { key: 'k1' } } }],
      modelSpan,
      undefined,
      0,
      'stop',
      {
        trajectorySpans: makeTrajectorySpans([skewedTool], parentMap),
        claimedToolSpanIds: new Set(),
        resumeDecisions: [],
        toolResponses: [
          {
            part: {
              toolResponse: { name: 'lookupCache', output: { hit: true } },
            },
          },
        ],
      }
    );

    expect(actions[0]).toMatchObject({
      spanId: 'tool-skewed',
      status: 'success',
      output: { hit: true },
      startTime: 115,
      endTime: 175,
    });
  });

  it('classifies failed tool spans as error and unfinished or unexecuted spans as in-progress', () => {
    const modelSpan = makeModelSpan({
      spanId: 'm1',
      startTime: 100,
    }) as NestedSpanData;
    const failedTool = makeToolSpan({
      spanId: 'failed',
      name: 'deploy',
      status: { code: 2, message: 'Permission denied' },
    }) as NestedSpanData;
    const inProgressTool = makeToolSpan({
      spanId: 'in-progress',
      name: 'healthCheck',
      endTime: 0,
    }) as NestedSpanData;

    const actions = pairStepToolActions(
      [
        { toolRequest: { ref: 'dep-1', name: 'deploy' } },
        { toolRequest: { ref: 'chk-1', name: 'healthCheck' } },
        { toolRequest: { ref: 'unexec-1', name: 'unexecutedTool' } },
      ],
      modelSpan,
      undefined,
      0,
      'stop',
      {
        trajectorySpans: makeTrajectorySpans([failedTool, inProgressTool]),
        claimedToolSpanIds: new Set(),
        resumeDecisions: [],
        toolResponses: [],
      }
    );

    expect(actions[0]).toMatchObject({
      actionId: 'dep-1',
      status: 'error',
      error: { message: 'Permission denied' },
    });
    expect(actions[1]).toMatchObject({
      actionId: 'chk-1',
      status: 'in-progress',
    });
    expect(actions[2]).toMatchObject({
      actionId: 'unexec-1',
      status: 'in-progress',
    });
  });

  it.each([
    {
      name: 'delegate_to_<agent> request matching plain <agent> subagent span',
      reqName: 'delegate_to_researcher',
      spanName: 'researcher',
      isSubagent: true,
      expectedSpanId: 'span-1',
      expectedType: 'subagent',
    },
    {
      name: 'plain <agent> request does not match non-subagent delegate_to_<agent> tool',
      reqName: 'foo',
      spanName: 'delegate_to_foo',
      isSubagent: false,
      expectedSpanId: undefined,
      expectedType: 'tool',
    },
  ])(
    'handles subagent name matching ($name)',
    ({ reqName, spanName, isSubagent, expectedSpanId, expectedType }) => {
      const modelSpan = makeModelSpan({
        spanId: 'm1',
        startTime: 100,
        endTime: 120,
      }) as NestedSpanData;
      const toolSpan = makeToolSpan({
        spanId: 'span-1',
        name: spanName,
        startTime: 130,
        endTime: 180,
      }) as NestedSpanData;
      const subagentMap = isSubagent
        ? new Map([['span-1', 'sub-traj-1']])
        : new Map<string, string>();

      const actions = pairStepToolActions(
        [{ toolRequest: { ref: 'r1', name: reqName } }],
        modelSpan,
        undefined,
        0,
        'stop',
        {
          trajectorySpans: makeTrajectorySpans(
            [toolSpan],
            new Map(),
            subagentMap
          ),
          claimedToolSpanIds: new Set(),
          toolResponses: [],
          resumeDecisions: [],
        }
      );

      expect(actions[0]).toMatchObject({
        actionId: 'r1',
        type: expectedType,
        ...(expectedSpanId ? { spanId: expectedSpanId } : {}),
      });
      if (!expectedSpanId) {
        expect(actions[0].spanId).toBeUndefined();
      }
    }
  );

  it('prefers exact short-name matches before normalized subagent matches', () => {
    const modelSpan = makeModelSpan({
      spanId: 'm1',
      startTime: 100,
      endTime: 120,
    }) as NestedSpanData;
    const delegateSpan = makeToolSpan({
      spanId: 'span-delegate',
      name: 'delegate_to_researcher',
      startTime: 125,
      endTime: 180,
    }) as NestedSpanData;
    const exactSpan = makeToolSpan({
      spanId: 'span-exact',
      name: 'researcher',
      startTime: 130,
      endTime: 160,
    }) as NestedSpanData;

    const actions = pairStepToolActions(
      [
        { toolRequest: { ref: 'r-exact', name: 'researcher' } },
        { toolRequest: { ref: 'r-del', name: 'delegate_to_researcher' } },
      ],
      modelSpan,
      undefined,
      0,
      'stop',
      {
        trajectorySpans: makeTrajectorySpans(
          [delegateSpan, exactSpan],
          new Map(),
          new Map([['span-delegate', 'sub-researcher']])
        ),
        claimedToolSpanIds: new Set(),
        toolResponses: [],
        resumeDecisions: [],
      }
    );

    expect(actions).toMatchObject([
      { actionId: 'r-exact', spanId: 'span-exact', type: 'tool' },
      {
        actionId: 'r-del',
        spanId: 'span-delegate',
        type: 'subagent',
        subtrajectoryId: 'sub-researcher',
      },
    ]);
  });

  it('propagates type: subagent and subtrajectoryId for failed and in-progress subagent spans', () => {
    const modelSpan = makeModelSpan({
      spanId: 'm1',
      startTime: 100,
      endTime: 120,
    }) as NestedSpanData;
    const failedSub = makeToolSpan({
      spanId: 'sub-fail',
      name: 'delegate_to_alpha',
      startTime: 125,
      endTime: 150,
      status: { code: 2, message: 'Subagent crashed' },
    }) as NestedSpanData;
    const runningSub = makeToolSpan({
      spanId: 'sub-run',
      name: 'delegate_to_beta',
      startTime: 130,
      endTime: 0,
    }) as NestedSpanData;

    const actions = pairStepToolActions(
      [
        { toolRequest: { ref: 'c-fail', name: 'delegate_to_alpha' } },
        { toolRequest: { ref: 'c-run', name: 'delegate_to_beta' } },
      ],
      modelSpan,
      undefined,
      0,
      'stop',
      {
        trajectorySpans: makeTrajectorySpans(
          [failedSub, runningSub],
          new Map(),
          new Map([
            ['sub-fail', 'traj-alpha'],
            ['sub-run', 'traj-beta'],
          ])
        ),
        claimedToolSpanIds: new Set(),
        toolResponses: [],
        resumeDecisions: [],
      }
    );

    expect(actions).toMatchObject([
      {
        actionId: 'c-fail',
        spanId: 'sub-fail',
        type: 'subagent',
        subtrajectoryId: 'traj-alpha',
        status: 'error',
        error: { message: 'Subagent crashed' },
      },
      {
        actionId: 'c-run',
        spanId: 'sub-run',
        type: 'subagent',
        subtrajectoryId: 'traj-beta',
        status: 'in-progress',
      },
    ]);
  });

  it('keeps resumed lookahead responses from suppressing inferred interrupts, preserves pending siblings, and merges restarted tool.v2 content', () => {
    const modelSpan = makeModelSpan({
      spanId: 'm1',
      startTime: 100,
      endTime: 120,
    }) as NestedSpanData;
    const restartedV2Span = makeToolSpan({
      spanId: 'restarted-v2',
      name: '/tool.v2/mcp/bookFlight',
      startTime: 200,
      endTime: 250,
      resumed: { seat: '12A' },
      output: {
        output: { pnr: 'XYZ' },
        content: [{ text: 'Boarding pass' }],
      },
    }) as NestedSpanData;

    const toolResponses = collectToolResponses([
      {
        messages: [
          {
            role: 'tool',
            metadata: { resumed: true },
            content: [
              {
                toolResponse: {
                  ref: 'sib-1',
                  name: 'checkBalance',
                  output: { ok: true },
                },
                metadata: { source: 'pending' },
              },
              {
                toolResponse: {
                  ref: 'int-1',
                  name: 'confirmPay',
                  output: { approved: true },
                },
                metadata: { interruptResponse: true },
              },
            ],
          },
        ],
      },
    ]);

    const actions = pairStepToolActions(
      [
        { toolRequest: { ref: 'sib-1', name: 'checkBalance' } },
        { toolRequest: { ref: 'int-1', name: 'confirmPay' } },
        { toolRequest: { ref: 'flt-1', name: 'bookFlight' } },
      ],
      modelSpan,
      undefined,
      0,
      'interrupted',
      {
        trajectorySpans: makeTrajectorySpans([restartedV2Span]),
        claimedToolSpanIds: new Set(),
        toolResponses,
        resumeDecisions: [
          {
            name: 'confirmPay',
            ref: 'int-1',
            strategy: 'respond',
            payload: { approved: true },
            output: { approved: true },
          },
          {
            name: 'bookFlight',
            ref: 'flt-1',
            strategy: 'restart',
            payload: { seat: '12A' },
          },
        ],
      }
    );

    expect(actions).toMatchObject([
      {
        actionId: 'sib-1',
        status: 'success',
        output: { ok: true },
      },
      {
        actionId: 'int-1',
        status: 'interrupted',
        interrupt: true,
        output: { approved: true },
        resume: { strategy: 'respond', payload: { approved: true } },
      },
      {
        actionId: 'flt-1',
        status: 'interrupted',
        interrupt: true,
        output: { pnr: 'XYZ' },
        content: [{ text: 'Boarding pass' }],
        resume: { strategy: 'restart', payload: { seat: '12A' } },
      },
    ]);
  });
});
