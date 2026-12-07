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
  type TraceData,
} from '../../../src/types/index.js';
import { extractTrajectoryFromTrace } from '../../../src/utils/index.js';
import {
  MOCK_AGENT_TOOL_TRACE,
  MOCK_AGENT_TOOL_TRAJECTORY,
  MOCK_HITL_INTERRUPT_TRACE,
  MOCK_SPAN_AGENT,
  MOCK_SUBAGENT_TRACE,
  makeAgentSpan,
  makeModelSpan,
  makeSpan,
  makeToolSpan,
  makeTrace,
  makeTurnSpan,
} from '../../fixtures/trajectory.js';

describe('extractTrajectoryFromTrace', () => {
  it('projects single-turn agent trace into schema-valid steps, actions, and usage', () => {
    const bundle = extractTrajectoryFromTrace(MOCK_AGENT_TOOL_TRACE);

    expect(TrajectoryBundleSchema.parse(bundle)).toEqual(
      MOCK_AGENT_TOOL_TRAJECTORY
    );
  });

  it('prunes trajectory:exclude and prompt subtrees', () => {
    const trace: TraceData = {
      ...MOCK_AGENT_TOOL_TRACE,
      spans: {
        ...MOCK_AGENT_TOOL_TRACE.spans,
        guardrail: makeSpan({
          spanId: 'guardrail',
          parentSpanId: 'root-agent',
          startTime: 102,
          attributes: { 'genkit:metadata:trajectory:exclude': 'true' },
        }),
        guardrailModel: makeModelSpan({
          spanId: 'guardrail-model',
          parentSpanId: 'guardrail',
          startTime: 103,
          outputMessage: { role: 'model', content: [{ text: 'SAFE' }] },
        }),
        promptRender: makeSpan({
          spanId: 'prompt-render',
          parentSpanId: 'root-agent',
          startTime: 104,
          attributes: { 'genkit:metadata:subtype': 'promptTemplate' },
        }),
        promptRenderModel: makeModelSpan({
          spanId: 'prompt-render-model',
          parentSpanId: 'prompt-render',
          startTime: 104,
          outputMessage: { role: 'model', content: [{ text: 'PROMPT' }] },
        }),
      },
    };

    const root = extractTrajectoryFromTrace(trace).trajectories['trace-1'];
    expect(root).toEqual(MOCK_AGENT_TOOL_TRAJECTORY.trajectories['trace-1']);
  });

  it('pairs parallel tool calls chronologically and leaves missing spans in-progress', () => {
    const trace: TraceData = {
      ...MOCK_AGENT_TOOL_TRACE,
      spans: {
        'root-agent': MOCK_SPAN_AGENT,
        'turn-1': MOCK_AGENT_TOOL_TRACE.spans['turn-1'],
        'model-1': makeModelSpan({
          spanId: 'model-1',
          parentSpanId: 'turn-1',
          startTime: 110,
          endTime: 200,
          messages: [
            { role: 'user', content: [{ text: 'Compare Seattle and NYC' }] },
          ],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'ref-nyc',
                  name: 'getWeather',
                  input: { city: 'NYC' },
                },
              },
              {
                toolRequest: {
                  ref: 'ref-sea',
                  name: 'getWeather',
                  input: { city: 'Seattle' },
                },
              },
              {
                toolRequest: {
                  ref: 'ref-missing',
                  name: 'getWeather',
                  input: { city: 'Boston' },
                },
              },
            ],
          },
          finishReason: 'stop',
        }),
        'tool-nyc': makeToolSpan({
          spanId: 'tool-nyc',
          parentSpanId: 'turn-1',
          name: 'getWeather',
          startTime: 205,
          endTime: 280,
          output: { tempF: 75 },
        }),
        'tool-sea': makeToolSpan({
          spanId: 'tool-sea',
          parentSpanId: 'turn-1',
          name: 'getWeather',
          startTime: 210,
          endTime: 260,
          output: { tempF: 62 },
        }),
      },
    };

    const traj = extractTrajectoryFromTrace(trace).trajectories['trace-1'];
    expect(traj).toMatchObject({
      status: 'in-progress',
      steps: [
        {},
        {
          actions: [
            {
              actionId: 'ref-nyc',
              spanId: 'tool-nyc',
              status: 'success',
              output: { tempF: 75 },
            },
            {
              actionId: 'ref-sea',
              spanId: 'tool-sea',
              status: 'success',
              output: { tempF: 62 },
            },
            {
              actionId: 'ref-missing',
              status: 'in-progress',
            },
          ],
        },
      ],
    });
    expect(traj.steps[1].actions[2].spanId).toBeUndefined();
  });

  it('skips _genkit_history messages from prompt step extraction', () => {
    const trace = makeTrace(
      [
        MOCK_SPAN_AGENT,
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: 'root-agent',
          startTime: 110,
          endTime: 200,
          messages: [
            {
              role: 'user',
              content: [{ text: 'Old turn' }],
              metadata: { _genkit_history: true },
            },
            { role: 'user', content: [{ text: 'New turn' }] },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Done' }] },
          finishReason: 'stop',
        }),
      ],
      { traceId: 'trace-history' }
    );

    const steps =
      extractTrajectoryFromTrace(trace).trajectories['trace-history'].steps;
    expect(steps.filter((s) => s.source === 'user')).toMatchObject([
      { source: 'user', content: [{ text: 'New turn' }] },
    ]);
  });

  it('surfaces failed tool and model errors on steps and trajectory', () => {
    const trace = makeTrace(
      [
        MOCK_SPAN_AGENT,
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: 'root-agent',
          startTime: 110,
          endTime: 200,
          messages: [{ role: 'user', content: [{ text: 'Deploy build' }] }],
          outputMessage: {
            role: 'model',
            content: [
              { toolRequest: { ref: 'dep-1', name: 'deploy', input: {} } },
            ],
          },
          finishReason: 'stop',
        }),
        makeToolSpan({
          spanId: 'failed-tool',
          parentSpanId: 'root-agent',
          name: 'deploy',
          status: { code: 2, message: 'Permission denied' },
        }),
        makeModelSpan({
          spanId: 'failed-model',
          parentSpanId: 'root-agent',
          startTime: 330,
          endTime: 350,
          messages: [],
          status: { code: 2, message: 'Quota exceeded' },
        }),
      ],
      { traceId: 'trace-err' }
    );

    const trajErr = extractTrajectoryFromTrace(trace).trajectories['trace-err'];
    expect(trajErr).toMatchObject({
      status: 'error',
      finishReason: 'failed',
      error: { message: 'Quota exceeded' },
      steps: [
        { source: 'user' },
        {
          actions: [
            {
              actionId: 'dep-1',
              status: 'error',
              error: { message: 'Permission denied' },
            },
          ],
        },
        {
          finishReason: 'failed',
          error: { message: 'Quota exceeded' },
        },
      ],
    });
  });

  it.each([
    {
      name: 'undefined trace',
      trace: undefined as unknown as TraceData,
      expectedRootId: 'root',
    },
    {
      name: 'empty spans',
      trace: { traceId: '', spans: {} },
      expectedRootId: 'root',
    },
    {
      name: 'all-pruned root span',
      trace: makeTrace(
        [
          makeSpan({
            spanId: 'excluded-root',
            attributes: {
              'genkit:metadata:trajectory:exclude': 'true',
              'session.id': 'sess-pruned',
            },
          }),
        ],
        { traceId: 'trace-pruned' }
      ),
      expectedRootId: 'trace-pruned',
      expectedSessionId: 'sess-pruned',
    },
  ])(
    'handles degenerate trace: $name',
    ({ trace, expectedRootId, expectedSessionId }) => {
      const bundle = TrajectoryBundleSchema.parse(
        extractTrajectoryFromTrace(trace)
      );
      expect(bundle).toMatchObject({
        rootTrajectoryId: expectedRootId,
        ...(expectedSessionId ? { sessionId: expectedSessionId } : {}),
        trajectories: {
          [expectedRootId]: { steps: [] },
        },
      });
    }
  );

  it('extracts user and system steps when no model spans exist', () => {
    const trace = makeTrace(
      [
        makeAgentSpan({
          spanId: 'root-agent',
          input: {
            message: {
              role: 'user',
              content: [{ text: 'Hello before model' }],
            },
          },
        }),
        makeTurnSpan({
          turn: 1,
          input: {
            messages: [
              { role: 'system', content: [{ text: 'System notice' }] },
            ],
          },
        }),
      ],
      { traceId: 'trace-fallback' }
    );

    expect(
      extractTrajectoryFromTrace(trace).trajectories['trace-fallback'].steps
    ).toMatchObject([
      { source: 'user', content: [{ text: 'Hello before model' }] },
      { source: 'system', content: [{ text: 'System notice' }] },
    ]);
  });

  it('projects standalone model traces with undefined agentName and per-span stepIds', () => {
    const trace = makeTrace(
      [
        makeModelSpan({
          spanId: 'm-root',
          parentSpanId: undefined,
          model: 'googleai/gemini-2.5-flash',
          startTime: 100,
          endTime: 200,
          messages: [
            { role: 'system', content: [{ text: 'Be concise.' }] },
            { role: 'user', content: 'Write an essay' },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Essay...' }] },
          finishReason: 'stop',
        }),
      ],
      { traceId: 'trace-standalone' }
    );

    const traj =
      extractTrajectoryFromTrace(trace).trajectories['trace-standalone'];
    expect(traj).toMatchObject({
      systemInstructions: 'Be concise.',
      steps: [
        {
          stepId: 'm-root-1',
          source: 'user',
          content: [{ text: 'Write an essay' }],
        },
        { stepId: 'm-root-2', source: 'agent', finishReason: 'stop' },
      ],
    });
    expect(traj.agentName).toBeUndefined();
  });

  it('aggregates standard and custom.thoughtsTokens usage across steps', () => {
    const trace = makeTrace(
      [
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: undefined,
          startTime: 100,
          endTime: 200,
          messages: [{ role: 'user', content: [{ text: 'Step 1' }] }],
          candidates: [
            {
              message: { role: 'model', content: [{ text: 'Part 1' }] },
              finishReason: 'stop',
              usage: {
                inputTokens: 10,
                outputTokens: 50,
                custom: { thoughtsTokens: 7 },
              },
            },
          ],
        }),
        makeModelSpan({
          spanId: 'm2',
          parentSpanId: 'm1',
          startTime: 210,
          endTime: 250,
          messages: [],
          outputMessage: { role: 'model', content: [{ text: 'Part 2' }] },
          finishReason: 'stop',
          usage: { inputTokens: 5, custom: { thoughtsTokens: 3 } },
        }),
      ],
      { traceId: 'trace-usage' }
    );

    expect(
      extractTrajectoryFromTrace(trace).trajectories['trace-usage'].usage
    ).toEqual({
      inputTokens: 15,
      outputTokens: 50,
      custom: { thoughtsTokens: 10 },
    });
  });

  it.each([
    {
      name: 'length',
      spanOverrides: { finishReason: 'length' },
      expectedTrajStatus: 'success',
      expectedFinishReason: 'length',
    },
    {
      name: 'aborted',
      spanOverrides: { finishReason: 'aborted' },
      expectedTrajStatus: 'error',
      expectedFinishReason: 'aborted',
    },
    {
      name: 'interrupted',
      spanOverrides: { finishReason: 'interrupted' },
      expectedTrajStatus: 'interrupted',
      expectedFinishReason: 'interrupted',
    },
    {
      name: 'structured outputError',
      spanOverrides: {
        outputError: {
          message: 'Quota exceeded',
          details: { stack: 'Error: Quota exceeded\n    at callModel' },
        },
      },
      expectedTrajStatus: 'error',
      expectedFinishReason: 'failed',
      expectedError: {
        message: 'Quota exceeded',
        details: { stack: 'Error: Quota exceeded\n    at callModel' },
      },
    },
  ])(
    'maps model step and trajectory outcome for $name',
    ({
      spanOverrides,
      expectedTrajStatus,
      expectedFinishReason,
      expectedError,
    }) => {
      const trace = makeTrace(
        [
          makeModelSpan({
            spanId: 'm1',
            parentSpanId: undefined,
            messages: [{ role: 'user', content: [{ text: 'Hi' }] }],
            outputMessage: { role: 'model', content: [{ text: 'Reply' }] },
            ...spanOverrides,
          }),
        ],
        { traceId: 'trace-outcome' }
      );

      const traj =
        extractTrajectoryFromTrace(trace).trajectories['trace-outcome'];
      expect(traj).toMatchObject({
        status: expectedTrajStatus,
        finishReason: expectedFinishReason,
        ...(expectedError ? { error: expectedError } : {}),
        steps: [
          { source: 'user' },
          {
            finishReason: expectedFinishReason,
            ...(expectedError ? { error: expectedError } : {}),
          },
        ],
      });
    }
  );

  it.each([
    {
      name: 'scopeRoot error status',
      rootOverrides: { status: { code: 2, message: 'Agent crashed' } },
      expectedStatus: 'error',
      expectedFinishReason: 'failed',
      expectedError: { message: 'Agent crashed' },
    },
    {
      name: 'scopeFinish failed',
      rootOverrides: { output: { finishReason: 'failed' } },
      expectedStatus: 'error',
      expectedFinishReason: 'failed',
    },
    {
      name: 'scopeFinish aborted',
      rootOverrides: { output: { finishReason: 'aborted' } },
      expectedStatus: 'error',
      expectedFinishReason: 'aborted',
    },
    {
      name: 'scopeFinish interrupted',
      rootOverrides: { output: { finishReason: 'interrupted' } },
      expectedStatus: 'interrupted',
      expectedFinishReason: 'interrupted',
    },
    {
      name: 'scopeFinish detached',
      rootOverrides: { output: { finishReason: 'detached' } },
      expectedStatus: 'in-progress',
      expectedFinishReason: 'detached',
    },
    {
      name: 'unfinished root span (!endTime)',
      rootOverrides: { endTime: 0 },
      expectedStatus: 'in-progress',
    },
  ])(
    'maps scopeRoot outcome for $name',
    ({
      rootOverrides,
      expectedStatus,
      expectedFinishReason,
      expectedError,
    }) => {
      const trace = makeTrace(
        [
          makeAgentSpan({
            spanId: 'root-agent',
            name: 'outcomeAgent',
            startTime: 100,
            endTime: 300,
            ...rootOverrides,
          }),
          makeModelSpan({
            spanId: 'm1',
            parentSpanId: 'root-agent',
            startTime: 110,
            endTime: 200,
            messages: [{ role: 'user', content: [{ text: 'Hi' }] }],
            outputMessage: { role: 'model', content: [{ text: 'Reply' }] },
          }),
        ],
        { traceId: 'trace-scope-outcome' }
      );

      const traj =
        extractTrajectoryFromTrace(trace).trajectories['trace-scope-outcome'];
      expect(traj).toMatchObject({
        status: expectedStatus,
        ...(expectedFinishReason ? { finishReason: expectedFinishReason } : {}),
        ...(expectedError ? { error: expectedError } : {}),
      });
    }
  );

  it('handles multi-turn runs, intra-turn deduplication, mid-trajectory system messages, and repeated user replies without turn spans', () => {
    const trace = makeTrace(
      [
        MOCK_SPAN_AGENT,
        makeTurnSpan({
          spanId: 'turn-1',
          turn: 1,
          startTime: 105,
          endTime: 250,
        }),
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: 'turn-1',
          startTime: 110,
          endTime: 200,
          messages: [
            {
              role: 'system',
              content: 'Be concise.',
              metadata: { agentPreamble: true },
            },
            { role: 'user', content: [{ text: 'yes' }] },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Turn 1' }] },
        }),
        makeModelSpan({
          spanId: 'm1-retry',
          parentSpanId: 'turn-1',
          startTime: 205,
          endTime: 240,
          messages: [
            {
              role: 'system',
              content: 'Be concise.',
              metadata: { agentPreamble: true },
            },
            { role: 'user', content: [{ text: 'yes' }] },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Turn 1 retry' }] },
        }),
        makeTurnSpan({
          spanId: 'turn-2',
          turn: 2,
          startTime: 255,
          endTime: 450,
        }),
        makeModelSpan({
          spanId: 'm2',
          parentSpanId: 'turn-2',
          startTime: 260,
          endTime: 350,
          messages: [
            {
              role: 'system',
              content: 'Be concise.',
              metadata: { agentPreamble: true },
            },
            { role: 'user', content: [{ text: 'yes' }] },
            { role: 'model', content: [{ text: 'Turn 1 retry' }] },
            { role: 'system', content: [{ text: 'Mid-turn notice' }] },
            { role: 'user', content: [{ text: 'yes' }] },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Turn 2' }] },
        }),
        makeToolSpan({
          spanId: 't-bogus-input',
          parentSpanId: 'turn-2',
          name: 'customTool',
          startTime: 355,
          endTime: 370,
          input: { tools: [{ name: 'notATool' }] },
        }),
      ],
      { traceId: 'trace-multi-turn' }
    );

    const traj =
      extractTrajectoryFromTrace(trace).trajectories['trace-multi-turn'];
    expect(traj).toMatchObject({
      systemInstructions: 'Be concise.',
      tools: [],
      steps: [
        {
          stepNumber: 1,
          turnIndex: 0,
          source: 'user',
          content: [{ text: 'yes' }],
        },
        {
          stepNumber: 2,
          turnIndex: 0,
          source: 'agent',
          content: [{ text: 'Turn 1' }],
        },
        {
          stepNumber: 3,
          turnIndex: 0,
          source: 'agent',
          content: [{ text: 'Turn 1 retry' }],
        },
        {
          stepNumber: 4,
          turnIndex: 1,
          source: 'system',
          content: [{ text: 'Mid-turn notice' }],
        },
        {
          stepNumber: 5,
          turnIndex: 1,
          source: 'user',
          content: [{ text: 'yes' }],
        },
        {
          stepNumber: 6,
          turnIndex: 1,
          source: 'agent',
          content: [{ text: 'Turn 2' }],
        },
      ],
    });
  });

  it('keeps identical user replies in subsequent calls when no runTurn spans exist', () => {
    const trace = makeTrace(
      [
        MOCK_SPAN_AGENT,
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: 'root-agent',
          startTime: 110,
          endTime: 180,
          messages: [{ role: 'user', content: [{ text: 'yes' }] }],
          outputMessage: { role: 'model', content: [{ text: 'First' }] },
        }),
        makeModelSpan({
          spanId: 'm2',
          parentSpanId: 'root-agent',
          startTime: 200,
          endTime: 280,
          messages: [
            { role: 'user', content: [{ text: 'yes' }] },
            { role: 'model', content: [{ text: 'First' }] },
            { role: 'user', content: [{ text: 'yes' }] },
          ],
          outputMessage: { role: 'model', content: [{ text: 'Second' }] },
        }),
      ],
      { traceId: 'trace-repeat-no-turns' }
    );

    expect(
      extractTrajectoryFromTrace(trace).trajectories['trace-repeat-no-turns']
        .steps
    ).toMatchObject([
      { source: 'user', content: [{ text: 'yes' }] },
      { source: 'agent', content: [{ text: 'First' }] },
      { source: 'user', content: [{ text: 'yes' }] },
      { source: 'agent', content: [{ text: 'Second' }] },
    ]);
  });

  it('partitions nested subagent spans into linked child trajectories in TrajectoryBundle', () => {
    const bundle = extractTrajectoryFromTrace(MOCK_SUBAGENT_TRACE);

    expect(TrajectoryBundleSchema.parse(bundle)).toMatchObject({
      sessionId: 'sess-outer',
      trajectories: {
        'trace-sub': {
          steps: [
            {},
            {
              actions: [
                {
                  actionId: 'sub-call-1',
                  spanId: 'delegate-tool',
                  name: 'delegate_to_researcher',
                  type: 'subagent',
                  status: 'success',
                  subtrajectoryId: 'sub-agent',
                },
              ],
            },
            {},
          ],
        },
        'sub-agent': {
          parentTrajectoryId: 'trace-sub',
          agentName: 'researcher',
          steps: [
            {
              stepId: 'sub-model-1-1',
              content: [{ text: 'Topic: OATR' }],
            },
            {
              stepId: 'sub-model-1-2',
              content: [{ text: 'OATR defines TrajectoryBundle.' }],
            },
          ],
        },
      },
    });
  });

  it('matches plain agent name tool requests to delegate_to_ spans across intermediate wrappers', () => {
    const trace = makeTrace(
      [
        makeAgentSpan({ spanId: 'root-agent', name: 'coordinator' }),
        makeTurnSpan({ spanId: 'turn-1', turn: 1 }),
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: 'turn-1',
          startTime: 120,
          endTime: 160,
          messages: [{ role: 'user', content: [{ text: 'Delegate to mars' }] }],
          outputMessage: {
            role: 'model',
            content: [
              { toolRequest: { name: 'researcher', input: { topic: 'mars' } } },
            ],
          },
        }),
        makeToolSpan({
          spanId: 'tool-delegate',
          parentSpanId: 'turn-1',
          name: 'delegate_to_researcher',
          startTime: 165,
          endTime: 240,
          output: { summary: 'Mars facts' },
        }),
        makeSpan({
          spanId: 'inner-wrapper',
          parentSpanId: 'tool-delegate',
          displayName: 'invokeSubagent',
          startTime: 166,
          endTime: 235,
        }),
        makeAgentSpan({
          spanId: 'sub-researcher',
          parentSpanId: 'inner-wrapper',
          name: 'researcher',
          startTime: 168,
          endTime: 230,
        }),
      ],
      { traceId: 'trace-delegate-wrapper' }
    );

    const bundle = extractTrajectoryFromTrace(trace);
    expect(
      bundle.trajectories['trace-delegate-wrapper'].steps[1].actions[0]
    ).toMatchObject({
      spanId: 'tool-delegate',
      type: 'subagent',
      subtrajectoryId: 'sub-researcher',
      output: { summary: 'Mars facts' },
    });
  });

  it('links nested subagent spans invoked directly without an enclosing tool span', () => {
    const trace = makeTrace(
      [
        makeAgentSpan({ spanId: 'root-agent', name: 'coordinator' }),
        makeModelSpan({
          spanId: 'm1',
          parentSpanId: 'root-agent',
          startTime: 120,
          endTime: 160,
          messages: [{ role: 'user', content: [{ text: 'Ask researcher' }] }],
          outputMessage: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  ref: 'direct-sub-1',
                  name: 'researcher',
                  input: { topic: 'direct' },
                },
              },
            ],
          },
        }),
        makeAgentSpan({
          spanId: 'direct-researcher',
          parentSpanId: 'root-agent',
          name: 'researcher',
          startTime: 165,
          endTime: 220,
        }),
      ],
      { traceId: 'trace-direct-subagent' }
    );

    const bundle = extractTrajectoryFromTrace(trace);

    expect(TrajectoryBundleSchema.parse(bundle)).toMatchObject({
      trajectories: {
        'trace-direct-subagent': {
          steps: [
            {},
            {
              actions: [
                {
                  actionId: 'direct-sub-1',
                  spanId: 'direct-researcher',
                  name: 'researcher',
                  type: 'subagent',
                  subtrajectoryId: 'direct-researcher',
                },
              ],
            },
          ],
        },
        'direct-researcher': {
          parentTrajectoryId: 'trace-direct-subagent',
          agentName: 'researcher',
        },
      },
    });
  });

  it('partitions 3-level nested subagent hierarchies and isolates grandchild spans', () => {
    const trace = makeTrace(
      [
        makeAgentSpan({
          spanId: 'root-agent',
          name: 'rootAgent',
          startTime: 100,
          endTime: 600,
        }),
        makeModelSpan({
          spanId: 'root-m1',
          parentSpanId: 'root-agent',
          startTime: 110,
          endTime: 150,
          messages: [{ role: 'user', content: [{ text: 'Top task' }] }],
          outputMessage: {
            role: 'model',
            content: [{ toolRequest: { ref: 'c-a', name: 'subA', input: {} } }],
          },
        }),
        makeAgentSpan({
          spanId: 'sub-a',
          parentSpanId: 'root-agent',
          name: 'subA',
          startTime: 160,
          endTime: 500,
        }),
        makeModelSpan({
          spanId: 'sub-a-m1',
          parentSpanId: 'sub-a',
          startTime: 170,
          endTime: 220,
          messages: [{ role: 'user', content: [{ text: 'Mid task' }] }],
          outputMessage: {
            role: 'model',
            content: [{ toolRequest: { ref: 'c-b', name: 'subB', input: {} } }],
          },
        }),
        makeAgentSpan({
          spanId: 'sub-b',
          parentSpanId: 'sub-a',
          name: 'subB',
          startTime: 230,
          endTime: 450,
        }),
        makeModelSpan({
          spanId: 'sub-b-m1',
          parentSpanId: 'sub-b',
          startTime: 240,
          endTime: 400,
          messages: [{ role: 'user', content: [{ text: 'Leaf task' }] }],
          outputMessage: {
            role: 'model',
            content: [{ text: 'Leaf done.' }],
          },
        }),
      ],
      { traceId: 'trace-3level', startTime: 100, endTime: 600 }
    );

    const bundle = extractTrajectoryFromTrace(trace);
    expect(TrajectoryBundleSchema.parse(bundle)).toMatchObject({
      rootTrajectoryId: 'trace-3level',
      trajectories: {
        'trace-3level': {
          steps: [
            { content: [{ text: 'Top task' }] },
            {
              actions: [
                {
                  actionId: 'c-a',
                  type: 'subagent',
                  subtrajectoryId: 'sub-a',
                },
              ],
            },
          ],
        },
        'sub-a': {
          parentTrajectoryId: 'trace-3level',
          steps: [
            { content: [{ text: 'Mid task' }] },
            {
              actions: [
                {
                  actionId: 'c-b',
                  type: 'subagent',
                  subtrajectoryId: 'sub-b',
                },
              ],
            },
          ],
        },
        'sub-b': {
          parentTrajectoryId: 'sub-a',
          steps: [
            { content: [{ text: 'Leaf task' }] },
            { content: [{ text: 'Leaf done.' }] },
          ],
        },
      },
    });
  });

  describe('Human-in-the-Loop (HITL) interrupts', () => {
    it('projects unresumed ToolInterruptError actions as interrupted without resume', () => {
      const bundle = extractTrajectoryFromTrace(MOCK_HITL_INTERRUPT_TRACE);

      expect(TrajectoryBundleSchema.parse(bundle)).toMatchObject({
        trajectories: {
          'trace-hitl': {
            status: 'interrupted',
            finishReason: 'interrupted',
            steps: [
              {},
              {
                finishReason: 'interrupted',
                actions: [
                  {
                    actionId: 'tx-1',
                    name: 'transferFunds',
                    type: 'tool',
                    status: 'interrupted',
                    interrupt: { confirmRequired: true },
                    input: { to: 'Alice', amount: 500 },
                  },
                ],
              },
            ],
          },
        },
      });
      expect(
        bundle.trajectories['trace-hitl'].steps[1].actions[0].resume
      ).toBeUndefined();
    });

    it('pairs in-trace respond and restart HITL resume decisions and restarted tool outputs', () => {
      const trace: TraceData = {
        ...MOCK_HITL_INTERRUPT_TRACE,
        endTime: 650,
        spans: {
          ...MOCK_HITL_INTERRUPT_TRACE.spans,
          'model-1': makeModelSpan({
            spanId: 'model-1',
            parentSpanId: 'turn-1',
            startTime: 110,
            endTime: 200,
            messages: [
              { role: 'user', content: [{ text: 'Pay $500 and book flight' }] },
            ],
            outputMessage: {
              role: 'model',
              content: [
                {
                  toolRequest: {
                    ref: 'tx-1',
                    name: 'transferFunds',
                    input: { to: 'Alice', amount: 500 },
                  },
                },
                {
                  toolRequest: {
                    ref: 'flt-1',
                    name: 'bookFlight',
                    input: { dest: 'SEA' },
                  },
                },
              ],
            },
          }),
          'flt-1-span': makeToolSpan({
            spanId: 'flt-1-span',
            parentSpanId: 'turn-1',
            name: 'bookFlight',
            startTime: 210,
            endTime: 240,
            interrupt: { seatNeeded: true },
            status: { code: 2, message: 'ToolInterruptError' },
          }),
          'turn-2': makeTurnSpan({
            spanId: 'turn-2',
            turn: 2,
            startTime: 350,
            endTime: 640,
            input: {
              resume: {
                respond: [
                  {
                    toolResponse: {
                      ref: 'tx-1',
                      name: 'transferFunds',
                      output: { approved: true, receipt: 'r-1' },
                    },
                  },
                ],
                restart: [
                  {
                    toolRequest: {
                      ref: 'flt-1',
                      name: 'bookFlight',
                      input: { dest: 'SEA' },
                    },
                    metadata: { resumed: { seat: '12A' } },
                  },
                ],
              },
            },
          }),
          'flt-restarted': makeToolSpan({
            spanId: 'flt-restarted',
            parentSpanId: 'turn-2',
            name: 'bookFlight',
            startTime: 360,
            endTime: 410,
            resumed: { seat: '12A' },
            output: { pnr: 'XYZ987', seat: '12A' },
          }),
          'model-2': makeModelSpan({
            spanId: 'model-2',
            parentSpanId: 'turn-2',
            startTime: 420,
            endTime: 600,
            messages: [
              { role: 'user', content: [{ text: 'Pay $500 and book flight' }] },
              {
                role: 'model',
                content: [
                  {
                    toolRequest: {
                      ref: 'tx-1',
                      name: 'transferFunds',
                      input: { to: 'Alice', amount: 500 },
                    },
                    metadata: { resolvedInterrupt: { confirmRequired: true } },
                  },
                  {
                    toolRequest: {
                      ref: 'flt-1',
                      name: 'bookFlight',
                      input: { dest: 'SEA' },
                    },
                    metadata: { resumed: { seat: '12A' } },
                  },
                ],
              },
              {
                role: 'tool',
                content: [
                  {
                    toolResponse: {
                      ref: 'tx-1',
                      name: 'transferFunds',
                      output: { approved: true, receipt: 'r-1' },
                    },
                    metadata: { interruptResponse: true },
                  },
                  {
                    toolResponse: {
                      ref: 'flt-1',
                      name: 'bookFlight',
                      output: { pnr: 'XYZ987', seat: '12A' },
                    },
                  },
                ],
              },
            ],
            outputMessage: {
              role: 'model',
              content: [{ text: 'Paid $500 and booked XYZ987.' }],
            },
          }),
        },
      };

      const traj = extractTrajectoryFromTrace(trace).trajectories['trace-hitl'];
      expect(traj).toMatchObject({
        status: 'success',
        finishReason: 'stop',
        steps: [
          {},
          {
            finishReason: 'interrupted',
            actions: [
              {
                actionId: 'tx-1',
                type: 'tool',
                status: 'interrupted',
                interrupt: { confirmRequired: true },
                output: { approved: true, receipt: 'r-1' },
                resume: {
                  strategy: 'respond',
                  payload: { approved: true, receipt: 'r-1' },
                },
              },
              {
                actionId: 'flt-1',
                type: 'tool',
                status: 'interrupted',
                interrupt: { seatNeeded: true },
                output: { pnr: 'XYZ987', seat: '12A' },
                resume: { strategy: 'restart', payload: { seat: '12A' } },
              },
            ],
          },
          {
            turnIndex: 1,
            finishReason: 'stop',
            content: [{ text: 'Paid $500 and booked XYZ987.' }],
          },
        ],
      });
    });

    it('isolates parallel conflicting refs and keeps partial-resume trajectories interrupted', () => {
      const trace = makeTrace(
        [
          makeAgentSpan({ spanId: 'root-agent', name: 'hitlAgent' }),
          makeTurnSpan({
            spanId: 'turn-1',
            turn: 1,
            output: { finishReason: 'interrupted' },
          }),
          makeModelSpan({
            spanId: 'm1',
            parentSpanId: 'turn-1',
            messages: [{ role: 'user', content: [{ text: 'Transfer twice' }] }],
            outputMessage: {
              role: 'model',
              content: [
                {
                  toolRequest: {
                    ref: 'tx-1',
                    name: 'transfer',
                    input: { amount: 10 },
                  },
                },
                {
                  toolRequest: {
                    ref: 'tx-2',
                    name: 'transfer',
                    input: { amount: 20 },
                  },
                },
              ],
            },
          }),
          makeTurnSpan({
            spanId: 'turn-2',
            turn: 2,
            startTime: 300,
            endTime: 490,
            input: {
              resume: {
                restart: [
                  {
                    toolRequest: {
                      ref: 'tx-2',
                      name: 'transfer',
                      input: { amount: 20 },
                    },
                  },
                ],
              },
            },
          }),
          makeToolSpan({
            spanId: 'tool-tx-2',
            parentSpanId: 'turn-2',
            name: '/tool.v2/mcp/transfer',
            startTime: 310,
            endTime: 350,
            resumed: true,
            output: { output: { ok: 20 }, content: [] },
          }),
          makeModelSpan({
            spanId: 'm2',
            parentSpanId: 'turn-2',
            startTime: 360,
            endTime: 450,
            messages: [{ role: 'user', content: [{ text: 'Transfer twice' }] }],
            outputMessage: {
              role: 'model',
              content: [{ text: 'Transferred 20.' }],
            },
          }),
        ],
        { traceId: 'trace-parallel-refs' }
      );

      const traj =
        extractTrajectoryFromTrace(trace).trajectories['trace-parallel-refs'];
      expect(traj).toMatchObject({
        status: 'interrupted',
        finishReason: 'interrupted',
        steps: [
          {},
          {
            finishReason: 'interrupted',
            actions: [
              {
                actionId: 'tx-1',
                name: 'transfer',
                type: 'tool',
                status: 'interrupted',
                interrupt: true,
                input: { amount: 10 },
              },
              {
                actionId: 'tx-2',
                type: 'tool',
                status: 'interrupted',
                interrupt: true,
                output: { ok: 20 },
                resume: { strategy: 'restart', payload: { amount: 20 } },
              },
            ],
          },
          {},
          { finishReason: 'stop' },
        ],
      });
      expect(traj.steps[1].actions[0].resume).toBeUndefined();
    });

    it('detects ancestor turn interrupt metadata and ignores string message content', () => {
      const trace = makeTrace(
        [
          makeAgentSpan({ spanId: 'root-agent', name: 'hitlAgent' }),
          makeTurnSpan({
            spanId: 'turn-1',
            parentSpanId: 'root-agent',
            turn: 1,
            output: {
              finishReason: 'interrupted',
              message: {
                role: 'model',
                content: [
                  {
                    toolRequest: {
                      ref: 'tx-1',
                      name: 'transfer',
                      input: { amount: 10 },
                    },
                    metadata: { interrupt: { prompt: 'Approve?' } },
                  },
                ],
              },
            },
          }),
          makeSpan({
            spanId: 'outer-string-msg',
            parentSpanId: 'turn-1',
            attributes: {
              'genkit:output': JSON.stringify({
                message: { role: 'model', content: 'plain string content' },
              }),
            },
          }),
          makeModelSpan({
            spanId: 'm1',
            parentSpanId: 'outer-string-msg',
            messages: [{ role: 'user', content: [{ text: 'Transfer' }] }],
            outputMessage: {
              role: 'model',
              content: [
                {
                  toolRequest: {
                    ref: 'tx-1',
                    name: 'transfer',
                    input: { amount: 10 },
                  },
                },
              ],
            },
          }),
        ],
        { traceId: 'trace-ancestor-meta' }
      );

      const step =
        extractTrajectoryFromTrace(trace).trajectories['trace-ancestor-meta']
          .steps[1];
      expect(step).toMatchObject({
        finishReason: 'interrupted',
        actions: [
          {
            actionId: 'tx-1',
            name: 'transfer',
            type: 'tool',
            status: 'interrupted',
            interrupt: { prompt: 'Approve?' },
            input: { amount: 10 },
          },
        ],
      });
    });

    it('ignores malformed non-array resume.respond fields', () => {
      const trace = makeTrace(
        [
          makeAgentSpan({ spanId: 'root-agent', name: 'hitlAgent' }),
          makeTurnSpan({
            spanId: 'turn-1',
            turn: 1,
            output: { finishReason: 'interrupted' },
          }),
          makeModelSpan({
            spanId: 'm1',
            parentSpanId: 'turn-1',
            messages: [{ role: 'user', content: [{ text: 'Transfer' }] }],
            outputMessage: {
              role: 'model',
              content: [
                {
                  toolRequest: {
                    ref: 'tx-1',
                    name: 'transfer',
                    input: { amount: 10 },
                  },
                },
              ],
            },
          }),
          makeTurnSpan({
            spanId: 'turn-2',
            turn: 2,
            startTime: 300,
            endTime: 490,
            input: {
              resume: {
                respond: 'invalid-non-array',
              },
            },
          }),
        ],
        { traceId: 'trace-malformed-resume' }
      );

      const action =
        extractTrajectoryFromTrace(trace).trajectories['trace-malformed-resume']
          .steps[1].actions[0];
      expect(action).toMatchObject({
        actionId: 'tx-1',
        status: 'interrupted',
      });
      expect(action.resume).toBeUndefined();
    });
  });
});
