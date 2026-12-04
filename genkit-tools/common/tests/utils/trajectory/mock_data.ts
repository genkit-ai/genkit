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

import { createHash } from 'crypto';
import type {
  GenerationUsage,
  MessageData,
  SpanData,
  ToolDefinition,
  TraceData,
  Trajectory,
  TrajectoryBundle,
  TrajectoryStep,
} from '../../../src/types/index.js';
import { makeSpan, makeTrace } from '../trace.js';

export { makeSpan, makeTrace };

type SpanOverrides = Partial<Omit<SpanData, 'attributes'>> & {
  attributes?: Record<string, unknown>;
};

function stringifyIfDefined(val: unknown): Record<string, string> {
  return val !== undefined ? { value: JSON.stringify(val) } : {};
}

/** Options for {@link makeAgentSpan}. */
export interface MakeAgentSpanOptions extends SpanOverrides {
  name?: string;
  sessionId?: string;
  input?: unknown;
  output?: unknown;
}

/** Builds an `/agent/<name>` SpanData with serialized `genkit:input` / `genkit:output` attributes. */
export function makeAgentSpan(options: MakeAgentSpanOptions = {}): SpanData {
  const {
    name = 'weatherAgent',
    sessionId,
    input,
    output,
    attributes,
    ...rest
  } = options;
  const cleanName = name.replace(/^\/agent\//, '');
  const inAttr = stringifyIfDefined(input);
  const outAttr = stringifyIfDefined(output);

  return makeSpan({
    spanId: 'root-agent',
    startTime: 100,
    endTime: 500,
    ...rest,
    displayName:
      rest.displayName ??
      (name.startsWith('/agent/') ? name : `/agent/${cleanName}`),
    attributes: {
      'genkit:type': 'action',
      'genkit:metadata:subtype': 'agent',
      'genkit:name': cleanName,
      ...(sessionId ? { 'genkit:metadata:agent:sessionId': sessionId } : {}),
      ...(inAttr.value !== undefined ? { 'genkit:input': inAttr.value } : {}),
      ...(outAttr.value !== undefined
        ? { 'genkit:output': outAttr.value }
        : {}),
      ...attributes,
    },
  });
}

/** Options for {@link makeTurnSpan}. */
export interface MakeTurnSpanOptions extends SpanOverrides {
  turn?: number;
  input?: unknown;
  output?: unknown;
}

/** Builds a `runTurn-<N>` flowStep SpanData with serialized `genkit:input` / `genkit:output` attributes. */
export function makeTurnSpan(options: MakeTurnSpanOptions = {}): SpanData {
  const { turn = 1, input, output, attributes, ...rest } = options;
  const inAttr = stringifyIfDefined(input);
  const outAttr = stringifyIfDefined(output);

  return makeSpan({
    spanId: `turn-${turn}`,
    parentSpanId: 'root-agent',
    startTime: 105,
    endTime: 495,
    ...rest,
    displayName: rest.displayName ?? `runTurn-${turn}`,
    attributes: {
      'genkit:type': 'flowStep',
      ...(inAttr.value !== undefined ? { 'genkit:input': inAttr.value } : {}),
      ...(outAttr.value !== undefined
        ? { 'genkit:output': outAttr.value }
        : {}),
      ...attributes,
    },
  });
}

/** Options for {@link makeModelSpan}. */
export interface MakeModelSpanOptions extends SpanOverrides {
  model?: string;
  messages?: Array<
    | MessageData
    | { role: string; content: unknown; metadata?: Record<string, unknown> }
  >;
  tools?: Partial<ToolDefinition>[];
  input?: unknown;
  outputMessage?: MessageData;
  finishReason?: string;
  usage?: GenerationUsage;
  outputError?: { message: string; details?: { stack?: string } };
  candidates?: unknown[];
  output?: unknown;
}

/** Builds a `/model/<model>` SpanData hiding `genkit:input` / `genkit:output` JSON serialization. */
export function makeModelSpan(options: MakeModelSpanOptions = {}): SpanData {
  const {
    model = 'googleai/gemini-2.5-pro',
    messages,
    tools,
    input,
    outputMessage,
    finishReason,
    usage,
    outputError,
    candidates,
    output,
    attributes,
    ...rest
  } = options;
  const cleanModel = model.replace(/^\/model\//, '');

  const resolvedInput =
    input !== undefined
      ? input
      : messages !== undefined || tools !== undefined
        ? {
            ...(messages !== undefined ? { messages } : {}),
            ...(tools !== undefined ? { tools } : {}),
          }
        : undefined;

  const hasStructuredOutput =
    outputMessage !== undefined ||
    finishReason !== undefined ||
    usage !== undefined ||
    outputError !== undefined ||
    candidates !== undefined;
  const resolvedOutput =
    output !== undefined
      ? output
      : hasStructuredOutput
        ? {
            ...(outputMessage !== undefined ? { message: outputMessage } : {}),
            ...(finishReason !== undefined
              ? { finishReason }
              : outputMessage !== undefined
                ? { finishReason: 'stop' }
                : {}),
            ...(usage !== undefined ? { usage } : {}),
            ...(outputError !== undefined ? { error: outputError } : {}),
            ...(candidates !== undefined ? { candidates } : {}),
          }
        : undefined;

  const inAttr = stringifyIfDefined(resolvedInput);
  const outAttr = stringifyIfDefined(resolvedOutput);

  return makeSpan({
    spanId: 'model-1',
    parentSpanId: 'turn-1',
    startTime: 110,
    endTime: 250,
    ...rest,
    displayName:
      rest.displayName ??
      (model.startsWith('/model/') ? model : `/model/${cleanModel}`),
    attributes: {
      'genkit:type': 'action',
      'genkit:metadata:subtype': 'model',
      'genkit:name': cleanModel,
      ...(inAttr.value !== undefined ? { 'genkit:input': inAttr.value } : {}),
      ...(outAttr.value !== undefined
        ? { 'genkit:output': outAttr.value }
        : {}),
      ...attributes,
    },
  });
}

/** Options for {@link makeToolSpan}. */
export interface MakeToolSpanOptions extends SpanOverrides {
  name?: string;
  input?: unknown;
  output?: unknown;
  interrupt?: unknown;
  resumed?: unknown;
}

/** Builds a `/tool/<name>` or `/tool.v2/<name>` SpanData hiding JSON serialization. */
export function makeToolSpan(options: MakeToolSpanOptions = {}): SpanData {
  const {
    name = 'getWeather',
    input,
    output,
    interrupt,
    resumed,
    attributes,
    ...rest
  } = options;
  const isV2 = name.startsWith('/tool.v2/');
  const cleanName = name.replace(/^\/tool(?:\.v2)?\//, '');
  const inAttr = stringifyIfDefined(input);
  const outAttr = stringifyIfDefined(output);

  return makeSpan({
    spanId: 'tool-1',
    parentSpanId: 'turn-1',
    startTime: 255,
    endTime: 320,
    ...rest,
    displayName:
      rest.displayName ??
      (/^\/tool(?:\.v2)?\//.test(name) ? name : `/tool/${cleanName}`),
    attributes: {
      'genkit:type': 'action',
      'genkit:metadata:subtype': isV2 ? 'tool.v2' : 'tool',
      'genkit:name': cleanName,
      ...(interrupt !== undefined
        ? {
            'genkit:metadata:interrupt':
              typeof interrupt === 'string'
                ? interrupt
                : JSON.stringify(interrupt),
          }
        : {}),
      ...(resumed !== undefined
        ? {
            'genkit:metadata:resumed':
              typeof resumed === 'boolean' || typeof resumed === 'string'
                ? resumed
                : JSON.stringify(resumed),
          }
        : {}),
      ...(inAttr.value !== undefined ? { 'genkit:input': inAttr.value } : {}),
      ...(outAttr.value !== undefined
        ? { 'genkit:output': outAttr.value }
        : {}),
      ...attributes,
    },
  });
}

const WEATHER_PREAMBLE_MESSAGE: MessageData = {
  role: 'system',
  content: [{ text: 'You are a helpful weather assistant.' }],
  metadata: { agentPreamble: true },
};

const WEATHER_USER_MESSAGE: MessageData = {
  role: 'user',
  content: [{ text: 'What is the weather in Seattle?' }],
};

/** Canonical root agent span (`/agent/weatherAgent`). */
export const MOCK_SPAN_AGENT: SpanData = makeAgentSpan({
  spanId: 'root-agent',
  name: 'weatherAgent',
  sessionId: 'sess-123',
  startTime: 100,
  endTime: 500,
});

/** Canonical first agent turn span (`runTurn-1`). */
export const MOCK_SPAN_TURN_1: SpanData = makeTurnSpan({
  spanId: 'turn-1',
  turn: 1,
  parentSpanId: 'root-agent',
  startTime: 105,
  endTime: 495,
});

/** Canonical model span emitting reasoning + `getWeather` `toolRequest`. */
export const MOCK_SPAN_MODEL_TOOL_REQ: SpanData = makeModelSpan({
  spanId: 'model-1',
  parentSpanId: 'turn-1',
  model: 'googleai/gemini-2.5-pro',
  startTime: 110,
  endTime: 250,
  messages: [WEATHER_PREAMBLE_MESSAGE, WEATHER_USER_MESSAGE],
  tools: [{ name: 'getWeather', description: 'Gets weather for a city' }],
  outputMessage: {
    role: 'model',
    content: [
      { reasoning: 'Need to call getWeather for Seattle.' },
      {
        toolRequest: {
          ref: 'call-1',
          name: 'getWeather',
          input: { city: 'Seattle' },
        },
      },
    ],
  },
  finishReason: 'stop',
  usage: { inputTokens: 20, outputTokens: 15, totalTokens: 35 },
});

/** Canonical `getWeather` tool execution span paired with `call-1`. */
export const MOCK_SPAN_TOOL: SpanData = makeToolSpan({
  spanId: 'tool-1',
  parentSpanId: 'turn-1',
  name: 'getWeather',
  startTime: 255,
  endTime: 320,
  input: { city: 'Seattle' },
  output: { tempF: 62, condition: 'Rainy' },
});

/** Canonical follow-up model span summarizing the `getWeather` `toolResponse`. */
export const MOCK_SPAN_MODEL_REPLY: SpanData = makeModelSpan({
  spanId: 'model-2',
  parentSpanId: 'turn-1',
  model: 'googleai/gemini-2.5-pro',
  startTime: 330,
  endTime: 480,
  messages: [
    WEATHER_PREAMBLE_MESSAGE,
    WEATHER_USER_MESSAGE,
    {
      role: 'model',
      content: [
        {
          toolRequest: {
            ref: 'call-1',
            name: 'getWeather',
            input: { city: 'Seattle' },
          },
        },
      ],
    },
    {
      role: 'tool',
      content: [
        {
          toolResponse: {
            ref: 'call-1',
            name: 'getWeather',
            output: { tempF: 62, condition: 'Rainy' },
          },
        },
      ],
    },
  ],
  outputMessage: {
    role: 'model',
    content: [{ text: 'It is 62°F and rainy in Seattle.' }],
  },
  finishReason: 'stop',
  usage: { inputTokens: 45, outputTokens: 12, totalTokens: 57 },
});

/** Canonical single-turn agent + tool call + final reply trace (`trace-1`). */
export const MOCK_AGENT_TOOL_TRACE: TraceData = makeTrace(
  [
    MOCK_SPAN_AGENT,
    MOCK_SPAN_TURN_1,
    MOCK_SPAN_MODEL_TOOL_REQ,
    MOCK_SPAN_TOOL,
    MOCK_SPAN_MODEL_REPLY,
  ],
  { traceId: 'trace-1', startTime: 100, endTime: 500 }
);

/** Expected `TrajectoryBundle` projected from {@link MOCK_AGENT_TOOL_TRACE}. */
export const MOCK_AGENT_TOOL_TRAJECTORY: TrajectoryBundle = {
  rootTrajectoryId: 'trace-1',
  sessionId: 'sess-123',
  trajectories: {
    'trace-1': {
      trajectoryId: 'trace-1',
      agentName: 'weatherAgent',
      status: 'success',
      finishReason: 'stop',
      startTime: 100,
      endTime: 500,
      systemInstructions: 'You are a helpful weather assistant.',
      tools: [
        {
          name: 'getWeather',
          description: 'Gets weather for a city',
        },
      ],
      usage: {
        inputTokens: 65,
        outputTokens: 27,
        totalTokens: 92,
      },
      steps: [
        {
          stepId: 'turn-1-1',
          stepNumber: 1,
          traceId: 'trace-1',
          spanId: 'turn-1',
          turnIndex: 0,
          source: 'user',
          startTime: 110,
          endTime: 110,
          content: [{ text: 'What is the weather in Seattle?' }],
          actions: [],
        },
        {
          stepId: 'model-1-1',
          stepNumber: 2,
          traceId: 'trace-1',
          spanId: 'model-1',
          turnIndex: 0,
          source: 'agent',
          startTime: 110,
          endTime: 320,
          model: 'googleai/gemini-2.5-pro',
          content: [{ reasoning: 'Need to call getWeather for Seattle.' }],
          actions: [
            {
              actionId: 'call-1',
              spanId: 'tool-1',
              name: 'getWeather',
              type: 'tool',
              status: 'success',
              input: { city: 'Seattle' },
              output: { tempF: 62, condition: 'Rainy' },
              startTime: 255,
              endTime: 320,
            },
          ],
          finishReason: 'stop',
          usage: { inputTokens: 20, outputTokens: 15, totalTokens: 35 },
        },
        {
          stepId: 'model-2-1',
          stepNumber: 3,
          traceId: 'trace-1',
          spanId: 'model-2',
          turnIndex: 0,
          source: 'agent',
          startTime: 330,
          endTime: 480,
          model: 'googleai/gemini-2.5-pro',
          content: [{ text: 'It is 62°F and rainy in Seattle.' }],
          actions: [],
          finishReason: 'stop',
          usage: { inputTokens: 45, outputTokens: 12, totalTokens: 57 },
        },
      ],
    },
  },
};

/** Canonical parent agent delegating to a nested `/agent/researcher` subagent (`trace-sub`). */
export const MOCK_SUBAGENT_TRACE: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'root-agent',
      name: 'codingAgent',
      sessionId: 'sess-outer',
      startTime: 100,
      endTime: 900,
    }),
    makeModelSpan({
      spanId: 'model-1',
      parentSpanId: 'root-agent',
      model: 'gemini-pro',
      startTime: 130,
      endTime: 200,
      messages: [{ role: 'user', content: [{ text: 'Research OATR spec' }] }],
      outputMessage: {
        role: 'model',
        content: [
          {
            toolRequest: {
              ref: 'sub-call-1',
              name: 'delegate_to_researcher',
              input: { topic: 'OATR' },
            },
          },
        ],
      },
    }),
    makeToolSpan({
      spanId: 'delegate-tool',
      parentSpanId: 'root-agent',
      name: 'delegate_to_researcher',
      startTime: 210,
      endTime: 600,
      input: { topic: 'OATR' },
      output: { summary: 'OATR is a flat bundle' },
    }),
    makeAgentSpan({
      spanId: 'sub-agent',
      parentSpanId: 'delegate-tool',
      name: 'researcher',
      sessionId: 'sess-sub',
      startTime: 215,
      endTime: 590,
    }),
    makeModelSpan({
      spanId: 'sub-model-1',
      parentSpanId: 'sub-agent',
      model: 'gemini-flash',
      startTime: 220,
      endTime: 580,
      messages: [{ role: 'user', content: [{ text: 'Topic: OATR' }] }],
      outputMessage: {
        role: 'model',
        content: [{ text: 'OATR defines TrajectoryBundle.' }],
      },
    }),
    makeModelSpan({
      spanId: 'model-2',
      parentSpanId: 'root-agent',
      model: 'gemini-pro',
      startTime: 610,
      endTime: 850,
      messages: [
        { role: 'user', content: [{ text: 'Research OATR spec' }] },
        {
          role: 'model',
          content: [
            {
              toolRequest: {
                ref: 'sub-call-1',
                name: 'delegate_to_researcher',
                input: { topic: 'OATR' },
              },
            },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'sub-call-1',
                name: 'delegate_to_researcher',
                output: { summary: 'OATR is a flat bundle' },
              },
            },
          ],
        },
      ],
      outputMessage: {
        role: 'model',
        content: [{ text: 'Here is the OATR summary.' }],
      },
    }),
  ],
  { traceId: 'trace-sub', startTime: 100, endTime: 900 }
);

/** Canonical HITL tool interrupt baseline trace (`trace-hitl`). */
export const MOCK_HITL_INTERRUPT_TRACE: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'root-agent',
      name: 'bankAgent',
      sessionId: 'sess-hitl',
      startTime: 100,
      endTime: 300,
    }),
    makeTurnSpan({
      spanId: 'turn-1',
      turn: 1,
      parentSpanId: 'root-agent',
      startTime: 105,
      endTime: 295,
    }),
    makeModelSpan({
      spanId: 'model-1',
      parentSpanId: 'turn-1',
      model: 'gemini',
      startTime: 110,
      endTime: 200,
      messages: [
        { role: 'user', content: [{ text: 'Transfer $500 to Alice' }] },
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
        ],
      },
    }),
    makeToolSpan({
      spanId: 'tool-1',
      parentSpanId: 'turn-1',
      name: 'transferFunds',
      startTime: 205,
      endTime: 250,
      input: { to: 'Alice', amount: 500 },
      interrupt: { confirmRequired: true },
      status: { code: 2, message: 'ToolInterruptError' },
    }),
  ],
  { traceId: 'trace-hitl', startTime: 100, endTime: 300 }
);

/** Builds a minimal valid `TrajectoryStep` for unit tests. */
export function makeStep(
  overrides: Partial<TrajectoryStep> = {}
): TrajectoryStep {
  return {
    stepId: 's1',
    stepNumber: 1,
    source: 'agent',
    startTime: 110,
    endTime: 190,
    content: [],
    actions: [],
    ...overrides,
  };
}

/** Builds a minimal valid `TrajectoryBundle` with optional root overrides and child trajectories. */
export function makeBundle(
  rootId: string,
  overrides: Partial<Trajectory> = {},
  extraTrajectories: Record<string, Trajectory> = {},
  sessionId?: string
): TrajectoryBundle {
  return {
    rootTrajectoryId: rootId,
    ...(sessionId ? { sessionId } : {}),
    trajectories: {
      [rootId]: {
        trajectoryId: rootId,
        status: 'success',
        tools: [],
        steps: [],
        startTime: 100,
        endTime: 200,
        ...overrides,
      },
      ...extraTrajectories,
    },
  };
}

/** Builds a single-step interrupted `TrajectoryBundle` for session merge tests. */
export function makeInterruptedBundle(rootId = 't1'): TrajectoryBundle {
  return makeBundle(rootId, {
    status: 'interrupted',
    finishReason: 'interrupted',
    startTime: 100,
    endTime: 200,
    steps: [
      makeStep({
        finishReason: 'interrupted',
        actions: [
          {
            actionId: 'a1',
            name: 'approve',
            type: 'tool',
            status: 'interrupted',
            interrupt: true,
          },
        ],
      }),
    ],
  });
}

/** Turn 1 of a multi-trace session (`sess-multi`). */
export const MOCK_SESSION_TURN_1_TRACE: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-1',
      name: 'weatherAgent',
      sessionId: 'sess-multi',
      startTime: 100,
      endTime: 300,
    }),
    makeTurnSpan({
      spanId: 'turn-1',
      parentSpanId: 'agent-1',
      turn: 1,
      startTime: 105,
      endTime: 295,
    }),
    makeModelSpan({
      spanId: 'm1',
      parentSpanId: 'turn-1',
      startTime: 110,
      endTime: 280,
      messages: [
        { role: 'system', content: [{ text: 'Be concise.' }] },
        { role: 'user', content: [{ text: 'Hi' }] },
      ],
      tools: [{ name: 'getWeather', description: 'Gets weather' }],
      outputMessage: {
        role: 'model',
        content: [{ text: 'Hello!' }],
      },
      usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
    }),
  ],
  { traceId: 'trace-1', startTime: 100, endTime: 300 }
);

/** Turn 2 of a multi-trace session (`sess-multi`), reusing `turn-1` spanId. */
export const MOCK_SESSION_TURN_2_TRACE: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-2',
      name: 'weatherAgent',
      sessionId: 'sess-multi',
      startTime: 400,
      endTime: 700,
    }),
    makeTurnSpan({
      spanId: 'turn-1',
      parentSpanId: 'agent-2',
      turn: 1,
      startTime: 405,
      endTime: 695,
    }),
    makeModelSpan({
      spanId: 'm2',
      parentSpanId: 'turn-1',
      startTime: 410,
      endTime: 680,
      messages: [
        {
          role: 'user',
          content: [{ text: 'Hi' }],
          metadata: { _genkit_history: true },
        },
        {
          role: 'model',
          content: [{ text: 'Hello!' }],
          metadata: { _genkit_history: true },
        },
        { role: 'user', content: [{ text: 'Weather in NYC?' }] },
      ],
      tools: [
        { name: 'getWeather', description: 'Gets weather' },
        { name: 'getTime', description: 'Gets local time' },
      ],
      outputMessage: {
        role: 'model',
        content: [{ text: 'Sunny in NYC.' }],
      },
      usage: { inputTokens: 25, outputTokens: 8, totalTokens: 33 },
    }),
  ],
  { traceId: 'trace-2', startTime: 400, endTime: 700 }
);

/** Turn 1 of a multi-trace session (`sess-sub`) before subagent delegation. */
export const MOCK_SESSION_SUBAGENT_TRACE_1: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-1',
      name: 'coordinator',
      sessionId: 'sess-sub',
      startTime: 100,
      endTime: 200,
    }),
    makeModelSpan({
      spanId: 'm1',
      parentSpanId: 'agent-1',
      startTime: 110,
      endTime: 190,
      messages: [{ role: 'user', content: [{ text: 'Start' }] }],
      outputMessage: { role: 'model', content: [{ text: 'Ready.' }] },
    }),
  ],
  { traceId: 'trace-1', startTime: 100, endTime: 200 }
);

/** Turn 2 of a multi-trace session (`sess-sub`) delegating to `sub-helper`. */
export const MOCK_SESSION_SUBAGENT_TRACE_2: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-2',
      name: 'coordinator',
      sessionId: 'sess-sub',
      startTime: 300,
      endTime: 600,
    }),
    makeModelSpan({
      spanId: 'm2',
      parentSpanId: 'agent-2',
      startTime: 310,
      endTime: 360,
      messages: [{ role: 'user', content: [{ text: 'Delegate' }] }],
      outputMessage: {
        role: 'model',
        content: [
          {
            toolRequest: {
              ref: 'sub-call',
              name: 'delegate_to_helper',
              input: {},
            },
          },
        ],
      },
    }),
    makeToolSpan({
      spanId: 'delegate-tool',
      parentSpanId: 'agent-2',
      name: 'delegate_to_helper',
      startTime: 370,
      endTime: 550,
      output: { ok: true },
    }),
    makeAgentSpan({
      spanId: 'sub-helper',
      parentSpanId: 'delegate-tool',
      name: 'helper',
      startTime: 380,
      endTime: 540,
    }),
    makeModelSpan({
      spanId: 'sub-m1',
      parentSpanId: 'sub-helper',
      startTime: 390,
      endTime: 530,
      messages: [{ role: 'user', content: [{ text: 'Help' }] }],
      outputMessage: { role: 'model', content: [{ text: 'Done.' }] },
    }),
  ],
  { traceId: 'trace-2', startTime: 300, endTime: 600 }
);

/** Interrupt trace for cross-trace HITL `respond` pairing tests (`trace-int`). */
export const MOCK_CROSS_TRACE_RESPOND_INT: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-1',
      name: 'bankingAgent',
      sessionId: 'sess-hitl-cross',
      startTime: 100,
      endTime: 300,
      output: { finishReason: 'interrupted' },
    }),
    makeTurnSpan({
      spanId: 'turn-1',
      parentSpanId: 'agent-1',
      turn: 1,
      startTime: 105,
      endTime: 295,
    }),
    makeSpan({
      spanId: 'gen-1',
      parentSpanId: 'turn-1',
      displayName: 'generate',
      startTime: 108,
      endTime: 290,
      attributes: {
        'genkit:type': 'util',
        'genkit:name': 'generate',
        'genkit:output': JSON.stringify({
          finishReason: 'interrupted',
          message: {
            role: 'model',
            content: [
              {
                toolRequest: {
                  name: 'userApproval',
                  ref: 'call_373433',
                  input: { action: 'Transfer Money' },
                },
                metadata: { interrupt: true },
              },
            ],
          },
        }),
      },
    }),
    makeModelSpan({
      spanId: 'm1',
      parentSpanId: 'gen-1',
      startTime: 110,
      endTime: 250,
      messages: [{ role: 'user', content: [{ text: 'Transfer $10,000' }] }],
      outputMessage: {
        role: 'model',
        content: [
          {
            toolRequest: {
              name: 'userApproval',
              ref: 'call_373433',
              input: { action: 'Transfer Money' },
            },
          },
        ],
      },
    }),
    makeToolSpan({
      spanId: 'tool-1',
      parentSpanId: 'gen-1',
      name: 'userApproval',
      startTime: 255,
      endTime: 260,
      input: { action: 'Transfer Money' },
      status: { code: 2, message: '' },
      attributes: {
        'genkit:state': 'error',
        'genkit:isFailureSource': true,
      },
    }),
  ],
  { traceId: 'trace-int', startTime: 100, endTime: 300 }
);

/** Resume trace (`respond` with multipart content and `finishReason: 'length'`). */
export const MOCK_CROSS_TRACE_RESPOND_RES: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-2',
      name: 'bankingAgent',
      sessionId: 'sess-hitl-cross',
      startTime: 500,
      endTime: 700,
      input: {
        resume: {
          respond: [
            {
              toolResponse: {
                name: 'userApproval',
                ref: 'call_373433',
                output: { approved: false },
                content: [{ text: 'Denied by approver' }],
              },
            },
          ],
        },
      },
      output: { finishReason: 'length' },
    }),
    makeTurnSpan({
      spanId: 'turn-1-r',
      parentSpanId: 'agent-2',
      turn: 1,
      startTime: 505,
      endTime: 695,
    }),
    makeModelSpan({
      spanId: 'm2',
      parentSpanId: 'turn-1-r',
      startTime: 510,
      endTime: 680,
      messages: [
        { role: 'user', content: [{ text: 'Transfer $10,000' }] },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'userApproval',
                ref: 'call_373433',
                output: { approved: false },
              },
            },
          ],
          metadata: { resumed: true },
        },
      ],
      outputMessage: {
        role: 'model',
        content: [{ text: 'Transfer cancelled.' }],
      },
      finishReason: 'length',
    }),
  ],
  { traceId: 'trace-res', startTime: 500, endTime: 700 }
);

/** Interrupt trace for cross-trace HITL `restart` pairing tests (`trace-int-r`). */
export const MOCK_CROSS_TRACE_RESTART_INT: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-1',
      name: 'travelAgent',
      sessionId: 'sess-restart',
      startTime: 100,
      endTime: 300,
      output: { finishReason: 'interrupted' },
    }),
    makeTurnSpan({
      spanId: 'turn-1',
      parentSpanId: 'agent-1',
      turn: 1,
      startTime: 105,
      endTime: 295,
    }),
    makeModelSpan({
      spanId: 'm1',
      parentSpanId: 'turn-1',
      startTime: 110,
      endTime: 200,
      messages: [{ role: 'user', content: [{ text: 'Book flight' }] }],
      outputMessage: {
        role: 'model',
        content: [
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
    makeToolSpan({
      spanId: 'flt-span-1',
      parentSpanId: 'turn-1',
      name: 'bookFlight',
      startTime: 210,
      endTime: 240,
      interrupt: { seatNeeded: true },
      status: { code: 2, message: 'ToolInterruptError' },
    }),
  ],
  { traceId: 'trace-int-r', startTime: 100, endTime: 300 }
);

/** Resume trace (`restart` with restarted `tool.v2` output and multipart content). */
export const MOCK_CROSS_TRACE_RESTART_RES: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'agent-2',
      name: 'travelAgent',
      sessionId: 'sess-restart',
      startTime: 400,
      endTime: 700,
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
    makeTurnSpan({
      spanId: 'turn-1-r',
      parentSpanId: 'agent-2',
      turn: 1,
      startTime: 405,
      endTime: 695,
    }),
    makeToolSpan({
      spanId: 'flt-span-2',
      parentSpanId: 'turn-1-r',
      name: 'bookFlight',
      startTime: 410,
      endTime: 500,
      resumed: { seat: '14C' },
      attributes: { 'genkit:metadata:subtype': 'tool.v2' },
      output: {
        output: { pnr: 'ABC123', seat: '14C' },
        content: [{ text: 'Boarding pass issued' }],
      },
    }),
    makeModelSpan({
      spanId: 'm2',
      parentSpanId: 'turn-1-r',
      startTime: 510,
      endTime: 650,
      messages: [
        {
          role: 'user',
          content: [{ text: 'Book flight' }],
          metadata: { _genkit_history: true },
        },
      ],
      outputMessage: {
        role: 'model',
        content: [{ text: 'Booked seat 14C.' }],
      },
    }),
  ],
  { traceId: 'trace-res-r', startTime: 400, endTime: 700 }
);

/** Nested subagent interrupt trace for cross-trace HITL pairing tests. */
export const MOCK_CROSS_TRACE_SUBAGENT_INT: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'coord-1',
      name: 'coordinator',
      startTime: 100,
      endTime: 300,
      output: { finishReason: 'interrupted' },
    }),
    makeModelSpan({
      spanId: 'coord-m1',
      parentSpanId: 'coord-1',
      startTime: 110,
      endTime: 150,
      messages: [{ role: 'user', content: [{ text: 'Delegate' }] }],
      outputMessage: {
        role: 'model',
        content: [
          {
            toolRequest: {
              ref: 'del-1',
              name: 'delegate_to_helper',
              input: {},
            },
          },
        ],
      },
    }),
    makeToolSpan({
      spanId: 'del-tool',
      parentSpanId: 'coord-1',
      name: 'delegate_to_helper',
      startTime: 160,
      endTime: 290,
    }),
    makeAgentSpan({
      spanId: 'sub-1',
      parentSpanId: 'del-tool',
      name: 'helper',
      startTime: 170,
      endTime: 280,
      output: { finishReason: 'interrupted' },
    }),
    makeModelSpan({
      spanId: 'sub-m1',
      parentSpanId: 'sub-1',
      startTime: 180,
      endTime: 250,
      messages: [{ role: 'user', content: [{ text: 'Need approval' }] }],
      outputMessage: {
        role: 'model',
        content: [
          {
            toolRequest: {
              ref: 'sub-approval-1',
              name: 'approveSub',
              input: { amount: 50 },
            },
            metadata: { interrupt: true },
          },
        ],
      },
    }),
  ],
  { traceId: 'trace-sub-int', startTime: 100, endTime: 300 }
);

/** Resume trace resolving `sub-approval-1` inside nested subagent `sub-1`. */
export const MOCK_CROSS_TRACE_SUBAGENT_RES: TraceData = makeTrace(
  [
    makeAgentSpan({
      spanId: 'coord-2',
      name: 'coordinator',
      startTime: 400,
      endTime: 600,
      input: {
        resume: {
          respond: [
            {
              toolResponse: {
                ref: 'sub-approval-1',
                name: 'approveSub',
                output: { approved: true },
              },
            },
          ],
        },
      },
      output: { finishReason: 'stop' },
    }),
    makeModelSpan({
      spanId: 'coord-m2',
      parentSpanId: 'coord-2',
      startTime: 450,
      endTime: 580,
      messages: [
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                ref: 'sub-approval-1',
                name: 'approveSub',
                output: { approved: true },
              },
            },
          ],
          metadata: { resumed: true },
        },
      ],
      outputMessage: {
        role: 'model',
        content: [{ text: 'Subagent approved.' }],
      },
    }),
  ],
  { traceId: 'trace-sub-res', startTime: 400, endTime: 600 }
);

/** Builds a minimal interrupted trace with one model span emitting an interrupted tool request. */
export function makeSimpleInterruptTrace(options: {
  traceId: string;
  agentSpanId: string;
  modelSpanId: string;
  toolName: string;
  ref?: string;
  input?: unknown;
  userText?: string;
  startTime: number;
  endTime: number;
}): TraceData {
  const {
    traceId,
    agentSpanId,
    modelSpanId,
    toolName,
    ref,
    input = {},
    userText = 'Request',
    startTime,
    endTime,
  } = options;
  return makeTrace(
    [
      makeAgentSpan({
        spanId: agentSpanId,
        name: 'agent',
        startTime,
        endTime,
        output: { finishReason: 'interrupted' },
      }),
      makeModelSpan({
        spanId: modelSpanId,
        parentSpanId: agentSpanId,
        startTime: startTime + 10,
        endTime: endTime - 10,
        messages: [{ role: 'user', content: [{ text: userText }] }],
        outputMessage: {
          role: 'model',
          content: [
            {
              toolRequest: {
                name: toolName,
                ...(ref ? { ref } : {}),
                input,
              },
              metadata: { interrupt: true },
            },
          ],
        },
      }),
    ],
    { traceId, startTime, endTime }
  );
}

/** Builds a minimal resume trace with optional `input.resume`, extra spans, and resumed tool messages. */
export function makeSimpleResumeTrace(options: {
  traceId: string;
  agentSpanId: string;
  modelSpanId: string;
  agentInput?: unknown;
  messages: MessageData[];
  outputText?: string;
  extraSpans?: SpanData[];
  startTime: number;
  endTime: number;
}): TraceData {
  const {
    traceId,
    agentSpanId,
    modelSpanId,
    agentInput,
    messages,
    outputText = 'Done.',
    extraSpans = [],
    startTime,
    endTime,
  } = options;
  return makeTrace(
    [
      makeAgentSpan({
        spanId: agentSpanId,
        name: 'agent',
        startTime,
        endTime,
        ...(agentInput !== undefined ? { input: agentInput } : {}),
        output: { finishReason: 'stop' },
      }),
      ...extraSpans,
      makeModelSpan({
        spanId: modelSpanId,
        parentSpanId: agentSpanId,
        startTime: startTime + 20,
        endTime: endTime - 10,
        messages,
        outputMessage: { role: 'model', content: [{ text: outputText }] },
      }),
    ],
    { traceId, startTime, endTime }
  );
}

/** Minimal PNG byte payload and data URL fixtures for ATIF media tests. */
export const MOCK_PNG_BYTES = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
export const MOCK_PNG_DATA_URL = `data:image/png;base64,${MOCK_PNG_BYTES.toString('base64')}`;
export const MOCK_PNG_SHA256 = createHash('sha256')
  .update(MOCK_PNG_BYTES)
  .digest('hex');

/** Minimal MP3 byte payload and data URL fixtures for ATIF media tests. */
export const MOCK_MP3_BYTES = Buffer.from([73, 68, 51, 3, 0, 0, 0, 0]);
export const MOCK_MP3_DATA_URL = `data:audio/mp3;base64,${MOCK_MP3_BYTES.toString('base64')}`;
export const MOCK_MP3_SHA256 = createHash('sha256')
  .update(MOCK_MP3_BYTES)
  .digest('hex');
