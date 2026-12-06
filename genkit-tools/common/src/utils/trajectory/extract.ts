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

import type { RuntimeError } from '../../types/error.js';
import {
  AgentFinishReasonSchema,
  type AgentFinishReason,
  type MessageData,
  type NestedSpanData,
  type Part,
  type SpanData,
  type ToolDefinition,
  type ToolRequestPart,
  type ToolResponsePart,
  type TraceData,
  type Trajectory,
  type TrajectoryAction,
  type TrajectoryBundle,
  type TrajectoryStatus,
  type TrajectoryStep,
} from '../../types/index.js';
import {
  aggregateUsage,
  cleanActionName,
  extractSessionIdFromTrace,
  extractSpanRuntimeError,
  extractTextFromParts,
  getModelOutputData,
  getSpanName,
  getSpanStatus,
  isAgentSpan,
  isModelSpan,
  isToolSpan,
  isTruthyAttr,
  normalizeParts,
  parseSpanJson,
  parseSpanObject,
  parseToolSpanResult,
  shortToolName,
  sortSpansChronologically,
  stackTraceSpans,
  type ParsedSpanInput,
  type ParsedSpanOutput,
} from '../trace.js';
import {
  collectScopeResumeDecisions,
  resolveInterruptResume,
  resolveToolInterrupt,
  takeMatchingByRefOrName,
  type ResumeDecision,
} from './interrupts.js';

const PROMPT_SPAN_TYPES: ReadonlySet<unknown> = new Set([
  'prompt',
  'promptTemplate',
]);

/**
 * Spans belonging to a single `Trajectory` (either the root trace/agent or an
 * individual nested `/agent/...` subagent), grouped by role during tree
 * traversal. Traversal stops at nested `/agent/...` boundaries so child
 * subagents are extracted into their own `Trajectory` entries.
 */
export interface TrajectorySpans {
  /** Maps each `spanId` in this trajectory to its parent span for ancestor/turn lookups. */
  parentMap: Map<string, NestedSpanData>;
  /** Model execution spans (`model` / `background-model`) in this trajectory. */
  modelSpans: NestedSpanData[];
  /** Tool execution spans (`tool` / `tool.v2`) in this trajectory. */
  toolSpans: NestedSpanData[];
  /** All spans belonging to this trajectory in traversal order. */
  scopeSpans: NestedSpanData[];
  /**
   * Maps each delegating tool `spanId` (or direct subagent `spanId` when invoked
   * without an enclosing tool span) to the delegated child `trajectoryId`.
   */
  subagentByToolSpanId: Map<string, string>;
}

/**
 * A `toolResponse` part extracted from `role: 'tool'` messages in model inputs,
 * used as a fallback output source and interrupt-resume signal when pairing an earlier `toolRequest`.
 */
export interface ToolResponseEntry {
  part: ToolResponsePart;
  /** True if metadata marks this response as fulfilling an interrupted tool request. */
  resumed?: boolean;
}

/** Shared mutable pairing state while projecting a trajectory. */
export interface ToolPairingContext {
  trajectorySpans: TrajectorySpans;
  claimedToolSpanIds: Set<string>;
  toolResponses: ToolResponseEntry[];
  resumeDecisions: ResumeDecision[];
}

/**
 * State for projecting a contiguous region of a trace's span tree into a
 * single `Trajectory` (starting at `rootSpan` and stopping at nested `/agent/`
 * boundaries, which become child entries in `TrajectoryBundle.trajectories`).
 */
interface TrajectoryExtractionState extends ToolPairingContext {
  traceId: string;
  emittedMessageSigs: Set<string>;
  spanStepCounts: Map<string, number>;
  steps: TrajectoryStep[];
  systemInstructions?: string;
}

/**
 * Checks whether a span and its entire descendant subtree should be excluded from trajectory projection.
 */
export function isExcludedFromTrajectory(span: SpanData): boolean {
  const attrs = span.attributes;
  return (
    isTruthyAttr(attrs?.['genkit:metadata:trajectory:exclude']) ||
    PROMPT_SPAN_TYPES.has(attrs?.['genkit:metadata:subtype']) ||
    PROMPT_SPAN_TYPES.has(attrs?.['genkit:type'])
  );
}

/** Resolves the 0-based `turnIndex` and enclosing `runTurn-<N>` span for a span. */
export function getTurnContext(
  span: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>
): { turnIndex: number; turnSpan?: NestedSpanData } {
  let curr: NestedSpanData | undefined = span;
  const visited = new Set<string>();
  while (curr) {
    if (visited.has(curr.spanId)) {
      break;
    }
    visited.add(curr.spanId);
    const match = /^runTurn-(\d+)$/.exec(cleanActionName(getSpanName(curr)));
    if (match) {
      return {
        turnIndex: Math.max(0, Number.parseInt(match[1], 10) - 1),
        turnSpan: curr,
      };
    }
    curr = parentMap.get(curr.spanId);
  }
  return { turnIndex: 0, turnSpan: undefined };
}

/**
 * Computes a deterministic signature for a message's role and non-metadata content
 * so repeated history messages can be deduplicated.
 */
export function messageSignature(msg?: MessageData): string {
  if (!msg) return '';
  const simplifiedParts = normalizeParts(msg.content).map(
    ({ metadata: _metadata, ...rest }) => rest
  );
  return `${msg.role ?? ''}:${JSON.stringify(simplifiedParts)}`;
}

/** Checks if a message is explicitly tagged as history in its metadata. */
export function isExplicitHistoryMessage(msg?: MessageData): boolean {
  const meta = msg?.metadata;
  return Boolean(meta?.['_genkit_history'] || meta?.['purpose'] === 'history');
}

/** Formats a fallback `actionId` when a `toolRequest` omits `ref`. */
function formatSyntheticActionId(spanId: string, index: number): string {
  return `${spanId}-action-${index + 1}`;
}

/** Returns true if `actionId` was synthesized by {@link formatSyntheticActionId} for `spanId`. */
export function isSyntheticActionId(
  actionId: string,
  spanId?: string
): boolean {
  return Boolean(spanId && actionId.startsWith(`${spanId}-action-`));
}

/**
 * Pre-collects unique `toolResponse` parts across span `input.messages` in a trajectory
 * (deduplicating repeated copies across cumulative multi-turn message histories)
 * so earlier `toolRequest` steps can look ahead and pair with their responses.
 */
export function collectToolResponses(
  inputs: ParsedSpanInput[]
): ToolResponseEntry[] {
  const responses: ToolResponseEntry[] = [];
  const seenKeys = new Set<string>();

  for (const input of inputs) {
    if (!input) continue;
    const messages =
      'messages' in input && input.messages
        ? input.messages
        : 'message' in input && input.message
          ? [input.message]
          : [];
    for (const msg of messages) {
      if (msg?.role !== 'tool' || !Array.isArray(msg.content)) continue;
      for (const part of msg.content) {
        if (!part?.toolResponse) continue;
        const key = `${part.toolResponse.ref || ''}:${part.toolResponse.name}:${JSON.stringify(part.toolResponse.output)}`;
        if (seenKeys.has(key)) continue;
        seenKeys.add(key);
        responses.push({
          part: part as ToolResponsePart,
          resumed: Boolean(
            part.metadata?.['interruptResponse'] ||
            (msg.metadata?.['resumed'] &&
              part.metadata?.['source'] !== 'pending')
          ),
        });
      }
    }
  }
  return responses;
}

function matchesToolSpanName(
  span: NestedSpanData,
  reqShortName: string,
  subagentByToolSpanId: ReadonlyMap<string, string>
): boolean {
  const tsName = shortToolName(getSpanName(span));
  if (tsName === reqShortName) return true;
  if (subagentByToolSpanId.has(span.spanId)) {
    const normTs = tsName.replace(/^delegate_to_/, '');
    const normReq = reqShortName.replace(/^delegate_to_/, '');
    return Boolean(normTs && normTs === normReq);
  }
  return false;
}

function claimMatchingToolSpan(
  reqShortName: string,
  modelSpan: NestedSpanData,
  nextModelSpan: NestedSpanData | undefined,
  turnIndex: number,
  ctx: ToolPairingContext
): NestedSpanData | undefined {
  const { toolSpans, subagentByToolSpanId, parentMap } = ctx.trajectorySpans;
  const unclaimed = toolSpans.filter(
    (ts) =>
      !ctx.claimedToolSpanIds.has(ts.spanId) &&
      ts.attributes?.['genkit:metadata:resumed'] === undefined
  );
  const exactMatched = unclaimed.filter(
    (ts) => shortToolName(getSpanName(ts)) === reqShortName
  );
  const subagentMatched = unclaimed.filter(
    (ts) =>
      shortToolName(getSpanName(ts)) !== reqShortName &&
      matchesToolSpanName(ts, reqShortName, subagentByToolSpanId)
  );

  const pickBest = (candidates: NestedSpanData[]) =>
    candidates.find(
      (ts) =>
        ts.startTime >= modelSpan.startTime &&
        (!nextModelSpan || ts.startTime <= nextModelSpan.startTime)
    ) ??
    candidates.find(
      (ts) => getTurnContext(ts, parentMap).turnIndex === turnIndex
    );

  const matched = pickBest(exactMatched) ?? pickBest(subagentMatched);
  if (matched) ctx.claimedToolSpanIds.add(matched.spanId);
  return matched;
}

function classifyToolAction(
  subtrajectoryId: string | undefined,
  isInterrupted: boolean,
  matchedSpan: NestedSpanData | undefined,
  matchedResp: ToolResponseEntry | undefined
): {
  type: TrajectoryAction['type'];
  status: TrajectoryStatus;
  error?: RuntimeError;
} {
  const type: TrajectoryAction['type'] = subtrajectoryId ? 'subagent' : 'tool';

  if (isInterrupted) return { type, status: 'interrupted' };
  if (matchedSpan && getSpanStatus(matchedSpan) === '✖') {
    return {
      type,
      status: 'error',
      error: extractSpanRuntimeError(matchedSpan, 'Tool execution failed'),
    };
  }
  if ((matchedSpan && !matchedSpan.endTime) || (!matchedSpan && !matchedResp)) {
    return { type, status: 'in-progress' };
  }
  return { type, status: 'success' };
}

function buildSingleToolAction(
  reqPart: ToolRequestPart,
  reqIdx: number,
  modelSpan: NestedSpanData,
  nextModelSpan: NestedSpanData | undefined,
  turnIndex: number,
  finishReason: string | undefined,
  ctx: ToolPairingContext
): TrajectoryAction {
  const req = reqPart.toolRequest;
  const reqShortName = shortToolName(req.name);
  const matchedSpan = claimMatchingToolSpan(
    reqShortName,
    modelSpan,
    nextModelSpan,
    turnIndex,
    ctx
  );
  const matchedResp = takeMatchingByRefOrName(
    ctx.toolResponses,
    req.ref,
    reqShortName,
    (r) => r.part.toolResponse.ref,
    (r) => r.part.toolResponse.name
  );

  const spanInput = parseSpanJson(matchedSpan?.attributes?.['genkit:input']);
  const spanResult = parseToolSpanResult(matchedSpan);
  const input = req.input !== undefined ? req.input : spanInput;
  let output =
    spanResult.output !== undefined
      ? spanResult.output
      : matchedResp?.part.toolResponse.output;
  const respContent = Array.isArray(matchedResp?.part.toolResponse.content)
    ? normalizeParts(matchedResp.part.toolResponse.content)
    : undefined;
  let content =
    spanResult.content ??
    (respContent && respContent.length > 0 ? respContent : undefined);

  const rawErr = matchedSpan?.attributes?.['genkit:error'];
  const errAttr =
    (typeof rawErr === 'string' ? rawErr : undefined) ||
    matchedSpan?.status?.message;
  const { isInterrupted, interrupt } = resolveToolInterrupt({
    reqPart,
    modelSpan,
    parentMap: ctx.trajectorySpans.parentMap,
    matchedToolSpan: matchedSpan,
    toolSpanErrAttr: errAttr,
    finishReason,
    actionOutput: matchedResp?.resumed ? undefined : output,
  });

  const subtrajectoryId = matchedSpan
    ? ctx.trajectorySpans.subagentByToolSpanId.get(matchedSpan.spanId)
    : undefined;
  const { type, status, error } = classifyToolAction(
    subtrajectoryId,
    isInterrupted,
    matchedSpan,
    matchedResp
  );

  let resume: TrajectoryAction['resume'] | undefined;
  if (isInterrupted) {
    const resolved = resolveInterruptResume({
      reqRef: req.ref,
      reqShortName,
      resumeDecisions: ctx.resumeDecisions,
      toolSpans: ctx.trajectorySpans.toolSpans,
      claimedToolSpanIds: ctx.claimedToolSpanIds,
      actionOutput: output,
      actionContent: content,
      afterTimestamp: modelSpan.startTime,
    });
    resume = resolved.resumeInfo;
    output = resolved.resolvedOutput;
    content = resolved.resolvedContent;
    if (resolved.restartedSpan) {
      const restarted = parseToolSpanResult(resolved.restartedSpan);
      output ??= restarted.output;
      content ??= restarted.content;
    }
  }

  const startTime = matchedSpan?.startTime;
  const endTime = matchedSpan?.endTime || undefined;

  return {
    actionId: req.ref || formatSyntheticActionId(modelSpan.spanId, reqIdx),
    ...(matchedSpan ? { spanId: matchedSpan.spanId } : {}),
    name: req.name,
    type,
    status,
    ...(input !== undefined ? { input } : {}),
    ...(output !== undefined ? { output } : {}),
    ...(content ? { content } : {}),
    ...(error ? { error } : {}),
    ...(startTime !== undefined ? { startTime } : {}),
    ...(endTime !== undefined ? { endTime } : {}),
    ...(subtrajectoryId ? { subtrajectoryId } : {}),
    ...(interrupt !== undefined ? { interrupt } : {}),
    ...(resume ? { resume } : {}),
  };
}

/** Pairs all `toolRequest` parts of a model step into `TrajectoryAction` records. */
export function pairStepToolActions(
  toolRequestParts: ToolRequestPart[],
  modelSpan: NestedSpanData,
  nextModelSpan: NestedSpanData | undefined,
  turnIndex: number,
  finishReason: string | undefined,
  ctx: ToolPairingContext
): TrajectoryAction[] {
  if (!Array.isArray(toolRequestParts)) return [];
  return toolRequestParts
    .map((part, idx) => {
      if (!part?.toolRequest) return null;
      return buildSingleToolAction(
        part,
        idx,
        modelSpan,
        nextModelSpan,
        turnIndex,
        finishReason,
        ctx
      );
    })
    .filter((action): action is TrajectoryAction => action !== null);
}

function nextStepId(spanId: string, state: TrajectoryExtractionState): string {
  const count = (state.spanStepCounts.get(spanId) ?? 0) + 1;
  state.spanStepCounts.set(spanId, count);
  return `${spanId}-${count}`;
}

function findEnclosingToolSpan(
  span: NestedSpanData,
  rootSpan: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>
): NestedSpanData | undefined {
  let curr = parentMap.get(span.spanId);
  while (curr && curr.spanId !== rootSpan.spanId) {
    if (isToolSpan(curr)) return curr;
    curr = parentMap.get(curr.spanId);
  }
  return undefined;
}

interface TrajectoryWalkContext {
  trace: TraceData;
  rootSpan: NestedSpanData;
  trajectoryId: string;
  trajectories: Map<string, Trajectory>;
  trajectorySpans: TrajectorySpans;
}

function collectSpanIntoTrajectory(
  node: NestedSpanData,
  ctx: TrajectoryWalkContext
): void {
  const { trace, rootSpan, trajectoryId, trajectories, trajectorySpans } = ctx;
  const isRootNode = node.spanId === rootSpan.spanId;

  if (!isRootNode && isAgentSpan(node)) {
    const enclosingTool = findEnclosingToolSpan(
      node,
      rootSpan,
      trajectorySpans.parentMap
    );
    if (enclosingTool) {
      trajectorySpans.subagentByToolSpanId.set(
        enclosingTool.spanId,
        node.spanId
      );
    } else {
      trajectorySpans.toolSpans.push(node);
      trajectorySpans.subagentByToolSpanId.set(node.spanId, node.spanId);
    }
    trajectories.set(
      node.spanId,
      buildTrajectory(trace, node, node.spanId, trajectories, trajectoryId)
    );
    return;
  }

  trajectorySpans.scopeSpans.push(node);
  if (isModelSpan(node)) {
    trajectorySpans.modelSpans.push(node);
  } else if (isToolSpan(node) && !isRootNode) {
    trajectorySpans.toolSpans.push(node);
  }

  for (const child of node.spans || []) {
    trajectorySpans.parentMap.set(child.spanId, node);
    collectSpanIntoTrajectory(child, ctx);
  }
}

/**
 * Walks `rootSpan` to collect model/tool spans for this trajectory while
 * splitting nested subagent boundaries into child trajectories.
 */
function collectTrajectorySpans(
  trace: TraceData,
  rootSpan: NestedSpanData,
  trajectoryId: string,
  trajectories: Map<string, Trajectory>
): TrajectorySpans {
  const trajectorySpans: TrajectorySpans = {
    parentMap: new Map<string, NestedSpanData>(),
    modelSpans: [],
    toolSpans: [],
    scopeSpans: [],
    subagentByToolSpanId: new Map<string, string>(),
  };

  collectSpanIntoTrajectory(rootSpan, {
    trace,
    rootSpan,
    trajectoryId,
    trajectories,
    trajectorySpans,
  });
  sortSpansChronologically(trajectorySpans.modelSpans);
  sortSpansChronologically(trajectorySpans.toolSpans);
  sortSpansChronologically(trajectorySpans.scopeSpans);

  return trajectorySpans;
}

function resolveAgentName(rootSpan: NestedSpanData): string | undefined {
  if (isModelSpan(rootSpan) && !isAgentSpan(rootSpan)) return undefined;
  return cleanActionName(getSpanName(rootSpan)) || undefined;
}

function parseTrajectoryInputs(spans: NestedSpanData[]): ParsedSpanInput[] {
  return spans
    .map((s) =>
      parseSpanObject<ParsedSpanInput>(s.attributes?.['genkit:input'])
    )
    .filter((i): i is ParsedSpanInput => Boolean(i && typeof i === 'object'));
}

function collectTrajectoryTools(inputs: ParsedSpanInput[]): ToolDefinition[] {
  const toolsByName = new Map<string, ToolDefinition>();
  for (const input of inputs) {
    if (!('tools' in input) || !Array.isArray(input.tools)) continue;
    for (const t of input.tools) {
      if (!t || typeof t !== 'object' || typeof t.name !== 'string') continue;
      if (!toolsByName.has(t.name)) {
        toolsByName.set(t.name, {
          name: t.name,
          description: typeof t.description === 'string' ? t.description : '',
          ...(t.key ? { key: t.key } : {}),
          ...(t.inputSchema ? { inputSchema: t.inputSchema } : {}),
          ...(t.outputSchema ? { outputSchema: t.outputSchema } : {}),
          ...(t.metadata ? { metadata: t.metadata } : {}),
        });
      }
    }
  }
  return Array.from(toolsByName.values());
}

function extractInitialSystemInstructions(
  messages: MessageData[]
): string | undefined {
  for (const msg of messages) {
    if (!msg?.content) continue;
    if (
      msg.role === 'system' ||
      (msg.metadata?.['agentPreamble'] && msg.role !== 'user')
    ) {
      const text = extractTextFromParts(normalizeParts(msg.content));
      if (text) return text;
    }
  }
  return undefined;
}

function tryAppendMessageStep(
  msg: MessageData,
  msgIndex: number,
  turnIndex: number,
  spanId: string,
  timestamp: number,
  state: TrajectoryExtractionState
): void {
  if (!msg || (msg.role !== 'user' && msg.role !== 'system')) return;
  if (isExplicitHistoryMessage(msg)) return;

  const parts = normalizeParts(msg.content).filter(
    (p) => !p.toolRequest && !p.toolResponse
  );
  if (parts.length === 0) return;

  const sig = `${turnIndex}:${msgIndex}:${messageSignature(msg)}`;
  if (state.emittedMessageSigs.has(sig)) return;
  state.emittedMessageSigs.add(sig);

  const stepNumber = state.steps.length + 1;
  state.steps.push({
    stepId: nextStepId(spanId, state),
    stepNumber,
    traceId: state.traceId,
    spanId,
    turnIndex,
    source: msg.role === 'system' ? 'system' : 'user',
    startTime: timestamp,
    endTime: timestamp,
    content: parts,
    actions: [],
  });
}

function appendNewInputSteps(
  messages: MessageData[],
  turnIndex: number,
  sourceSpanId: string,
  timestamp: number,
  state: TrajectoryExtractionState
): void {
  let lastModelOrToolIdx = -1;
  for (let i = 0; i < messages.length; i++) {
    const role = messages[i]?.role;
    if (role === 'model' || role === 'tool') lastModelOrToolIdx = i;
  }

  const startIdx = lastModelOrToolIdx + 1;
  const newMessages = messages.slice(startIdx);
  const hasUserMsg = newMessages.some(
    (m) => m?.role === 'user' && !isExplicitHistoryMessage(m)
  );

  for (let i = startIdx; i < messages.length; i++) {
    const msg = messages[i];
    if (msg?.metadata?.['agentPreamble'] && msg?.role === 'system') continue;
    if (msg?.role === 'system' && state.steps.length === 0 && hasUserMsg) {
      continue;
    }
    tryAppendMessageStep(msg, i, turnIndex, sourceSpanId, timestamp, state);
  }
}

function appendFallbackInputSteps(state: TrajectoryExtractionState): void {
  const { trajectorySpans } = state;
  for (const span of trajectorySpans.scopeSpans) {
    const { turnIndex } = getTurnContext(span, trajectorySpans.parentMap);
    const input = parseSpanObject<ParsedSpanInput>(
      span.attributes?.['genkit:input']
    );
    const messages =
      input && 'message' in input && input.message
        ? [input.message]
        : input && 'messages' in input && Array.isArray(input.messages)
          ? input.messages
          : [];
    for (let i = 0; i < messages.length; i++) {
      tryAppendMessageStep(
        messages[i],
        i,
        turnIndex,
        span.spanId,
        span.startTime,
        state
      );
    }
  }
}

function resolveTrajectoryOutcome(
  scopeRoot: NestedSpanData,
  steps: TrajectoryStep[]
): {
  status: TrajectoryStatus;
  finishReason?: AgentFinishReason;
  error?: RuntimeError;
} {
  const scopeOut = parseSpanObject<ParsedSpanOutput>(
    scopeRoot.attributes?.['genkit:output']
  );
  const scopeError = extractSpanRuntimeError(
    scopeRoot,
    'Trajectory execution failed',
    scopeOut
  );
  const parsedFinish = AgentFinishReasonSchema.safeParse(
    scopeOut?.finishReason
  );
  const scopeFinish = parsedFinish.success ? parsedFinish.data : undefined;

  if (scopeError || scopeFinish === 'failed') {
    return {
      status: 'error',
      finishReason: scopeFinish === 'aborted' ? 'aborted' : 'failed',
      ...(scopeError ? { error: scopeError } : {}),
    };
  }
  if (scopeFinish === 'aborted') {
    return { status: 'error', finishReason: 'aborted' };
  }
  const lastStep = steps.at(-1);
  if (
    scopeFinish === 'interrupted' ||
    (!scopeFinish &&
      (lastStep?.finishReason === 'interrupted' ||
        steps.some((s) =>
          s.actions.some((a) => a.status === 'interrupted' && !a.resume)
        )))
  ) {
    return { status: 'interrupted', finishReason: 'interrupted' };
  }
  if (!scopeRoot.endTime || scopeFinish === 'detached') {
    return {
      status: 'in-progress',
      ...(scopeFinish ? { finishReason: scopeFinish } : {}),
    };
  }

  if (lastStep?.finishReason === 'failed' || lastStep?.error) {
    return {
      status: 'error',
      finishReason: 'failed',
      ...(lastStep.error ? { error: lastStep.error } : {}),
    };
  }
  if (lastStep?.finishReason === 'aborted') {
    return { status: 'error', finishReason: 'aborted' };
  }
  if (steps.some((s) => s.actions.some((a) => a.status === 'in-progress'))) {
    return {
      status: 'in-progress',
      ...(scopeFinish ? { finishReason: scopeFinish } : {}),
    };
  }

  const resolvedFinish = scopeFinish ?? lastStep?.finishReason;
  return {
    status: 'success',
    ...(resolvedFinish ? { finishReason: resolvedFinish } : {}),
  };
}

function splitModelOutputParts(content: unknown): {
  contentParts: Part[];
  toolRequestParts: ToolRequestPart[];
} {
  const contentParts: Part[] = [];
  const toolRequestParts: ToolRequestPart[] = [];
  for (const part of normalizeParts(content)) {
    if (part.toolRequest) {
      toolRequestParts.push(part as ToolRequestPart);
    } else if (!part.toolResponse) {
      contentParts.push(part);
    }
  }
  return { contentParts, toolRequestParts };
}

function appendModelStep(
  modelSpan: NestedSpanData,
  nextModelSpan: NestedSpanData | undefined,
  state: TrajectoryExtractionState
): void {
  const { turnIndex, turnSpan } = getTurnContext(
    modelSpan,
    state.trajectorySpans.parentMap
  );
  const input = parseSpanObject<ParsedSpanInput>(
    modelSpan.attributes?.['genkit:input']
  );
  const messages =
    input && 'messages' in input && Array.isArray(input.messages)
      ? input.messages
      : [];

  state.systemInstructions ??= extractInitialSystemInstructions(messages);
  appendNewInputSteps(
    messages,
    turnIndex,
    turnSpan?.spanId || modelSpan.spanId,
    modelSpan.startTime,
    state
  );

  const { message, finishReason, usage, error } = getModelOutputData(modelSpan);
  const { contentParts, toolRequestParts } = splitModelOutputParts(
    message?.content
  );
  const actions = pairStepToolActions(
    toolRequestParts,
    modelSpan,
    nextModelSpan,
    turnIndex,
    finishReason,
    state
  );

  const startTime = modelSpan.startTime;
  const endTime = Math.max(
    modelSpan.endTime || startTime,
    ...actions.map((a) => a.endTime ?? 0)
  );
  const model = cleanActionName(getSpanName(modelSpan));
  const stepNumber = state.steps.length + 1;

  const isStepInterrupted =
    actions.some(
      (a) => a.status === 'interrupted' || a.interrupt !== undefined
    ) || finishReason === 'interrupted';

  const stepFinishReason = isStepInterrupted ? 'interrupted' : finishReason;

  state.steps.push({
    stepId: nextStepId(modelSpan.spanId, state),
    stepNumber,
    traceId: state.traceId,
    spanId: modelSpan.spanId,
    turnIndex,
    source: 'agent',
    startTime,
    endTime,
    ...(model ? { model } : {}),
    content: contentParts,
    actions,
    ...(stepFinishReason ? { finishReason: stepFinishReason } : {}),
    ...(error ? { error } : {}),
    ...(usage ? { usage } : {}),
  });
}

function buildTrajectory(
  trace: TraceData,
  rootSpan: NestedSpanData,
  trajectoryId: string,
  trajectories: Map<string, Trajectory>,
  parentTrajectoryId?: string
): Trajectory {
  const trajectorySpans = collectTrajectorySpans(
    trace,
    rootSpan,
    trajectoryId,
    trajectories
  );
  const parsedInputs = parseTrajectoryInputs(
    trajectorySpans.scopeSpans.filter((s) => !isToolSpan(s))
  );
  const state: TrajectoryExtractionState = {
    traceId: trace.traceId,
    trajectorySpans,
    claimedToolSpanIds: new Set<string>(),
    toolResponses: collectToolResponses(parsedInputs),
    resumeDecisions: collectScopeResumeDecisions(parsedInputs),
    emittedMessageSigs: new Set<string>(),
    spanStepCounts: new Map<string, number>(),
    steps: [],
  };

  for (let i = 0; i < trajectorySpans.modelSpans.length; i++) {
    appendModelStep(
      trajectorySpans.modelSpans[i],
      trajectorySpans.modelSpans[i + 1],
      state
    );
  }
  if (trajectorySpans.modelSpans.length === 0) appendFallbackInputSteps(state);

  const agentName = resolveAgentName(rootSpan);
  const usage = aggregateUsage(state.steps.map((s) => s.usage));
  const startTime =
    rootSpan.startTime ||
    (state.steps.length > 0
      ? state.steps[0].startTime
      : (trace.startTime ?? 0));
  const endTime = Math.max(
    rootSpan.endTime || 0,
    ...state.steps.map((s) => s.endTime),
    startTime
  );
  const { status, finishReason, error } = resolveTrajectoryOutcome(
    rootSpan,
    state.steps
  );

  return {
    trajectoryId,
    ...(parentTrajectoryId ? { parentTrajectoryId } : {}),
    ...(agentName ? { agentName } : {}),
    status,
    ...(finishReason ? { finishReason } : {}),
    ...(error ? { error } : {}),
    ...(state.systemInstructions
      ? { systemInstructions: state.systemInstructions }
      : {}),
    tools: collectTrajectoryTools(parsedInputs),
    steps: state.steps,
    ...(usage ? { usage } : {}),
    startTime,
    endTime,
  };
}

/** Extracts a TrajectoryBundle from a single TraceData object. */
export function extractTrajectoryFromTrace(trace: TraceData): TrajectoryBundle {
  if (!trace) {
    return {
      rootTrajectoryId: 'root',
      trajectories: {
        root: {
          trajectoryId: 'root',
          status: 'success',
          tools: [],
          steps: [],
          startTime: 0,
          endTime: 0,
        },
      },
    };
  }
  const rootId = trace.traceId || 'root';
  const sessionId = extractSessionIdFromTrace(trace);
  const prunedRoot = stackTraceSpans(trace, {
    exclude: isExcludedFromTrajectory,
  });

  const trajectories = new Map<string, Trajectory>();
  if (prunedRoot) {
    trajectories.set(
      rootId,
      buildTrajectory(trace, prunedRoot, rootId, trajectories)
    );
  } else {
    trajectories.set(rootId, {
      trajectoryId: rootId,
      status: 'success',
      tools: [],
      steps: [],
      startTime: trace.startTime ?? 0,
      endTime: trace.endTime ?? 0,
    });
  }

  return {
    rootTrajectoryId: rootId,
    ...(sessionId ? { sessionId } : {}),
    trajectories: Object.fromEntries(trajectories),
  };
}
