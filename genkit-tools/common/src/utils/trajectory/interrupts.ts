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
  MessageData,
  NestedSpanData,
  Part,
  ToolRequestPart,
  TraceData,
  Trajectory,
  TrajectoryAction,
  TrajectoryBundle,
  TrajectoryStep,
} from '../../types/index.js';
import {
  getSpanName,
  getSpanStatus,
  isToolSpan,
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

/** A user/caller decision resuming an interrupted tool request (`respond` or `restart`). */
export interface ResumeDecision {
  name: string;
  ref?: string;
  strategy: 'respond' | 'restart';
  payload?: unknown;
  output?: unknown;
  content?: Part[];
}

/**
 * Returns true if neither side specifies a conflicting tool call reference ID,
 * preventing name-based fallbacks from pairing mismatched parallel calls.
 */
export function hasCompatibleRef(
  reqRef?: string,
  candidateRef?: string
): boolean {
  return !reqRef || !candidateRef || reqRef === candidateRef;
}

/**
 * Removes and returns the first item matching `reqRef` by exact ref, or falling back
 * to a compatible ref with matching short tool name.
 */
export function takeMatchingByRefOrName<T>(
  items: T[],
  reqRef: string | undefined,
  reqShortName: string,
  getRef: (item: T) => string | undefined,
  getName: (item: T) => string
): T | undefined {
  let idx = reqRef ? items.findIndex((item) => getRef(item) === reqRef) : -1;
  if (idx < 0) {
    idx = items.findIndex(
      (item) =>
        hasCompatibleRef(reqRef, getRef(item)) &&
        shortToolName(getName(item)) === reqShortName
    );
  }
  return idx >= 0 ? items.splice(idx, 1)[0] : undefined;
}

function toRespondDecision(part?: Part): ResumeDecision | undefined {
  const tr = part?.toolResponse;
  if (!tr || typeof tr.name !== 'string') return undefined;
  const content = Array.isArray(tr.content)
    ? normalizeParts(tr.content)
    : undefined;
  return {
    name: tr.name,
    ref: tr.ref,
    strategy: 'respond',
    payload: tr.output,
    output: tr.output,
    ...(content && content.length > 0 ? { content } : {}),
  };
}

function toRestartDecision(
  part?: Part,
  fallbackToInput = false
): ResumeDecision | undefined {
  const tr = part?.toolRequest;
  if (!tr || typeof tr.name !== 'string') return undefined;
  const resumedMeta = part?.metadata?.['resumed'];
  if (!fallbackToInput && resumedMeta === undefined) return undefined;
  return {
    name: tr.name,
    ref: tr.ref,
    strategy: 'restart',
    payload: resumedMeta ?? tr.input,
  };
}

/** Extracts resume decisions from an `AgentInput` or `GenerateActionOptions` input object. */
export function extractResumeDecisionsFromInput(
  input?: ParsedSpanInput
): ResumeDecision[] {
  const resume = input && 'resume' in input ? input.resume : undefined;
  if (!resume || typeof resume !== 'object') return [];
  const decisions: ResumeDecision[] = [];
  if (Array.isArray(resume.respond)) {
    for (const part of resume.respond) {
      const dec = toRespondDecision(part);
      if (dec) decisions.push(dec);
    }
  }
  if (Array.isArray(resume.restart)) {
    for (const part of resume.restart) {
      const dec = toRestartDecision(part, true);
      if (dec) decisions.push(dec);
    }
  }
  return decisions;
}

function extractMessageResumeDecisions(messages?: MessageData[]): {
  explicit: ResumeDecision[];
  resumedToolFallbacks: ResumeDecision[];
} {
  if (!Array.isArray(messages)) {
    return { explicit: [], resumedToolFallbacks: [] };
  }
  const explicit: ResumeDecision[] = [];
  const resumedToolFallbacks: ResumeDecision[] = [];
  for (const msg of messages) {
    if (!Array.isArray(msg?.content)) continue;
    const isResumedToolMsg =
      msg.role === 'tool' && Boolean(msg.metadata?.['resumed']);
    for (const part of msg.content) {
      if (part?.metadata?.['source'] === 'pending') continue;
      if (msg.role === 'tool' && part?.metadata?.['interruptResponse']) {
        const dec = toRespondDecision(part);
        if (dec) explicit.push(dec);
      } else if (isResumedToolMsg) {
        const dec = toRespondDecision(part);
        if (dec) resumedToolFallbacks.push(dec);
      } else if (msg.role === 'model') {
        const dec = toRestartDecision(part);
        if (dec) explicit.push(dec);
      }
    }
  }
  return { explicit, resumedToolFallbacks };
}

/** Collects deduplicated HITL resume decisions across parsed span inputs in a scope. */
export function collectScopeResumeDecisions(
  inputs: ParsedSpanInput[]
): ResumeDecision[] {
  const decisions: ResumeDecision[] = [];
  const seenKeys = new Set<string>();
  const fallbacks: ResumeDecision[] = [];

  const pushUnique = (dec: ResumeDecision) => {
    const key = `${dec.strategy}:${dec.ref || ''}:${shortToolName(dec.name)}:${JSON.stringify(dec.payload)}`;
    if (!seenKeys.has(key)) {
      seenKeys.add(key);
      decisions.push(dec);
    }
  };

  for (const input of inputs) {
    if (!input) continue;
    for (const dec of extractResumeDecisionsFromInput(input)) {
      pushUnique(dec);
    }
    const msgDecisions = extractMessageResumeDecisions(
      'messages' in input ? input.messages : undefined
    );
    for (const dec of msgDecisions.explicit) {
      pushUnique(dec);
    }
    fallbacks.push(...msgDecisions.resumedToolFallbacks);
  }

  for (const fb of fallbacks) {
    const fbName = shortToolName(fb.name);
    const alreadyCovered = decisions.some((d) =>
      fb.ref && d.ref ? d.ref === fb.ref : shortToolName(d.name) === fbName
    );
    if (!alreadyCovered) {
      pushUnique(fb);
    }
  }
  return decisions;
}

function findInAncestors<T>(
  span: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>,
  mapper: (out: ParsedSpanOutput) => T | undefined
): T | undefined {
  let curr = parentMap.get(span.spanId);
  const visited = new Set<string>();
  while (curr && !visited.has(curr.spanId)) {
    visited.add(curr.spanId);
    const out = parseSpanObject<ParsedSpanOutput>(
      curr.attributes?.['genkit:output']
    );
    if (out) {
      const match = mapper(out);
      if (match !== undefined) return match;
    }
    curr = parentMap.get(curr.spanId);
  }
  return undefined;
}

/** Checks whether an enclosing generate/turn span reported `finishReason === 'interrupted'`. */
export function isEnclosingTurnInterrupted(
  span: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>
): boolean {
  return (
    findInAncestors(span, parentMap, (out) =>
      out.finishReason !== undefined
        ? out.finishReason === 'interrupted'
        : undefined
    ) ?? false
  );
}

function findEnclosingInterruptMetadata(
  span: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>,
  toolName: string,
  ref?: string
): unknown {
  const result = findInAncestors<{ metadata: unknown }>(
    span,
    parentMap,
    (out) => {
      const msg = out.message ?? out.candidates?.[0]?.message;
      if (Array.isArray(msg?.content)) {
        const matchedPart = msg.content.find(
          (p) =>
            p?.toolRequest?.name === toolName &&
            (ref === undefined || p.toolRequest.ref === ref) &&
            p.metadata?.['interrupt'] !== undefined
        );
        if (matchedPart) {
          return { metadata: matchedPart.metadata?.['interrupt'] };
        }
      }
      if (
        out.finishReason !== undefined &&
        out.finishReason !== 'interrupted'
      ) {
        return { metadata: undefined };
      }
      return undefined;
    }
  );
  return result?.metadata;
}

/**
 * Determines whether a tool request triggered a human-in-the-loop (HITL) interrupt
 * and resolves the interrupt metadata payload when present.
 */
export function resolveToolInterrupt(params: {
  reqPart: ToolRequestPart;
  modelSpan: NestedSpanData;
  parentMap: ReadonlyMap<string, NestedSpanData>;
  matchedToolSpan: NestedSpanData | undefined;
  toolSpanErrAttr: string | undefined;
  finishReason: string | undefined;
  actionOutput: unknown;
}): { isInterrupted: boolean; interrupt?: unknown } {
  const {
    reqPart,
    modelSpan,
    parentMap,
    matchedToolSpan,
    toolSpanErrAttr,
    finishReason,
    actionOutput,
  } = params;
  const req = reqPart.toolRequest;

  const partMeta =
    reqPart.metadata?.['interrupt'] ?? reqPart.metadata?.['resolvedInterrupt'];
  if (partMeta !== undefined) {
    return { isInterrupted: true, interrupt: partMeta };
  }

  const spanInterruptAttr = parseSpanJson(
    matchedToolSpan?.attributes?.['genkit:metadata:interrupt']
  );
  if (spanInterruptAttr !== undefined) {
    return { isInterrupted: true, interrupt: spanInterruptAttr };
  }

  if (toolSpanErrAttr?.includes('ToolInterruptError')) {
    return { isInterrupted: true, interrupt: true };
  }

  const enclosingMeta = findEnclosingInterruptMetadata(
    modelSpan,
    parentMap,
    req.name,
    req.ref
  );
  if (enclosingMeta !== undefined) {
    return { isInterrupted: true, interrupt: enclosingMeta };
  }

  const turnInterrupted =
    finishReason === 'interrupted' ||
    isEnclosingTurnInterrupted(modelSpan, parentMap);
  const inferred =
    turnInterrupted &&
    (actionOutput === undefined ||
      (matchedToolSpan !== undefined &&
        getSpanStatus(matchedToolSpan) === '✖'));
  return inferred
    ? { isInterrupted: true, interrupt: true }
    : { isInterrupted: false };
}

/** Claims the first unclaimed restarted tool span matching `reqShortName` (preferring spans at or after `afterTimestamp`). */
export function claimRestartedToolSpan(
  reqShortName: string,
  toolSpans: NestedSpanData[],
  claimedToolSpanIds: Set<string>,
  afterTimestamp?: number
): NestedSpanData | undefined {
  const candidates = toolSpans.filter(
    (ts) =>
      !claimedToolSpanIds.has(ts.spanId) &&
      ts.attributes?.['genkit:metadata:resumed'] !== undefined &&
      shortToolName(getSpanName(ts)) === reqShortName
  );
  const restartedSpan =
    (afterTimestamp !== undefined
      ? candidates.find((ts) => ts.startTime >= afterTimestamp)
      : undefined) ?? candidates[0];
  if (restartedSpan) {
    claimedToolSpanIds.add(restartedSpan.spanId);
  }
  return restartedSpan;
}

/** Pairs an interrupted action with a `ResumeDecision` (and restarted tool span if applicable). */
export function resolveInterruptResume(params: {
  reqRef: string | undefined;
  reqShortName: string;
  resumeDecisions: ResumeDecision[];
  toolSpans: NestedSpanData[];
  claimedToolSpanIds: Set<string>;
  actionOutput: unknown;
  actionContent: Part[] | undefined;
  afterTimestamp?: number;
}): {
  resumeInfo?: TrajectoryAction['resume'];
  resolvedOutput: unknown;
  resolvedContent?: Part[];
  restartedSpan?: NestedSpanData;
} {
  const {
    reqRef,
    reqShortName,
    resumeDecisions,
    toolSpans,
    claimedToolSpanIds,
    afterTimestamp,
  } = params;
  let resolvedOutput = params.actionOutput;
  let resolvedContent = params.actionContent;

  const decision = takeMatchingByRefOrName(
    resumeDecisions,
    reqRef,
    reqShortName,
    (d) => d.ref,
    (d) => d.name
  );
  if (!decision) return { resolvedOutput, resolvedContent };

  resolvedOutput ??= decision.output;
  resolvedContent ??= decision.content;
  const restartedSpan =
    decision.strategy === 'restart'
      ? claimRestartedToolSpan(
          reqShortName,
          toolSpans,
          claimedToolSpanIds,
          afterTimestamp
        )
      : undefined;

  return {
    resolvedOutput,
    ...(resolvedContent ? { resolvedContent } : {}),
    ...(restartedSpan ? { restartedSpan } : {}),
    resumeInfo: {
      strategy: decision.strategy,
      ...(decision.payload !== undefined ? { payload: decision.payload } : {}),
    },
  };
}

/** Options for {@link pairCrossTraceInterruptResumes}. */
export interface CrossTraceResumeOptions {
  /** Predicate to exclude spans (and their subtrees) when scanning traces for resume decisions. */
  exclude?: (span: NestedSpanData) => boolean;
  /** Checks whether an `actionId` was synthesized when the original `toolRequest` omitted `ref`. */
  isSyntheticActionId: (actionId: string, spanId?: string) => boolean;
}

interface TraceResumeContext {
  resumeDecisions: ResumeDecision[];
  restartedToolSpans: NestedSpanData[];
  claimedToolSpanIds: Set<string>;
}

function collectPrunedTraceSpans(
  trace: TraceData,
  exclude?: (span: NestedSpanData) => boolean
): NestedSpanData[] {
  const prunedRoot = stackTraceSpans(trace, exclude ? { exclude } : undefined);
  if (!prunedRoot) return [];
  const spans: NestedSpanData[] = [];
  const walk = (node: NestedSpanData) => {
    spans.push(node);
    for (const child of node.spans ?? []) {
      walk(child);
    }
  };
  walk(prunedRoot);
  sortSpansChronologically(spans);
  return spans;
}

function extractTraceResumeContext(
  trace: TraceData,
  exclude?: (span: NestedSpanData) => boolean
): TraceResumeContext | undefined {
  const spans = collectPrunedTraceSpans(trace, exclude);
  const inputs = spans
    .filter((s) => !isToolSpan(s))
    .map((s) =>
      parseSpanObject<ParsedSpanInput>(s.attributes?.['genkit:input'])
    )
    .filter((i): i is ParsedSpanInput => i !== undefined);
  const resumeDecisions = collectScopeResumeDecisions(inputs);
  if (resumeDecisions.length === 0) return undefined;

  const restartedToolSpans = spans.filter(
    (s) =>
      isToolSpan(s) && s.attributes?.['genkit:metadata:resumed'] !== undefined
  );
  return {
    resumeDecisions,
    restartedToolSpans,
    claimedToolSpanIds: new Set<string>(),
  };
}

function getActionRef(
  action: TrajectoryAction,
  step: TrajectoryStep,
  isSyntheticActionId: (actionId: string, spanId?: string) => boolean
): string | undefined {
  return isSyntheticActionId(action.actionId, step.spanId)
    ? undefined
    : action.actionId;
}

function serializePayload(payload: unknown): string | undefined {
  return payload !== undefined ? JSON.stringify(payload) : undefined;
}

function consumeResolvedResumes(
  traceId: string,
  traceIdx: number,
  traceOrder: ReadonlyMap<string, number>,
  trajectories: Record<string, Trajectory>,
  ctx: TraceResumeContext,
  isSyntheticActionId: (actionId: string, spanId?: string) => boolean
): void {
  // First remove stale historical decisions carried in cumulative message history
  // whose explicit `ref` was already resumed in an earlier trace.
  for (const traj of Object.values(trajectories)) {
    for (const step of traj.steps) {
      const stepOrder = step.traceId
        ? (traceOrder.get(step.traceId) ?? -1)
        : -1;
      if (stepOrder < 0 || stepOrder >= traceIdx) continue;
      for (const action of step.actions) {
        if (action.status !== 'interrupted' || !action.resume) continue;
        const reqRef = getActionRef(action, step, isSyntheticActionId);
        if (!reqRef) continue;
        for (let i = ctx.resumeDecisions.length - 1; i >= 0; i--) {
          if (ctx.resumeDecisions[i].ref === reqRef) {
            ctx.resumeDecisions.splice(i, 1);
          }
        }
      }
    }
  }

  // Then consume decisions and restarted spans already matched in-trace inside `traceId`.
  for (const traj of Object.values(trajectories)) {
    for (const step of traj.steps) {
      if (step.traceId !== traceId) continue;
      for (const action of step.actions) {
        if (action.status !== 'interrupted' || !action.resume) continue;
        const reqRef = getActionRef(action, step, isSyntheticActionId);
        const reqShortName = shortToolName(action.name);
        const payloadJson = serializePayload(action.resume.payload);
        const matchesAction = (d: ResumeDecision) =>
          d.strategy === action.resume!.strategy &&
          shortToolName(d.name) === reqShortName &&
          serializePayload(d.payload) === payloadJson;
        let idx = ctx.resumeDecisions.findIndex(
          (d) => d.ref === reqRef && matchesAction(d)
        );
        if (idx < 0) {
          idx = ctx.resumeDecisions.findIndex(
            (d) => hasCompatibleRef(reqRef, d.ref) && matchesAction(d)
          );
        }
        if (idx >= 0) {
          ctx.resumeDecisions.splice(idx, 1);
          if (action.resume.strategy === 'restart') {
            claimRestartedToolSpan(
              reqShortName,
              ctx.restartedToolSpans,
              ctx.claimedToolSpanIds,
              step.startTime
            );
          }
        }
      }
    }
  }
}

function resolveCrossTraceAction(
  action: TrajectoryAction,
  step: TrajectoryStep,
  ctx: TraceResumeContext,
  exactRefOnly: boolean,
  isSyntheticActionId: (actionId: string, spanId?: string) => boolean
): TrajectoryAction | undefined {
  if (action.status !== 'interrupted' || action.resume !== undefined) {
    return undefined;
  }
  const reqRef = getActionRef(action, step, isSyntheticActionId);
  if (
    exactRefOnly &&
    (!reqRef || !ctx.resumeDecisions.some((d) => d.ref === reqRef))
  ) {
    return undefined;
  }
  const resolved = resolveInterruptResume({
    reqRef,
    reqShortName: shortToolName(action.name),
    resumeDecisions: ctx.resumeDecisions,
    toolSpans: ctx.restartedToolSpans,
    claimedToolSpanIds: ctx.claimedToolSpanIds,
    actionOutput: action.output,
    actionContent: action.content,
    afterTimestamp: step.startTime,
  });
  if (!resolved.resumeInfo) return undefined;

  let resolvedOutput = resolved.resolvedOutput;
  let resolvedContent = resolved.resolvedContent;
  if (resolved.restartedSpan) {
    const restarted = parseToolSpanResult(resolved.restartedSpan);
    resolvedOutput ??= restarted.output;
    resolvedContent ??= restarted.content;
  }
  return {
    ...action,
    ...(resolvedOutput !== undefined ? { output: resolvedOutput } : {}),
    ...(resolvedContent ? { content: resolvedContent } : {}),
    resume: resolved.resumeInfo,
  };
}

function pairTrajectorySteps(
  traj: Trajectory,
  traceOrder: ReadonlyMap<string, number>,
  targetOrder: number,
  ctx: TraceResumeContext,
  exactRefOnly: boolean,
  isSyntheticActionId: (actionId: string, spanId?: string) => boolean
): Trajectory | undefined {
  let updatedSteps: TrajectoryStep[] | undefined;
  for (let s = traj.steps.length - 1; s >= 0; s--) {
    const step = traj.steps[s];
    const stepOrder = step.traceId ? (traceOrder.get(step.traceId) ?? -1) : -1;
    if (stepOrder !== targetOrder) continue;

    let updatedActions: TrajectoryAction[] | undefined;
    for (let a = 0; a < step.actions.length; a++) {
      const resolvedAction = resolveCrossTraceAction(
        step.actions[a],
        step,
        ctx,
        exactRefOnly,
        isSyntheticActionId
      );
      if (resolvedAction) {
        updatedActions ??= step.actions.slice();
        updatedActions[a] = resolvedAction;
      }
    }
    if (updatedActions) {
      updatedSteps ??= traj.steps.slice();
      updatedSteps[s] = { ...step, actions: updatedActions };
    }
  }
  return updatedSteps ? { ...traj, steps: updatedSteps } : undefined;
}

/**
 * Pairs unresolved HITL interrupt actions from earlier traces in a session with
 * resume decisions and restarted tool spans recorded in later traces.
 */
export function pairCrossTraceInterruptResumes(
  sortedTraces: TraceData[],
  bundle: TrajectoryBundle,
  options: CrossTraceResumeOptions
): TrajectoryBundle {
  const { exclude, isSyntheticActionId } = options;
  const traceOrder = new Map(sortedTraces.map((t, idx) => [t.traceId, idx]));
  const trajectories = { ...bundle.trajectories };

  for (let traceIdx = 1; traceIdx < sortedTraces.length; traceIdx++) {
    const trace = sortedTraces[traceIdx];
    const ctx = extractTraceResumeContext(trace, exclude);
    if (!ctx) continue;

    consumeResolvedResumes(
      trace.traceId,
      traceIdx,
      traceOrder,
      trajectories,
      ctx,
      isSyntheticActionId
    );
    if (ctx.resumeDecisions.length === 0) continue;

    for (const exactRefOnly of [true, false]) {
      if (ctx.resumeDecisions.length === 0) break;
      for (let targetOrder = traceIdx - 1; targetOrder >= 0; targetOrder--) {
        if (ctx.resumeDecisions.length === 0) break;
        for (const [trajId, traj] of Object.entries(trajectories)) {
          const updated = pairTrajectorySteps(
            traj,
            traceOrder,
            targetOrder,
            ctx,
            exactRefOnly,
            isSyntheticActionId
          );
          if (updated) {
            trajectories[trajId] = updated;
          }
        }
      }
    }
  }

  return { ...bundle, trajectories };
}
