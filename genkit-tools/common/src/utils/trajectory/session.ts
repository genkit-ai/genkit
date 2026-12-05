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
  NestedSpanData,
  ToolDefinition,
  TraceData,
  Trajectory,
  TrajectoryAction,
  TrajectoryBundle,
  TrajectoryStep,
} from '../../types/index.js';
import {
  isToolSpan,
  shortToolName,
  sortSpansChronologically,
  stackTraceSpans,
} from '../trace.js';
import { extractTrajectoryFromTrace } from './extract.js';
import {
  claimRestartedToolSpan,
  collectScopeResumeDecisions,
  resolveInTraceInterruptResume,
  type ResumeDecision,
} from './interrupts.js';
import {
  aggregateUsage,
  hasCompatibleRef,
  isExcludedFromTrajectory,
  parseSpanObject,
  type ParsedSpanInput,
} from './span-parser.js';
import { isSyntheticActionId, parseToolSpanResult } from './tool-pairing.js';

function deduplicateTools(roots: Trajectory[]): ToolDefinition[] {
  const toolsByName = new Map<string, ToolDefinition>();
  for (const root of roots) {
    for (const tool of root.tools) {
      toolsByName.set(tool.name, tool);
    }
  }
  return Array.from(toolsByName.values());
}

function mergeMetadata(
  roots: Trajectory[]
): Record<string, unknown> | undefined {
  let merged: Record<string, unknown> | undefined;
  for (const root of roots) {
    if (root.metadata) {
      merged = { ...merged, ...root.metadata };
    }
  }
  return merged;
}

function uniqueId(
  id: string,
  prefix: string | undefined,
  seen: Set<string>
): string {
  if (!seen.has(id)) {
    seen.add(id);
    return id;
  }
  const base = prefix ? `${prefix}:${id}` : id;
  let candidate = base;
  let suffix = 2;
  while (seen.has(candidate)) {
    candidate = `${base}-${suffix++}`;
  }
  seen.add(candidate);
  return candidate;
}

function remapStepSubtrajectories(
  steps: TrajectoryStep[],
  idRemap: ReadonlyMap<string, string>
): TrajectoryStep[] {
  if (idRemap.size === 0) {
    return steps;
  }
  return steps.map((step) => {
    if (
      !step.actions.some(
        (a) => a.subtrajectoryId !== undefined && idRemap.has(a.subtrajectoryId)
      )
    ) {
      return step;
    }
    return {
      ...step,
      actions: step.actions.map((a) =>
        a.subtrajectoryId !== undefined && idRemap.has(a.subtrajectoryId)
          ? { ...a, subtrajectoryId: idRemap.get(a.subtrajectoryId)! }
          : a
      ),
    };
  });
}

function mergeRootSteps(
  entries: Array<{ root: Trajectory; idRemap: ReadonlyMap<string, string> }>
): TrajectoryStep[] {
  const mergedSteps: TrajectoryStep[] = [];
  const seenStepIds = new Set<string>();
  let turnOffset = 0;

  for (const { root, idRemap } of entries) {
    let maxTurnInRoot = -1;
    for (const step of remapStepSubtrajectories(root.steps, idRemap)) {
      if (step.turnIndex !== undefined && step.turnIndex > maxTurnInRoot) {
        maxTurnInRoot = step.turnIndex;
      }
      mergedSteps.push({
        ...step,
        stepId: uniqueId(step.stepId, step.traceId, seenStepIds),
        stepNumber: mergedSteps.length + 1,
        ...(step.turnIndex !== undefined
          ? { turnIndex: turnOffset + step.turnIndex }
          : {}),
      });
    }
    if (maxTurnInRoot >= 0) {
      turnOffset += maxTurnInRoot + 1;
    }
  }

  return mergedSteps;
}

function collectChildTrajectories(
  sortedBundles: TrajectoryBundle[],
  rootTrajectoryId: string
): {
  childTrajectories: Record<string, Trajectory>;
  remapsByBundle: Map<TrajectoryBundle, Map<string, string>>;
} {
  const seenTrajectoryIds = new Set<string>([rootTrajectoryId]);
  const childTrajectories: Record<string, Trajectory> = {};
  const remapsByBundle = new Map<TrajectoryBundle, Map<string, string>>();

  for (const bundle of sortedBundles) {
    const idRemap = new Map<string, string>();
    const prefix = bundle.rootTrajectoryId || undefined;
    for (const id of Object.keys(bundle.trajectories)) {
      if (id === bundle.rootTrajectoryId) {
        continue;
      }
      const newId = uniqueId(id, prefix, seenTrajectoryIds);
      if (newId !== id) {
        idRemap.set(id, newId);
      }
    }
    remapsByBundle.set(bundle, idRemap);

    for (const [id, traj] of Object.entries(bundle.trajectories)) {
      if (id === bundle.rootTrajectoryId) {
        continue;
      }
      const newId = idRemap.get(id) ?? id;
      const newParentId =
        traj.parentTrajectoryId === bundle.rootTrajectoryId
          ? rootTrajectoryId
          : traj.parentTrajectoryId
            ? (idRemap.get(traj.parentTrajectoryId) ?? traj.parentTrajectoryId)
            : undefined;
      const newSteps = remapStepSubtrajectories(traj.steps, idRemap);
      const changed =
        newId !== traj.trajectoryId ||
        newParentId !== traj.parentTrajectoryId ||
        newSteps !== traj.steps;

      childTrajectories[newId] = changed
        ? {
            ...traj,
            trajectoryId: newId,
            ...(newParentId !== undefined
              ? { parentTrajectoryId: newParentId }
              : {}),
            steps: newSteps,
          }
        : traj;
    }
  }

  return { childTrajectories, remapsByBundle };
}

function bundleStartTime(bundle: TrajectoryBundle): number {
  return Object.hasOwn(bundle.trajectories, bundle.rootTrajectoryId)
    ? bundle.trajectories[bundle.rootTrajectoryId].startTime
    : 0;
}

function mergeSortedTrajectoryBundles(
  sortedBundles: TrajectoryBundle[]
): TrajectoryBundle {
  const validEntries = sortedBundles.flatMap((bundle) => {
    if (!Object.hasOwn(bundle.trajectories, bundle.rootTrajectoryId)) {
      return [];
    }
    return [{ bundle, root: bundle.trajectories[bundle.rootTrajectoryId] }];
  });

  if (validEntries.length === 0) {
    return sortedBundles[0];
  }

  const roots = validEntries.map((e) => e.root);
  const rootTrajectoryId = validEntries[0].bundle.rootTrajectoryId;
  const sessionId = sortedBundles.find((b) => b.sessionId)?.sessionId;
  const { childTrajectories, remapsByBundle } = collectChildTrajectories(
    sortedBundles,
    rootTrajectoryId
  );
  const mergedSteps = mergeRootSteps(
    validEntries.map(({ bundle, root }) => ({
      root,
      idRemap: remapsByBundle.get(bundle) ?? new Map<string, string>(),
    }))
  );
  const reversedRoots = [...roots].reverse();
  const outcomeRoot =
    reversedRoots.find((r) => r.steps.length > 0 || r.status !== 'success') ??
    roots[roots.length - 1];
  const agentName = reversedRoots.find((r) => r.agentName)?.agentName;
  const systemInstructions = reversedRoots.find(
    (r) => r.systemInstructions
  )?.systemInstructions;
  const metadata = mergeMetadata(roots);
  const usage = aggregateUsage(roots.map((r) => r.usage));
  const startTimes = roots.map((r) => r.startTime).filter((t) => t > 0);
  const endTimes = roots.map((r) => r.endTime).filter((t) => t > 0);
  const startTime = startTimes.length > 0 ? Math.min(...startTimes) : 0;
  const endTime = Math.max(startTime, ...endTimes);

  const mergedRoot: Trajectory = {
    trajectoryId: rootTrajectoryId,
    ...(agentName ? { agentName } : {}),
    status: outcomeRoot.status,
    ...(outcomeRoot.finishReason
      ? { finishReason: outcomeRoot.finishReason }
      : {}),
    ...(outcomeRoot.error ? { error: outcomeRoot.error } : {}),
    ...(systemInstructions ? { systemInstructions } : {}),
    tools: deduplicateTools(roots),
    steps: mergedSteps,
    ...(usage ? { usage } : {}),
    startTime,
    endTime,
    ...(metadata ? { metadata } : {}),
  };

  return {
    rootTrajectoryId,
    ...(sessionId ? { sessionId } : {}),
    trajectories: {
      [rootTrajectoryId]: mergedRoot,
      ...childTrajectories,
    },
  };
}

/**
 * Merges multiple chronologically ordered (or unordered) `TrajectoryBundle`s from
 * the same session into a single unified `TrajectoryBundle`.
 */
export function mergeTrajectoryBundles(
  bundles: TrajectoryBundle[]
): TrajectoryBundle {
  if (bundles.length === 0) {
    return { rootTrajectoryId: '', trajectories: {} };
  }
  if (bundles.length === 1) {
    return bundles[0];
  }
  const sortedBundles = [...bundles].sort(
    (a, b) => bundleStartTime(a) - bundleStartTime(b)
  );
  return mergeSortedTrajectoryBundles(sortedBundles);
}

interface TraceResumeContext {
  resumeDecisions: ResumeDecision[];
  restartedToolSpans: NestedSpanData[];
  claimedToolSpanIds: Set<string>;
}

function collectPrunedTraceSpans(trace: TraceData): NestedSpanData[] {
  const prunedRoot = stackTraceSpans(trace, {
    exclude: isExcludedFromTrajectory,
  });
  if (!prunedRoot) {
    return [];
  }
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
  trace: TraceData
): TraceResumeContext | undefined {
  const spans = collectPrunedTraceSpans(trace);
  const inputs = spans
    .filter((s) => !isToolSpan(s))
    .map((s) => parseSpanObject<ParsedSpanInput>(s.attributes['genkit:input']))
    .filter((i): i is ParsedSpanInput => i !== undefined);
  const resumeDecisions = collectScopeResumeDecisions(inputs);
  if (resumeDecisions.length === 0) {
    return undefined;
  }

  const restartedToolSpans = spans.filter(
    (s) =>
      isToolSpan(s) && s.attributes['genkit:metadata:resumed'] !== undefined
  );
  return {
    resumeDecisions,
    restartedToolSpans,
    claimedToolSpanIds: new Set<string>(),
  };
}

function getActionRef(
  action: TrajectoryAction,
  step: TrajectoryStep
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
  ctx: TraceResumeContext
): void {
  // First remove stale historical decisions carried in cumulative message history
  // whose explicit `ref` was already resumed in an earlier trace.
  for (const traj of Object.values(trajectories)) {
    for (const step of traj.steps) {
      const stepOrder = step.traceId
        ? (traceOrder.get(step.traceId) ?? -1)
        : -1;
      if (stepOrder < 0 || stepOrder >= traceIdx) {
        continue;
      }
      for (const action of step.actions) {
        if (action.status !== 'interrupted' || !action.resume) {
          continue;
        }
        const reqRef = getActionRef(action, step);
        if (!reqRef) {
          continue;
        }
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
      if (step.traceId !== traceId) {
        continue;
      }
      for (const action of step.actions) {
        if (action.status !== 'interrupted' || !action.resume) {
          continue;
        }
        const reqRef = getActionRef(action, step);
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
  exactRefOnly: boolean
): TrajectoryAction | undefined {
  if (action.status !== 'interrupted' || action.resume !== undefined) {
    return undefined;
  }
  const reqRef = getActionRef(action, step);
  if (
    exactRefOnly &&
    (!reqRef || !ctx.resumeDecisions.some((d) => d.ref === reqRef))
  ) {
    return undefined;
  }
  const resolved = resolveInTraceInterruptResume({
    reqRef,
    reqShortName: shortToolName(action.name),
    resumeDecisions: ctx.resumeDecisions,
    toolSpans: ctx.restartedToolSpans,
    claimedToolSpanIds: ctx.claimedToolSpanIds,
    actionOutput: action.output,
    actionContent: action.content,
    afterTimestamp: step.startTime,
  });
  if (!resolved.resumeInfo) {
    return undefined;
  }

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
  exactRefOnly: boolean
): Trajectory | undefined {
  let updatedSteps: TrajectoryStep[] | undefined;
  for (let s = traj.steps.length - 1; s >= 0; s--) {
    const step = traj.steps[s];
    const stepOrder = step.traceId ? (traceOrder.get(step.traceId) ?? -1) : -1;
    if (stepOrder !== targetOrder) {
      continue;
    }

    let updatedActions: TrajectoryAction[] | undefined;
    for (let a = 0; a < step.actions.length; a++) {
      const resolvedAction = resolveCrossTraceAction(
        step.actions[a],
        step,
        ctx,
        exactRefOnly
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

function pairCrossTraceInterruptResumes(
  sortedTraces: TraceData[],
  bundle: TrajectoryBundle
): TrajectoryBundle {
  const traceOrder = new Map(sortedTraces.map((t, idx) => [t.traceId, idx]));
  const trajectories = { ...bundle.trajectories };

  for (let traceIdx = 1; traceIdx < sortedTraces.length; traceIdx++) {
    const trace = sortedTraces[traceIdx];
    const ctx = extractTraceResumeContext(trace);
    if (!ctx) {
      continue;
    }

    consumeResolvedResumes(
      trace.traceId,
      traceIdx,
      traceOrder,
      trajectories,
      ctx
    );
    if (ctx.resumeDecisions.length === 0) {
      continue;
    }

    for (const exactRefOnly of [true, false]) {
      if (ctx.resumeDecisions.length === 0) {
        break;
      }
      for (let targetOrder = traceIdx - 1; targetOrder >= 0; targetOrder--) {
        if (ctx.resumeDecisions.length === 0) {
          break;
        }
        for (const [trajId, traj] of Object.entries(trajectories)) {
          const updated = pairTrajectorySteps(
            traj,
            traceOrder,
            targetOrder,
            ctx,
            exactRefOnly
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

/**
 * Extracts and merges multiple `TraceData` objects from the same session into
 * a single chronological `TrajectoryBundle`.
 */
export function extractTrajectoryFromTraces(
  traces: TraceData[]
): TrajectoryBundle {
  if (traces.length === 0) {
    return { rootTrajectoryId: '', trajectories: {} };
  }
  if (traces.length === 1) {
    return extractTrajectoryFromTrace(traces[0]);
  }
  const entries = traces
    .map((trace) => ({
      trace,
      bundle: extractTrajectoryFromTrace(trace),
    }))
    .sort((a, b) => bundleStartTime(a.bundle) - bundleStartTime(b.bundle));
  const merged = mergeSortedTrajectoryBundles(entries.map((e) => e.bundle));
  return pairCrossTraceInterruptResumes(
    entries.map((e) => e.trace),
    merged
  );
}
