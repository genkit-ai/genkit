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
  ToolDefinition,
  TraceData,
  Trajectory,
  TrajectoryBundle,
  TrajectoryStep,
} from '../../types/index.js';
import { aggregateUsage } from '../trace.js';
import {
  extractTrajectoryFromTrace,
  isExcludedFromTrajectory,
  isSyntheticActionId,
} from './extract.js';
import { pairCrossTraceInterruptResumes } from './interrupts.js';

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
  if (idRemap.size === 0) return steps;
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
      if (id === bundle.rootTrajectoryId) continue;
      const newId = uniqueId(id, prefix, seenTrajectoryIds);
      if (newId !== id) {
        idRemap.set(id, newId);
      }
    }
    remapsByBundle.set(bundle, idRemap);

    for (const [id, traj] of Object.entries(bundle.trajectories)) {
      if (id === bundle.rootTrajectoryId) continue;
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
  return bundle.trajectories[bundle.rootTrajectoryId]?.startTime ?? 0;
}

function mergeSortedTrajectoryBundles(
  sortedBundles: TrajectoryBundle[]
): TrajectoryBundle {
  const validEntries = sortedBundles.flatMap((bundle) => {
    const root = bundle.trajectories[bundle.rootTrajectoryId];
    return root ? [{ bundle, root }] : [];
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
    merged,
    { exclude: isExcludedFromTrajectory, isSyntheticActionId }
  );
}
