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
  Part,
  TraceData,
  TrajectoryAction,
  TrajectoryBundle,
  TrajectoryStep,
} from '@genkit-ai/tools-common';
import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import {
  extractSessionIdFromTrace,
  extractTrajectoryFromTrace,
  extractTrajectoryFromTraces,
  formatDuration,
} from '@genkit-ai/tools-common/utils';

const SESSION_TRACE_PAGE_LIMIT = 100;
const SESSION_TRACE_FETCH_CONCURRENCY = 10;
const MAX_PREVIEW_LENGTH = 200;

/** Subset of {@link BaseRuntimeManager} required to load traces for a trajectory. */
export type TrajectoryTraceReader = Pick<
  BaseRuntimeManager,
  'listTraces' | 'getTrace'
>;

/** Resolved lookup target for loading a trajectory from a trace or session. */
export type TrajectoryTarget =
  | { kind: 'trace'; traceId: string; expandSession: boolean }
  | { kind: 'session'; sessionId: string };

/**
 * Loads all non-ignored traces sharing a `sessionId` via paginated `listTraces`
 * calls, fetching full trace payloads individually and warning on partial errors.
 */
export async function loadTracesBySessionId(
  manager: TrajectoryTraceReader,
  sessionId: string,
  initialTrace?: TraceData,
  onWarning?: (message: string) => void
): Promise<TraceData[]> {
  const traceIds = new Set<string>(initialTrace ? [initialTrace.traceId] : []);
  const seenTokens = new Set<string>();
  let continuationToken: string | undefined;

  do {
    const page = await manager.listTraces({
      limit: SESSION_TRACE_PAGE_LIMIT,
      continuationToken,
      filter: {
        eq: { sessionId: [sessionId] },
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    if (!page) {
      break;
    }
    for (const trace of page.traces ?? []) {
      if (trace.traceId) {
        traceIds.add(trace.traceId);
      }
    }
    const nextToken = page.continuationToken;
    if (!nextToken || seenTokens.has(nextToken)) {
      break;
    }
    seenTokens.add(nextToken);
    continuationToken = nextToken;
  } while (continuationToken);

  const idsToFetch = Array.from(traceIds).filter(
    (id) => id !== initialTrace?.traceId
  );
  const loadedTraces: (TraceData | undefined)[] = [];
  for (let i = 0; i < idsToFetch.length; i += SESSION_TRACE_FETCH_CONCURRENCY) {
    const chunk = idsToFetch.slice(i, i + SESSION_TRACE_FETCH_CONCURRENCY);
    const chunkResults = await Promise.all(
      chunk.map((id) =>
        manager.getTrace({ traceId: id }).catch((err) => {
          onWarning?.(`Warning: Failed to load trace '${id}': ${String(err)}`);
          return undefined;
        })
      )
    );
    loadedTraces.push(...chunkResults);
  }

  return [
    ...(initialTrace ? [initialTrace] : []),
    ...loadedTraces.filter((trace): trace is TraceData => Boolean(trace)),
  ];
}

/**
 * Loads and extracts a {@link TrajectoryBundle} for a resolved trace or session
 * target, returning a user-facing `notFoundError` if no matching traces exist.
 */
export async function loadTrajectoryBundle(
  manager: TrajectoryTraceReader,
  target: TrajectoryTarget,
  onWarning?: (message: string) => void
): Promise<{ bundle: TrajectoryBundle } | { notFoundError: string }> {
  let traces: TraceData[];

  if (target.kind === 'session') {
    traces = await loadTracesBySessionId(
      manager,
      target.sessionId,
      undefined,
      onWarning
    );
    if (traces.length === 0) {
      return {
        notFoundError: `No traces found for session '${target.sessionId}'.`,
      };
    }
  } else {
    const initialTrace = await manager.getTrace({ traceId: target.traceId });
    if (!initialTrace) {
      return {
        notFoundError: `Trace with ID '${target.traceId}' not found.`,
      };
    }

    if (target.expandSession) {
      const sessionId = extractSessionIdFromTrace(initialTrace);
      if (!sessionId) {
        onWarning?.(
          `Warning: Trace '${initialTrace.traceId}' has no sessionId; using single trace.`
        );
        traces = [initialTrace];
      } else {
        traces = await loadTracesBySessionId(
          manager,
          sessionId,
          initialTrace,
          onWarning
        );
      }
    } else {
      traces = [initialTrace];
    }
  }

  const bundle =
    traces.length > 1
      ? extractTrajectoryFromTraces(traces)
      : extractTrajectoryFromTrace(traces[0]);

  return { bundle };
}

function truncateInline(value: string, maxLen = MAX_PREVIEW_LENGTH): string {
  const singleLine = value.replace(/\s+/g, ' ').trim();
  return singleLine.length > maxLen
    ? `${singleLine.slice(0, maxLen - 3)}...`
    : singleLine;
}

function formatPartPreview(part: Part): string | undefined {
  if (part.text !== undefined) {
    return truncateInline(part.text);
  }
  if (part.reasoning !== undefined) {
    const preview = truncateInline(part.reasoning);
    return preview ? `[Reasoning] ${preview}` : undefined;
  }
  if (part.media) {
    const label = part.media.contentType || 'media';
    return `[Media: ${label} ${truncateInline(part.media.url)}]`;
  }
  if (part.resource) {
    return `[Resource: ${truncateInline(part.resource.uri)}]`;
  }
  return truncateInline(JSON.stringify(part));
}

function formatActionLine(action: TrajectoryAction): string {
  const inputStr =
    action.input !== undefined
      ? truncateInline(JSON.stringify(action.input))
      : '';
  const suffixParts: string[] = [];
  if (action.error) {
    suffixParts.push(`=> Error: ${truncateInline(action.error.message)}`);
  } else if (action.output !== undefined) {
    const outStr =
      typeof action.output === 'string'
        ? truncateInline(action.output)
        : truncateInline(JSON.stringify(action.output));
    suffixParts.push(`=> ${outStr}`);
  } else {
    const previews = (action.content ?? [])
      .map(formatPartPreview)
      .filter((preview): preview is string => preview !== undefined);
    if (previews.length > 0) {
      suffixParts.push(`=> ${previews.join(' ')}`);
    } else if (action.status !== 'success') {
      suffixParts.push(`[${action.status}]`);
    }
  }
  if (action.subtrajectoryId) {
    suffixParts.push(`[subagent: ${action.subtrajectoryId}]`);
  }
  const suffix = suffixParts.length > 0 ? ` ${suffixParts.join(' ')}` : '';
  return `    -> ${action.name}(${inputStr})${suffix}`;
}

function formatStepLines(step: TrajectoryStep): string[] {
  const metaParts: string[] = [];
  if (step.model) {
    metaParts.push(step.model);
  }
  if (step.startTime > 0 && step.endTime > step.startTime) {
    metaParts.push(formatDuration(step.startTime, step.endTime));
  }
  const meta = metaParts.length > 0 ? ` (${metaParts.join(', ')})` : '';
  const lines = [`  ${step.stepNumber}. [${step.source}]${meta}`];

  for (const part of step.content) {
    const preview = formatPartPreview(part);
    if (preview !== undefined) {
      lines.push(`    ${preview}`);
    }
  }
  for (const action of step.actions) {
    lines.push(formatActionLine(action));
  }
  if (step.error) {
    lines.push(`    Error: ${truncateInline(step.error.message)}`);
  }
  return lines;
}

/**
 * Formats a {@link TrajectoryBundle} as a readable `Key: Value` summary and
 * chronological step timeline.
 */
export function formatTrajectoryDetail(bundle: TrajectoryBundle): string {
  const root = bundle.trajectories[bundle.rootTrajectoryId];
  if (!root) {
    return `Trajectory ID: ${bundle.rootTrajectoryId}\n\nNo root trajectory data found.`;
  }

  const lines: string[] = [`Trajectory ID: ${root.trajectoryId}`];
  if (bundle.sessionId) {
    lines.push(`Session:       ${bundle.sessionId}`);
  }
  if (root.agentName) {
    lines.push(`Agent:         ${root.agentName}`);
  }
  lines.push(`Status:        ${root.status}`);
  if (root.error) {
    lines.push(`Error:         ${truncateInline(root.error.message)}`);
  }
  if (root.startTime > 0 && root.endTime >= root.startTime) {
    lines.push(
      `Duration:      ${formatDuration(root.startTime, root.endTime)}`
    );
  }
  if (root.usage) {
    const tokenParts: string[] = [];
    if (root.usage.inputTokens !== undefined) {
      tokenParts.push(`${root.usage.inputTokens} in`);
    }
    if (root.usage.outputTokens !== undefined) {
      tokenParts.push(`${root.usage.outputTokens} out`);
    }
    if (root.usage.totalTokens !== undefined) {
      tokenParts.push(`${root.usage.totalTokens} total`);
    }
    if (tokenParts.length > 0) {
      lines.push(`Tokens:        ${tokenParts.join(' / ')}`);
    }
  }

  const subagentCount = Object.keys(bundle.trajectories).length - 1;
  const subagentSuffix =
    subagentCount > 0
      ? ` (${subagentCount} subagent${subagentCount === 1 ? '' : 's'})`
      : '';
  lines.push(`Steps:         ${root.steps.length}${subagentSuffix}`);

  if (root.systemInstructions) {
    lines.push(
      '',
      'System Instructions:',
      `  ${truncateInline(root.systemInstructions)}`
    );
  }

  if (root.steps.length > 0) {
    lines.push('', 'Steps:');
    for (const step of root.steps) {
      lines.push(...formatStepLines(step));
    }
  } else {
    lines.push('', 'No steps recorded in trajectory.');
  }

  return lines.join('\n');
}
