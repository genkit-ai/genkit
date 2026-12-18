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
  formatByteSize,
  formatDuration,
  sanitizeBase64DataUrls,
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

/** Options for {@link formatTrajectoryDetail}. */
export interface FormatTrajectoryDetailOptions {
  /** If true, disables text, reasoning, and tool payload truncation. */
  full?: boolean;
  /** If true, preserves raw base64 data URLs in rendered payloads. */
  keepBase64?: boolean;
  /** Called whenever content is truncated with an `<omitted: ...>` marker. */
  onOmitted?: () => void;
  /** Called whenever a base64 payload in a rendered field is replaced with an `<omitted: ...>` marker. */
  onOmittedBase64?: () => void;
}

const BASE64_DATA_URL_PATTERN = /^data:[^,]*;base64,/i;

function sanitizeRendered<T>(
  value: T,
  options: FormatTrajectoryDetailOptions
): T {
  if (options.keepBase64) {
    return value;
  }
  return sanitizeBase64DataUrls(value, false, {
    onOmitted: options.onOmittedBase64,
  }) as T;
}

interface TruncatedValue {
  text: string;
  omitted?: string;
}

function truncateValue(
  value: string,
  options: FormatTrajectoryDetailOptions,
  maxLen = MAX_PREVIEW_LENGTH
): TruncatedValue {
  if (options.full) {
    return { text: value.trim() };
  }
  const singleLine = value.replace(/\s+/g, ' ').trim();
  if (singleLine.length <= maxLen) {
    return { text: singleLine };
  }
  const previewLen = maxLen - 3;
  const omittedBytes = Buffer.byteLength(singleLine.slice(previewLen), 'utf8');
  options.onOmitted?.();
  return {
    text: singleLine.slice(0, previewLen),
    omitted: formatByteSize(omittedBytes),
  };
}

function formatTextValue(
  value: string,
  options: FormatTrajectoryDetailOptions,
  maxLen = MAX_PREVIEW_LENGTH
): string {
  const sanitized = sanitizeRendered(value, options);
  const { text, omitted } = truncateValue(sanitized, options, maxLen);
  return omitted ? `${text}... <omitted: ${omitted}>` : text;
}

function formatIndentedBlock(
  indent: string,
  prefix: string,
  value: string
): string[] {
  const lines = value.split(/\r?\n/);
  return lines.map((line, index) =>
    index === 0 ? `${indent}${prefix}${line}` : `${indent}${line}`
  );
}

function formatPartPreview(
  part: Part,
  options: FormatTrajectoryDetailOptions
): string | undefined {
  if (part.text !== undefined) {
    return formatTextValue(part.text, options);
  }
  if (part.reasoning !== undefined) {
    const trimmed = part.reasoning.trim();
    if (!trimmed) {
      return undefined;
    }
    return `[Reasoning] ${formatTextValue(part.reasoning, options)}`;
  }
  if (part.media) {
    const label = part.media.contentType || 'media';
    const sanitizedUrl = sanitizeRendered(part.media.url, options);
    const url = BASE64_DATA_URL_PATTERN.test(sanitizedUrl)
      ? sanitizedUrl
      : formatTextValue(sanitizedUrl, options);
    return `[Media: ${label} ${url}]`;
  }
  if (part.resource) {
    return `[Resource: ${formatTextValue(part.resource.uri, options)}]`;
  }
  return formatTextValue(
    JSON.stringify(sanitizeRendered(part, options)),
    options
  );
}

function formatActionLines(
  action: TrajectoryAction,
  indent: string,
  options: FormatTrajectoryDetailOptions
): string[] {
  let callExpr: string;
  if (action.input !== undefined) {
    const { text, omitted } = truncateValue(
      JSON.stringify(sanitizeRendered(action.input, options)),
      options
    );
    callExpr = omitted
      ? `${action.name}(${text}...) <omitted: ${omitted}>`
      : `${action.name}(${text})`;
  } else {
    callExpr = `${action.name}()`;
  }

  const subagentSuffix = action.subtrajectoryId
    ? ` [subagent: ${action.subtrajectoryId}]`
    : '';

  if (action.error) {
    return [
      `${indent}[Tool Call] ${callExpr}${subagentSuffix}`,
      ...formatIndentedBlock(
        indent,
        '[Tool Error] ',
        formatTextValue(action.error.message, options)
      ),
    ];
  }
  if (action.output !== undefined) {
    const outStr =
      typeof action.output === 'string'
        ? formatTextValue(action.output, options)
        : formatTextValue(
            JSON.stringify(sanitizeRendered(action.output, options)),
            options
          );
    return [
      `${indent}[Tool Call] ${callExpr}${subagentSuffix}`,
      ...formatIndentedBlock(indent, '[Tool Result] ', outStr),
    ];
  }

  const previews = (action.content ?? [])
    .map((part) => formatPartPreview(part, options))
    .filter((preview): preview is string => preview !== undefined);
  if (previews.length > 0) {
    return [
      `${indent}[Tool Call] ${callExpr}${subagentSuffix}`,
      ...formatIndentedBlock(indent, '[Tool Result] ', previews.join(' ')),
    ];
  }

  const statusSuffix = action.status !== 'success' ? ` [${action.status}]` : '';
  return [`${indent}[Tool Call] ${callExpr}${statusSuffix}${subagentSuffix}`];
}

function formatStepLines(
  step: TrajectoryStep,
  options: FormatTrajectoryDetailOptions
): string[] {
  const metaParts: string[] = [];
  if (step.model) {
    metaParts.push(step.model);
  }
  if (step.startTime > 0 && step.endTime > step.startTime) {
    metaParts.push(formatDuration(step.startTime, step.endTime));
  }
  const meta = metaParts.length > 0 ? ` (${metaParts.join(', ')})` : '';
  const prefix = `${step.stepNumber}. `;
  const indent = ' '.repeat(prefix.length);
  const lines = [`${prefix}[${step.source}]${meta}`];

  for (const part of step.content) {
    const preview = formatPartPreview(part, options);
    if (preview !== undefined) {
      lines.push(...formatIndentedBlock(indent, '', preview));
    }
  }
  for (const action of step.actions) {
    lines.push(...formatActionLines(action, indent, options));
  }
  if (step.error) {
    lines.push(
      ...formatIndentedBlock(
        indent,
        '[Error] ',
        formatTextValue(step.error.message, options)
      )
    );
  }
  return lines;
}

/**
 * Formats a {@link TrajectoryBundle} as a readable `Key: Value` summary and
 * chronological step timeline.
 */
export function formatTrajectoryDetail(
  bundle: TrajectoryBundle,
  options: FormatTrajectoryDetailOptions = {}
): string {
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
    const [firstLine, ...restLines] = formatTextValue(
      root.error.message,
      options
    ).split(/\r?\n/);
    lines.push(
      `Error:         ${firstLine}`,
      ...restLines.map((line) => `               ${line}`)
    );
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
      ...formatIndentedBlock(
        '  ',
        '',
        formatTextValue(root.systemInstructions, options)
      )
    );
  }

  if (root.steps.length > 0) {
    lines.push('', 'Steps:');
    for (const step of root.steps) {
      lines.push('', ...formatStepLines(step, options));
    }
  } else {
    lines.push('', 'No steps recorded in trajectory.');
  }

  return lines.join('\n');
}
