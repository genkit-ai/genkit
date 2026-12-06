/**
 * Copyright 2024 Google LLC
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

import type { RuntimeError } from '../types/error.js';
import {
  FinishReasonSchema,
  type AgentInput,
  type FinishReason,
  type GenerationUsage,
  type MessageData,
  type NestedSpanData,
  type Part,
  type SpanData,
  type ToolDefinition,
  type TraceData,
} from '../types/index.js';

/** Parsed structure of a model span's `genkit:input` JSON attribute. */
export interface ParsedModelInput {
  tools?: Partial<ToolDefinition>[];
  messages?: MessageData[];
}

/** Parsed structure of a span's `genkit:input` JSON attribute. */
export type ParsedSpanInput = ParsedModelInput | AgentInput;

/** Parsed structure of a span's `genkit:output` JSON attribute. */
export interface ParsedSpanOutput {
  message?: MessageData;
  finishReason?: string;
  finishMessage?: string;
  usage?: GenerationUsage;
  candidates?: Array<{
    message?: MessageData;
    finishReason?: string;
    usage?: GenerationUsage;
  }>;
  error?: RuntimeError;
}

/** Normalized output extracted from a model execution span. */
export interface ModelOutputData {
  message?: MessageData;
  finishReason?: FinishReason;
  usage?: GenerationUsage;
  error?: RuntimeError;
}

/** Options for {@link stackTraceSpans}. */
export interface StackTraceSpansOptions {
  /**
   * Optional predicate to exclude spans (along with their entire descendant
   * subtrees) when building the span tree.
   */
  exclude?: (span: NestedSpanData) => boolean;
}

/**
 * Sorts spans chronologically by `startTime`, breaking ties deterministically by `spanId`.
 */
export function sortSpansChronologically(spans: SpanData[]): void {
  spans.sort(
    (a, b) => a.startTime - b.startTime || a.spanId.localeCompare(b.spanId)
  );
}

/** Checks whether a span attribute value represents boolean `true` or `'true'`. */
export function isTruthyAttr(val: unknown): boolean {
  return (
    val === true || (typeof val === 'string' && val.toLowerCase() === 'true')
  );
}

function pruneSpanSubtree(
  node: NestedSpanData,
  exclude: (span: NestedSpanData) => boolean
): NestedSpanData | undefined {
  if (exclude(node)) return undefined;
  if (node.spans?.length) {
    node.spans = node.spans.filter((child) =>
      Boolean(pruneSpanSubtree(child, exclude))
    );
  }
  return node;
}

/** Transforms flat spans from the trace data into a tree of spans. */
export function stackTraceSpans(
  trace: TraceData,
  options?: StackTraceSpansOptions
): NestedSpanData | undefined {
  if (!trace.spans || Object.keys(trace.spans).length === 0) return undefined;
  let rootSpan: NestedSpanData | undefined = undefined;

  const treeSpans: Map<string, NestedSpanData> = new Map();
  Object.values(trace.spans).forEach((span) => {
    treeSpans.set(span.spanId, { spans: [], ...span } as NestedSpanData);
    if (!span.parentSpanId) {
      rootSpan = treeSpans.get(span.spanId);
    }
  });

  // Build the tree of spans.
  treeSpans.forEach((span) => {
    if (span.parentSpanId && span.spanId !== rootSpan?.spanId) {
      const parent = treeSpans.get(span.parentSpanId);
      if (parent) {
        parent.spans?.push(span);
      } else if (!rootSpan) {
        // This shouldn't happen, but there is a parentSpanId that we cannot
        // find. In this case, fallback to this span being the root so the UI
        // can still render properly.
        rootSpan = span;
      }
    }
  });

  // Sort children by start times for each span.
  treeSpans.forEach((span) => {
    if (span.spans) sortSpansChronologically(span.spans);
  });

  return rootSpan && options?.exclude
    ? pruneSpanSubtree(rootSpan, options.exclude)
    : rootSpan;
}

/** Extracts the display type/subtype of a span. */
export function getSpanType(span: SpanData): string {
  const attrs = span.attributes || {};
  const kind = span.spanKind;
  let kindStr = 'span';
  if (typeof kind === 'string') {
    kindStr = kind.toLowerCase();
  } else if (typeof kind === 'number') {
    const kinds = ['internal', 'server', 'client', 'producer', 'consumer'];
    kindStr = kinds[kind] || 'span';
  }
  return (
    (attrs['genkit:metadata:subtype'] as string) ||
    (attrs['genkit:type'] as string) ||
    kindStr
  );
}

/** Extracts the status icon ('✔', '✖', or '') of a span. */
export function getSpanStatus(span: SpanData): string {
  const attrs = span.attributes || {};
  const state = attrs['genkit:state'] as string;
  if (state) {
    if (state.toLowerCase() === 'success') return '✔';
    if (state.toLowerCase() === 'error' || state.toLowerCase() === 'failed')
      return '✖';
  }
  if (span.status?.code === 1 || span.status?.code === 0) return '✔';
  if (span.status?.code === 2) return '✖';
  return '';
}

/**
 * Safely parses a JSON string attribute from a span, returning the value as-is
 * if already parsed, or the raw `string` when `JSON.parse` fails (e.g. plain-text
 * tool inputs/outputs). Callers expecting an object should narrow `typeof parsed === 'object'`.
 */
export function parseSpanJson<T = unknown>(
  val: unknown
): T | string | undefined {
  if (val === undefined || val === null) return undefined;
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (!trimmed) return undefined;
    try {
      return JSON.parse(trimmed) as T;
    } catch {
      return val;
    }
  }
  return val as T;
}

/** Parses a span JSON attribute and narrows it to a non-null, non-array object. */
export function parseSpanObject<T extends object>(val: unknown): T | undefined {
  const parsed = parseSpanJson<T>(val);
  return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
    ? (parsed as T)
    : undefined;
}

/** Returns a span's `displayName` or `genkit:name` attribute. */
export function getSpanName(span: SpanData): string {
  return (
    span.displayName ||
    (span.attributes?.['genkit:name'] as string | undefined) ||
    ''
  );
}

function hasSpanTypeOrSubtype(span: SpanData, target: string): boolean {
  const attrs = span.attributes;
  return (
    attrs?.['genkit:metadata:subtype'] === target ||
    attrs?.['genkit:type'] === target
  );
}

/** Checks whether a span represents an agent boundary. */
export function isAgentSpan(span: SpanData): boolean {
  return (
    hasSpanTypeOrSubtype(span, 'agent') ||
    getSpanName(span).startsWith('/agent/')
  );
}

/** Checks whether a span represents a model execution. */
export function isModelSpan(span: SpanData): boolean {
  const name = getSpanName(span);
  return (
    hasSpanTypeOrSubtype(span, 'model') ||
    hasSpanTypeOrSubtype(span, 'background-model') ||
    name.startsWith('/model/') ||
    name.startsWith('/background-model/')
  );
}

/** Checks whether a span represents a tool execution. */
export function isToolSpan(span: SpanData): boolean {
  const name = getSpanName(span);
  return (
    hasSpanTypeOrSubtype(span, 'tool') ||
    hasSpanTypeOrSubtype(span, 'tool.v2') ||
    name.startsWith('/tool/') ||
    name.startsWith('/tool.v2/')
  );
}

/** Checks whether a span represents a `tool.v2` (multipart) execution. */
export function isToolV2Span(span: SpanData): boolean {
  return (
    hasSpanTypeOrSubtype(span, 'tool.v2') ||
    getSpanName(span).startsWith('/tool.v2/')
  );
}

/**
 * Strips Genkit's leading action-type prefix (e.g. `/agent/`, `/model/`, `/tool/`) from a span/action name.
 */
export function cleanActionName(rawName?: string): string {
  if (!rawName) return '';
  return rawName.replace(
    /^\/(agent|flow|tool\.v2|tool|prompt|model|background-model|util)\//,
    ''
  );
}

/**
 * Extracts the short tool name, stripping any leading action prefix and slash-delimited namespace.
 */
export function shortToolName(rawName?: string): string {
  if (!rawName) return '';
  const cleaned = cleanActionName(rawName);
  const lastSlash = cleaned.lastIndexOf('/');
  return lastSlash >= 0 ? cleaned.substring(lastSlash + 1) : cleaned;
}

function getSpanSessionId(span: SpanData): string | undefined {
  const sid =
    span.attributes?.['genkit:metadata:agent:sessionId'] ??
    span.attributes?.['session.id'];
  return typeof sid === 'string' && sid.length > 0 ? sid : undefined;
}

function getSpanDepth(span: SpanData, spans: Record<string, SpanData>): number {
  let depth = 0;
  const visited = new Set<string>();
  for (
    let p = span.parentSpanId;
    p && spans[p] && !visited.has(p);
    p = spans[p].parentSpanId
  ) {
    visited.add(p);
    depth++;
  }
  return depth;
}

/**
 * Discovers the outer `sessionId` from span attributes in a trace.
 * Prefers shallower spans so root/outer agents win over nested subagents.
 */
export function extractSessionIdFromTrace(
  trace?: TraceData
): string | undefined {
  if (!trace?.spans) return undefined;
  const spans = trace.spans;
  const candidates = Object.values(spans).flatMap((span) => {
    const sid = getSpanSessionId(span);
    return sid ? [{ sid, depth: getSpanDepth(span, spans), span }] : [];
  });
  candidates.sort(
    (a, b) =>
      a.depth - b.depth ||
      (a.span.startTime ?? 0) - (b.span.startTime ?? 0) ||
      a.span.spanId.localeCompare(b.span.spanId)
  );
  return candidates[0]?.sid;
}

function toRuntimeError(err: {
  status?: unknown;
  message: string;
  details?: unknown;
}): RuntimeError {
  return {
    ...(typeof err.status === 'string' ? { status: err.status } : {}),
    message: err.message,
    ...(err.details !== undefined ? { details: err.details } : {}),
  };
}

/** Extracts a `RuntimeError` from a span's structured `genkit:output.error` or failure status. */
export function extractSpanRuntimeError(
  span: SpanData,
  fallbackMessage: string,
  out?: ParsedSpanOutput
): RuntimeError | undefined {
  if (out?.error && typeof out.error.message === 'string') {
    return toRuntimeError(out.error);
  }
  if (getSpanStatus(span) === '✖') {
    const rawErrAttr = parseSpanJson<unknown>(
      span.attributes?.['genkit:error']
    );
    if (
      rawErrAttr &&
      typeof rawErrAttr === 'object' &&
      'message' in rawErrAttr &&
      typeof (rawErrAttr as { message?: unknown }).message === 'string'
    ) {
      return toRuntimeError(rawErrAttr as RuntimeError);
    }
    return {
      message:
        span.status?.message ||
        (typeof rawErrAttr === 'string' ? rawErrAttr : undefined) ||
        out?.finishMessage ||
        fallbackMessage,
    };
  }
  return undefined;
}

function normalizeFinishReason(
  finishReason?: string,
  error?: RuntimeError
): FinishReason | undefined {
  if (error || finishReason === 'failed') return 'failed';
  if (finishReason === 'cancelled') return 'aborted';
  if (finishReason === undefined) return undefined;
  const parsed = FinishReasonSchema.safeParse(finishReason);
  return parsed.success ? parsed.data : 'unknown';
}

/**
 * Extracts the output message, normalized finish reason, token usage, and error from a model span.
 */
export function getModelOutputData(modelSpan: SpanData): ModelOutputData {
  const out = parseSpanObject<ParsedSpanOutput>(
    modelSpan.attributes?.['genkit:output']
  );
  const candidate = out?.candidates?.[0];
  const error = extractSpanRuntimeError(
    modelSpan,
    'Model execution failed',
    out
  );
  return {
    message: out?.message ?? candidate?.message,
    finishReason: normalizeFinishReason(
      out?.finishReason ?? candidate?.finishReason,
      error
    ),
    usage: out?.usage ?? candidate?.usage,
    error,
  };
}

/** Normalizes a candidate message content array into valid Part objects. */
export function normalizeParts(content: unknown): Part[] {
  if (!Array.isArray(content)) {
    return typeof content === 'string' ? [{ text: content }] : [];
  }
  return content
    .map((p) => (typeof p === 'string' ? { text: p } : p))
    .filter((p): p is Part =>
      Boolean(p && typeof p === 'object' && !Array.isArray(p))
    );
}

/** Extracts text from an array of Parts. */
export function extractTextFromParts(parts: Part[] | undefined): string {
  if (!Array.isArray(parts)) return '';
  return parts
    .map((p) => (typeof p?.text === 'string' ? p.text : ''))
    .filter(Boolean)
    .join('\n')
    .trim();
}

/** Parses `output` and optional `content` parts from a tool execution span. */
export function parseToolSpanResult(span?: SpanData): {
  output?: unknown;
  content?: Part[];
} {
  const parsed = parseSpanJson(span?.attributes?.['genkit:output']);
  if (
    span &&
    isToolV2Span(span) &&
    parsed &&
    typeof parsed === 'object' &&
    !Array.isArray(parsed) &&
    ('output' in parsed || 'content' in parsed || 'metadata' in parsed)
  ) {
    const envelope = parsed as { output?: unknown; content?: unknown };
    const content = Array.isArray(envelope.content)
      ? normalizeParts(envelope.content)
      : undefined;
    return {
      output: envelope.output,
      ...(content && content.length > 0 ? { content } : {}),
    };
  }
  return parsed !== undefined ? { output: parsed } : {};
}

/** Sums GenerationUsage records across multiple steps or trajectories. */
export function aggregateUsage(
  usages: Array<GenerationUsage | undefined>
): GenerationUsage | undefined {
  const result: Record<string, unknown> = {};
  const custom: Record<string, number> = {};
  for (const u of usages) {
    if (!u) continue;
    for (const [k, v] of Object.entries(u)) {
      if (typeof v === 'number') {
        result[k] = ((result[k] as number) ?? 0) + v;
      } else if (k === 'custom' && v && typeof v === 'object') {
        for (const [ck, cv] of Object.entries(v as Record<string, unknown>)) {
          if (typeof cv === 'number') custom[ck] = (custom[ck] ?? 0) + cv;
        }
      }
    }
  }
  if (Object.keys(custom).length > 0) result.custom = custom;
  return Object.keys(result).length > 0
    ? (result as GenerationUsage)
    : undefined;
}
