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

import { performance } from 'node:perf_hooks';
import { getAsyncContext } from '../async-context.js';
import type { SpanFailureMarks } from '../error.js';
import { DirectTelemetryInstrumentation } from './direct-instrumentation.js';
import {
  ATTR_PREFIX,
  SPAN_TYPE_ATTR,
  firstNonEmpty,
  spanMetadataAlsKey,
  type GenkitSpanContext,
  type Instrumentation,
  type InstrumentationSpanInfo,
} from './instrumentation-api.js';
import { telemetryServerUrl } from './telemetry-server.js';
import type { PathMetadata, SpanMetadata, TraceMetadata } from './types.js';

export { DirectTelemetryInstrumentation } from './direct-instrumentation.js';
export {
  ATTR_PREFIX,
  SPAN_TYPE_ATTR,
  spanMetadataAlsKey,
  type GenkitLogRecord,
  type GenkitSpanContext,
  type Instrumentation,
  type InstrumentationNext,
  type InstrumentationSpanInfo,
  type LogRecordingInstrumentation,
} from './instrumentation-api.js';

type SpanContext = {
  metadata: SpanMetadata;
  labels?: Record<string, string>;
  spanId?: string;
  /** The span handed to the `runInNewSpan` callback; see `recordSpanError`. */
  span?: ActiveSpan;
} & TraceMetadata;

interface RunInNewSpanOpts {
  metadata: SpanMetadata;
  labels?: Record<string, string>;
}

/**
 * The span a `runInNewSpan` callback gets. Unlike a provider's context,
 * `recordError` is always present: the dispatcher implements it and forwards
 * to the providers that support it.
 *
 * @hidden
 */
export type ActiveSpan = Required<GenkitSpanContext>;

type RunInNewSpanFn<T> = (
  metadata: SpanMetadata,
  span: ActiveSpan
) => Promise<T>;

// ---------------------------------------------------------------------------
// Provider registry (global-keyed so it survives module duplication).
// ---------------------------------------------------------------------------

const configuredInstrumentationKey = '__GENKIT_CONFIGURED_INSTRUMENTATION';
const directInstrumentationKey = '__GENKIT_DIRECT_INSTRUMENTATION';

/**
 * Sets the instrumentation that records Genkit spans and logs (e.g.
 * `GenAiInstrumentation` from `@genkit-ai/otel`). Without one, nothing is
 * recorded outside the Developer UI. `DirectTelemetryInstrumentation` is still
 * prepended in dev (when a telemetry server is configured), so a typical dev
 * chain is `[Direct, configured]`.
 *
 * @hidden
 */
export function configureInstrumentation(i: Instrumentation) {
  global[configuredInstrumentationKey] = i;
}

/**
 * Clears configured/auto-injected instrumentation. Tests only.
 *
 * @hidden
 */
export function resetInstrumentation() {
  delete global[configuredInstrumentationKey];
  delete global[directInstrumentationKey];
}

/**
 * Lazily instantiates the dev instrumentation, only when a telemetry server is
 * configured, so prod chains never include the Direct sink.
 */
function directInstrumentation(): Instrumentation | undefined {
  const serverConfigured =
    !!telemetryServerUrl || !!process.env.GENKIT_TELEMETRY_SERVER;
  if (!serverConfigured) return undefined;
  if (!global[directInstrumentationKey]) {
    global[directInstrumentationKey] = new DirectTelemetryInstrumentation();
  }
  return global[directInstrumentationKey];
}

/**
 * Resolves the active instrumentation chain for this call: the configured
 * instrumentation (if any), with `DirectTelemetryInstrumentation` prepended
 * when a telemetry server is configured, so ids from Direct win in dev. The
 * chain may be empty, in which case spans are not recorded anywhere.
 *
 * @hidden
 */
export function activeInstrumentations(): Instrumentation[] {
  const chain: Instrumentation[] = [];
  const direct = directInstrumentation();
  if (direct) chain.push(direct);
  const configured: Instrumentation | undefined =
    global[configuredInstrumentationKey];
  if (configured) chain.push(configured);
  return chain;
}

// ---------------------------------------------------------------------------
// Dispatcher.
// ---------------------------------------------------------------------------

/**
 * Runs the provided function in a new span.
 * @hidden
 */
export async function runInNewSpan<T>(
  opts: RunInNewSpanOpts,
  fn: RunInNewSpanFn<T>
): Promise<T> {
  const parentStep =
    getAsyncContext().getStore<SpanContext>(spanMetadataAlsKey);
  if (!parentStep) opts.metadata.isRoot ||= true;

  // Genkit-semantic setup (backend independent). Providers only encode the
  // metadata/labels we build here.
  opts.metadata.path = buildPath(
    opts.metadata.name,
    parentStep?.metadata?.path || '',
    opts.labels
  );

  const isGenkitSpan = !!opts.labels?.[SPAN_TYPE_ATTR];
  const labels = { ...opts.labels };
  if (isGenkitSpan && parentStep) {
    const parentIsGenkit = !!parentStep.labels?.[SPAN_TYPE_ATTR];
    if (!parentIsGenkit && parentStep.spanId) {
      // Stitch orphaned genkit spans back to their nearest genkit ancestor.
      // Encoded as a label so every provider records it identically.
      labels[ATTR_PREFIX + ':lastKnownParentSpanId'] = parentStep.spanId;
    }
  }

  const spanContext = {
    ...parentStep,
    metadata: opts.metadata,
    labels,
  } as SpanContext;

  const info: InstrumentationSpanInfo = {
    metadata: opts.metadata,
    labels,
  };

  // Innermost callback: every provider span/context is collected by now, so we
  // resolve the composite ids, seed the ALS store for children, run `fn`, and
  // set success/error state before the providers finalize their spans.
  const runBody = async (contexts: GenkitSpanContext[]): Promise<T> => {
    const compositeCtx = makeCompositeContext(contexts);
    if (isGenkitSpan) {
      spanContext.spanId = compositeCtx.spanId || undefined;
    }

    return await getAsyncContext().run(spanMetadataAlsKey, spanContext, () =>
      runWithGenkitState(opts.metadata, spanContext, compositeCtx, fn)
    );
  };

  return await dispatch(activeInstrumentations(), info, runBody);
}

/**
 * Nests each provider's `runInNewSpan` (outermost first), collecting the
 * context each hands to `next`, and invokes `runBody` at the center. An empty
 * chain runs `runBody` directly.
 */
async function dispatch<T>(
  chain: Instrumentation[],
  info: InstrumentationSpanInfo,
  runBody: (contexts: GenkitSpanContext[]) => Promise<T>
): Promise<T> {
  const contexts: GenkitSpanContext[] = [];

  const at =
    (i: number) =>
    async (ctx: GenkitSpanContext): Promise<T> => {
      contexts[i] = ctx;
      if (i + 1 < chain.length) {
        return chain[i + 1].runInNewSpan(info, at(i + 1));
      }
      return runBody(contexts);
    };

  if (chain.length === 0) return runBody(contexts);
  return chain[0].runInNewSpan(info, at(0));
}

/**
 * Genkit success/error bookkeeping that used to live inline in `runInNewSpan`.
 * Runs around `fn`; providers see the rethrown error and finalize afterwards.
 */
async function runWithGenkitState<T>(
  metadata: SpanMetadata,
  spanContext: SpanContext,
  ctx: GenkitSpanContext,
  fn: RunInNewSpanFn<T>
): Promise<T> {
  // The first failure the body recorded but did not throw
  // (`span.recordError`); later ones are usually its consequences.
  let recorded: { error: unknown } | undefined;
  // Once the body settles the span is finalized (or about to be), so a late
  // record (e.g. from a detached promise that inherited this async context)
  // is dropped: it can't reach the export, and stamping the error would stop
  // the live span it is later thrown through from claiming to be its source.
  let settled = false;
  const span = toActiveSpan(ctx, (error) => {
    if (settled) return;
    recorded ??= { error };
    markFailed(metadata, error);
    ctx.recordError?.(error);
  });
  spanContext.span = span;
  try {
    const output = await fn(metadata, span);
    settled = true;
    if (metadata.state !== 'error') {
      metadata.state = 'success';
    }
    recordPath(metadata, spanContext, recorded);
    return output;
  } catch (e) {
    settled = true;
    recordPath(metadata, spanContext, { error: e });
    markFailed(metadata, e);
    throw e;
  }
}

/**
 * Marks the span errored. The first failing span is the source of failure:
 * the error is stamped so parent spans that catch it (rethrown, or recorded
 * via `recordError`) don't also claim to be the source.
 */
function markFailed(metadata: SpanMetadata, error: unknown): void {
  metadata.state = 'error';
  if (typeof error === 'object' && error !== null) {
    const marks = error as SpanFailureMarks;
    if (!marks.ignoreFailedSpan) {
      metadata.isFailureSource = true;
    }
    try {
      marks.ignoreFailedSpan = true;
    } catch {
      // A frozen error can't be stamped; recording it must not throw.
    }
  }
}

/**
 * Composite-resolved ids ('' when no provider reported one), with attribute
 * writes and recorded errors fanned out to every provider in the chain.
 */
function makeCompositeContext(
  contexts: GenkitSpanContext[]
): GenkitSpanContext {
  // A third-party provider may call next() without a ctx, so guard each access.
  return {
    get traceId() {
      return firstNonEmpty(contexts.map((c) => c?.traceId));
    },
    get spanId() {
      return firstNonEmpty(contexts.map((c) => c?.spanId));
    },
    setMetadata(values: Record<string, unknown>) {
      for (const c of contexts) c?.setMetadata(values);
    },
    recordError(error: unknown) {
      // Called from the body, which goes on to return normally: a provider
      // failure must not turn a handled failure into a thrown one. Not logged:
      // the logger routes through the instrumentation chain (and imports it).
      for (const c of contexts) {
        try {
          c?.recordError?.(error);
        } catch {
          // ignored
        }
      }
    },
  };
}

const INVALID_TRACE_ID = '0'.repeat(32);
const INVALID_SPAN_ID = '0'.repeat(16);

/**
 * The span handed to `fn`. Untraced spans report the all-zero W3C "invalid"
 * ids rather than '': that is what callers always saw (OTel's no-op span), and
 * they forward them as-is, e.g. as `x-genkit-trace-id` headers and in
 * `ActionResult.telemetry`.
 */
function toActiveSpan(
  ctx: GenkitSpanContext,
  recordError: (error: unknown) => void
): ActiveSpan {
  return {
    get traceId() {
      return ctx.traceId || INVALID_TRACE_ID;
    },
    get spanId() {
      return ctx.spanId || INVALID_SPAN_ID;
    },
    setMetadata: (values) => ctx.setMetadata(values),
    recordError,
  };
}

/**
 * Marks the current span failed (error state, plus error status and an
 * exception event in providers that support it) without throwing. For code
 * that handles a failure and returns it as data, so the trace still shows
 * where things went wrong. A no-op outside a span.
 *
 * Same as calling `recordError` on the span a `runInNewSpan` callback gets;
 * this finds the current span via async context instead.
 *
 * ```ts
 * try {
 *   return { result: await lookup(id) };
 * } catch (e) {
 *   recordSpanError(e);
 *   return { error: e instanceof Error ? e.message : String(e) };
 * }
 * ```
 *
 * @hidden
 */
export function recordSpanError(error: unknown): void {
  getAsyncContext()
    .getStore<SpanContext>(spanMetadataAlsKey)
    ?.span?.recordError(error);
}

/**
 * Sets provided attribute value in the current span.
 *
 * @hidden
 */
export function setCustomMetadataAttribute(key: string, value: string) {
  const currentStep = getCurrentSpan();
  if (!currentStep) {
    return;
  }
  if (!currentStep.metadata) {
    currentStep.metadata = {};
  }
  currentStep.metadata[key] = value;
}

/**
 * Sets provided attribute values in the current span.
 *
 * @hidden
 */
export function setCustomMetadataAttributes(values: Record<string, string>) {
  const currentStep = getCurrentSpan();
  if (!currentStep) {
    return;
  }
  if (!currentStep.metadata) {
    currentStep.metadata = {};
  }
  for (const [key, value] of Object.entries(values)) {
    currentStep.metadata[key] = value;
  }
}

/**
 * Converts a fully annotated path to a friendly display version for logs
 *
 * @hidden
 */
export function toDisplayPath(path: string): string {
  const pathPartRegex = /\{([^\,}]+),[^\}]+\}/g;
  return Array.from(path.matchAll(pathPartRegex), (m) => m[1]).join(' > ');
}

function getCurrentSpan(): SpanMetadata {
  const step = getAsyncContext().getStore<SpanContext>(spanMetadataAlsKey);
  if (!step) {
    throw new Error('running outside step context');
  }
  return step.metadata;
}

function buildPath(
  name: string,
  parentPath: string,
  labels?: Record<string, string>
) {
  const stepType =
    labels && labels['genkit:type']
      ? `,t:${labels['genkit:metadata:subtype'] === 'flow' ? 'flow' : labels['genkit:type']}`
      : '';
  return parentPath + `/{${name}${stepType}}`;
}

function recordPath(
  spanMeta: SpanMetadata,
  spanContext: SpanContext,
  failure?: { error: unknown }
) {
  const path = spanMeta.path || '';
  const decoratedPath = decoratePathWithSubtype(spanMeta);
  // Only add the path if a child has not already been added. In the event that
  // an error is rethrown, we don't want to add each step in the unwind.
  const paths = Array.from(spanContext?.paths || new Set<PathMetadata>());
  const status = failure ? 'failure' : 'success';
  if (!paths.some((p) => p.path.startsWith(path) && p.status === status)) {
    const now = performance.now();
    const start = spanContext?.timestamp || now;
    spanContext?.paths?.add({
      path: decoratedPath,
      error: errorNameOf(failure?.error),
      latency: now - start,
      status,
    });
  }
  spanMeta.path = decoratedPath;
}

function errorNameOf(error: unknown): string | undefined {
  if (typeof error !== 'object' || error === null) return undefined;
  const name = (error as { name?: unknown }).name;
  return typeof name === 'string' ? name : undefined;
}

function decoratePathWithSubtype(metadata: SpanMetadata): string {
  if (!metadata.path) {
    return '';
  }

  const pathComponents = metadata.path.split('}/{');

  if (pathComponents.length == 1) {
    return metadata.path;
  }

  const stepSubtype =
    metadata.metadata && metadata.metadata['subtype']
      ? `,s:${metadata.metadata['subtype']}`
      : '';
  const root = `${pathComponents.slice(0, -1).join('}/{')}}/`;
  const decoratedStep = `{${pathComponents.at(-1)?.slice(0, -1)}${stepSubtype}}`;
  return root + decoratedStep;
}
