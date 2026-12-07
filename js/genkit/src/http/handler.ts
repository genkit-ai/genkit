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

// Fetch API only: this directory must not import Node builtins (enforced by
// the `http-web-standard` dependency-cruiser rule), so handlers run on any
// runtime with WHATWG Request/Response.

import type { Action } from '../core/action.js';
import { AsyncTaskQueue } from '../core/async.js';
import type {
  ActionContext,
  ContextProvider,
  RequestData,
} from '../core/context.js';
import {
  GenkitError,
  getCallableJSON,
  getErrorMessage,
  getErrorStack,
  getHttpStatus,
  type HttpErrorWireFormat,
} from '../core/error.js';
import { logger } from '../core/logging.js';
import type { GenkitSchema } from '../core/schema.js';
import {
  StreamNotFoundError,
  type ActionStreamInput,
  type StreamManager,
} from '../core/streaming.js';
import { resolveAccess, type Access } from './access.js';
import { SSE_HEADERS, SseStream } from './sse.js';

/** A WHATWG fetch handler, the native handler shape of most JS runtimes. */
export type FetchHandler = (request: Request) => Promise<Response>;

/** Options for serving a single action. */
export interface HandlerOptions {
  /**
   * Enables durable streams: streaming responses carry an
   * `x-genkit-stream-id` header, and a client that sends it back reconnects
   * to the in-flight (or finished) stream.
   */
  streamManager?: StreamManager;
}

/**
 * Serves one action (flow, model, agent, any action) over the Genkit HTTP
 * protocol as a fetch handler. POST `{"data": ..., "init": ...}` returns
 * `{"result": ...}`, or server-sent events with `Accept: text/event-stream`
 * or `?stream=true`.
 *
 * `options` must say who may call the action: a `contextProvider`, or
 * `public: true`.
 *
 * ```ts
 * import { actionHandler } from 'genkit/http';
 *
 * // Next.js App Router: app/api/story/route.ts
 * export const POST = actionHandler(storyFlow, { contextProvider: bearerAuth });
 *
 * // Hono
 * const hello = actionHandler(helloFlow, { public: true });
 * app.post('/hello', (c) => hello(c.req.raw));
 * ```
 */
export function actionHandler<
  I extends GenkitSchema,
  O extends GenkitSchema,
  S extends GenkitSchema,
  Init extends GenkitSchema,
>(
  action: Action<I, O, S, any, Init>,
  options: Access<I> & HandlerOptions
): FetchHandler {
  const { contextProvider } = resolveAccess(options, {
    label: `actionHandler('${action.__action.name}')`,
    missingHint: 'Pass one or set public: true.',
  });
  const resolved: ActionRequestOptions = {
    contextProvider,
    streamManager: options.streamManager,
  };
  return (request) => handleActionRequest(request, action, resolved);
}

/** Per-request options for {@link handleActionRequest}. */
export interface ActionRequestOptions {
  /**
   * The provider that runs for every request, already resolved (see
   * `resolveAccess`). `undefined` means the route is public and the action
   * runs with an empty context.
   */
  contextProvider: ContextProvider | undefined;
  streamManager?: StreamManager;
}

/**
 * Handles one request for `action`. Ignores the URL path (the caller has
 * already routed it) except for the `stream` query parameter.
 */
export async function handleActionRequest(
  request: Request,
  action: Action,
  options: ActionRequestOptions
): Promise<Response> {
  if (request.method !== 'POST') {
    return new Response(null, { status: 405, headers: { Allow: 'POST' } });
  }

  const body = await readBody(request);
  if ('error' in body) {
    logger.debug(`Rejected request body: ${body.error.message}`);
    return jsonResponse(body.error, 400);
  }

  let context: ActionContext;
  try {
    context = await resolveContext(request, body.input, options);
  } catch (e) {
    return contextErrorResponse(e);
  }

  if (!wantsStream(request)) {
    return runUnary(action, body, context, request.signal);
  }
  const streamId = request.headers.get('x-genkit-stream-id');
  if (options.streamManager && streamId) {
    return resubscribe(options.streamManager, streamId, request.signal);
  }
  return runStreaming(
    action,
    body,
    context,
    request.signal,
    options.streamManager
  );
}

interface RequestBody {
  input: unknown;
  init: unknown;
}

async function readBody(
  request: Request
): Promise<RequestBody | { error: HttpErrorWireFormat }> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(await request.text());
  } catch {
    return invalidBody('Request body must be valid JSON.');
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    return invalidBody(
      'Request body must be a JSON object: {"data": ..., "init": ...}.'
    );
  }
  // A missing `data` means no input: the JS client omits it when `input` is
  // undefined (JSON.stringify drops the key), as for flows without input.
  const fields: Record<string, unknown> = { ...parsed };
  return { input: fields.data, init: fields.init };
}

function invalidBody(message: string): { error: HttpErrorWireFormat } {
  return { error: { status: 'INVALID_ARGUMENT', message } };
}

async function resolveContext(
  request: Request,
  input: unknown,
  { contextProvider }: ActionRequestOptions
): Promise<ActionContext> {
  if (!contextProvider) return {};
  const headers: Record<string, string> = {};
  // Headers yields lowercased names, with repeated values comma-joined.
  request.headers.forEach((value, key) => {
    headers[key] = value;
  });
  const requestData: RequestData = { method: 'POST', headers, input };
  // `?? {}` covers plain JS providers that return nothing.
  return (await contextProvider(requestData)) ?? {};
}

function contextErrorResponse(e: unknown): Response {
  if (e instanceof GenkitError) {
    // Expected rejections (UNAUTHENTICATED etc.) keep their status and message.
    logger.debug(`Context provider rejected the request: ${e.message}`);
    return jsonResponse(getCallableJSON(e), getHttpStatus(e));
  }
  // Only GenkitError messages are meant for clients. Others may come from
  // JWT or database libraries and carry key ids, hosts or queries.
  logger.error(
    `Context provider failed with error: ${getErrorMessage(e)}\n${getErrorStack(e)}`
  );
  return jsonResponse(
    { status: 'PERMISSION_DENIED', message: 'Permission denied' },
    403
  );
}

function wantsStream(request: Request): boolean {
  const accept = request.headers.get('accept') ?? '';
  return (
    accept.toLowerCase().includes('text/event-stream') ||
    new URL(request.url).searchParams.get('stream') === 'true'
  );
}

async function runUnary(
  action: Action,
  { input, init }: RequestBody,
  context: ActionContext,
  abortSignal: AbortSignal
): Promise<Response> {
  try {
    const { result, telemetry } = await action.run(input, {
      context,
      init,
      abortSignal,
    });
    // JSON.stringify drops `result: undefined`, so a void flow would send `{}`.
    // Send `null` instead, like the SSE result frame.
    return jsonResponse(
      { result: result ?? null },
      200,
      traceHeaders(telemetry)
    );
  } catch (e) {
    logger.error(
      `Non-streaming request failed with error: ${getErrorMessage(e)}\n${getErrorStack(e)}`
    );
    // Kept bare (not wrapped in `{error}`): clients detect a Genkit error
    // body by its top-level `status`. Non-Genkit errors become a generic
    // INTERNAL without the original message.
    return jsonResponse(getCallableJSON(e), getHttpStatus(e));
  }
}

interface TraceIds {
  traceId: string;
  spanId: string;
}

async function runStreaming(
  action: Action,
  { input, init }: RequestBody,
  context: ActionContext,
  requestSignal: AbortSignal,
  streamManager: StreamManager | undefined
): Promise<Response> {
  let durable: DurableStream | undefined;
  if (streamManager) {
    try {
      durable = await openDurableStream(streamManager);
    } catch (e) {
      logger.error(
        `Failed to open a durable stream: ${getErrorMessage(e)}\n${getErrorStack(e)}`
      );
      return jsonResponse(getCallableJSON(e), getHttpStatus(e));
    }
  }

  // Stop the run when the client goes away, so nobody pays for a model loop
  // no one reads. Durable streams are the exception: the run keeps writing
  // to the stream manager so the client can resubscribe.
  const abort = new AbortController();
  const clientGone = () => abort.abort(new Error('Client disconnected'));
  if (!durable) {
    if (requestSignal.aborted) clientGone();
    requestSignal.addEventListener('abort', clientGone, { once: true });
  }
  const sse = new SseStream(durable ? undefined : clientGone);

  // Trace ids are known once the root span starts, but headers go out with
  // the Response. Wait for onTraceStart, falling back to no ids if the
  // action emits or settles without calling it (a custom `run` may not), so
  // the request never hangs on it. Resolving twice is a no-op.
  let resolveTrace: (ids: TraceIds | undefined) => void = () => {};
  const traceStarted = new Promise<TraceIds | undefined>((resolve) => {
    resolveTrace = resolve;
  });

  const run = action.run(input, {
    context,
    init,
    abortSignal: abort.signal,
    onTraceStart: (ids) => resolveTrace(ids),
    onChunk: (chunk) => {
      resolveTrace(undefined);
      sse.send({ message: chunk });
      durable?.write(chunk);
    },
  });
  run
    .then(
      async ({ result }) => {
        resolveTrace(undefined);
        await settleDurable(() => durable?.done(result));
        sse.end({ result });
      },
      async (e: unknown) => {
        resolveTrace(undefined);
        await settleDurable(() => durable?.error(e));
        logStreamError(e, abort.signal.aborted);
        sse.end({ error: getCallableJSON(e) });
      }
    )
    .catch((e: unknown) => {
      logger.error(`Error in streaming handler: ${getErrorMessage(e)}`);
    })
    .finally(() => {
      requestSignal.removeEventListener('abort', clientGone);
      // A no-op unless something above threw before ending the stream.
      sse.close();
    });

  const headers: Record<string, string> = {
    ...SSE_HEADERS,
    ...traceHeaders(await traceStarted),
  };
  if (durable) headers['x-genkit-stream-id'] = durable.id;
  return new Response(sse.body, { status: 200, headers });
}

/**
 * Writes the final event to a durable stream. A stream manager failure (e.g.
 * a store timeout) is logged rather than thrown so the live client still gets
 * its final frame and the response closes. Resubscribers may then miss the
 * end of the stream; that is the stream manager's failure to report.
 */
async function settleDurable(
  settle: () => Promise<void> | undefined
): Promise<void> {
  try {
    await settle();
  } catch (e) {
    logger.error(
      `Failed to write the final event to the durable stream: ${getErrorMessage(e)}`
    );
  }
}

/** A stream manager stream, written in order through a task queue. */
interface DurableStream {
  id: string;
  write(chunk: unknown): void;
  /** Resolve once everything queued so far, and the final event, is written. */
  done(result: unknown): Promise<void>;
  error(e: unknown): Promise<void>;
}

async function openDurableStream(
  streamManager: StreamManager
): Promise<DurableStream> {
  const id = globalThis.crypto.randomUUID();
  const stream: ActionStreamInput<unknown, unknown> =
    await streamManager.open(id);
  const queue = new AsyncTaskQueue();
  return {
    id,
    // The queue swallows task failures, so log them here. A failed chunk
    // write does not stop the live response; resubscribers miss that chunk.
    write: (chunk) =>
      queue.enqueue(async () => {
        try {
          await stream.write(chunk);
        } catch (e) {
          logger.error(
            `Failed to write a chunk to the durable stream: ${getErrorMessage(e)}`
          );
        }
      }),
    done: async (result) => {
      queue.enqueue(() => stream.done(result));
      await queue.merge();
    },
    error: async (e) => {
      queue.enqueue(() => stream.error(e));
      await queue.merge();
    },
  };
}

/**
 * Replays a durable stream (from the start) to a reconnecting client. The
 * subscription is detached when the client aborts the request or cancels
 * the body; the run itself is unaffected.
 */
async function resubscribe(
  streamManager: StreamManager,
  streamId: string,
  requestSignal: AbortSignal
): Promise<Response> {
  let unsubscribe: (() => void) | undefined;
  let detached = false;
  const detach = () => {
    if (detached) return;
    detached = true;
    requestSignal.removeEventListener('abort', onAbort);
    unsubscribe?.();
  };
  const onAbort = () => {
    detach();
    sse.close();
  };
  const sse = new SseStream(detach);
  // Ending normally needs no unsubscribe, only the listener cleanup.
  const finish = () => requestSignal.removeEventListener('abort', onAbort);
  const response = () =>
    new Response(sse.body, {
      status: 200,
      headers: { ...SSE_HEADERS, 'x-genkit-stream-id': streamId },
    });
  if (requestSignal.aborted) {
    // Nobody is listening; skip the subscription entirely.
    onAbort();
    return response();
  }
  requestSignal.addEventListener('abort', onAbort, { once: true });
  try {
    const subscription = await streamManager.subscribe<unknown, unknown>(
      streamId,
      {
        onChunk: (chunk) => sse.send({ message: chunk }),
        onDone: (result) => {
          finish();
          sse.end({ result });
        },
        onError: (e) => {
          finish();
          logStreamError(e, false);
          sse.end({ error: getCallableJSON(e) });
        },
      }
    );
    unsubscribe = subscription.unsubscribe;
    if (detached) unsubscribe();
  } catch (e) {
    finish();
    if (e instanceof StreamNotFoundError) {
      return new Response(null, { status: 204 });
    }
    // Other failures (e.g. DEADLINE_EXCEEDED from a stalled stream) are
    // reported in-band like any stream failure.
    logStreamError(e, false);
    sse.end({ error: getCallableJSON(e) });
  }
  return response();
}

function logStreamError(e: unknown, clientGone: boolean): void {
  const message = `Streaming request failed with error: ${getErrorMessage(e)}`;
  if (clientGone) {
    // Expected after a disconnect; nobody is left to read the error.
    logger.debug(message);
  } else {
    logger.error(`${message}\n${getErrorStack(e)}`);
  }
}

/** Omits blank ids (an action that never started a span). */
function traceHeaders(ids: TraceIds | undefined): Record<string, string> {
  const headers: Record<string, string> = {};
  if (ids?.traceId) headers['x-genkit-trace-id'] = ids.traceId;
  if (ids?.spanId) headers['x-genkit-span-id'] = ids.spanId;
  return headers;
}

function jsonResponse(
  body: unknown,
  status: number,
  headers: Record<string, string> = {}
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  });
}
