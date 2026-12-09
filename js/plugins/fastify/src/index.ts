/**
 * Copyright 2025 Google LLC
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

import type { FastifyReply, FastifyRequest, RouteHandlerMethod } from 'fastify';
import type { Action, GenkitSchema } from 'genkit';
import {
  actionHandler,
  type Access,
  type GenkitRouter,
  type HandlerOptions,
} from 'genkit/http';
import {
  sendWebResponse,
  toWebRequest,
  type ParsedBody,
} from 'genkit/http/node';

/**
 * Serves a single action (usually a flow) on a Fastify route. `options` must
 * say who may call it: a `contextProvider`, or `public: true`.
 *
 * ```ts
 * app.post('/hello', fastifyHandler(helloFlow, { public: true }));
 * app.post('/story', fastifyHandler(storyFlow, { contextProvider: bearerAuth }));
 * ```
 */
export function fastifyHandler<
  I extends GenkitSchema,
  O extends GenkitSchema,
  S extends GenkitSchema,
  Init extends GenkitSchema,
>(
  action: Action<I, O, S, any, Init>,
  options: Access<I> & HandlerOptions
): RouteHandlerMethod;

/**
 * Serves a {@link GenkitRouter} from a Fastify wildcard route. Fastify keeps
 * the full URL, so give the router a `basePath` that matches the route
 * prefix. Requests the router doesn't handle go to Fastify's not-found
 * handler.
 *
 * ```ts
 * const api = genkitRouter({ basePath: '/api', contextProvider: bearerAuth })
 *   .add(helloFlow, { public: true })
 *   .add(storyFlow);
 *
 * app.all('/api/*', fastifyHandler(api));
 * ```
 */
export function fastifyHandler(router: GenkitRouter): RouteHandlerMethod;

export function fastifyHandler<
  I extends GenkitSchema,
  O extends GenkitSchema,
  S extends GenkitSchema,
  Init extends GenkitSchema,
>(
  target: Action<I, O, S, any, Init> | GenkitRouter,
  options?: Access<I> & HandlerOptions
): RouteHandlerMethod {
  // Actions are callable; a router is a plain object.
  const handle: (request: Request) => Promise<Response | undefined> =
    typeof target === 'function'
      ? actionHandler(target, requireOptions(target, options))
      : (request) => target.handle(request);

  return async (request: FastifyRequest, reply: FastifyReply) => {
    const abort = new AbortController();
    // 'close' also fires after a normal finish; only an early one means the
    // client went away. sendWebResponse also cancels streaming bodies.
    const onClose = () => {
      if (!reply.raw.writableFinished) {
        abort.abort(new Error('Client disconnected'));
      }
    };
    // The client may have left while hooks ran; 'close' won't fire again.
    if (reply.raw.closed || reply.raw.destroyed) onClose();
    else reply.raw.once('close', onClose);
    try {
      return await respond(handle, request, reply, abort.signal);
    } finally {
      reply.raw.off('close', onClose);
    }
  };
}

async function respond(
  handle: (request: Request) => Promise<Response | undefined>,
  request: FastifyRequest,
  reply: FastifyReply,
  signal: AbortSignal
): Promise<FastifyReply> {
  const response = await handle(
    toWebRequest(request.raw, {
      signal,
      body: parsedBody(request.body, request.headers['content-type']),
    })
  );
  if (!response) {
    // Returning the reply tells Fastify the not-found handler owns it now.
    // Resolving with nothing would fail the request (500) if that handler
    // is async and awaits before sending.
    reply.callNotFound();
    return reply;
  }
  if (!isEventStream(response)) {
    // Fastify sends a web Response natively and keeps its hooks (onSend,
    // onResponse, logging) in the loop.
    return reply.send(response);
  }
  // Fastify can send a streaming Response too, but it only writes headers
  // with the first chunk. Genkit clients read `x-genkit-stream-id` and
  // trace headers before the first frame, which can take a while (model
  // latency, durable stream resubscribe), so take over the socket and flush
  // headers right away. onSend/onResponse hooks don't run for these.
  const pending = reply.getHeaders(); // e.g. CORS headers set by a hook
  reply.hijack();
  try {
    for (const [key, value] of Object.entries(pending)) {
      if (value !== undefined) reply.raw.setHeader(key, value);
    }
    await sendWebResponse(reply.raw, response);
  } catch (e) {
    // Fastify's error handling is bypassed after hijack(), so don't leave
    // the socket hanging (e.g. on a header value Node rejects).
    request.log.error(e, 'Genkit streaming response failed');
    // writeHead(500).end() finishes normally, so the 'close' listener won't
    // abort; cancel the body to stop the action / stream subscription.
    void response.body?.cancel().catch(() => {});
    if (reply.raw.headersSent) reply.raw.destroy();
    else reply.raw.writeHead(500).end();
  }
  return reply;
}

function isEventStream(response: Response): boolean {
  return (
    response.body !== null &&
    (response.headers.get('content-type') ?? '')
      .toLowerCase()
      .startsWith('text/event-stream')
  );
}

/** Plain JS callers can skip `options`; TS callers can't. */
function requireOptions<I extends GenkitSchema>(
  action: Action<I, any, any, any, any>,
  options: (Access<I> & HandlerOptions) | undefined
): Access<I> & HandlerOptions {
  if (options) return options;
  throw new Error(
    `fastifyHandler('${action.__action.name}') has no contextProvider. Pass one or set public: true.`
  );
}

/**
 * Fastify has already consumed the request stream by the time a handler
 * runs, so the body is always taken from `request.body`. A missing body
 * becomes an empty one, which the Genkit handler rejects with 400.
 *
 * Fastify's JSON parser accepts top-level string primitives, so a JSON body
 * of `"{\"data\":1}"` arrives as the JS string `{"data":1}`. Re-encode it so
 * the Genkit handler sees the string primitive (and rejects it) instead of
 * parsing it a second time. Strings from other content types (text/plain)
 * are the raw body and pass through.
 */
function parsedBody(
  body: unknown,
  contentType: string | undefined
): ParsedBody {
  if (typeof body === 'string') {
    return isJsonContentType(contentType) ? JSON.stringify(body) : body;
  }
  if (typeof body === 'object' && body !== null) return body;
  return body === undefined ? '' : JSON.stringify(body);
}

function isJsonContentType(contentType: string | undefined): boolean {
  const mime = (contentType ?? '').split(';')[0].trim().toLowerCase();
  return mime === 'application/json' || mime.endsWith('+json');
}
