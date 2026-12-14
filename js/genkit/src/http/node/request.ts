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

import type { IncomingMessage } from 'node:http';

/** Body that a framework already read off the request (e.g. `express.json()`). */
export type ParsedBody = string | Uint8Array | object;

export interface WebRequestOptions {
  /** Aborts `request.signal`; fire it when the client disconnects. */
  signal?: AbortSignal;
  /**
   * The request body, when a framework already consumed the stream. Strings
   * and bytes are sent as is, anything else as JSON. When omitted the body
   * is streamed from `req` on first read.
   */
  body?: ParsedBody;
}

/**
 * Builds a Fetch API `Request` from a Node request. The URL comes from
 * `req.url`, so a framework that strips its mount path (Express `app.use`)
 * is respected.
 *
 * With {@link sendWebResponse}, this bridges `genkit/http` handlers to Node
 * frameworks that `toNodeHandler` doesn't fit, e.g. Koa:
 *
 * ```ts
 * import { sendWebResponse, toWebRequest } from 'genkit/http/node';
 *
 * app.use(async (ctx, next) => {
 *   // Without a body parser in front, the body is streamed from ctx.req.
 *   const response = await api.handle(toWebRequest(ctx.req));
 *   if (!response) return next();
 *   ctx.respond = false; // we write the response ourselves
 *   await sendWebResponse(ctx.res, response);
 * });
 * ```
 */
export function toWebRequest(
  req: IncomingMessage,
  options: WebRequestOptions = {}
): Request {
  const method = req.method ?? 'GET';
  const headers = toHeaders(req);
  const init: RequestInit & { duplex?: 'half' } = {
    method,
    headers,
    signal: options.signal,
  };
  if (method !== 'GET' && method !== 'HEAD') {
    if (options.body !== undefined) {
      // The parsed body no longer matches the wire framing or encoding.
      headers.delete('content-length');
      headers.delete('content-encoding');
      headers.delete('transfer-encoding');
      init.body = serializeBody(options.body);
    } else {
      init.body = lazyBody(req);
      // Required by Node's fetch for streaming request bodies.
      init.duplex = 'half';
    }
  }
  return new Request(requestUrl(req), init);
}

/**
 * The body a framework already parsed onto `req.body`, if any. Express's
 * body parsers set `req.body` (often to `{}`) even when they skip a request
 * they don't handle, so the body only counts once the stream was consumed.
 */
export function parsedBody(req: IncomingMessage): ParsedBody | undefined {
  if (!('body' in req) || !req.readableEnded) return undefined;
  const body = req.body;
  if (typeof body === 'string' || typeof body === 'object') {
    return body ?? undefined;
  }
  return undefined;
}

function serializeBody(body: ParsedBody): string | Uint8Array<ArrayBuffer> {
  if (typeof body === 'string') return body;
  // Copied: BodyInit doesn't accept views over a possibly shared buffer.
  if (body instanceof Uint8Array) return new Uint8Array(body);
  return JSON.stringify(body);
}

function toHeaders(req: IncomingMessage): Headers {
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    // HTTP/2 pseudo-headers (`:path`, `:method`) aren't valid header names.
    if (value === undefined || key.startsWith(':')) continue;
    if (Array.isArray(value)) {
      for (const v of value) headers.append(key, v);
    } else {
      headers.set(key, value);
    }
  }
  return headers;
}

/**
 * The request URL: origin from the protocol and `Host`, path from `req.url`.
 * The two are joined into one string rather than resolving `req.url`
 * against a base, so a path like `//evil.com/x` stays a path instead of
 * replacing the host.
 */
function requestUrl(req: IncomingMessage): URL {
  const raw = req.url ?? '/';
  const path = raw.startsWith('/') ? raw : `/${raw}`;
  try {
    return new URL(requestOrigin(req) + path);
  } catch {
    // Only reachable with a path the URL parser rejects outright. Handlers
    // match on the path, so an unmatched one gets the router's 404.
    return new URL(`${requestOrigin(req)}/`);
  }
}

function requestOrigin(req: IncomingMessage): string {
  const fallback = 'http://localhost';
  const host = req.headers.host;
  if (!host) return fallback;
  try {
    // `origin` also drops anything a malformed Host smuggles in after the
    // authority (a path, query or credentials).
    const { origin } = new URL(`${protocol(req)}://${host}`);
    // Opaque origins (`'null'`) can't host a path.
    return origin === 'null' ? fallback : origin;
  } catch {
    // A malformed Host header shouldn't fail the request: handlers only look
    // at the path and query.
    return fallback;
  }
}

function protocol(req: IncomingMessage): 'http' | 'https' {
  // Behind a load balancer (Cloud Run, most PaaS) TLS ends at the proxy.
  const forwarded = req.headers['x-forwarded-proto'];
  const first = (Array.isArray(forwarded) ? forwarded[0] : forwarded)
    ?.split(',')[0]
    ?.trim()
    .toLowerCase();
  if (first === 'http' || first === 'https') return first;
  // Typed as always present, but Node nulls it once the socket is detached.
  const socket: IncomingMessage['socket'] | null = req.socket;
  return socket !== null && 'encrypted' in socket && socket.encrypted === true
    ? 'https'
    : 'http';
}

/**
 * Streams `req` into a web body, reading only when the consumer pulls.
 * `Readable.toWeb` would start consuming right away, which breaks a route
 * the request falls through to (via `next()`) that wants to read the body.
 */
function lazyBody(req: IncomingMessage): ReadableStream<Uint8Array> {
  let iterator: AsyncIterator<Buffer | string> | undefined;
  return new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        iterator ??= req[Symbol.asyncIterator]();
        const { done, value } = await iterator.next();
        if (done) {
          controller.close();
        } else {
          controller.enqueue(
            typeof value === 'string'
              ? new TextEncoder().encode(value)
              : new Uint8Array(value.buffer, value.byteOffset, value.length)
          );
        }
      },
      async cancel() {
        // Before the first pull there's no iterator to close the stream.
        if (iterator?.return) await iterator.return();
        else req.destroy();
      },
    },
    // Don't pull ahead of the consumer.
    { highWaterMark: 0 }
  );
}
