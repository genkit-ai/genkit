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

import type { IncomingMessage, ServerResponse } from 'node:http';
import { getErrorMessage, getErrorStack } from '../../core/error.js';
import { logger } from '../../core/logging.js';
import type { FetchHandler } from '../handler.js';
import type { GenkitRouter } from '../router.js';
import { parsedBody, toWebRequest } from './request.js';
import { sendWebResponse } from './response.js';

/**
 * A `node:http` request listener that also works as Express / Connect
 * middleware. `next` is called for requests a router doesn't handle, and
 * with the error when the handler fails before responding.
 */
export type NodeHandler = (
  req: IncomingMessage,
  res: ServerResponse,
  next?: (err?: unknown) => void
) => void;

/**
 * Adapts a {@link GenkitRouter} or a single action handler to Node's
 * `(req, res, next)` shape.
 *
 * ```ts
 * import express from 'express';
 * import { actionHandler } from 'genkit/http';
 * import { toNodeHandler } from 'genkit/http/node';
 *
 * const app = express();
 * app.use(express.json()); // optional: a parsed req.body is reused
 * app.use('/api', toNodeHandler(api)); // unknown /api/* paths fall through
 * app.post('/hello', toNodeHandler(actionHandler(helloFlow, { public: true })));
 *
 * // node:http
 * createServer(toNodeHandler(api)).listen(8080);
 * ```
 *
 * Without `next`, a router answers requests it doesn't handle itself: a
 * plain-text 404, with CORS headers (and preflight) when CORS is on.
 * Client disconnects abort the action through `request.signal` and, for
 * streaming responses, by cancelling the body.
 */
export function toNodeHandler(
  handler: GenkitRouter | FetchHandler
): NodeHandler {
  return (req, res, next) => {
    // With `next`, a router miss resolves to `undefined` so the request can
    // fall through; without it, `fetch` applies the router's own miss
    // handling. A single handler answers everything.
    const handle: (request: Request) => Promise<Response | undefined> =
      typeof handler === 'function'
        ? handler
        : next
          ? handler.handle
          : handler.fetch;
    void serveRequest(handle, req, res, next);
  };
}

async function serveRequest(
  handle: (request: Request) => Promise<Response | undefined>,
  req: IncomingMessage,
  res: ServerResponse,
  next: ((err?: unknown) => void) | undefined
): Promise<void> {
  const abort = new AbortController();
  // 'close' also fires after a normal finish; only an early one means the
  // client went away.
  const onClose = () => {
    if (!res.writableFinished) {
      abort.abort(new Error('Client disconnected'));
    }
  };
  // A request that sat in middleware may already be closed, and 'close'
  // won't fire again.
  if (res.closed || res.destroyed) {
    abort.abort(new Error('Client disconnected'));
  } else {
    res.once('close', onClose);
  }
  try {
    await respond(handle, req, res, next, abort.signal);
  } finally {
    // Don't leave the listener behind, e.g. after a miss handed to `next()`,
    // where `res` lives on in other middleware.
    res.off('close', onClose);
  }
}

async function respond(
  handle: (request: Request) => Promise<Response | undefined>,
  req: IncomingMessage,
  res: ServerResponse,
  next: ((err?: unknown) => void) | undefined,
  signal: AbortSignal
): Promise<void> {
  let response: Response | undefined;
  try {
    response = await handle(
      toWebRequest(req, { signal, body: parsedBody(req) })
    );
  } catch (e) {
    fail(e, res, next);
    return;
  }
  if (!response) {
    if (next) {
      next();
    } else {
      res.writeHead(404, { 'Content-Type': 'text/plain' }).end('Not Found');
    }
    return;
  }
  try {
    await sendWebResponse(res, response);
  } catch (e) {
    // E.g. a header value Node rejects, before the body was read: stop the
    // producer behind it. A no-op if the body is already locked.
    response.body?.cancel().catch(() => {});
    fail(e, res, next);
  }
}

function fail(
  e: unknown,
  res: ServerResponse,
  next: ((err?: unknown) => void) | undefined
): void {
  if (next) {
    next(e);
    return;
  }
  logger.error(
    `Genkit HTTP handler failed: ${getErrorMessage(e)}\n${getErrorStack(e)}`
  );
  if (res.headersSent) {
    res.destroy();
  } else {
    res
      .writeHead(500, { 'Content-Type': 'text/plain' })
      .end('Internal Server Error');
  }
}
