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

// HTTP plumbing for the reflection server, on `node:http` alone. The server
// has a dozen fixed routes and JSON bodies, which does not need a framework,
// and a framework dependency ends up in every bundle that imports `genkit`.

import type { IncomingMessage, ServerResponse } from 'http';
import { GenkitError } from './error.js';

/** A failure that maps to an HTTP status and a plain text body. */
export class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
    /**
     * Close the connection after responding. Set when the request body was
     * not read, so the rest of it is not waited for on a kept-alive socket.
     */
    readonly closeConnection = false
  ) {
    super(message);
    this.name = 'HttpError';
  }
}

const BYTE_UNITS: Record<string, number> = {
  b: 1,
  kb: 1024,
  mb: 1024 ** 2,
  gb: 1024 ** 3,
};

/**
 * Parses a size such as `'30mb'`, `'512kb'` or `1024` (bytes) into bytes.
 * Throws on anything else: a limit that silently fell back to a default
 * would be a limit nobody chose.
 */
export function parseByteLimit(limit: string | number): number {
  if (typeof limit === 'number') {
    if (Number.isFinite(limit) && limit >= 0) return Math.floor(limit);
  } else {
    const match = /^(\d+(?:\.\d+)?)\s*(b|kb|mb|gb)?$/i.exec(limit.trim());
    if (match) {
      const unit = (match[2] ?? 'b').toLowerCase();
      return Math.floor(Number(match[1]) * BYTE_UNITS[unit]);
    }
  }
  throw new GenkitError({
    status: 'INVALID_ARGUMENT',
    message: `Invalid body size limit '${limit}'. Use a number of bytes or a size such as '30mb'.`,
  });
}

/** The media type of a `Content-Type` header, without parameters. */
function mediaType(header: string | undefined): string | undefined {
  return header?.split(';', 1)[0].trim().toLowerCase();
}

/**
 * Reads a JSON object request body of at most `limitBytes`.
 *
 * A request without a body yields `{}`. A body must be declared as
 * `application/json`. That is a security boundary, not a formality: a web
 * page can send a cross-origin POST without a preflight only with a "simple"
 * content type (`text/plain`, form encodings). Refusing those means a page
 * cannot get a body through to this server, since the preflight that
 * `application/json` triggers is never answered.
 */
export function readJsonBody(
  req: IncomingMessage,
  limitBytes: number
): Promise<Record<string, unknown>> {
  const declaredLength = req.headers['content-length'];
  const hasBody =
    req.headers['transfer-encoding'] !== undefined ||
    (declaredLength !== undefined && Number(declaredLength) > 0);
  if (!hasBody) {
    return Promise.resolve({});
  }
  if (mediaType(req.headers['content-type']) !== 'application/json') {
    return Promise.reject(
      new HttpError(415, 'Content-Type must be application/json.', true)
    );
  }
  const encoding = req.headers['content-encoding'];
  if (encoding !== undefined && encoding.toLowerCase() !== 'identity') {
    return Promise.reject(
      new HttpError(415, 'Compressed request bodies are not supported.', true)
    );
  }
  // Refused up front when the client says how much it will send.
  if (declaredLength !== undefined && Number(declaredLength) > limitBytes) {
    return Promise.reject(
      new HttpError(413, 'Request body is too large.', true)
    );
  }

  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let received = 0;

    const cleanup = () => {
      req.off('data', onData);
      req.off('end', onEnd);
      req.off('error', onError);
      req.off('aborted', onAborted);
    };
    const onData = (chunk: Buffer) => {
      received += chunk.length;
      // Counted as it arrives: a chunked body declares no length, and a
      // declared one may be a lie.
      if (received > limitBytes) {
        cleanup();
        // Not destroyed: that would take the socket with it before the 413
        // could be sent. The response closes the connection instead.
        req.pause();
        reject(new HttpError(413, 'Request body is too large.', true));
        return;
      }
      chunks.push(chunk);
    };
    const onEnd = () => {
      cleanup();
      try {
        resolve(parseJsonObject(Buffer.concat(chunks)));
      } catch (e) {
        reject(e);
      }
    };
    const onError = (err: Error) => {
      cleanup();
      reject(err);
    };
    const onAborted = () => {
      cleanup();
      reject(new HttpError(400, 'Request aborted.', true));
    };

    req.on('data', onData);
    req.on('end', onEnd);
    req.on('error', onError);
    req.on('aborted', onAborted);
  });
}

function parseJsonObject(raw: Buffer): Record<string, unknown> {
  if (raw.length === 0) return {};
  let value: unknown;
  try {
    // `fatal` so malformed UTF-8 is rejected rather than silently replaced.
    value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(raw));
  } catch {
    throw new HttpError(400, 'Request body is not valid JSON.');
  }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new HttpError(400, 'Request body must be a JSON object.');
  }
  return value as Record<string, unknown>;
}

/**
 * Sends a plain text response. Never HTML: several messages echo request
 * input (an action key, a query value), which must not be rendered.
 */
export function sendText(
  res: ServerResponse,
  status: number,
  text: string,
  closeConnection = false
): void {
  res.statusCode = status;
  res.setHeader('Content-Type', 'text/plain; charset=utf-8');
  if (closeConnection) res.setHeader('Connection', 'close');
  res.end(text);
}

/** Sends a JSON response. */
export function sendJson(
  res: ServerResponse,
  status: number,
  value: unknown
): void {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(JSON.stringify(value));
}
