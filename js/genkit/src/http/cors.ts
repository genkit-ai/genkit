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

/**
 * CORS settings for `genkitRouter({ cors })`. Every field is optional;
 * `cors: true` (or `{}`) uses all the defaults.
 *
 * ```ts
 * genkitRouter({
 *   cors: { allowedOrigins: ['https://myapp.dev'] },
 * });
 * ```
 */
export interface CorsOptions {
  /**
   * Origins allowed to call the router, e.g. `'https://myapp.dev'`, or a
   * predicate over the request's `Origin`. `'*'` in the list allows any
   * origin. A specific allowed origin is echoed back with `Vary: Origin`;
   * other origins get no CORS headers, so the browser blocks the response.
   *
   * Defaults to `['*']`.
   */
  allowedOrigins?: readonly string[] | ((origin: string) => boolean);
  /**
   * Request headers browsers may send (`Access-Control-Allow-Headers`).
   *
   * Defaults to `['content-type', 'authorization', 'x-genkit-stream-id']`.
   */
  allowedHeaders?: readonly string[];
  /**
   * Response headers browser code may read (`Access-Control-Expose-Headers`).
   *
   * Defaults to `['x-genkit-trace-id', 'x-genkit-span-id', 'x-genkit-stream-id']`.
   */
  exposedHeaders?: readonly string[];
  /** How long browsers may cache a preflight, in seconds. Unset by default. */
  maxAge?: number;
}

/** {@link CorsOptions} with defaults applied and lists pre-joined. */
export interface ResolvedCors {
  /** `'*'` for any origin, else a check for one request origin. */
  allowOrigin: '*' | ((origin: string) => boolean);
  allowHeaders: string;
  exposeHeaders: string;
  maxAge: number | undefined;
}

const DEFAULT_ALLOWED_HEADERS = [
  'content-type',
  'authorization',
  // Sent by clients reconnecting to a durable stream.
  'x-genkit-stream-id',
];
const DEFAULT_EXPOSED_HEADERS = [
  'x-genkit-trace-id',
  'x-genkit-span-id',
  'x-genkit-stream-id',
];

/** Applies defaults. `true` means all defaults. */
export function resolveCors(options: true | CorsOptions): ResolvedCors {
  // Plain JS callers bypass the types. `cors: ['https://x']`, a bare string or
  // a function would otherwise read as options without `allowedOrigins` and
  // allow any origin.
  if (
    options !== true &&
    (typeof options !== 'object' || options === null || Array.isArray(options))
  ) {
    throw new Error(
      `genkitRouter(): cors must be true or an options object like { allowedOrigins: [...] }, got ${Array.isArray(options) ? 'an array' : typeof options}.`
    );
  }
  const opts: CorsOptions = options === true ? {} : options;
  const origins = opts.allowedOrigins ?? ['*'];
  let allowOrigin: ResolvedCors['allowOrigin'];
  if (typeof origins === 'function') {
    allowOrigin = origins;
  } else if (Array.isArray(origins)) {
    if (origins.includes('*')) {
      allowOrigin = '*';
    } else {
      const allowed = new Set(origins);
      allowOrigin = (origin) => allowed.has(origin);
    }
  } else {
    // Plain JS callers bypass the types. A bare string would otherwise be
    // iterated per character (or match '*'), silently opening CORS.
    throw new Error(
      `genkitRouter(): cors.allowedOrigins must be an array of origins or a function, got ${typeof origins}.`
    );
  }
  return {
    allowOrigin,
    allowHeaders: (opts.allowedHeaders ?? DEFAULT_ALLOWED_HEADERS).join(', '),
    exposeHeaders: (opts.exposedHeaders ?? DEFAULT_EXPOSED_HEADERS).join(', '),
    maxAge: opts.maxAge,
  };
}

/**
 * Answers preflight `OPTIONS` requests itself (204) and adds CORS headers
 * to the response of `inner` for everything else.
 */
export async function withCors(
  cors: ResolvedCors,
  request: Request,
  inner: () => Promise<Response>
): Promise<Response> {
  const origin = request.headers.get('origin');
  let allowOrigin: string | undefined;
  if (cors.allowOrigin === '*') {
    allowOrigin = '*';
  } else if (origin !== null && cors.allowOrigin(origin)) {
    allowOrigin = origin;
  }

  const headers: Record<string, string> = {};
  // With a restricted origin list the response depends on `Origin`, so caches
  // must key on it. That includes responses without CORS headers: cached,
  // they would otherwise be served to an allowed origin and blocked.
  if (cors.allowOrigin !== '*') headers['vary'] = 'Origin';
  if (allowOrigin !== undefined) {
    headers['access-control-allow-origin'] = allowOrigin;
    if (cors.exposeHeaders) {
      headers['access-control-expose-headers'] = cors.exposeHeaders;
    }
  }

  if (request.method === 'OPTIONS') {
    if (allowOrigin !== undefined) {
      headers['access-control-allow-methods'] = 'POST, OPTIONS';
      if (cors.allowHeaders) {
        headers['access-control-allow-headers'] = cors.allowHeaders;
      }
      if (cors.maxAge !== undefined) {
        headers['access-control-max-age'] = String(cors.maxAge);
      }
    }
    return new Response(null, { status: 204, headers });
  }

  return addHeaders(await inner(), headers);
}

/**
 * Adds `headers` to `response`, appending to an existing `Vary`.
 *
 * Headers of responses we construct are mutable, but those of a `fetch()`
 * result (e.g. a proxied response) are immutable, so those are re-wrapped.
 * Re-wrapping reuses the body stream as is: nothing is buffered, and a
 * client cancel still reaches the original stream.
 */
function addHeaders(
  response: Response,
  headers: Record<string, string>
): Response {
  const entries = Object.entries(headers);
  if (entries.length === 0) return response;
  let target = response;
  try {
    applyHeaders(target.headers, entries);
  } catch {
    // `new Response` throws if a null-body status (204, 205, 304) is given
    // a body, even an empty stream.
    const body = NULL_BODY_STATUSES.has(response.status) ? null : response.body;
    target = new Response(body, {
      status: response.status,
      statusText: response.statusText,
      headers: response.headers,
    });
    applyHeaders(target.headers, entries);
  }
  return target;
}

const NULL_BODY_STATUSES = new Set([204, 205, 304]);

function applyHeaders(target: Headers, entries: [string, string][]): void {
  for (const [name, value] of entries) {
    if (name === 'vary') {
      target.set('vary', appendVary(target.get('vary'), value));
    } else {
      target.set(name, value);
    }
  }
}

/** Adds `value` to a `Vary` header unless it's already covered. */
function appendVary(existing: string | null, value: string): string {
  if (!existing) return value;
  const names = existing.split(',').map((v) => v.trim().toLowerCase());
  if (names.includes('*') || names.includes(value.toLowerCase())) {
    return existing;
  }
  return `${existing}, ${value}`;
}
