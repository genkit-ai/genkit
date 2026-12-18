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

import { isLoopbackHost } from '../utils/network.js';

/** Default CORS origin pattern allowing localhost on any port. */
export const DEFAULT_LOCALHOST_CORS_ORIGIN = /^http:\/\/localhost:\d+$/;

/**
 * Narrow structural Express-compatible middleware type so `@genkit-ai/tools-common/server`
 * `.d.ts` declarations do not leak `@types/express` into downstream consumers.
 */
export type HttpMiddleware = (
  req: { headers: Record<string, string | string[] | undefined> },
  res: { status(code: number): { send(body: string): unknown } },
  next: () => void
) => void;

/**
 * Parses an HTTP `Host` header value as a `URL` using `protocol`, rejecting
 * empty values or any URL components beyond `hostname[:port]` (path, query,
 * hash, or userinfo).
 */
function parseHostHeader(
  hostHeader: string,
  protocol: string = 'http:'
): URL | undefined {
  const trimmed = hostHeader.trim();
  if (!trimmed || trimmed.includes('/')) {
    return undefined;
  }
  try {
    const url = new URL(`${protocol}//${trimmed}`);
    if (
      url.pathname !== '/' ||
      url.search ||
      url.hash ||
      url.username ||
      url.password
    ) {
      return undefined;
    }
    return url;
  } catch {
    return undefined;
  }
}

/**
 * Reports whether an HTTP `Host` header names a loopback host (`localhost`,
 * `127.x.x.x`, or `[::1]`), with or without an explicit port.
 */
export function isLoopbackHostHeader(hostHeader: string | undefined): boolean {
  if (!hostHeader) {
    return false;
  }
  const parsed = parseHostHeader(hostHeader);
  return parsed !== undefined && isLoopbackHost(parsed.hostname);
}

/**
 * Reports whether a request's Fetch Metadata or `Origin` headers indicate a
 * cross-site or sibling-port browser request.
 *
 * - When `Sec-Fetch-Site` is present, allowlists only `same-origin` and `none`
 *   (failing closed on `cross-site`, `same-site`, comma-joined, empty, or
 *   unexpected values).
 * - When `Sec-Fetch-Site` is absent (e.g. plain HTTP on a non-loopback
 *   `--host 0.0.0.0` bind or browsers without Fetch Metadata), falls back to
 *   checking `Origin` against `Host`. Non-browser CLI/curl clients omit both
 *   headers and pass.
 */
export function isCrossSiteBrowserRequest(
  secFetchSite: string | string[] | undefined,
  origin?: string | string[] | undefined,
  host?: string | undefined
): boolean {
  if (secFetchSite !== undefined) {
    const values = Array.isArray(secFetchSite) ? secFetchSite : [secFetchSite];
    return (
      values.length === 0 ||
      values.some((v) => {
        const normalized = v.trim().toLowerCase();
        return normalized !== 'same-origin' && normalized !== 'none';
      })
    );
  }
  if (origin === undefined) {
    return false;
  }
  const origins = Array.isArray(origin) ? origin : [origin];
  if (origins.length === 0 || !host) {
    return true;
  }
  return origins.some((originValue) => {
    if (!originValue) {
      return true;
    }
    try {
      const originUrl = new URL(originValue);
      const hostUrl = parseHostHeader(host, originUrl.protocol);
      if (!hostUrl) {
        return true;
      }
      return originUrl.host.toLowerCase() !== hostUrl.host.toLowerCase();
    } catch {
      return true;
    }
  });
}

/**
 * Express middleware that blocks DNS-rebinding requests by rejecting any
 * request whose `Host` header is not a loopback host whenever the server is
 * bound to a loopback interface.
 *
 * When the server is explicitly bound to a non-loopback interface (e.g.
 * `0.0.0.0` for container or remote dev), the check is skipped.
 */
export function requireLoopbackHost(boundHost: string): HttpMiddleware {
  if (!isLoopbackHost(boundHost)) {
    return (_req, _res, next) => next();
  }
  return (req, res, next) => {
    const hostHeader =
      typeof req.headers.host === 'string' ? req.headers.host : undefined;
    if (!isLoopbackHostHeader(hostHeader)) {
      res.status(403).send('Forbidden: non-loopback Host header');
      return;
    }
    next();
  };
}

/**
 * Express middleware that rejects cross-site / same-site browser requests
 * based on `Sec-Fetch-Site` (falling back to `Origin` vs. `Host` when absent),
 * protecting control endpoints from CSRF while allowing same-origin Dev UI
 * requests and non-browser CLI/curl clients.
 */
export function rejectCrossSiteBrowserRequests(): HttpMiddleware {
  return (req, res, next) => {
    const hostHeader =
      typeof req.headers.host === 'string' ? req.headers.host : undefined;
    if (
      isCrossSiteBrowserRequest(
        req.headers['sec-fetch-site'],
        req.headers.origin,
        hostHeader
      )
    ) {
      res.status(403).send('Forbidden: cross-site request rejected');
      return;
    }
    next();
  };
}
