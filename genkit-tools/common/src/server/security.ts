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

import { isLoopbackHost } from '../manager/reflection-auth.js';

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
 * Extracts the normalized hostname from an HTTP `Host` header value
 * (handling optional `:port` and bracketed IPv6 literals such as `[::1]:4000`).
 * Returns `undefined` if the header is empty or syntactically malformed.
 */
export function extractHostnameFromHostHeader(
  hostHeader: string
): string | undefined {
  const trimmed = hostHeader.trim().toLowerCase();
  if (!trimmed) {
    return undefined;
  }

  if (trimmed.startsWith('[')) {
    const closeIdx = trimmed.indexOf(']');
    if (closeIdx === -1) {
      return undefined;
    }
    const rest = trimmed.slice(closeIdx + 1);
    if (rest.length > 0 && !/^:\d+$/.test(rest)) {
      return undefined;
    }
    return trimmed.slice(0, closeIdx + 1);
  }

  const parts = trimmed.split(':');
  if (parts.length > 2) {
    return undefined;
  }
  if (parts.length === 2 && !/^\d+$/.test(parts[1])) {
    return undefined;
  }
  return parts[0] || undefined;
}

/**
 * Reports whether an HTTP `Host` header names a loopback host (`localhost`,
 * `127.x.x.x`, or `[::1]`), with or without an explicit port.
 */
export function isLoopbackHostHeader(hostHeader: string | undefined): boolean {
  if (!hostHeader) {
    return false;
  }
  const hostname = extractHostnameFromHostHeader(hostHeader);
  return hostname !== undefined && isLoopbackHost(hostname);
}

/**
 * Reports whether a request's Fetch Metadata or `Origin` headers indicate a
 * cross-site or sibling-port browser request.
 *
 * - When `Sec-Fetch-Site` is present, rejects `cross-site` and `same-site`
 *   (allowing `same-origin` Dev UI requests and `none`).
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
    return values.some((v) => {
      const normalized = v.trim().toLowerCase();
      return normalized === 'cross-site' || normalized === 'same-site';
    });
  }
  if (origin === undefined) {
    return false;
  }
  const origins = Array.isArray(origin) ? origin : [origin];
  if (origins.length === 0 || !host) {
    return true;
  }
  const normalizedHost = host.trim().toLowerCase();
  return origins.some((originValue) => {
    if (!originValue) {
      return true;
    }
    try {
      const originUrl = new URL(originValue);
      const hostUrl = new URL(`${originUrl.protocol}//${normalizedHost}`);
      if (
        hostUrl.pathname !== '/' ||
        hostUrl.search ||
        hostUrl.hash ||
        hostUrl.username ||
        hostUrl.password
      ) {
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
