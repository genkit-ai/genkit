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

import type express from 'express';
import { isLoopbackHost } from './reflection-config.js';

// Request checks for the Reflection v1 server. A browser can reach a server
// on the developer's loopback interface in two ways the server did not ask
// for: through a name the attacker's DNS points at 127.0.0.1 (DNS rebinding),
// and through a request a page on another site makes on the visitor's behalf.
// The helpers follow the ones of the same names that guard the tools servers
// in genkit-tools/common/src/server/security.ts.

/**
 * Extracts the hostname from an HTTP `Host` header value, with or without a
 * port. An IPv6 literal keeps its brackets (`[::1]:3100` gives `[::1]`).
 * Returns `undefined` when the value is empty or malformed.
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
  const hostname = parts[0];
  // A URL delimiter or whitespace is not part of a host. The loopback check
  // reads the name as a URL, where `evil@127.0.0.1` and `localhost/evil`
  // would both come out as loopback.
  if (!hostname || /[/?#\\@\s]/.test(hostname)) {
    return undefined;
  }
  return hostname;
}

/**
 * Reports whether an HTTP `Host` header names a loopback host (`localhost`,
 * `127.x.x.x` or `[::1]`), with or without a port.
 */
export function isLoopbackHostHeader(hostHeader: string | undefined): boolean {
  if (!hostHeader) {
    return false;
  }
  const hostname = extractHostnameFromHostHeader(hostHeader);
  return hostname !== undefined && isLoopbackHost(hostname);
}

/**
 * Reports whether a request's Fetch Metadata or `Origin` header shows that a
 * browser sent it on behalf of a page that this server did not serve.
 *
 * - With `Sec-Fetch-Site`, only `same-origin` and `none` pass. `same-site` is
 *   refused along with `cross-site`: a page on another loopback port is
 *   `same-site`, and this server serves no pages of its own. Any other value
 *   is refused as well, including an empty one and the joined value Node
 *   makes of a repeated header.
 * - Without it (a browser that sends no Fetch Metadata, or plain HTTP to a
 *   name that is not loopback), `Origin` is compared with `Host`.
 *
 * The CLI, the tools server and curl send neither header and pass.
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
  const normalizedHost = host.trim().toLowerCase();
  return origins.some((originValue) => {
    if (!originValue) {
      return true;
    }
    try {
      // `Origin: null` (a sandboxed frame, a file: page) does not parse and
      // is refused with every other value that is not an origin.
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
 * Sends a text reply as `text/plain`. Express labels a string body
 * `text/html`, and some replies repeat request input: a browser led to such
 * a URL would run markup from it on this server's own origin, where the
 * checks in this file see a same-origin caller.
 */
export function sendText(
  res: express.Response,
  status: number,
  text: string
): void {
  res.status(status).type('text/plain').send(text);
}

/**
 * Middleware that refuses a request whose `Host` header does not name a
 * loopback host, while the server is bound to a loopback interface.
 *
 * A page whose domain is re-pointed at 127.0.0.1 after it loads reaches the
 * server as its own origin, but the browser still sends that domain in
 * `Host`. When the server is bound to another interface on purpose (for
 * example `GENKIT_REFLECTION_HOST=0.0.0.0` in a container), it is reached by
 * other names by design and the check is skipped.
 */
export function requireLoopbackHost(boundHost: string): express.RequestHandler {
  if (!isLoopbackHost(boundHost)) {
    return (_req, _res, next) => next();
  }
  return (req, res, next) => {
    if (!isLoopbackHostHeader(req.headers.host)) {
      sendText(res, 403, 'Forbidden: non-loopback Host header');
      return;
    }
    next();
  };
}

/**
 * Middleware that refuses a request a browser sent from another site or from
 * another port (see {@link isCrossSiteBrowserRequest}). For the routes that
 * change something: a form on any page can post to them without reading the
 * answer.
 */
export function rejectCrossSiteBrowserRequests(): express.RequestHandler {
  return (req, res, next) => {
    if (
      isCrossSiteBrowserRequest(
        req.headers['sec-fetch-site'],
        req.headers.origin,
        req.headers.host
      )
    ) {
      sendText(res, 403, 'Forbidden: cross-site request rejected');
      return;
    }
    next();
  };
}
