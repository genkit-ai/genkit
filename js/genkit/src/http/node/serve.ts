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

import { createServer, type Server } from 'node:http';
import { logger } from '../../core/logging.js';
import type { FetchHandler } from '../handler.js';
import type { GenkitRouter } from '../router.js';
import { toNodeHandler } from './handler.js';

export interface ServeOptions {
  /** Defaults to `$PORT`, then 3400. `0` picks a free port. */
  port?: number;
  /** Defaults to `'0.0.0.0'`, what Cloud Run and containers expect. */
  host?: string;
  /** Closes the server when aborted. */
  signal?: AbortSignal;
}

export interface GenkitServer {
  /** Where the server listens, e.g. `http://localhost:3400`. */
  readonly url: string;
  readonly server: Server;
  /**
   * Stops accepting connections and resolves once in-flight requests
   * finish. Safe to call more than once.
   */
  close(): Promise<void>;
}

/**
 * Starts a `node:http` server for a {@link GenkitRouter} or a single action
 * handler. Resolves once it's listening.
 *
 * ```ts
 * import { serve } from 'genkit/http/node';
 *
 * const server = await serve(api); // 0.0.0.0:$PORT, falls back to 3400
 * process.on('SIGTERM', () => server.close());
 *
 * await serve(api, { host: '127.0.0.1', port: 8080 }); // local only
 * ```
 */
export async function serve(
  handler: GenkitRouter | FetchHandler,
  options: ServeOptions = {}
): Promise<GenkitServer> {
  const port = options.port ?? (Number(process.env.PORT) || 3400);
  const host = options.host ?? '0.0.0.0';
  const { signal } = options;
  signal?.throwIfAborted();

  const server = createServer(toNodeHandler(handler));
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => {
      server.off('error', reject);
      resolve();
    });
  });

  const onAbort = () => void close().catch(() => {});
  let closing: Promise<void> | undefined;
  const close = () => {
    // Don't keep this server reachable from a long-lived, shared signal.
    signal?.removeEventListener('abort', onAbort);
    closing ??= new Promise<void>((resolve, reject) => {
      // Idle keep-alive connections are closed right away; active requests
      // (e.g. a long stream) are allowed to finish.
      server.close((err) => (err ? reject(err) : resolve()));
      server.closeIdleConnections();
    });
    return closing;
  };
  // The signal may have fired while listening, before the listener below
  // exists. Treat that like a signal that was aborted up front.
  if (signal?.aborted) {
    await close();
    signal.throwIfAborted();
  }
  signal?.addEventListener('abort', onAbort, { once: true });

  const url = serverUrl(server, host, port);
  logger.debug(`Genkit server listening on ${url}`);
  return { url, server, close };
}

function serverUrl(server: Server, host: string, requested: number): string {
  // A TCP server's address is an AddressInfo (the string form is for pipes),
  // which carries the actual port when `requested` is 0.
  const address = server.address();
  const port =
    typeof address === 'object' && address ? address.port : requested;
  // Wildcard hosts aren't reachable addresses; localhost is.
  const name = host === '0.0.0.0' || host === '::' ? 'localhost' : host;
  return `http://${name.includes(':') ? `[${name}]` : name}:${port}`;
}
