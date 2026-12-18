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

import { onTestFinished } from 'vitest';
import WebSocket, { type RawData } from 'ws';
import { RuntimeManagerV2 } from '../../src/manager/manager-v2.js';
import type { RuntimeManagerOptions } from '../../src/manager/manager.js';

export interface RegisterReply {
  jsonrpc: '2.0';
  id?: string;
  result?: { telemetryServerUrl?: string };
  error?: { code: number; message: string };
}

export interface RegisterResult {
  ws: WebSocket;
  message: RegisterReply | undefined;
  closeCode: number | undefined;
}

export interface OpenSocketOptions {
  origin?: string;
}

export interface RegisterOptions extends OpenSocketOptions {
  /** Reuse an already-open WebSocket instead of opening a new one. */
  ws?: WebSocket;
  /** JSON-RPC request id; pass `null` to send a notification without an `id`. */
  id?: string | null;
}

export interface RuntimeV2Harness {
  manager: RuntimeManagerV2;
  /** Opens a tracked WebSocket to the manager and resolves once connected. */
  openSocket: (options?: OpenSocketOptions) => Promise<WebSocket>;
  /**
   * Opens a tracked WebSocket with `close`/`error` listeners attached before
   * `'open'` so an immediate server close frame cannot race the listener.
   */
  openAndWaitForClose: (options?: OpenSocketOptions) => Promise<number>;
  /**
   * Sends a JSON-RPC `register` request (opening a tracked WebSocket unless
   * `options.ws` is supplied) and resolves with the server's reply and/or
   * `closeCode`.
   */
  register: (
    params?: Record<string, unknown>,
    options?: RegisterOptions
  ) => Promise<RegisterResult>;
  /** Terminates tracked WebSockets and stops the manager (idempotent). */
  close: () => Promise<void>;
}

/** Converts a `ws` RawData payload to a UTF-8 string. */
export function rawDataToString(data: RawData): string {
  if (Buffer.isBuffer(data)) return data.toString('utf8');
  if (Array.isArray(data)) return Buffer.concat(data).toString('utf8');
  return Buffer.from(data).toString('utf8');
}

/**
 * Creates a `RuntimeManagerV2` instance with tracked WebSocket helpers
 * (`openSocket`, `register`) and automatic socket + server cleanup via
 * `onTestFinished`.
 */
export async function setupRuntimeV2(
  opts?: Partial<RuntimeManagerOptions>
): Promise<RuntimeV2Harness> {
  const sockets = new Set<WebSocket>();
  const manager = await RuntimeManagerV2.create({
    projectRoot: './',
    ...opts,
  });

  let closed = false;
  const close = async (): Promise<void> => {
    if (closed) return;
    closed = true;
    for (const ws of sockets) {
      if (
        ws.readyState === WebSocket.OPEN ||
        ws.readyState === WebSocket.CONNECTING
      ) {
        ws.terminate();
      }
    }
    sockets.clear();
    await manager.stop();
  };

  onTestFinished(close);

  const createTrackedSocket = (options?: OpenSocketOptions): WebSocket => {
    const ws = new WebSocket(
      `ws://127.0.0.1:${manager.port}`,
      options?.origin !== undefined
        ? { headers: { Origin: options.origin } }
        : undefined
    );
    sockets.add(ws);
    return ws;
  };

  const openSocket = (options?: OpenSocketOptions): Promise<WebSocket> => {
    const ws = createTrackedSocket(options);
    return new Promise((resolve, reject) => {
      const onError = (err: Error) => {
        ws.off('open', onOpen);
        reject(err);
      };
      const onOpen = () => {
        ws.off('error', onError);
        resolve(ws);
      };
      ws.once('error', onError);
      ws.once('open', onOpen);
    });
  };

  const openAndWaitForClose = (
    options?: OpenSocketOptions
  ): Promise<number> => {
    const ws = createTrackedSocket(options);
    return new Promise((resolve, reject) => {
      ws.once('error', reject);
      ws.once('close', (code) => resolve(code));
    });
  };

  const register = async (
    params: Record<string, unknown> = {},
    options?: RegisterOptions
  ): Promise<RegisterResult> => {
    const ws = options?.ws ?? (await openSocket(options));
    const requestId = options?.id === undefined ? '1' : options.id;
    return new Promise<RegisterResult>((resolve, reject) => {
      let reply: RegisterReply | undefined;
      let settled = false;

      const finish = (closeCode: number | undefined) => {
        if (settled) return;
        settled = true;
        ws.off('message', onMessage);
        ws.off('close', onClose);
        ws.off('error', onError);
        resolve({ ws, message: reply, closeCode });
      };

      const onError = (err: Error) => {
        if (settled) return;
        settled = true;
        ws.off('message', onMessage);
        ws.off('close', onClose);
        reject(err);
      };

      const onClose = (code: number) => {
        finish(code);
      };

      const onMessage = (data: RawData) => {
        reply = JSON.parse(rawDataToString(data)) as RegisterReply;
        // On rejection the server immediately closes the socket; wait for the
        // close frame so callers can assert `closeCode`. On success the socket
        // stays open, so resolve right away.
        if (!reply.error) {
          finish(undefined);
        }
      };

      ws.on('message', onMessage);
      ws.once('close', onClose);
      ws.once('error', onError);

      const payload: Record<string, unknown> = {
        jsonrpc: '2.0',
        method: 'register',
        params: { id: 'test-runtime', pid: 1234, ...params },
      };
      if (requestId !== null) {
        payload.id = requestId;
      }
      ws.send(JSON.stringify(payload));
    });
  };

  return { manager, openSocket, openAndWaitForClose, register, close };
}
