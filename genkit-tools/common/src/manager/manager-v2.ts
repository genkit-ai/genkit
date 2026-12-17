/**
 * Copyright 2024 Google LLC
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

import EventEmitter from 'events';
import getPort, { portNumbers } from 'get-port';
import path from 'path';
import type { RawData, WebSocket } from 'ws';
import { WebSocket as WebSocketClient, WebSocketServer } from 'ws';
import type { Action, RunActionResponse } from '../types/action.js';
import { RunActionResponseSchema } from '../types/action.js';
import type * as apis from '../types/apis.js';
import {
  ReflectionCancelActionParamsSchema,
  ReflectionCancelActionResponseSchema,
  ReflectionConfigureParamsSchema,
  ReflectionEndInputStreamParamsSchema,
  ReflectionListActionsResponseSchema,
  ReflectionListValuesParamsSchema,
  ReflectionListValuesResponseSchema,
  ReflectionRegisterParamsSchema,
  ReflectionRunActionParamsSchema,
  ReflectionRunActionStateParamsSchema,
  ReflectionSendInputStreamChunkParamsSchema,
  ReflectionStreamChunkParamsSchema,
  type ReflectionRegisterParams,
} from '../types/reflection.js';
import { logger } from '../utils/logger.js';
import { isRecord, type DevToolsInfo } from '../utils/utils.js';
import type { RuntimeManagerOptions } from './manager.js';
import { BaseRuntimeManager } from './manager.js';
import type { ProcessManager } from './process-manager.js';
import {
  DEFAULT_REFLECTION_V2_HOST,
  REFLECTION_AUTH_ERROR_CODE,
  REFLECTION_SECRET_ENV,
  isLoopbackHost,
  isLoopbackUrl,
  reflectionV2Url,
  secretsEqual,
} from './reflection-auth.js';
import type { RuntimeInfo, StreamingCallback } from './types.js';
import { GenkitToolsError, RuntimeEvent } from './types.js';

/** How long a socket may stay open without completing `register`. */
const REGISTER_TIMEOUT_MS = 10_000;

/** WebSocket close code for policy violations (RFC 6455). */
const WS_POLICY_VIOLATION = 1008;

/** JSON-RPC error code returned when a socket tries to claim an active runtime ID. */
const DUPLICATE_RUNTIME_ID_ERROR_CODE = -32002;

const SKIP_CHECK_HINT = `To skip this check, restart the CLI without --experimental-auth and with ${REFLECTION_SECRET_ENV} unset.`;

/**
 * CLI-side explanation for a rejected `register`. The runtime gets a short
 * JSON-RPC error; the person running the CLI gets the actionable version.
 */
function registerRejectedMessage(
  params: ReflectionRegisterParams,
  failure: 'missing' | 'invalid'
): string {
  const who = [`pid ${params.pid}`, params.genkitVersion]
    .filter(Boolean)
    .join(', ');
  if (failure === 'invalid') {
    return (
      `Rejected runtime connection (${who}): it provided an invalid reflection secret.\n` +
      `If you started the runtime yourself, pass it the ${REFLECTION_SECRET_ENV} this CLI uses (see --write-env-file).\n` +
      SKIP_CHECK_HINT
    );
  }
  return (
    `Rejected runtime connection (${who}): it did not provide the reflection secret.\n` +
    'This usually means the runtime uses an older Genkit library. Upgrade it to the latest version.\n' +
    `If you started the runtime yourself, pass it ${REFLECTION_SECRET_ENV} (see --write-env-file).\n` +
    SKIP_CHECK_HINT
  );
}

function rawDataToString(data: RawData): string {
  if (Buffer.isBuffer(data)) return data.toString('utf8');
  if (Array.isArray(data)) return Buffer.concat(data).toString('utf8');
  return Buffer.from(data).toString('utf8');
}

interface JsonRpcRequest {
  jsonrpc: '2.0';
  method: string;
  params?: unknown;
  id?: string;
}

interface JsonRpcResponse {
  jsonrpc: '2.0';
  result?: unknown;
  error?: {
    code: number;
    message: string;
    data?: {
      message?: string;
      details?: {
        stack?: string;
        traceId: string;
        [key: string]: unknown;
      };
      [key: string]: unknown;
    };
  };
  id: string;
}

type JsonRpcMessage = JsonRpcRequest | JsonRpcResponse;

interface ConnectedRuntime {
  ws: WebSocket;
  info: RuntimeInfo;
}

/**
 * Normalizes a raw `listActions` result before schema validation. Some runtimes
 * (notably Go) serialize actions with an explicit `metadata: null`. The action
 * metadata schema treats metadata as optional (undefined), so we drop null
 * metadata to keep the exported schema, and the generated SDK types, unchanged.
 */
function normalizeListActionsResult(result: unknown): unknown {
  if (!isRecord(result) || !isRecord(result.actions)) {
    return result;
  }
  for (const action of Object.values(result.actions)) {
    if (isRecord(action) && action.metadata === null) {
      delete action.metadata;
    }
  }
  return result;
}

export class RuntimeManagerV2 extends BaseRuntimeManager {
  private _port?: number;
  private wss?: WebSocketServer;
  private runtimes: Map<string, ConnectedRuntime> = new Map();

  get port(): number | undefined {
    return this._port;
  }

  /** Interface the WebSocket server is bound to. Undefined before listening. */
  get boundHost(): string | undefined {
    const address = this.wss?.address();
    return typeof address === 'object' && address !== null
      ? address.address
      : undefined;
  }
  private pendingRequests: Map<
    number | string,
    {
      method: string;
      resolve: (value: unknown) => void;
      reject: (reason: Error) => void;
    }
  > = new Map();
  private streamCallbacks: Map<number | string, StreamingCallback<unknown>> =
    new Map();
  private traceIdCallbacks: Map<number | string, (traceId: string) => void> =
    new Map();
  private eventEmitter = new EventEmitter();
  private requestIdCounter = 0;

  // Sockets that have not completed `register` yet, with their deadline timer.
  // Until a socket registers, the only message it may send is `register`.
  private unregistered: Map<WebSocket, NodeJS.Timeout> = new Map();
  // Sockets whose `register` was rejected. Everything they send is ignored
  // while the error frame flushes and the close completes.
  private rejected: WeakSet<WebSocket> = new WeakSet();
  // Rejections are logged once per pid: old runtimes reconnect with backoff
  // and would otherwise repeat the same explanation forever.
  private rejectedPids: Set<number> = new Set();

  constructor(
    telemetryServerUrl: string | undefined,
    readonly manageHealth: boolean,
    projectRoot: string,
    processManager?: ProcessManager,
    disableRealtimeTelemetry: boolean = false,
    private readonly reflectionSecret?: string,
    suppressRuntimeTelemetry: boolean = false
  ) {
    super(
      telemetryServerUrl,
      projectRoot,
      processManager,
      disableRealtimeTelemetry,
      suppressRuntimeTelemetry
    );
  }

  static async create(
    options: RuntimeManagerOptions
  ): Promise<RuntimeManagerV2> {
    const manager = new RuntimeManagerV2(
      options.telemetryServerUrl,
      options.manageHealth ?? true,
      options.projectRoot,
      options.processManager,
      options.disableRealtimeTelemetry,
      options.reflectionSecret,
      options.suppressRuntimeTelemetry
    );
    await manager.startWebSocketServer(
      options.reflectionV2Port,
      options.reflectionV2Host
    );
    return manager;
  }

  /**
   * Starts a WebSocket server.
   */
  private async startWebSocketServer(
    port?: number,
    host: string = DEFAULT_REFLECTION_V2_HOST
  ): Promise<{ port: number }> {
    if (!port) {
      port = await getPort({ host, port: portNumbers(3200, 3400) });
    }
    if (!this.reflectionSecret && !isLoopbackHost(host)) {
      logger.warn(
        `Reflection server is listening on ${host} without authentication. ` +
          'Anyone who can reach this port and register can be sent runAction. ' +
          'Consider --experimental-auth.'
      );
    }
    // Loopback by default: any socket that registers can be sent runAction.
    this.wss = new WebSocketServer({ host, port });
    // Resolve only once the socket is bound, so callers that hand the URL to a
    // runtime cannot race the listen.
    const wss = this.wss;
    await new Promise<void>((resolve, reject) => {
      const onListening = () => {
        wss.off('error', onError);
        resolve();
      };
      const onError = (err: Error) => {
        wss.off('listening', onListening);
        reject(err);
      };
      wss.once('listening', onListening);
      wss.once('error', onError);
    });

    this._port = port;
    logger.info(`Starting reflection server: ${reflectionV2Url(host, port)}`);

    this.wss.on('connection', (ws, req) => {
      ws.on('error', (err) => logger.error(`WebSocket error: ${err}`));

      const origin = req.headers.origin;
      if (origin !== undefined && !isLoopbackUrl(origin)) {
        logger.warn(
          `Rejected reflection WebSocket connection from non-loopback origin: ${origin}`
        );
        ws.close(WS_POLICY_VIOLATION, 'non-loopback origin');
        return;
      }

      this.unregistered.set(
        ws,
        setTimeout(() => {
          if (this.unregistered.delete(ws)) {
            logger.debug(
              'Closing reflection connection that never registered.'
            );
            ws.close(WS_POLICY_VIOLATION, 'register timeout');
          }
        }, REGISTER_TIMEOUT_MS)
      );

      ws.on('message', (data) => {
        try {
          const message = JSON.parse(rawDataToString(data)) as JsonRpcMessage;
          this.handleMessage(ws, message);
        } catch (error) {
          logger.error('Failed to parse WebSocket message:', error);
          if (this.unregistered.has(ws)) {
            this.closeUnregistered(ws, 'invalid message');
          }
        }
      });

      ws.on('close', () => {
        this.clearUnregistered(ws);
        this.handleDisconnect(ws);
      });
    });
    return { port };
  }

  private handleMessage(ws: WebSocket, message: JsonRpcMessage) {
    if (this.rejected.has(ws)) return;
    if (this.unregistered.has(ws)) {
      // One message before authentication, and it must be `register`.
      if ('method' in message && message.method === 'register') {
        this.handleRegister(ws, message);
      } else {
        this.closeUnregistered(ws, 'register required');
      }
      return;
    }
    if ('method' in message) {
      this.handleRequest(ws, message);
    } else {
      this.handleResponse(message);
    }
  }

  private clearUnregistered(ws: WebSocket) {
    const timer = this.unregistered.get(ws);
    if (timer) clearTimeout(timer);
    this.unregistered.delete(ws);
  }

  private closeUnregistered(ws: WebSocket, reason: string) {
    this.clearUnregistered(ws);
    ws.close(WS_POLICY_VIOLATION, reason);
  }

  /**
   * Checks the secret in `register`. Returns the failure kind, or undefined
   * when the runtime may register.
   */
  private checkRegisterSecret(
    secret: string | undefined
  ): 'missing' | 'invalid' | undefined {
    if (this.reflectionSecret === undefined) return undefined;
    if (!secret) return 'missing';
    return secretsEqual(secret, this.reflectionSecret) ? undefined : 'invalid';
  }

  private rejectRegister(
    ws: WebSocket,
    request: JsonRpcRequest,
    params: ReflectionRegisterParams,
    failure: 'missing' | 'invalid'
  ) {
    // Stop handling this socket now, not when the close lands: otherwise a
    // pipelined second `register` would be checked again (or, once removed
    // from `unregistered`, treated as registered).
    this.clearUnregistered(ws);
    this.rejected.add(ws);
    if (!this.rejectedPids.has(params.pid)) {
      this.rejectedPids.add(params.pid);
      logger.error(registerRejectedMessage(params, failure));
    }
    if (request.id) {
      ws.send(
        JSON.stringify({
          jsonrpc: '2.0',
          error: {
            code: REFLECTION_AUTH_ERROR_CODE,
            message:
              failure === 'missing'
                ? `Reflection secret required. Upgrade Genkit, or restart the CLI without --experimental-auth and with ${REFLECTION_SECRET_ENV} unset.`
                : 'Invalid reflection secret.',
          },
          id: request.id,
        }),
        // Close only after the error is flushed so the runtime sees why.
        () => this.closeUnregistered(ws, 'unauthorized')
      );
      return;
    }
    this.closeUnregistered(ws, 'unauthorized');
  }

  private handleRequest(ws: WebSocket, request: JsonRpcRequest) {
    switch (request.method) {
      case 'register':
        this.handleRegister(ws, request);
        break;
      case 'streamChunk':
        this.handleStreamChunk(request);
        break;
      case 'runActionState':
        this.handleRunActionState(request);
        break;
      default:
        logger.warn(`Unknown method: ${request.method}`);
    }
  }

  private handleRegister(ws: WebSocket, request: JsonRpcRequest) {
    const parsed = ReflectionRegisterParamsSchema.safeParse(request.params);
    if (!parsed.success) {
      logger.error(`Invalid register params: ${parsed.error.message}`);
      this.closeUnregistered(ws, 'invalid register');
      return;
    }
    const params = parsed.data;
    const failure = this.checkRegisterSecret(params.secret);
    if (failure) {
      this.rejectRegister(ws, request, params, failure);
      return;
    }

    const existing = this.runtimes.get(params.id);
    if (
      existing &&
      existing.ws !== ws &&
      existing.ws.readyState === WebSocketClient.OPEN
    ) {
      this.clearUnregistered(ws);
      this.rejected.add(ws);
      logger.warn(
        `Rejected duplicate runtime registration for id "${params.id}" (pid ${params.pid}) while an active connection exists.`
      );
      if (request.id) {
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            error: {
              code: DUPLICATE_RUNTIME_ID_ERROR_CODE,
              message: `Runtime ID "${params.id}" is already registered.`,
            },
            id: request.id,
          }),
          () => this.closeUnregistered(ws, 'duplicate runtime id')
        );
        return;
      }
      this.closeUnregistered(ws, 'duplicate runtime id');
      return;
    }

    this.clearUnregistered(ws);

    const runtimeInfo: RuntimeInfo = {
      id: params.id,
      pid: params.pid,
      name: params.name,
      genkitVersion: params.genkitVersion,
      reflectionApiSpecVersion: params.reflectionApiSpecVersion,
      reflectionServerUrl: reflectionV2Url(
        this.boundHost ?? DEFAULT_REFLECTION_V2_HOST,
        this.port!
      ), // Virtual URL for compatibility
      timestamp: new Date().toISOString(),
      projectName: path.basename(this.projectRoot), // Or derive from other means if needed
    };

    this.runtimes.set(runtimeInfo.id, { ws, info: runtimeInfo });
    this.eventEmitter.emit(RuntimeEvent.ADD, runtimeInfo);

    // Send success response
    if (request.id) {
      ws.send(
        JSON.stringify({
          jsonrpc: '2.0',
          result: {
            telemetryServerUrl: this.runtimeTelemetryServerUrl,
          },
          id: request.id,
        })
      );
    }
  }

  private handleStreamChunk(notification: JsonRpcRequest) {
    const { requestId, chunk } = ReflectionStreamChunkParamsSchema.parse(
      notification.params
    );
    const callback = this.streamCallbacks.get(requestId);
    if (callback) {
      callback(chunk);
    }
  }

  private handleRunActionState(notification: JsonRpcRequest) {
    const { requestId, state } = ReflectionRunActionStateParamsSchema.parse(
      notification.params
    );
    const callback = this.traceIdCallbacks.get(requestId);
    if (callback && state?.traceId) {
      callback(state.traceId);
    }
  }

  private handleResponse(response: JsonRpcResponse) {
    const pending = this.pendingRequests.get(response.id);
    if (pending) {
      if (response.error) {
        const errorData = response.error.data || {};
        const massagedData = {
          ...errorData,
          message: errorData.message ?? response.error.message,
          stack: errorData.details?.stack,
          data: {
            genkitErrorMessage: errorData.message,
            genkitErrorDetails: errorData.details,
          },
        };
        const error = new GenkitToolsError(response.error.message);
        error.data = massagedData;
        pending.reject(error);
      } else {
        try {
          let result = response.result;
          if (pending.method === 'listActions') {
            result = ReflectionListActionsResponseSchema.parse(
              normalizeListActionsResult(result)
            );
          } else if (pending.method === 'listValues') {
            result = ReflectionListValuesResponseSchema.parse(result);
          } else if (pending.method === 'cancelAction') {
            result = ReflectionCancelActionResponseSchema.parse(result);
          }
          pending.resolve(result);
        } catch (err) {
          // Reject this specific request instead of letting the exception
          // bubble up to the message handler, which would log a generic
          // "Failed to parse WebSocket message" and leave the promise pending
          // until it times out.
          pending.reject(err instanceof Error ? err : new Error(String(err)));
        }
      }
      this.pendingRequests.delete(response.id);
    } else {
      logger.warn(`Received response for unknown request ID ${response.id}`);
    }
  }

  private handleDisconnect(ws: WebSocket) {
    for (const [id, runtime] of this.runtimes.entries()) {
      if (runtime.ws === ws) {
        this.runtimes.delete(id);
        this.eventEmitter.emit(RuntimeEvent.REMOVE, runtime.info);
        break;
      }
    }
  }

  private async sendRequest<T = unknown>(
    runtimeId: string,
    method: string,
    params?: unknown
  ): Promise<T> {
    const runtime = this.runtimes.get(runtimeId);
    if (!runtime) {
      throw new Error(`Runtime ${runtimeId} not found`);
    }

    switch (method) {
      case 'listValues':
        ReflectionListValuesParamsSchema.parse(params);
        break;
      case 'runAction':
        ReflectionRunActionParamsSchema.parse(params);
        break;
      case 'cancelAction':
        ReflectionCancelActionParamsSchema.parse(params);
        break;
    }

    const id = (++this.requestIdCounter).toString();
    const message: JsonRpcRequest = {
      jsonrpc: '2.0',
      method,
      params,
      id,
    };

    return new Promise((resolve, reject) => {
      const timeoutId = setTimeout(() => {
        if (this.pendingRequests.has(id)) {
          this.pendingRequests.delete(id);
          reject(new Error(`Request ${id} timed out`));
        }
      }, 30000);

      this.pendingRequests.set(id, {
        method,
        resolve: (value) => {
          clearTimeout(timeoutId);
          resolve(value as T);
        },
        reject: (reason) => {
          clearTimeout(timeoutId);
          reject(reason);
        },
      });

      runtime.ws.send(JSON.stringify(message));
    });
  }

  private sendNotification(
    runtimeId: string,
    method: string,
    params?: unknown
  ) {
    const runtime = this.runtimes.get(runtimeId);
    if (!runtime) {
      logger.warn(`Runtime ${runtimeId} not found, cannot send notification`);
      return;
    }

    switch (method) {
      case 'configure':
        ReflectionConfigureParamsSchema.parse(params);
        break;
      case 'sendInputStreamChunk':
        ReflectionSendInputStreamChunkParamsSchema.parse(params);
        break;
      case 'endInputStream':
        ReflectionEndInputStreamParamsSchema.parse(params);
        break;
    }

    const message: JsonRpcRequest = {
      jsonrpc: '2.0',
      method,
      params,
    };
    runtime.ws.send(JSON.stringify(message));
  }

  listRuntimes(): RuntimeInfo[] {
    return Array.from(this.runtimes.values()).map((r) => r.info);
  }

  getRuntimeById(id: string): RuntimeInfo | undefined {
    return this.runtimes.get(id)?.info;
  }

  getMostRecentRuntime(): RuntimeInfo | undefined {
    const runtimes = this.listRuntimes();
    if (runtimes.length === 0) return undefined;
    return runtimes[runtimes.length - 1];
  }

  getMostRecentDevUI(): DevToolsInfo | undefined {
    // Not applicable for V2 yet
    return undefined;
  }

  onRuntimeEvent(
    listener: (eventType: RuntimeEvent, runtime: RuntimeInfo) => void
  ) {
    const listeners: Array<{ event: string; fn: (rt: RuntimeInfo) => void }> =
      [];
    Object.values(RuntimeEvent).forEach((event) => {
      const fn = (rt: RuntimeInfo) => listener(event, rt);
      this.eventEmitter.on(event, fn);
      listeners.push({ event, fn });
    });
    return () => {
      listeners.forEach(({ event, fn }) => {
        this.eventEmitter.off(event, fn);
      });
    };
  }

  async listActions(
    input?: apis.ListActionsRequest
  ): Promise<Record<string, Action>> {
    const runtimeId = input?.runtimeId || this.getMostRecentRuntime()?.id;
    if (!runtimeId) {
      throw new Error(
        input?.runtimeId
          ? `No runtime found with ID ${input.runtimeId}.`
          : 'No runtimes found. Make sure your app is running using the `start_runtime` MCP tool or the CLI: `genkit start -- ...`. See getting started documentation.'
      );
    }
    const result: Record<string, Action> = {};
    const response = ReflectionListActionsResponseSchema.parse(
      await this.sendRequest(runtimeId, 'listActions')
    );
    // make sure key is set on the action metadata
    for (const key of Object.keys(response.actions)) {
      const action = response.actions[key];
      if (!action.key) {
        action.key = key;
      }
      result[key] = action as Action;
    }
    return result;
  }

  async listValues(
    input: apis.ListValuesRequest
  ): Promise<Record<string, unknown>> {
    const runtimeId = input?.runtimeId || this.getMostRecentRuntime()?.id;
    if (!runtimeId) {
      throw new Error(
        input?.runtimeId
          ? `No runtime found with ID ${input.runtimeId}.`
          : 'No runtimes found. Make sure your app is running using `genkit start -- ...`. See getting started documentation.'
      );
    }
    const response = await this.sendRequest<{
      values: Record<string, unknown>;
    }>(runtimeId, 'listValues', {
      type: input.type,
    });
    return response.values;
  }

  async stop() {
    for (const timer of this.unregistered.values()) clearTimeout(timer);
    this.unregistered.clear();
    this.rejectedPids.clear();
    if (this.wss) {
      this.wss.close();
    }
    if (this.processManager) {
      await this.processManager.kill();
    }
  }

  async runAction(
    input: apis.RunActionRequest,
    streamingCallback?: StreamingCallback<unknown>,
    onTraceId?: (traceId: string) => void,
    inputStream?: AsyncIterable<unknown>
  ): Promise<RunActionResponse> {
    const runtimeId = input.runtimeId || this.getMostRecentRuntime()?.id;
    if (!runtimeId) {
      throw new Error(
        'No runtimes found. Make sure your app is running using the `start_runtime` MCP tool or the CLI: `genkit start -- ...`. See getting started documentation.'
      );
    }

    const runtime = this.runtimes.get(runtimeId);
    if (!runtime) {
      throw new Error(`Runtime ${runtimeId} not found`);
    }

    const id = (++this.requestIdCounter).toString();

    if (streamingCallback) {
      this.streamCallbacks.set(id, streamingCallback);
    }
    if (onTraceId) {
      this.traceIdCallbacks.set(id, onTraceId);
    }

    const message: JsonRpcRequest = {
      jsonrpc: '2.0',
      method: 'runAction',
      params: {
        ...input,
        stream: !!streamingCallback,
        streamInput: !!inputStream,
      },
      id,
    };

    const promise = new Promise((resolve, reject) => {
      this.pendingRequests.set(id, { method: 'runAction', resolve, reject });
      runtime.ws.send(JSON.stringify(message));
    })
      .then((result) => {
        return RunActionResponseSchema.parse(result);
      })
      .finally(() => {
        if (streamingCallback) {
          this.streamCallbacks.delete(id);
        }
        if (onTraceId) {
          this.traceIdCallbacks.delete(id);
        }
      });

    if (inputStream) {
      void (async () => {
        try {
          for await (const chunk of inputStream) {
            this.sendNotification(runtimeId, 'sendInputStreamChunk', {
              requestId: id,
              chunk,
            });
          }
          this.sendNotification(runtimeId, 'endInputStream', {
            requestId: id,
          });
        } catch (e) {
          logger.error(`Error streaming input: ${String(e)}`);
        }
      })();
    }

    return promise;
  }

  async cancelAction(input: {
    traceId: string;
    runtimeId?: string;
  }): Promise<{ message: string }> {
    const runtimeId = input.runtimeId || this.getMostRecentRuntime()?.id;
    if (!runtimeId) {
      throw new Error('No runtime found');
    }
    // Assuming cancelAction is a request that returns a message
    return this.sendRequest<{ message: string }>(runtimeId, 'cancelAction', {
      traceId: input.traceId,
    });
  }
}
