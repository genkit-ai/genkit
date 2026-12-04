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

import axios, { type AxiosError } from 'axios';
import * as chokidar from 'chokidar';
import EventEmitter from 'events';
import * as fsSync from 'fs';
import fs from 'fs/promises';
import path from 'path';
import {
  RunActionResponseSchema,
  type Action,
  type RunActionResponse,
} from '../types/action.js';
import * as apis from '../types/apis.js';
import type { GenkitError } from '../types/index.js';
import type { TraceData } from '../types/trace.js';
import { logger } from '../utils/logger.js';
import {
  checkServerHealth,
  findRuntimesDir,
  findServersDir,
  isValidDevToolsInfo,
  projectNameFromGenkitFilePath,
  removeToolsInfoFile,
  retriable,
  type DevToolsInfo,
} from '../utils/utils.js';
import type { ProcessManager } from './process-manager.js';
import {
  REFLECTION_SECRET_HEADER,
  secretForRuntime,
} from './reflection-auth.js';
import {
  GenkitToolsError,
  RuntimeEvent,
  type RuntimeInfo,
  type StreamingCallback,
} from './types.js';

const STREAM_DELIMITER = '\n';
const HEALTH_CHECK_INTERVAL = 5000;
export const GENKIT_REFLECTION_API_SPEC_VERSION = 1;

export interface RuntimeManagerOptions {
  /** URL of the telemetry server. */
  telemetryServerUrl?: string;
  /** Whether to clean up unhealthy runtimes. */
  manageHealth?: boolean;
  /** Project root dir. If not provided will be inferred from CWD. */
  projectRoot: string;
  /** An optional process manager for the main application process. */
  processManager?: ProcessManager;
  /** Whether to disable realtime telemetry streaming. Defaults to false. */
  disableRealtimeTelemetry?: boolean;
  /** Experimental Reflection V2 flag */
  experimentalReflectionV2?: boolean;
  /** Reflection V2 Port */
  reflectionV2Port?: number;
  /** Interface the Reflection V2 server binds. Defaults to `127.0.0.1`. */
  reflectionV2Host?: string;
  /**
   * Shared secret for the reflection API. v1: sent as
   * `x-genkit-reflection-secret` to runtimes that don't advertise their own.
   * v2: required in every runtime's `register`. Undefined disables auth.
   */
  reflectionSecret?: string;
  /**
   * When true, the manager keeps `telemetryServerUrl` for its own Dev UI reads
   * but does not hand it to the runtime over the reflection handshake. This
   * keeps Genkit's native direct-export instrumentation off, so only what the
   * app's own OTel SDK exports (e.g. via `genkit start --experimental-use-otel`)
   * reaches the telemetry server. Defaults to false.
   */
  suppressRuntimeTelemetry?: boolean;
}

export abstract class BaseRuntimeManager {
  constructor(
    readonly telemetryServerUrl: string | undefined,
    readonly projectRoot: string,
    readonly processManager?: ProcessManager,
    readonly disableRealtimeTelemetry: boolean = false,
    readonly suppressRuntimeTelemetry: boolean = false
  ) {}

  /**
   * Telemetry server URL to hand to runtimes over the reflection handshake.
   * Withheld under `suppressRuntimeTelemetry` (--experimental-use-otel) so the
   * runtime keeps native direct export off; `telemetryServerUrl` itself is
   * still used for the manager's own Dev UI reads. Every handshake path must
   * go through this so they can't drift apart.
   */
  get runtimeTelemetryServerUrl(): string | undefined {
    return this.suppressRuntimeTelemetry ? undefined : this.telemetryServerUrl;
  }

  abstract listRuntimes(): RuntimeInfo[];
  abstract getRuntimeById(id: string): RuntimeInfo | undefined;
  abstract getMostRecentRuntime(): RuntimeInfo | undefined;
  abstract getMostRecentDevUI(): DevToolsInfo | undefined;
  abstract onRuntimeEvent(
    listener: (eventType: RuntimeEvent, runtime: RuntimeInfo) => void
  ): () => void;
  abstract listActions(
    input?: apis.ListActionsRequest
  ): Promise<Record<string, Action>>;
  abstract runAction(
    input: apis.RunActionRequest,
    streamingCallback?: StreamingCallback<unknown>,
    onTraceId?: (traceId: string) => void,
    inputStream?: AsyncIterable<unknown>
  ): Promise<RunActionResponse>;
  abstract cancelAction(input: {
    traceId: string;
    runtimeId?: string;
  }): Promise<{ message: string }>;
  abstract listValues(
    input: apis.ListValuesRequest
  ): Promise<Record<string, unknown>>;

  abstract stop(): Promise<void>;

  /**
   * Retrieves all traces
   */
  async listTraces(
    input: apis.ListTracesRequest
  ): Promise<apis.ListTracesResponse> {
    const { limit, continuationToken, filter } = input;
    let query = '';
    if (limit) {
      query += `limit=${limit}`;
    }
    if (continuationToken) {
      if (query !== '') {
        query += '&';
      }
      query += `continuationToken=${continuationToken}`;
    }
    if (filter) {
      if (query !== '') {
        query += '&';
      }
      query += `filter=${encodeURI(JSON.stringify(filter))}`;
    }

    const response = await axios
      .get(`${this.telemetryServerUrl}/api/traces?${query}`)
      .catch((err) =>
        this.httpErrorHandler(err, `Error listing traces for query='${query}'.`)
      );

    return apis.ListTracesResponseSchema.parse(response.data);
  }

  /**
   * Retrieves all logs
   */
  async listLogs(input: apis.ListLogsRequest): Promise<apis.ListLogsResponse> {
    const { limit, continuationToken, filter } = input;

    let url = `${this.telemetryServerUrl}/api/logs`;
    if (filter?.traceId) {
      url = `${this.telemetryServerUrl}/api/traces/${filter.traceId}/logs`;
      if (filter.spanId) {
        url = `${this.telemetryServerUrl}/api/traces/${filter.traceId}/spans/${filter.spanId}/logs`;
      }
    }

    let query = '';
    if (limit) {
      query += `limit=${limit}`;
    }
    if (continuationToken) {
      if (query !== '') {
        query += '&';
      }
      query += `continuationToken=${continuationToken}`;
    }
    if (filter?.severityText) {
      if (query !== '') {
        query += '&';
      }
      query += `severityText=${encodeURIComponent(filter.severityText)}`;
    }
    if (filter?.severityNumber) {
      if (query !== '') {
        query += '&';
      }
      query += `severityNumber=${filter.severityNumber}`;
    }
    if (filter?.spanId && !filter?.traceId) {
      if (query !== '') {
        query += '&';
      }
      query += `spanId=${encodeURIComponent(filter.spanId)}`;
    }

    const fullUrl = query !== '' ? `${url}?${query}` : url;

    const response = await axios
      .get(fullUrl)
      .catch((err) =>
        this.httpErrorHandler(err, `Error listing logs for url='${fullUrl}'.`)
      );

    return apis.ListLogsResponseSchema.parse(response.data);
  }

  /**
   * Retrieves a trace for a given ID.
   */
  async getTrace(input: apis.GetTraceRequest): Promise<TraceData> {
    const { traceId } = input;
    const response = await axios
      .get(`${this.telemetryServerUrl}/api/traces/${traceId}`)
      .catch((err) =>
        this.httpErrorHandler(
          err,
          `Error getting trace for traceId='${traceId}'`
        )
      );

    return response.data as TraceData;
  }

  /**
   * Streams trace updates in real-time from the telemetry server.
   * Connects to the telemetry server's SSE endpoint and forwards updates via callback.
   */
  async streamTrace(
    input: apis.StreamTraceRequest,
    streamingCallback: StreamingCallback<unknown>
  ): Promise<void> {
    const { traceId } = input;

    if (!this.telemetryServerUrl) {
      throw new Error(
        'Telemetry server URL not configured. Cannot stream trace updates.'
      );
    }

    const response = await axios
      .get(`${this.telemetryServerUrl}/api/traces/${traceId}/stream`, {
        headers: {
          Accept: 'text/event-stream',
        },
        responseType: 'stream',
      })
      .catch((err) =>
        this.httpErrorHandler(
          err,
          `Error streaming trace for traceId='${traceId}'`
        )
      );

    const stream = response.data;
    let buffer = '';

    // Return a promise that resolves when the stream ends
    return new Promise<void>((resolve, reject) => {
      stream.on('data', (chunk: Buffer) => {
        buffer += chunk.toString();

        // Process complete messages (ending with \n\n)
        while (buffer.includes('\n\n')) {
          const messageEnd = buffer.indexOf('\n\n');
          const message = buffer.substring(0, messageEnd).trim();
          buffer = buffer.substring(messageEnd + 2);

          // Skip empty messages
          if (!message) {
            continue;
          }
          // Parse SSE data line - strip "data: " prefix
          try {
            const jsonData = message.startsWith('data: ')
              ? message.slice(6)
              : message;
            const parsed = JSON.parse(jsonData);
            streamingCallback(parsed);
          } catch (err) {
            logger.error(`Error parsing stream data: ${String(err)}`);
          }
        }
      });

      stream.on('end', () => {
        resolve();
      });

      stream.on('error', (err: Error) => {
        logger.error(`Stream error for traceId='${traceId}': ${err}`);
        reject(err);
      });
    });
  }

  /**
   * Adds a trace to the trace store
   */
  async addTrace(input: TraceData): Promise<void> {
    await axios
      .post(`${this.telemetryServerUrl}/api/traces/`, input)
      .catch((err) =>
        this.httpErrorHandler(err, 'Error writing trace to store.')
      );
  }

  /**
   * Handles an HTTP error.
   */
  protected httpErrorHandler(error: AxiosError, message?: string): never {
    // Only runtime reflection servers answer 401 (the body is empty by
    // design), so explain the secret mismatch instead of a bare failure.
    if (error.response?.status === 401) {
      throw new GenkitToolsError(unauthorizedMessage());
    }

    const newError = new GenkitToolsError(message || 'Internal Error');

    if (error.response) {
      // we got a non-200 response; copy the payload and rethrow
      const responseData = error.response.data as {
        message?: string;
        traceId?: string;
      };
      newError.data = error.response.data as GenkitError;
      newError.stack = responseData.message;
      if (responseData.message) {
        newError.data.data = {
          ...newError.data.data,
          genkitErrorMessage: message,
          genkitErrorDetails: {
            stack: responseData.message,
            traceId: responseData.traceId ?? '',
          },
        };
      }
      throw newError;
    }

    // We actually have an exception; wrap it and re-throw.
    throw new GenkitToolsError(message || 'Internal Error', {
      cause: error.cause,
    });
  }
}

export class RuntimeManager extends BaseRuntimeManager {
  private filenameToRuntimeMap: Record<string, RuntimeInfo> = {};
  private filenameToDevUiMap: Record<string, DevToolsInfo> = {};
  private idToFileMap: Record<string, string> = {};
  private eventEmitter = new EventEmitter();
  private watchers: chokidar.FSWatcher[] = [];
  private healthCheckInterval?: NodeJS.Timeout;
  // Secrets advertised in discovery files, by runtime ID. Kept out of
  // RuntimeInfo because RuntimeInfo is served to the Dev UI browser.
  private runtimeSecrets: Record<string, string> = {};

  private constructor(
    telemetryServerUrl: string | undefined,
    private manageHealth: boolean,
    projectRoot: string,
    processManager?: ProcessManager,
    disableRealtimeTelemetry?: boolean,
    private readonly reflectionSecret?: string,
    suppressRuntimeTelemetry?: boolean
  ) {
    super(
      telemetryServerUrl,
      projectRoot,
      processManager,
      disableRealtimeTelemetry,
      suppressRuntimeTelemetry
    );
  }

  /**
   * Creates a new runtime manager.
   */
  static async create(
    options: RuntimeManagerOptions
  ): Promise<BaseRuntimeManager> {
    if (options.experimentalReflectionV2) {
      const { RuntimeManagerV2 } = await import('./manager-v2.js');
      return RuntimeManagerV2.create(options);
    }

    const manager = new RuntimeManager(
      options.telemetryServerUrl,
      options.manageHealth ?? true,
      options.projectRoot,
      options.processManager,
      options.disableRealtimeTelemetry,
      options.reflectionSecret,
      options.suppressRuntimeTelemetry
    );
    await manager.setupRuntimesWatcher();
    await manager.setupDevUiWatcher();
    if (manager.manageHealth) {
      manager.healthCheckInterval = setInterval(() => {
        void manager.performHealthChecks();
      }, HEALTH_CHECK_INTERVAL);
    }
    return manager;
  }

  /**
   * Stops the runtime manager and cleans up resources.
   */
  async stop() {
    if (this.healthCheckInterval) {
      clearInterval(this.healthCheckInterval);
    }
    await Promise.all(this.watchers.map((watcher) => watcher.close()));
    if (this.processManager) {
      await this.processManager.kill();
    }
  }

  /**
   * Lists all active runtimes
   */
  listRuntimes(): RuntimeInfo[] {
    return Object.values(this.filenameToRuntimeMap);
  }

  /**
   * Gets the runtime info for a given ID.
   */
  getRuntimeById(id: string): RuntimeInfo | undefined {
    const fileName = this.idToFileMap[id];
    return fileName ? this.filenameToRuntimeMap[fileName] : undefined;
  }

  /**
   * Gets the runtime that was started most recently.
   */
  getMostRecentRuntime(): RuntimeInfo | undefined {
    const runtimes = Object.values(this.filenameToRuntimeMap);
    return runtimes.length === 0
      ? undefined
      : runtimes.reduce((a, b) =>
          new Date(a.timestamp) > new Date(b.timestamp) ? a : b
        );
  }

  /**
   * Gets the Dev UI that was started most recently.
   */
  getMostRecentDevUI(): DevToolsInfo | undefined {
    const toolsInfo = Object.values(this.filenameToDevUiMap);
    return toolsInfo.length === 0
      ? undefined
      : toolsInfo.reduce((a, b) =>
          new Date(a.timestamp) > new Date(b.timestamp) ? a : b
        );
  }

  /**
   * Subscribe to changes to the available runtimes. e.g.) whenever a new
   * runtime is added or removed.
   *
   * The `listener` will be called with the `eventType` that occured and the
   * `runtime` to which it applies.
   *
   * @param listener the callback function.
   * @returns an unsubscriber function.
   */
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

  /**
   * Retrieves all runnable actions.
   */
  async listActions(
    input?: apis.ListActionsRequest
  ): Promise<Record<string, Action>> {
    const runtime = input?.runtimeId
      ? this.getRuntimeById(input.runtimeId)
      : this.getMostRecentRuntime();
    if (!runtime) {
      throw new Error(
        input?.runtimeId
          ? `No runtime found with ID ${input.runtimeId}.`
          : 'No runtimes found. Make sure your app is running using the `start_runtime` MCP tool or the CLI: `genkit start -- ...`. See getting started documentation.'
      );
    }
    const response = await axios
      .get(`${runtime.reflectionServerUrl}/api/actions`, {
        headers: this.authHeaders(runtime),
      })
      .catch((err) => this.httpErrorHandler(err, 'Error listing actions.'));
    return response.data as Record<string, Action>;
  }

  /**
   * Retrieves all values.
   */
  async listValues(
    input: apis.ListValuesRequest
  ): Promise<Record<string, unknown>> {
    const runtime = input.runtimeId
      ? this.getRuntimeById(input.runtimeId)
      : this.getMostRecentRuntime();
    if (!runtime) {
      throw new Error(
        input?.runtimeId
          ? `No runtime found with ID ${input.runtimeId}.`
          : 'No runtimes found. Make sure your app is running using `genkit start -- ...`. See getting started documentation.'
      );
    }
    try {
      const response = await axios.get(
        `${runtime.reflectionServerUrl}/api/values`,
        {
          params: {
            type: input.type,
          },
          headers: this.authHeaders(runtime),
        }
      );
      return response.data as Record<string, unknown>;
    } catch (err) {
      if ((err as AxiosError).response?.status === 404) {
        return {};
      } else if ((err as AxiosError).response?.status === 400) {
        const data = (err as AxiosError).response?.data;
        const message = typeof data === 'string' ? data : JSON.stringify(data);
        throw new GenkitToolsError(`Bad request: ${message}`);
      }
      this.httpErrorHandler(err as AxiosError, 'Error listing values.');
    }
  }

  /**
   * Runs an action.
   */
  async runAction(
    input: apis.RunActionRequest,
    streamingCallback?: StreamingCallback<unknown>,
    onTraceId?: (traceId: string) => void,
    _inputStream?: AsyncIterable<unknown>
  ): Promise<RunActionResponse> {
    const runtime = input.runtimeId
      ? this.getRuntimeById(input.runtimeId)
      : this.getMostRecentRuntime();
    if (!runtime) {
      throw new Error(
        input.runtimeId
          ? `No runtime found with ID ${input.runtimeId}.`
          : 'No runtimes found. Make sure your app is running using the `start_runtime` MCP tool or the CLI: `genkit start -- ...`. See getting started documentation.'
      );
    }
    if (streamingCallback) {
      const response = await axios
        .post(
          `${runtime.reflectionServerUrl}/api/runAction?stream=true`,
          input,
          {
            headers: {
              'Content-Type': 'application/json',
              ...this.authHeaders(runtime),
            },
            responseType: 'stream',
          }
        )
        .catch((err) =>
          this.handleStreamError(
            err,
            `Error running action key='${input.key}'.`
          )
        );
      let genkitVersion: string;
      if (response.headers['x-genkit-version']) {
        genkitVersion = response.headers['x-genkit-version'];
      }

      const traceId = response.headers['x-genkit-trace-id'];
      if (traceId && onTraceId) {
        onTraceId(traceId);
      }

      const stream = response.data;

      let buffer = '';
      stream.on('data', (data: string) => {
        buffer += data;
        while (buffer.includes(STREAM_DELIMITER)) {
          try {
            streamingCallback(
              JSON.parse(buffer.substring(0, buffer.indexOf(STREAM_DELIMITER)))
            );
            buffer = buffer.substring(
              buffer.indexOf(STREAM_DELIMITER) + STREAM_DELIMITER.length
            );
          } catch (err) {
            logger.error(`Bad stream: ${String(err)}`);
            break;
          }
        }
      });
      let resolver: (op: RunActionResponse) => void;
      let rejecter: (err: Error) => void;
      const promise = new Promise<RunActionResponse>((resolve, reject) => {
        resolver = resolve;
        rejecter = reject;
      });
      stream.on('end', () => {
        const parsedBuffer = JSON.parse(buffer);
        if (parsedBuffer.error) {
          const err = new GenkitToolsError(
            `Error running action key='${input.key}'.`
          );
          // massage the error into a shape dev ui expects
          err.data = {
            ...parsedBuffer.error,
            stack: parsedBuffer.error?.details?.stack,
            data: {
              genkitErrorMessage: parsedBuffer.error?.message,
              genkitErrorDetails: parsedBuffer.error?.details,
            },
          };
          rejecter(err);
          return;
        }
        const actionResponse = RunActionResponseSchema.parse(parsedBuffer);
        if (genkitVersion) {
          actionResponse.genkitVersion = genkitVersion;
        }
        resolver(actionResponse);
      });
      stream.on('error', (err: Error) => {
        rejecter(err);
      });
      return promise;
    } else {
      // runAction should use chunked JSON streaming to send early headers
      const response = await axios
        .post(`${runtime.reflectionServerUrl}/api/runAction`, input, {
          headers: {
            'Content-Type': 'application/json',
            ...this.authHeaders(runtime),
          },
          responseType: 'stream', // Use stream to get early headers
        })
        .catch((err) =>
          this.handleStreamError(
            err,
            `Error running action key='${input.key}'.`
          )
        );

      const traceId = response.headers['x-genkit-trace-id'];
      if (traceId && onTraceId) {
        onTraceId(traceId);
      }

      return new Promise<RunActionResponse>((resolve, reject) => {
        let buffer = '';

        response.data.on('data', (chunk: Buffer) => {
          buffer += chunk.toString();
        });

        response.data.on('end', () => {
          try {
            const responseData = JSON.parse(buffer);

            if (responseData.error) {
              const err = new GenkitToolsError(
                `Error running action key='${input.key}'.`
              );
              // massage the error into a shape dev ui expects
              err.data = {
                ...responseData.error,
                stack: responseData.error?.details?.stack,
                data: {
                  genkitErrorMessage: responseData.error?.message,
                  genkitErrorDetails: responseData.error?.details,
                },
              };
              reject(err);
              return;
            }

            // Handle backward compatibility - add trace ID from header if not in body
            if (!responseData.telemetry && traceId) {
              responseData.telemetry = { traceId: traceId };
            }

            const parsed = RunActionResponseSchema.parse(responseData);
            if (response.headers['x-genkit-version']) {
              parsed.genkitVersion = response.headers['x-genkit-version'];
            }
            resolve(parsed);
          } catch (err) {
            reject(
              new GenkitToolsError(`Failed to parse response: ${String(err)}`)
            );
          }
        });

        response.data.on('error', (err: Error) => {
          reject(err);
        });
      });
    }
  }

  /**
   * Cancels an in-flight action by trace ID
   */
  async cancelAction(input: {
    traceId: string;
    runtimeId?: string;
  }): Promise<{ message: string }> {
    const runtime = input.runtimeId
      ? this.getRuntimeById(input.runtimeId)
      : this.getMostRecentRuntime();
    if (!runtime) {
      throw new Error(
        input.runtimeId
          ? `No runtime found with ID ${input.runtimeId}.`
          : 'No runtimes found. Make sure your app is running.'
      );
    }

    try {
      const response = await axios.post(
        `${runtime.reflectionServerUrl}/api/cancelAction`,
        { traceId: input.traceId },
        {
          headers: {
            'Content-Type': 'application/json',
            ...this.authHeaders(runtime),
          },
        }
      );
      return response.data;
    } catch (err) {
      const axiosError = err as AxiosError;
      if (axiosError.response?.status === 404) {
        const error = new GenkitToolsError(
          'Action not found or already completed'
        );
        error.data = {
          message: 'Action not found or already completed',
        };
        (error.data as { statusCode?: number }).statusCode = 404;
        throw error;
      }
      this.httpErrorHandler(axiosError);
    }
  }

  /**
   * Notifies the runtime of dependencies it may need (e.g. telemetry server URL).
   */
  private async notifyRuntime(runtime: RuntimeInfo) {
    try {
      await axios.post(
        `${runtime.reflectionServerUrl}/api/notify`,
        {
          telemetryServerUrl: this.runtimeTelemetryServerUrl,
          reflectionApiSpecVersion: GENKIT_REFLECTION_API_SPEC_VERSION,
        },
        { headers: this.authHeaders(runtime) }
      );
    } catch (error) {
      if ((error as AxiosError).response?.status === 401) {
        logger.error(unauthorizedMessage(runtime));
        return;
      }
      logger.error(`Failed to notify runtime ${runtime.id}: ${String(error)}`);
    }
  }

  /**
   * Reflection auth header for a runtime (see {@link secretForRuntime}). Old
   * runtimes ignore the header.
   */
  private authHeaders(runtime: RuntimeInfo): Record<string, string> {
    const secret = secretForRuntime(
      runtime.reflectionServerUrl,
      this.runtimeSecrets[runtime.id],
      this.reflectionSecret
    );
    return secret ? { [REFLECTION_SECRET_HEADER]: secret } : {};
  }

  /**
   * Sets up a watcher for the runtimes directory.
   */
  private async setupRuntimesWatcher() {
    try {
      const runtimesDir = await findRuntimesDir(this.projectRoot);
      await fs.mkdir(runtimesDir, { recursive: true });
      logger.debug(`Watching runtimes in ${runtimesDir}`);
      const watcher = chokidar.watch(runtimesDir, {
        persistent: true,
        ignoreInitial: false,
      });
      this.watchers.push(watcher);
      watcher.on('add', (filePath) => {
        void this.handleNewRuntime(filePath);
      });
      if (this.manageHealth) {
        watcher.on('unlink', (filePath) => this.handleRemovedRuntime(filePath));
      }
      // eagerly check existing runtimes on first load.
      for (const runtime of await fs.readdir(runtimesDir)) {
        await this.handleNewRuntime(path.resolve(runtimesDir, runtime));
      }
    } catch (error) {
      logger.error('Failed to set up runtimes watcher:', error);
    }
  }

  /**
   * Sets up a watcher for the servers directory.
   */
  private async setupDevUiWatcher() {
    try {
      const serversDir = await findServersDir(this.projectRoot);
      await fs.mkdir(serversDir, { recursive: true });
      const watcher = chokidar.watch(serversDir, {
        persistent: true,
        ignoreInitial: false,
      });
      this.watchers.push(watcher);
      watcher.on('add', (filePath) => {
        void this.handleNewDevUi(filePath);
      });
      if (this.manageHealth) {
        watcher.on('unlink', (filePath) => this.handleRemovedDevUi(filePath));
      }
      // eagerly check existing Dev UI on first load.
      for (const toolsInfo of await fs.readdir(serversDir)) {
        await this.handleNewDevUi(path.resolve(serversDir, toolsInfo));
      }
    } catch (error) {
      logger.error('Failed to set up tools server watcher:', error);
    }
  }

  /**
   * Handles a new Dev UI file.
   */
  private async handleNewDevUi(filePath: string) {
    try {
      if (!fsSync.existsSync(filePath)) {
        // file already got deleted, ignore...
        return;
      }
      const { content, toolsInfo } = await retriable(
        async () => {
          const content = await fs.readFile(filePath, 'utf-8');
          const toolsInfo = JSON.parse(content) as DevToolsInfo;
          return { content, toolsInfo };
        },
        { maxRetries: 10, delayMs: 500 }
      );

      if (isValidDevToolsInfo(toolsInfo)) {
        const fileName = path.basename(filePath);
        if (await checkServerHealth(toolsInfo.url)) {
          this.filenameToDevUiMap[fileName] = toolsInfo;
        } else {
          logger.debug('Found an unhealthy tools config file', fileName);
          await removeToolsInfoFile(fileName, this.projectRoot);
        }
      } else {
        logger.error(`Unexpected file in the servers directory: ${content}`);
      }
    } catch (error) {
      logger.error('Error reading tools config', error);
      return undefined;
    }
  }

  /**
   * Handles a removed Dev UI file.
   */
  private handleRemovedDevUi(filePath: string) {
    const fileName = path.basename(filePath);
    if (fileName in this.filenameToDevUiMap) {
      const toolsInfo = this.filenameToDevUiMap[fileName];
      delete this.filenameToDevUiMap[fileName];
      logger.debug(`Removed Dev UI with url ${toolsInfo.url}.`);
    }
  }

  /**
   * Handles a new runtime file.
   */
  private async handleNewRuntime(filePath: string) {
    try {
      if (!fsSync.existsSync(filePath)) {
        // file already got deleted, ignore...
        return;
      }
      const { runtimeInfo, reflectionSecret } = await retriable(
        async () => {
          const content = await fs.readFile(filePath, 'utf-8');
          // Dev runtimes advertise the secret they enforce so any local CLI
          // process can reach them. Split it off here so RuntimeInfo, which
          // is emitted in events and served to the Dev UI, never carries it.
          const { reflectionSecret, ...runtimeInfo } = JSON.parse(
            content
          ) as RuntimeFileData;
          runtimeInfo.projectName = projectNameFromGenkitFilePath(filePath);
          return { runtimeInfo, reflectionSecret };
        },
        { maxRetries: 10, delayMs: 500 }
      );

      if (isValidRuntimeInfo(runtimeInfo)) {
        if (!runtimeInfo.name) {
          runtimeInfo.name = runtimeInfo.id;
        }
        const fileName = path.basename(filePath);
        if (
          await checkServerHealth(
            runtimeInfo.reflectionServerUrl,
            runtimeInfo.id
          )
        ) {
          if (
            runtimeInfo.reflectionApiSpecVersion !==
            GENKIT_REFLECTION_API_SPEC_VERSION
          ) {
            if (
              !runtimeInfo.reflectionApiSpecVersion ||
              runtimeInfo.reflectionApiSpecVersion <
                GENKIT_REFLECTION_API_SPEC_VERSION
            ) {
              logger.warn(
                'Genkit CLI is newer than runtime library. Some feature may not be supported. ' +
                  'Consider upgrading your runtime library version (debug info: expected ' +
                  `${GENKIT_REFLECTION_API_SPEC_VERSION}, got ${runtimeInfo.reflectionApiSpecVersion}).`
              );
            } else {
              logger.error(
                'Genkit CLI version is outdated. Please update `genkit-cli` to the latest version.'
              );
              process.exit(1);
            }
          }
          // Only stored for tracked runtimes, so handleRemovedRuntime cleans it
          // up. The health check above does not need it.
          if (typeof reflectionSecret === 'string' && reflectionSecret) {
            this.runtimeSecrets[runtimeInfo.id] = reflectionSecret;
          }
          this.filenameToRuntimeMap[fileName] = runtimeInfo;
          this.idToFileMap[runtimeInfo.id] = fileName;
          this.eventEmitter.emit(RuntimeEvent.ADD, runtimeInfo);
          await this.notifyRuntime(runtimeInfo);
          logger.debug(
            `Added runtime with ID ${runtimeInfo.id} at URL: ${runtimeInfo.reflectionServerUrl}`
          );
        } else {
          await this.removeRuntime(fileName);
        }
      } else {
        // Never log the raw file: it may carry reflectionSecret.
        logger.error(
          `Unexpected file in the runtimes directory: ${path.basename(filePath)} ` +
            `(fields: ${Object.keys(runtimeInfo).join(', ') || 'none'})`
        );
      }
    } catch (error) {
      // V8 quotes part of the input in JSON SyntaxErrors, which could expose
      // the secret from a truncated or corrupt runtime file.
      if (error instanceof SyntaxError) {
        logger.error(`Error processing file ${filePath}: invalid JSON.`);
      } else {
        logger.error(`Error processing file ${filePath}:`, error);
      }
    }
  }

  /**
   * Handles a removed runtime file.
   */
  private handleRemovedRuntime(filePath: string) {
    const fileName = path.basename(filePath);
    if (fileName in this.filenameToRuntimeMap) {
      const runtime = this.filenameToRuntimeMap[fileName];
      delete this.filenameToRuntimeMap[fileName];
      delete this.idToFileMap[runtime.id];
      delete this.runtimeSecrets[runtime.id];
      this.eventEmitter.emit(RuntimeEvent.REMOVE, runtime);
      logger.debug(`Removed runtime with id ${runtime.id}.`);
    }
  }

  /**
   * Handles a stream error by reading the stream and then calling httpErrorHandler.
   */
  private async handleStreamError(
    error: AxiosError,
    message: string
  ): Promise<never> {
    if (
      error.response &&
      error.config?.responseType === 'stream' &&
      typeof (error.response.data as NodeJS.ReadableStream | undefined)?.on ===
        'function'
    ) {
      try {
        const body = await this.streamToString(
          error.response.data as NodeJS.ReadableStream
        );
        try {
          error.response.data = JSON.parse(body);
        } catch {
          error.response.data = {
            message: body || 'Unknown error',
          };
        }
      } catch (e) {
        // If stream reading fails, we must replace the stream object with a safe error object
        // to prevent circular structure errors during JSON serialization.
        error.response.data = {
          message: 'Failed to read error response stream',
          details: String(e),
        };
      }
    }
    this.httpErrorHandler(error, message);
  }

  /**
   * Helper to convert a stream to string.
   */
  private streamToString(stream: NodeJS.ReadableStream): Promise<string> {
    return new Promise((resolve, reject) => {
      let buffer = '';
      stream.on('data', (chunk: Buffer) => {
        buffer += chunk.toString();
      });
      stream.on('end', () => {
        resolve(buffer);
      });
      stream.on('error', (err: Error) => {
        reject(err);
      });
    });
  }

  /**
   * Performs health checks on all runtimes.
   */
  private async performHealthChecks() {
    const healthCheckPromises = Object.entries(this.filenameToRuntimeMap).map(
      async ([fileName, runtime]) => {
        if (
          !(await checkServerHealth(runtime.reflectionServerUrl, runtime.id))
        ) {
          await this.removeRuntime(fileName);
        }
      }
    );
    return Promise.all(healthCheckPromises);
  }

  /**
   * Removes the runtime file which will trigger the removal watcher.
   */
  private async removeRuntime(fileName: string) {
    try {
      const runtimesDir = await findRuntimesDir(this.projectRoot);
      const runtimeFilePath = path.join(runtimesDir, fileName);
      await fs.unlink(runtimeFilePath);
    } catch (error) {
      logger.debug(`Failed to delete runtime file: ${String(error)}`);
    }
    logger.debug(`Removed unhealthy runtime ${fileName} from manager.`);
  }
}

/** On-disk shape of a runtime discovery file. */
type RuntimeFileData = RuntimeInfo & { reflectionSecret?: string };

/** Explains a 401 from a runtime's reflection API and how to fix it. */
function unauthorizedMessage(runtime?: RuntimeInfo): string {
  const who = runtime ? `Runtime ${runtime.id}` : 'The runtime';
  return (
    `${who} rejected the reflection secret. It was started with a ` +
    'GENKIT_REFLECTION_SECRET_TOKEN this CLI does not know. Set the same ' +
    'GENKIT_REFLECTION_SECRET_TOKEN for the CLI, or restart the runtime ' +
    'through this CLI (e.g. `genkit start -- ...`).'
  );
}

/**
 * Checks if the runtime file is valid.
 */
function isValidRuntimeInfo(data: unknown): data is RuntimeInfo {
  if (typeof data !== 'object' || data === null) {
    return false;
  }
  const record = data as Record<string, unknown>;
  let timestamp = '';
  // runtime filename might come with underscores due OS filename restrictions
  // revert the underscores so the timestamp gets parsed correctly
  if (typeof record.timestamp === 'string') {
    timestamp = record.timestamp.replaceAll('_', ':');
  }

  return (
    typeof record.id === 'string' &&
    typeof record.pid === 'number' &&
    typeof record.reflectionServerUrl === 'string' &&
    typeof record.timestamp === 'string' &&
    !isNaN(Date.parse(timestamp)) &&
    (record.name === undefined || typeof record.name === 'string')
  );
}
