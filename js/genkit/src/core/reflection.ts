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

import express from 'express';
import fs from 'fs/promises';
import getPort, { portNumbers } from 'get-port';
import type { Server } from 'http';
import path from 'path';
import * as z from 'zod';
import { StatusCodes, statusNameToCode, type Status } from './action.js';
import { getGenkitRuntimeConfig } from './config.js';
import { GENKIT_REFLECTION_API_SPEC_VERSION, GENKIT_VERSION } from './index.js';
import { logger } from './logging.js';
import {
  DEFAULT_REFLECTION_PORT,
  REFLECTION_SECRET_HEADER,
  advertisedReflectionHost,
  isLoopbackHost,
  resolveReflectionConfig,
  resolveReflectionServerConfig,
  secretsEqual,
  type ReflectionPort,
  type ReflectionServerConfig,
} from './reflection-config.js';
import {
  rejectCrossSiteBrowserRequests,
  requireLoopbackHost,
  sendText,
} from './reflection-security.js';
import type { Registry } from './registry.js';
import { toJsonSchema } from './schema.js';
import { flushTracing, setTelemetryServerUrl } from './tracing.js';
import { isDevEnv } from './utils.js';

/** Bind attempts for a probed (unchosen) port before giving up. */
const PROBE_BIND_ATTEMPTS = 5;

function listenOnce(
  app: express.Express,
  port: number,
  host: string
): Promise<Server> {
  return new Promise<Server>((resolve, reject) => {
    const s = app.listen(port, host, (err?: Error) => {
      if (err) {
        reject(err);
      } else {
        resolve(s);
      }
    });
  });
}

function isAddressInUse(e: unknown): boolean {
  return e instanceof Error && 'code' in e && e.code === 'EADDRINUSE';
}

// TODO: Move this to common location for schemas.
export const RunActionResponseSchema = z.object({
  result: z.unknown().optional(),
  error: z.unknown().optional(),
  telemetry: z
    .object({
      traceId: z.string().optional(),
    })
    .optional(),
});
export type RunActionResponse = z.infer<typeof RunActionResponseSchema>;

export interface ReflectionServerOptions {
  /**
   * Exact port to bind; fails if it is taken. `0` lets the OS pick. When
   * unset, probes upward from 3100. `GENKIT_REFLECTION_PORT` overrides this.
   */
  port?: number;
  /** Body size limit for the server. Defaults to `30mb`. */
  bodyLimit?: string;
  /** Configured environments. Defaults to `dev`. */
  configuredEnvs?: string[];
  /** Display name that will be shown in developer tooling. */
  name?: string;
}

/**
 * Checks if an error is an AbortError (from AbortController.abort()).
 */
function isAbortError(err: any): boolean {
  return (
    err?.name === 'AbortError' ||
    (typeof DOMException !== 'undefined' &&
      err instanceof DOMException &&
      err.name === 'AbortError')
  );
}

/**
 * Reflection server exposes an API for inspecting and interacting with Genkit in development.
 *
 * This is for use in development environments.
 *
 * @hidden
 */
export class ReflectionServer {
  /** List of all running servers needed to be cleaned up on process exit. */
  private static RUNNING_SERVERS: ReflectionServer[] = [];

  /** Registry instance to be used for API calls. */
  private registry: Registry;
  /** Options for the reflection server. */
  private options: ReflectionServerOptions;
  /** Port the server is actually running on. This may differ from `options.port` if the original was occupied. Null if server is not running. */
  private port: number | null = null;
  /** Express server instance. Null if server is not running. */
  private server: Server | null = null;
  /** Path to the runtime file. Null if server is not running. */
  private runtimeFilePath: string | null = null;
  /** Map of active actions indexed by trace ID for cancellation support. */
  private activeActions = new Map<
    string,
    {
      abortController: AbortController;
      startTime: Date;
    }
  >();
  private v2Server: any | null = null;

  constructor(registry: Registry, options?: ReflectionServerOptions) {
    this.registry = registry;
    this.options = {
      bodyLimit: '30mb',
      configuredEnvs: ['dev'],
      ...options,
    };
  }

  get runtimeId() {
    return `${process.pid}${this.port !== null ? `-${this.port}` : ''}`;
  }

  /**
   * Finds a free port, probing upward from `startPort`. Used only when no
   * port was chosen; a chosen port is bound exactly.
   */
  async findPort(startPort: number = DEFAULT_REFLECTION_PORT): Promise<number> {
    const chosenPort = startPort;
    const freePort = await getPort({
      // Clamped: portNumbers rejects anything above 65535, which a caller
      // starting from a high ephemeral port would otherwise hit.
      port: portNumbers(chosenPort, Math.min(chosenPort + 100, 65535)),
    });
    if (freePort !== chosenPort) {
      logger.warn(
        `Port ${chosenPort} is already in use, using next available port ${freePort} instead.`
      );
    }
    return freePort;
  }

  /**
   * Binds `app` and sets `this.port`.
   *
   * A chosen port (env or code) is bound exactly or fails: shifting to the
   * next free one would leave whoever chose it talking to a dead port.
   *
   * A probed port is retried on EADDRINUSE: findPort() checks a port and
   * releases it before listen() binds, so another process starting at the
   * same time (e.g. two runtimes in a monorepo) can take it in between.
   */
  private async listen(
    app: express.Express,
    host: string,
    port: ReflectionPort
  ): Promise<Server> {
    if (port.kind === 'pinned') {
      this.port = port.port;
      return listenOnce(app, port.port, host);
    }
    for (let attempt = 1; ; attempt++) {
      this.port = await this.findPort();
      try {
        return await listenOnce(app, this.port, host);
      } catch (e) {
        if (!isAddressInUse(e) || attempt >= PROBE_BIND_ATTEMPTS) {
          throw e;
        }
        logger.debug(
          `Port ${this.port} was taken before it could be bound, probing again.`
        );
      }
    }
  }

  /**
   * Rejects a request that does not carry the configured secret.
   *
   * `/api/__health` is exempt: it carries no registry content and is what
   * orchestrators and the CLI probe before they have any reason to know a
   * secret. The 401 body is empty on purpose.
   */
  private authMiddleware(secret: string): express.RequestHandler {
    return (req, res, next) => {
      if (req.path === '/api/__health') {
        next();
        return;
      }
      const provided = req.header(REFLECTION_SECRET_HEADER);
      if (!provided || !secretsEqual(provided, secret)) {
        res.status(401).end();
        return;
      }
      next();
    };
  }

  /**
   * Starts the server.
   *
   * The server will be registered to be shut down on process exit.
   */
  async start() {
    if (getGenkitRuntimeConfig().sandboxedRuntime) {
      logger.debug(
        'Skipping ReflectionServer start: not supported in sandboxed runtime.'
      );
      return;
    }
    const resolved = resolveReflectionConfig(process.env, {
      port: this.options.port,
    });
    if (resolved.kind === 'disabled') {
      logger.debug('Reflection API disabled by GENKIT_REFLECTION_ENABLED.');
      return;
    }
    // Reaching start() is itself a request for a server, so `off` (nothing in
    // the environment turned it on) still starts one, with the environment's
    // host/port/v2 settings. Genkit's own constructor checks the config first
    // and does not call start() at all.
    const config: ReflectionServerConfig =
      resolved.kind === 'off'
        ? resolveReflectionServerConfig(process.env, {
            port: this.options.port,
          })
        : resolved;
    if (config.kind === 'v2') {
      const { ReflectionServerV2 } = await import('./reflection-v2.js');
      this.v2Server = new ReflectionServerV2(this.registry, {
        configuredEnvs: this.options.configuredEnvs,
        name: this.options.name,
        url: config.url,
        secret: config.secret,
      });
      await this.v2Server.start();
      ReflectionServer.RUNNING_SERVERS.push(this);
      return;
    }

    const server = express();

    // No reply of this server is a page. A browser must not guess otherwise,
    // and text replies go out as text/plain (see sendText).
    server.use((_req, res, next) => {
      res.setHeader('X-Content-Type-Options', 'nosniff');
      next();
    });
    // Before a body is parsed: on a loopback bind, a request that names any
    // other host got here through a rebound DNS name.
    server.use(requireLoopbackHost(config.host));
    // The routes that change something: a page on another site (or another
    // port) can post to them without being able to read the answer.
    const rejectCrossSite = rejectCrossSiteBrowserRequests();
    server.post(
      ['/api/runAction', '/api/cancelAction', '/api/notify'],
      rejectCrossSite
    );

    server.use(express.json({ limit: this.options.bodyLimit }));
    server.use((req, res, next) => {
      res.header('x-genkit-version', GENKIT_VERSION);
      next();
    });
    if (config.secret) {
      server.use(this.authMiddleware(config.secret));
    } else if (!isLoopbackHost(config.host)) {
      logger.warn(
        `Reflection API is listening on ${config.host} without authentication. ` +
          'Anyone who can reach this port can run any registered action. Set ' +
          'GENKIT_REFLECTION_SECRET_TOKEN, or front it with your own auth.'
      );
    }

    server.get('/api/__health', async (req, response) => {
      if (req.query['id'] && req.query['id'] !== this.runtimeId) {
        sendText(response, 503, 'Invalid runtime ID');
        return;
      }
      await this.registry.listActions();
      sendText(response, 200, 'OK');
    });

    // Dev only, and POST only: it kills the server, so a page the developer
    // visits must not be able to take the process down with a bare GET (an
    // image tag is enough) or with a form posted from another site.
    if (isDevEnv()) {
      server.post(
        '/api/__quitquitquit',
        rejectCrossSite,
        async (_, response) => {
          logger.debug('Received quitquitquit');
          sendText(response, 200, 'OK');
          await this.stop();
        }
      );
    }

    server.get('/api/values', async (req, response, next) => {
      logger.debug('Fetching values.');
      try {
        const type = req.query.type;
        if (!type) {
          sendText(response, 400, 'Query parameter "type" is required.');
          return;
        }
        if (type !== 'defaultModel' && type !== 'middleware') {
          sendText(
            response,
            400,
            `'type' ${type} is not supported. Only 'defaultModel' and 'middleware' are supported`
          );
          return;
        }
        const values = await this.registry.listValues(type as string);
        const mappedValues: Record<string, any> = {};
        for (const [key, value] of Object.entries(values)) {
          mappedValues[key] =
            value &&
            (value as any).toJson &&
            typeof (value as any).toJson === 'function'
              ? (value as any).toJson()
              : value;
        }
        response.send(mappedValues);
      } catch (err) {
        const { message, stack } = err as Error;
        next({ message, stack });
      }
    });

    server.get('/api/actions', async (_, response, next) => {
      logger.debug('Fetching actions.');
      try {
        const actions = await this.registry.listResolvableActions();
        const convertedActions: Record<string, any> = {};
        Object.keys(actions).forEach((key) => {
          const action = actions[key];
          convertedActions[key] = {
            key,
            name: action.name,
            description: action.description,
            metadata: action.metadata,
          };
          if (action.inputSchema || action.inputJsonSchema) {
            convertedActions[key].inputSchema = toJsonSchema({
              schema: action.inputSchema,
              jsonSchema: action.inputJsonSchema,
            });
          }
          if (action.outputSchema || action.outputJsonSchema) {
            convertedActions[key].outputSchema = toJsonSchema({
              schema: action.outputSchema,
              jsonSchema: action.outputJsonSchema,
            });
          }
        });
        response.send(convertedActions);
      } catch (err) {
        const { message, stack } = err as Error;
        next({ message, stack });
      }
    });

    server.post('/api/runAction', async (request, response, next) => {
      const { key, input, init, context, telemetryLabels } = request.body ?? {};
      const { stream } = request.query;
      logger.debug(`Running action \`${key}\` with stream=${stream}...`);
      const abortController = new AbortController();
      let traceId: string | undefined;
      try {
        const action = await this.registry.lookupAction(key);
        if (!action) {
          sendText(response, 404, `action ${key} not found`);
          return;
        }
        // Set up onTraceStart callback to send trace ID in headers early.
        // This fires once for the root action span, before any streaming chunks
        // or final result are returned.
        const onTraceStartCallback = ({
          traceId: tid,
          spanId,
        }: {
          traceId: string;
          spanId: string;
        }) => {
          traceId = tid; // Update traceId for cleanup later
          this.activeActions.set(tid, {
            abortController,
            startTime: new Date(),
          });
          response.setHeader('X-Genkit-Trace-Id', tid);
          response.setHeader('X-Genkit-Span-Id', spanId);
          response.setHeader('X-Genkit-Version', GENKIT_VERSION);
          if (stream === 'true') {
            response.setHeader('Content-Type', 'text/plain');
            response.setHeader('Transfer-Encoding', 'chunked');
          } else {
            response.setHeader('Content-Type', 'application/json');
            // Force chunked encoding so we can flush headers early
            response.setHeader('Transfer-Encoding', 'chunked');
          }
          response.statusCode = 200;
          response.flushHeaders();
        };
        if (stream === 'true') {
          try {
            const callback = (chunk: unknown) => {
              response.write(JSON.stringify(chunk) + '\n');
            };
            const result = await action.run(input, {
              context: context || {},
              init,
              onChunk: callback,
              telemetryLabels,
              onTraceStart: onTraceStartCallback,
              abortSignal: abortController.signal,
            });
            await flushTracing();
            response.write(
              JSON.stringify({
                result: result.result,
                telemetry: {
                  traceId: result.telemetry.traceId,
                },
              } as RunActionResponse)
            );
            response.end();
          } catch (err) {
            const { message, stack } = err as Error;
            const isAbort = isAbortError(err);
            const code: StatusCodes = isAbort
              ? StatusCodes.CANCELLED
              : (statusNameToCode((err as any)?.status) ??
                StatusCodes.INTERNAL);
            // since we're streaming, we must do special error handling here -- the headers are already sent.
            const errorResponse: Status = {
              code,
              message: isAbort ? 'Action was cancelled' : message,
              details: {
                stack,
              },
            };
            if ((err as any).traceId) {
              errorResponse.details.traceId = (err as any).traceId;
            }
            response.write(
              JSON.stringify({
                error: errorResponse,
              } as RunActionResponse)
            );
            response.end();
          }
        } else {
          // Non-streaming: send JSON response
          const result = await action.run(input, {
            context: context || {},
            init,
            telemetryLabels,
            onTraceStart: onTraceStartCallback,
            abortSignal: abortController.signal,
          });
          await flushTracing();
          response.end(
            JSON.stringify({
              result: result.result,
              telemetry: {
                traceId: result.telemetry.traceId,
              },
            } as RunActionResponse)
          );
        }
      } catch (err) {
        const { message, stack } = err as Error;
        const isAbort = isAbortError(err);
        const code: StatusCodes = isAbort
          ? StatusCodes.CANCELLED
          : (statusNameToCode((err as any)?.status) ?? StatusCodes.INTERNAL);
        const errorResponse: Status = {
          code,
          message: isAbort ? 'Action was cancelled' : message,
          details: { stack, traceId: (err as any).traceId || traceId },
        };
        if (response.headersSent) {
          // Headers already sent via onTraceStart, must send error in response body
          response.end(
            JSON.stringify({ error: errorResponse } as RunActionResponse)
          );
        } else {
          // Headers not sent yet, use standard error handling
          next({ message, stack });
        }
      } finally {
        if (traceId) {
          this.activeActions.delete(traceId);
        }
      }
    });

    server.post('/api/cancelAction', async (request, response) => {
      const { traceId } = request.body ?? {};

      if (!traceId || typeof traceId !== 'string') {
        response.status(400).json({ error: 'traceId is required' });
        return;
      }

      const activeAction = this.activeActions.get(traceId);

      if (activeAction) {
        activeAction.abortController.abort();
        this.activeActions.delete(traceId);
        response.status(200).json({ message: 'Action cancelled' });
      } else {
        response.status(404).json({
          message: 'Action not found or already completed',
        });
      }
    });

    server.get('/api/envs', async (_, response) => {
      response.json(this.options.configuredEnvs);
    });

    server.post('/api/notify', async (request, response) => {
      const { telemetryServerUrl, reflectionApiSpecVersion } =
        request.body ?? {};
      if (!process.env.GENKIT_TELEMETRY_SERVER) {
        if (typeof telemetryServerUrl === 'string') {
          setTelemetryServerUrl(telemetryServerUrl);
          logger.debug(
            `Connected to telemetry server on ${telemetryServerUrl}`
          );
        }
      }
      if (reflectionApiSpecVersion !== GENKIT_REFLECTION_API_SPEC_VERSION) {
        if (
          !reflectionApiSpecVersion ||
          reflectionApiSpecVersion < GENKIT_REFLECTION_API_SPEC_VERSION
        ) {
          logger.warn(
            'WARNING: Genkit CLI version may be outdated. Please update `genkit-cli` to the latest version.'
          );
        } else {
          logger.warn(
            'Genkit CLI is newer than runtime library. Some feature may not be supported. ' +
              'Consider upgrading your runtime library version (debug info: expected ' +
              `${GENKIT_REFLECTION_API_SPEC_VERSION}, got ${reflectionApiSpecVersion}).`
          );
        }
      }
      sendText(response, 200, 'OK');
    });

    server.use(
      (
        err: any,
        req: express.Request,
        res: express.Response,
        next: express.NextFunction
      ) => {
        logger.error(err.stack);
        const error = err as Error;
        const { message, stack } = error;
        const errorResponse: Status = {
          code: StatusCodes.INTERNAL,
          message,
          details: {
            stack,
          },
        };

        // Headers may have been sent already (via onTraceStart), so check before setting status
        res.status(200).end(JSON.stringify({ error: errorResponse }));
      }
    );

    const listening = await this.listen(server, config.host, config.port);
    // Assigned only once listening, so stop() after a failed bind is a no-op
    // instead of closing a server that never started.
    this.server = listening;
    // With port 0 the OS picked the port; record the real one so the runtime
    // file and logs point at something reachable.
    const address = listening.address();
    if (address && typeof address === 'object') {
      this.port = address.port;
    }

    logger.debug(
      `Reflection server (${process.pid}) running on http://${config.host}:${this.port}`
    );
    ReflectionServer.RUNNING_SERVERS.push(this);

    try {
      await this.registry.listActions();
      // Dev only: the file exists so a local CLI watching the same filesystem
      // can discover this runtime. Nothing is watching in a container, and the
      // working directory is frequently read-only.
      if (isDevEnv()) {
        await this.writeRuntimeFile(config.host, config.secret);
      }
    } catch (e) {
      logger.error(`Error initializing plugins: ${e}`);
      try {
        await this.stop();
      } catch (err) {
        logger.error(`Failed to stop server gracefully: ${err}`);
      }
    }
  }

  /**
   * Stops the server and removes it from the list of running servers to clean up on exit.
   */
  async stop(): Promise<void> {
    // Claim the server before the first await: stop() can race with itself
    // (e.g. /api/__quitquitquit arriving alongside a SIGTERM), and a second
    // caller must see nothing left to stop rather than close it twice.
    const v2Server = this.v2Server;
    this.v2Server = null;
    if (v2Server) {
      await v2Server.stop();
      this.removeFromRunningServers();
      return;
    }

    const server = this.server;
    this.server = null;
    if (!server) {
      return;
    }
    await this.cleanupRuntimeFile();
    await new Promise<void>((resolve, reject) => {
      server.close((err) => {
        if (err) {
          logger.error(
            `Error shutting down reflection server on port ${this.port}: ${err}`
          );
          reject(err);
          return;
        }
        resolve();
      });
    });
    this.removeFromRunningServers();
    logger.debug(
      `Reflection server on port ${this.port} has successfully shut down.`
    );
    this.port = null;
  }

  private removeFromRunningServers() {
    const index = ReflectionServer.RUNNING_SERVERS.indexOf(this);
    if (index > -1) {
      ReflectionServer.RUNNING_SERVERS.splice(index, 1);
    }
  }

  /**
   * Writes the runtime file to the project root.
   */
  private async writeRuntimeFile(host: string, secret?: string) {
    try {
      const rootDir = await findProjectRoot();
      const runtimesDir = path.join(rootDir, '.genkit', 'runtimes');
      const date = new Date();
      const time = date.getTime();
      const timestamp = date.toISOString();
      this.runtimeFilePath = path.join(
        runtimesDir,
        `${this.runtimeId}-${time}.json`
      );
      const fileContent = JSON.stringify(
        {
          id: process.env.GENKIT_RUNTIME_ID || this.runtimeId,
          pid: process.pid,
          name: this.options.name,
          reflectionServerUrl: `http://${advertisedReflectionHost(host)}:${this.port}`,
          timestamp,
          genkitVersion: `nodejs/${GENKIT_VERSION}`,
          reflectionApiSpecVersion: GENKIT_REFLECTION_API_SPEC_VERSION,
          // Advertised so any local CLI process can reach this runtime, not
          // just the one that spawned it. Dev only, and mode 0600.
          reflectionSecret: secret,
        },
        null,
        2
      );
      await fs.mkdir(runtimesDir, { recursive: true });
      await fs.writeFile(this.runtimeFilePath, fileContent, {
        encoding: 'utf8',
        mode: 0o600,
      });
      logger.debug(`Runtime file written: ${this.runtimeFilePath}`);
    } catch (error) {
      logger.error(`Error writing runtime file: ${error}`);
    }
  }

  /**
   * Cleans up the port file.
   */
  private async cleanupRuntimeFile() {
    if (!this.runtimeFilePath) {
      return;
    }
    try {
      const fileContent = await fs.readFile(this.runtimeFilePath, 'utf8');
      const data = JSON.parse(fileContent);
      if (data.pid === process.pid) {
        await fs.unlink(this.runtimeFilePath);
        logger.debug(`Runtime file cleaned up: ${this.runtimeFilePath}`);
      }
    } catch (error) {
      logger.error(`Error cleaning up runtime file: ${error}`);
    }
  }

  /**
   * Stops all running reflection servers.
   */
  static async stopAll() {
    return Promise.all(
      ReflectionServer.RUNNING_SERVERS.map((server) => server.stop())
    );
  }
}

/**
 * Finds the project root by looking for a `package.json` file.
 */
async function findProjectRoot(): Promise<string> {
  let currentDir = process.cwd();
  while (currentDir !== path.parse(currentDir).root) {
    const packageJsonPath = path.join(currentDir, 'package.json');
    try {
      await fs.access(packageJsonPath);
      return currentDir;
    } catch {
      currentDir = path.dirname(currentDir);
    }
  }
  throw new Error('Could not find project root (package.json not found)');
}

// TODO: Verify that this works.
if (typeof module !== 'undefined' && 'hot' in module) {
  (module as any).hot.accept();
  (module as any).hot.dispose(async () => {
    logger.debug('Cleaning up reflection server(s) before module reload...');
    await ReflectionServer.stopAll();
  });
}
