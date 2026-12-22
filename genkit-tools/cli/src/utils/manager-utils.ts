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

import {
  LocalFileLogStore,
  LocalFileTraceStore,
  startTelemetryServer,
} from '@genkit-ai/telemetry-server';
import type { Status } from '@genkit-ai/tools-common';
import type {
  BaseRuntimeManager,
  GenkitToolsError,
} from '@genkit-ai/tools-common/manager';
import {
  DEFAULT_REFLECTION_V2_HOST,
  ProcessManager,
  REFLECTION_SECRET_ENV,
  RuntimeEvent,
  RuntimeManager,
  generateReflectionSecret,
  reflectionV2Url,
} from '@genkit-ai/tools-common/manager';
import {
  findRunningTelemetryServer,
  logger,
} from '@genkit-ai/tools-common/utils';
import getPort, { portNumbers } from 'get-port';

/** Shared help text for `--experimental-auth` on every command that spawns or hosts runtimes. */
export const EXPERIMENTAL_AUTH_OPTION_HELP =
  'Generate a reflection API secret and require it from runtimes (experimental; ' +
  'runtimes on older Genkit versions are rejected over the WebSocket protocol)';

/** Shared help text for `--reflection-v2-host`. */
export const REFLECTION_V2_HOST_OPTION_HELP =
  'Host/interface to bind the reflection v2 (WebSocket) server to (defaults to ' +
  '127.0.0.1). Use 0.0.0.0 when the runtime runs elsewhere, e.g. in a container ' +
  'or on a device; pair it with --experimental-auth.';

/**
 * Per-process cache of in-flight `resolveTelemetryServer` lookups.
 *
 * The CLI is single-process, but several telemetry-consumer commands call
 * `resolveTelemetryServer` more than once per invocation (e.g. once to
 * populate `GENKIT_TELEMETRY_SERVER` for a child runtime, once again to
 * query traces). Without this map, two concurrent calls for the same project
 * would each `getPort` a different port and double-start the server.
 *
 * Entries are removed when the underlying promise settles so a crashed or
 * stopped server can be re-discovered (or a fresh one started) on the next
 * call.
 */
const telemetryServerUrlCache = new Map<string, Promise<string>>();

/**
 * Returns the telemetry server address either based on environment setup or starts one.
 *
 * Resolution order:
 *   1. `GENKIT_TELEMETRY_SERVER` env var (unchanged from the original behavior,
 *      preserves the test "returns GENKIT_TELEMETRY_SERVER when set without
 *      starting a server").
 *   2. An already-running telemetry server advertised under
 *      `.genkit/servers/telemetry-*.json` for the same project root (new).
 *   3. Allocate a free port and start a fresh telemetry server against the
 *      same project root, advertising it via the discovery file so the next
 *      consumer can reuse it (existing port-allocation behavior, with the
 *      new `projectRoot` passed through to the telemetry server).
 *
 * This function is not idempotent across distinct project roots. Multiple
 * concurrent calls for the same project root are serialized via
 * {@link telemetryServerUrlCache}: the second caller awaits the first one's
 * promise instead of double-starting the server.
 */
export async function resolveTelemetryServer(options: {
  projectRoot: string;
  corsOrigin?: string;
}): Promise<string> {
  let telemetryServerUrl = process.env.GENKIT_TELEMETRY_SERVER;
  if (telemetryServerUrl) {
    return telemetryServerUrl;
  }

  // If another caller in this CLI process is already resolving (or starting)
  // a telemetry server for the same project, wait for their promise to settle
  // and return its URL. This is what prevents two telemetry-consumer
  // commands racing on `genkit trace list` from each spinning up their own
  // server against the same `.genkit/` directory.
  const cached = telemetryServerUrlCache.get(options.projectRoot);
  if (cached) {
    return cached;
  }

  const resolution = (async () => {
    // Try to discover an already-running telemetry server (started by
    // `genkit start`, another CLI command, etc.) before allocating a fresh
    // port. Healthy discovery files yield their URL; stale or unhealthy ones
    // are removed by the helper itself.
    const discoveredUrl = await findRunningTelemetryServer(
      options.projectRoot
    );
    if (discoveredUrl) {
      logger.debug(
        `Reusing running telemetry server at ${discoveredUrl} for project ${options.projectRoot}`
      );
      return discoveredUrl;
    }

    const host = '127.0.0.1';
    const telemetryPort = await getPort({
      port: portNumbers(4033, 4999),
      host,
    });
    const url = `http://${host}:${telemetryPort}`;
    await startTelemetryServer({
      port: telemetryPort,
      host,
      projectRoot: options.projectRoot,
      traceStore: new LocalFileTraceStore({
        storeRoot: options.projectRoot,
        indexRoot: options.projectRoot,
      }),
      logStore: new LocalFileLogStore({
        storeRoot: options.projectRoot,
        indexRoot: options.projectRoot,
      }),
      corsOrigin: options.corsOrigin,
    });
    return url;
  })();

  telemetryServerUrlCache.set(options.projectRoot, resolution);
  // Drop the cache entry as soon as the resolution settles (success or
  // failure). This way a server that crashed or was stopped will be
  // re-discovered (or freshly started) on the next call, instead of every
  // caller getting the same stale promise forever.
  resolution.finally(() => {
    if (telemetryServerUrlCache.get(options.projectRoot) === resolution) {
      telemetryServerUrlCache.delete(options.projectRoot);
    }
  });
  return resolution;
}

/**
 * Resolves the reflection secret this CLI run uses.
 *
 * An operator-set `GENKIT_REFLECTION_SECRET_TOKEN` is always used, flag or
 * not: nobody sets it by accident, and it is how a CLI shares a secret with a
 * runtime it did not spawn. Otherwise a fresh secret is minted only when
 * `auth` is on (`--experimental-auth`) and `generate` is set: commands that
 * spawn a runtime or host the v2 server generate, commands that only attach
 * to existing v1 runtimes do not (they read each runtime's secret from its
 * discovery file).
 */
export function resolveReflectionSecret(options: {
  /** `--experimental-auth`: mint a secret when none is configured. */
  auth?: boolean;
  generate: boolean;
}): string | undefined {
  const fromEnv = process.env[REFLECTION_SECRET_ENV];
  if (fromEnv) {
    return fromEnv;
  }
  return options.auth && options.generate
    ? generateReflectionSecret()
    : undefined;
}

/**
 * Starts the runtime manager and its dependencies.
 */
export async function startManager(options: {
  projectRoot: string;
  manageHealth?: boolean;
  corsOrigin?: string;
  experimentalReflectionV2?: boolean;
  reflectionV2Port?: number;
  /** `--reflection-v2-host`. */
  reflectionV2Host?: string;
  telemetryServerUrl?: string;
  /**
   * Whether to resolve/start a local telemetry server and pass it to the
   * manager. When `false`, `telemetryServerUrl` is ignored. Defaults to `true`.
   */
  telemetry?: boolean;
  /**
   * Secret to use. When omitted, falls back to `GENKIT_REFLECTION_SECRET_TOKEN`.
   * Never generated here: a manager without a spawned runtime has nobody to
   * hand a fresh secret to.
   * v1 runtimes that wrote their own secret into their discovery file are
   * reached with that one regardless.
   */
  reflectionSecret?: string;
  experimentalUseOtel?: boolean;
}): Promise<BaseRuntimeManager> {
  const telemetryServerUrl =
    options.telemetry === false
      ? undefined
      : (options.telemetryServerUrl ?? (await resolveTelemetryServer(options)));
  const manager = RuntimeManager.create({
    telemetryServerUrl,
    manageHealth: options.manageHealth,
    projectRoot: options.projectRoot,
    experimentalReflectionV2: options.experimentalReflectionV2,
    reflectionV2Port: options.reflectionV2Port,
    reflectionV2Host: options.reflectionV2Host,
    reflectionSecret:
      options.reflectionSecret ?? resolveReflectionSecret({ generate: false }),
    suppressRuntimeTelemetry: options.experimentalUseOtel,
  });
  return manager;
}

export interface DevProcessManagerOptions {
  disableRealtimeTelemetry?: boolean;
  nonInteractive?: boolean;
  healthCheck?: boolean;
  timeout?: number;
  cwd?: string;
  corsOrigin?: string;
  experimentalReflectionV2?: boolean;
  envVars?: Record<string, string>;
  reflectionV2Port?: number;
  /** `--reflection-v2-host`: interface the v2 server binds. */
  reflectionV2Host?: string;
  telemetryServerUrl?: string;
  /**
   * Whether to resolve/start a local telemetry server and pass telemetry env
   * vars to the runtime. Defaults to `true`.
   */
  telemetry?: boolean;
  /** `--experimental-auth`: generate a secret and require it from runtimes. */
  auth?: boolean;
  /** Secret already resolved by {@link getDevEnvVars}; reused as-is. */
  reflectionSecret?: string;
  /**
   * Point the app's own OpenTelemetry SDK at the dev telemetry server (via
   * standard OTLP env vars) instead of enabling Genkit's native direct export.
   * Renders only what the app's OTel instrumentation emits in the Dev UI.
   */
  experimentalUseOtel?: boolean;
}

export interface DevEnv {
  envVars: Record<string, string>;
  reflectionV2Port?: number;
  telemetryServerUrl?: string;
  /** Set with `--experimental-auth` or an operator-set token. */
  reflectionSecret?: string;
}

export async function getDevEnvVars(
  projectRoot: string,
  options?: DevProcessManagerOptions
): Promise<DevEnv> {
  const telemetryServerUrl =
    options?.telemetry === false
      ? undefined
      : (options?.telemetryServerUrl ??
        (await resolveTelemetryServer({
          projectRoot,
          corsOrigin: options?.corsOrigin,
        })));
  const disableRealtimeTelemetry = options?.disableRealtimeTelemetry ?? false;
  const experimentalReflectionV2 = options?.experimentalReflectionV2 ?? false;
  const reflectionSecret = resolveReflectionSecret({
    auth: options?.auth,
    generate: true,
  });
  const useOtel = options?.experimentalUseOtel ?? false;

  let reflectionV2Port: number | undefined;
  const envVars: Record<string, string> = {
    GENKIT_ENV: 'dev',
  };

  if (reflectionSecret) {
    envVars[REFLECTION_SECRET_ENV] = reflectionSecret;
  }

  if (telemetryServerUrl) {
    if (useOtel) {
      // Drive the app's own OTel SDK to the dev telemetry server's OTLP endpoints.
      // The protocol is set explicitly to http/protobuf (the OTLP spec default,
      // supported by Go autoexport, Python, Java, and JS NodeSDK) so a shell
      // OTEL_EXPORTER_OTLP_*_PROTOCOL=grpc or Python opentelemetry-distro's grpc
      // default cannot leak in; per-signal endpoints are used verbatim (no /v1/*
      // appended), so the full path is spelled out. Metrics are deliberately not
      // redirected: the server doesn't ingest them, so they go wherever the app's
      // own OTel config sends them.
      //
      // GENKIT_TELEMETRY_SERVER is blanked rather than omitted: the child
      // inherits process.env, so a value exported in the shell (the
      // reuse-a-server path) would otherwise re-enable native direct export.
      // All runtimes treat '' as unset. The reflection handshake withholds the
      // URL too (suppressRuntimeTelemetry), so only OTel-instrumented spans show
      // up.
      envVars.GENKIT_TELEMETRY_SERVER = '';
      // Strip trailing slashes: a user-supplied GENKIT_TELEMETRY_SERVER may end
      // with one, and naive concatenation would yield a double slash.
      const baseUrl = telemetryServerUrl.replace(/\/+$/, '');
      envVars.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = `${baseUrl}/api/otlp/v1/traces`;
      envVars.OTEL_EXPORTER_OTLP_TRACES_PROTOCOL = 'http/protobuf';
      envVars.OTEL_EXPORTER_OTLP_LOGS_ENDPOINT = `${baseUrl}/api/otlp/v1/logs`;
      envVars.OTEL_EXPORTER_OTLP_LOGS_PROTOCOL = 'http/protobuf';
    } else {
      envVars.GENKIT_TELEMETRY_SERVER = telemetryServerUrl;
      if (!disableRealtimeTelemetry) {
        envVars.GENKIT_ENABLE_REALTIME_TELEMETRY = 'true';
      }
    }
  } else {
    // Blank GENKIT_TELEMETRY_SERVER so the spawned child does not inherit a
    // shell-exported value from process.env when telemetry is disabled.
    envVars.GENKIT_TELEMETRY_SERVER = '';
  }

  if (experimentalReflectionV2) {
    // Probe and URL must both match the interface the v2 server binds;
    // `localhost` may resolve to ::1 first and miss an IPv4-only listener.
    const host = options?.reflectionV2Host ?? DEFAULT_REFLECTION_V2_HOST;
    reflectionV2Port = await getPort({ port: portNumbers(3200, 3400), host });
    envVars.GENKIT_REFLECTION_V2_SERVER = reflectionV2Url(
      host,
      reflectionV2Port
    );
  }

  return { envVars, reflectionV2Port, telemetryServerUrl, reflectionSecret };
}

export async function startDevProcessManager(
  projectRoot: string,
  command: string,
  args: string[],
  options?: DevProcessManagerOptions
): Promise<{ manager: BaseRuntimeManager; processPromise: Promise<void> }> {
  const hasPreResolvedTelemetry =
    options?.telemetry === false || Boolean(options?.telemetryServerUrl);
  const { envVars, reflectionV2Port, telemetryServerUrl } =
    options?.envVars &&
    hasPreResolvedTelemetry &&
    (!options?.experimentalReflectionV2 || options?.reflectionV2Port)
      ? {
          envVars: options.envVars,
          reflectionV2Port: options.reflectionV2Port,
          telemetryServerUrl:
            options.telemetry === false
              ? undefined
              : options.telemetryServerUrl,
        }
      : await getDevEnvVars(projectRoot, options);

  const disableRealtimeTelemetry = options?.disableRealtimeTelemetry ?? false;
  const experimentalReflectionV2 = options?.experimentalReflectionV2 ?? false;
  // Derived from the env the child actually receives, so the manager and the
  // runtime can never disagree, whichever path produced envVars.
  const reflectionSecret: string | undefined = envVars[REFLECTION_SECRET_ENV];

  const processManager = new ProcessManager(command, args, envVars);
  const manager = await RuntimeManager.create({
    telemetryServerUrl,
    manageHealth: true,
    projectRoot,
    processManager,
    disableRealtimeTelemetry,
    experimentalReflectionV2,
    reflectionV2Port,
    reflectionV2Host: options?.reflectionV2Host,
    reflectionSecret,
    suppressRuntimeTelemetry: options?.experimentalUseOtel,
  });
  const processPromise = processManager.start({ ...options });

  if (options?.healthCheck) {
    await waitForRuntime(manager, processPromise, options?.timeout);
  }

  return { manager, processPromise };
}

/**
 * Waits for a new runtime to register itself.
 * Rejects if the process exits or if the timeout is reached.
 */
export async function waitForRuntime(
  manager: BaseRuntimeManager,
  processPromise: Promise<void>,
  timeoutMs: number = 30000,
  existingRuntimeIds?: ReadonlySet<string>
): Promise<void> {
  let unsubscribe: (() => void) | undefined;
  let timeoutId: NodeJS.Timeout | undefined;

  const hasNewRuntime = () =>
    manager
      .listRuntimes()
      .some(
        (rt) =>
          !existingRuntimeIds ||
          (rt?.id !== undefined && !existingRuntimeIds.has(rt.id))
      );

  if (hasNewRuntime()) {
    return;
  }

  let processExitedPromise: Promise<never> | undefined;
  try {
    const runtimeAddedPromise = new Promise<void>((resolve) => {
      unsubscribe = manager.onRuntimeEvent((event, rt) => {
        // Listen for a new runtime (ignoring pre-restart IDs if provided).
        if (
          event === RuntimeEvent.ADD &&
          (!existingRuntimeIds ||
            (rt?.id !== undefined && !existingRuntimeIds.has(rt.id)))
        ) {
          resolve();
        }
      });
      if (hasNewRuntime()) {
        resolve();
      }
    });

    const timeoutPromise = new Promise<void>((_, reject) => {
      timeoutId = setTimeout(
        () => reject(new Error('Timeout waiting for runtime to be ready')),
        timeoutMs
      );
    });

    processExitedPromise = processPromise.then(() =>
      Promise.reject(new Error('Process exited before runtime was ready'))
    );

    await Promise.race([
      runtimeAddedPromise,
      timeoutPromise,
      processExitedPromise,
    ]);
  } finally {
    if (unsubscribe) unsubscribe();
    if (timeoutId) clearTimeout(timeoutId);
    // Suppress unhandled rejection if the process exits after waitForRuntime settles.
    void processExitedPromise?.catch(() => {});
  }
}

export interface WaitForActionKeysOptions {
  /** How often to poll the runtime for its action list. */
  pollIntervalMs?: number;
  /**
   * If the set of registered actions stops changing for this long and the
   * target action(s) still haven't appeared, stop waiting. This keeps a
   * mistyped action name from blocking for the full timeout.
   */
  stableForMs?: number;
  /** Hard upper bound as a safety net. */
  timeoutMs?: number;
  /** Whether to wait for `'all'` keys (default) or `'any'` single key to register. */
  matchMode?: 'all' | 'any';
}

/**
 * Waits until all of the given action keys are registered with the runtime.
 *
 * Ephemeral runtimes (used by the `-- <cmd>` commands) register their actions
 * asynchronously after startup. Some SDKs (notably Go) register the runtime
 * with the CLI during initialization but define their actions slightly later.
 * If we dispatch a runAction before the target action is registered, the
 * runtime returns an "action not found" error. Polling until the actions
 * appear closes that race.
 *
 * To avoid making a mistyped action name block for the full timeout, we watch
 * the number of registered actions: while it keeps changing, registration is
 * still in progress; once it settles (stops changing for `stableForMs`) without
 * the target appearing, we stop waiting and let the subsequent runAction
 * surface the real "not found" error.
 */
export async function waitForActionKeys(
  manager: BaseRuntimeManager,
  keys: string[],
  {
    pollIntervalMs = 500,
    stableForMs = 5000,
    timeoutMs = 30000,
    matchMode = 'all',
  }: WaitForActionKeysOptions = {}
): Promise<void> {
  const requiredKeys = keys.filter((k) => !!k);
  if (requiredKeys.length === 0) return;

  const deadline = Date.now() + timeoutMs;

  let hasSeenRuntime = manager.listRuntimes().length > 0;
  let lastCount = -1;
  let lastChange = Date.now();

  while (true) {
    // If the runtime process crashed or exited after registering but before
    // registering its actions, stop waiting instead of hanging. A subsequent
    // runAction will surface the real error.
    if (manager.listRuntimes().length > 0) {
      hasSeenRuntime = true;
    } else if (hasSeenRuntime) {
      logger.debug(
        'Runtime disconnected while waiting for actions. Stopping wait.'
      );
      return;
    }

    try {
      const actions = await manager.listActions();
      const registered = Object.keys(actions);
      const missing = requiredKeys.filter((k) => !registered.includes(k));
      if (
        matchMode === 'any'
          ? missing.length < requiredKeys.length
          : missing.length === 0
      ) {
        return;
      }

      if (registered.length !== lastCount) {
        // Still registering actions; reset the stability window.
        lastCount = registered.length;
        lastChange = Date.now();
      } else if (Date.now() - lastChange >= stableForMs) {
        logger.debug(
          `Action list stabilized without registering: ${missing.join(
            ', '
          )}. Stopping wait.`
        );
        return;
      }
    } catch (e) {
      // The actions endpoint may not be ready yet; keep polling.
      logger.debug(`Polling for actions failed, will retry: ${String(e)}`);
    }

    if (Date.now() >= deadline) {
      logger.debug('Timed out waiting for actions to register. Proceeding.');
      return;
    }
    await new Promise((r) => setTimeout(r, pollIntervalMs));
  }
}

/**
 * Runs the given function with a runtime manager.
 */
export interface RunWithManagerOptions {
  /** Command to start the runtime process. If provided, an ephemeral manager is used. */
  runtimeCommand?: string[];
  /**
   * Action keys to wait for before invoking the function. Only used for
   * ephemeral runtimes to avoid dispatching before the runtime has finished
   * registering the target action(s).
   */
  waitForActionKeys?: string[];
  /**
   * Candidate action keys where registering any single key satisfies the wait
   * (e.g., `/model/<name>` or `/background-model/<name>`). Only used for
   * ephemeral runtimes.
   */
  waitForAnyActionKey?: string[];
  /** `--experimental-auth`. */
  auth?: boolean;
  /**
   * Whether to start or attach a local telemetry server.
   * Defaults to `true` for ephemeral (`-- <cmd>`) runtimes and `false` for
   * attached runtimes (which already own their telemetry configuration).
   * Set to `false` for read-only commands that never read or emit telemetry,
   * or `true` for telemetry consumer commands (e.g. `trace`, `log`).
   */
  telemetry?: boolean;
}

export async function runWithManager(
  projectRoot: string,
  fn: (manager: BaseRuntimeManager) => Promise<void>,
  options?: RunWithManagerOptions
) {
  const useEphemeral = Boolean(
    options?.runtimeCommand && options.runtimeCommand.length > 0
  );
  const telemetry = options?.telemetry ?? useEphemeral;
  let manager: BaseRuntimeManager;

  try {
    if (useEphemeral) {
      const devEnv = await getDevEnvVars(projectRoot, {
        experimentalReflectionV2: true,
        auth: options?.auth,
        telemetry,
      });
      const { envVars, telemetryServerUrl, reflectionV2Port } = devEnv;

      const result = await startDevProcessManager(
        projectRoot,
        options!.runtimeCommand![0],
        options!.runtimeCommand!.slice(1),
        {
          experimentalReflectionV2: true,
          healthCheck: true,
          envVars,
          telemetry,
          telemetryServerUrl,
          reflectionV2Port,
          nonInteractive: true,
        }
      );
      manager = result.manager;
    } else {
      if (options?.auth) {
        logger.warn(
          '--experimental-auth has no effect without a command to run (`-- <cmd>`). ' +
            `To share a secret with a runtime you start yourself, set ${REFLECTION_SECRET_ENV}.`
        );
      }
      manager = await startManager({
        projectRoot,
        manageHealth: false,
        telemetry,
      });
    }
  } catch (e) {
    logger.error('Failed to start manager', e);
    process.exit(1);
  }

  try {
    if (useEphemeral) {
      if (options?.waitForActionKeys?.length) {
        await waitForActionKeys(manager, options.waitForActionKeys);
      }
      if (options?.waitForAnyActionKey?.length) {
        await waitForActionKeys(manager, options.waitForAnyActionKey, {
          matchMode: 'any',
        });
      }
    }
    await fn(manager);
  } catch (err) {
    process.exitCode = 1;
    logger.error('Command exited with an Error:');
    const error = err as GenkitToolsError;
    if (
      error &&
      typeof error === 'object' &&
      typeof error.data === 'object' &&
      error.data !== null
    ) {
      const errorStatus = error.data as Status;
      const { code, details, message } = errorStatus;
      logger.error(`\tCode: ${code}`);
      logger.error(`\tMessage: ${message}`);
      if (details?.traceId) {
        logger.error(`\tTrace ID: ${details.traceId}\n`);
      }
    } else {
      const errorMessage =
        typeof error?.data === 'string' ||
        typeof error?.data === 'number' ||
        typeof error?.data === 'boolean'
          ? String(error.data)
          : (error?.message ?? String(err));
      logger.error(`\tMessage: ${errorMessage}\n`);
    }
    logger.debug('Stack trace:');
    logger.debug(`${error?.stack ?? ''}`);
  } finally {
    if (manager) {
      await manager.stop();
    }
  }
}
