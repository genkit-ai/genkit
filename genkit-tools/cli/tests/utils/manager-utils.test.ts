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

import * as telemetryServer from '@genkit-ai/telemetry-server';
import {
  GenkitToolsError,
  ProcessManager,
  REFLECTION_SECRET_ENV,
  RuntimeEvent,
  RuntimeManager,
  type BaseRuntimeManager,
} from '@genkit-ai/tools-common/manager';
import { logger } from '@genkit-ai/tools-common/utils';
import getPort, { portNumbers } from 'get-port';
import { mkdtempSync, rmSync } from 'node:fs';
import net from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type MockInstance,
} from 'vitest';
import { CliError } from '../../src/utils/errors.js';
import {
  getDevEnvVars,
  resolveReflectionSecret,
  resolveTelemetryServer,
  runWithManager,
  startDevProcessManager,
  startManager,
  waitForActionKeys,
  waitForRuntime,
} from '../../src/utils/manager-utils.js';

describe('resolveTelemetryServer', () => {
  let origTelemetryServer: string | undefined;
  let projectRoot: string;
  let startTelemetrySpy: MockInstance<
    typeof telemetryServer.startTelemetryServer
  >;

  beforeEach(() => {
    projectRoot = mkdtempSync(join(tmpdir(), 'genkit-telemetry-'));
    origTelemetryServer = process.env.GENKIT_TELEMETRY_SERVER;
    delete process.env.GENKIT_TELEMETRY_SERVER;
    startTelemetrySpy = vi
      .spyOn(telemetryServer, 'startTelemetryServer')
      .mockResolvedValue(undefined);
  });

  afterEach(() => {
    rmSync(projectRoot, { recursive: true, force: true });
    if (origTelemetryServer === undefined) {
      delete process.env.GENKIT_TELEMETRY_SERVER;
    } else {
      process.env.GENKIT_TELEMETRY_SERVER = origTelemetryServer;
    }
    vi.restoreAllMocks();
  });

  it('returns GENKIT_TELEMETRY_SERVER when set without starting a server', async () => {
    process.env.GENKIT_TELEMETRY_SERVER = 'http://custom:9999';

    await expect(resolveTelemetryServer({ projectRoot })).resolves.toBe(
      'http://custom:9999'
    );
    expect(startTelemetrySpy).not.toHaveBeenCalled();
  });

  it('skips a port already bound on 127.0.0.1 and starts the server on 127.0.0.1', async () => {
    const occupiedPort = await getPort({
      port: portNumbers(4033, 4999),
      host: '127.0.0.1',
    });
    const blocker = net.createServer();
    await new Promise<void>((resolve) =>
      blocker.listen(occupiedPort, '127.0.0.1', resolve)
    );

    try {
      const url = await resolveTelemetryServer({
        projectRoot,
        corsOrigin: 'http://localhost:4000',
      });
      const chosenPort = Number(new URL(url).port);

      expect(chosenPort).not.toBe(occupiedPort);
      expect(url).toBe(`http://127.0.0.1:${chosenPort}`);
      expect(startTelemetrySpy).toHaveBeenCalledWith(
        expect.objectContaining({
          port: chosenPort,
          host: '127.0.0.1',
          corsOrigin: 'http://localhost:4000',
        })
      );
    } finally {
      await new Promise<void>((resolve) => blocker.close(() => resolve()));
    }
  });
});

describe('getDevEnvVars', () => {
  // Setting GENKIT_TELEMETRY_SERVER makes resolveTelemetryServer return it
  // directly instead of spinning up a real telemetry server.
  const TELEMETRY_URL = 'http://localhost:4033';
  let prevTelemetry: string | undefined;
  let prevSecret: string | undefined;

  beforeEach(() => {
    prevTelemetry = process.env.GENKIT_TELEMETRY_SERVER;
    prevSecret = process.env[REFLECTION_SECRET_ENV];
    process.env.GENKIT_TELEMETRY_SERVER = TELEMETRY_URL;
    delete process.env[REFLECTION_SECRET_ENV];
  });

  afterEach(() => {
    if (prevTelemetry === undefined) {
      delete process.env.GENKIT_TELEMETRY_SERVER;
    } else {
      process.env.GENKIT_TELEMETRY_SERVER = prevTelemetry;
    }
    if (prevSecret === undefined) {
      delete process.env[REFLECTION_SECRET_ENV];
    } else {
      process.env[REFLECTION_SECRET_ENV] = prevSecret;
    }
  });

  it('uses native direct telemetry env vars by default', async () => {
    const { envVars, telemetryServerUrl } = await getDevEnvVars('/root');

    expect(telemetryServerUrl).toBe(TELEMETRY_URL);
    expect(envVars).toEqual({
      GENKIT_ENV: 'dev',
      GENKIT_TELEMETRY_SERVER: TELEMETRY_URL,
      GENKIT_ENABLE_REALTIME_TELEMETRY: 'true',
    });
    expect(envVars.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT).toBeUndefined();
  });

  it('reuses a pre-resolved telemetryServerUrl from options', async () => {
    const customUrl = 'http://localhost:4999';
    const { envVars, telemetryServerUrl } = await getDevEnvVars('/root', {
      telemetryServerUrl: customUrl,
    });

    expect(telemetryServerUrl).toBe(customUrl);
    expect(envVars.GENKIT_TELEMETRY_SERVER).toBe(customUrl);
  });

  it('uses OTLP env vars (and drops native ones) when experimentalUseOtel is set', async () => {
    const { envVars, telemetryServerUrl } = await getDevEnvVars('/root', {
      experimentalUseOtel: true,
    });

    // Manager still gets the URL for its own Dev UI reads.
    expect(telemetryServerUrl).toBe(TELEMETRY_URL);

    // Blanked (not omitted) so a shell-exported value can't leak through.
    expect(envVars.GENKIT_TELEMETRY_SERVER).toBe('');
    expect(envVars.GENKIT_ENABLE_REALTIME_TELEMETRY).toBeUndefined();

    expect(envVars.GENKIT_ENV).toBe('dev');
    expect(envVars.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT).toBe(
      `${TELEMETRY_URL}/api/otlp/v1/traces`
    );
    expect(envVars.OTEL_EXPORTER_OTLP_TRACES_PROTOCOL).toBe('http/protobuf');
    expect(envVars.OTEL_EXPORTER_OTLP_LOGS_ENDPOINT).toBe(
      `${TELEMETRY_URL}/api/otlp/v1/logs`
    );
    expect(envVars.OTEL_EXPORTER_OTLP_LOGS_PROTOCOL).toBe('http/protobuf');
  });

  it('normalizes a trailing slash on the telemetry server URL for OTLP endpoints', async () => {
    process.env.GENKIT_TELEMETRY_SERVER = `${TELEMETRY_URL}/`;

    const { envVars } = await getDevEnvVars('/root', {
      experimentalUseOtel: true,
    });

    expect(envVars.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT).toBe(
      `${TELEMETRY_URL}/api/otlp/v1/traces`
    );
    expect(envVars.OTEL_EXPORTER_OTLP_LOGS_ENDPOINT).toBe(
      `${TELEMETRY_URL}/api/otlp/v1/logs`
    );
  });

  it('hides a shell GENKIT_TELEMETRY_SERVER from the app when experimentalUseOtel is set', async () => {
    // beforeEach exports GENKIT_TELEMETRY_SERVER in this process, mirroring the
    // reuse-a-server path. The child inherits process.env, so check what it
    // actually sees rather than just the envVars map.
    const { envVars } = await getDevEnvVars('/root', {
      experimentalUseOtel: true,
    });

    const app = new ProcessManager(
      'node',
      ['-e', 'process.exit(process.env.GENKIT_TELEMETRY_SERVER ? 1 : 0)'],
      envVars
    );
    await expect(app.start({ nonInteractive: true })).resolves.toBeUndefined();
  });

  it('passes no secret by default', async () => {
    const { envVars, reflectionSecret } = await getDevEnvVars('.');
    expect(envVars[REFLECTION_SECRET_ENV]).toBeUndefined();
    expect(reflectionSecret).toBeUndefined();
    expect(envVars.GENKIT_ENV).toBe('dev');
  });

  it('passes a secret to the runtime it spawns with --experimental-auth', async () => {
    const { envVars, reflectionSecret } = await getDevEnvVars('.', {
      auth: true,
    });
    expect(envVars[REFLECTION_SECRET_ENV]).toBeTruthy();
    expect(envVars[REFLECTION_SECRET_ENV]).toBe(reflectionSecret);
  });

  it('forwards an operator-set secret without --experimental-auth', async () => {
    process.env[REFLECTION_SECRET_ENV] = 'from-env';
    const { envVars } = await getDevEnvVars('.');
    expect(envVars[REFLECTION_SECRET_ENV]).toBe('from-env');
  });

  it('points the v2 URL at loopback', async () => {
    const { envVars } = await getDevEnvVars('.', {
      experimentalReflectionV2: true,
    });
    expect(envVars.GENKIT_REFLECTION_V2_SERVER).toMatch(
      /^ws:\/\/127\.0\.0\.1:\d+$/
    );
  });

  it('advertises a wildcard --reflection-v2-host as loopback', async () => {
    const { envVars } = await getDevEnvVars('.', {
      experimentalReflectionV2: true,
      reflectionV2Host: '0.0.0.0',
    });
    expect(envVars.GENKIT_REFLECTION_V2_SERVER).toMatch(
      /^ws:\/\/127\.0\.0\.1:\d+$/
    );
  });
});

// The env vars and the manager's handshake suppression are each tested on
// their own; these pin the wiring between experimentalUseOtel and
// suppressRuntimeTelemetry so neither half can be dropped silently.
describe('experimentalUseOtel -> suppressRuntimeTelemetry', () => {
  const TELEMETRY_URL = 'http://localhost:4033';
  let createSpy: MockInstance<typeof RuntimeManager.create>;

  beforeEach(() => {
    createSpy = vi
      .spyOn(RuntimeManager, 'create')
      .mockResolvedValue({} as BaseRuntimeManager);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each([true, false])(
    'startManager passes suppressRuntimeTelemetry=%s',
    async (useOtel) => {
      await startManager({
        projectRoot: '/root',
        telemetryServerUrl: TELEMETRY_URL,
        experimentalUseOtel: useOtel,
      });

      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          telemetryServerUrl: TELEMETRY_URL,
          suppressRuntimeTelemetry: useOtel,
        })
      );
    }
  );

  it.each([true, false])(
    'startDevProcessManager passes suppressRuntimeTelemetry=%s',
    async (useOtel) => {
      // Pre-resolved envVars + telemetryServerUrl skip getDevEnvVars; the
      // spawned command exits immediately.
      const { processPromise } = await startDevProcessManager(
        '/root',
        'node',
        ['-e', ''],
        {
          envVars: { GENKIT_ENV: 'dev' },
          telemetryServerUrl: TELEMETRY_URL,
          experimentalUseOtel: useOtel,
          nonInteractive: true,
        }
      );
      await processPromise;

      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          telemetryServerUrl: TELEMETRY_URL,
          suppressRuntimeTelemetry: useOtel,
        })
      );
    }
  );
});

describe('waitForRuntime', () => {
  let mockManager: any;
  let mockProcessPromise: Promise<void>;
  let processReject: (reason?: any) => void;

  beforeEach(() => {
    mockManager = {
      listRuntimes: vi.fn(),
      onRuntimeEvent: vi.fn(),
    };
    mockProcessPromise = new Promise((_, reject) => {
      processReject = reject;
    });
  });

  it('should resolve immediately if runtime is already present', async () => {
    mockManager.listRuntimes.mockReturnValue([{}]);
    await expect(
      waitForRuntime(mockManager, mockProcessPromise)
    ).resolves.toBeUndefined();
  });

  it('should wait for runtime event and resolve', async () => {
    mockManager.listRuntimes.mockReturnValue([]);
    let eventCallback: (event: RuntimeEvent, runtime: any) => void;

    mockManager.onRuntimeEvent.mockImplementation((cb: any) => {
      eventCallback = cb;
      return vi.fn(); // unsubscribe
    });

    const waitPromise = waitForRuntime(mockManager, mockProcessPromise);

    // Simulate event
    setTimeout(() => {
      eventCallback(RuntimeEvent.ADD, { id: 'any-id' });
    }, 10);

    await expect(waitPromise).resolves.toBeUndefined();
  });

  it('should ignore existingRuntimeIds and wait for a new runtime ID', async () => {
    mockManager.listRuntimes.mockReturnValue([{ id: 'old-id' }]);
    let eventCallback: (event: RuntimeEvent, runtime: any) => void;

    mockManager.onRuntimeEvent.mockImplementation((cb: any) => {
      eventCallback = cb;
      return vi.fn();
    });

    const waitPromise = waitForRuntime(
      mockManager,
      mockProcessPromise,
      30000,
      new Set(['old-id'])
    );

    setTimeout(() => {
      eventCallback(RuntimeEvent.ADD, { id: 'new-id' });
    }, 10);

    await expect(waitPromise).resolves.toBeUndefined();
  });

  it('should reject if process exits early', async () => {
    mockManager.listRuntimes.mockReturnValue([]);
    mockManager.onRuntimeEvent.mockReturnValue(vi.fn());

    const waitPromise = waitForRuntime(mockManager, mockProcessPromise);

    // Simulate process exit
    processReject(new Error('Process exited'));

    await expect(waitPromise).rejects.toThrow('Process exited');
  });

  it('should timeout if runtime never appears', async () => {
    vi.useFakeTimers();
    mockManager.listRuntimes.mockReturnValue([]);
    mockManager.onRuntimeEvent.mockReturnValue(vi.fn());

    const waitPromise = waitForRuntime(mockManager, mockProcessPromise);

    vi.advanceTimersByTime(30000);

    await expect(waitPromise).rejects.toThrow(
      'Timeout waiting for runtime to be ready'
    );
    vi.useRealTimers();
  });
});

describe('waitForActionKeys', () => {
  let mockManager: any;

  beforeEach(() => {
    mockManager = {
      listActions: vi.fn(),
      listRuntimes: vi.fn().mockReturnValue([{}]),
    };
  });

  it('resolves immediately when no keys are required', async () => {
    await expect(waitForActionKeys(mockManager, [])).resolves.toBeUndefined();
    expect(mockManager.listActions).not.toHaveBeenCalled();
  });

  it('resolves once all required actions are registered', async () => {
    // First poll: action missing. Second poll: action present.
    mockManager.listActions
      .mockResolvedValueOnce({})
      .mockResolvedValueOnce({ '/flow/testFlow': {} });

    await expect(
      waitForActionKeys(mockManager, ['/flow/testFlow'], {
        pollIntervalMs: 1,
      })
    ).resolves.toBeUndefined();
    expect(mockManager.listActions).toHaveBeenCalledTimes(2);
  });

  it('keeps polling while listActions rejects, then resolves', async () => {
    mockManager.listActions
      .mockRejectedValueOnce(new Error('not ready'))
      .mockResolvedValueOnce({ '/flow/testFlow': {} });

    await expect(
      waitForActionKeys(mockManager, ['/flow/testFlow'], {
        pollIntervalMs: 1,
      })
    ).resolves.toBeUndefined();
    expect(mockManager.listActions).toHaveBeenCalledTimes(2);
  });

  it('stops early once the action list stabilizes without the target', async () => {
    // The action list never contains the target and stops changing, so we
    // should give up after the stability window rather than the full timeout.
    mockManager.listActions.mockResolvedValue({ '/flow/other': {} });

    const start = Date.now();
    await expect(
      waitForActionKeys(mockManager, ['/flow/missing'], {
        pollIntervalMs: 1,
        stableForMs: 20,
        timeoutMs: 30000,
      })
    ).resolves.toBeUndefined();
    // Should return around the stability window, well before the timeout.
    expect(Date.now() - start).toBeLessThan(5000);
  });

  it('keeps waiting while the action list is still growing', async () => {
    // The list keeps changing (still registering), so the stability window
    // should keep resetting until the target finally appears.
    mockManager.listActions
      .mockResolvedValueOnce({ a: {} })
      .mockResolvedValueOnce({ a: {}, b: {} })
      .mockResolvedValueOnce({ a: {}, b: {}, c: {} })
      .mockResolvedValue({ a: {}, b: {}, c: {}, '/flow/testFlow': {} });

    await expect(
      waitForActionKeys(mockManager, ['/flow/testFlow'], {
        pollIntervalMs: 1,
        stableForMs: 20,
      })
    ).resolves.toBeUndefined();
    expect(mockManager.listActions).toHaveBeenCalledTimes(4);
  });

  it('stops early (does not wait for timeout) when the runtime disconnects', async () => {
    // Runtime is present initially, then disconnects. The action is never
    // registered. With a long timeout, the function should still return
    // promptly instead of polling until the deadline.
    mockManager.listRuntimes
      .mockReturnValueOnce([{}]) // initial hasSeenRuntime check
      .mockReturnValueOnce([{}]) // first loop iteration
      .mockReturnValue([]); // subsequent iterations: disconnected
    mockManager.listActions.mockResolvedValue({});

    const start = Date.now();
    await expect(
      waitForActionKeys(mockManager, ['/flow/testFlow'], {
        pollIntervalMs: 1,
        timeoutMs: 30000,
      })
    ).resolves.toBeUndefined();
    // Should return well before the 30s deadline.
    expect(Date.now() - start).toBeLessThan(5000);
  });
});

describe('runWithManager', () => {
  let mockManager: any;
  let origTelemetryServer: string | undefined;

  beforeEach(() => {
    process.exitCode = undefined;
    origTelemetryServer = process.env.GENKIT_TELEMETRY_SERVER;
    process.env.GENKIT_TELEMETRY_SERVER = 'http://localhost:4033';
    mockManager = {
      stop: vi.fn<() => Promise<void>>().mockResolvedValue(undefined),
    };
    vi.spyOn(RuntimeManager, 'create').mockResolvedValue(mockManager);
    vi.spyOn(logger, 'error').mockImplementation(() => {});
    vi.spyOn(logger, 'debug').mockImplementation(() => {});
  });

  afterEach(() => {
    process.exitCode = undefined;
    if (origTelemetryServer === undefined) {
      delete process.env.GENKIT_TELEMETRY_SERVER;
    } else {
      process.env.GENKIT_TELEMETRY_SERVER = origTelemetryServer;
    }
    vi.restoreAllMocks();
  });

  it('stops manager and rethrows when fn throws a standard Error', async () => {
    await expect(
      runWithManager('/mock/root', async () => {
        throw new Error('Missing required argument <dataset>');
      })
    ).rejects.toThrow('Missing required argument <dataset>');

    expect(process.exitCode).toBeUndefined();
    expect(logger.error).not.toHaveBeenCalled();
    expect(mockManager.stop).toHaveBeenCalledTimes(1);
  });

  it('stops manager and rethrows when fn throws a GenkitToolsError', async () => {
    const toolsError = new GenkitToolsError('Flow failed');
    toolsError.data = {
      code: 13,
      message: 'Internal flow error',
      details: { traceId: 'trace-abc' },
    } as unknown as GenkitToolsError['data'];

    await expect(
      runWithManager('/mock/root', async () => {
        throw toolsError;
      })
    ).rejects.toBe(toolsError);

    expect(process.exitCode).toBeUndefined();
    expect(logger.error).not.toHaveBeenCalled();
    expect(mockManager.stop).toHaveBeenCalledTimes(1);
  });

  it('throws a CliError when manager startup fails instead of calling process.exit', async () => {
    const startupFailure = new Error('connection refused');
    vi.spyOn(RuntimeManager, 'create').mockRejectedValueOnce(startupFailure);
    const exitSpy = vi
      .spyOn(process, 'exit')
      .mockImplementation((() => undefined) as unknown as typeof process.exit);

    let thrown: unknown;
    try {
      await runWithManager('/mock/root', async () => {});
    } catch (err) {
      thrown = err;
    }

    expect(thrown).toBeInstanceOf(CliError);
    expect((thrown as CliError).message).toBe(
      'Failed to start manager: connection refused'
    );
    expect((thrown as CliError).cause).toBe(startupFailure);
    expect(exitSpy).not.toHaveBeenCalled();
  });

  it('warns that --experimental-auth has no effect without a runtime command', async () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    await runWithManager('/mock/root', async () => {}, { auth: true });
    expect(warnSpy).toHaveBeenCalledWith(
      expect.stringContaining('--experimental-auth has no effect')
    );
    expect(RuntimeManager.create).toHaveBeenCalledWith(
      expect.objectContaining({ reflectionSecret: undefined })
    );
  });

  it.each([
    {
      name: 'lowers info level to warn during ephemeral startup and restores it afterward',
      initialLevel: 'info' as const,
      expectedDuringStartup: 'warn' as const,
    },
    {
      name: 'preserves debug level during ephemeral startup',
      initialLevel: 'debug' as const,
      expectedDuringStartup: 'debug' as const,
    },
  ])('$name', async ({ initialLevel, expectedDuringStartup }) => {
    const origLevel = logger.level;
    logger.level = initialLevel;
    let levelDuringStartup: string | undefined;
    mockManager.listRuntimes = vi.fn().mockReturnValue([{ id: 'rt-1' }]);
    vi.spyOn(ProcessManager.prototype, 'start').mockImplementation(async () => {
      levelDuringStartup = logger.level;
    });

    try {
      await runWithManager('/mock/root', async () => {}, {
        runtimeCommand: ['node', 'app.js'],
      });

      expect(levelDuringStartup).toBe(expectedDuringStartup);
      expect(logger.level).toBe(initialLevel);
    } finally {
      logger.level = origLevel;
    }
  });
});

describe('resolveReflectionSecret', () => {
  const original = process.env[REFLECTION_SECRET_ENV];

  afterEach(() => {
    if (original === undefined) {
      delete process.env[REFLECTION_SECRET_ENV];
    } else {
      process.env[REFLECTION_SECRET_ENV] = original;
    }
  });

  it('does not generate a secret by default', () => {
    delete process.env[REFLECTION_SECRET_ENV];
    expect(resolveReflectionSecret({ generate: true })).toBeUndefined();
  });

  it('uses an operator-set secret even without --experimental-auth', () => {
    process.env[REFLECTION_SECRET_ENV] = 'from-env';
    expect(resolveReflectionSecret({ generate: true })).toBe('from-env');
    expect(resolveReflectionSecret({ generate: false })).toBe('from-env');
  });

  it('prefers an operator-set secret over generating one', () => {
    process.env[REFLECTION_SECRET_ENV] = 'from-env';
    expect(resolveReflectionSecret({ auth: true, generate: true })).toBe(
      'from-env'
    );
  });

  it('generates a fresh secret with --experimental-auth', () => {
    delete process.env[REFLECTION_SECRET_ENV];
    const first = resolveReflectionSecret({ auth: true, generate: true });
    const second = resolveReflectionSecret({ auth: true, generate: true });
    expect(first).toBeDefined();
    expect(first).not.toBe(second);
  });

  it('does not generate for commands that only attach to runtimes', () => {
    delete process.env[REFLECTION_SECRET_ENV];
    expect(
      resolveReflectionSecret({ auth: true, generate: false })
    ).toBeUndefined();
  });
});
