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

import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import { startServer } from '@genkit-ai/tools-common/server';
import { logger } from '@genkit-ai/tools-common/utils';
import fs from 'fs';
import os from 'os';
import path from 'path';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type Mock,
} from 'vitest';
import { start } from '../../src/commands/start.js';
import * as managerUtils from '../../src/utils/manager-utils.js';
import * as output from '../../src/utils/output.js';
import { mockProcessExit, trackSignalListeners } from '../fixtures/shutdown.js';

vi.mock('@genkit-ai/tools-common/server');
vi.mock('@genkit-ai/tools-common/utils', () => ({
  findProjectRoot: vi.fn(() => Promise.resolve('/mock/root')),
  logger: {
    debug: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
    info: vi.fn(),
  },
}));
vi.mock('get-port', () => ({
  __esModule: true,
  default: vi.fn(() => Promise.resolve(4000)),
  portNumbers: vi.fn(),
}));
vi.mock('open');

describe('start command', () => {
  let startDevProcessManagerSpy: any;
  let startManagerSpy: any;
  let startServerSpy: any;
  let mockManagerStop: Mock;
  let mockServerClose: Mock;
  let flushStdioSpy: any;
  let listeners: ReturnType<typeof trackSignalListeners>;

  beforeEach(() => {
    listeners = trackSignalListeners();

    mockManagerStop = vi.fn().mockResolvedValue(undefined);
    mockServerClose = vi.fn().mockResolvedValue(undefined);

    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
    flushStdioSpy = vi.spyOn(output, 'flushStdio').mockResolvedValue(undefined);
    vi.spyOn(managerUtils, 'getDevEnvVars').mockResolvedValue({
      envVars: {},
      telemetryServerUrl: 'http://localhost:4033',
      reflectionV2Port: 3200,
    });
    startDevProcessManagerSpy = vi
      .spyOn(managerUtils, 'startDevProcessManager')
      .mockResolvedValue({
        manager: { stop: mockManagerStop } as any,
        processPromise: Promise.resolve(),
      });
    startManagerSpy = vi
      .spyOn(managerUtils, 'startManager')
      .mockResolvedValue({ stop: mockManagerStop } as any);
    startServerSpy = vi.mocked(startServer);
    startServerSpy.mockReturnValue({
      close: mockServerClose,
      closed: Promise.resolve(),
    });

    // Reset args and options; commander keeps them across parseAsync calls.
    start.args = [];
    start.setOptionValue('flutter', false);
    start.setOptionValue('experimentalAuth', undefined);
    start.setOptionValue('experimentalReflectionV2', undefined);
    start.setOptionValue('writeEnvFile', undefined);
    start.setOptionValue('noui', false);
    start.setOptionValue('experimentalUseOtel', undefined);
  });

  afterEach(() => {
    listeners.restore();
    vi.clearAllMocks();
  });

  it('should start dev process manager when args are provided', async () => {
    await start.parseAsync(['node', 'genkit', 'run', 'app']);

    expect(startDevProcessManagerSpy).toHaveBeenCalledWith(
      '/mock/root',
      'run',
      ['app'],
      expect.objectContaining({ disableRealtimeTelemetry: undefined })
    );
    expect(startServerSpy).toHaveBeenCalled();
  });

  it('should start manager only when no args are provided', async () => {
    let resolveServerStarted: () => void;
    const serverStartedPromise = new Promise<void>((resolve) => {
      resolveServerStarted = resolve;
    });

    startServerSpy.mockImplementation(() => {
      resolveServerStarted();
      return { close: mockServerClose, closed: Promise.resolve() };
    });

    void start.parseAsync(['node', 'genkit']);

    await serverStartedPromise;

    expect(startManagerSpy).toHaveBeenCalledWith({
      projectRoot: '/mock/root',
      manageHealth: true,
      corsOrigin: undefined,
      experimentalReflectionV2: undefined,
      reflectionV2Port: 3200,
      reflectionV2Host: undefined,
      telemetryServerUrl: 'http://localhost:4033',
      reflectionSecret: undefined,
    });
    expect(startDevProcessManagerSpy).not.toHaveBeenCalled();
    expect(startServerSpy).toHaveBeenCalled();
  });

  it('should not start server if --noui is provided', async () => {
    let resolveManagerStarted: () => void;
    const managerStartedPromise = new Promise<void>((resolve) => {
      resolveManagerStarted = resolve;
    });

    startManagerSpy.mockImplementation(() => {
      resolveManagerStarted();
      return Promise.resolve({ stop: mockManagerStop } as any);
    });

    void start.parseAsync(['node', 'genkit', '--noui']);

    await managerStartedPromise;
    // Wait for the synchronous continuation after startManager resolves
    await new Promise((resolve) => setImmediate(resolve));

    expect(startServerSpy).not.toHaveBeenCalled();
  });

  it('should pass disableRealtimeTelemetry option', async () => {
    await start.parseAsync([
      'node',
      'genkit',
      'run',
      'app',
      '--disable-realtime-telemetry',
    ]);

    expect(startDevProcessManagerSpy).toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      expect.anything(),
      expect.objectContaining({ disableRealtimeTelemetry: true })
    );
  });

  describe('--experimental-auth', () => {
    it('generates a secret for a spawned runtime', async () => {
      await start.parseAsync([
        'node',
        'genkit',
        '--experimental-auth',
        'run',
        'app',
      ]);

      expect(managerUtils.getDevEnvVars).toHaveBeenCalledWith(
        '/mock/root',
        expect.objectContaining({ auth: true })
      );
      expect(logger.warn).not.toHaveBeenCalled();
    });

    it('generates a secret for --write-env-file', async () => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-start-'));
      const envFile = path.join(dir, '.env');
      try {
        startManagerSpy.mockImplementation(() =>
          Promise.resolve({
            stop: mockManagerStop,
          } as unknown as BaseRuntimeManager)
        );
        void start.parseAsync([
          'node',
          'genkit',
          '--noui',
          '--experimental-auth',
          '--write-env-file',
          envFile,
        ]);
        await waitForCall(startManagerSpy);

        expect(managerUtils.getDevEnvVars).toHaveBeenCalledWith(
          '/mock/root',
          expect.objectContaining({ auth: true })
        );
        expect(logger.warn).not.toHaveBeenCalled();
      } finally {
        fs.rmSync(dir, { recursive: true, force: true });
      }
    });

    it('does not generate a secret nobody can receive, and warns', async () => {
      void start.parseAsync([
        'node',
        'genkit',
        '--noui',
        '--experimental-auth',
      ]);
      await waitForCall(startManagerSpy);

      expect(managerUtils.getDevEnvVars).toHaveBeenCalledWith(
        '/mock/root',
        expect.objectContaining({ auth: false })
      );
      expect(startManagerSpy).toHaveBeenCalledWith(
        expect.objectContaining({ reflectionSecret: undefined })
      );
      expect(logger.warn).toHaveBeenCalledWith(
        expect.stringContaining('--experimental-auth has no effect')
      );
    });
  });

  describe('--experimental-use-otel', () => {
    const otelEnvVars = {
      GENKIT_ENV: 'dev',
      GENKIT_TELEMETRY_SERVER: '',
      OTEL_EXPORTER_OTLP_TRACES_ENDPOINT:
        'http://localhost:4033/api/otlp/v1/traces',
      OTEL_EXPORTER_OTLP_TRACES_PROTOCOL: 'http/protobuf',
      OTEL_EXPORTER_OTLP_LOGS_ENDPOINT:
        'http://localhost:4033/api/otlp/v1/logs',
      OTEL_EXPORTER_OTLP_LOGS_PROTOCOL: 'http/protobuf',
    };

    beforeEach(() => {
      vi.spyOn(managerUtils, 'getDevEnvVars').mockResolvedValue({
        envVars: otelEnvVars,
        telemetryServerUrl: 'http://localhost:4033',
        reflectionV2Port: 3200,
      });
    });

    it('gives the generic warning when it spawns the app', async () => {
      await start.parseAsync([
        'node',
        'genkit',
        '--experimental-use-otel',
        'run',
        'app',
      ]);

      expect(startDevProcessManagerSpy).toHaveBeenCalledWith(
        expect.anything(),
        expect.anything(),
        expect.anything(),
        expect.objectContaining({ experimentalUseOtel: true })
      );
      expect(logger.warn).toHaveBeenCalledWith(
        expect.stringContaining('Native Genkit Dev UI tracing is off')
      );
      expect(logger.warn).not.toHaveBeenCalledWith(
        expect.stringContaining('export OTEL_')
      );
    });

    it('prints the vars to export when nothing can hand them to the app', async () => {
      void start.parseAsync([
        'node',
        'genkit',
        '--noui',
        '--experimental-use-otel',
      ]);
      await waitForCall(startManagerSpy);

      expect(startManagerSpy).toHaveBeenCalledWith(
        expect.objectContaining({ experimentalUseOtel: true })
      );
      expect(logger.warn).toHaveBeenCalledWith(
        expect.stringContaining('cannot hand the OTLP endpoints to your app')
      );
      expect(logger.warn).toHaveBeenCalledWith(
        expect.stringContaining(
          '  export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4033/api/otlp/v1/traces\n' +
            '  export OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf\n' +
            '  export OTEL_EXPORTER_OTLP_LOGS_ENDPOINT=http://localhost:4033/api/otlp/v1/logs\n' +
            '  export OTEL_EXPORTER_OTLP_LOGS_PROTOCOL=http/protobuf'
        )
      );
      expect(logger.warn).toHaveBeenCalledWith(
        expect.stringContaining('  export GENKIT_TELEMETRY_SERVER=\n')
      );
      expect(logger.warn).not.toHaveBeenCalledWith(
        expect.stringContaining('GENKIT_ENV')
      );
    });
  });

  describe('--flutter', () => {
    it('spawns flutter run with --dart-define env vars and forces reflection v2', async () => {
      vi.spyOn(managerUtils, 'getDevEnvVars').mockResolvedValue({
        envVars: {
          GENKIT_ENV: 'dev',
          GENKIT_REFLECTION_V2_SERVER: 'ws://localhost:3200',
        },
        telemetryServerUrl: 'http://localhost:4033',
        reflectionV2Port: 3200,
      });

      await start.parseAsync([
        'node',
        'genkit',
        '--flutter',
        '--',
        '-d',
        'chrome',
      ]);

      expect(managerUtils.getDevEnvVars).toHaveBeenCalledWith(
        '/mock/root',
        expect.objectContaining({
          experimentalReflectionV2: true,
        })
      );
      expect(startDevProcessManagerSpy).toHaveBeenCalledWith(
        '/mock/root',
        'flutter',
        [
          'run',
          '--dart-define=GENKIT_ENV=dev',
          '--dart-define=GENKIT_REFLECTION_V2_SERVER=ws://localhost:3200',
          '-d',
          'chrome',
        ],
        expect.objectContaining({
          experimentalReflectionV2: true,
        })
      );
      expect(startServerSpy).toHaveBeenCalled();
    });

    it('enables auth when --flutter is combined with --experimental-auth', async () => {
      await start.parseAsync([
        'node',
        'genkit',
        '--flutter',
        '--experimental-auth',
      ]);

      expect(managerUtils.getDevEnvVars).toHaveBeenCalledWith(
        '/mock/root',
        expect.objectContaining({
          experimentalReflectionV2: true,
          auth: true,
        })
      );
      expect(logger.warn).not.toHaveBeenCalled();
    });
  });

  describe('shutdown and signal handling', () => {
    it('closes UI server, stops manager, flushes stdio, and exits on SIGTERM', async () => {
      const exit = mockProcessExit();
      try {
        startDevProcessManagerSpy.mockResolvedValue({
          manager: { stop: mockManagerStop } as any,
          processPromise: new Promise<void>(() => {}),
        });

        void start.parseAsync(['node', 'genkit', 'run', 'app']);
        await waitForCall(startServerSpy);

        listeners.emit('SIGTERM');

        expect(await exit.exitPromise).toBe(0);
        expect(mockServerClose).toHaveBeenCalledTimes(1);
        expect(mockManagerStop).toHaveBeenCalledTimes(1);
        expect(flushStdioSpy).toHaveBeenCalledTimes(1);
      } finally {
        exit.restore();
      }
    });

    it('closes UI server and stops manager when child process exits normally', async () => {
      await start.parseAsync(['node', 'genkit', 'run', 'app']);

      expect(mockServerClose).toHaveBeenCalledTimes(1);
      expect(mockManagerStop).toHaveBeenCalledTimes(1);
    });

    it('closes UI server and stops manager when child process rejects', async () => {
      startDevProcessManagerSpy.mockResolvedValue({
        manager: { stop: mockManagerStop } as any,
        processPromise: Promise.reject(
          new Error('app process exited with code 1')
        ),
      });

      await expect(
        start.parseAsync(['node', 'genkit', 'run', 'app'])
      ).rejects.toThrow('app process exited with code 1');

      expect(mockServerClose).toHaveBeenCalledTimes(1);
      expect(mockManagerStop).toHaveBeenCalledTimes(1);
    });

    it('still stops manager and preserves original error when uiServer.close() rejects', async () => {
      mockServerClose.mockRejectedValue(new Error('close failed'));
      startDevProcessManagerSpy.mockResolvedValue({
        manager: { stop: mockManagerStop } as any,
        processPromise: Promise.reject(
          new Error('app process exited with code 1')
        ),
      });

      await expect(
        start.parseAsync(['node', 'genkit', 'run', 'app'])
      ).rejects.toThrow('app process exited with code 1');

      expect(mockManagerStop).toHaveBeenCalledTimes(1);
    });
  });
});

/** Resolves once `spy` has been called (start never resolves without args). */
async function waitForCall(spy: Mock): Promise<void> {
  for (let i = 0; i < 50 && spy.mock.calls.length === 0; i++) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}
