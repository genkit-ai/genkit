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

import fs from 'fs/promises';
import http from 'http';
import os from 'os';
import path from 'path';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type MockInstance,
} from 'vitest';
import {
  RuntimeManager,
  type BaseRuntimeManager,
} from '../../src/manager/manager.js';
import {
  REFLECTION_SECRET_HEADER,
  isLoopbackUrl,
  secretForRuntime,
} from '../../src/manager/reflection-auth.js';
import { RuntimeEvent, type RuntimeInfo } from '../../src/manager/types.js';
import { logger } from '../../src/utils/logger.js';

vi.mock('chokidar', () => {
  const watch = vi.fn().mockReturnValue({
    on: vi.fn(),
    close: vi.fn(),
  });
  return { watch, default: { watch } };
});

describe('RuntimeManager', () => {
  it('should allow unsubscribing from runtime events', async () => {
    const manager = await RuntimeManager.create({ projectRoot: '.' });
    const listener = vi.fn();

    // Subscribe
    const unsubscribe = manager.onRuntimeEvent(listener);

    // Simulate event
    (manager as any).eventEmitter.emit(RuntimeEvent.ADD, { id: '1' });
    expect(listener).toHaveBeenCalledTimes(1);

    // Unsubscribe
    unsubscribe();

    // Simulate event again
    (manager as any).eventEmitter.emit(RuntimeEvent.ADD, { id: '2' });
    expect(listener).toHaveBeenCalledTimes(1); // Should not have increased

    await manager.stop();
  });

  describe('runtimeTelemetryServerUrl', () => {
    it('is the telemetry server URL by default', async () => {
      const manager = await RuntimeManager.create({
        projectRoot: '.',
        telemetryServerUrl: 'http://localhost:4033',
      });
      expect(manager.runtimeTelemetryServerUrl).toBe('http://localhost:4033');
      await manager.stop();
    });

    it('is withheld when suppressRuntimeTelemetry is set, but the manager keeps the URL for UI reads', async () => {
      const manager = await RuntimeManager.create({
        projectRoot: '.',
        telemetryServerUrl: 'http://localhost:4033',
        suppressRuntimeTelemetry: true,
      });
      expect(manager.runtimeTelemetryServerUrl).toBeUndefined();
      expect(manager.telemetryServerUrl).toBe('http://localhost:4033');
      await manager.stop();
    });
  });
});

describe('RuntimeManager notify handshake', () => {
  const TELEMETRY_URL = 'http://localhost:4033';
  let server: http.Server;
  let serverUrl: string;
  let notifyBodies: Record<string, unknown>[];
  let projectRoot: string;
  let manager: RuntimeManager | undefined;

  beforeEach(async () => {
    notifyBodies = [];
    // A real local runtime stub: answers the health check and records what
    // the manager posts to /api/notify.
    server = http.createServer((req, res) => {
      let body = '';
      req.on('data', (chunk: Buffer) => (body += chunk.toString()));
      req.on('end', () => {
        if (req.url === '/api/notify') {
          notifyBodies.push(JSON.parse(body) as Record<string, unknown>);
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{}');
      });
    });
    await new Promise<void>((resolve) =>
      server.listen(0, '127.0.0.1', resolve)
    );
    const address = server.address();
    if (typeof address === 'string' || address === null) {
      throw new Error('expected a TCP address');
    }
    serverUrl = `http://127.0.0.1:${address.port}`;
    projectRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'genkit-notify-'));
  });

  afterEach(async () => {
    await manager?.stop();
    manager = undefined;
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await fs.rm(projectRoot, { recursive: true, force: true });
  });

  /** Registers a runtime pointing at the stub and waits for the notify. */
  async function registerRuntime(suppressRuntimeTelemetry: boolean) {
    manager = (await RuntimeManager.create({
      projectRoot,
      manageHealth: false,
      telemetryServerUrl: TELEMETRY_URL,
      suppressRuntimeTelemetry,
    })) as RuntimeManager;
    const dir = path.join(projectRoot, '.genkit', 'runtimes');
    await fs.mkdir(dir, { recursive: true });
    const file = path.join(dir, 'notify-runtime.json');
    await fs.writeFile(
      file,
      JSON.stringify({
        id: 'rt-notify',
        pid: 1234,
        reflectionServerUrl: serverUrl,
        timestamp: new Date().toISOString(),
        genkitVersion: 'nodejs/1.0.0',
        reflectionApiSpecVersion: 1,
      })
    );
    // Same entry point the file watcher uses (see the reflection auth tests).
    await (manager as any).handleNewRuntime(file);
  }

  it('sends telemetryServerUrl to the runtime by default', async () => {
    await registerRuntime(false);
    expect(notifyBodies).toHaveLength(1);
    expect(notifyBodies[0].telemetryServerUrl).toBe(TELEMETRY_URL);
  });

  it('withholds telemetryServerUrl when suppressRuntimeTelemetry is set', async () => {
    await registerRuntime(true);
    expect(notifyBodies).toHaveLength(1);
    expect('telemetryServerUrl' in notifyBodies[0]).toBe(false);
  });
});

describe('RuntimeManager reflection API spec version', () => {
  let server: http.Server;
  let serverUrl: string;
  let projectRoot: string;
  let manager: BaseRuntimeManager | undefined;
  let exitSpy: MockInstance<typeof process.exit>;

  beforeEach(async () => {
    // Answers the health check and the notify call.
    server = http.createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{}');
    });
    await new Promise<void>((resolve) =>
      server.listen(0, '127.0.0.1', resolve)
    );
    const address = server.address();
    if (typeof address === 'string' || address === null) {
      throw new Error('expected a TCP address');
    }
    serverUrl = `http://127.0.0.1:${address.port}`;
    projectRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'genkit-spec-'));
    // Throwing keeps the test process alive; the manager catches it.
    exitSpy = vi.spyOn(process, 'exit').mockImplementation((code) => {
      throw new Error(`process.exit(${code})`);
    });
  });

  afterEach(async () => {
    exitSpy.mockRestore();
    await manager?.stop();
    manager = undefined;
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await fs.rm(projectRoot, { recursive: true, force: true });
  });

  /** Writes a runtime file, then starts a manager, which reads it on start. */
  async function startWithRuntimeFile(reflectionApiSpecVersion: unknown) {
    const dir = path.join(projectRoot, '.genkit', 'runtimes');
    await fs.mkdir(dir, { recursive: true });
    await fs.writeFile(
      path.join(dir, 'spec-runtime.json'),
      JSON.stringify({
        id: 'rt-spec',
        pid: 1234,
        reflectionServerUrl: serverUrl,
        timestamp: new Date().toISOString(),
        genkitVersion: 'dart/1.0.3',
        reflectionApiSpecVersion,
      })
    );
    manager = await RuntimeManager.create({
      projectRoot,
      manageHealth: false,
    });
    return manager;
  }

  it('registers a runtime that writes the version as a string', async () => {
    const mgr = await startWithRuntimeFile('1');
    expect(exitSpy).not.toHaveBeenCalled();
    expect(mgr.listRuntimes()).toMatchObject([{ id: 'rt-spec' }]);
  });

  it('still reports an outdated CLI for a newer version string', async () => {
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => logger);
    try {
      await startWithRuntimeFile('2');
      expect(exitSpy).toHaveBeenCalledWith(1);
    } finally {
      errorSpy.mockRestore();
    }
  });
});

describe('RuntimeManager reflection auth', () => {
  let server: http.Server;
  let serverUrl: string;
  let seenSecrets: (string | undefined)[];
  let projectRoot: string;
  let manager: RuntimeManager | undefined;

  beforeEach(async () => {
    seenSecrets = [];
    server = http.createServer((req, res) => {
      seenSecrets.push(
        req.headers[REFLECTION_SECRET_HEADER] as string | undefined
      );
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{}');
    });
    await new Promise<void>((resolve) =>
      server.listen(0, '127.0.0.1', resolve)
    );
    const address = server.address();
    if (typeof address === 'string' || address === null) {
      throw new Error('expected a TCP address');
    }
    serverUrl = `http://127.0.0.1:${address.port}`;
    projectRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'genkit-mgr-'));
  });

  afterEach(async () => {
    await manager?.stop();
    manager = undefined;
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await fs.rm(projectRoot, { recursive: true, force: true });
  });

  /** Writes a discovery file and returns once the manager has picked it up. */
  async function withRuntimeFile(
    contents: Record<string, unknown>
  ): Promise<RuntimeManager> {
    const created = (await RuntimeManager.create({
      projectRoot,
      manageHealth: false,
      reflectionSecret: 'cli-secret',
    })) as RuntimeManager;
    manager = created;
    await fs.mkdir(path.join(projectRoot, '.genkit', 'runtimes'), {
      recursive: true,
    });
    const file = path.join(
      projectRoot,
      '.genkit',
      'runtimes',
      'test-runtime.json'
    );
    await fs.writeFile(file, JSON.stringify(contents));
    await (created as any).handleNewRuntime(file);
    return created;
  }

  const runtimeFile = (extra: Record<string, unknown> = {}) => ({
    id: 'rt-1',
    pid: 1234,
    reflectionServerUrl: serverUrl,
    timestamp: new Date().toISOString(),
    genkitVersion: 'nodejs/1.0.0',
    reflectionApiSpecVersion: 1,
    ...extra,
  });

  it('sends the runtime own secret from its discovery file', async () => {
    const mgr = await withRuntimeFile(
      runtimeFile({ reflectionSecret: 'runtime-secret' })
    );
    await mgr.listActions();
    expect(seenSecrets).toContain('runtime-secret');
  });

  it('keeps the secret out of RuntimeInfo', async () => {
    const mgr = await withRuntimeFile(
      runtimeFile({ reflectionSecret: 'runtime-secret' })
    );
    const runtimes: RuntimeInfo[] = mgr.listRuntimes();
    expect(runtimes).toHaveLength(1);
    expect(JSON.stringify(runtimes)).not.toContain('runtime-secret');
    expect('reflectionSecret' in runtimes[0]).toBe(false);
  });

  it('does not keep the secret of a runtime that fails its health check', async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    const mgr = await withRuntimeFile(
      runtimeFile({ reflectionSecret: 'runtime-secret' })
    );
    expect(mgr.listRuntimes()).toEqual([]);
    expect((mgr as any).runtimeSecrets).toEqual({});
    // Restart so afterEach can close it again.
    server = http.createServer();
    await new Promise<void>((resolve) =>
      server.listen(0, '127.0.0.1', resolve)
    );
  });

  it('falls back to the configured secret when the file has none', async () => {
    const mgr = await withRuntimeFile(runtimeFile());
    await mgr.listActions();
    expect(seenSecrets).toContain('cli-secret');
  });

  it('does not log the secret from an invalid discovery file', async () => {
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => logger);
    try {
      // Missing required fields (pid, reflectionServerUrl, ...).
      await withRuntimeFile({ id: 'rt-bad', reflectionSecret: 'top-secret' });
      expect(errorSpy).toHaveBeenCalled();
      expect(JSON.stringify(errorSpy.mock.calls)).not.toContain('top-secret');
    } finally {
      errorSpy.mockRestore();
    }
  });

  it('does not log the secret from a corrupt discovery file', async () => {
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => logger);
    try {
      const created = (await RuntimeManager.create({
        projectRoot,
        manageHealth: false,
      })) as RuntimeManager;
      manager = created;
      const dir = path.join(projectRoot, '.genkit', 'runtimes');
      await fs.mkdir(dir, { recursive: true });
      const file = path.join(dir, 'corrupt.json');
      await fs.writeFile(file, '{"reflectionSecret": "top-secret", "id": ');
      await (created as any).handleNewRuntime(file);
      expect(errorSpy).toHaveBeenCalled();
      expect(JSON.stringify(errorSpy.mock.calls)).not.toContain('top-secret');
    } finally {
      errorSpy.mockRestore();
    }
  }, 15_000);

  it('explains a 401 from the runtime', async () => {
    const mgr = await withRuntimeFile(runtimeFile());
    server.removeAllListeners('request');
    server.on('request', (_req, res) => {
      res.writeHead(401);
      res.end();
    });
    await expect(mgr.listActions()).rejects.toThrow(
      /GENKIT_REFLECTION_SECRET_TOKEN/
    );
  });
});

describe('isLoopbackUrl', () => {
  it.each([
    'http://localhost:3100',
    'http://127.0.0.1:3100',
    'http://127.1.2.3:3100',
    'http://[::1]:3100',
    'ws://127.0.0.1:3200',
  ])('treats %s as loopback', (url) => {
    expect(isLoopbackUrl(url)).toBe(true);
  });

  it.each([
    'http://0.0.0.0:3100',
    'http://192.168.1.5:3100',
    'http://example.com:3100',
    'http://127.0.0.1.example.com:3100',
    'not a url',
  ])('does not treat %s as loopback', (url) => {
    expect(isLoopbackUrl(url)).toBe(false);
  });
});

describe('secretForRuntime', () => {
  it('prefers the runtime advertised secret, wherever it points', () => {
    expect(
      secretForRuntime('http://192.168.1.5:3100', 'advertised', 'configured')
    ).toBe('advertised');
  });

  it('falls back to the configured secret for loopback runtimes', () => {
    expect(
      secretForRuntime('http://127.0.0.1:3100', undefined, 'configured')
    ).toBe('configured');
  });

  it('never sends the configured secret to a non-loopback runtime', () => {
    expect(
      secretForRuntime('http://192.168.1.5:3100', undefined, 'configured')
    ).toBeUndefined();
  });
});
