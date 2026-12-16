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

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import { ProcessManager } from '../../src/manager/process-manager.js';
import { logger } from '../../src/utils/index.js';
import {
  isProcessRunning,
  startTestChild,
} from '../fixtures/process-manager.js';

describe('ProcessManager', () => {
  it('should start and stop a process successfully', async () => {
    const manager = new ProcessManager('node', [
      '-e',
      'console.log("test"); process.exit(0);',
    ]);
    expect(manager.status()).toEqual({ status: 'stopped' });
    await manager.start({ nonInteractive: true });
    expect(manager.status()).toEqual({ status: 'stopped' });
  });

  it('should reject on non-zero exit code', async () => {
    const manager = new ProcessManager('node', ['-e', 'process.exit(1);']);
    await expect(manager.start({ nonInteractive: true })).rejects.toThrow(
      'app process exited with code 1'
    );
    expect(manager.status()).toEqual({ status: 'stopped' });
  });

  it('should be able to kill a process', async () => {
    // A process that runs for a long time
    const manager = new ProcessManager('node', [
      '-e',
      'setTimeout(() => {}, 10000)',
    ]);
    expect(manager.status()).toEqual({ status: 'stopped' });

    const startPromise = manager.start({ nonInteractive: true });
    // Give it a moment to start
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(manager.status()).toEqual({ status: 'running' });

    await manager.kill();
    expect(manager.status()).toEqual({ status: 'stopped' });

    // The start promise should resolve when the process is killed.
    await startPromise;
  });

  it('should be able to restart a process', async () => {
    const manager = new ProcessManager('node', [
      '-e',
      'console.log("test"); process.exit(0);',
    ]);
    expect(manager.status()).toEqual({ status: 'stopped' });

    // Start, let it finish
    await manager.start({ nonInteractive: true });
    expect(manager.status()).toEqual({ status: 'stopped' });

    // Restart
    await manager.restart({ nonInteractive: true });
    expect(manager.status()).toEqual({ status: 'running' });
    await manager.waitForProcess();
  });

  it('should preserve nonInteractive and cwd options when restart() is called without arguments', async () => {
    const tmpDir = fs.realpathSync(
      fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-pm-test-'))
    );
    const capturedDebug: string[] = [];
    const origDebug = logger.debug.bind(logger);
    logger.debug = (...args: unknown[]) => {
      capturedDebug.push(args.map(String).join(' '));
    };

    try {
      const manager = new ProcessManager('node', [
        '-e',
        'console.log("> simulated npm banner from " + process.cwd()); process.exit(0);',
      ]);

      await manager.start({ nonInteractive: true, cwd: tmpDir });
      capturedDebug.length = 0;

      // Restart with no options (mirrors MCP restart_runtime and Dev UI restartAppProcess)
      await manager.restart();
      await manager.waitForProcess();

      expect(
        capturedDebug.some(
          (line) =>
            line.includes('[ProcessManager Stdout]') &&
            line.includes(`> simulated npm banner from ${tmpDir}`)
        )
      ).toBe(true);
    } finally {
      logger.debug = origDebug;
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('kill should be idempotent', async () => {
    const manager = new ProcessManager('node', ['-e', '']);
    await manager.kill();
    await manager.kill();
    expect(manager.status()).toEqual({ status: 'stopped' });
  });

  it('terminates child and grandchild processes on kill', async () => {
    const { manager, startPromise, waitForReady } = startTestChild([
      '--spawn-grandchild',
    ]);
    const pids = await waitForReady();
    onTestFinished(() => {
      for (const pid of [pids.grandchildPid, pids.childPid]) {
        if (!pid) continue;
        try {
          process.kill(pid, 'SIGKILL');
        } catch {
          // Already terminated.
        }
      }
    });

    expect(isProcessRunning(pids.childPid)).toBe(true);
    expect(isProcessRunning(pids.grandchildPid!)).toBe(true);

    await manager.kill();
    await startPromise;

    for (let i = 0; i < 40 && isProcessRunning(pids.grandchildPid!); i++) {
      await new Promise((r) => setTimeout(r, 25));
    }

    expect({
      status: manager.status().status,
      childAlive: isProcessRunning(pids.childPid),
      grandchildAlive: isProcessRunning(pids.grandchildPid!),
    }).toEqual({
      status: 'stopped',
      childAlive: false,
      grandchildAlive: false,
    });
  });

  it('deduplicates concurrent kill() calls', async () => {
    const { manager, startPromise, waitForReady } = startTestChild();
    await waitForReady();

    const first = manager.kill();
    const second = manager.kill();
    expect(second).toBe(first);

    await Promise.all([first, second, startPromise]);
    expect(manager.status()).toEqual({ status: 'stopped' });
  });

  it.skipIf(process.platform === 'win32')(
    'escalates to SIGKILL when a child ignores SIGTERM',
    async () => {
      const killSpy = vi.spyOn(process, 'kill');
      onTestFinished(() => killSpy.mockRestore());

      const { manager, startPromise, waitForReady } = startTestChild([
        '--ignore-sigterm',
      ]);
      await waitForReady();

      await manager.kill({ forceKillTimeoutMs: 100 });
      await startPromise;
      expect(manager.status()).toEqual({ status: 'stopped' });
      expect(
        killSpy.mock.calls.some(([pid, sig]) => pid < 0 && sig === 'SIGKILL')
      ).toBe(true);
    }
  );

  it.skipIf(process.platform === 'win32')(
    'falls back to terminate when process group kill fails with a non-ESRCH error',
    async () => {
      const { manager, startPromise, waitForReady } = startTestChild();
      await waitForReady();

      const origKill = process.kill.bind(process);
      const killSpy = vi
        .spyOn(process, 'kill')
        .mockImplementation((pid: number, signal?: string | number) => {
          if (pid < 0) {
            const err = new Error(
              'operation not permitted'
            ) as NodeJS.ErrnoException;
            err.code = 'EPERM';
            throw err;
          }
          return origKill(pid, signal);
        });
      onTestFinished(() => killSpy.mockRestore());

      await manager.kill();
      await startPromise;
      expect(
        killSpy.mock.calls.some(([pid, sig]) => pid < 0 && sig === 'SIGTERM')
      ).toBe(true);
      expect(manager.status()).toEqual({ status: 'stopped' });
    }
  );

  it('resolves start() when kill() stops a child that exits non-zero on SIGTERM', async () => {
    const { manager, startPromise, waitForReady } = startTestChild([
      '--exit-on-sigterm=143',
    ]);
    await waitForReady();

    await manager.kill();
    await expect(startPromise).resolves.toBeUndefined();
    expect(manager.status()).toEqual({ status: 'stopped' });
  });

  describe('non-interactive crash output capture', () => {
    it.each([
      {
        name: 'includes stderr on non-zero exit',
        script:
          'console.error("SyntaxError: unexpected token"); process.exitCode = 1;',
        expectedMessage:
          'app process exited with code 1\n\nSyntaxError: unexpected token',
      },
      {
        name: 'includes stdout when stderr is empty',
        script:
          'console.log("src/index.ts(10,5): error TS2322"); process.exitCode = 2;',
        expectedMessage:
          'app process exited with code 2\n\nsrc/index.ts(10,5): error TS2322',
      },
      {
        name: 'includes labeled stderr and stdout when both are non-empty',
        script:
          'console.error("ExperimentalWarning: foo"); console.log("TS2322: bad type"); process.exitCode = 1;',
        expectedMessage:
          'app process exited with code 1\n\nstderr:\nExperimentalWarning: foo\n\nstdout:\nTS2322: bad type',
      },
    ])('$name', async ({ script, expectedMessage }) => {
      const manager = new ProcessManager('node', ['-e', script]);
      const err = await manager.start({ nonInteractive: true }).catch((e) => e);

      expect(err).toBeInstanceOf(Error);
      expect(err.message).toBe(expectedMessage);
    });

    it('truncates oversized stderr to the trailing 8 KB tail', async () => {
      const manager = new ProcessManager('node', [
        '-e',
        [
          'for (let i = 0; i < 300; i++) {',
          '  console.error("line-" + String(i).padStart(4, "0") + "-" + "x".repeat(50));',
          '}',
          'console.error("FINAL_COMPILE_ERROR");',
          'process.exitCode = 1;',
        ].join('\n'),
      ]);

      const err = await manager.start({ nonInteractive: true }).catch((e) => e);

      expect(err).toBeInstanceOf(Error);
      expect(err.message).toContain(
        'app process exited with code 1\n\n... [output truncated]\n'
      );
      expect(err.message).toContain('FINAL_COMPILE_ERROR');
      expect(err.message).not.toContain('line-0000-');
      expect(err.message.length).toBeLessThanOrEqual(8 * 1024 + 100);
    });

    it('preserves a single oversized line followed by trailing blank lines', async () => {
      const manager = new ProcessManager('node', [
        '-e',
        'process.stderr.write("x".repeat(9000) + "TAIL_MARKER\\n\\n"); process.exitCode = 1;',
      ]);

      const err = await manager.start({ nonInteractive: true }).catch((e) => e);

      expect(err).toBeInstanceOf(Error);
      expect(err.message).toContain(
        'app process exited with code 1\n\n... [output truncated]\n'
      );
      expect(err.message).toContain('TAIL_MARKER');
    });

    it('rejects after stdio drain timeout when a descendant holds pipes open', async () => {
      const { manager, startPromise, waitForReady } = startTestChild([
        '--orphan-pipe',
      ]);
      void startPromise.catch(() => {});
      const pids = await waitForReady();
      onTestFinished(() => {
        if (!pids.grandchildPid) return;
        try {
          process.kill(pids.grandchildPid, 'SIGKILL');
        } catch {
          // Already exited.
        }
      });

      await expect(startPromise).rejects.toThrow(
        'app process exited with code 1\n\nCHILD_CRASH_WITH_ORPHAN'
      );
      expect(manager.status()).toEqual({ status: 'stopped' });
      expect(pids.grandchildPid).toBeDefined();
      expect(isProcessRunning(pids.grandchildPid!)).toBe(true);
    });
  });
});
