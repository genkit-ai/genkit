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

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { expect, onTestFinished } from 'vitest';
import { ProcessManager } from '../../src/manager/process-manager.js';

const TEST_CHILD_SCRIPT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  'test-child.cjs'
);

export interface TestChildPayload {
  childPid: number;
  grandchildPid?: number;
}

export interface TestChildHandle {
  manager: ProcessManager;
  startPromise: Promise<void>;
  waitForReady: () => Promise<TestChildPayload>;
}

export function isProcessRunning(pid: number): boolean {
  try {
    process.kill(pid, 0);
  } catch (err) {
    return (err as NodeJS.ErrnoException).code !== 'ESRCH';
  }
  // In containers where PID 1 does not reap reparented orphans, a
  // terminated grandchild remains briefly as a zombie ('Z').
  try {
    const stat = fs.readFileSync(`/proc/${pid}/stat`, 'utf8');
    if (stat.match(/\)\s+(\S)/)?.[1] === 'Z') {
      return false;
    }
  } catch {
    // Non-Linux or already reaped.
  }
  return true;
}

/**
 * Spawns `tests/fixtures/test-child.cjs` under a {@link ProcessManager} with
 * automatic process + temp directory teardown via `onTestFinished`.
 */
export function startTestChild(flags: string[] = []): TestChildHandle {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-pm-'));
  const readyFile = path.join(tmpDir, 'ready.json');

  const manager = new ProcessManager('node', [
    TEST_CHILD_SCRIPT,
    `--ready-file=${readyFile}`,
    ...flags,
  ]);
  const startPromise = manager.start({ nonInteractive: true });

  onTestFinished(async () => {
    await manager.kill({ forceKillTimeoutMs: 50 });
    await startPromise.catch(() => {});
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  const waitForReady = async (): Promise<TestChildPayload> => {
    for (let i = 0; i < 100 && !fs.existsSync(readyFile); i++) {
      await new Promise((r) => setTimeout(r, 25));
    }
    expect(fs.existsSync(readyFile)).toBe(true);
    return JSON.parse(fs.readFileSync(readyFile, 'utf8')) as TestChildPayload;
  };

  return { manager, startPromise, waitForReady };
}
