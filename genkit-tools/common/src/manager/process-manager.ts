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

import type { ChildProcess } from 'child_process';
import { spawn } from 'child_process';
import terminate from 'terminate';
import { logger } from '../utils/index.js';

export type ProcessStatus = 'running' | 'stopped' | 'unconfigured';

export interface AppProcessStatus {
  status: ProcessStatus;
}

export interface ProcessManagerStartOptions {
  cwd?: string;
  nonInteractive?: boolean;
}

const FORCE_KILL_TIMEOUT_MS = 5000;

/**
 * Manages a child process.
 */
export class ProcessManager {
  private appProcess?: ChildProcess;
  private startOptions?: ProcessManagerStartOptions;
  private currentProcessPromise?: Promise<void>;
  private killPromise?: Promise<void>;

  private _status: ProcessStatus = 'stopped';
  private stopping = false;

  constructor(
    private readonly command: string,
    private readonly args: string[],
    private readonly env: NodeJS.ProcessEnv = {}
  ) {}

  /**
   * Starts the process.
   */
  start(options?: ProcessManagerStartOptions): Promise<void> {
    const resolvedOptions = options
      ? { ...this.startOptions, ...options }
      : this.startOptions;
    this.startOptions = resolvedOptions;
    logger.debug(`Starting process: ${this.command} ${this.args.join(' ')}`);
    this.currentProcessPromise = new Promise((resolve, reject) => {
      this._status = 'running';
      this.stopping = false;
      const child = spawn(this.command, this.args, {
        cwd: resolvedOptions?.cwd,
        env: {
          ...process.env,
          ...this.env,
        },
        detached: process.platform !== 'win32',
        shell: process.platform === 'win32',
        stdio: resolvedOptions?.nonInteractive ? 'pipe' : 'inherit',
      });
      this.appProcess = child;

      if (!resolvedOptions?.nonInteractive) {
        // In interactive mode, stdio: inherit handles the piping.
      } else {
        child.stderr?.on('data', (data) => {
          logger.debug(`[ProcessManager Stderr] ${data.toString()}`);
        });
        child.stdout?.on('data', (data) => {
          logger.debug(`[ProcessManager Stdout] ${data.toString()}`);
        });
      }

      child.on('error', (error): void => {
        logger.error(`Error in app process: ${error}`);
        this.cleanup(child);
        reject(error);
      });

      child.on('exit', (code, signal) => {
        const wasStopping = this.stopping || this.appProcess !== child;
        this.cleanup(child);
        // If kill() initiated shutdown or the process was killed by a signal,
        // a non-zero exit code (e.g. 143 from a SIGTERM handler) is expected.
        if (wasStopping || code === 0 || signal) {
          resolve();
        } else {
          reject(new Error(`app process exited with code ${code}`));
        }
      });
    });
    return this.currentProcessPromise;
  }

  /**
   * Kills the currently-running process and starts a new one.
   */
  async restart(options?: ProcessManagerStartOptions): Promise<void> {
    await this.kill();
    this.start(options).catch(() => {});
  }

  /**
   * Returns the promise for the currently running or most recently started process.
   */
  waitForProcess(): Promise<void> | undefined {
    return this.currentProcessPromise;
  }

  /**
   * Kills the currently-running process and its descendants.
   */
  kill(options?: { forceKillTimeoutMs?: number }): Promise<void> {
    if (this.killPromise) {
      return this.killPromise;
    }

    const child = this.appProcess;
    const pid = child?.pid;
    if (!child || !pid) {
      this._status = 'stopped';
      return Promise.resolve();
    }

    this.stopping = true;

    const termination =
      process.platform !== 'win32'
        ? this.killProcessGroup(
            pid,
            child,
            options?.forceKillTimeoutMs ?? FORCE_KILL_TIMEOUT_MS
          )
        : this.terminateProcessTree(pid);

    this.killPromise = termination.finally(() => {
      this.killPromise = undefined;
    });
    return this.killPromise;
  }

  private killProcessGroup(
    pid: number,
    child: ChildProcess,
    forceKillTimeoutMs: number
  ): Promise<void> {
    return new Promise((resolve) => {
      let settled = false;
      let forceKillTimer: NodeJS.Timeout | undefined;
      let postForceKillTimer: NodeJS.Timeout | undefined;

      const finish = () => {
        if (settled) return;
        settled = true;
        child.off('exit', finish);
        if (forceKillTimer) {
          clearTimeout(forceKillTimer);
          forceKillTimer = undefined;
        }
        if (postForceKillTimer) {
          clearTimeout(postForceKillTimer);
          postForceKillTimer = undefined;
        }
        resolve();
      };

      const childExited = child.exitCode !== null || child.signalCode !== null;
      if (!childExited) {
        child.once('exit', finish);
      }

      try {
        process.kill(-pid, 'SIGTERM');
      } catch (err) {
        const code = (err as NodeJS.ErrnoException).code;
        if (code === 'ESRCH') {
          finish();
          return;
        }
        logger.debug(
          `Process group SIGTERM failed for pid ${pid} (${(err as Error).message}); falling back to terminate.`
        );
        child.off('exit', finish);
        void this.terminateProcessTree(pid).then(finish);
        return;
      }

      if (childExited) {
        finish();
        return;
      }

      forceKillTimer = setTimeout(() => {
        try {
          process.kill(-pid, 'SIGKILL');
        } catch {
          // Process group already exited.
        }
        postForceKillTimer = setTimeout(finish, 100);
      }, forceKillTimeoutMs);
    });
  }

  private terminateProcessTree(pid: number): Promise<void> {
    return new Promise((resolve) => {
      terminate(pid, 'SIGTERM', (err) => {
        if (err) {
          // This can happen if the process is already gone, which is fine.
          logger.debug(`Error during process termination: ${err.message}`);
        }
        resolve();
      });
    });
  }

  status(): AppProcessStatus {
    return {
      status: this._status,
    };
  }

  private cleanup(target?: ChildProcess) {
    if (target && this.appProcess !== target) {
      return;
    }
    if (this.appProcess) {
      this.appProcess.stdout?.removeAllListeners();
      this.appProcess.stderr?.removeAllListeners();
    }
    this.appProcess = undefined;
    this._status = 'stopped';
    this.stopping = false;
  }
}
