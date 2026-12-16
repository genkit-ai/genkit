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
const MAX_OUTPUT_CHARS = 8 * 1024;
const STDIO_DRAIN_TIMEOUT_MS = 250;

interface OutputTail {
  text: string;
  truncated: boolean;
}

function appendOutputTail(tail: OutputTail, chunk: Buffer | string): void {
  const str = typeof chunk === 'string' ? chunk : chunk.toString('utf8');
  if (!str) return;
  tail.text += str;
  if (tail.text.length > MAX_OUTPUT_CHARS) {
    tail.text = tail.text.slice(-MAX_OUTPUT_CHARS);
    tail.truncated = true;
  }
}

function formatOutputTail(tail: OutputTail | undefined): string {
  if (!tail || !tail.text) return '';
  if (tail.truncated) {
    const firstNewline = tail.text.indexOf('\n');
    const afterNewline =
      firstNewline !== -1 ? tail.text.slice(firstNewline + 1).trim() : '';
    const trimmed = afterNewline || tail.text.trim();
    return trimmed ? `... [output truncated]\n${trimmed}` : '';
  }
  return tail.text.trim();
}

function formatExitMessage(
  exitCode: number | null,
  stderr: string,
  stdout: string
): string {
  const header = `app process exited with code ${exitCode}`;
  if (stderr && stdout) {
    return `${header}\n\nstderr:\n${stderr}\n\nstdout:\n${stdout}`;
  }
  const output = stderr || stdout;
  return output ? `${header}\n\n${output}` : header;
}

/**
 * Waits for piped stdout/stderr to finish draining after `'exit'`, bounded by
 * `timeoutMs` so a stray descendant holding a pipe open cannot hang rejection.
 */
function waitForStdioDrain(
  child: ChildProcess,
  timeoutMs: number
): Promise<void> {
  if (
    (!child.stdout || child.stdout.readableEnded) &&
    (!child.stderr || child.stderr.readableEnded)
  ) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const done = () => {
      clearTimeout(timer);
      child.off('close', done);
      resolve();
    };
    const timer = setTimeout(done, timeoutMs);
    child.once('close', done);
  });
}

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

      const isNonInteractive = Boolean(resolvedOptions?.nonInteractive);
      const stderrTail: OutputTail | undefined = isNonInteractive
        ? { text: '', truncated: false }
        : undefined;
      const stdoutTail: OutputTail | undefined = isNonInteractive
        ? { text: '', truncated: false }
        : undefined;

      if (!isNonInteractive) {
        // In interactive mode, stdio: inherit handles the piping.
      } else {
        child.stderr?.setEncoding('utf8');
        child.stdout?.setEncoding('utf8');
        child.stderr?.on('data', (data) => {
          appendOutputTail(stderrTail!, data);
          logger.debug(`[ProcessManager Stderr] ${data.toString()}`);
        });
        child.stdout?.on('data', (data) => {
          appendOutputTail(stdoutTail!, data);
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
        // If kill() initiated shutdown or the process was killed by a signal,
        // a non-zero exit code (e.g. 143 from a SIGTERM handler) is expected.
        if (wasStopping || code === 0 || signal) {
          this.cleanup(child);
          resolve();
          return;
        }

        if (!isNonInteractive) {
          this.cleanup(child);
          reject(new Error(formatExitMessage(code, '', '')));
          return;
        }

        void waitForStdioDrain(child, STDIO_DRAIN_TIMEOUT_MS).then(() => {
          this.cleanup(child);
          reject(
            new Error(
              formatExitMessage(
                code,
                formatOutputTail(stderrTail),
                formatOutputTail(stdoutTail)
              )
            )
          );
        });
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
    const proc = target ?? this.appProcess;
    if (proc) {
      proc.stdout?.removeAllListeners();
      proc.stdout?.destroy();
      proc.stderr?.removeAllListeners();
      proc.stderr?.destroy();
    }
    if (target && this.appProcess !== target) {
      return;
    }
    this.appProcess = undefined;
    this._status = 'stopped';
    this.stopping = false;
  }
}
