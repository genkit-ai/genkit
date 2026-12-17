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

import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import * as commonUtils from '@genkit-ai/tools-common/utils';
import type { Command } from 'commander';
import { onTestFinished, vi, type Mock, type MockInstance } from 'vitest';
import * as managerUtils from '../../src/utils/manager-utils.js';
import * as output from '../../src/utils/output.js';

/** Default project root returned by the mocked `findProjectRoot`. */
export const MOCK_PROJECT_ROOT = '/mock/project/root';

/** Mock `BaseRuntimeManager` surface exposed by {@link setupCliCommand}. */
export interface MockRuntimeManager {
  listActions: Mock;
  runAction: Mock;
  cancelAction: Mock;
  listTraces: Mock;
  getTrace: Mock;
  listLogs: Mock;
  listValues: Mock;
  listRuntimes: Mock;
  getRuntimeById: Mock;
  getMostRecentRuntime: Mock;
  getMostRecentDevUI: Mock;
  onRuntimeEvent: Mock;
  stop: Mock;
}

/** Options for {@link setupCliCommand}. */
export interface SetupCliCommandOptions {
  /**
   * Partial overrides merged onto the default mock `RuntimeManager`.
   * Every override function is wrapped in a fresh `vi.fn()` to prevent
   * cross-test leakage.
   */
  manager?: Partial<
    Record<keyof MockRuntimeManager, (...args: any[]) => unknown>
  >;
  /** Project root returned by `findProjectRoot`. Defaults to {@link MOCK_PROJECT_ROOT}. */
  projectRoot?: string;
}

/** Captured output snapshot returned by {@link CliCommandHarness.run}. */
export interface CliRunResult {
  /** Lines written via `writeStdout` during this run. */
  stdout: string[];
  /** Lines written via `writeStderr` during this run. */
  stderr: string[];
  /** Error messages logged via `logger.error` during this run. */
  errors: string[];
  /** `process.exitCode` after the command finished (`undefined` if unset). */
  exitCode: number | string | undefined;
  /** `stdout` joined with newlines. */
  stdoutText: string;
  /** Parses `stdoutText` as JSON. */
  json: <T = any>() => T;
}

/** Harness returned by {@link setupCliCommand} for driving a Commander command in a unit test. */
export interface CliCommandHarness {
  /**
   * Parses and executes the command with the given CLI arguments (excluding
   * `'node'` and the command name). Resets stdout/stderr/errors,
   * `process.exitCode`, and Commander state before each run, and syncs
   * `process.argv` so `-- <command...>` runtime arguments are detected properly.
   */
  run: (args?: string[]) => Promise<CliRunResult>;
  /** Lines written via `writeStdout` during the latest `run()` call. */
  stdout: string[];
  /** Lines written via `writeStderr` during the latest `run()` call. */
  stderr: string[];
  /** Error messages logged via `logger.error` during the latest `run()` call. */
  errors: string[];
  /** `process.exitCode` after the latest `run()` call (`undefined` if unset). */
  readonly exitCode: number | string | undefined;
  /** `stdout` joined with newlines. */
  readonly stdoutText: string;
  /** Parses `stdoutText` as JSON. */
  json: <T = any>() => T;
  /** Mock `RuntimeManager` passed into `runWithManager`'s callback. */
  manager: MockRuntimeManager;
  /** Spy on `runWithManager` for asserting manager options or non-invocation. */
  runWithManager: MockInstance<typeof managerUtils.runWithManager>;
  /** Restores `process.argv`, `process.exitCode`, and all spies. Called automatically via `onTestFinished`. */
  restore: () => void;
}

function createMockManager(
  overrides?: SetupCliCommandOptions['manager']
): MockRuntimeManager {
  const base: MockRuntimeManager = {
    listActions: vi.fn().mockResolvedValue({}),
    runAction: vi.fn(),
    cancelAction: vi.fn(),
    listTraces: vi.fn().mockResolvedValue({ traces: [] }),
    getTrace: vi.fn().mockResolvedValue(undefined),
    listLogs: vi.fn().mockResolvedValue({ logs: [] }),
    listValues: vi.fn().mockResolvedValue({}),
    listRuntimes: vi.fn().mockReturnValue([]),
    getRuntimeById: vi.fn(),
    getMostRecentRuntime: vi.fn(),
    getMostRecentDevUI: vi.fn(),
    onRuntimeEvent: vi.fn().mockReturnValue(() => {}),
    stop: vi.fn().mockResolvedValue(undefined),
  };

  if (overrides) {
    for (const [key, value] of Object.entries(overrides) as [
      keyof MockRuntimeManager,
      ((...args: unknown[]) => unknown) | undefined,
    ][]) {
      if (typeof value === 'function') {
        base[key] = vi.fn((...args: unknown[]) => value(...args));
      }
    }
  }

  return base;
}

function resetCommand(command: Command): void {
  command.args = [];
  for (const option of command.options) {
    const key = option.attributeName();
    if (option.defaultValue !== undefined) {
      command.setOptionValueWithSource(key, option.defaultValue, 'default');
    } else {
      command.setOptionValue(key, undefined);
    }
  }
}

/**
 * Sets up a Commander CLI command for an isolated Vitest unit test with
 * automatic teardown via `onTestFinished`.
 *
 * Call inside an `it(...)` block to:
 * - Configure `exitOverride()` and silence Commander's own stdout/stderr.
 * - Reset `command.args`, Commander option values, `process.argv`, and `process.exitCode`.
 * - Capture `writeStdout`, `writeStderr`, and `logger.error` (and silence other `logger.*` levels).
 * - Wire `runWithManager` to invoke its action callback with a mock `RuntimeManager`.
 * - Automatically restore all spies and globals when the test finishes.
 */
export function setupCliCommand(
  command: Command,
  options: SetupCliCommandOptions = {}
): CliCommandHarness {
  const projectRoot = options.projectRoot ?? MOCK_PROJECT_ROOT;
  const origArgv = process.argv;
  const stdout: string[] = [];
  const stderr: string[] = [];
  const errors: string[] = [];
  const manager = createMockManager(options.manager);

  process.argv = ['node', 'genkit'];
  process.exitCode = undefined;

  command
    .exitOverride()
    .configureOutput({ writeOut: () => {}, writeErr: () => {} });
  resetCommand(command);

  if (vi.isMockFunction(commonUtils.findProjectRoot)) {
    vi.mocked(commonUtils.findProjectRoot).mockResolvedValue(projectRoot);
  } else {
    vi.spyOn(commonUtils, 'findProjectRoot').mockResolvedValue(projectRoot);
  }

  const runWithManager = vi
    .spyOn(managerUtils, 'runWithManager')
    .mockImplementation(async (_root, action) => {
      await action(manager as unknown as BaseRuntimeManager);
    });

  vi.spyOn(output, 'writeStdout').mockImplementation((text = '') => {
    stdout.push(text);
  });
  vi.spyOn(output, 'writeStderr').mockImplementation((text = '') => {
    stderr.push(text);
  });
  vi.spyOn(commonUtils.logger, 'debug').mockImplementation(() => {});
  vi.spyOn(commonUtils.logger, 'info').mockImplementation(() => {});
  vi.spyOn(commonUtils.logger, 'warn').mockImplementation(() => {});
  vi.spyOn(commonUtils.logger, 'error').mockImplementation(
    (...args: unknown[]) => {
      errors.push(args.map((arg) => String(arg)).join(' '));
    }
  );

  const restore = () => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  };
  onTestFinished(restore);

  return {
    async run(args: string[] = []): Promise<CliRunResult> {
      stdout.length = 0;
      stderr.length = 0;
      errors.length = 0;
      process.exitCode = undefined;
      resetCommand(command);
      process.argv = ['node', 'genkit', ...args];
      await command.parseAsync(['node', command.name() || 'cmd', ...args]);
      const stdoutSnapshot = [...stdout];
      const stderrSnapshot = [...stderr];
      const errorsSnapshot = [...errors];
      const stdoutText = stdoutSnapshot.join('\n');
      return {
        stdout: stdoutSnapshot,
        stderr: stderrSnapshot,
        errors: errorsSnapshot,
        exitCode: process.exitCode ?? undefined,
        stdoutText,
        json: <T = any>() => JSON.parse(stdoutText) as T,
      };
    },
    stdout,
    stderr,
    errors,
    get exitCode() {
      return process.exitCode ?? undefined;
    },
    get stdoutText() {
      return stdout.join('\n');
    },
    json: <T = any>() => JSON.parse(stdout.join('\n')) as T,
    manager,
    runWithManager,
    restore,
  };
}
