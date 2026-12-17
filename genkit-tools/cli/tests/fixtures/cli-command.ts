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
import {
  afterEach,
  beforeEach,
  vi,
  type Mock,
  type MockInstance,
} from 'vitest';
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
   * Partial overrides merged onto the default mock `RuntimeManager` for every
   * test in the suite. Every override function is wrapped in a fresh `vi.fn()`
   * per test to avoid cross-test leakage.
   */
  manager?: Partial<
    Record<keyof MockRuntimeManager, (...args: any[]) => unknown>
  >;
  /** Project root returned by `findProjectRoot`. Defaults to {@link MOCK_PROJECT_ROOT}. */
  projectRoot?: string;
}

/** Captured output returned by {@link CliCommandHandle.run}. */
export interface CliRunResult {
  stdout: string[];
  stderr: string[];
}

/** Handle returned by {@link setupCliCommand} for driving a Commander command in unit tests. */
export interface CliCommandHandle {
  /**
   * Parses and executes the command with the given CLI arguments (excluding
   * `'node'` and the command name). Syncs `process.argv` so `-- <command...>`
   * runtime arguments are detected properly.
   */
  run: (args?: string[]) => Promise<CliRunResult>;
  /** Lines written via `writeStdout` during the latest `run()` call. */
  readonly stdout: string[];
  /** Lines written via `writeStderr` during the latest `run()` call. */
  readonly stderr: string[];
  /** Mock `RuntimeManager` passed into `runWithManager`'s callback. */
  readonly manager: MockRuntimeManager;
  /** Spy on `runWithManager` for asserting manager options or non-invocation. */
  readonly runWithManager: MockInstance<typeof managerUtils.runWithManager>;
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
 * Sets up a Commander CLI command for isolated Vitest unit tests.
 *
 * Call at the top level of a `describe(...)` block. Automatically registers
 * `beforeEach` and `afterEach` hooks that:
 * - Configure `exitOverride()` and silence Commander's own stdout/stderr.
 * - Reset `command.args`, Commander option values, `process.argv`, and `process.exitCode`.
 * - Capture `writeStdout` / `writeStderr` and silence `logger.*`.
 * - Wire `runWithManager` to invoke its action callback with a mock `RuntimeManager`.
 * - Restore all spies and globals after each test.
 */
export function setupCliCommand(
  command: Command,
  options: SetupCliCommandOptions = {}
): CliCommandHandle {
  const projectRoot = options.projectRoot ?? MOCK_PROJECT_ROOT;
  let origArgv: string[];
  let stdoutLines: string[] = [];
  let stderrLines: string[] = [];
  let manager: MockRuntimeManager = createMockManager(options.manager);
  let runWithManagerSpy: MockInstance<typeof managerUtils.runWithManager>;

  beforeEach(() => {
    origArgv = process.argv;
    process.argv = ['node', 'genkit'];
    process.exitCode = undefined;

    stdoutLines = [];
    stderrLines = [];
    manager = createMockManager(options.manager);

    command
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    resetCommand(command);

    if (vi.isMockFunction(commonUtils.findProjectRoot)) {
      vi.mocked(commonUtils.findProjectRoot).mockResolvedValue(projectRoot);
    } else {
      vi.spyOn(commonUtils, 'findProjectRoot').mockResolvedValue(projectRoot);
    }

    runWithManagerSpy = vi
      .spyOn(managerUtils, 'runWithManager')
      .mockImplementation(async (_root, action) => {
        await action(manager as unknown as BaseRuntimeManager);
      });

    vi.spyOn(output, 'writeStdout').mockImplementation((text = '') => {
      stdoutLines.push(text);
    });
    vi.spyOn(output, 'writeStderr').mockImplementation((text = '') => {
      stderrLines.push(text);
    });
    vi.spyOn(commonUtils.logger, 'debug').mockImplementation(() => {});
    vi.spyOn(commonUtils.logger, 'info').mockImplementation(() => {});
    vi.spyOn(commonUtils.logger, 'warn').mockImplementation(() => {});
    vi.spyOn(commonUtils.logger, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  return {
    async run(args: string[] = []): Promise<CliRunResult> {
      stdoutLines.length = 0;
      stderrLines.length = 0;
      process.exitCode = undefined;
      resetCommand(command);
      process.argv = ['node', 'genkit', ...args];
      await command.parseAsync(['node', command.name() || 'cmd', ...args]);
      return { stdout: [...stdoutLines], stderr: [...stderrLines] };
    },
    get stdout() {
      return stdoutLines;
    },
    get stderr() {
      return stderrLines;
    },
    get manager() {
      return manager;
    },
    get runWithManager() {
      return runWithManagerSpy;
    },
  };
}
