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
import { findProjectRoot } from '@genkit-ai/tools-common/utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { actionList } from '../../../src/commands/action/list.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';
import { makeAction } from '../../fixtures/actions.js';

vi.mock('@genkit-ai/tools-common/utils', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('@genkit-ai/tools-common/utils')>();
  return {
    ...actual,
    findProjectRoot: vi.fn(),
  };
});
vi.mock('../../../src/utils/manager-utils.js');

describe('action list command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };

  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    actionList
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    actionList.args = [];
    actionList.setOptionValue('type', undefined);
    actionList.setOptionValue('json', undefined);
    actionList.setOptionValue('fields', undefined);
    actionList.setOptionValue('experimentalAuth', undefined);

    mockManager = { listActions: vi.fn() };
    vi.mocked(findProjectRoot).mockResolvedValue('/mock/project/root');
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action(mockManager as unknown as BaseRuntimeManager);
    });
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('lists all actions in a formatted table with a view hint on stderr', async () => {
    mockManager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
        description: 'Fetches weather',
      }),
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
      }),
    });

    await actionList.parseAsync(['node', 'list']);

    const tableOutput = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(tableOutput).toContain('/flow/myFlow');
    expect(tableOutput).toContain('/tool/getWeather');
    expect(tableOutput).toContain('Fetches weather');
    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('genkit action view <key>')
    );
  });

  it('filters actions by --type', async () => {
    mockManager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
      }),
    });

    await actionList.parseAsync(['node', 'list', '--type', 'tool', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [{ key: '/tool/getWeather', type: 'tool', name: 'getWeather' }],
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('supports --json with --fields projection', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        description: 'Runs a flow',
      }),
    });

    await actionList.parseAsync([
      'node',
      'list',
      '--json',
      '--fields',
      'key,name',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify([{ key: '/flow/myFlow', name: 'myFlow' }], undefined, 2)
    );
  });

  it('writes empty JSON array when --json is set and no actions match', async () => {
    mockManager.listActions.mockResolvedValue({});

    await actionList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith('[]');
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('writes empty-state message to stderr when no actions match', async () => {
    mockManager.listActions.mockResolvedValue({});

    await actionList.parseAsync(['node', 'list', '--type', 'retriever']);

    expect(output.writeStderr).toHaveBeenCalledWith(
      "No actions found for type 'retriever'."
    );
    expect(output.writeStdout).not.toHaveBeenCalled();
  });

  it('forwards -- <command...> and --experimental-auth to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({});
    const origArgv = process.argv;
    process.argv = [
      'node',
      'genkit',
      'action',
      'list',
      '--experimental-auth',
      '--',
      'npm',
      'start',
    ];
    try {
      await actionList.parseAsync([
        'node',
        'list',
        '--experimental-auth',
        '--',
        'npm',
        'start',
      ]);
      expect(runWithManager).toHaveBeenCalledWith(
        '/mock/project/root',
        expect.any(Function),
        { runtimeCommand: ['npm', 'start'], auth: true }
      );
    } finally {
      process.argv = origArgv;
    }
  });

  it('ignores a trailing -- with no runtime command arguments', async () => {
    mockManager.listActions.mockResolvedValue({});
    const origArgv = process.argv;
    process.argv = ['node', 'genkit', 'action', 'list', '--'];
    try {
      await actionList.parseAsync(['node', 'list', '--']);
      expect(runWithManager).toHaveBeenCalledWith(
        '/mock/project/root',
        expect.any(Function),
        { runtimeCommand: undefined, auth: undefined }
      );
    } finally {
      process.argv = origArgv;
    }
  });

  it('rejects --fields without --json before starting manager', async () => {
    await expect(
      actionList.parseAsync(['node', 'list', '--fields', 'key'])
    ).rejects.toThrow(/cannot use `--fields` without `--json`/);
    expect(runWithManager).not.toHaveBeenCalled();
  });
});
