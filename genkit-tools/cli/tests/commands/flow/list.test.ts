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
import { flowList } from '../../../src/commands/flow/list.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import { formatTable } from '../../../src/utils/output-format.js';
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

describe('flow list command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'flow', 'list'];
    process.exitCode = undefined;
    flowList
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    flowList.args = [];
    flowList.setOptionValue('json', undefined);
    flowList.setOptionValue('fields', undefined);
    flowList.setOptionValue('experimentalAuth', undefined);

    mockManager = { listActions: vi.fn() };
    vi.mocked(findProjectRoot).mockResolvedValue('/mock/project/root');
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action(mockManager as unknown as BaseRuntimeManager);
    });
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
  });

  afterEach(() => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('lists only flow actions in a formatted table', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/summarize': makeAction({
        key: '/flow/summarize',
        name: 'summarize',
        description: 'Summarizes articles',
      }),
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });

    await flowList.parseAsync(['node', 'list']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      formatTable(
        ['NAME', 'DESCRIPTION'],
        [['summarize', 'Summarizes articles']]
      )
    );
    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('genkit flow view <name>')
    );
  });

  it('supports --json with --fields projection', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/summarize': makeAction({
        key: '/flow/summarize',
        name: 'summarize',
        description: 'Summarizes articles',
      }),
    });

    await flowList.parseAsync([
      'node',
      'list',
      '--json',
      '--fields',
      'name,description',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [{ name: 'summarize', description: 'Summarizes articles' }],
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('outputs full flow summaries without type or empty description when --json is set', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/summarize': makeAction({
        key: '/flow/summarize',
        name: 'summarize',
        description: 'Summarizes articles',
      }),
      '/flow/ping': makeAction({
        key: '/flow/ping',
        name: 'ping',
      }),
    });

    await flowList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [
          { key: '/flow/ping', name: 'ping' },
          {
            key: '/flow/summarize',
            name: 'summarize',
            description: 'Summarizes articles',
          },
        ],
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('writes an empty-state message to stderr when no flows exist', async () => {
    mockManager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });

    await flowList.parseAsync(['node', 'list']);

    expect(output.writeStderr).toHaveBeenCalledWith('No flows found.');
    expect(output.writeStdout).not.toHaveBeenCalled();
  });

  it('writes an empty JSON array when --json is set and no flows exist', async () => {
    mockManager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });

    await flowList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith('[]');
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('forwards -- <command...> to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({});
    process.argv = ['node', 'genkit', 'flow', 'list', '--', 'go', 'run', '.'];
    await flowList.parseAsync(['node', 'list', '--', 'go', 'run', '.']);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      { runtimeCommand: ['go', 'run', '.'], auth: undefined, telemetry: false }
    );
  });

  it('ignores a trailing -- with no runtime command arguments', async () => {
    mockManager.listActions.mockResolvedValue({});
    process.argv = ['node', 'genkit', 'flow', 'list', '--'];
    await flowList.parseAsync(['node', 'list', '--']);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      { runtimeCommand: undefined, auth: undefined, telemetry: false }
    );
  });
});
