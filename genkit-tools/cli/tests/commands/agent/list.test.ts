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
import { agentList } from '../../../src/commands/agent/list.js';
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

describe('agent list command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'agent', 'list'];
    process.exitCode = undefined;
    agentList
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    agentList.args = [];
    agentList.setOptionValue('json', undefined);
    agentList.setOptionValue('fields', undefined);
    agentList.setOptionValue('experimentalAuth', undefined);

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

  it('lists only agent actions in a formatted table', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAction({
        key: '/agent/supportAgent',
        name: 'supportAgent',
        description: 'Handles support requests',
        metadata: {
          agent: { stateManagement: 'server', abortable: true },
        },
      }),
      '/flow/myFlow': makeAction({ key: '/flow/myFlow', name: 'myFlow' }),
    });

    await agentList.parseAsync(['node', 'list']);

    const tableOutput = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(tableOutput).toContain('supportAgent');
    expect(tableOutput).toContain('server');
    expect(tableOutput).toContain('yes');
    expect(tableOutput).toContain('Handles support requests');
    expect(tableOutput).not.toContain('myFlow');
    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('genkit agent view <name>')
    );
  });

  it('supports --json with --fields projection', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAction({
        key: '/agent/supportAgent',
        name: 'supportAgent',
        description: 'Handles support requests',
        metadata: {
          agent: { stateManagement: 'client', abortable: false },
        },
      }),
    });

    await agentList.parseAsync([
      'node',
      'list',
      '--json',
      '--fields',
      'name,stateManagement,abortable',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [
          {
            name: 'supportAgent',
            stateManagement: 'client',
            abortable: false,
          },
        ],
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('outputs full agent summaries and omits absent optional fields when --json is set', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAction({
        key: '/agent/supportAgent',
        name: 'supportAgent',
        description: 'Handles support requests',
        metadata: {
          agent: { stateManagement: 'server', abortable: true },
        },
      }),
      '/agent/basicAgent': makeAction({
        key: '/agent/basicAgent',
        name: 'basicAgent',
      }),
    });

    await agentList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [
          { key: '/agent/basicAgent', name: 'basicAgent' },
          {
            key: '/agent/supportAgent',
            name: 'supportAgent',
            description: 'Handles support requests',
            stateManagement: 'server',
            abortable: true,
          },
        ],
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('writes an empty-state message to stderr when no agents exist', async () => {
    mockManager.listActions.mockResolvedValue({});

    await agentList.parseAsync(['node', 'list']);

    expect(output.writeStderr).toHaveBeenCalledWith('No agents found.');
    expect(output.writeStdout).not.toHaveBeenCalled();
  });

  it('writes an empty JSON array when --json is set and no agents exist', async () => {
    mockManager.listActions.mockResolvedValue({});

    await agentList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith('[]');
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('forwards -- <command...> to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({});
    process.argv = ['node', 'genkit', 'agent', 'list', '--', 'npm', 'start'];
    await agentList.parseAsync(['node', 'list', '--', 'npm', 'start']);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      { runtimeCommand: ['npm', 'start'], auth: undefined }
    );
  });

  it('ignores a trailing -- with no runtime command arguments', async () => {
    mockManager.listActions.mockResolvedValue({});
    process.argv = ['node', 'genkit', 'agent', 'list', '--'];
    await agentList.parseAsync(['node', 'list', '--']);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      { runtimeCommand: undefined, auth: undefined }
    );
  });
});
