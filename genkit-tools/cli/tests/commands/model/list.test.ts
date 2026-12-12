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
import { modelList } from '../../../src/commands/model/list.js';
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

describe('model list command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'model', 'list'];
    process.exitCode = undefined;
    modelList
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    modelList.args = [];
    modelList.setOptionValue('json', undefined);
    modelList.setOptionValue('fields', undefined);
    modelList.setOptionValue('experimentalAuth', undefined);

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

  it('lists registered models and background models with their capabilities in a table', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeAction({
        key: '/model/googleai/gemini-4-hydrogen',
        name: 'googleai/gemini-4-hydrogen',
        metadata: {
          model: {
            label: 'Gemini 4 Hydrogen',
            supports: { multiturn: true, tools: true, media: true },
          },
        },
      }),
      '/background-model/googleai/veo-2.0': makeAction({
        key: '/background-model/googleai/veo-2.0',
        name: 'googleai/veo-2.0',
        metadata: {
          model: {
            label: 'Veo 2.0',
            supports: { longRunning: true, media: true },
          },
        },
      }),
      '/flow/myFlow': makeAction({ key: '/flow/myFlow', name: 'myFlow' }),
    });

    await modelList.parseAsync(['node', 'list']);

    const tableOutput = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(tableOutput).toContain('googleai/gemini-4-hydrogen');
    expect(tableOutput).toContain('multiturn, tools, media');
    expect(tableOutput).toContain('googleai/veo-2.0');
    expect(tableOutput).toContain('longRunning, media');
    expect(tableOutput).not.toContain('LABEL');
    expect(tableOutput).not.toContain('myFlow');
    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('genkit model view <name>')
    );
  });

  it('supports --json with --fields projection', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeAction({
        key: '/model/googleai/gemini-4-hydrogen',
        name: 'googleai/gemini-4-hydrogen',
        metadata: {
          model: {
            label: 'Gemini 4 Hydrogen',
            supports: { multiturn: true },
          },
        },
      }),
    });

    await modelList.parseAsync([
      'node',
      'list',
      '--json',
      '--fields',
      'name,label,supports',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [
          {
            name: 'googleai/gemini-4-hydrogen',
            label: 'Gemini 4 Hydrogen',
            supports: { multiturn: true },
          },
        ],
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('outputs full model summaries and omits absent optional fields when --json is set', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeAction({
        key: '/model/googleai/gemini-4-hydrogen',
        name: 'googleai/gemini-4-hydrogen',
        metadata: {
          model: {
            label: 'Gemini 4 Hydrogen',
            stage: 'stable',
            supports: { multiturn: true },
            versions: ['gemini-4-hydrogen-001'],
          },
        },
      }),
      '/background-model/googleai/veo-2.0': makeAction({
        key: '/background-model/googleai/veo-2.0',
        name: 'googleai/veo-2.0',
      }),
    });

    await modelList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [
          {
            key: '/background-model/googleai/veo-2.0',
            type: 'background-model',
            name: 'googleai/veo-2.0',
          },
          {
            key: '/model/googleai/gemini-4-hydrogen',
            type: 'model',
            name: 'googleai/gemini-4-hydrogen',
            label: 'Gemini 4 Hydrogen',
            stage: 'stable',
            supports: { multiturn: true },
            versions: ['gemini-4-hydrogen-001'],
          },
        ],
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('writes an empty-state message to stderr when no models exist', async () => {
    mockManager.listActions.mockResolvedValue({});

    await modelList.parseAsync(['node', 'list']);

    expect(output.writeStderr).toHaveBeenCalledWith('No models found.');
    expect(output.writeStdout).not.toHaveBeenCalled();
  });

  it('writes an empty JSON array when --json is set and no models exist', async () => {
    mockManager.listActions.mockResolvedValue({});

    await modelList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith('[]');
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('forwards -- <command...> to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({});
    process.argv = [
      'node',
      'genkit',
      'model',
      'list',
      '--json',
      '--',
      'npm',
      'start',
    ];
    await modelList.parseAsync([
      'node',
      'list',
      '--json',
      '--',
      'npm',
      'start',
    ]);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      { runtimeCommand: ['npm', 'start'], auth: undefined }
    );
  });

  it('ignores a trailing -- with no runtime command arguments', async () => {
    mockManager.listActions.mockResolvedValue({});
    process.argv = ['node', 'genkit', 'model', 'list', '--'];
    await modelList.parseAsync(['node', 'list', '--']);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      { runtimeCommand: undefined, auth: undefined }
    );
  });
});
