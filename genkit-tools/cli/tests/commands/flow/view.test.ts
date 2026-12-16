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
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flowView } from '../../../src/commands/flow/view.js';
import { formatActionDetail } from '../../../src/utils/action-cli.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';
import { makeAction } from '../../fixtures/actions.js';

vi.mock('@genkit-ai/tools-common/utils', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('@genkit-ai/tools-common/utils')>();
  return {
    ...actual,
    findProjectRoot: vi.fn(),
    logger: {
      debug: vi.fn(),
      info: vi.fn(),
      warn: vi.fn(),
      error: vi.fn(),
    },
  };
});
vi.mock('../../../src/utils/manager-utils.js');

describe('flow view command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'flow', 'view'];
    process.exitCode = undefined;
    flowView
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    flowView.args = [];
    flowView.setOptionValue('json', undefined);
    flowView.setOptionValue('fields', undefined);
    flowView.setOptionValue('full', undefined);
    flowView.setOptionValue('experimentalAuth', undefined);

    mockManager = { listActions: vi.fn() };
    vi.mocked(findProjectRoot).mockResolvedValue('/mock/project/root');
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action(mockManager as unknown as BaseRuntimeManager);
    });
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
  });

  afterEach(() => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('displays flow metadata and schemas by short name', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        description: 'Demo flow',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'object' },
      }),
    });

    await flowView.parseAsync(['node', 'view', 'myFlow']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      formatActionDetail({
        key: '/flow/myFlow',
        type: 'flow',
        name: 'myFlow',
        description: 'Demo flow',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'object' },
      })
    );
  });

  it('supports --json --fields and full /flow/ key input', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        inputSchema: { type: 'string' },
      }),
    });

    await flowView.parseAsync([
      'node',
      'view',
      '/flow/myFlow',
      '--json',
      '--fields',
      'name,inputSchema',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        { name: 'myFlow', inputSchema: { type: 'string' } },
        undefined,
        2
      )
    );
  });

  it('logs an error and sets exitCode=1 when flow is not found', async () => {
    mockManager.listActions.mockResolvedValue({});

    await flowView.parseAsync(['node', 'view', 'missingFlow']);

    expect(logger.error).toHaveBeenCalledWith("Flow 'missingFlow' not found.");
    expect(process.exitCode).toBe(1);
    expect(output.writeStdout).not.toHaveBeenCalled();
  });

  it('forwards -- <command...> with waitForActionKeys to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({ key: '/flow/myFlow', name: 'myFlow' }),
    });
    process.argv = [
      'node',
      'genkit',
      'flow',
      'view',
      'myFlow',
      '--',
      'npm',
      'start',
    ];
    await flowView.parseAsync(['node', 'view', 'myFlow', '--', 'npm', 'start']);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      {
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/flow/myFlow'],
        auth: undefined,
        telemetry: false,
      }
    );
  });
});
