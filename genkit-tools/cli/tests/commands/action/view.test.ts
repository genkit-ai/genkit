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
import { actionView } from '../../../src/commands/action/view.js';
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

describe('action view command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'action', 'view'];
    process.exitCode = undefined;
    actionView
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    actionView.args = [];
    actionView.setOptionValue('json', undefined);
    actionView.setOptionValue('fields', undefined);
    actionView.setOptionValue('full', undefined);
    actionView.setOptionValue('experimentalAuth', undefined);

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

  it('displays formatted metadata and schemas for a matching action', async () => {
    mockManager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
        description: 'Gets weather by city',
        inputSchema: {
          type: 'object',
          properties: { city: { type: 'string' } },
        },
        outputSchema: { type: 'string' },
      }),
    });

    await actionView.parseAsync(['node', 'view', '/tool/getWeather']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(rendered).toContain('/tool/getWeather');
    expect(rendered).toContain('Gets weather by city');
    expect(rendered).toContain('Input Schema:');
    expect(rendered).toContain('Output Schema:');
  });

  it('normalizes keys missing a leading slash and supports --json --fields', async () => {
    mockManager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'number' },
      }),
    });

    await actionView.parseAsync([
      'node',
      'view',
      'flow/myFlow',
      '--json',
      '--fields',
      'key,inputSchema',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        { key: '/flow/myFlow', inputSchema: { type: 'string' } },
        undefined,
        2
      )
    );
  });

  it('logs an error and sets exitCode=1 when the action is not found', async () => {
    mockManager.listActions.mockResolvedValue({});

    await actionView.parseAsync(['node', 'view', '/flow/missing']);

    expect(logger.error).toHaveBeenCalledWith(
      "Action '/flow/missing' not found."
    );
    expect(process.exitCode).toBe(1);
    expect(output.writeStdout).not.toHaveBeenCalled();
  });

  it('forwards -- <command...> and waitForActionKeys to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });
    process.argv = [
      'node',
      'genkit',
      'action',
      'view',
      '/tool/getWeather',
      '--',
      'npm',
      'start',
    ];
    await actionView.parseAsync([
      'node',
      'view',
      '/tool/getWeather',
      '--',
      'npm',
      'start',
    ]);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      {
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/tool/getWeather'],
        auth: undefined,
      }
    );
  });

  it('rejects missing <key> before -- <command...> without spawning runtime', async () => {
    process.argv = ['node', 'genkit', 'action', 'view', '--', './start.sh'];

    await expect(
      actionView.parseAsync(['node', 'view', '--', './start.sh'])
    ).rejects.toThrow(/missing required argument 'key'/);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('ignores a trailing -- with no runtime command arguments', async () => {
    mockManager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });
    process.argv = [
      'node',
      'genkit',
      'action',
      'view',
      '/tool/getWeather',
      '--',
    ];
    await actionView.parseAsync(['node', 'view', '/tool/getWeather', '--']);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      {
        runtimeCommand: undefined,
        waitForActionKeys: ['/tool/getWeather'],
        auth: undefined,
      }
    );
  });

  it('rejects malformed action keys before starting manager', async () => {
    await actionView.parseAsync(['node', 'view', 'missingType']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining("Invalid action key 'missingType'")
    );
    expect(process.exitCode).toBe(1);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('rejects unknown --fields before starting manager', async () => {
    await expect(
      actionView.parseAsync([
        'node',
        'view',
        '/flow/myFlow',
        '--json',
        '--fields',
        'unknownField',
      ])
    ).rejects.toThrow(/Unknown JSON field: unknownField/);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('omits oversized schemas by default in --json output', async () => {
    const largeSchema = {
      type: 'object',
      properties: {
        messages: { type: 'array', description: 'x'.repeat(5000) },
      },
    };
    mockManager.listActions.mockResolvedValue({
      '/model/demo': makeAction({
        key: '/model/demo',
        name: 'demo',
        inputSchema: largeSchema,
      }),
    });

    await actionView.parseAsync(['node', 'view', '/model/demo', '--json']);
    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        { key: '/model/demo', type: 'model', name: 'demo' },
        undefined,
        2
      )
    );
  });

  it('includes oversized schemas when --full is passed', async () => {
    const largeSchema = {
      type: 'object',
      properties: {
        messages: { type: 'array', description: 'x'.repeat(5000) },
      },
    };
    mockManager.listActions.mockResolvedValue({
      '/model/demo': makeAction({
        key: '/model/demo',
        name: 'demo',
        inputSchema: largeSchema,
      }),
    });

    await actionView.parseAsync([
      'node',
      'view',
      '/model/demo',
      '--json',
      '--full',
    ]);
    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          key: '/model/demo',
          type: 'model',
          name: 'demo',
          inputSchema: largeSchema,
        },
        undefined,
        2
      )
    );
  });

  it('includes oversized schemas when explicitly requested via --json --fields', async () => {
    const largeSchema = {
      type: 'object',
      properties: {
        messages: { type: 'array', description: 'x'.repeat(5000) },
      },
    };
    mockManager.listActions.mockResolvedValue({
      '/model/demo': makeAction({
        key: '/model/demo',
        name: 'demo',
        inputSchema: largeSchema,
      }),
    });

    await actionView.parseAsync([
      'node',
      'view',
      '/model/demo',
      '--json',
      '--fields',
      'inputSchema',
    ]);
    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify({ inputSchema: largeSchema }, undefined, 2)
    );
  });
});
