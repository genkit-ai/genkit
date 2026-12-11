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
import { actionRun } from '../../../src/commands/action/run.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';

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

describe('action run command', () => {
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'action', 'run'];
    process.exitCode = undefined;
    vi.mocked(findProjectRoot).mockResolvedValue('/mock/project/root');
    actionRun
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    actionRun.args = [];
    actionRun.setOptionValue('stream', false);
    actionRun.setOptionValue('output', undefined);
    actionRun.setOptionValue('context', undefined);
    actionRun.setOptionValue('json', undefined);
    actionRun.setOptionValue('fields', undefined);
    actionRun.setOptionValue('experimentalAuth', undefined);
  });

  afterEach(() => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('executes any action key with JSON input and --json --fields output', async () => {
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
    const runAction = vi.fn().mockResolvedValue({
      result: { tempF: 68 },
      telemetry: { traceId: 'trace-tool-1' },
    });
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action({ runAction } as unknown as BaseRuntimeManager);
    });

    await actionRun.parseAsync([
      'node',
      'run',
      'tool/getWeather',
      '{"city":"Seattle"}',
      '--json',
      '--fields',
      'result,traceId',
    ]);

    expect(runAction).toHaveBeenCalledWith(
      {
        key: '/tool/getWeather',
        input: { city: 'Seattle' },
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      expect.objectContaining({
        waitForActionKeys: ['/tool/getWeather'],
      })
    );
    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        { result: { tempF: 68 }, traceId: 'trace-tool-1' },
        undefined,
        2
      )
    );
  });

  it('rejects malformed action keys before starting manager', async () => {
    await actionRun.parseAsync(['node', 'run', 'missingType']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining("Invalid action key 'missingType'")
    );
    expect(process.exitCode).toBe(1);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('rejects missing <key> before -- <command...> before key validation', async () => {
    process.argv = ['node', 'genkit', 'action', 'run', '--', 'npm', 'start'];

    await expect(
      actionRun.parseAsync(['node', 'run', '--', 'npm', 'start'])
    ).rejects.toThrow(/missing required argument 'key'/);
    expect(logger.error).not.toHaveBeenCalled();
    expect(runWithManager).not.toHaveBeenCalled();
  });
});
