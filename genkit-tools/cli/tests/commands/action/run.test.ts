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

import { logger } from '@genkit-ai/tools-common/utils';
import { describe, expect, it } from 'vitest';
import { actionRun } from '../../../src/commands/action/run.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('action run command', () => {
  it('executes any action key with JSON input and --json --fields output', async () => {
    const cli = setupCliCommand(actionRun);
    cli.manager.runAction.mockResolvedValue({
      result: { tempF: 68 },
      telemetry: { traceId: 'trace-tool-1' },
    });

    await cli.run([
      'tool/getWeather',
      '{"city":"Seattle"}',
      '--json',
      '--fields',
      'result,traceId',
    ]);

    expect(cli.manager.runAction).toHaveBeenCalledWith(
      {
        key: '/tool/getWeather',
        input: { city: 'Seattle' },
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      expect.objectContaining({
        waitForActionKeys: ['/tool/getWeather'],
      })
    );
    expect(cli.stdout).toEqual([
      JSON.stringify(
        { result: { tempF: 68 }, traceId: 'trace-tool-1' },
        undefined,
        2
      ),
    ]);
  });

  it('rejects malformed action keys before starting manager', async () => {
    const cli = setupCliCommand(actionRun);
    await cli.run(['missingType']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining("Invalid action key 'missingType'")
    );
    expect(process.exitCode).toBe(1);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('rejects missing <key> before -- <command...> before key validation', async () => {
    const cli = setupCliCommand(actionRun);
    await expect(cli.run(['--', 'npm', 'start'])).rejects.toThrow(
      /missing required argument 'key'/
    );
    expect(logger.error).not.toHaveBeenCalled();
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });
});
