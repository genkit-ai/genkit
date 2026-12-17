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
import { actionView } from '../../../src/commands/action/view.js';
import { makeAction, makeLargeSchema } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('action view command', () => {
  it('displays formatted metadata and schemas for a matching action', async () => {
    const cli = setupCliCommand(actionView);
    cli.manager.listActions.mockResolvedValue({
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

    await cli.run(['/tool/getWeather']);

    const rendered = cli.stdout[0] ?? '';
    expect(rendered).toContain('/tool/getWeather');
    expect(rendered).toContain('Gets weather by city');
    expect(rendered).toContain('Input Schema:');
    expect(rendered).toContain('Output Schema:');
  });

  it('normalizes keys missing a leading slash and supports --json --fields', async () => {
    const cli = setupCliCommand(actionView);
    cli.manager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'number' },
      }),
    });

    await cli.run(['flow/myFlow', '--json', '--fields', 'key,inputSchema']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        { key: '/flow/myFlow', inputSchema: { type: 'string' } },
        undefined,
        2
      ),
    ]);
  });

  it('logs an error and sets exitCode=1 when the action is not found', async () => {
    const cli = setupCliCommand(actionView);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['/flow/missing']);

    expect(logger.error).toHaveBeenCalledWith(
      "Action '/flow/missing' not found."
    );
    expect(process.exitCode).toBe(1);
    expect(cli.stdout).toHaveLength(0);
  });

  it('forwards -- <command...> and waitForActionKeys to runWithManager', async () => {
    const cli = setupCliCommand(actionView);
    cli.manager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });

    await cli.run(['/tool/getWeather', '--', 'npm', 'start']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      {
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/tool/getWeather'],
        auth: undefined,
        telemetry: false,
      }
    );
  });

  it('rejects malformed action keys before starting manager', async () => {
    const cli = setupCliCommand(actionView);
    await cli.run(['missingType']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining("Invalid action key 'missingType'")
    );
    expect(process.exitCode).toBe(1);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('omits oversized schemas by default in --json output and includes them with --full', async () => {
    const cli = setupCliCommand(actionView);
    const largeSchema = makeLargeSchema();
    cli.manager.listActions.mockResolvedValue({
      '/model/demo': makeAction({
        key: '/model/demo',
        name: 'demo',
        inputSchema: largeSchema,
      }),
    });

    await cli.run(['/model/demo', '--json']);
    expect(cli.stdout).toEqual([
      JSON.stringify(
        {
          key: '/model/demo',
          type: 'model',
          name: 'demo',
          omittedFields: ['inputSchema'],
        },
        undefined,
        2
      ),
    ]);

    await cli.run(['/model/demo', '--json', '--full']);
    expect(cli.stdout).toEqual([
      JSON.stringify(
        {
          key: '/model/demo',
          type: 'model',
          name: 'demo',
          inputSchema: largeSchema,
        },
        undefined,
        2
      ),
    ]);
  });
});
