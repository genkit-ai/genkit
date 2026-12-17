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

import { describe, expect, it } from 'vitest';
import { actionView } from '../../../src/commands/action/view.js';
import { formatActionDetail } from '../../../src/utils/action-cli.js';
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

    expect(cli.stdout).toEqual([
      formatActionDetail({
        key: '/tool/getWeather',
        type: 'tool',
        name: 'getWeather',
        description: 'Gets weather by city',
        inputSchema: {
          type: 'object',
          properties: { city: { type: 'string' } },
        },
        outputSchema: { type: 'string' },
      }),
    ]);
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

    expect(cli.json()).toEqual({
      key: '/flow/myFlow',
      inputSchema: { type: 'string' },
    });
  });

  it('logs an error and sets exitCode=1 when the action is not found', async () => {
    const cli = setupCliCommand(actionView);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['/flow/missing']);

    expect(cli.errors).toEqual(["Action '/flow/missing' not found."]);
    expect(cli.exitCode).toBe(1);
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

    expect(cli.errors).toEqual([
      expect.stringContaining("Invalid action key 'missingType'"),
    ]);
    expect(cli.exitCode).toBe(1);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('omits oversized schemas by default in --json output', async () => {
    const cli = setupCliCommand(actionView);
    cli.manager.listActions.mockResolvedValue({
      '/model/demo': makeAction({
        key: '/model/demo',
        name: 'demo',
        inputSchema: makeLargeSchema(),
      }),
    });

    await cli.run(['/model/demo', '--json']);

    expect(cli.json()).toEqual({
      key: '/model/demo',
      type: 'model',
      name: 'demo',
      omittedFields: ['inputSchema'],
    });
  });

  it('includes oversized schemas in --json output when --full is passed', async () => {
    const cli = setupCliCommand(actionView);
    const largeSchema = makeLargeSchema();
    cli.manager.listActions.mockResolvedValue({
      '/model/demo': makeAction({
        key: '/model/demo',
        name: 'demo',
        inputSchema: largeSchema,
      }),
    });

    await cli.run(['/model/demo', '--json', '--full']);

    expect(cli.json()).toEqual({
      key: '/model/demo',
      type: 'model',
      name: 'demo',
      inputSchema: largeSchema,
    });
  });

  it('includes oversized schemas when explicitly requested via --json --fields', async () => {
    const cli = setupCliCommand(actionView);
    const largeSchema = makeLargeSchema();
    cli.manager.listActions.mockResolvedValue({
      '/model/demo': makeAction({
        key: '/model/demo',
        name: 'demo',
        inputSchema: largeSchema,
      }),
    });

    await cli.run(['/model/demo', '--json', '--fields', 'inputSchema']);

    expect(cli.json()).toEqual({ inputSchema: largeSchema });
  });
});
