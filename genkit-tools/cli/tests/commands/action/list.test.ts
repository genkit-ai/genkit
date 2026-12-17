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
import { actionList } from '../../../src/commands/action/list.js';
import { makeAction } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('action list command', () => {
  it('lists all actions in a formatted table with a view hint on stderr', async () => {
    const cli = setupCliCommand(actionList);
    cli.manager.listActions.mockResolvedValue({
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

    await cli.run();

    const tableOutput = cli.stdout[0] ?? '';
    expect(tableOutput).toContain('/flow/myFlow');
    expect(tableOutput).toContain('/tool/getWeather');
    expect(tableOutput).toContain('Fetches weather');
    expect(cli.stderr).toEqual([
      expect.stringContaining('genkit action view <key>'),
    ]);
  });

  it('filters actions by --type', async () => {
    const cli = setupCliCommand(actionList);
    cli.manager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
      }),
    });

    await cli.run(['--type', 'tool', '--json']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        [{ key: '/tool/getWeather', type: 'tool', name: 'getWeather' }],
        undefined,
        2
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('supports --json with --fields projection', async () => {
    const cli = setupCliCommand(actionList);
    cli.manager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        description: 'Runs a flow',
      }),
    });

    await cli.run(['--json', '--fields', 'key,name']);

    expect(cli.stdout).toEqual([
      JSON.stringify([{ key: '/flow/myFlow', name: 'myFlow' }], undefined, 2),
    ]);
  });

  it('writes empty JSON array when --json is set and no actions match', async () => {
    const cli = setupCliCommand(actionList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['--json']);

    expect(cli.stdout).toEqual(['[]']);
    expect(cli.stderr).toHaveLength(0);
  });

  it('writes empty-state message to stderr when no actions match', async () => {
    const cli = setupCliCommand(actionList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['--type', 'retriever']);

    expect(cli.stderr).toEqual(["No actions found for type 'retriever'."]);
    expect(cli.stdout).toHaveLength(0);
  });

  it('forwards -- <command...> and --experimental-auth to runWithManager', async () => {
    const cli = setupCliCommand(actionList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['--experimental-auth', '--', 'npm', 'start']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      { runtimeCommand: ['npm', 'start'], auth: true, telemetry: false }
    );
  });
});
