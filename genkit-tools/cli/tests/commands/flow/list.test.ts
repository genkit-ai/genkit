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
import { flowList } from '../../../src/commands/flow/list.js';
import { formatTable } from '../../../src/utils/output-format.js';
import { makeAction } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('flow list command', () => {
  it('lists only flow actions in a formatted table', async () => {
    const cli = setupCliCommand(flowList);
    cli.manager.listActions.mockResolvedValue({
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

    await cli.run();

    expect(cli.stdout).toEqual([
      formatTable(
        ['NAME', 'DESCRIPTION'],
        [['summarize', 'Summarizes articles']]
      ),
    ]);
    expect(cli.stderr).toEqual([
      expect.stringContaining('genkit flow view <name>'),
    ]);
  });

  it('supports --json with --fields projection', async () => {
    const cli = setupCliCommand(flowList);
    cli.manager.listActions.mockResolvedValue({
      '/flow/summarize': makeAction({
        key: '/flow/summarize',
        name: 'summarize',
        description: 'Summarizes articles',
      }),
    });

    await cli.run(['--json', '--fields', 'name,description']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        [{ name: 'summarize', description: 'Summarizes articles' }],
        undefined,
        2
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('outputs full flow summaries without type or empty description when --json is set', async () => {
    const cli = setupCliCommand(flowList);
    cli.manager.listActions.mockResolvedValue({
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

    await cli.run(['--json']);

    expect(cli.stdout).toEqual([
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
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('writes an empty-state message to stderr when no flows exist', async () => {
    const cli = setupCliCommand(flowList);
    cli.manager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });

    await cli.run();

    expect(cli.stderr).toEqual(['No flows found.']);
    expect(cli.stdout).toHaveLength(0);
  });

  it('writes an empty JSON array when --json is set and no flows exist', async () => {
    const cli = setupCliCommand(flowList);
    cli.manager.listActions.mockResolvedValue({
      '/tool/getWeather': makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
      }),
    });

    await cli.run(['--json']);

    expect(cli.stdout).toEqual(['[]']);
    expect(cli.stderr).toHaveLength(0);
  });

  it('forwards -- <command...> to runWithManager', async () => {
    const cli = setupCliCommand(flowList);

    await cli.run(['--', 'go', 'run', '.']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      { runtimeCommand: ['go', 'run', '.'], auth: undefined, telemetry: false }
    );
  });

  it('ignores a trailing -- with no runtime command arguments', async () => {
    const cli = setupCliCommand(flowList);

    await cli.run(['--']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      { runtimeCommand: undefined, auth: undefined, telemetry: false }
    );
  });
});
