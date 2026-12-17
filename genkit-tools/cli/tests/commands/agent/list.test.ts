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
import { agentList } from '../../../src/commands/agent/list.js';
import { makeAction, makeAgentAction } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('agent list command', () => {
  it('lists only agent actions in a formatted table', async () => {
    const cli = setupCliCommand(agentList);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction(
        'supportAgent',
        { stateManagement: 'server', abortable: true },
        { description: 'Handles support requests' }
      ),
      '/agent/minimalAgent': makeAgentAction('minimalAgent', {}),
      '/flow/myFlow': makeAction({ key: '/flow/myFlow', name: 'myFlow' }),
    });

    await cli.run();

    const tableOutput = cli.stdout[0] ?? '';
    expect(tableOutput).toMatch(
      /supportAgent\s+server\s+yes\s+Handles support requests/
    );
    expect(tableOutput).toMatch(/minimalAgent\s+-\s+-/);
    expect(tableOutput).not.toContain('myFlow');
    expect(cli.stderr).toEqual([
      expect.stringContaining('genkit agent view <name>'),
    ]);
  });

  it('supports --json with --fields projection', async () => {
    const cli = setupCliCommand(agentList);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction(
        'supportAgent',
        { stateManagement: 'client', abortable: false },
        { description: 'Handles support requests' }
      ),
    });

    await cli.run(['--json', '--fields', 'name,stateManagement,abortable']);

    expect(cli.stdout).toEqual([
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
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('outputs full agent summaries and omits absent optional fields when --json is set', async () => {
    const cli = setupCliCommand(agentList);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction(
        'supportAgent',
        { stateManagement: 'server', abortable: true },
        { description: 'Handles support requests' }
      ),
      '/agent/basicAgent': makeAgentAction('basicAgent'),
    });

    await cli.run(['--json']);

    expect(cli.stdout).toEqual([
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
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('writes an empty-state message to stderr when no agents exist', async () => {
    const cli = setupCliCommand(agentList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run();

    expect(cli.stderr).toEqual(['No agents found.']);
    expect(cli.stdout).toHaveLength(0);
  });

  it('writes an empty JSON array when --json is set and no agents exist', async () => {
    const cli = setupCliCommand(agentList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['--json']);

    expect(cli.stdout).toEqual(['[]']);
    expect(cli.stderr).toHaveLength(0);
  });

  it('forwards -- <command...> to runWithManager', async () => {
    const cli = setupCliCommand(agentList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['--', 'npm', 'start']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      { runtimeCommand: ['npm', 'start'], auth: undefined, telemetry: false }
    );
  });
});
