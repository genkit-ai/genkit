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
import { agentView } from '../../../src/commands/agent/view.js';
import { formatActionDetail } from '../../../src/utils/action-cli.js';
import { makeAgentAction, makeLargeSchema } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('agent view command', () => {
  it('displays agent metadata and state schema without duplicating metadata.agent', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction(
        'supportAgent',
        {
          stateManagement: 'server',
          abortable: true,
          stateSchema: {
            type: 'object',
            properties: { ticketId: { type: 'string' } },
          },
        },
        { description: 'Handles support requests' }
      ),
    });

    await cli.run(['supportAgent']);

    expect(cli.stdout).toEqual([
      formatActionDetail(
        {
          key: '/agent/supportAgent',
          type: 'agent',
          name: 'supportAgent',
          description: 'Handles support requests',
        },
        [
          { label: 'State', value: 'server' },
          { label: 'Abortable', value: 'yes' },
          {
            label: 'State Schema',
            value: JSON.stringify(
              {
                type: 'object',
                properties: { ticketId: { type: 'string' } },
              },
              undefined,
              2
            ),
            multiline: true,
          },
        ]
      ),
    ]);
  });

  it('preserves non-agent metadata keys under Metadata while omitting duplicated agent block', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction(
        'supportAgent',
        { stateManagement: 'server' },
        { metadata: { custom: 'value' } }
      ),
    });

    await cli.run(['supportAgent']);

    expect(cli.stdout).toEqual([
      formatActionDetail(
        {
          key: '/agent/supportAgent',
          type: 'agent',
          name: 'supportAgent',
          metadata: { custom: 'value' },
        },
        [{ label: 'State', value: 'server' }]
      ),
    ]);
  });

  it('supports --json with --fields projection', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent', {
        stateManagement: 'server',
        abortable: false,
        stateSchema: { type: 'object' },
      }),
    });

    await cli.run([
      'supportAgent',
      '--json',
      '--fields',
      'name,stateManagement,stateSchema',
    ]);

    expect(cli.json()).toEqual({
      name: 'supportAgent',
      stateManagement: 'server',
      stateSchema: { type: 'object' },
    });
  });

  it('logs an error and sets exitCode=1 when agent is not found', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['missingAgent']);

    expect(cli.errors).toEqual(["Agent 'missingAgent' not found."]);
    expect(cli.exitCode).toBe(1);
    expect(cli.stdout).toHaveLength(0);
  });

  it('forwards -- <command...> with waitForActionKeys to runWithManager', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent'),
    });

    await cli.run(['supportAgent', '--', 'npm', 'start']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      {
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/agent/supportAgent'],
        auth: undefined,
        telemetry: false,
      }
    );
  });

  it('deduplicates metadata.agent and omits oversized schemas in default --json output', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': {
        ...makeAgentAction(
          'supportAgent',
          {
            stateManagement: 'server',
            abortable: true,
            stateSchema: { type: 'object' },
          },
          { metadata: { custom: 'value' } }
        ),
        inputSchema: makeLargeSchema(),
      },
    });

    await cli.run(['supportAgent', '--json']);

    expect(cli.json()).toEqual({
      key: '/agent/supportAgent',
      type: 'agent',
      name: 'supportAgent',
      metadata: { custom: 'value' },
      stateManagement: 'server',
      abortable: true,
      stateSchema: { type: 'object' },
      omittedFields: ['inputSchema'],
    });
  });

  it('summarizes oversized stateSchema in default plain-text output', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent', {
        stateSchema: makeLargeSchema(5000, 'history'),
      }),
    });

    await cli.run(['supportAgent']);

    expect(cli.stdoutText).toMatch(
      /<omitted: .+ — properties: history; use --full or --json --fields stateSchema>/
    );
    expect(cli.stdoutText).not.toContain('x'.repeat(50));
  });

  it('prints oversized stateSchema in full when --full is passed', async () => {
    const cli = setupCliCommand(agentView);
    cli.manager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent', {
        stateSchema: makeLargeSchema(5000, 'history'),
      }),
    });

    await cli.run(['supportAgent', '--full']);

    expect(cli.stdoutText).toContain('x'.repeat(50));
    expect(cli.stdoutText).not.toContain('<omitted:');
  });
});
