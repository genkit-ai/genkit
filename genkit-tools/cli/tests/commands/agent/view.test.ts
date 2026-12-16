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
import { agentView } from '../../../src/commands/agent/view.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';
import { makeAgentAction, makeLargeSchema } from '../../fixtures/actions.js';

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

describe('agent view command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'agent', 'view'];
    process.exitCode = undefined;
    agentView
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    agentView.args = [];
    agentView.setOptionValue('json', undefined);
    agentView.setOptionValue('fields', undefined);
    agentView.setOptionValue('full', undefined);
    agentView.setOptionValue('experimentalAuth', undefined);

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

  it('displays agent metadata and state schema without duplicating metadata.agent', async () => {
    mockManager.listActions.mockResolvedValue({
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

    await agentView.parseAsync(['node', 'view', 'supportAgent']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(rendered).toContain('/agent/supportAgent');
    expect(rendered).toContain('Handles support requests');
    expect(rendered).toContain('server');
    expect(rendered).toContain('Abortable:');
    expect(rendered).toContain('yes');
    expect(rendered).toContain('State Schema:');
    expect(rendered).toContain('ticketId');
    expect(rendered).not.toContain('Metadata:');
  });

  it('preserves non-agent metadata keys under Metadata while omitting duplicated agent block', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction(
        'supportAgent',
        { stateManagement: 'server' },
        { metadata: { custom: 'value' } }
      ),
    });

    await agentView.parseAsync(['node', 'view', 'supportAgent']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(rendered).toContain('Metadata:');
    expect(rendered).toContain('"custom": "value"');
    expect(rendered).not.toContain('"agent":');
  });

  it('supports --json with --fields projection', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent', {
        stateManagement: 'server',
        abortable: false,
        stateSchema: { type: 'object' },
      }),
    });

    await agentView.parseAsync([
      'node',
      'view',
      'supportAgent',
      '--json',
      '--fields',
      'name,stateManagement,stateSchema',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          name: 'supportAgent',
          stateManagement: 'server',
          stateSchema: { type: 'object' },
        },
        undefined,
        2
      )
    );
  });

  it('logs an error and sets exitCode=1 when agent is not found', async () => {
    mockManager.listActions.mockResolvedValue({});

    await agentView.parseAsync(['node', 'view', 'missingAgent']);

    expect(logger.error).toHaveBeenCalledWith(
      "Agent 'missingAgent' not found."
    );
    expect(process.exitCode).toBe(1);
    expect(output.writeStdout).not.toHaveBeenCalled();
  });

  it('forwards -- <command...> with waitForActionKeys to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent'),
    });
    const args = ['supportAgent', '--', 'npm', 'start'];
    process.argv = ['node', 'genkit', 'agent', 'view', ...args];
    await agentView.parseAsync(['node', 'view', ...args]);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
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
    mockManager.listActions.mockResolvedValue({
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

    await agentView.parseAsync(['node', 'view', 'supportAgent', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          key: '/agent/supportAgent',
          type: 'agent',
          name: 'supportAgent',
          metadata: { custom: 'value' },
          stateManagement: 'server',
          abortable: true,
          stateSchema: { type: 'object' },
          omittedFields: ['inputSchema'],
        },
        undefined,
        2
      )
    );
  });

  it('summarizes oversized stateSchema in default plain-text output', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent', {
        stateSchema: makeLargeSchema(5000, 'history'),
      }),
    });

    await agentView.parseAsync(['node', 'view', 'supportAgent']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0];
    expect(rendered).toMatch(
      /<omitted: .+ — properties: history; use --full or --json --fields stateSchema>/
    );
    expect(rendered).not.toContain('x'.repeat(50));
  });

  it('prints oversized stateSchema in full in plain-text output when --full is passed', async () => {
    mockManager.listActions.mockResolvedValue({
      '/agent/supportAgent': makeAgentAction('supportAgent', {
        stateSchema: makeLargeSchema(5000, 'history'),
      }),
    });

    await agentView.parseAsync(['node', 'view', 'supportAgent', '--full']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0];
    expect(rendered).toContain('x'.repeat(50));
    expect(rendered).not.toContain('<omitted:');
  });
});
