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
import { flowView } from '../../../src/commands/flow/view.js';
import { formatActionDetail } from '../../../src/utils/action-cli.js';
import { makeAction } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('flow view command', () => {
  it('displays flow metadata and schemas by short name', async () => {
    const cli = setupCliCommand(flowView);
    cli.manager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        description: 'Demo flow',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'object' },
      }),
    });

    await cli.run(['myFlow']);

    expect(cli.stdout).toEqual([
      formatActionDetail({
        key: '/flow/myFlow',
        type: 'flow',
        name: 'myFlow',
        description: 'Demo flow',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'object' },
      }),
    ]);
  });

  it('supports --json --fields and full /flow/ key input', async () => {
    const cli = setupCliCommand(flowView);
    cli.manager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({
        key: '/flow/myFlow',
        name: 'myFlow',
        inputSchema: { type: 'string' },
      }),
    });

    await cli.run(['/flow/myFlow', '--json', '--fields', 'name,inputSchema']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        { name: 'myFlow', inputSchema: { type: 'string' } },
        undefined,
        2
      ),
    ]);
  });

  it('logs an error and sets exitCode=1 when flow is not found', async () => {
    const cli = setupCliCommand(flowView);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['missingFlow']);

    expect(logger.error).toHaveBeenCalledWith("Flow 'missingFlow' not found.");
    expect(process.exitCode).toBe(1);
    expect(cli.stdout).toHaveLength(0);
  });

  it('forwards -- <command...> with waitForActionKeys to runWithManager', async () => {
    const cli = setupCliCommand(flowView);
    cli.manager.listActions.mockResolvedValue({
      '/flow/myFlow': makeAction({ key: '/flow/myFlow', name: 'myFlow' }),
    });

    await cli.run(['myFlow', '--', 'npm', 'start']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      {
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/flow/myFlow'],
        auth: undefined,
        telemetry: false,
      }
    );
  });
});
