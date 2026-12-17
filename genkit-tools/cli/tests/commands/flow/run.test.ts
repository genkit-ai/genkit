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
import { flowRun } from '../../../src/commands/flow/run.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('flow run command', () => {
  it('runs a flow by name and forwards -- <command...> to runWithManager', async () => {
    const cli = setupCliCommand(flowRun);
    cli.manager.runAction.mockResolvedValue({ result: 'ok' });

    await cli.run(['myFlow', '--', 'npm', 'start']);

    expect(logger.error).not.toHaveBeenCalled();
    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      expect.objectContaining({
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/flow/myFlow'],
      })
    );
  });

  it('propagates flow execution errors so runWithManager formats GenkitToolsError', async () => {
    const cli = setupCliCommand(flowRun);
    cli.manager.runAction.mockRejectedValue(new Error('Flow failed'));

    await expect(cli.run(['myFlow'])).rejects.toThrow('Flow failed');
    expect(logger.error).not.toHaveBeenCalled();
  });

  it('writes streamed chunks and result payload via writeStdout and chrome via writeStderr', async () => {
    const cli = setupCliCommand(flowRun);
    cli.manager.runAction.mockImplementation(
      (
        _req: unknown,
        onChunk?: (chunk: unknown) => void,
        onTraceId?: (traceId: string) => void
      ) => {
        onTraceId?.('trace-123');
        onChunk?.({ step: 1 });
        return Promise.resolve({ result: 'done' });
      }
    );

    await cli.run(['myFlow', '--stream']);

    expect(cli.stdout).toEqual([
      JSON.stringify({ step: 1 }, undefined, '  '),
      'done',
    ]);
    expect(cli.stderr).toEqual([
      expect.stringContaining('Result:'),
      expect.stringContaining('Trace ID:'),
    ]);
  });

  it('outputs full flow run payload when --json is specified', async () => {
    const cli = setupCliCommand(flowRun);
    cli.manager.runAction.mockResolvedValue({
      result: { greeting: 'hi' },
      telemetry: { traceId: 'trace-full' },
    });

    await cli.run(['--json', 'myFlow', '{"name":"Ada"}']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        {
          result: { greeting: 'hi' },
          traceId: 'trace-full',
        },
        undefined,
        2
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('projects requested fields when --json --fields is specified', async () => {
    const cli = setupCliCommand(flowRun);
    cli.manager.runAction.mockResolvedValue({
      result: { greeting: 'hi' },
      telemetry: { traceId: 'trace-fallback' },
    });

    await cli.run(['--json', 'myFlow', '{"name":"Ada"}', '--fields', 'result']);

    expect(cli.stdout).toEqual([
      JSON.stringify({ result: { greeting: 'hi' } }, undefined, 2),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });
});
