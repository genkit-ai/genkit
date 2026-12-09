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

import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type Mock,
} from 'vitest';
import { flowBatchRun } from '../../src/commands/flow-batch-run.js';
import { flowRun } from '../../src/commands/flow-run.js';
import { runWithManager } from '../../src/utils/manager-utils.js';
import * as output from '../../src/utils/output.js';

vi.mock('@genkit-ai/tools-common/utils');
vi.mock('../../src/utils/manager-utils.js');

describe('flow:run and flow:batchRun validation', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    (findProjectRoot as Mock<any>).mockResolvedValue('/mock/project/root');
    vi.spyOn(logger, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    process.exitCode = undefined;
    flowRun.setOptionValue('stream', false);
    vi.restoreAllMocks();
  });

  it('rejects invalid --context JSON in flow:run before starting manager', async () => {
    const cmd = flowRun
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    await expect(
      cmd.parseAsync(['node', 'flow:run', 'myFlow', '-c', '{not-json}'])
    ).rejects.toThrow(
      /option '-c, --context <JSON>' argument '\{not-json\}' is invalid/
    );
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('rejects invalid [data] JSON in flow:run before starting manager', async () => {
    await flowRun.parseAsync(['node', 'flow:run', 'myFlow', '{not-json}']);
    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining('Invalid JSON in [data]:')
    );
    expect(process.exitCode).toBe(1);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('does not treat "-- <command>" as [data] when [data] is omitted', async () => {
    const origArgv = process.argv;
    process.argv = [
      'node',
      'genkit',
      'flow:run',
      'myFlow',
      '--',
      'npm',
      'start',
    ];
    try {
      await flowRun.parseAsync([
        'node',
        'flow:run',
        'myFlow',
        '--',
        'npm',
        'start',
      ]);
      expect(logger.error).not.toHaveBeenCalled();
      expect(runWithManager).toHaveBeenCalledWith(
        '/mock/project/root',
        expect.any(Function),
        expect.objectContaining({
          runtimeCommand: ['npm', 'start'],
        })
      );
    } finally {
      process.argv = origArgv;
    }
  });

  it('rejects invalid --context JSON in flow:batchRun before starting manager', async () => {
    const cmd = flowBatchRun
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    await expect(
      cmd.parseAsync([
        'node',
        'flow:batchRun',
        'myFlow',
        'input.json',
        '-c',
        '{not-json}',
      ])
    ).rejects.toThrow(
      /option '-c, --context <JSON>' argument '\{not-json\}' is invalid/
    );
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('writes streamed chunks and result payload via writeStdout and chrome via writeStderr', async () => {
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      const mockManager = {
        runAction: vi.fn(
          (
            _req: unknown,
            onChunk?: (chunk: unknown) => void,
            onTraceId?: (traceId: string) => void
          ) => {
            onTraceId?.('trace-123');
            onChunk?.({ step: 1 });
            return Promise.resolve({ result: 'done' });
          }
        ),
      };
      const actionResult = await action(mockManager as any);
      expect(actionResult).toEqual({ traceId: 'trace-123' });
    });

    await flowRun.parseAsync(['node', 'flow:run', 'myFlow', '--stream']);

    expect(output.writeStdout).toHaveBeenCalledWith(
      JSON.stringify({ step: 1 }, undefined, '  ')
    );
    expect(output.writeStdout).toHaveBeenCalledWith('done');
    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('Result:')
    );
    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('Trace ID:')
    );
  });

  it('returns telemetry.traceId fallback when onTraceId callback is not invoked', async () => {
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
    let capturedResult: unknown;
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      const mockManager = {
        runAction: vi.fn().mockResolvedValue({
          result: 'ok',
          telemetry: { traceId: 'trace-fallback-456' },
        }),
      };
      capturedResult = await action(mockManager as any);
    });

    await flowRun.parseAsync(['node', 'flow:run', 'myFlow']);

    expect(capturedResult).toEqual({ traceId: 'trace-fallback-456' });
    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('trace-fallback-456')
    );
  });
});
