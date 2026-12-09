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
import { flowRun } from '../../../src/commands/flow/run.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';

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

describe('flow run command', () => {
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'flow', 'run'];
    process.exitCode = undefined;
    (findProjectRoot as Mock<any>).mockResolvedValue('/mock/project/root');
    flowRun
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    flowRun.args = [];
    flowRun.setOptionValue('stream', false);
    flowRun.setOptionValue('output', undefined);
    flowRun.setOptionValue('context', undefined);
    flowRun.setOptionValue('json', undefined);
    flowRun.setOptionValue('fields', undefined);
    flowRun.setOptionValue('experimentalAuth', undefined);
  });

  afterEach(() => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('rejects invalid --context JSON before starting manager', async () => {
    await expect(
      flowRun.parseAsync(['node', 'run', 'myFlow', '-c', '{not-json}'])
    ).rejects.toThrow(
      /option '-c, --context <JSON>' argument '\{not-json\}' is invalid/
    );
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('rejects invalid [data] JSON before starting manager', async () => {
    await flowRun.parseAsync(['node', 'run', 'myFlow', '{not-json}']);
    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining('Invalid JSON in [data]:')
    );
    expect(process.exitCode).toBe(1);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('does not treat "-- <command>" as [data] when [data] is omitted', async () => {
    process.argv = [
      'node',
      'genkit',
      'flow',
      'run',
      'myFlow',
      '--',
      'npm',
      'start',
    ];
    await flowRun.parseAsync(['node', 'run', 'myFlow', '--', 'npm', 'start']);
    expect(logger.error).not.toHaveBeenCalled();
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      expect.objectContaining({
        runtimeCommand: ['npm', 'start'],
      })
    );
  });

  it('rejects missing <flowName> before "-- <command>" without spawning runtime', async () => {
    process.argv = ['node', 'genkit', 'flow', 'run', '--', 'npm', 'start'];
    await expect(
      flowRun.parseAsync(['node', 'run', '--', 'npm', 'start'])
    ).rejects.toThrow(/missing required argument 'flowName'/);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('ignores a trailing "--" with no runtime command arguments', async () => {
    process.argv = ['node', 'genkit', 'flow', 'run', 'myFlow', '--'];
    await flowRun.parseAsync(['node', 'run', 'myFlow', '--']);
    expect(logger.error).not.toHaveBeenCalled();
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      expect.objectContaining({
        runtimeCommand: undefined,
      })
    );
  });

  it('propagates flow execution errors so runWithManager formats GenkitToolsError', async () => {
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action({
        runAction: vi.fn().mockRejectedValue(new Error('Flow failed')),
      } as any);
    });

    await expect(flowRun.parseAsync(['node', 'run', 'myFlow'])).rejects.toThrow(
      'Flow failed'
    );
    expect(logger.error).not.toHaveBeenCalled();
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
      await action(mockManager as any);
    });

    await flowRun.parseAsync(['node', 'run', 'myFlow', '--stream']);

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

  it('rejects empty string [data] as invalid JSON before starting manager', async () => {
    await flowRun.parseAsync(['node', 'run', 'myFlow', '']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining('Invalid JSON in [data]:')
    );
    expect(process.exitCode).toBe(1);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  describe('--json', () => {
    it('outputs full flow run payload when --json is specified without --fields', async () => {
      vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
      vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
      vi.mocked(runWithManager).mockImplementationOnce(
        async (_root, action) => {
          const mockManager = {
            runAction: vi.fn().mockResolvedValue({
              result: { greeting: 'hi' },
              telemetry: { traceId: 'trace-full' },
            }),
          };
          await action(mockManager as any);
        }
      );

      await flowRun.parseAsync([
        'node',
        'run',
        '--json',
        'myFlow',
        '{"name":"Ada"}',
      ]);

      expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
        JSON.stringify(
          {
            result: { greeting: 'hi' },
            traceId: 'trace-full',
          },
          undefined,
          2
        )
      );
      expect(output.writeStderr).not.toHaveBeenCalled();
    });

    it('outputs flow run result with optional field selection and telemetry traceId fallback', async () => {
      vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
      vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
      vi.mocked(runWithManager).mockImplementationOnce(
        async (_root, action) => {
          const mockManager = {
            runAction: vi.fn().mockResolvedValue({
              result: { greeting: 'hi' },
              telemetry: { traceId: 'trace-fallback' },
            }),
          };
          await action(mockManager as any);
        }
      );

      await flowRun.parseAsync([
        'node',
        'run',
        '--json',
        'myFlow',
        '{"name":"Ada"}',
        '--fields',
        'result',
      ]);

      expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
        JSON.stringify({ result: { greeting: 'hi' } }, undefined, 2)
      );
      expect(output.writeStderr).not.toHaveBeenCalled();
    });

    it('rejects --stream combined with --json before starting manager', async () => {
      await flowRun.parseAsync(['node', 'run', 'myFlow', '--stream', '--json']);

      expect(logger.error).toHaveBeenCalledWith(
        '--stream is not supported with --json.'
      );
      expect(process.exitCode).toBe(1);
      expect(runWithManager).not.toHaveBeenCalled();
    });

    it('rejects invalid --fields before starting manager', async () => {
      const cmd = flowRun
        .exitOverride()
        .configureOutput({ writeOut: () => {}, writeErr: () => {} });
      await expect(
        cmd.parseAsync([
          'node',
          'run',
          'myFlow',
          '--json',
          '--fields',
          'badField',
        ])
      ).rejects.toThrow(/Unknown JSON field: badField/);
      expect(runWithManager).not.toHaveBeenCalled();
    });
  });
});
