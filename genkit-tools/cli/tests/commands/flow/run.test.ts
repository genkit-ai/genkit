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
import fs from 'fs';
import os from 'os';
import path from 'path';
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
  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    (findProjectRoot as Mock<any>).mockResolvedValue('/mock/project/root');
    flowRun.args = [];
    flowRun.setOptionValue('stream', false);
    flowRun.setOptionValue('batch', undefined);
    flowRun.setOptionValue('label', undefined);
    flowRun.setOptionValue('output', undefined);
    flowRun.setOptionValue('context', undefined);
    flowRun.setOptionValue('experimentalAuth', undefined);
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('rejects invalid --context JSON before starting manager', async () => {
    const cmd = flowRun
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    await expect(
      cmd.parseAsync(['node', 'run', 'myFlow', '-c', '{not-json}'])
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
    const origArgv = process.argv;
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
    try {
      await flowRun.parseAsync(['node', 'run', 'myFlow', '--', 'npm', 'start']);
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

  it('ignores a trailing "--" with no runtime command arguments', async () => {
    const origArgv = process.argv;
    process.argv = ['node', 'genkit', 'flow', 'run', 'myFlow', '--'];
    try {
      await flowRun.parseAsync(['node', 'run', 'myFlow', '--']);
      expect(logger.error).not.toHaveBeenCalled();
      expect(runWithManager).toHaveBeenCalledWith(
        '/mock/project/root',
        expect.any(Function),
        expect.objectContaining({
          runtimeCommand: undefined,
        })
      );
    } finally {
      process.argv = origArgv;
    }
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

  describe('--batch', () => {
    it('rejects specifying both [data] and --batch before starting manager', async () => {
      await flowRun.parseAsync([
        'node',
        'run',
        'myFlow',
        '{"topic":"pizza"}',
        '--batch',
        'inputs.json',
      ]);

      expect(logger.error).toHaveBeenCalledWith(
        'Cannot specify both [data] and --batch <file>.'
      );
      expect(process.exitCode).toBe(1);
      expect(runWithManager).not.toHaveBeenCalled();
    });

    it('rejects --stream combined with --batch before starting manager', async () => {
      await flowRun.parseAsync([
        'node',
        'run',
        'myFlow',
        '--stream',
        '--batch',
        'inputs.json',
      ]);

      expect(logger.error).toHaveBeenCalledWith(
        '--stream is not supported with --batch.'
      );
      expect(process.exitCode).toBe(1);
      expect(runWithManager).not.toHaveBeenCalled();
    });

    it('rejects --label without --batch before starting manager', async () => {
      await flowRun.parseAsync(['node', 'run', 'myFlow', '--label', 'nightly']);

      expect(logger.error).toHaveBeenCalledWith(
        '--label can only be used with --batch.'
      );
      expect(process.exitCode).toBe(1);
      expect(runWithManager).not.toHaveBeenCalled();
    });

    it('runs each item from a batch file with label and writes output file', async () => {
      vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
      vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-flow-batch-'));
      const inputFile = path.join(dir, 'inputs.json');
      const outputFile = path.join(dir, 'outputs.json');
      fs.writeFileSync(
        inputFile,
        JSON.stringify([{ input: { topic: 'a' } }, { input: { topic: 'b' } }])
      );

      const runAction = vi
        .fn()
        .mockResolvedValueOnce({
          result: 'res-a',
          telemetry: { traceId: 't-1' },
        })
        .mockResolvedValueOnce({
          result: 'res-b',
          telemetry: { traceId: 't-2' },
        });
      vi.mocked(runWithManager).mockImplementationOnce(
        async (_root, action) => {
          await action({ runAction } as any);
        }
      );

      try {
        await flowRun.parseAsync([
          'node',
          'run',
          'myFlow',
          '--batch',
          inputFile,
          '--label',
          'nightly',
          '--output',
          outputFile,
        ]);

        expect(runAction).toHaveBeenNthCalledWith(1, {
          key: '/flow/myFlow',
          input: { topic: 'a' },
          context: undefined,
          telemetryLabels: { batchRun: 'nightly' },
        });
        expect(runAction).toHaveBeenNthCalledWith(2, {
          key: '/flow/myFlow',
          input: { topic: 'b' },
          context: undefined,
          telemetryLabels: { batchRun: 'nightly' },
        });
        expect(JSON.parse(fs.readFileSync(outputFile, 'utf8'))).toEqual([
          { input: { topic: 'a' }, output: 'res-a' },
          { input: { topic: 'b' }, output: 'res-b' },
        ]);
      } finally {
        fs.rmSync(dir, { recursive: true, force: true });
      }
    });

    it('fails fast before starting manager when batch file is empty', async () => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-flow-batch-'));
      const emptyFile = path.join(dir, 'empty.json');
      fs.writeFileSync(emptyFile, '[]');

      try {
        await flowRun.parseAsync([
          'node',
          'run',
          'myFlow',
          '--batch',
          emptyFile,
        ]);

        expect(logger.error).toHaveBeenCalledWith(
          expect.stringContaining('batch input data must be a non-empty array')
        );
        expect(process.exitCode).toBe(1);
        expect(runWithManager).not.toHaveBeenCalled();
      } finally {
        fs.rmSync(dir, { recursive: true, force: true });
      }
    });

    it('fails fast before starting manager when --batch is an empty string', async () => {
      await flowRun.parseAsync(['node', 'run', 'myFlow', '--batch', '']);

      expect(logger.error).toHaveBeenCalledWith(
        expect.stringContaining("Error reading batch file ''")
      );
      expect(process.exitCode).toBe(1);
      expect(runWithManager).not.toHaveBeenCalled();
    });

    it('passes runtimeCommand to runWithManager when --batch is combined with -- <command...>', async () => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-flow-batch-'));
      const inputFile = path.join(dir, 'inputs.json');
      fs.writeFileSync(inputFile, JSON.stringify([{ topic: 'a' }]));
      const origArgv = process.argv;
      process.argv = [
        'node',
        'genkit',
        'flow',
        'run',
        'myFlow',
        '--batch',
        inputFile,
        '--',
        'npm',
        'start',
      ];

      try {
        await flowRun.parseAsync([
          'node',
          'run',
          'myFlow',
          '--batch',
          inputFile,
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
        fs.rmSync(dir, { recursive: true, force: true });
      }
    });
  });
});
