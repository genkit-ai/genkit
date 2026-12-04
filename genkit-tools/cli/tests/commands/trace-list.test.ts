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

import {
  extractSessionIdFromTrace,
  findProjectRoot,
  logger,
  stackTraceSpans,
} from '@genkit-ai/tools-common/utils';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type Mock,
} from 'vitest';
import { traceList } from '../../src/commands/trace-list.js';
import { runWithManager } from '../../src/utils/manager-utils.js';
import * as output from '../../src/utils/output.js';

vi.mock('@genkit-ai/tools-common/utils');
vi.mock('../../src/utils/manager-utils.js');

describe('trace:list command', () => {
  let mockManager: any;

  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    traceList.setOptionValue('limit', 15);
    traceList.setOptionValue('status', undefined);
    traceList.setOptionValue('type', undefined);
    traceList.setOptionValue('name', undefined);
    traceList.setOptionValue('sessionId', undefined);
    traceList.setOptionValue('continuationToken', undefined);

    mockManager = {
      listTraces: vi.fn(),
    };

    (findProjectRoot as Mock<any>).mockResolvedValue('/mock/project/root');

    vi.mocked(runWithManager).mockImplementation(
      async (_projectRoot, action) => {
        await action(mockManager);
      }
    );

    vi.spyOn(logger, 'info').mockImplementation((() => {}) as any);
    vi.spyOn(logger, 'error').mockImplementation((() => {}) as any);
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('should list traces with default limit', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [
        {
          traceId: 'trace-1',
          displayName: 'Test Trace 1',
          startTime: 1000,
          endTime: 2000,
        },
      ],
    });

    (stackTraceSpans as Mock<any>).mockReturnValue({
      attributes: {
        'genkit:state': 'success',
        'genkit:input': 'my input string',
        'genkit:output': 'my output string',
      },
    });

    await traceList.parseAsync(['node', 'trace:list']);

    expect(findProjectRoot).toHaveBeenCalled();
    expect(runWithManager).toHaveBeenCalled();
    expect(mockManager.listTraces).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: undefined,
      filter: {
        eq: undefined,
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    expect(output.writeStderr).toHaveBeenCalledWith('Found 1 trace:\n');
    expect(output.writeStdout).toHaveBeenCalledWith('ID:       trace-1');
    expect(output.writeStdout).toHaveBeenCalledWith('Status:   success');
    expect(output.writeStdout).toHaveBeenCalledWith(
      'Input:    my input string'
    );
    expect(output.writeStdout).toHaveBeenCalledWith(
      'Output:   my output string'
    );
  });

  it('should print session ID when present on a trace', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [{ traceId: 'trace-sess', displayName: '/agent/assistant' }],
    });
    vi.mocked(extractSessionIdFromTrace).mockReturnValueOnce('sess-abc');

    await traceList.parseAsync(['node', 'trace:list']);

    expect(output.writeStdout).toHaveBeenCalledWith('Session:  sess-abc');
  });

  it('should list traces with filters and custom limit', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [
        {
          traceId: 'trace-2',
          displayName: 'Error Trace',
          startTime: 1000,
        },
      ],
    });

    await traceList.parseAsync([
      'node',
      'trace:list',
      '--limit',
      '5',
      '--status',
      'error',
      '--type',
      'Flow',
      '--name',
      'myFlow',
      '--session-id',
      'session-123',
    ]);

    expect(mockManager.listTraces).toHaveBeenCalledWith({
      limit: 5,
      continuationToken: undefined,
      filter: {
        eq: {
          status: [2],
          type: ['Flow'],
          name: ['myFlow'],
          sessionId: ['session-123'],
        },
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
  });

  it('should handle pagination with continuation token', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [
        {
          traceId: 'trace-3',
        },
      ],
      continuationToken: 'next-page-token',
    });

    await traceList.parseAsync([
      'node',
      'trace:list',
      '--continuation-token',
      'some-token',
    ]);

    expect(mockManager.listTraces).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: 'some-token',
      filter: {
        eq: undefined,
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    expect(output.writeStderr).toHaveBeenCalledWith(
      '\nTo get the next page, use: --continuation-token next-page-token'
    );
  });

  it('should write to stderr when no traces are found', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [],
    });

    await traceList.parseAsync(['node', 'trace:list']);

    expect(output.writeStderr).toHaveBeenCalledWith('No traces found.');
  });

  it('should handle and log errors', async () => {
    mockManager.listTraces.mockRejectedValue(new Error('API failure'));

    await traceList.parseAsync(['node', 'trace:list']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining('Error listing traces: Error: API failure')
    );
    expect(process.exitCode).toBe(1);
  });

  it.each(['0', '-1', '1.5', '10abc'])(
    'should reject invalid limit "%s" before starting manager',
    async (limit) => {
      const cmd = traceList
        .exitOverride()
        .configureOutput({ writeOut: () => {}, writeErr: () => {} });
      await expect(
        cmd.parseAsync(['node', 'trace:list', '--limit', limit])
      ).rejects.toThrow(
        /option '-l, --limit <number>' argument '.*' is invalid/
      );
      expect(runWithManager).not.toHaveBeenCalled();
    }
  );

  it.each(['invalid-status', '1.5', ' ', '-1'])(
    'should reject invalid status "%s" before starting manager',
    async (status) => {
      const cmd = traceList
        .exitOverride()
        .configureOutput({ writeOut: () => {}, writeErr: () => {} });
      await expect(
        cmd.parseAsync(['node', 'trace:list', '--status', status])
      ).rejects.toThrow(/option '--status <status>' argument '.*' is invalid/);
      expect(runWithManager).not.toHaveBeenCalled();
    }
  );
});
