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
import { logList } from '../../src/commands/log-list.js';
import { runWithManager } from '../../src/utils/manager-utils.js';
import * as output from '../../src/utils/output.js';

vi.mock('@genkit-ai/tools-common/utils');
vi.mock('../../src/utils/manager-utils.js');

describe('log:list command', () => {
  let mockManager: any;

  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;

    mockManager = {
      listLogs: vi.fn(),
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

  it('should list logs with default limit', async () => {
    mockManager.listLogs.mockResolvedValue({
      logs: [
        {
          timestamp: 1718302195000,
          severityText: 'INFO',
          body: 'Hello World',
          attributes: {
            'genkit:name': 'test-log',
          },
        },
      ],
    });

    await logList.parseAsync(['node', 'log:list']);

    expect(findProjectRoot).toHaveBeenCalled();
    expect(runWithManager).toHaveBeenCalled();
    expect(mockManager.listLogs).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: undefined,
      filter: undefined,
    });
    expect(output.writeStderr).toHaveBeenCalledWith('Found 1 log:\n');
    expect(output.writeStdout).toHaveBeenCalledWith(
      expect.stringContaining('INFO')
    );
    expect(output.writeStdout).toHaveBeenCalledWith(
      expect.stringContaining('Hello World')
    );
    expect(output.writeStdout).toHaveBeenCalledWith(
      expect.stringContaining('Attrs:    genkit:name=test-log')
    );
  });

  it('should handle pagination with continuation token', async () => {
    mockManager.listLogs.mockResolvedValue({
      logs: [
        {
          timestamp: 1718302195000,
          body: 'Another log',
        },
      ],
      continuationToken: 'next-page-token',
    });

    await logList.parseAsync([
      'node',
      'log:list',
      '--limit',
      '15',
      '--severity',
      '',
      '--trace-id',
      '',
      '--span-id',
      '',
      '--continuation-token',
      'some-token',
    ]);

    expect(mockManager.listLogs).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: 'some-token',
      filter: undefined,
    });
    expect(output.writeStderr).toHaveBeenCalledWith(
      '\nTo get the next page, use: --continuation-token next-page-token'
    );
  });

  it('should list logs with filters and custom limit', async () => {
    mockManager.listLogs.mockResolvedValue({
      logs: [
        {
          timestamp: 1718302195000,
          severityText: 'ERROR',
          body: 'An error occurred',
        },
      ],
    });

    await logList.parseAsync([
      'node',
      'log:list',
      '--limit',
      '5',
      '--severity',
      'ERROR',
      '--trace-id',
      'trace-1',
      '--span-id',
      'span-1',
      '--continuation-token',
      '',
    ]);

    expect(mockManager.listLogs).toHaveBeenCalledWith({
      limit: 5,
      continuationToken: '',
      filter: {
        severityNumber: 17,
        traceId: 'trace-1',
        spanId: 'span-1',
      },
    });
  });

  it('should output logs in text format by default', async () => {
    mockManager.listLogs.mockResolvedValue({
      logs: [
        {
          logId: 'log-123',
          traceId: 'trace-123',
          spanId: 'span-123',
          timestamp: 1718302195000,
          severityText: 'WARN',
          body: 'A'.repeat(110),
          attributes: { key: 'value' },
        },
      ],
    });

    await logList.parseAsync([
      'node',
      'log:list',
      '--limit',
      '15',
      '--severity',
      '',
      '--trace-id',
      '',
      '--span-id',
      '',
      '--continuation-token',
      '',
    ]);

    expect(output.writeStdout).toHaveBeenCalledWith('ID:       log-123');
    expect(output.writeStdout).toHaveBeenCalledWith('Trace ID: trace-123');
    expect(output.writeStdout).toHaveBeenCalledWith('Span ID:  span-123');
    expect(output.writeStdout).toHaveBeenCalledWith('Severity: WARN');
    expect(output.writeStdout).toHaveBeenCalledWith(
      `Time:     ${new Date(1718302195000).toLocaleString()}`
    );
    expect(output.writeStdout).toHaveBeenCalledWith(
      `Message:  ${'A'.repeat(100)}...`
    );
    expect(output.writeStdout).toHaveBeenCalledWith('Attrs:    key=value');
  });

  it('should output logs in jsonl format', async () => {
    mockManager.listLogs.mockResolvedValue({
      logs: [
        {
          timestamp: 1718302195000,
          body: 'JSONL log',
        },
      ],
      continuationToken: 'next-jsonl-token',
    });

    await logList.parseAsync([
      'node',
      'log:list',
      '--format',
      'jsonl',
      '--limit',
      '15',
      '--severity',
      '',
      '--trace-id',
      '',
      '--span-id',
      '',
      '--continuation-token',
      '',
    ]);

    expect(mockManager.listLogs).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: '',
      filter: undefined,
    });

    expect(output.writeStdout).toHaveBeenCalledWith(
      JSON.stringify({ timestamp: 1718302195000, body: 'JSONL log' })
    );
    expect(output.writeStdout).toHaveBeenCalledOnce();
    expect(output.writeStderr).toHaveBeenCalledExactlyOnceWith(
      'To get the next page, use: --continuation-token next-jsonl-token'
    );
  });

  it('should write to stderr when no logs are found', async () => {
    mockManager.listLogs.mockResolvedValue({
      logs: [],
    });

    await logList.parseAsync(['node', 'log:list']);

    expect(output.writeStderr).toHaveBeenCalledWith('No logs found.');
  });

  it('should handle and log errors', async () => {
    mockManager.listLogs.mockRejectedValue(new Error('API failure'));

    await logList.parseAsync(['node', 'log:list']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining('Error listing logs: Error: API failure')
    );
    expect(process.exitCode).toBe(1);
  });

  it.each(['0', '-1', '1.5', '10abc'])(
    'should reject invalid limit "%s" before starting manager',
    async (limit) => {
      const cmd = logList
        .exitOverride()
        .configureOutput({ writeOut: () => {}, writeErr: () => {} });
      await expect(
        cmd.parseAsync(['node', 'log:list', '--limit', limit])
      ).rejects.toThrow(
        /option '-l, --limit <number>' argument '.*' is invalid/
      );
      expect(runWithManager).not.toHaveBeenCalled();
    }
  );
});
