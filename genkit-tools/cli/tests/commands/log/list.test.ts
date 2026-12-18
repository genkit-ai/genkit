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
import { logList } from '../../../src/commands/log/list.js';
import { formatTable } from '../../../src/utils/output-format.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('log list command', () => {
  it('lists logs with default limit', async () => {
    const cli = setupCliCommand(logList);
    cli.manager.listLogs.mockResolvedValue({
      logs: [
        {
          timestamp: 1718302195000,
          severityText: 'INFO',
          body: 'Hello World',
          attributes: { 'genkit:name': 'test-log' },
        },
      ],
    });

    await cli.run();

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      { telemetry: true }
    );
    expect(cli.manager.listLogs).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: undefined,
      filter: undefined,
    });
    expect(cli.stderr).toHaveLength(0);
    expect(cli.stdout).toEqual([
      formatTable(
        ['TIME', 'SEVERITY', 'TRACE ID', 'MESSAGE'],
        [
          [
            '2024-06-13T18:09:55.000Z',
            'INFO',
            '-',
            'Hello World  genkit:name=test-log',
          ],
        ]
      ),
    ]);
  });

  it('handles pagination with continuation token', async () => {
    const cli = setupCliCommand(logList);
    cli.manager.listLogs.mockResolvedValue({
      logs: [{ timestamp: 1718302195000, body: 'Another log' }],
      continuationToken: 'next-page-token',
    });

    await cli.run(['--continuation-token', 'some-token']);

    expect(cli.manager.listLogs).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: 'some-token',
      filter: undefined,
    });
    expect(cli.stderr).toContain(
      '\nTo get the next page, use: --continuation-token next-page-token'
    );
  });

  it('lists logs with filters and custom limit', async () => {
    const cli = setupCliCommand(logList);
    cli.manager.listLogs.mockResolvedValue({
      logs: [
        {
          timestamp: 1718302195000,
          severityText: 'ERROR',
          body: 'An error occurred',
        },
      ],
    });

    await cli.run([
      '--limit',
      '5',
      '--severity',
      'ERROR',
      '--trace-id',
      'trace-1',
      '--span-id',
      'span-1',
    ]);

    expect(cli.manager.listLogs).toHaveBeenCalledWith({
      limit: 5,
      continuationToken: undefined,
      filter: {
        severityNumber: 17,
        traceId: 'trace-1',
        spanId: 'span-1',
      },
    });
  });

  it('formats single-line log rows with ISO-8601 time, trace ID, flattened message, and key=value attributes', async () => {
    const cli = setupCliCommand(logList);
    const longBody = `Line 1\nLine 2 ${'A'.repeat(110)}`;
    cli.manager.listLogs.mockResolvedValue({
      logs: [
        {
          logId: 'log-123',
          traceId: 'trace-123',
          spanId: 'span-123',
          timestamp: 1718302195000,
          severityText: 'WARN',
          body: longBody,
          attributes: { key: 'value', model: 'gemini-4-hydrogen' },
        },
        {
          timestamp: undefined,
          body: undefined,
          attributes: { only: 'attr' },
        },
      ],
    });

    await cli.run();

    expect(cli.stdout).toEqual([
      formatTable(
        ['TIME', 'SEVERITY', 'TRACE ID', 'MESSAGE'],
        [
          [
            '2024-06-13T18:09:55.000Z',
            'WARN',
            'trace-123',
            `Line 1 Line 2 ${'A'.repeat(110)}  key=value model=gemini-4-hydrogen`,
          ],
          ['-', '-', '-', 'only=attr'],
        ]
      ),
    ]);
  });

  it('outputs logs as a JSON array with pagination hint when --json is specified', async () => {
    const cli = setupCliCommand(logList);
    const logs = [
      { timestamp: 1718302195000, body: 'First log' },
      { timestamp: 1718302196000, body: 'Second log' },
    ];
    cli.manager.listLogs.mockResolvedValue({
      logs,
      continuationToken: 'next-json-token',
    });

    await cli.run(['--json']);

    expect(cli.json()).toEqual(logs);
    expect(cli.stderr).toEqual([
      'To get the next page, use: --continuation-token next-json-token',
    ]);
  });

  it('writes an empty-state message to stderr when no logs are found', async () => {
    const cli = setupCliCommand(logList);
    cli.manager.listLogs.mockResolvedValue({ logs: [] });

    await cli.run();

    expect(cli.stderr).toEqual(['No logs found.']);
    expect(cli.stdout).toHaveLength(0);
  });

  it('writes an empty JSON array when --json is set and no logs are found', async () => {
    const cli = setupCliCommand(logList);
    cli.manager.listLogs.mockResolvedValue({ logs: [] });

    await cli.run(['--json']);

    expect(cli.json()).toEqual([]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('handles and logs errors', async () => {
    const cli = setupCliCommand(logList);
    cli.manager.listLogs.mockRejectedValue(new Error('API failure'));

    await cli.run();

    expect(cli.errors).toEqual([
      expect.stringContaining('Error listing logs: Error: API failure'),
    ]);
    expect(cli.exitCode).toBe(1);
  });

  it('projects requested fields when --json --fields <fields> is specified', async () => {
    const cli = setupCliCommand(logList);
    cli.manager.listLogs.mockResolvedValue({
      logs: [
        {
          logId: 'log-1',
          timestamp: 1718302195000,
          severityText: 'INFO',
          body: 'Hello',
        },
      ],
    });

    await cli.run(['--json', '--fields', 'logId,severityText']);

    expect(cli.json()).toEqual([{ logId: 'log-1', severityText: 'INFO' }]);
    expect(cli.stderr).toHaveLength(0);
  });
});
