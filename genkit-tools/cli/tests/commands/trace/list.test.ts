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
import { traceList } from '../../../src/commands/trace/list.js';
import { formatTable } from '../../../src/utils/output-format.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';
import { makeAgentTrace, makeSpan, makeTrace } from '../../fixtures/trace.js';

describe('trace list command', () => {
  it('lists traces with default limit', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace(
          [
            makeSpan({
              attributes: {
                'genkit:state': 'success',
                'genkit:input': 'my input string',
                'genkit:output': 'my output string',
              },
            }),
          ],
          { traceId: 'trace-1', displayName: 'Test Trace 1' }
        ),
      ],
    });

    await cli.run();

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      { telemetry: true }
    );
    expect(cli.manager.listTraces).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: undefined,
      filter: {
        eq: undefined,
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    expect(cli.stderr).toEqual([
      '\nTip: Use "genkit trace view <traceId>" to view full trace details.',
    ]);
    expect(cli.stdout).toEqual([
      formatTable(
        [
          'TIME',
          'ID',
          'TYPE',
          'NAME',
          'STATUS',
          'DURATION',
          'SESSION',
          'INPUT',
        ],
        [
          [
            new Date(100).toISOString(),
            'trace-1',
            '-',
            'Test Trace 1',
            'success',
            '100ms',
            '-',
            'my input string',
          ],
        ]
      ),
    ]);
  });

  it('truncates long trace input previews in the INPUT column', async () => {
    const cli = setupCliCommand(traceList);
    const longInput = 'x'.repeat(80);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace(
          [
            makeSpan({
              attributes: {
                'genkit:state': 'success',
                'genkit:input': longInput,
              },
            }),
          ],
          { traceId: 'trace-long', displayName: 'myFlow' }
        ),
      ],
    });

    await cli.run();

    expect(cli.stdout).toEqual([
      formatTable(
        [
          'TIME',
          'ID',
          'TYPE',
          'NAME',
          'STATUS',
          'DURATION',
          'SESSION',
          'INPUT',
        ],
        [
          [
            new Date(100).toISOString(),
            'trace-long',
            '-',
            'myFlow',
            'success',
            '100ms',
            '-',
            `${'x'.repeat(57)}...`,
          ],
        ]
      ),
    ]);
  });

  it('prints session ID in the SESSION column when present on a trace', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeAgentTrace({
          traceId: 'trace-sess',
          sessionId: 'sess-abc',
          startTime: 1000,
          endTime: 1500,
        }),
      ],
    });

    await cli.run();

    expect(cli.stdout).toEqual([
      formatTable(
        [
          'TIME',
          'ID',
          'TYPE',
          'NAME',
          'STATUS',
          'DURATION',
          'SESSION',
          'INPUT',
        ],
        [
          [
            new Date(1000).toISOString(),
            'trace-sess',
            'agent',
            '/agent/assistant',
            '-',
            '500ms',
            'sess-abc',
            '',
          ],
        ]
      ),
    ]);
  });

  it('uses "-" in the SESSION column when absent on a trace', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [makeTrace({ traceId: 'trace-no-sess', displayName: 'myFlow' })],
    });

    await cli.run();

    expect(cli.stdout).toEqual([
      formatTable(
        [
          'TIME',
          'ID',
          'TYPE',
          'NAME',
          'STATUS',
          'DURATION',
          'SESSION',
          'INPUT',
        ],
        [['-', 'trace-no-sess', '-', 'myFlow', '-', '-', '-', '']]
      ),
    ]);
  });

  it('includes sessionId in --json output when present on a trace', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeAgentTrace({ traceId: 'trace-sess', sessionId: 'sess-abc' }),
      ],
    });

    await cli.run(['--json', '--fields', 'traceId,sessionId']);

    expect(cli.json()).toEqual([
      { traceId: 'trace-sess', sessionId: 'sess-abc' },
    ]);
  });

  it('lists traces with filters and custom limit', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace({
          traceId: 'trace-2',
          displayName: 'Error Trace',
          startTime: 1000,
        }),
      ],
    });

    await cli.run([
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

    expect(cli.manager.listTraces).toHaveBeenCalledWith({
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

  it('handles pagination with continuation token', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [makeTrace({ traceId: 'trace-3' })],
      continuationToken: 'next-page-token',
    });

    await cli.run(['--continuation-token', 'some-token']);

    expect(cli.manager.listTraces).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: 'some-token',
      filter: {
        eq: undefined,
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    expect(cli.stderr).toContain(
      '\nTo get the next page, use: --continuation-token next-page-token\nTip: Use "genkit trace view <traceId>" to view full trace details.'
    );
  });

  it('writes an empty-state message to stderr when no traces are found', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({ traces: [] });

    await cli.run();

    expect(cli.stderr).toEqual(['No traces found.']);
    expect(cli.stdout).toHaveLength(0);
  });

  it('writes an empty JSON array when --json is set and no traces are found', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({ traces: [] });

    await cli.run(['--json']);

    expect(cli.json()).toEqual([]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('handles and logs errors', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockRejectedValue(new Error('API failure'));

    await cli.run();

    expect(cli.errors).toEqual([
      expect.stringContaining('Error listing traces: Error: API failure'),
    ]);
    expect(cli.exitCode).toBe(1);
  });

  it('outputs full trace summaries when --json is specified without --fields', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace(
          [
            makeSpan({
              spanId: 'root',
              displayName: 'Full Trace',
              startTime: 1000,
              endTime: 2500,
              status: { code: 2 },
              attributes: {
                'genkit:type': 'action',
                'genkit:metadata:subtype': 'flow',
                'genkit:input': '{"topic":"pizza"}',
                'genkit:output': '   ',
              },
            }),
          ],
          { traceId: 'trace-full', displayName: 'Full Trace' }
        ),
      ],
    });

    await cli.run(['--json']);

    expect(cli.json()).toEqual([
      {
        traceId: 'trace-full',
        displayName: 'Full Trace',
        type: 'flow',
        status: '2',
        startTime: 1000,
        endTime: 2500,
        durationMs: 1500,
        input: { topic: 'pizza' },
      },
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('outputs trace summaries as JSON with field selection and pagination hint', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace(
          [
            makeSpan({
              startTime: 1000,
              endTime: 2500,
              attributes: { 'genkit:state': 'success' },
            }),
          ],
          { traceId: 'trace-1', displayName: 'Test Trace 1' }
        ),
        makeTrace(
          [
            makeSpan({
              startTime: 2000,
              endTime: 0,
              attributes: { 'genkit:state': 'success' },
            }),
          ],
          { traceId: 'trace-in-progress', displayName: 'In Progress' }
        ),
      ],
      continuationToken: 'next-page-token',
    });

    await cli.run([
      '--json',
      '--fields',
      'traceId,displayName,status,durationMs',
    ]);

    expect(cli.json()).toEqual([
      {
        traceId: 'trace-1',
        displayName: 'Test Trace 1',
        status: 'success',
        durationMs: 1500,
      },
      {
        traceId: 'trace-in-progress',
        displayName: 'In Progress',
        status: 'success',
      },
    ]);
    expect(cli.stderr).toEqual([
      'To get the next page, use: --continuation-token next-page-token',
    ]);
  });
});
