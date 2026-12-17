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
import { traceList } from '../../../src/commands/trace/list.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';
import { makeSpan, makeTrace } from '../../fixtures/trace.js';

describe('trace list command', () => {
  it('lists traces with default limit', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace(
          [
            makeSpan({
              spanId: 'root',
              displayName: 'Test Trace 1',
              startTime: 1000,
              endTime: 2000,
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
      'Found 1 trace:\n',
      '\nTip: Use "genkit trace view <traceId>" to view full trace details.',
    ]);
    expect(cli.stdout).toEqual(
      expect.arrayContaining([
        'ID:       trace-1',
        'Status:   success',
        'Input:    my input string',
        'Output:   my output string',
      ])
    );
  });

  it('prints session ID when present on a trace and omits it when absent', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace(
          [
            makeSpan({
              spanId: 'root',
              displayName: '/agent/assistant',
              attributes: { 'genkit:metadata:agent:sessionId': 'sess-abc' },
            }),
          ],
          { traceId: 'trace-sess', displayName: '/agent/assistant' }
        ),
      ],
    });

    await cli.run();
    expect(cli.stdout).toContain('Session:  sess-abc');

    cli.manager.listTraces.mockResolvedValue({
      traces: [makeTrace({ traceId: 'trace-no-sess', displayName: 'myFlow' })],
    });

    await cli.run();
    expect(cli.stdout.some((line) => line.startsWith('Session:'))).toBe(false);
  });

  it('includes sessionId in --json output when present on a trace', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({
      traces: [
        makeTrace(
          [
            makeSpan({
              spanId: 'root',
              displayName: '/agent/assistant',
              attributes: { 'genkit:metadata:agent:sessionId': 'sess-abc' },
            }),
          ],
          { traceId: 'trace-sess', displayName: '/agent/assistant' }
        ),
      ],
    });

    await cli.run(['--json', '--fields', 'traceId,sessionId']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        [{ traceId: 'trace-sess', sessionId: 'sess-abc' }],
        undefined,
        2
      ),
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

  it('writes empty-state output when no traces are found', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockResolvedValue({ traces: [] });

    await cli.run();
    expect(cli.stderr).toEqual(['No traces found.']);
    expect(cli.stdout).toHaveLength(0);

    await cli.run(['--json']);
    expect(cli.stdout).toEqual(['[]']);
    expect(cli.stderr).toHaveLength(0);
  });

  it('handles and logs errors', async () => {
    const cli = setupCliCommand(traceList);
    cli.manager.listTraces.mockRejectedValue(new Error('API failure'));

    await cli.run();

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining('Error listing traces: Error: API failure')
    );
    expect(process.exitCode).toBe(1);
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

    expect(cli.stdout).toEqual([
      JSON.stringify(
        [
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
        ],
        undefined,
        2
      ),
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
              spanId: 'root',
              startTime: 1000,
              endTime: 2500,
              attributes: {
                'genkit:type': 'flow',
                'genkit:state': 'success',
                'genkit:input': '{"topic":"pizza"}',
                'genkit:output': '{"answer":"yum"}',
              },
            }),
          ],
          { traceId: 'trace-1', displayName: 'Test Trace 1' }
        ),
        makeTrace(
          [
            makeSpan({
              spanId: 'root',
              startTime: 2000,
              endTime: 0,
              attributes: {
                'genkit:type': 'flow',
                'genkit:state': 'success',
              },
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

    expect(cli.stdout).toEqual([
      JSON.stringify(
        [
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
        ],
        undefined,
        2
      ),
    ]);
    expect(cli.stderr).toEqual([
      'To get the next page, use: --continuation-token next-page-token',
    ]);
  });
});
