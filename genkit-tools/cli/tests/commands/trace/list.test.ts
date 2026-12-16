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
  parseSpanJson,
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
import { traceList } from '../../../src/commands/trace/list.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';

vi.mock('@genkit-ai/tools-common/utils');
vi.mock('../../../src/utils/manager-utils.js');

const { parseSpanJson: actualParseSpanJson } = await vi.importActual<
  typeof import('@genkit-ai/tools-common/utils')
>('@genkit-ai/tools-common/utils');

describe('trace list command', () => {
  let mockManager: any;

  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    traceList
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    traceList.setOptionValue('limit', 15);
    traceList.setOptionValue('status', undefined);
    traceList.setOptionValue('type', undefined);
    traceList.setOptionValue('name', undefined);
    traceList.setOptionValue('sessionId', undefined);
    traceList.setOptionValue('continuationToken', undefined);
    traceList.setOptionValue('json', undefined);
    traceList.setOptionValue('fields', undefined);

    mockManager = {
      listTraces: vi.fn(),
    };

    (findProjectRoot as Mock<any>).mockResolvedValue('/mock/project/root');
    (parseSpanJson as Mock<any>).mockImplementation(actualParseSpanJson);

    vi.mocked(runWithManager).mockImplementation(
      async (_projectRoot, action) => {
        await action(mockManager);
      }
    );

    vi.spyOn(logger, 'info').mockImplementation(() => {});
    vi.spyOn(logger, 'error').mockImplementation(() => {});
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

    await traceList.parseAsync(['node', 'list']);

    expect(findProjectRoot).toHaveBeenCalled();
    expect(runWithManager).toHaveBeenCalledWith(
      expect.any(String),
      expect.any(Function),
      { telemetry: true }
    );
    expect(mockManager.listTraces).toHaveBeenCalledWith({
      limit: 15,
      continuationToken: undefined,
      filter: {
        eq: undefined,
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    expect(output.writeStderr).toHaveBeenCalledWith('Found 1 trace:\n');
    expect(output.writeStderr).toHaveBeenCalledWith(
      '\nTip: Use "genkit trace view <traceId>" to view full trace details.'
    );
    expect(output.writeStdout).toHaveBeenCalledWith('ID:       trace-1');
    expect(output.writeStdout).toHaveBeenCalledWith('Status:   success');
    expect(output.writeStdout).toHaveBeenCalledWith(
      'Input:    my input string'
    );
    expect(output.writeStdout).toHaveBeenCalledWith(
      'Output:   my output string'
    );
  });

  it('prints session ID when present on a trace', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [{ traceId: 'trace-sess', displayName: '/agent/assistant' }],
    });
    vi.mocked(extractSessionIdFromTrace).mockReturnValueOnce('sess-abc');

    await traceList.parseAsync(['node', 'list']);

    expect(output.writeStdout).toHaveBeenCalledWith('Session:  sess-abc');
  });

  it('omits session ID line when absent on a trace', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [{ traceId: 'trace-no-sess', displayName: 'myFlow' }],
    });

    await traceList.parseAsync(['node', 'list']);

    expect(output.writeStdout).not.toHaveBeenCalledWith(
      expect.stringMatching(/^Session:/)
    );
  });

  it('includes sessionId in --json output when present on a trace', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [{ traceId: 'trace-sess', displayName: '/agent/assistant' }],
    });
    vi.mocked(extractSessionIdFromTrace).mockReturnValueOnce('sess-abc');

    await traceList.parseAsync([
      'node',
      'list',
      '--json',
      '--fields',
      'traceId,sessionId',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        [{ traceId: 'trace-sess', sessionId: 'sess-abc' }],
        undefined,
        2
      )
    );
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
      'list',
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
      'list',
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
      '\nTo get the next page, use: --continuation-token next-page-token\nTip: Use "genkit trace view <traceId>" to view full trace details.'
    );
  });

  it('should write to stderr when no traces are found', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [],
    });

    await traceList.parseAsync(['node', 'list']);

    expect(output.writeStderr).toHaveBeenCalledWith('No traces found.');
  });

  it('should handle and log errors', async () => {
    mockManager.listTraces.mockRejectedValue(new Error('API failure'));

    await traceList.parseAsync(['node', 'list']);

    expect(logger.error).toHaveBeenCalledWith(
      expect.stringContaining('Error listing traces: Error: API failure')
    );
    expect(process.exitCode).toBe(1);
  });

  it.each(['0', '-1', '1.5', '10abc'])(
    'should reject invalid limit "%s" before starting manager',
    async (limit) => {
      await expect(
        traceList.parseAsync(['node', 'list', '--limit', limit])
      ).rejects.toThrow(
        /option '-l, --limit <number>' argument '.*' is invalid/
      );
      expect(runWithManager).not.toHaveBeenCalled();
    }
  );

  it.each(['invalid-status', '1.5', ' ', '-1'])(
    'should reject invalid status "%s" before starting manager',
    async (status) => {
      await expect(
        traceList.parseAsync(['node', 'list', '--status', status])
      ).rejects.toThrow(/option '--status <status>' argument '.*' is invalid/);
      expect(runWithManager).not.toHaveBeenCalled();
    }
  );

  it('should output full trace summaries when --json is specified without --fields', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [
        {
          traceId: 'trace-full',
          displayName: 'Full Trace',
          startTime: 1000,
          endTime: 2500,
        },
      ],
    });

    (stackTraceSpans as Mock<any>).mockReturnValue({
      status: { code: 2 },
      attributes: {
        'genkit:type': 'action',
        'genkit:metadata:subtype': 'flow',
        'genkit:input': '{"topic":"pizza"}',
        'genkit:output': '   ',
      },
    });

    await traceList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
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
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('should output trace summaries as JSON with optional field selection', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [
        {
          traceId: 'trace-1',
          displayName: 'Test Trace 1',
          startTime: 1000,
          endTime: 2500,
        },
        {
          traceId: 'trace-in-progress',
          displayName: 'In Progress',
          startTime: 2000,
          endTime: 0,
        },
      ],
      continuationToken: 'next-page-token',
    });

    (stackTraceSpans as Mock<any>).mockReturnValue({
      attributes: {
        'genkit:type': 'flow',
        'genkit:state': 'success',
        'genkit:input': '{"topic":"pizza"}',
        'genkit:output': '{"answer":"yum"}',
      },
    });

    await traceList.parseAsync([
      'node',
      'list',
      '--json',
      '--fields',
      'traceId,displayName,status,durationMs',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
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
      )
    );
    expect(output.writeStderr).toHaveBeenCalledExactlyOnceWith(
      'To get the next page, use: --continuation-token next-page-token'
    );
  });

  it('should output an empty JSON array when --json is specified and no traces are found', async () => {
    mockManager.listTraces.mockResolvedValue({
      traces: [],
    });

    await traceList.parseAsync(['node', 'list', '--json']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith('[]');
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('should reject invalid --fields before starting manager', async () => {
    await expect(
      traceList.parseAsync([
        'node',
        'list',
        '--json',
        '--fields',
        'invalidField',
      ])
    ).rejects.toThrow(/Unknown JSON field: invalidField/);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('should reject --fields without --json before starting manager', async () => {
    await expect(
      traceList.parseAsync(['node', 'list', '--fields', 'traceId'])
    ).rejects.toThrow(/cannot use `--fields` without `--json`/);
    expect(runWithManager).not.toHaveBeenCalled();
  });
});
