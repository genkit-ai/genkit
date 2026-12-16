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
  parseAndSanitizeJson,
  sanitizeBase64DataUrls,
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
  type Mocked,
  type MockedFunction,
} from 'vitest';
import { traceView } from '../../../src/commands/trace/view.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';

vi.mock('@genkit-ai/tools-common/utils');
vi.mock('../../../src/utils/manager-utils.js');

const mockedFindProjectRoot = findProjectRoot as MockedFunction<
  typeof findProjectRoot
>;
const mockedLogger = logger as Mocked<typeof logger>;
const mockedRunWithManager = runWithManager as MockedFunction<
  typeof runWithManager
>;

const {
  extractSessionIdFromTrace: actualExtractSessionIdFromTrace,
  stackTraceSpans: actualStackTraceSpans,
  parseAndSanitizeJson: actualParseAndSanitizeJson,
  sanitizeBase64DataUrls: actualSanitizeBase64DataUrls,
} = await vi.importActual<typeof import('@genkit-ai/tools-common/utils')>(
  '@genkit-ai/tools-common/utils'
);

describe('trace view command', () => {
  const createCommand = () =>
    traceView.exitOverride().configureOutput({
      writeOut: () => {},
      writeErr: () => {},
    });

  const mockProjectRoot = '/mock/project/root';

  beforeEach(() => {
    vi.clearAllMocks();
    mockedFindProjectRoot.mockResolvedValue(mockProjectRoot);
    (extractSessionIdFromTrace as MockedFunction<any>).mockImplementation(
      actualExtractSessionIdFromTrace
    );
    (stackTraceSpans as MockedFunction<any>).mockImplementation(
      actualStackTraceSpans
    );
    (parseAndSanitizeJson as MockedFunction<any>).mockImplementation(
      actualParseAndSanitizeJson
    );
    (sanitizeBase64DataUrls as MockedFunction<any>).mockImplementation(
      actualSanitizeBase64DataUrls
    );

    // Reset option values on the commander object
    traceView.setOptionValue('json', undefined);
    traceView.setOptionValue('fields', undefined);
    traceView.setOptionValue('keepBase64', false);

    // Mock writeStdout and writeStderr to avoid spamming test output
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});

    // Provide a default implementation for runWithManager
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi
          .fn<any>()
          .mockResolvedValue({ traceId: 'test-id', details: 'mock-trace' }),
      };
      await fn(mockManager as any);
    });
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('should view and print trace details in tree format by default', async () => {
    await createCommand().parseAsync(['node', 'view', 'test-trace-id']);

    expect(mockedFindProjectRoot).toHaveBeenCalled();
    expect(mockedRunWithManager).toHaveBeenCalledWith(
      expect.any(String),
      expect.any(Function),
      { telemetry: true }
    );

    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('Hint: pass `--json` flag')
    );
    expect(output.writeStdout).toHaveBeenCalledWith(
      expect.stringContaining('Trace ID: test-id')
    );
  });

  it('should print trace in json format when --json is specified', async () => {
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue({
          traceId: 'test-id',
          spans: {
            s1: {
              spanId: 's1',
              attributes: {
                'genkit:input': '{"query":"hello"}',
                img: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
              },
            },
          },
        }),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync([
      'node',
      'view',
      'test-trace-id',
      '--json',
    ]);

    const loggedStr = (output.writeStdout as Mock).mock.calls[0][0] as string;
    const parsed = JSON.parse(loggedStr);
    expect(parsed.spans.s1.attributes['genkit:input']).toEqual({
      query: 'hello',
    });
    expect(parsed.spans.s1.attributes.img).toContain('base64 data');
  });

  it('should preserve base64 data when --keep-base64 is specified', async () => {
    const rawImage =
      'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue({
          traceId: 'test-id',
          spans: {
            s1: {
              spanId: 's1',
              attributes: {
                img: rawImage,
              },
            },
          },
        }),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync([
      'node',
      'view',
      'test-trace-id',
      '--json',
      '--keep-base64',
    ]);

    const loggedStr = (output.writeStdout as Mock).mock.calls[0][0] as string;
    const parsed = JSON.parse(loggedStr);
    expect(parsed.spans.s1.attributes.img).toEqual(rawImage);
  });

  it('should handle trace not found', async () => {
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue(undefined),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync(['node', 'view', 'missing-trace-id']);

    expect(mockedLogger.error).toHaveBeenCalledWith(
      "Trace with ID 'missing-trace-id' not found."
    );
    expect(process.exitCode).toBe(1);
  });

  it('should handle errors thrown by getTrace', async () => {
    const errorMsg = 'Failed to connect to telemetry server';
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockRejectedValue(new Error(errorMsg)),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync(['node', 'view', 'error-trace-id']);

    expect(mockedLogger.error).toHaveBeenCalledWith(
      `Error retrieving trace: Error: ${errorMsg}`
    );
    expect(process.exitCode).toBe(1);
  });

  it('should support boolean --json placed before <traceId>', async () => {
    await createCommand().parseAsync([
      'node',
      'view',
      '--json',
      'test-trace-id',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        { traceId: 'test-id', details: 'mock-trace' },
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('should project requested fields when --json --fields <fields> is specified', async () => {
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue({
          traceId: 'test-id',
          displayName: 'myFlow',
          startTime: 1000,
          endTime: 2000,
          spans: {},
        }),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync([
      'node',
      'view',
      'test-trace-id',
      '--json',
      '--fields',
      'traceId,displayName',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        { traceId: 'test-id', displayName: 'myFlow' },
        undefined,
        2
      )
    );
    expect(output.writeStderr).not.toHaveBeenCalled();
  });

  it('prints Session in tree header when trace has a sessionId', async () => {
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue({
          traceId: 'test-id',
          displayName: '/agent/assistant',
          spans: {
            root: {
              spanId: 'root',
              displayName: '/agent/assistant',
              attributes: {
                'genkit:metadata:agent:sessionId': 'sess-abc',
              },
            },
          },
        }),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync(['node', 'view', 'test-id']);

    const out = (output.writeStdout as Mock).mock.calls[0][0] as string;
    expect(out.split('\n').slice(0, 3)).toEqual([
      'Trace ID: test-id',
      'Session:  sess-abc',
      'Name:     /agent/assistant',
    ]);
  });

  it('preserves long base64-shaped sessionId verbatim in tree header', async () => {
    const longSessionId = 'A'.repeat(100);
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue({
          traceId: 'test-id',
          displayName: '/agent/assistant',
          spans: {
            root: {
              spanId: 'root',
              displayName: '/agent/assistant',
              attributes: {
                'genkit:metadata:agent:sessionId': longSessionId,
              },
            },
          },
        }),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync(['node', 'view', 'test-id']);

    const out = (output.writeStdout as Mock).mock.calls[0][0] as string;
    expect(out.split('\n').slice(0, 3)).toEqual([
      'Trace ID: test-id',
      `Session:  ${longSessionId}`,
      'Name:     /agent/assistant',
    ]);
  });

  it('includes sessionId in --json output when present on the trace', async () => {
    mockedRunWithManager.mockImplementation(async (_projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue({
          traceId: 'test-id',
          displayName: '/agent/assistant',
          spans: {
            root: {
              spanId: 'root',
              displayName: '/agent/assistant',
              attributes: {
                'genkit:metadata:agent:sessionId': 'sess-abc',
              },
            },
          },
        }),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync([
      'node',
      'view',
      'test-id',
      '--json',
      '--fields',
      'traceId,sessionId',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        { traceId: 'test-id', sessionId: 'sess-abc' },
        undefined,
        2
      )
    );
  });

  it('should reject invalid --fields before starting manager', async () => {
    await expect(
      createCommand().parseAsync([
        'node',
        'view',
        'test-trace-id',
        '--json',
        '--fields',
        'notAField',
      ])
    ).rejects.toThrow(/Unknown JSON field: notAField/);
    expect(mockedRunWithManager).not.toHaveBeenCalled();
  });
});
