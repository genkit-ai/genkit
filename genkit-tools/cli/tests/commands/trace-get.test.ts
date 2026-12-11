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
  ATIF_SCHEMA_VERSION,
  AtifTrajectorySchema,
} from '@genkit-ai/tools-common';
import {
  extractSessionIdFromTrace,
  extractTrajectoryFromTrace,
  extractTrajectoryFromTraces,
  findProjectRoot,
  logger,
  parseAndSanitizeJson,
  sanitizeBase64DataUrls,
  stackTraceSpans,
  toAtifTrajectory,
} from '@genkit-ai/tools-common/utils';
import * as fs from 'fs/promises';
import * as os from 'os';
import * as path from 'path';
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
import { traceGet } from '../../src/commands/trace-get.js';
import { runWithManager } from '../../src/utils/manager-utils.js';
import * as output from '../../src/utils/output.js';
import { makeAgentTrace } from './mock_data.js';

vi.mock('@genkit-ai/tools-common/utils');
vi.mock('../../src/utils/manager-utils.js');

const mockedFindProjectRoot = findProjectRoot as MockedFunction<
  typeof findProjectRoot
>;
const mockedLogger = logger as Mocked<typeof logger>;
const mockedRunWithManager = runWithManager as MockedFunction<
  typeof runWithManager
>;

const {
  extractSessionIdFromTrace: actualExtractSessionIdFromTrace,
  extractTrajectoryFromTrace: actualExtractTrajectoryFromTrace,
  extractTrajectoryFromTraces: actualExtractTrajectoryFromTraces,
  stackTraceSpans: actualStackTraceSpans,
  parseAndSanitizeJson: actualParseAndSanitizeJson,
  sanitizeBase64DataUrls: actualSanitizeBase64DataUrls,
  toAtifTrajectory: actualToAtifTrajectory,
} = await vi.importActual<typeof import('@genkit-ai/tools-common/utils')>(
  '@genkit-ai/tools-common/utils'
);

describe('trace:get', () => {
  const createCommand = () =>
    traceGet.exitOverride().configureOutput({
      writeOut: () => {},
      writeErr: () => {},
    });

  const mockProjectRoot = '/mock/project/root';
  let tmpDir: string | undefined;

  beforeEach(() => {
    vi.clearAllMocks();
    mockedFindProjectRoot.mockResolvedValue(mockProjectRoot);
    (extractSessionIdFromTrace as MockedFunction<any>).mockImplementation(
      actualExtractSessionIdFromTrace
    );
    (extractTrajectoryFromTrace as MockedFunction<any>).mockImplementation(
      actualExtractTrajectoryFromTrace
    );
    (extractTrajectoryFromTraces as MockedFunction<any>).mockImplementation(
      actualExtractTrajectoryFromTraces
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
    (toAtifTrajectory as MockedFunction<any>).mockImplementation(
      actualToAtifTrajectory
    );

    // Reset option values on the commander object
    traceGet.setOptionValue('format', undefined);
    traceGet.setOptionValue('keepBase64', false);
    traceGet.setOptionValue('trajectory', false);
    traceGet.setOptionValue('session', false);
    traceGet.setOptionValue('output', undefined);

    // Mock writeStdout and writeStderr to avoid spamming test output
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});

    // Provide a default implementation for runWithManager
    mockedRunWithManager.mockImplementation(async (projectRoot, fn) => {
      const mockManager = {
        getTrace: vi
          .fn<any>()
          .mockResolvedValue({ traceId: 'test-id', details: 'mock-trace' }),
      };
      await fn(mockManager as any);
    });
  });

  afterEach(async () => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
    if (tmpDir) {
      await fs.rm(tmpDir, { recursive: true, force: true });
      tmpDir = undefined;
    }
  });

  it('should get and print trace details in tree format by default', async () => {
    await createCommand().parseAsync(['node', 'trace:get', 'test-trace-id']);

    expect(mockedFindProjectRoot).toHaveBeenCalled();
    expect(mockedRunWithManager).toHaveBeenCalled();

    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining('Hint: pass `--format json` flag')
    );
    expect(output.writeStdout).toHaveBeenCalledWith(
      expect.stringContaining('Trace ID: test-id')
    );
  });

  it('should print trace in json format when -f json is specified', async () => {
    mockedRunWithManager.mockImplementation(async (projectRoot, fn) => {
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
      'trace:get',
      'test-trace-id',
      '-f',
      'json',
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
    mockedRunWithManager.mockImplementation(async (projectRoot, fn) => {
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
      'trace:get',
      'test-trace-id',
      '-f',
      'json',
      '--keep-base64',
    ]);

    const loggedStr = (output.writeStdout as Mock).mock.calls[0][0] as string;
    const parsed = JSON.parse(loggedStr);
    expect(parsed.spans.s1.attributes.img).toEqual(rawImage);
  });

  it('should handle trace not found', async () => {
    mockedRunWithManager.mockImplementation(async (projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockResolvedValue(undefined),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync(['node', 'trace:get', 'missing-trace-id']);

    expect(mockedLogger.error).toHaveBeenCalledWith(
      "Trace with ID 'missing-trace-id' not found."
    );
    expect(process.exitCode).toBe(1);
  });

  it('should handle errors thrown by getTrace', async () => {
    const errorMsg = 'Failed to connect to telemetry server';
    mockedRunWithManager.mockImplementation(async (projectRoot, fn) => {
      const mockManager = {
        getTrace: vi.fn<any>().mockRejectedValue(new Error(errorMsg)),
      };
      await fn(mockManager as any);
    });

    await createCommand().parseAsync(['node', 'trace:get', 'error-trace-id']);

    expect(mockedLogger.error).toHaveBeenCalledWith(
      `Error retrieving trace: Error: ${errorMsg}`
    );
    expect(process.exitCode).toBe(1);
  });

  it('outputs a TrajectoryBundle JSON by default when --trajectory is passed', async () => {
    const trace = makeAgentTrace({ traceId: 't1', sessionId: 'sess-1' });
    mockedRunWithManager.mockImplementation(async (_root, fn) => {
      await fn({ getTrace: vi.fn<any>().mockResolvedValue(trace) } as any);
    });

    await createCommand().parseAsync([
      'node',
      'trace:get',
      't1',
      '--trajectory',
    ]);

    const parsed = JSON.parse(
      (output.writeStdout as Mock).mock.calls[0][0] as string
    );
    expect(parsed).toMatchObject({
      rootTrajectoryId: 't1',
      sessionId: 'sess-1',
      trajectories: {
        t1: {
          agentName: 'assistant',
          steps: [
            { source: 'user', content: [{ text: 'Hi' }] },
            { source: 'agent', content: [{ text: 'Hello!' }] },
          ],
        },
      },
    });
  });

  it('merges all paginated session traces when --trajectory --session is passed', async () => {
    const trace1 = makeAgentTrace({
      traceId: 't1',
      sessionId: 'sess-1',
      userText: 'Turn 1',
      modelText: 'Reply 1',
      startTime: 1000,
      endTime: 1200,
    });
    const trace2 = makeAgentTrace({
      traceId: 't2',
      sessionId: 'sess-1',
      userText: 'Turn 2',
      modelText: 'Reply 2',
      startTime: 2000,
      endTime: 2200,
    });
    const listTraces = vi
      .fn<any>()
      .mockResolvedValueOnce({
        traces: [{ traceId: 't1' }],
        continuationToken: 'page-2',
      })
      .mockResolvedValueOnce({
        traces: [{ traceId: 't2' }],
      });
    const getTrace = vi.fn(async ({ traceId }: { traceId: string }) =>
      traceId === 't1' ? trace1 : traceId === 't2' ? trace2 : undefined
    );
    mockedRunWithManager.mockImplementation(async (_root, fn) => {
      await fn({ getTrace, listTraces } as any);
    });

    await createCommand().parseAsync([
      'node',
      'trace:get',
      't1',
      '--trajectory',
      '--session',
    ]);

    expect(listTraces).toHaveBeenCalledTimes(2);
    expect(getTrace).toHaveBeenCalledWith({ traceId: 't2' });
    const parsed = JSON.parse(
      (output.writeStdout as Mock).mock.calls[0][0] as string
    );
    expect(parsed.trajectories[parsed.rootTrajectoryId].steps).toMatchObject([
      { source: 'user', content: [{ text: 'Turn 1' }] },
      { source: 'agent', content: [{ text: 'Reply 1' }] },
      { source: 'user', content: [{ text: 'Turn 2' }] },
      { source: 'agent', content: [{ text: 'Reply 2' }] },
    ]);
  });

  it('warns and still exports loaded traces if a sibling trace fails to load', async () => {
    const trace1 = makeAgentTrace({ traceId: 't1', sessionId: 'sess-1' });
    const listTraces = vi.fn<any>().mockResolvedValue({
      traces: [{ traceId: 't1' }, { traceId: 't-broken' }],
    });
    const getTrace = vi.fn(async ({ traceId }: { traceId: string }) => {
      if (traceId === 't1') return trace1;
      throw new Error('Not found');
    });
    mockedRunWithManager.mockImplementation(async (_root, fn) => {
      await fn({ getTrace, listTraces } as any);
    });

    await createCommand().parseAsync([
      'node',
      'trace:get',
      't1',
      '--trajectory',
      '--session',
    ]);

    expect(output.writeStderr).toHaveBeenCalledWith(
      expect.stringContaining("Failed to load sibling trace 't-broken'")
    );
    const parsed = JSON.parse(
      (output.writeStdout as Mock).mock.calls[0][0] as string
    );
    expect(parsed.rootTrajectoryId).toBe('t1');
  });

  it('warns and exports single trace when --session is used on a trace without sessionId', async () => {
    const trace = makeAgentTrace({ traceId: 't-nosess' });
    const listTraces = vi.fn<any>();
    mockedRunWithManager.mockImplementation(async (_root, fn) => {
      await fn({
        getTrace: vi.fn<any>().mockResolvedValue(trace),
        listTraces,
      } as any);
    });

    await createCommand().parseAsync([
      'node',
      'trace:get',
      't-nosess',
      '--trajectory',
      '--session',
    ]);

    expect(listTraces).not.toHaveBeenCalled();
    expect(output.writeStderr).toHaveBeenCalledWith(
      "Warning: Trace 't-nosess' has no sessionId; exporting single trace."
    );
    const parsed = JSON.parse(
      (output.writeStdout as Mock).mock.calls[0][0] as string
    );
    expect(parsed.rootTrajectoryId).toBe('t-nosess');
  });

  it('writes trajectory JSON to disk when --output is specified', async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'genkit-trace-get-'));
    const outFile = path.join(tmpDir, 'nested', 'out.trajectory.json');
    const trace = makeAgentTrace({ traceId: 't1' });
    mockedRunWithManager.mockImplementation(async (_root, fn) => {
      await fn({ getTrace: vi.fn<any>().mockResolvedValue(trace) } as any);
    });

    await createCommand().parseAsync([
      'node',
      'trace:get',
      't1',
      '--trajectory',
      '--output',
      outFile,
    ]);

    expect(output.writeStdout).not.toHaveBeenCalled();
    expect(output.writeStderr).toHaveBeenCalledWith(
      `Wrote output to ${outFile}`
    );
    const written = JSON.parse(await fs.readFile(outFile, 'utf-8'));
    expect(written.rootTrajectoryId).toBe('t1');
  });

  it.each([
    {
      name: '--session without --trajectory',
      args: ['--session'],
      expectedError: 'The --session flag can only be used with --trajectory.',
    },
    {
      name: '--format tree with --trajectory',
      args: ['--trajectory', '--format', 'tree'],
      expectedError:
        "Format 'tree' is not supported with --trajectory. Use '--format json' or '--format atif'.",
    },
    {
      name: '--format atif without --trajectory',
      args: ['--format', 'atif'],
      expectedError: "Format 'atif' requires --trajectory.",
    },
  ])(
    'rejects $name before starting manager',
    async ({ args, expectedError }) => {
      await createCommand().parseAsync(['node', 'trace:get', 't1', ...args]);

      expect(mockedRunWithManager).not.toHaveBeenCalled();
      expect(mockedLogger.error).toHaveBeenCalledWith(expectedError);
      expect(process.exitCode).toBe(1);
    }
  );

  it('outputs valid ATIF v1.8 JSON to stdout with inline media when --format atif is passed without --output', async () => {
    const pngDataUrl = `data:image/png;base64,${Buffer.from([137, 80, 78, 71]).toString('base64')}`;
    const trace = makeAgentTrace({
      traceId: 't-atif',
      sessionId: 'sess-atif',
      userContent: [
        { text: 'Look at this' },
        { media: { url: pngDataUrl, contentType: 'image/png' } },
      ],
      modelText: 'Looks good!',
    });
    mockedRunWithManager.mockImplementation(async (_root, fn) => {
      await fn({
        getTrace: vi.fn<any>().mockResolvedValue(trace),
        getMostRecentRuntime: vi.fn(() => ({ genkitVersion: 'nodejs/1.46.0' })),
      } as any);
    });

    await createCommand().parseAsync([
      'node',
      'trace:get',
      't-atif',
      '--trajectory',
      '--format',
      'atif',
    ]);

    const parsed = AtifTrajectorySchema.parse(
      JSON.parse((output.writeStdout as Mock).mock.calls[0][0] as string)
    );
    expect(parsed).toMatchObject({
      schema_version: ATIF_SCHEMA_VERSION,
      session_id: 'sess-atif',
      agent: { name: 'assistant', version: 'nodejs/1.46.0' },
      steps: [
        {
          step_id: 1,
          source: 'user',
          message: [
            { type: 'text', text: 'Look at this' },
            {
              type: 'image',
              source: { media_type: 'image/png', path: pngDataUrl },
            },
          ],
        },
        { step_id: 2, source: 'agent', message: 'Looks good!' },
      ],
    });
  });

  it('writes ATIF JSON and externalized sidecar media files when --format atif and --output are passed', async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'genkit-trace-atif-'));
    const outFile = path.join(tmpDir, 'export', 'run.atif.json');
    const pngBytes = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
    const pngDataUrl = `data:image/png;base64,${pngBytes.toString('base64')}`;
    const trace = makeAgentTrace({
      traceId: 't-atif-out',
      userContent: [
        { text: 'Check image' },
        { media: { url: pngDataUrl, contentType: 'image/png' } },
      ],
      modelText: 'Checked.',
    });
    mockedRunWithManager.mockImplementation(async (_root, fn) => {
      await fn({ getTrace: vi.fn<any>().mockResolvedValue(trace) } as any);
    });

    await createCommand().parseAsync([
      'node',
      'trace:get',
      't-atif-out',
      '--trajectory',
      '--format',
      'atif',
      '--output',
      outFile,
    ]);

    expect(output.writeStdout).not.toHaveBeenCalled();
    expect(output.writeStderr).toHaveBeenCalledWith(
      `Wrote ATIF trajectory to ${outFile} (with 1 media file)`
    );
    const written = AtifTrajectorySchema.parse(
      JSON.parse(await fs.readFile(outFile, 'utf-8'))
    );
    const imagePart = (written.steps[0].message as any[])[1];
    expect(imagePart.source.path).toMatch(/^images\/[0-9a-f]{64}\.png$/);
    const sidecarPath = path.join(path.dirname(outFile), imagePart.source.path);
    expect(await fs.readFile(sidecarPath)).toEqual(pngBytes);
  });
});
