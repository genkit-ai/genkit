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
import { traceView } from '../../../src/commands/trace/view.js';
import { setupCliCommand } from '../../fixtures/cli-command.js';
import { makeSpan, makeTrace } from '../../fixtures/trace.js';

const SAMPLE_PNG_DATA_URL =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

describe('trace view command', () => {
  it('views and prints trace details in tree format by default', async () => {
    const cli = setupCliCommand(traceView, {
      manager: {
        getTrace: () => Promise.resolve(makeTrace({ traceId: 'test-id' })),
      },
    });

    await cli.run(['test-trace-id']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      expect.any(String),
      expect.any(Function),
      { telemetry: true }
    );
    expect(cli.stderr).toEqual([
      expect.stringContaining('Hint: pass `--json` flag'),
    ]);
    expect(cli.stdoutText).toContain('Trace ID: test-id');
  });

  it('prints trace in json format and sanitizes base64 when --json is specified', async () => {
    const cli = setupCliCommand(traceView);
    cli.manager.getTrace.mockResolvedValue(
      makeTrace(
        [
          makeSpan({
            spanId: 's1',
            attributes: {
              'genkit:input': '{"query":"hello"}',
              img: SAMPLE_PNG_DATA_URL,
            },
          }),
        ],
        { traceId: 'test-id' }
      )
    );

    await cli.run(['test-trace-id', '--json']);

    const parsed = cli.json();
    expect(parsed.spans.s1.attributes['genkit:input']).toEqual({
      query: 'hello',
    });
    expect(parsed.spans.s1.attributes.img).toContain('base64 data');
  });

  it('preserves base64 data when --keep-base64 is specified', async () => {
    const cli = setupCliCommand(traceView);
    cli.manager.getTrace.mockResolvedValue(
      makeTrace(
        [
          makeSpan({
            spanId: 's1',
            attributes: { img: SAMPLE_PNG_DATA_URL },
          }),
        ],
        { traceId: 'test-id' }
      )
    );

    await cli.run(['test-trace-id', '--json', '--keep-base64']);

    expect(cli.json().spans.s1.attributes.img).toBe(SAMPLE_PNG_DATA_URL);
  });

  it('handles trace not found', async () => {
    const cli = setupCliCommand(traceView);

    await cli.run(['missing-trace-id']);

    expect(cli.errors).toEqual(["Trace with ID 'missing-trace-id' not found."]);
    expect(cli.exitCode).toBe(1);
  });

  it('handles errors thrown by getTrace', async () => {
    const cli = setupCliCommand(traceView);
    const errorMsg = 'Failed to connect to telemetry server';
    cli.manager.getTrace.mockRejectedValue(new Error(errorMsg));

    await cli.run(['error-trace-id']);

    expect(cli.errors).toEqual([`Error retrieving trace: Error: ${errorMsg}`]);
    expect(cli.exitCode).toBe(1);
  });

  it('supports boolean --json placed before <traceId>', async () => {
    const cli = setupCliCommand(traceView, {
      manager: {
        getTrace: () => Promise.resolve(makeTrace({ traceId: 'test-id' })),
      },
    });

    await cli.run(['--json', 'test-trace-id']);

    expect(cli.json()).toEqual({ traceId: 'test-id', spans: {} });
    expect(cli.stderr).toHaveLength(0);
  });

  it('projects requested fields when --json --fields <fields> is specified', async () => {
    const cli = setupCliCommand(traceView);
    cli.manager.getTrace.mockResolvedValue(
      makeTrace({
        traceId: 'test-id',
        displayName: 'myFlow',
        startTime: 1000,
        endTime: 2000,
      })
    );

    await cli.run([
      'test-trace-id',
      '--json',
      '--fields',
      'traceId,displayName',
    ]);

    expect(cli.json()).toEqual({ traceId: 'test-id', displayName: 'myFlow' });
    expect(cli.stderr).toHaveLength(0);
  });

  it('prints Session in tree header when trace has a sessionId', async () => {
    const cli = setupCliCommand(traceView);
    cli.manager.getTrace.mockResolvedValue(
      makeTrace(
        [
          makeSpan({
            spanId: 'root',
            displayName: '/agent/assistant',
            attributes: { 'genkit:metadata:agent:sessionId': 'sess-abc' },
          }),
        ],
        { traceId: 'test-id', displayName: '/agent/assistant' }
      )
    );

    await cli.run(['test-id']);

    expect(cli.stdoutText.split('\n').slice(0, 3)).toEqual([
      'Trace ID: test-id',
      'Session:  sess-abc',
      'Name:     /agent/assistant',
    ]);
  });

  it('preserves long base64-shaped sessionId verbatim in tree header', async () => {
    const cli = setupCliCommand(traceView);
    const longSessionId = 'A'.repeat(100);
    cli.manager.getTrace.mockResolvedValue(
      makeTrace(
        [
          makeSpan({
            spanId: 'root',
            displayName: '/agent/assistant',
            attributes: { 'genkit:metadata:agent:sessionId': longSessionId },
          }),
        ],
        { traceId: 'test-id', displayName: '/agent/assistant' }
      )
    );

    await cli.run(['test-id']);

    expect(cli.stdoutText.split('\n').slice(0, 3)).toEqual([
      'Trace ID: test-id',
      `Session:  ${longSessionId}`,
      'Name:     /agent/assistant',
    ]);
  });

  it('includes sessionId in --json output when present on the trace', async () => {
    const cli = setupCliCommand(traceView);
    cli.manager.getTrace.mockResolvedValue(
      makeTrace(
        [
          makeSpan({
            spanId: 'root',
            displayName: '/agent/assistant',
            attributes: { 'genkit:metadata:agent:sessionId': 'sess-abc' },
          }),
        ],
        { traceId: 'test-id', displayName: '/agent/assistant' }
      )
    );

    await cli.run(['test-id', '--json', '--fields', 'traceId,sessionId']);

    expect(cli.json()).toEqual({ traceId: 'test-id', sessionId: 'sess-abc' });
  });

  it('rejects invalid --fields before starting manager', async () => {
    const cli = setupCliCommand(traceView);

    await expect(
      cli.run(['test-trace-id', '--json', '--fields', 'notAField'])
    ).rejects.toThrow(/Unknown JSON field: notAField/);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });
});
