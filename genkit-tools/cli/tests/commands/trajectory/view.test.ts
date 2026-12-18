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
import { trajectoryView } from '../../../src/commands/trajectory/view.js';
import { setupCliCommand } from '../../fixtures/cli-command.js';
import { SAMPLE_PNG_DATA_URL, makeAgentTrace } from '../../fixtures/trace.js';

describe('trajectory view command', () => {
  it('prints human-readable trajectory detail with session hint when trace has a sessionId', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({ traceId: 't1', sessionId: 'sess-1' });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t1']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      expect.any(String),
      expect.any(Function),
      { telemetry: true }
    );
    expect(cli.stderr).toEqual([
      expect.stringContaining(
        'Hint: trace belongs to a session — pass --session for all turns'
      ),
    ]);
    expect(cli.stderr[0]).not.toMatch(/\n$/);
    expect(cli.stdoutText).toBe(
      [
        'Trajectory ID: t1',
        'Session:       sess-1',
        'Agent:         assistant',
        'Status:        success',
        'Duration:      1000ms',
        'Steps:         2',
        '',
        'Steps:',
        '',
        '1. [user]',
        '   Hi',
        '',
        '2. [agent] (googleai/gemini-flash-latest, 980ms)',
        '   Hello!',
      ].join('\n')
    );
  });

  it('leaves stderr empty when nothing is omitted and trace has no sessionId', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({ traceId: 't1' });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t1']);

    expect(cli.stderr).toEqual([]);
    expect(cli.stdoutText).toContain('Trajectory ID: t1');
  });

  it('prints a single combined omission hint when both text and base64 media are omitted', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({
      traceId: 't-omit',
      userContent: [
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
      modelText: 'Detailed agent response. '.repeat(12).trim(),
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-omit']);

    expect(cli.stderr).toEqual([
      expect.stringContaining(
        'Hint: some content was omitted — pass --full for complete text, --keep-base64 for raw media'
      ),
    ]);
    expect(cli.stdoutText).toContain(
      '[Media: image/png data:image/png;base64,<omitted: 72 B>]'
    );
  });

  it('prints only the text omission hint when text is truncated without base64 media', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({
      traceId: 't-text-omit',
      modelText: 'Detailed agent response. '.repeat(12).trim(),
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-text-omit']);

    expect(cli.stderr).toEqual([
      expect.stringContaining(
        'Hint: some content was omitted — pass --full for complete text'
      ),
    ]);
  });

  it('shows complete text when --full is passed and hints only for omitted base64 media', async () => {
    const cli = setupCliCommand(trajectoryView);
    const longReply = 'Detailed agent response. '.repeat(12).trim();
    const trace = makeAgentTrace({
      traceId: 't-full',
      userContent: [
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
      modelText: longReply,
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-full', '--full']);

    expect(cli.stdoutText).toContain(longReply);
    expect(cli.stdoutText).toContain(
      '[Media: image/png data:image/png;base64,<omitted: 72 B>]'
    );
    expect(cli.stderr).toEqual([
      expect.stringContaining(
        'Hint: base64 media was omitted — pass --keep-base64 for raw data URLs'
      ),
    ]);
  });

  it('outputs a TrajectoryBundle JSON when --json is specified', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({ traceId: 't1', sessionId: 'sess-1' });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t1', '--json']);

    expect(cli.stderr).toEqual([]);
    expect(cli.json()).toMatchObject({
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

  it('projects requested fields when --json --fields is specified', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({
      traceId: 't1',
      sessionId: 'sess-1',
      userContent: [
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t1', '--json', '--fields', 'rootTrajectoryId,sessionId']);

    expect(cli.json()).toEqual({
      rootTrajectoryId: 't1',
      sessionId: 'sess-1',
    });
    expect(cli.stderr).toEqual([]);
  });

  it('strips inline base64 data URLs by default in --json mode without stderr hints', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({
      traceId: 't-img',
      userContent: [
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-img', '--json']);

    expect(cli.json().trajectories['t-img'].steps[0].content[0].media.url).toBe(
      'data:image/png;base64,<omitted: 72 B>'
    );
    expect(cli.stderr).toEqual([]);
  });

  it('preserves inline base64 data URLs when --keep-base64 is passed', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace = makeAgentTrace({
      traceId: 't-img',
      userContent: [
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-img', '--json', '--keep-base64']);

    expect(cli.json().trajectories['t-img'].steps[0].content[0].media.url).toBe(
      SAMPLE_PNG_DATA_URL
    );
  });

  it('preserves long base64-shaped trace and session IDs verbatim when sanitizing', async () => {
    const cli = setupCliCommand(trajectoryView);
    const longTraceId = 'A'.repeat(100);
    const longSessionId = 'B'.repeat(100);
    const trace = makeAgentTrace({
      traceId: longTraceId,
      sessionId: longSessionId,
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run([longTraceId]);

    expect(cli.stdoutText.split('\n').slice(0, 2)).toEqual([
      `Trajectory ID: ${longTraceId}`,
      `Session:       ${longSessionId}`,
    ]);
  });

  it('supports direct --session <sessionId> lookup', async () => {
    const cli = setupCliCommand(trajectoryView);
    const trace1 = makeAgentTrace({
      traceId: 't1',
      sessionId: 'sess-direct',
      userText: 'Turn 1',
      modelText: 'Reply 1',
      startTime: 1000,
      endTime: 1200,
    });
    const trace2 = makeAgentTrace({
      traceId: 't2',
      sessionId: 'sess-direct',
      userText: 'Turn 2',
      modelText: 'Reply 2',
      startTime: 2000,
      endTime: 2200,
    });
    cli.manager.listTraces.mockResolvedValue({ traces: [trace1, trace2] });
    cli.manager.getTrace.mockImplementation(async ({ traceId }) =>
      traceId === 't1' ? trace1 : traceId === 't2' ? trace2 : undefined
    );

    await cli.run(['--session', 'sess-direct', '--json']);

    expect(cli.json()).toMatchObject({
      sessionId: 'sess-direct',
      trajectories: {
        t1: {
          steps: [
            { source: 'user', content: [{ text: 'Turn 1' }] },
            { source: 'agent', content: [{ text: 'Reply 1' }] },
            { source: 'user', content: [{ text: 'Turn 2' }] },
            { source: 'agent', content: [{ text: 'Reply 2' }] },
          ],
        },
      },
    });
  });

  it('rejects invalid target arguments before starting manager', async () => {
    const cli = setupCliCommand(trajectoryView);

    await expect(cli.run([])).rejects.toThrow(
      /error: Provide a <traceId> or --session <sessionId>\./
    );
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('rejects --fields without --json before starting manager', async () => {
    const cli = setupCliCommand(trajectoryView);

    await expect(
      cli.run(['t1', '--fields', 'rootTrajectoryId'])
    ).rejects.toThrow(/cannot use `--fields` without `--json`/);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('rejects unknown --fields before starting manager', async () => {
    const cli = setupCliCommand(trajectoryView);

    await expect(
      cli.run(['t1', '--json', '--fields', 'unknownField'])
    ).rejects.toThrow(/Unknown JSON field: unknownField/);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('reports an error when the trace is not found', async () => {
    const cli = setupCliCommand(trajectoryView);

    await cli.run(['missing-id']);

    expect(cli.errors).toEqual(["Trace with ID 'missing-id' not found."]);
    expect(cli.exitCode).toBe(1);
  });

  it('logs an error when manager fails', async () => {
    const cli = setupCliCommand(trajectoryView);
    cli.manager.getTrace.mockRejectedValue(new Error('Network error'));

    await cli.run(['err-id']);

    expect(cli.errors).toEqual([
      'Error retrieving trajectory: Error: Network error',
    ]);
    expect(cli.exitCode).toBe(1);
  });
});
