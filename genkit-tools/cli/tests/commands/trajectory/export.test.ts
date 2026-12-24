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
import * as fs from 'fs/promises';
import * as os from 'os';
import * as path from 'path';
import { describe, expect, it, onTestFinished } from 'vitest';
import { trajectoryExport } from '../../../src/commands/trajectory/export.js';
import { setupCliCommand } from '../../fixtures/cli-command.js';
import { SAMPLE_PNG_DATA_URL, makeAgentTrace } from '../../fixtures/trace.js';

async function createTempDir(prefix: string): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), prefix));
  onTestFinished(async () => {
    await fs.rm(dir, { recursive: true, force: true });
  });
  return dir;
}

describe('trajectory export command', () => {
  it('outputs valid ATIF v1.8 JSON to stdout by default with base64 sanitized', async () => {
    const cli = setupCliCommand(trajectoryExport);
    const trace = makeAgentTrace({
      traceId: 't-atif',
      sessionId: 'sess-atif',
      userContent: [
        { text: 'Look at this' },
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
      modelText: 'Looks good!',
    });
    cli.manager.getTrace.mockResolvedValue(trace);
    cli.manager.getMostRecentRuntime.mockReturnValue({
      genkitVersion: 'nodejs/1.46.0',
    });

    await cli.run(['t-atif']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      expect.any(String),
      expect.any(Function),
      { telemetry: true }
    );
    const parsed = AtifTrajectorySchema.parse(cli.json());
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
              source: {
                media_type: 'image/png',
                path: 'data:image/png;base64,<omitted: 72 B>',
              },
            },
          ],
        },
        { step_id: 2, source: 'agent', message: 'Looks good!' },
      ],
    });
  });

  it('preserves inline base64 data URLs on stdout when --keep-base64 is passed', async () => {
    const cli = setupCliCommand(trajectoryExport);
    const trace = makeAgentTrace({
      traceId: 't-atif-raw',
      userContent: [
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-atif-raw', '--keep-base64']);

    const parsed = AtifTrajectorySchema.parse(cli.json());
    expect(parsed.steps[0].message).toEqual([
      {
        type: 'image',
        source: { media_type: 'image/png', path: SAMPLE_PNG_DATA_URL },
      },
    ]);
  });

  it('preserves long base64-shaped session_id and trajectory_id verbatim on sanitized stdout', async () => {
    const cli = setupCliCommand(trajectoryExport);
    const longTraceId = 'A'.repeat(100);
    const longSessionId = 'B'.repeat(100);
    const trace = makeAgentTrace({
      traceId: longTraceId,
      sessionId: longSessionId,
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run([longTraceId]);

    const parsed = AtifTrajectorySchema.parse(cli.json());
    expect(parsed).toMatchObject({
      session_id: longSessionId,
      trajectory_id: longTraceId,
    });
  });

  it('writes trajectory.json and externalized sidecar media files into --out-dir', async () => {
    const cli = setupCliCommand(trajectoryExport);
    const tmpDir = await createTempDir('genkit-traj-export-');
    const outDir = path.join(tmpDir, 'export');
    const outFile = path.join(outDir, 'trajectory.json');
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
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-atif-out', '--out-dir', outDir]);

    expect(cli.stdout).toEqual([]);
    expect(cli.stderr).toEqual([
      `Wrote ATIF trajectory to ${outFile} (with 1 media file)`,
    ]);
    const written = AtifTrajectorySchema.parse(
      JSON.parse(await fs.readFile(outFile, 'utf-8'))
    );
    const imagePart = (written.steps[0].message as any[])[1];
    expect(imagePart.source.path).toMatch(/^images\/[0-9a-f]{64}\.png$/);
    const sidecarPath = path.join(outDir, imagePart.source.path);
    expect(await fs.readFile(sidecarPath)).toEqual(pngBytes);
  });

  it('writes only trajectory.json into --out-dir when no media is present', async () => {
    const cli = setupCliCommand(trajectoryExport);
    const tmpDir = await createTempDir('genkit-traj-text-only-');
    const outDir = path.join(tmpDir, 'export');
    const outFile = path.join(outDir, 'trajectory.json');
    const trace = makeAgentTrace({ traceId: 't-text-only' });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-text-only', '-o', `${outDir}/`]);

    expect(cli.stdout).toEqual([]);
    expect(cli.stderr).toEqual([`Wrote ATIF trajectory to ${outFile}`]);
    expect(await fs.readdir(outDir)).toEqual(['trajectory.json']);
  });

  it('keeps base64 data URLs inline without sidecar files when --keep-base64 is passed with --out-dir', async () => {
    const cli = setupCliCommand(trajectoryExport);
    const tmpDir = await createTempDir('genkit-traj-keep-b64-');
    const outDir = path.join(tmpDir, 'export');
    const outFile = path.join(outDir, 'trajectory.json');
    const trace = makeAgentTrace({
      traceId: 't-keep-b64',
      userContent: [
        { media: { url: SAMPLE_PNG_DATA_URL, contentType: 'image/png' } },
      ],
    });
    cli.manager.getTrace.mockResolvedValue(trace);

    await cli.run(['t-keep-b64', '--keep-base64', '-o', outDir]);

    expect(cli.stdout).toEqual([]);
    expect(cli.stderr).toEqual([`Wrote ATIF trajectory to ${outFile}`]);
    expect(await fs.readdir(outDir)).toEqual(['trajectory.json']);
    const written = AtifTrajectorySchema.parse(
      JSON.parse(await fs.readFile(outFile, 'utf-8'))
    );
    expect(written.steps[0].message).toEqual([
      {
        type: 'image',
        source: { media_type: 'image/png', path: SAMPLE_PNG_DATA_URL },
      },
    ]);
  });

  it('exports a session directly to ATIF when --session <sessionId> is passed', async () => {
    const cli = setupCliCommand(trajectoryExport);
    const trace1 = makeAgentTrace({
      traceId: 't1',
      sessionId: 'sess-atif-multi',
      userText: 'Step 1',
      modelText: 'Done 1',
      startTime: 1000,
      endTime: 1200,
    });
    const trace2 = makeAgentTrace({
      traceId: 't2',
      sessionId: 'sess-atif-multi',
      userText: 'Step 2',
      modelText: 'Done 2',
      startTime: 2000,
      endTime: 2200,
    });
    cli.manager.listTraces.mockResolvedValue({ traces: [trace1, trace2] });
    cli.manager.getTrace.mockImplementation(async ({ traceId }) =>
      traceId === 't1' ? trace1 : traceId === 't2' ? trace2 : undefined
    );

    await cli.run(['--session', 'sess-atif-multi']);

    const parsed = AtifTrajectorySchema.parse(cli.json());
    expect(parsed).toMatchObject({
      schema_version: ATIF_SCHEMA_VERSION,
      session_id: 'sess-atif-multi',
      steps: [
        { step_id: 1, source: 'user', message: 'Step 1' },
        { step_id: 2, source: 'agent', message: 'Done 1' },
        { step_id: 3, source: 'user', message: 'Step 2' },
        { step_id: 4, source: 'agent', message: 'Done 2' },
      ],
    });
  });

  it('rejects unsupported --format values before starting manager', async () => {
    const cli = setupCliCommand(trajectoryExport);

    await expect(cli.run(['t1', '--format', 'json'])).rejects.toThrow(
      /Allowed choices are atif\./
    );
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('rejects invalid target arguments before starting manager', async () => {
    const cli = setupCliCommand(trajectoryExport);

    await expect(cli.run([])).rejects.toThrow(
      /error: Provide a <traceId> or --session <sessionId>\./
    );
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it.each([
    { name: 'empty', value: '' },
    { name: 'whitespace-only', value: '   ' },
  ])(
    'rejects $name --out-dir value before starting manager',
    async ({ value }) => {
      const cli = setupCliCommand(trajectoryExport);

      await expect(cli.run(['t1', '--out-dir', value])).rejects.toThrow(
        /Must be a non-empty directory path\./
      );
      expect(cli.runWithManager).not.toHaveBeenCalled();
    }
  );

  it('logs an error when exporting fails', async () => {
    const cli = setupCliCommand(trajectoryExport);
    cli.manager.getTrace.mockRejectedValue(new Error('Disk full'));

    await cli.run(['t1']);

    expect(cli.errors).toEqual([
      'Error exporting trajectory: Error: Disk full',
    ]);
    expect(cli.exitCode).toBe(1);
  });
});
