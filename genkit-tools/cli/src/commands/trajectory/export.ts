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

import type { AtifMediaFile } from '@genkit-ai/tools-common';
import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import {
  findProjectRoot,
  logger,
  sanitizeBase64DataUrls,
  toAtifTrajectory,
} from '@genkit-ai/tools-common/utils';
import { Command, InvalidArgumentError, Option } from 'commander';
import * as fs from 'fs/promises';
import * as path from 'path';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import { writeStderr, writeStdout } from '../../utils/output.js';
import { loadTrajectoryBundle } from '../../utils/trajectory.js';
import {
  addTrajectoryTargetOptions,
  getTrajectoryTarget,
  type TrajectoryTargetOptions,
} from './shared.js';

/** Options for the `trajectory export` CLI command. */
export interface TrajectoryExportOptions extends TrajectoryTargetOptions {
  /** Export interchange format (currently `'atif'` for ATIF v1.8). */
  format: 'atif';
  /** Optional output directory for writing `trajectory.json` and sidecar media files. */
  outDir?: string;
  /** If true, keeps raw base64 data URLs inline instead of stripping on stdout or externalizing to sidecar files. */
  keepBase64?: boolean;
}

const ATIF_TRAJECTORY_FILENAME = 'trajectory.json';

async function writeAtifOutput(
  trajectoryJson: string,
  mediaFiles: AtifMediaFile[],
  outDir?: string
): Promise<void> {
  if (!outDir) {
    writeStdout(trajectoryJson);
    return;
  }
  const resolvedDir = path.resolve(outDir);
  await fs.mkdir(resolvedDir, { recursive: true });

  // Write sidecar media files before trajectory.json so a media write failure
  // never leaves an incomplete ATIF bundle on disk.
  for (const file of mediaFiles) {
    const mediaTarget = path.resolve(resolvedDir, file.path);
    const relative = path.relative(resolvedDir, mediaTarget);
    if (
      !relative ||
      relative === '.' ||
      relative === '..' ||
      relative.startsWith(`..${path.sep}`) ||
      path.isAbsolute(relative)
    ) {
      throw new Error(`Invalid ATIF media file path: '${file.path}'`);
    }
    await fs.mkdir(path.dirname(mediaTarget), { recursive: true });
    await fs.writeFile(mediaTarget, file.data);
  }

  await fs.writeFile(
    path.join(resolvedDir, ATIF_TRAJECTORY_FILENAME),
    trajectoryJson,
    'utf-8'
  );

  const mediaNote =
    mediaFiles.length > 0
      ? ` (with ${mediaFiles.length} media file${mediaFiles.length === 1 ? '' : 's'})`
      : '';
  writeStderr(
    `Wrote ATIF trajectory to ${path.join(outDir, ATIF_TRAJECTORY_FILENAME)}${mediaNote}`
  );
}

function parseOutDir(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) {
    throw new InvalidArgumentError('Must be a non-empty directory path.');
  }
  return trimmed;
}

/** Command to export a trajectory extracted from a recorded trace or session in ATIF v1.8 format. */
export const trajectoryExport = addTrajectoryTargetOptions(
  new Command('export').description(
    'Export a trajectory extracted from a recorded trace or session to ATIF v1.8'
  )
)
  .addOption(
    new Option('-f, --format <format>', 'Export format')
      .choices(['atif'])
      .default('atif')
  )
  .option(
    '-o, --out-dir <dir>',
    'Write trajectory.json and any externalized images/ or audio/ sidecar files into <dir>',
    parseOutDir
  )
  .option(
    '--keep-base64',
    'Keep base64 data URLs inline (do not strip on stdout or externalize to files)'
  )
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit trajectory export <traceId> -o ./out',
      '$ genkit trajectory export --session <sessionId> -o ./out',
      '$ genkit trajectory export <traceId>',
      '$ genkit trajectory export <traceId> --keep-base64 > trajectory.json',
    ])
  )
  .action(
    async (traceId: string | undefined, options: TrajectoryExportOptions) => {
      const target = getTrajectoryTarget(traceId, options);
      const outDir = options.outDir;

      const projectRoot = await findProjectRoot();

      const runAction = async (manager: BaseRuntimeManager) => {
        try {
          const loaded = await loadTrajectoryBundle(
            manager,
            target,
            writeStderr
          );
          if ('notFoundError' in loaded) {
            logger.error(loaded.notFoundError);
            process.exitCode = 1;
            return;
          }

          const agentVersion = manager.getMostRecentRuntime?.()?.genkitVersion;
          const { trajectory, mediaFiles } = toAtifTrajectory(loaded.bundle, {
            agentVersion,
            externalizeMedia: Boolean(outDir) && !options.keepBase64,
          });
          const outputPayload =
            outDir || options.keepBase64
              ? trajectory
              : sanitizeBase64DataUrls(trajectory, false);
          await writeAtifOutput(
            JSON.stringify(outputPayload, undefined, 2),
            mediaFiles,
            outDir
          );
        } catch (e) {
          logger.error(`Error exporting trajectory: ${String(e)}`);
          process.exitCode = 1;
        }
      };

      await runWithManager(projectRoot, runAction, { telemetry: true });
    }
  );
