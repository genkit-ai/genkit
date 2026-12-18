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

import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { yellow } from 'colorette';
import { Command } from 'commander';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  addJsonOutputOption,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { isStderrTTY, writeStderr, writeStdout } from '../../utils/output.js';
import {
  formatTrajectoryDetail,
  loadTrajectoryBundle,
} from '../../utils/trajectory.js';
import {
  addTrajectoryTargetOptions,
  getTrajectoryTarget,
  sanitizeTrajectoryBundle,
  type TrajectoryTargetOptions,
} from './shared.js';

export const TRAJECTORY_VIEW_JSON_FIELDS = [
  'rootTrajectoryId',
  'sessionId',
  'trajectories',
] as const;

/** Options for the `trajectory view` CLI command. */
export interface TrajectoryViewOptions
  extends JsonOutputOptions, TrajectoryTargetOptions {
  /** If true, preserves raw base64 data URLs in output. */
  keepBase64?: boolean;
}

/** Command to view an agent trajectory extracted from a trace or session. */
export const trajectoryView = addJsonOutputOption(
  addTrajectoryTargetOptions(
    new Command('view').description(
      'View an agent trajectory by trace ID or session ID'
    )
  ),
  TRAJECTORY_VIEW_JSON_FIELDS
)
  .option('--keep-base64', 'Do not strip base64 data URLs in output')
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit trajectory view <traceId>',
      '$ genkit trajectory view <traceId> --session',
      '$ genkit trajectory view --session <sessionId>',
      '$ genkit trajectory view <traceId> --json',
      '$ genkit trajectory view <traceId> --json --fields rootTrajectoryId,sessionId',
    ])
  )
  .action(
    async (traceId: string | undefined, options: TrajectoryViewOptions) => {
      const target = getTrajectoryTarget(traceId, options);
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

          const outputBundle = options.keepBase64
            ? loaded.bundle
            : sanitizeTrajectoryBundle(loaded.bundle);

          if (options.json) {
            writeJsonOutput(outputBundle, options);
          } else {
            if (isStderrTTY()) {
              writeStderr(
                yellow(
                  'Hint: pass `--json` flag to get trajectory data in JSON format'
                )
              );
            }
            writeStdout(formatTrajectoryDetail(outputBundle));
          }
        } catch (e) {
          logger.error(`Error retrieving trajectory: ${String(e)}`);
          process.exitCode = 1;
        }
      };

      await runWithManager(projectRoot, runAction, { telemetry: true });
    }
  );
