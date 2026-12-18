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
import {
  findProjectRoot,
  logger,
  sanitizeBase64DataUrls,
} from '@genkit-ai/tools-common/utils';
import { yellow } from 'colorette';
import { Command } from 'commander';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  addJsonOutputOption,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';
import {
  formatTrajectoryDetail,
  loadTrajectoryBundle,
} from '../../utils/trajectory.js';
import {
  addTrajectoryTargetOptions,
  getTrajectoryTarget,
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
  /** If true, disables text and tool payload truncation in human-readable output. */
  full?: boolean;
  /** If true, preserves raw base64 data URLs in output. */
  keepBase64?: boolean;
}

/** Command to view a trajectory extracted from a recorded trace or session. */
export const trajectoryView = addJsonOutputOption(
  addTrajectoryTargetOptions(
    new Command('view').description(
      'View a trajectory extracted from a recorded trace or session'
    )
  ),
  TRAJECTORY_VIEW_JSON_FIELDS
)
  .option('--full', 'Show complete text and tool payloads without truncation')
  .option('--keep-base64', 'Do not strip base64 data URLs in output')
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit trajectory view <traceId>',
      '$ genkit trajectory view <traceId> --full',
      '$ genkit trajectory view <traceId> --session',
      '$ genkit trajectory view --session <sessionId>',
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

          if (options.json) {
            const outputPayload = options.keepBase64
              ? loaded.bundle
              : sanitizeBase64DataUrls(loaded.bundle, false);
            writeJsonOutput(outputPayload, options);
          } else {
            let omittedContent = false;
            let omittedBase64 = false;
            const formatted = formatTrajectoryDetail(loaded.bundle, {
              full: options.full,
              keepBase64: options.keepBase64,
              onOmitted: () => {
                omittedContent = true;
              },
              onOmittedBase64: () => {
                omittedBase64 = true;
              },
            });
            writeStdout(formatted);
            if (omittedContent && omittedBase64) {
              writeStderr(
                yellow(
                  'Hint: some content was omitted — pass --full for complete text, --keep-base64 for raw media'
                )
              );
            } else if (omittedContent) {
              writeStderr(
                yellow(
                  'Hint: some content was omitted — pass --full for complete text'
                )
              );
            } else if (omittedBase64) {
              writeStderr(
                yellow(
                  'Hint: base64 media was omitted — pass --keep-base64 for raw data URLs'
                )
              );
            }
            if (
              target.kind === 'trace' &&
              !target.expandSession &&
              loaded.bundle.sessionId
            ) {
              writeStderr(
                yellow(
                  'Hint: trace belongs to a session — pass --session for all turns'
                )
              );
            }
          }
        } catch (e) {
          logger.error(`Error retrieving trajectory: ${String(e)}`);
          process.exitCode = 1;
        }
      };

      await runWithManager(projectRoot, runAction, { telemetry: true });
    }
  );
