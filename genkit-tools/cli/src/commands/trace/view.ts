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
  extractSessionIdFromTrace,
  findProjectRoot,
  logger,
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
  cleanTraceJson,
  formatTraceTree,
} from '../../utils/trace-formatter.js';

export const TRACE_VIEW_JSON_FIELDS = [
  'traceId',
  'sessionId',
  'displayName',
  'startTime',
  'endTime',
  'spans',
] as const;

/**
 * Options for the `trace view` CLI command.
 */
export interface TraceViewOptions extends JsonOutputOptions {
  /** If true, preserves raw base64 data instead of sanitizing them with placeholders. */
  keepBase64?: boolean;
}

/** Command to view a trace by ID. */
export const traceView = addJsonOutputOption(
  new Command('view')
    .description('View a trace by ID')
    .argument('<traceId>', 'ID of the trace to view'),
  TRACE_VIEW_JSON_FIELDS
)
  .option('--keep-base64', 'Do not strip base64 data URLs in output')
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit trace view <traceId>',
      '$ genkit trace view <traceId> --json',
      '$ genkit trace view <traceId> --json --fields traceId,displayName',
    ])
  )
  .action(async (traceId: string, options: TraceViewOptions) => {
    const projectRoot = await findProjectRoot();

    const runAction = async (manager: BaseRuntimeManager) => {
      try {
        const response = await manager.getTrace({ traceId });
        if (!response) {
          logger.error(`Trace with ID '${traceId}' not found.`);
          process.exitCode = 1;
          return;
        }

        const sessionId = extractSessionIdFromTrace(response);
        const keepBase64 = !!options.keepBase64;
        const processedTrace = cleanTraceJson(response, keepBase64);

        if (options.json) {
          writeJsonOutput(
            sessionId ? { ...processedTrace, sessionId } : processedTrace,
            options
          );
        } else {
          writeStderr(
            yellow(
              'Hint: pass `--json` flag to get trace data in JSON format\n'
            )
          );
          writeStdout(formatTraceTree(processedTrace, sessionId));
        }
      } catch (e) {
        logger.error(`Error retrieving trace: ${String(e)}`);
        process.exitCode = 1;
      }
    };

    await runWithManager(projectRoot, runAction, { telemetry: true });
  });
