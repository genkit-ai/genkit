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

import type { TraceQueryFilter } from '@genkit-ai/tools-common';
import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  parsePositiveInt,
  parseTraceStatus,
} from '../../utils/option-parsers.js';
import {
  addJsonOutputOption,
  formatIsoTimestamp,
  formatTable,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';
import { summarizeTrace } from '../../utils/trace-formatter.js';

export const TRACE_LIST_JSON_FIELDS = [
  'traceId',
  'sessionId',
  'displayName',
  'type',
  'status',
  'startTime',
  'endTime',
  'durationMs',
  'input',
  'output',
] as const;

const MAX_INPUT_PREVIEW_LENGTH = 60;

function formatInputPreview(
  val: unknown,
  maxLen = MAX_INPUT_PREVIEW_LENGTH
): string {
  if (val === undefined) return '';
  let str: string;
  if (typeof val === 'string') {
    str = val;
  } else {
    try {
      str = JSON.stringify(val) ?? '';
    } catch {
      str = '[Object]';
    }
  }
  const singleLine = str.replace(/[\r\n]+/g, ' ').trim();
  return singleLine.length > maxLen
    ? `${singleLine.slice(0, maxLen - 3)}...`
    : singleLine;
}

export interface TraceListOptions extends JsonOutputOptions {
  limit: number;
  status?: number;
  type?: string;
  name?: string;
  sessionId?: string;
  continuationToken?: string;
}

/**
 * Command to list traces. By default, traces are returned in reverse
 * chronological order.
 */
export const traceList = addJsonOutputOption(
  new Command('list')
    .description('List recorded traces')
    .option(
      '-l, --limit <number>',
      'Limit the number of returned traces',
      parsePositiveInt,
      15
    )
    .option('--status <status>', 'Filter by root span status', parseTraceStatus)
    .option('--type <type>', 'Filter by root span type')
    .option('--name <name>', 'Filter by root span name')
    .option('--session-id <sessionId>', 'Filter by agent session ID')
    .option(
      '--continuation-token <token>',
      'Continuation token for pagination'
    ),
  TRACE_LIST_JSON_FIELDS
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit trace list --limit 10',
      '$ genkit trace list --status error --name myFlow',
      '$ genkit trace list --json --fields traceId,displayName,status',
    ])
  )
  .action(async (options: TraceListOptions) => {
    const projectRoot = await findProjectRoot();

    const runAction = async (manager: BaseRuntimeManager) => {
      try {
        const eqFilter: Record<string, (string | number)[]> = {};
        if (options.status !== undefined) {
          eqFilter['status'] = [options.status];
        }
        if (options.type) {
          eqFilter['type'] = [options.type];
        }
        if (options.name) {
          eqFilter['name'] = [options.name];
        }
        if (options.sessionId) {
          eqFilter['sessionId'] = [options.sessionId];
        }

        const filter: TraceQueryFilter = {
          eq: Object.keys(eqFilter).length > 0 ? eqFilter : undefined,
          neq: { 'genkitx:ignore-trace': ['true'] },
        };

        const listRequest = {
          limit: options.limit,
          continuationToken: options.continuationToken,
          filter,
        };

        const response = await manager.listTraces(listRequest);

        if (!response || !response.traces || response.traces.length === 0) {
          if (options.json) {
            writeJsonOutput([], options);
          } else {
            writeStderr('No traces found.');
          }
          return;
        }

        const summaries = response.traces.map(summarizeTrace);

        if (options.json) {
          writeJsonOutput(summaries, options);
          if (response.continuationToken) {
            writeStderr(
              `To get the next page, use: --continuation-token ${response.continuationToken}`
            );
          }
          return;
        }

        const table = formatTable(
          [
            'TIME',
            'ID',
            'TYPE',
            'NAME',
            'STATUS',
            'DURATION',
            'SESSION',
            'INPUT',
          ],
          summaries.map((summary) => [
            formatIsoTimestamp(
              summary.startTime && summary.startTime > 0
                ? summary.startTime
                : undefined
            ),
            summary.traceId,
            summary.type || '-',
            summary.displayName || '-',
            summary.status || '-',
            summary.durationMs !== undefined ? `${summary.durationMs}ms` : '-',
            summary.sessionId ?? '-',
            formatInputPreview(summary.input),
          ])
        );
        writeStdout(table);

        const footerLines: string[] = [];
        if (response.continuationToken) {
          footerLines.push(
            `To get the next page, use: --continuation-token ${response.continuationToken}`
          );
        }
        footerLines.push(
          'Tip: Use "genkit trace view <traceId>" to view full trace details.'
        );
        writeStderr(`\n${footerLines.join('\n')}`);
      } catch (e) {
        logger.error(`Error listing traces: ${String(e)}`);
        process.exitCode = 1;
      }
    };

    await runWithManager(projectRoot, runAction, { telemetry: true });
  });
