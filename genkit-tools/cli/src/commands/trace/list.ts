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
import {
  findProjectRoot,
  logger,
  parseSpanJson,
  stackTraceSpans,
} from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  parsePositiveInt,
  parseTraceStatus,
} from '../../utils/option-parsers.js';
import {
  addJsonOutputOption,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

export const TRACE_LIST_JSON_FIELDS = [
  'traceId',
  'displayName',
  'type',
  'status',
  'startTime',
  'endTime',
  'durationMs',
  'input',
  'output',
] as const;

function formatTruncated(val: unknown, maxLen = 100): string {
  if (val === undefined) return '';
  const parsed = typeof val === 'string' ? val : JSON.stringify(val);
  return parsed.length > maxLen
    ? parsed.substring(0, maxLen - 3) + '...'
    : parsed;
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

        if (options.json) {
          const summaries = response.traces.map((trace) => {
            const rootSpan = stackTraceSpans(trace);
            const attrs = rootSpan?.attributes || {};
            const status =
              (attrs['genkit:state'] as string | undefined) ||
              (rootSpan?.status?.code !== undefined
                ? String(rootSpan.status.code)
                : undefined);
            const type =
              (attrs['genkit:metadata:subtype'] as string | undefined) ||
              (attrs['genkit:type'] as string | undefined);
            const durationMs =
              typeof trace.startTime === 'number' &&
              typeof trace.endTime === 'number' &&
              trace.startTime > 0 &&
              trace.endTime >= trace.startTime
                ? trace.endTime - trace.startTime
                : undefined;

            return {
              traceId: trace.traceId,
              displayName: trace.displayName,
              type,
              status,
              startTime: trace.startTime,
              endTime: trace.endTime,
              durationMs,
              input: parseSpanJson(attrs['genkit:input']),
              output: parseSpanJson(attrs['genkit:output']),
            };
          });
          writeJsonOutput(summaries, options);
          if (response.continuationToken) {
            writeStderr(
              `To get the next page, use: --continuation-token ${response.continuationToken}`
            );
          }
          return;
        }

        writeStderr(
          `Found ${response.traces.length} trace${response.traces.length === 1 ? '' : 's'}:\n`
        );

        response.traces.forEach((trace) => {
          let duration = 'unknown';
          let time = 'unknown';
          if (trace.startTime) {
            time = new Date(trace.startTime).toLocaleString();
            if (trace.endTime) {
              duration = `${trace.endTime - trace.startTime}ms`;
            }
          }

          let status = 'unknown';
          let type = 'unknown';
          let inputStr = '';
          let outputStr = '';

          const rootSpan = stackTraceSpans(trace);
          if (rootSpan) {
            const attrs = rootSpan.attributes || {};
            status =
              (attrs['genkit:state'] as string) ||
              (rootSpan.status?.code !== undefined
                ? String(rootSpan.status.code)
                : 'unknown');
            type =
              (attrs['genkit:metadata:subtype'] as string) ||
              (attrs['genkit:type'] as string) ||
              'unknown';

            inputStr = formatTruncated(attrs['genkit:input']);
            outputStr = formatTruncated(attrs['genkit:output']);
          }

          writeStdout(`ID:       ${trace.traceId}`);
          writeStdout(`Type:     ${type}`);
          writeStdout(`Name:     ${trace.displayName || 'unknown'}`);
          writeStdout(`Status:   ${status}`);
          writeStdout(`Time:     ${time}`);
          writeStdout(`Duration: ${duration}`);
          if (inputStr) writeStdout(`Input:    ${inputStr}`);
          if (outputStr) writeStdout(`Output:   ${outputStr}`);

          writeStdout('---');
        });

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

    await runWithManager(projectRoot, runAction);
  });
