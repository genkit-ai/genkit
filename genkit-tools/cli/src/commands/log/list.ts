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

import type { LogQueryFilter } from '@genkit-ai/tools-common';
import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import { parsePositiveInt } from '../../utils/option-parsers.js';
import {
  addJsonOutputOption,
  formatIsoTimestamp,
  formatTable,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

export const LOG_LIST_JSON_FIELDS = [
  'logId',
  'traceId',
  'spanId',
  'timestamp',
  'severityNumber',
  'severityText',
  'body',
  'attributes',
  'instrumentationLibrary',
] as const;

export interface LogListOptions extends JsonOutputOptions {
  limit: number;
  traceId?: string;
  spanId?: string;
  severity?: string;
  continuationToken?: string;
}

/**
 * Command to list logs. By default, logs are returned in reverse
 * chronological order.
 */
export const logList = addJsonOutputOption(
  new Command('list')
    .description('List logs in reverse chronological order')
    .option(
      '-l, --limit <number>',
      'Limit the number of returned logs',
      parsePositiveInt,
      15
    )
    .option('--trace-id <id>', 'Filter by trace ID')
    .option('--span-id <id>', 'Filter by span ID')
    .option(
      '--severity <level>',
      'Filter to logs at this severity level and higher (e.g., info, warn, error)'
    ),
  LOG_LIST_JSON_FIELDS
)
  .option('--continuation-token <token>', 'Continuation token for pagination')
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit log list --limit 20',
      '$ genkit log list --trace-id <traceId> --severity warn',
      '$ genkit log list --trace-id <traceId> --json --fields timestamp,severityText,body',
    ])
  )
  .action(async (options: LogListOptions) => {
    const projectRoot = await findProjectRoot();

    const runAction = async (manager: BaseRuntimeManager) => {
      try {
        const filter: LogQueryFilter = {};
        if (options.traceId) {
          filter.traceId = options.traceId;
        }
        if (options.spanId) {
          filter.spanId = options.spanId;
        }
        if (options.severity) {
          const severities: Record<string, number> = {
            trace: 1,
            debug: 5,
            info: 9,
            warn: 13,
            error: 17,
            fatal: 21,
          };
          const num = severities[options.severity.toLowerCase()];
          if (num !== undefined) {
            filter.severityNumber = num;
          } else {
            // Fallback for custom severity texts
            filter.severityText = options.severity;
          }
        }

        const listRequest = {
          limit: options.limit,
          continuationToken: options.continuationToken,
          filter: Object.keys(filter).length > 0 ? filter : undefined,
        };

        const response = await manager.listLogs(listRequest);

        if (!response || !response.logs || response.logs.length === 0) {
          if (options.json) {
            writeJsonOutput([], options);
          } else {
            writeStderr('No logs found.');
          }
          return;
        }

        const logs = response.logs;

        if (options.json) {
          writeJsonOutput(logs, options);
        } else {
          const table = formatTable(
            ['TIME', 'SEVERITY', 'TRACE ID', 'MESSAGE'],
            logs.map((log) => [
              formatIsoTimestamp(log.timestamp),
              log.severityText || '-',
              log.traceId || '-',
              formatLogMessage(log.body, log.attributes),
            ])
          );
          writeStdout(table);
        }

        if (response.continuationToken) {
          const prefix = options.json ? '' : '\n';
          writeStderr(
            `${prefix}To get the next page, use: --continuation-token ${response.continuationToken}`
          );
        }
      } catch (e) {
        logger.error(`Error listing logs: ${String(e)}`);
        process.exitCode = 1;
      }
    };

    await runWithManager(projectRoot, runAction, { telemetry: true });
  });

function formatLogMessage(
  body: unknown,
  attributes: Record<string, unknown> | undefined
): string {
  const message = formatBody(body);
  const attrs = formatAttributes(attributes);
  if (message && attrs) {
    return `${message}  ${attrs}`;
  }
  return message || attrs;
}

function sanitizeInline(value: string): string {
  return value.replace(/[\r\n\t]+/g, ' ').trim();
}

function formatBody(value: unknown): string {
  if (value === undefined || value === null) return '';
  let strValue: string;
  if (
    typeof value === 'string' ||
    typeof value === 'number' ||
    typeof value === 'boolean' ||
    typeof value === 'bigint'
  ) {
    strValue = String(value);
  } else {
    try {
      strValue = JSON.stringify(value) ?? '[Object]';
    } catch {
      strValue = '[Object]';
    }
  }

  return sanitizeInline(strValue);
}

function formatAttributes(
  attributes: Record<string, unknown> | undefined
): string {
  if (!attributes || Object.keys(attributes).length === 0) return '';
  return Object.entries(attributes)
    .map(([key, value]) => {
      let strValue: string;
      if (typeof value === 'object' && value !== null) {
        try {
          strValue = JSON.stringify(value);
        } catch {
          strValue = '[Object]';
        }
      } else {
        strValue = String(value);
      }
      return `${key}=${sanitizeInline(strValue)}`;
    })
    .join(' ');
}
