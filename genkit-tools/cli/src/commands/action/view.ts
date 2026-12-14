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
import { Command } from 'commander';
import {
  addActionViewOptions,
  formatActionDetail,
  parseRuntimeCommandArgs,
  type ActionViewOptions,
} from '../../utils/action-cli.js';
import {
  ACTION_VIEW_JSON_FIELDS,
  compactViewJson,
  findActionByKey,
  normalizeActionKey,
  parseActionKey,
  toActionDetail,
} from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import { writeJsonOutput } from '../../utils/output-format.js';
import { writeStdout } from '../../utils/output.js';

export { ACTION_VIEW_JSON_FIELDS, type ActionViewOptions };

const ACTION_VIEW_SCHEMA_FIELDS = [
  'inputSchema',
  'outputSchema',
  'metadata',
] as const;

/** Command to inspect a registered action's metadata and input/output schemas. */
export const actionView = addActionViewOptions(
  new Command('view')
    .usage('[flags] <key> [-- <command...>]')
    .description('View metadata and schemas for a registered action')
    .argument('<key>', 'Action key to inspect (e.g. /flow/myFlow)'),
  ACTION_VIEW_JSON_FIELDS
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit action view /flow/myFlow',
      '$ genkit action view /tool/getWeather --json',
      '$ genkit action view /flow/myFlow --json --fields key,inputSchema,outputSchema',
      '$ genkit action view /tool/getWeather -- npm start',
    ])
  )
  .action(async (key: string, options: ActionViewOptions, cmd: Command) => {
    const normalizedKey = normalizeActionKey(key);
    if (!parseActionKey(normalizedKey).type) {
      logger.error(
        `Invalid action key '${key}'. Action keys must be in the format '/<type>/<name>' (e.g. '/flow/myFlow').`
      );
      process.exitCode = 1;
      return;
    }

    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const action = findActionByKey(actionsMap, normalizedKey);

        if (!action) {
          logger.error(`Action '${normalizedKey}' not found.`);
          process.exitCode = 1;
          return;
        }

        const detail = toActionDetail(action);
        if (options.json) {
          writeJsonOutput(
            compactViewJson(detail, ACTION_VIEW_SCHEMA_FIELDS, options),
            options
          );
          return;
        }

        writeStdout(formatActionDetail(detail, [], { full: options.full }));
      },
      {
        runtimeCommand,
        waitForActionKeys: [normalizedKey],
        auth: options.experimentalAuth,
        telemetry: false,
      }
    );
  });
