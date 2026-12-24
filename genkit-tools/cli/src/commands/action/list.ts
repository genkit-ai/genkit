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
import { findProjectRoot } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import {
  addRuntimeCommandOptions,
  parseRuntimeCommandArgs,
  type RuntimeCommandOptions,
} from '../../utils/action-cli.js';
import {
  ACTION_LIST_JSON_FIELDS,
  filterActions,
  toActionSummary,
} from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  addJsonOutputOption,
  formatTable,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

export { ACTION_LIST_JSON_FIELDS };

export interface ActionListOptions
  extends JsonOutputOptions, RuntimeCommandOptions {
  type?: string;
}

/** Command to list all registered Genkit actions. */
export const actionList = addRuntimeCommandOptions(
  addJsonOutputOption(
    new Command('list')
      .usage('[flags] [-- <command...>]')
      .description('List registered actions')
      .option(
        '--type <type>',
        'Filter by action type (e.g. flow, model, agent, tool, prompt, embedder)'
      ),
    ACTION_LIST_JSON_FIELDS
  )
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit action list',
      '$ genkit action list --type tool',
      '$ genkit action list --json --fields key,type,name',
      '$ genkit action list --type tool -- npm start',
    ])
  )
  .action(async (options: ActionListOptions, cmd: Command) => {
    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const filtered = filterActions(actionsMap, { type: options.type });
        const summaries = filtered.map(toActionSummary);

        if (summaries.length === 0) {
          if (options.json) {
            writeJsonOutput([], options);
          } else {
            writeStderr(
              options.type
                ? `No actions found for type '${options.type}'.`
                : 'No actions found.'
            );
          }
          return;
        }

        if (options.json) {
          writeJsonOutput(summaries, options);
          return;
        }

        const table = formatTable(
          ['KEY', 'TYPE', 'DESCRIPTION'],
          summaries.map((s) => [s.key, s.type, s.description ?? ''])
        );
        writeStdout(table);
        writeStderr(
          `\nTip: Use "genkit action view <key>" to inspect an action's schemas.`
        );
      },
      { runtimeCommand, auth: options.experimentalAuth, telemetry: false }
    );
  });
