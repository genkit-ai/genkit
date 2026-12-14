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
import { filterActions, toActionSummary } from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  addJsonOutputOption,
  formatTable,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

export const FLOW_LIST_JSON_FIELDS = ['key', 'name', 'description'] as const;

export type FlowListOptions = JsonOutputOptions & RuntimeCommandOptions;

/** Command to list registered Genkit flows. */
export const flowList = addRuntimeCommandOptions(
  addJsonOutputOption(
    new Command('list')
      .usage('[flags] [-- <command...>]')
      .description('List registered flows'),
    FLOW_LIST_JSON_FIELDS
  )
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit flow list',
      '$ genkit flow list --json --fields name,description',
      '$ genkit flow list -- go run .',
    ])
  )
  .action(async (options: FlowListOptions, cmd: Command) => {
    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const flows = filterActions(actionsMap, { type: 'flow' }).map((a) => {
          const summary = toActionSummary(a);
          return {
            key: summary.key,
            name: summary.name,
            ...(summary.description
              ? { description: summary.description }
              : {}),
          };
        });

        if (flows.length === 0) {
          if (options.json) {
            writeJsonOutput([], options);
          } else {
            writeStderr('No flows found.');
          }
          return;
        }

        if (options.json) {
          writeJsonOutput(flows, options);
          return;
        }

        const table = formatTable(
          ['NAME', 'DESCRIPTION'],
          flows.map((f) => [f.name, f.description ?? ''])
        );
        writeStdout(table);
        writeStderr(
          `\nTip: Use "genkit flow view <name>" to inspect a flow's schemas.`
        );
      },
      { runtimeCommand, auth: options.experimentalAuth, telemetry: false }
    );
  });
