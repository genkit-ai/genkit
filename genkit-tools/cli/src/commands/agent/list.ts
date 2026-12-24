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
import { extractAgentMetadata } from '../../utils/agent-metadata.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  addJsonOutputOption,
  formatTable,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

export const AGENT_LIST_JSON_FIELDS = [
  'key',
  'name',
  'description',
  'stateManagement',
  'abortable',
] as const;

export type AgentListOptions = JsonOutputOptions & RuntimeCommandOptions;

/** Command to list registered Genkit agents. */
export const agentList = addRuntimeCommandOptions(
  addJsonOutputOption(
    new Command('list')
      .usage('[flags] [-- <command...>]')
      .description('List registered agents'),
    AGENT_LIST_JSON_FIELDS
  )
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit agent list',
      '$ genkit agent list --json --fields name,stateManagement,description',
      '$ genkit agent list -- npm start',
    ])
  )
  .action(async (options: AgentListOptions, cmd: Command) => {
    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const agents = filterActions(actionsMap, { type: 'agent' }).map(
          (action) => {
            const summary = toActionSummary(action);
            const meta = extractAgentMetadata(action);
            return {
              key: summary.key,
              name: summary.name,
              ...(summary.description
                ? { description: summary.description }
                : {}),
              ...(meta.stateManagement
                ? { stateManagement: meta.stateManagement }
                : {}),
              ...(meta.abortable !== undefined
                ? { abortable: meta.abortable }
                : {}),
            };
          }
        );

        if (agents.length === 0) {
          if (options.json) {
            writeJsonOutput([], options);
          } else {
            writeStderr('No agents found.');
          }
          return;
        }

        if (options.json) {
          writeJsonOutput(agents, options);
          return;
        }

        const table = formatTable(
          ['NAME', 'STATE', 'ABORTABLE', 'DESCRIPTION'],
          agents.map((a) => [
            a.name,
            a.stateManagement ?? '-',
            a.abortable === undefined ? '-' : a.abortable ? 'yes' : 'no',
            a.description ?? '',
          ])
        );
        writeStdout(table);
        writeStderr(
          `\nTip: Use "genkit agent view <name>" to inspect an agent's metadata and state schema.`
        );
      },
      { runtimeCommand, auth: options.experimentalAuth, telemetry: false }
    );
  });
