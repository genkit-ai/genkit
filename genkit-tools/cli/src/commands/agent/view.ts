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
  addRuntimeCommandOptions,
  formatActionDetail,
  parseRuntimeCommandArgs,
  type ActionDetailSection,
  type RuntimeCommandOptions,
} from '../../utils/action-cli.js';
import {
  findActionByKey,
  resolveActionKey,
  toActionDetail,
} from '../../utils/actions.js';
import { extractAgentMetadata } from '../../utils/agent-metadata.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  addJsonOutputOption,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStdout } from '../../utils/output.js';

export const AGENT_VIEW_JSON_FIELDS = [
  'key',
  'type',
  'name',
  'description',
  'stateManagement',
  'abortable',
  'stateSchema',
  'inputSchema',
  'outputSchema',
  'metadata',
] as const;

export type AgentViewOptions = JsonOutputOptions & RuntimeCommandOptions;

/** Command to inspect a registered agent's metadata, capabilities, and state schema. */
export const agentView = addRuntimeCommandOptions(
  addJsonOutputOption(
    new Command('view')
      .usage('[flags] <name> [-- <command...>]')
      .description('View metadata and state schema for a registered agent')
      .argument('<name>', 'Name of the agent to inspect'),
    AGENT_VIEW_JSON_FIELDS
  )
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit agent view supportAgent',
      '$ genkit agent view supportAgent --json',
      '$ genkit agent view supportAgent --json --fields name,stateManagement,stateSchema',
      '$ genkit agent view supportAgent -- npm start',
    ])
  )
  .action(async (name: string, options: AgentViewOptions, cmd: Command) => {
    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();
    const actionKey = resolveActionKey(name, 'agent');

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const action = findActionByKey(actionsMap, actionKey);

        if (!action) {
          logger.error(`Agent '${name}' not found.`);
          process.exitCode = 1;
          return;
        }

        const detail = toActionDetail(action);
        const meta = extractAgentMetadata(action);

        if (options.json) {
          writeJsonOutput(
            {
              ...detail,
              ...(meta.stateManagement
                ? { stateManagement: meta.stateManagement }
                : {}),
              ...(meta.abortable !== undefined
                ? { abortable: meta.abortable }
                : {}),
              ...(meta.stateSchema ? { stateSchema: meta.stateSchema } : {}),
            },
            options
          );
          return;
        }

        const extraSections: ActionDetailSection[] = [];
        if (meta.stateManagement) {
          extraSections.push({ label: 'State', value: meta.stateManagement });
        }
        if (meta.abortable !== undefined) {
          extraSections.push({
            label: 'Abortable',
            value: meta.abortable ? 'yes' : 'no',
          });
        }
        if (meta.stateSchema) {
          extraSections.push({
            label: 'State Schema',
            value: JSON.stringify(meta.stateSchema, undefined, 2),
            multiline: true,
          });
        }

        const remainingMetadata = detail.metadata
          ? Object.fromEntries(
              Object.entries(detail.metadata).filter(([k]) => k !== 'agent')
            )
          : undefined;
        const displayDetail = {
          ...detail,
          metadata:
            remainingMetadata && Object.keys(remainingMetadata).length > 0
              ? remainingMetadata
              : undefined,
        };

        writeStdout(formatActionDetail(displayDetail, extraSections));
      },
      {
        runtimeCommand,
        waitForActionKeys: [actionKey],
        auth: options.experimentalAuth,
      }
    );
  });
