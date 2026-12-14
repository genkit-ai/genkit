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
  resolveActionKey,
  toActionDetail,
} from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import { writeJsonOutput } from '../../utils/output-format.js';
import { writeStdout } from '../../utils/output.js';

export const FLOW_VIEW_JSON_FIELDS = ACTION_VIEW_JSON_FIELDS;

export type FlowViewOptions = ActionViewOptions;

const FLOW_VIEW_SCHEMA_FIELDS = [
  'inputSchema',
  'outputSchema',
  'metadata',
] as const;

/** Command to inspect a registered flow's metadata and input/output schemas. */
export const flowView = addActionViewOptions(
  new Command('view')
    .usage('[flags] <name> [-- <command...>]')
    .description('View metadata and schemas for a registered flow')
    .argument('<name>', 'Name of the flow to inspect'),
  FLOW_VIEW_JSON_FIELDS
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit flow view myFlow',
      '$ genkit flow view myFlow --json',
      '$ genkit flow view myFlow --json --fields name,inputSchema,outputSchema',
      '$ genkit flow view myFlow -- npm start',
    ])
  )
  .action(async (name: string, options: FlowViewOptions, cmd: Command) => {
    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();
    const actionKey = resolveActionKey(name, 'flow');

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const action = findActionByKey(actionsMap, actionKey);

        if (!action) {
          logger.error(`Flow '${name}' not found.`);
          process.exitCode = 1;
          return;
        }

        const detail = toActionDetail(action);
        if (options.json) {
          writeJsonOutput(
            compactViewJson(detail, FLOW_VIEW_SCHEMA_FIELDS, options),
            options
          );
          return;
        }

        writeStdout(formatActionDetail(detail, [], { full: options.full }));
      },
      {
        runtimeCommand,
        waitForActionKeys: [actionKey],
        auth: options.experimentalAuth,
        telemetry: false,
      }
    );
  });
