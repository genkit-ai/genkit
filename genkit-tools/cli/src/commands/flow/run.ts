/**
 * Copyright 2024 Google LLC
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

import { Command } from 'commander';
import {
  addActionRunOptions,
  executeActionRun,
  type ActionRunOptions,
} from '../../utils/action-cli.js';
import {
  ACTION_RUN_JSON_FIELDS,
  resolveActionKey,
} from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';

export const FLOW_RUN_JSON_FIELDS = ACTION_RUN_JSON_FIELDS;

/** Command to run a flow with provided input data. */
export const flowRun = addActionRunOptions(
  new Command('run')
    .usage('[flags] <flowName> [data] [-- <command...>]')
    .description('Run a flow using provided data')
    .argument('<flowName>', 'Name of the flow to run')
    .argument('[data]', 'JSON data to use to start the flow'),
  'flow'
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      `$ genkit flow run myFlow '{"topic": "pizza"}'`,
      `$ genkit flow run myFlow '{"topic": "pizza"}' --json --fields result,traceId`,
      `$ genkit flow run myFlow --stream '{"topic": "pizza"}'`,
      `$ genkit flow run myFlow '{"topic": "pizza"}' -- npm start`,
    ])
  )
  .action(
    async (
      flowName: string,
      data: string | undefined,
      options: ActionRunOptions,
      cmd: Command
    ) => {
      await executeActionRun(
        resolveActionKey(flowName, 'flow'),
        data,
        options,
        cmd
      );
    }
  );
