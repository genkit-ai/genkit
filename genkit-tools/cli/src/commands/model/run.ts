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

import { Command } from 'commander';
import {
  ACTION_RUN_JSON_FIELDS,
  addActionRunOptions,
  executeActionRun,
  resolveActionKey,
  type ActionRunOptions,
} from '../../utils/action-utils.js';
import { formatHelpSection } from '../../utils/help.js';

export const MODEL_RUN_JSON_FIELDS = ACTION_RUN_JSON_FIELDS;

/** Command to run a registered model action directly. */
export const modelRun = addActionRunOptions(
  new Command('run')
    .usage('[flags] <name> [data] [-- <command...>]')
    .description('Run a model action directly using provided JSON input')
    .argument(
      '<name>',
      'Name of the model to run (e.g. googleai/gemini-4-hydrogen)'
    )
    .argument('[data]', 'JSON GenerateRequest payload to send to the model'),
  'model'
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      `$ genkit model run googleai/gemini-4-hydrogen '{"messages":[{"role":"user","content":[{"text":"Hello"}]}]}'`,
      `$ genkit model run googleai/gemini-4-hydrogen '{"messages":[{"role":"user","content":[{"text":"Hello"}]}]}' --json --fields result,traceId`,
      `$ genkit model run googleai/gemini-4-hydrogen --stream '{"messages":[{"role":"user","content":[{"text":"Hello"}]}]}'`,
    ])
  )
  .action(
    async (
      name: string,
      data: string | undefined,
      options: ActionRunOptions,
      cmd: Command
    ) => {
      await executeActionRun(
        resolveActionKey(name, 'model'),
        data,
        options,
        cmd
      );
    }
  );
