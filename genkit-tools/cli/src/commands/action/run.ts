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

import { logger } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import {
  addActionRunOptions,
  executeActionRun,
  type ActionRunOptions,
} from '../../utils/action-cli.js';
import {
  ACTION_RUN_JSON_FIELDS,
  normalizeActionKey,
  parseActionKey,
} from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';

export { ACTION_RUN_JSON_FIELDS };

/** Command to execute any registered action by key. */
export const actionRun = addActionRunOptions(
  new Command('run')
    .usage('[flags] <key> [data] [-- <command...>]')
    .description('Run any registered action by key')
    .argument('<key>', 'Action key to run (e.g. /flow/myFlow or /tool/myTool)')
    .argument('[data]', 'JSON data to pass as action input'),
  'action'
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      `$ genkit action run /tool/getWeather '{"city": "Seattle"}'`,
      `$ genkit action run /flow/myFlow '{"topic": "pizza"}' --json --fields result,traceId`,
      `$ genkit action run /flow/myFlow --stream '{"topic": "pizza"}'`,
      `$ genkit action run /tool/getWeather '{"city": "Seattle"}' -- npm start`,
    ])
  )
  .action(
    async (
      key: string,
      data: string | undefined,
      options: ActionRunOptions,
      cmd: Command
    ) => {
      const normalizedKey = normalizeActionKey(key);
      if (!parseActionKey(normalizedKey).type) {
        logger.error(
          `Invalid action key '${key}'. Action keys must be in the format '/<type>/<name>' (e.g. '/flow/myFlow').`
        );
        process.exitCode = 1;
        return;
      }
      await executeActionRun(normalizedKey, data, options, cmd);
    }
  );
