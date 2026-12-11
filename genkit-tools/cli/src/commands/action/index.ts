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
import { RUNTIME_HELP_SECTION, formatHelpSection } from '../../utils/help.js';
import { actionList } from './list.js';
import { actionRun } from './run.js';
import { actionView } from './view.js';

/** Command group for discovering, inspecting, and running Genkit actions. */
export const action = new Command('action')
  .description('List, inspect, and run Genkit actions')
  .addCommand(actionList)
  .addCommand(actionView)
  .addCommand(actionRun)
  .addHelpText('after', RUNTIME_HELP_SECTION)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit action list --type tool',
      '$ genkit action list --type tool -- npm start',
      '$ genkit action view /flow/myFlow',
      `$ genkit action run /tool/getWeather '{"city": "Seattle"}'`,
    ])
  );
