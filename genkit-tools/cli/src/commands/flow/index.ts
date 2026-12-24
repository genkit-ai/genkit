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
import { flowList } from './list.js';
import { flowRun } from './run.js';
import { flowView } from './view.js';

/** Command group for discovering, inspecting, and running Genkit flows. */
export const flow = new Command('flow')
  .description('List, inspect, and run Genkit flows')
  .addCommand(flowList)
  .addCommand(flowView)
  .addCommand(flowRun)
  .addHelpText('after', RUNTIME_HELP_SECTION)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit flow list',
      '$ genkit flow view myFlow',
      `$ genkit flow run myFlow '{"topic": "pizza"}'`,
      `$ genkit flow run myFlow '{"topic": "pizza"}' -- npm start`,
    ])
  );
