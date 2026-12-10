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
import { RUNTIME_HELP_SECTION } from '../../utils/action-utils.js';
import { formatHelpSection } from '../../utils/help.js';
import { agentList } from './list.js';
import { agentRun } from './run.js';
import { agentView } from './view.js';

/** Command group for discovering, inspecting, and running Genkit agents. */
export const agent = new Command('agent')
  .description('List, inspect, and run Genkit agents')
  .addCommand(agentList)
  .addCommand(agentView)
  .addCommand(agentRun)
  .addHelpText('after', RUNTIME_HELP_SECTION)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit agent list',
      '$ genkit agent list -- npm start',
      '$ genkit agent view supportAgent',
      `$ genkit agent run supportAgent --prompt "Hello"`,
    ])
  );
