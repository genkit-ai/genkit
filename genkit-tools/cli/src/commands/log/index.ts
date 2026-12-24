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
import { formatHelpSection } from '../../utils/help.js';
import { logList } from './list.js';

/** Command group for inspecting runtime logs. */
export const log = new Command('log')
  .description('Inspect runtime logs')
  .addCommand(logList)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit log list --limit 20',
      '$ genkit log list --trace-id <traceId> --json --fields timestamp,severityText,body',
    ])
  );
