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
import { trajectoryView } from './view.js';

/** Command group for inspecting trajectories extracted from recorded traces. */
export const trajectory = new Command('trajectory')
  .description('Inspect trajectories extracted from recorded traces')
  .addCommand(trajectoryView)
  .addHelpText(
    'after',
    [
      formatHelpSection('EXAMPLES', [
        '$ genkit trace list',
        '$ genkit trajectory view <traceId>',
        '$ genkit trajectory view <traceId> --session',
        '$ genkit trajectory view --session <sessionId> --json',
      ]),
      formatHelpSection('NOTES', [
        'Use `genkit trace list` to find trace and session IDs.',
      ]),
    ].join('\n')
  );
