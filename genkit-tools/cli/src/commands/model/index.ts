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
import { modelList } from './list.js';
import { modelRun } from './run.js';
import { modelView } from './view.js';

/** Command group for discovering, inspecting, and running Genkit models. */
export const model = new Command('model')
  .description('List, inspect, and run Genkit models')
  .addCommand(modelList)
  .addCommand(modelView)
  .addCommand(modelRun)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit model list',
      '$ genkit model view googleai/gemini-4-hydrogen',
      `$ genkit model run googleai/gemini-4-hydrogen '{"messages":[{"role":"user","content":[{"text":"Hello"}]}]}'`,
    ])
  );
