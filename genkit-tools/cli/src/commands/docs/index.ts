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
import { docsList } from './list.js';
import { docsSearch } from './search.js';
import { docsView } from './view.js';

/** Command group for browsing and searching Genkit documentation. */
export const docs = new Command('docs')
  .description('Search and read Genkit documentation')
  .usage('<subcommand> [flags]')
  .addCommand(docsList)
  .addCommand(docsView)
  .addCommand(docsSearch)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit docs list',
      '$ genkit docs search "stream flows"',
      '$ genkit docs view js/flows.md',
    ])
  );
