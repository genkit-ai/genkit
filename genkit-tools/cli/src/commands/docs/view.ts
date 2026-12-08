/**
 * Copyright 2025 Google LLC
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
import * as clc from 'colorette';
import { Command } from 'commander';
import { loadDocs } from '../../utils/docs.js';
import { formatHelpSection } from '../../utils/help.js';
import { writeStdout } from '../../utils/output.js';

/** Command to view a Genkit documentation file. */
export const docsView = new Command('view')
  .description('View a Genkit documentation file')
  .argument('<filePath>', 'Path of the document to read')
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', ['$ genkit docs view js/flows.md'])
  )
  .action(async (filePath) => {
    try {
      const documents = await loadDocs();
      const doc = documents[filePath];
      if (!doc) {
        logger.error(`Document not found: ${filePath}`);
        process.exitCode = 1;
        return;
      }

      writeStdout(clc.bold(doc.title));
      writeStdout('='.repeat(doc.title.length));
      writeStdout('');
      writeStdout(doc.text);
    } catch (e: unknown) {
      logger.error(
        `Failed to load documentation: ${e instanceof Error ? e.message : String(e)}`
      );
      process.exitCode = 1;
    }
  });
