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

import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import * as clc from 'colorette';
import { Command } from 'commander';
import {
  SUPPORTED_DOC_LANGUAGES,
  detectProjectLanguage,
  loadDocs,
  searchDocs,
} from '../../utils/docs.js';
import { formatHelpSection } from '../../utils/help.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

/** Command to search Genkit documentation. */
export const docsSearch = new Command('search')
  .description('Search Genkit documentation')
  .argument(
    '<query>',
    'Keywords to search for. For multiple keywords, enclose in quotes. E.g. "stream flows"'
  )
  .argument(
    '[language]',
    `Language to search docs for (${SUPPORTED_DOC_LANGUAGES.join(', ')}). Defaults to the auto-detected project language`
  )
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit docs search "stream flows"',
      '$ genkit docs search "tool calling" go',
    ])
  )
  .action(async (query, language) => {
    try {
      const documents = await loadDocs();
      const lang = language || detectProjectLanguage(await findProjectRoot());
      const results = searchDocs(documents, query, lang).slice(0, 10);

      if (results.length === 0) {
        writeStderr(`No results found for "${query}" in ${lang} docs.`);
        return;
      }

      writeStderr(
        `Found ${results.length} matching documents for "${query}":\n`
      );
      results.forEach((r) => {
        writeStdout(`${clc.bold(r.doc.title)}`);
        writeStdout(`  Path: ${r.file}`);
        if (r.doc.description) {
          writeStdout(`  ${clc.italic(r.doc.description)}`);
        }
        writeStdout('');
      });
    } catch (e: unknown) {
      logger.error(
        `Failed to load documentation: ${e instanceof Error ? e.message : String(e)}`
      );
      process.exitCode = 1;
    }
  });
