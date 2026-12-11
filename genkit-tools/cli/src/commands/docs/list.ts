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
} from '../../utils/docs.js';
import { formatHelpSection } from '../../utils/help.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

/** Command to list available Genkit documentation files. */
export const docsList = new Command('list')
  .description('List available Genkit documentation files')
  .argument(
    '[language]',
    `Language to list docs for (${SUPPORTED_DOC_LANGUAGES.join(', ')}). Defaults to the auto-detected project language`
  )
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit docs list',
      '$ genkit docs list python',
    ])
  )
  .action(async (language) => {
    try {
      const documents = await loadDocs();
      const lang = language || detectProjectLanguage(await findProjectRoot());
      const fileList = Object.keys(documents)
        .filter((file) => file.startsWith(lang))
        .sort();

      if (fileList.length === 0) {
        writeStderr(`No documentation found for language: ${lang}`);
        return;
      }

      writeStderr(`Genkit Documentation Index (${lang}):\n`);
      fileList.forEach((file) => {
        const doc = documents[file];
        writeStdout(`${clc.bold(doc.title)}`);
        writeStdout(`  Path: ${file}`);
        if (doc.description) {
          writeStdout(`  ${clc.italic(doc.description)}`);
        }
        writeStdout('');
      });
      writeStderr(`Use 'genkit docs view <path>' to read a document.`);
    } catch (e: unknown) {
      logger.error(
        `Failed to load documentation: ${e instanceof Error ? e.message : String(e)}`
      );
      process.exitCode = 1;
    }
  });
