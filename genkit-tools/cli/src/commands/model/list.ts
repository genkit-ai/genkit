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

import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import { findProjectRoot } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import {
  addRuntimeCommandOptions,
  parseRuntimeCommandArgs,
  type RuntimeCommandOptions,
} from '../../utils/action-cli.js';
import {
  filterActions,
  parseActionKey,
  toActionSummary,
} from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  addJsonOutputOption,
  formatTable,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';
import {
  extractModelMetadata,
  formatModelCapabilities,
} from './model-metadata.js';

export const MODEL_LIST_JSON_FIELDS = [
  'key',
  'type',
  'name',
  'label',
  'stage',
  'supports',
  'versions',
] as const;

export type ModelListOptions = JsonOutputOptions & RuntimeCommandOptions;

/** Command to list registered Genkit models and their supported capabilities. */
export const modelList = addRuntimeCommandOptions(
  addJsonOutputOption(
    new Command('list')
      .usage('[flags] [-- <command...>]')
      .description('List registered models and their supported capabilities'),
    MODEL_LIST_JSON_FIELDS
  )
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit model list',
      '$ genkit model list --json --fields name,label,supports',
      '$ genkit model list --json -- npm start',
    ])
  )
  .action(async (options: ModelListOptions, cmd: Command) => {
    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const models = filterActions(actionsMap)
          .filter((action) => {
            const type = parseActionKey(action.key).type;
            return type === 'model' || type === 'background-model';
          })
          .map((action) => {
            const summary = toActionSummary(action);
            const meta = extractModelMetadata(action);
            return {
              key: summary.key,
              type: summary.type,
              name: summary.name,
              ...(meta.label ? { label: meta.label } : {}),
              ...(meta.stage ? { stage: meta.stage } : {}),
              ...(meta.supports ? { supports: meta.supports } : {}),
              ...(meta.versions ? { versions: meta.versions } : {}),
            };
          });

        if (models.length === 0) {
          if (options.json) {
            writeJsonOutput([], options);
          } else {
            writeStderr('No models found.');
          }
          return;
        }

        if (options.json) {
          writeJsonOutput(models, options);
          return;
        }

        const table = formatTable(
          ['NAME', 'LABEL', 'CAPABILITIES'],
          models.map((m) => [
            m.name,
            m.label ?? '',
            formatModelCapabilities(m.supports),
          ])
        );
        writeStdout(table);
        writeStderr(
          `\nTip: Use "genkit model view <name>" to inspect a model's capabilities and config schema.`
        );
      },
      { runtimeCommand, auth: options.experimentalAuth }
    );
  });
