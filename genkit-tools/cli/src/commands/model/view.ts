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
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import {
  addActionViewOptions,
  formatActionDetail,
  formatSchemaSection,
  parseRuntimeCommandArgs,
  type ActionDetailSection,
  type ActionViewOptions,
} from '../../utils/action-cli.js';
import {
  compactViewJson,
  findActionByKey,
  omitMetadataKeys,
  resolveActionCandidateKeys,
  toActionDetail,
} from '../../utils/actions.js';
import { formatHelpSection } from '../../utils/help.js';
import { runWithManager } from '../../utils/manager-utils.js';
import {
  extractModelMetadata,
  formatModelCapabilities,
} from '../../utils/model-metadata.js';
import { writeJsonOutput } from '../../utils/output-format.js';
import { writeStdout } from '../../utils/output.js';

export const MODEL_VIEW_JSON_FIELDS = [
  'key',
  'type',
  'name',
  'label',
  'description',
  'stage',
  'versions',
  'supports',
  'configSchema',
  'inputSchema',
  'outputSchema',
  'metadata',
] as const;

export type ModelViewOptions = ActionViewOptions;

const MODEL_VIEW_SCHEMA_FIELDS = [
  'configSchema',
  'inputSchema',
  'outputSchema',
  'metadata',
] as const;

/** Command to inspect a model's metadata, capabilities, and config schema. */
export const modelView = addActionViewOptions(
  new Command('view')
    .usage('[flags] <name> [-- <command...>]')
    .description('View metadata, capabilities, and config schema for a model')
    .argument(
      '<name>',
      'Name of the model to inspect (e.g. googleai/gemini-4-hydrogen)'
    ),
  MODEL_VIEW_JSON_FIELDS
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit model view googleai/gemini-4-hydrogen',
      '$ genkit model view googleai/gemini-4-hydrogen --json',
      '$ genkit model view googleai/gemini-4-hydrogen --json --fields name,supports,configSchema',
      '$ genkit model view googleai/gemini-4-hydrogen --json -- uv run main.py',
    ])
  )
  .action(async (name: string, options: ModelViewOptions, cmd: Command) => {
    const { runtimeCommand } = parseRuntimeCommandArgs(cmd);
    const projectRoot = await findProjectRoot();
    const candidateKeys = resolveActionCandidateKeys(name, 'model');

    await runWithManager(
      projectRoot,
      async (manager: BaseRuntimeManager) => {
        const actionsMap = await manager.listActions();
        const action = candidateKeys
          .map((key) => findActionByKey(actionsMap, key))
          .find((found) => found !== undefined);

        if (!action) {
          logger.error(`Model '${name}' not found.`);
          process.exitCode = 1;
          return;
        }

        const detail = toActionDetail(action);
        const meta = extractModelMetadata(action);
        const remainingMetadata = omitMetadataKeys(detail.metadata, ['model']);
        const { metadata: _metadata, ...restDetail } = detail;
        const displayDetail = {
          ...restDetail,
          ...(remainingMetadata !== undefined
            ? { metadata: remainingMetadata }
            : {}),
        };

        if (options.json) {
          writeJsonOutput(
            compactViewJson(
              {
                ...displayDetail,
                ...(meta.label ? { label: meta.label } : {}),
                ...(meta.stage ? { stage: meta.stage } : {}),
                ...(meta.versions ? { versions: meta.versions } : {}),
                ...(meta.supports ? { supports: meta.supports } : {}),
                ...(meta.configSchema
                  ? { configSchema: meta.configSchema }
                  : {}),
              },
              MODEL_VIEW_SCHEMA_FIELDS,
              options
            ),
            options
          );
          return;
        }

        const extraSections: ActionDetailSection[] = [];
        if (meta.label && meta.label !== detail.description) {
          extraSections.push({ label: 'Label', value: meta.label });
        }
        if (meta.stage) {
          extraSections.push({ label: 'Stage', value: meta.stage });
        }
        if (meta.versions) {
          extraSections.push({
            label: 'Versions',
            value: meta.versions.join(', '),
          });
        }
        const capabilities = formatModelCapabilities(meta.supports);
        if (capabilities) {
          extraSections.push({ label: 'Capabilities', value: capabilities });
        }
        if (meta.configSchema) {
          extraSections.push(
            formatSchemaSection(
              'Config Schema',
              'configSchema',
              meta.configSchema,
              { full: options.full }
            )
          );
        }

        const {
          inputSchema: _inputSchema,
          outputSchema: _outputSchema,
          ...textDetail
        } = displayDetail;
        writeStdout(
          formatActionDetail(textDetail, extraSections, {
            full: options.full,
          })
        );
      },
      {
        runtimeCommand,
        waitForAnyActionKey: candidateKeys,
        auth: options.experimentalAuth,
        telemetry: false,
      }
    );
  });
