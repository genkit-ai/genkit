/**
 * Copyright 2024 Google LLC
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

import {
  ANALYTICS_OPT_OUT_CONFIG_TAG,
  ConfigEvent,
  getUserSettings,
  logger,
  record,
  setUserSettings,
} from '@genkit-ai/tools-common/utils';
import * as clc from 'colorette';
import { Command } from 'commander';
import { formatHelpSection } from '../utils/help.js';
import { writeStderr, writeStdout } from '../utils/output.js';

export const UPDATE_NOTIFICATIONS_OPT_OUT_CONFIG_TAG =
  'updateNotificationsOptOut';

const parseBooleanConfig = (value: string): boolean => {
  let o: unknown;
  try {
    o = JSON.parse(value);
  } catch {
    // Fall through to validation error below.
  }
  if (typeof o !== 'boolean') throw new Error('Expected boolean');
  return o;
};

const CONFIG_TAGS: Record<
  string,
  (value: string) => string | boolean | number
> = {
  [ANALYTICS_OPT_OUT_CONFIG_TAG]: parseBooleanConfig,
  [UPDATE_NOTIFICATIONS_OPT_OUT_CONFIG_TAG]: parseBooleanConfig,
};

export const config = new Command('config')
  .description('Get or set CLI configuration values')
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit config get analyticsOptOut',
      '$ genkit config set analyticsOptOut true',
    ])
  );

config
  .command('get')
  .description('Get a CLI configuration value')
  .argument('<tag>', `The config tag to get. One of [${readableTagsHint()}]`)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', ['$ genkit config get analyticsOptOut'])
  )
  .action((tag) => {
    if (!Object.prototype.hasOwnProperty.call(CONFIG_TAGS, tag)) {
      logger.error(
        `Unknown config tag "${clc.bold(tag)}".\nValid options: ${readableTagsHint()}`
      );
      process.exitCode = 1;
      return;
    }

    const userSettings = getUserSettings();
    if (userSettings[tag] !== undefined) {
      writeStdout(String(userSettings[tag]));
    } else {
      writeStderr(clc.italic('(unset)'));
    }
  });

config
  .command('set')
  .description('Set a CLI configuration value')
  .argument('<tag>', `The config tag to set. One of [${readableTagsHint()}]`)
  .argument('<value>', 'The value to set tag to')
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', ['$ genkit config set analyticsOptOut true'])
  )
  .action(async (tag, value) => {
    if (!Object.prototype.hasOwnProperty.call(CONFIG_TAGS, tag)) {
      logger.error(
        `Unknown config tag "${clc.bold(tag)}".\nValid options: ${readableTagsHint()}`
      );
      process.exitCode = 1;
      return;
    }

    let parsedValue: string | boolean | number;
    try {
      parsedValue = CONFIG_TAGS[tag](value);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      logger.error(`Invalid type for "${clc.bold(tag)}".\n${msg}`);
      process.exitCode = 1;
      return;
    }

    await record(new ConfigEvent(tag));

    const userSettings = getUserSettings();
    setUserSettings({
      ...userSettings,
      [tag]: parsedValue,
    });

    writeStderr(`Set "${clc.bold(tag)}" to "${clc.bold(value)}".`);
  });

function readableTagsHint() {
  return Object.keys(CONFIG_TAGS).map(clc.bold).join(', ');
}
