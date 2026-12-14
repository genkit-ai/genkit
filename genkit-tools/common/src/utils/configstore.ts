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

import Configstore from 'configstore';
import os from 'node:os';
import path from 'node:path';
import { toolsPackage } from './package.js';

const USER_SETTINGS_TAG = 'userSettings';

// configstore v8 rejects scoped package names (containing `/`) in `id`;
// pass `configPath` explicitly to preserve the existing config location
// (`$XDG_CONFIG_HOME/configstore/@genkit-ai/tools-common.json`).
const homeDirectory = os.homedir();
const configDirectory =
  process.env.XDG_CONFIG_HOME ||
  (homeDirectory ? path.join(homeDirectory, '.config') : undefined);
const configPath = configDirectory
  ? path.join(configDirectory, 'configstore', `${toolsPackage.name}.json`)
  : undefined;

export const configstore = new Configstore(
  'genkit-ai-tools-common',
  undefined,
  configPath ? { configPath } : undefined
);

export function getUserSettings(): Record<string, string | boolean | number> {
  return configstore.get(USER_SETTINGS_TAG) || {};
}

export function setUserSettings(s: Record<string, string | boolean | number>) {
  configstore.set(USER_SETTINGS_TAG, s);
}
