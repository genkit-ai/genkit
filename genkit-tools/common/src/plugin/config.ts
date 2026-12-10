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

import * as fs from 'fs';
import * as path from 'path';
import * as process from 'process';
import { pathToFileURL } from 'url';
import { z } from 'zod';
import { logger } from '../utils/logger.js';
import { ToolPluginSchema } from './plugins.js';

const CONFIG_NAME = 'genkit-tools.conf.js';

const ToolsConfigSchema = z
  .object({
    cliPlugins: z.optional(z.array(ToolPluginSchema)),
    builder: z
      .object({
        cmd: z.string().optional(),
      })
      .optional(),
    runner: z
      .object({
        mode: z.enum(['default', 'harness']).default('default'),
        files: z.array(z.string()).optional(),
      })
      .optional(),
  })
  .strict();

export type ToolsConfig = z.infer<typeof ToolsConfigSchema>;

let cachedConfig: Promise<ToolsConfig | null> | null = null;

/**
 * Searches recursively up the directory structure for the Genkit tools config
 * file.
 */
export async function findToolsConfig(): Promise<ToolsConfig | null> {
  if (!cachedConfig) {
    cachedConfig = findToolsConfigInternal();
  }
  return cachedConfig;
}

export function parseToolsConfig(rawConfig: unknown): ToolsConfig | null {
  let configToParse = rawConfig;
  if (
    rawConfig &&
    typeof rawConfig === 'object' &&
    !Array.isArray(rawConfig) &&
    'evaluators' in rawConfig
  ) {
    logger.warn(
      `The 'evaluators' field in ${CONFIG_NAME} is no longer supported and will be ignored. Please remove it from your configuration.`
    );
    const { evaluators: _, ...rest } = rawConfig as Record<string, unknown>;
    configToParse = rest;
  }

  const result = ToolsConfigSchema.safeParse(configToParse);
  if (result.success) {
    return result.data;
  }

  logger.warn(`Malformed tools schema:\n${result.error.toString()}`);
  return null;
}

async function findToolsConfigInternal(): Promise<ToolsConfig | null> {
  let current = process.cwd();
  while (path.resolve(current, '..') !== current) {
    if (fs.existsSync(path.resolve(current, CONFIG_NAME))) {
      const configPath = path.resolve(current, CONFIG_NAME);
      const config = (await import(pathToFileURL(configPath).href)) as {
        default: unknown;
      };
      return parseToolsConfig(config.default);
    }
    current = path.resolve(current, '..');
  }

  return null;
}

/**
 * Simply directly returns the tools configuration. We do validation of the
 * schema at runtime in `findToolsConfig()`. This function is exported for
 * aesthetic reasons...
 */
export function genkitToolsConfig(cfg: unknown): ToolsConfig {
  return cfg as ToolsConfig;
}
