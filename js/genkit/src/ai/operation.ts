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

import { getContext, type BackgroundActionRunOptions } from '../core/index.js';

/**
 * The reserved context key under which per-call `config` overrides are carried
 * when invoking a background operation's `check`/`cancel`. This is an internal
 * transport detail: callers set a top-level `config` on {@link OperationOptions}
 * and plugins read it back from `options.context.config`.
 */
export const OPERATION_CONFIG_CONTEXT_KEY = 'config';

/**
 * Options for {@link Genkit.checkOperation} and {@link Genkit.cancelOperation}.
 *
 * Extends the generic {@link BackgroundActionRunOptions} with a top-level
 * `config` field so callers can supply per-call configuration overrides (e.g.
 * `baseUrl`, `location`) for calls that don't otherwise carry a request config.
 */
export interface OperationOptions extends BackgroundActionRunOptions {
  /**
   * Per-call configuration overrides. Because operation `check`/`cancel` calls
   * don't include the original request's `config`, this is the mechanism for
   * supplying critical config options (e.g. `baseUrl`, `location`) at call
   * time.
   *
   * Under the hood this is delivered to plugins via
   * `options.context.config`.
   */
  config?: Record<string, any>;
}

/**
 * Folds the top-level `config` from {@link OperationOptions} into the run
 * options' `context` (under a reserved key), producing a
 * {@link BackgroundActionRunOptions} suitable for dispatching to a core
 * background action. `config` is an AI-layer concept, so it never leaks into
 * core's generic options; it rides through `context`, which is the only side
 * channel plumbed all the way through to a plugin's `check`/`cancel`.
 */
export function toRunOptions(
  options?: OperationOptions
): BackgroundActionRunOptions | undefined {
  if (!options) {
    return undefined;
  }
  const { config, context, ...rest } = options;
  if (config === undefined) {
    return { ...rest, context };
  }
  // Core only falls back to the ambient context when `context` is unset, so
  // fold it in here, or setting `config` would drop e.g. `auth` or `secrets`
  // from an enclosing flow or `runWithContext()`. The explicit `config` merges
  // over the context's own, key by key.
  const baseContext = context ?? getContext();
  return {
    ...rest,
    context: {
      ...baseContext,
      [OPERATION_CONFIG_CONTEXT_KEY]:
        mergeConfig(baseContext?.config, config) ?? config,
    },
  };
}

/**
 * Shallow-merges operation config overrides, later ones winning key by key.
 * Anything that isn't a plain object (e.g. `undefined`) is skipped, and so
 * are `undefined` values, so an unset key (request configs often carry e.g.
 * `version: undefined`) never clears an earlier one.
 */
export function mergeConfig(
  ...configs: unknown[]
): Record<string, any> | undefined {
  let merged: Record<string, any> | undefined;
  for (const config of configs) {
    if (config && typeof config === 'object' && !Array.isArray(config)) {
      for (const [key, value] of Object.entries(config)) {
        if (value !== undefined) {
          merged ??= {};
          merged[key] = value;
        }
      }
    }
  }
  return merged;
}
