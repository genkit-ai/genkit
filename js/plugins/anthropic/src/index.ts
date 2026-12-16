/**
 * Copyright 2024 Bloom Labs Inc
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

import Anthropic from '@anthropic-ai/sdk';
import { genkitPlugin, type GenkitPluginInstance } from 'genkit/plugin';

import {
  type ActionMetadata,
  type GenkitSchema,
  type ModelReference,
  type Part,
} from 'genkit';
import { logger } from 'genkit/logging';
import { type ModelAction } from 'genkit/model';
import { type ActionType } from 'genkit/registry';
import {
  googleCloudClientProvider,
  listModelGardenModelIds,
  modelGardenPageFetcher,
  resolveGoogleCloud,
} from './google-cloud.js';
import { listActions, modelIdsToActionMetadata } from './list.js';
import {
  claudeModel,
  claudeModelReference,
  listKnownModels,
  type ClaudeModelName,
  type KnownClaudeModels,
} from './models.js';
import {
  __testClient,
  __testModelGardenPages,
  type AnthropicConfigSchemaType,
  type AnthropicDocumentOptions,
  type ClaudeConfig,
  type InternalPluginOptions,
  type PluginOptions,
} from './types.js';

// Re-export types and utilities for consumers
export {
  googleCloud,
  type GoogleCloudBackend,
  type GoogleCloudOptions,
} from './google-cloud.js';
export type { AnthropicCacheControl, AnthropicCitation } from './types.js';
export { cacheControl } from './utils.js';

/**
 * Gets the test client if injected (for testing only).
 * @internal
 */
function getTestClient(options?: PluginOptions): Anthropic | undefined {
  const internalOptions = options as InternalPluginOptions | undefined;
  return internalOptions?.[__testClient];
}

/**
 * Validates the API key configuration at plugin initialization.
 * When apiKey is false, validation is deferred to request time.
 *
 * @throws Error if API key is required but not available
 */
function validateApiKey(options?: PluginOptions): void {
  if (options?.backend) {
    // Explicit settings are never dropped silently: a key here would be
    // ignored, so say so instead.
    // Any value, `false` too: it would mean the Anthropic API key is checked
    // at request time, which never happens here.
    if (options.apiKey !== undefined) {
      throw new Error(
        'apiKey is not used with the Google Cloud backend, which authenticates with Application Default Credentials. Remove apiKey, or remove backend to call the Anthropic API.'
      );
    }
    // Another package's googleCloud() can take googleAuth and apiVersion
    // options, and its backend object type-checks here too; they would be
    // ignored, so refuse them. A key left undefined sets nothing, so it's
    // accepted.
    const backend = options.backend;
    if (
      typeof backend === 'object' &&
      backend !== null &&
      'googleAuth' in backend &&
      backend.googleAuth !== undefined
    ) {
      throw new Error(
        'googleAuth is not supported by the anthropic plugin: its Google Cloud backend uses Application Default Credentials only. Use googleCloud() from @genkit-ai/anthropic and set up Application Default Credentials instead.'
      );
    }
    if (
      typeof backend === 'object' &&
      backend !== null &&
      'apiVersion' in backend &&
      backend.apiVersion !== undefined
    ) {
      throw new Error(
        "apiVersion is not supported by the anthropic plugin's Google Cloud backend (the Anthropic Vertex SDK sets the API version). Use googleCloud() from @genkit-ai/anthropic."
      );
    }
    return;
  }

  // If apiKey is explicitly false, defer validation to request time
  if (options?.apiKey === false) {
    return;
  }

  // Check for test client injection (for testing only)
  if (getTestClient(options)) {
    return;
  }

  // Validate that we have an API key available
  const apiKey = options?.apiKey || process.env.ANTHROPIC_API_KEY;
  if (!apiKey) {
    throw new Error(
      'Please pass in the API key or set the ANTHROPIC_API_KEY environment variable'
    );
  }
}

/**
 * This module provides an interface to the Anthropic AI models through the Genkit plugin system.
 * It allows users to interact with various Claude models by providing an API key and optional configuration.
 *
 * The main export is the `anthropic` plugin, which can be configured with an API key either directly or through
 * environment variables. It initializes the Anthropic client and makes available the Claude models for use.
 *
 * Exports:
 * - anthropic: The main plugin function to interact with the Anthropic AI.
 *
 * Usage:
 * To use the Claude models, initialize the anthropic plugin inside `genkit()` and pass the configuration options. If no API key is provided in the options, the environment variable `ANTHROPIC_API_KEY` must be set.
 *
 * Example:
 * ```
 * import { anthropic } from '@genkit-ai/anthropic';
 * import { genkit } from 'genkit';
 *
 * const ai = genkit({
 *  plugins: [
 *    anthropic({ apiKey: 'your-api-key' })
 *    ... // other plugins
 *  ]
 * });
 *
 * // Access models via the plugin's model() method:
 * const model = anthropic.model('claude-sonnet-5-5');
 * ```
 */
function anthropicPlugin(
  options?: InternalPluginOptions
): GenkitPluginInstance {
  // Validate API key at plugin init (unless deferred with apiKey: false)
  validateApiKey(options);

  const pluginApiKey = options?.apiKey;
  const defaultApiVersion = options?.apiVersion;
  const testClient = getTestClient(options);
  const backend = options?.backend;
  const googleCloudClient = backend
    ? googleCloudClientProvider(backend)
    : undefined;

  let listActionsCache: ActionMetadata[] | null = null;

  return genkitPlugin({
    name: 'anthropic',
    init: async () => {
      const actions: ModelAction[] = [];
      actions.push(
        ...listKnownModels({
          pluginApiKey,
          defaultApiVersion,
          testClient,
          googleCloudClient,
        })
      );
      return actions;
    },
    resolve: (actionType: ActionType, name: string) => {
      if (actionType === 'model') {
        return claudeModel({
          name,
          pluginApiKey,
          defaultApiVersion,
          testClient,
          googleCloudClient,
        });
      }
      return undefined;
    },
    list: async () => {
      if (listActionsCache) return listActionsCache;
      if (backend && googleCloudClient) {
        const fetchPage =
          options?.[__testModelGardenPages] ??
          modelGardenPageFetcher(
            () => googleCloudClient(),
            resolveGoogleCloud(backend).projectId
          );
        try {
          listActionsCache = modelIdsToActionMetadata(
            await listModelGardenModelIds(fetchPage)
          );
        } catch (e) {
          // The known models are registered at init, so they stay usable;
          // nothing is cached, so the next list tries again.
          logger.warn(
            `Couldn't list the Claude models from Vertex AI Model Garden: ${e instanceof Error ? e.message : String(e)}`
          );
          return [];
        }
        return listActionsCache;
      }
      // For listing, we need a client. Create one if we have an API key available.
      const listApiKey =
        pluginApiKey !== false
          ? pluginApiKey || process.env.ANTHROPIC_API_KEY
          : undefined;
      if (!listApiKey && !testClient) {
        // Can't list models without an API key
        return [];
      }
      const client = testClient ?? new Anthropic({ apiKey: listApiKey });
      listActionsCache = await listActions(client);
      return listActionsCache;
    },
  });
}

export type AnthropicPlugin = {
  (pluginOptions?: PluginOptions): GenkitPluginInstance;
  model(
    name: KnownClaudeModels | (ClaudeModelName & {}),
    config?: ClaudeConfig
  ): ModelReference<AnthropicConfigSchemaType>;
  model(name: string, config?: any): ModelReference<GenkitSchema>;
};

/**
 * Anthropic AI plugin for Genkit.
 * Includes the current Claude models.
 */
export const anthropic = anthropicPlugin as AnthropicPlugin;
(anthropic as any).model = (
  name: string,
  config?: any
): ModelReference<GenkitSchema> => {
  return claudeModelReference(name, config);
};

/**
 * Creates a custom part representing an Anthropic document with optional citations support.
 *
 * Use this to provide documents to Claude that can be cited in responses.
 * Citations must be enabled on all or none of the documents in a request.
 *
 * @example
 * ```ts
 * import { anthropic, anthropicDocument } from '@genkit-ai/anthropic';
 *
 * const { text } = await ai.generate({
 *   model: anthropic.model('claude-sonnet-5-5'),
 *   messages: [{
 *     role: 'user',
 *     content: [
 *       anthropicDocument({
 *         source: { type: 'text', data: 'The grass is green. The sky is blue.' },
 *         title: 'Nature Facts',
 *         citations: { enabled: true }
 *       }),
 *       { text: 'What color is the grass?' }
 *     ]
 *   }]
 * });
 * ```
 */
export function anthropicDocument(options: AnthropicDocumentOptions): Part {
  return {
    custom: {
      anthropicDocument: options,
    },
  };
}

export default anthropic;
