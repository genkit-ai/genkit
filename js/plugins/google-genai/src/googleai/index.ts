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

import {
  ActionMetadata,
  EmbedderReference,
  GenkitError,
  ModelReference,
  type GenkitSchema,
} from 'genkit';
import { logger } from 'genkit/logging';
import {
  genkitPlugin,
  type GenkitPluginInstance,
  type ResolvableAction,
} from 'genkit/plugin';
import { ActionType } from 'genkit/registry';
import { extractErrMsg, warnDeprecatedPlugin } from '../common/utils.js';
import { listModels } from './client.js';
import { GoogleAIPluginOptions } from './types.js';
import {
  DEFAULT_NAMESPACE,
  calculateApiKey,
  type PluginNamespace,
} from './utils.js';

// These are namespaced because they all intentionally have
// functions of the same name with the same arguments.
// (All exports from these files are used here)
import * as antigravity from './antigravity.js';
import * as deepResearch from './deep-research.js';
import * as embedder from './embedder.js';
import * as gemini from './gemini.js';
import * as lyria from './lyria.js';

export {
  type GeminiInteraction,
  type TextAnnotation,
  type UrlCitation,
} from '../common/interaction-types.js';
export { type AntigravityConfig } from './antigravity.js';
export { type DeepResearchConfig } from './deep-research.js';
export { type EmbeddingConfig } from './embedder.js';
export {
  type GeminiConfig,
  type GeminiImageConfig,
  type GeminiTranscribeConfig,
  type GeminiTtsConfig,
  type GeminiVideoConfig,
} from './gemini.js';
export { type LyriaConfig } from './lyria.js';
export { type GoogleAIPluginOptions };

/**
 * Veo models on the Gemini API have been shut down (Oct 22 2026; the server
 * returns 404). Without this, `veo-*` names would resolve as Gemini models
 * and fail with a confusing error. vertexAI still has Veo.
 */
const VEO_SHUT_DOWN_ERROR = (name: string) =>
  new GenkitError({
    status: 'NOT_FOUND',
    message:
      `Model '${name}' is not available: Veo models on the Gemini API have ` +
      'been shut down. Use gemini-omni-1.2-flash instead.',
  });

// The initializer, resolver and listActions take the namespace so the
// googleGenAI plugin can register the same models under its own name.

export async function initializer(
  options?: GoogleAIPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
) {
  return [
    ...gemini.listKnownModels(options, namespace),
    ...embedder.listKnownModels(options, namespace),
    ...deepResearch.listKnownModels(options, namespace),
    ...lyria.listKnownModels(options, namespace),
    ...antigravity.listKnownModels(options, namespace),
  ];
}

export async function resolver(
  actionType: ActionType,
  actionName: string,
  options: GoogleAIPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): Promise<ResolvableAction | undefined> {
  switch (actionType) {
    case 'model':
      if (deepResearch.isDeepResearchModelName(actionName)) {
        // Background-only models: resolved under 'background-model'.
        // `generate()` without `background: true` reports them not found
        // (with a hint) instead of defining them as Gemini models.
        return undefined;
      } else if (actionName.startsWith('imagen-')) {
        // Otherwise these would resolve as Gemini models and fail with a
        // confusing "model not found".
        throw new GenkitError({
          status: 'NOT_FOUND',
          message:
            `Model '${actionName}' is not available: Imagen models on the ` +
            'Gemini API have been shut down. Use gemini-nano-banana-2.1 ' +
            'instead.',
        });
      } else if (actionName.startsWith('veo-')) {
        throw VEO_SHUT_DOWN_ERROR(actionName);
      } else if (lyria.isLyriaModelName(actionName)) {
        return lyria.defineModel(actionName, options, namespace);
      } else if (antigravity.isAntigravityModelName(actionName)) {
        return antigravity.defineModel(actionName, options, namespace);
      } else {
        // gemini, tts, image, video, gemma, unknown models
        return gemini.defineModel(actionName, options, namespace);
      }
    case 'background-model':
      if (actionName.startsWith('veo-')) {
        throw VEO_SHUT_DOWN_ERROR(actionName);
      } else if (deepResearch.isDeepResearchModelName(actionName)) {
        return deepResearch.defineModel(actionName, options, namespace);
      }
      break; // No default
    case 'embedder':
      return embedder.defineEmbedder(actionName, options, namespace);
  }
  return undefined;
}

export async function listActions(
  options?: GoogleAIPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): Promise<ActionMetadata[]> {
  // Don't attempt to list models if apiKey is set to false.
  if (options?.apiKey === false) {
    return [];
  }
  try {
    const apiKey = calculateApiKey(options?.apiKey, undefined);
    const allModels = await listModels(apiKey, {
      baseUrl: options?.baseUrl,
      apiVersion: options?.apiVersion,
    });

    return [
      ...gemini.listActions(allModels, namespace),
      ...deepResearch.listActions(allModels, namespace),
      ...lyria.listActions(allModels, namespace),
      ...antigravity.listActions(allModels, namespace),
      ...embedder.listActions(allModels, namespace),
    ];
  } catch (e: unknown) {
    logger.error(extractErrMsg(e));
    return [];
  }
}

/**
 * Google Gemini Developer API plugin.
 *
 * @deprecated Use `googleGenAI()`.
 */
export function googleAIPlugin(
  options?: GoogleAIPluginOptions
): GenkitPluginInstance {
  warnDeprecatedPlugin('googleAI');
  let listActionsCache: ActionMetadata[];
  return genkitPlugin({
    name: 'googleai',
    init: async () => await initializer(options),
    resolve: async (actionType: ActionType, actionName: string) =>
      await resolver(actionType, actionName, options || {}),
    list: async () => {
      if (listActionsCache) return listActionsCache;
      listActionsCache = await listActions(options);
      return listActionsCache;
    },
  });
}

// Overloads give each model family its own config type. The implementation
// signature is general, so the overloads (not a cast) carry the types.
function model(
  name: gemini.KnownGemmaModels | (gemini.GemmaModelName & {}),
  config: gemini.GemmaConfig
): ModelReference<gemini.GemmaConfigSchemaType>;
function model(
  name: gemini.KnownTtsModels | (gemini.TTSModelName & {}),
  config: gemini.GeminiTtsConfig
): ModelReference<gemini.GeminiTtsConfigSchemaType>;
function model(
  name: gemini.KnownTranscribeModels | (gemini.TranscribeModelName & {}),
  config?: gemini.GeminiTranscribeConfig
): ModelReference<gemini.GeminiTranscribeConfigSchemaType>;
function model(
  name: gemini.KnownImageModels | (gemini.ImageModelName & {}),
  config: gemini.GeminiImageConfig
): ModelReference<gemini.GeminiImageConfigSchemaType>;
function model(
  name: gemini.KnownVideoModels | (gemini.VideoModelName & {}),
  config?: gemini.GeminiVideoConfig
): ModelReference<gemini.GeminiVideoConfigSchemaType>;
function model(
  name: gemini.KnownGeminiModels | (gemini.GeminiModelName & {}),
  config?: gemini.GeminiConfig
): ModelReference<gemini.GeminiConfigSchemaType>;
function model(
  name: deepResearch.KnownModels | (deepResearch.DeepResearchModelName & {}),
  config?: deepResearch.DeepResearchConfig
): ModelReference<deepResearch.DeepResearchConfigSchemaType>;
function model(
  name: lyria.KnownModels | (lyria.LyriaModelName & {}),
  config?: lyria.LyriaConfig
): ModelReference<lyria.LyriaConfigSchemaType>;
function model(
  name: antigravity.KnownModels | (antigravity.AntigravityModelName & {}),
  config?: antigravity.AntigravityConfig
): ModelReference<antigravity.AntigravityConfigSchemaType>;
function model(name: string, config?: any): ModelReference<GenkitSchema>;
function model(name: string, config?: any): ModelReference<GenkitSchema> {
  warnDeprecatedPlugin('googleAI');
  if (deepResearch.isDeepResearchModelName(name)) {
    return deepResearch.model(name, config);
  }
  if (lyria.isLyriaModelName(name)) {
    return lyria.model(name, config);
  }
  if (antigravity.isAntigravityModelName(name)) {
    return antigravity.model(name, config);
  }
  // gemma, tts, image, video, gemini and unknown model families.
  return gemini.model(name, config);
}

function embedderRef(
  name: embedder.KnownModels | (embedder.EmbedderModelName & {}),
  config?: embedder.EmbeddingConfig
): EmbedderReference<embedder.EmbeddingConfigSchemaType> {
  warnDeprecatedPlugin('googleAI');
  return embedder.model(name, config);
}

/**
 * Google Gemini Developer API plugin.
 *
 * @deprecated Use `googleGenAI()` (models are named `googlegenai/...`).
 */
export const googleAI = Object.assign(googleAIPlugin, {
  model,
  embedder: embedderRef,
});

export type GoogleAIPlugin = typeof googleAI;

export default googleAI;
