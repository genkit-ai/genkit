/**
 * @license
 *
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

/**
 * @module /
 */

import {
  EmbedderReference,
  ModelReference,
  type ActionMetadata,
  type GenkitSchema,
} from 'genkit';
import {
  genkitPlugin,
  type GenkitPluginInstance,
  type ResolvableAction,
} from 'genkit/plugin';
import { type ActionType } from 'genkit/registry';
import { warnDeprecatedPlugin } from '../common/utils.js';
import { listModels } from './client.js';

import * as deepResearch from './deep-research.js';
import * as embedder from './embedder.js';
import * as gemini from './gemini.js';
import * as imagen from './imagen.js';
import * as lyria from './lyria.js';
import * as veo from './veo.js';

import { VertexPluginOptions } from './types.js';
import {
  DEFAULT_NAMESPACE,
  getDerivedOptions,
  type PluginNamespace,
} from './utils.js';

export { type DeepResearchConfig } from './deep-research.js';
export { type EmbeddingConfig } from './embedder.js';
export {
  type GeminiConfig,
  type GeminiImageConfig,
  type GeminiTtsConfig,
  type GeminiVideoConfig,
} from './gemini.js';
export { type ImagenConfig } from './imagen.js';
export { type LyriaConfig } from './lyria.js';
export { type VertexPluginOptions } from './types.js';
export { type VeoConfig } from './veo.js';

// The initializer, resolver and listActions take the namespace so the
// googleGenAI plugin can register the same models under its own name.

export async function initializer(
  pluginOptions?: VertexPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
) {
  const clientOptions = await getDerivedOptions(pluginOptions);
  return [
    ...veo.listKnownModels(clientOptions, pluginOptions, namespace),
    ...imagen.listKnownModels(clientOptions, pluginOptions, namespace),
    ...lyria.listKnownModels(clientOptions, pluginOptions, namespace),
    ...gemini.listKnownModels(clientOptions, pluginOptions, namespace),
    ...embedder.listKnownModels(clientOptions, pluginOptions, namespace),
    ...deepResearch.listKnownModels(clientOptions, pluginOptions, namespace),
  ];
}

export async function resolver(
  actionType: ActionType,
  actionName: string,
  pluginOptions?: VertexPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): Promise<ResolvableAction | undefined> {
  const clientOptions = await getDerivedOptions(pluginOptions);
  switch (actionType) {
    case 'model':
      if (lyria.isLyriaModelName(actionName)) {
        return lyria.defineModel(
          actionName,
          clientOptions,
          pluginOptions,
          namespace
        );
      } else if (imagen.isImagenModelName(actionName)) {
        return imagen.defineModel(
          actionName,
          clientOptions,
          pluginOptions,
          namespace
        );
      } else if (
        veo.isVeoModelName(actionName) ||
        deepResearch.isDeepResearchModelName(actionName)
      ) {
        // Background-only models: resolved under 'background-model'.
        // `generate()` without `background: true` reports them not found
        // (with a hint) instead of defining them as Gemini models.
        return undefined;
      } else {
        return gemini.defineModel(
          actionName,
          clientOptions,
          pluginOptions,
          namespace
        );
      }
      break;
    case 'background-model':
      if (veo.isVeoModelName(actionName)) {
        return veo.defineModel(
          actionName,
          clientOptions,
          pluginOptions,
          namespace
        );
      } else if (deepResearch.isDeepResearchModelName(actionName)) {
        return deepResearch.defineModel(
          actionName,
          clientOptions,
          pluginOptions,
          namespace
        );
      }
      break;
    case 'embedder':
      return embedder.defineEmbedder(
        actionName,
        clientOptions,
        pluginOptions,
        namespace
      );
      break;
  }
  return undefined;
}

export async function listActions(
  options?: VertexPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
) {
  try {
    const clientOptions = await getDerivedOptions(options);
    const models = await listModels(clientOptions);
    return [
      ...gemini.listActions(models, namespace),
      ...imagen.listActions(models, namespace),
      ...lyria.listActions(models, namespace),
      ...veo.listActions(models, namespace),
      ...deepResearch.listActions(models, namespace),
      // We don't list embedders here
    ];
  } catch (e: unknown) {
    // Errors are already logged in the client code.
    return [];
  }
}

/**
 * Add Google Cloud Vertex AI to Genkit. Includes Gemini and Imagen models and text embedder.
 *
 * @deprecated Use `googleGenAI({ enterprise: true })`.
 */
function vertexAIPlugin(options?: VertexPluginOptions): GenkitPluginInstance {
  warnDeprecatedPlugin('vertexAI');
  let listActionsCache: ActionMetadata[] | undefined;
  return genkitPlugin({
    name: 'vertexai',
    init: async () => await initializer(options),
    resolve: async (actionType: ActionType, actionName: string) =>
      await resolver(actionType, actionName, options),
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
  name: gemini.KnownTtsModels | (gemini.TTSModelName & {}),
  config?: gemini.GeminiTtsConfig
): ModelReference<gemini.GeminiTtsConfigSchemaType>;
function model(
  name: gemini.KnownImageModels | (gemini.ImageModelName & {}),
  config?: gemini.GeminiImageConfig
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
  name: imagen.KnownModels | (imagen.ImagenModelName & {}),
  config?: imagen.ImagenConfig
): ModelReference<imagen.ConfigSchemaType>;
function model(
  name: lyria.KnownModels | (lyria.LyriaModelName & {}),
  config: lyria.LyriaConfig
): ModelReference<lyria.LyriaConfigSchemaType>;
function model(
  name: veo.KnownModels | (veo.VeoModelName & {}),
  config: veo.VeoConfig
): ModelReference<veo.VeoConfigSchemaType>;
function model(
  name: deepResearch.KnownModels | (deepResearch.DeepResearchModelName & {}),
  config?: deepResearch.DeepResearchConfig
): ModelReference<deepResearch.DeepResearchConfigSchemaType>;
function model(name: string, config?: any): ModelReference<GenkitSchema>;
function model(name: string, config?: any): ModelReference<GenkitSchema> {
  warnDeprecatedPlugin('vertexAI');
  if (imagen.isImagenModelName(name)) {
    return imagen.model(name, config);
  }
  if (lyria.isLyriaModelName(name)) {
    return lyria.model(name, config);
  }
  if (veo.isVeoModelName(name)) {
    return veo.model(name, config);
  }
  if (deepResearch.isDeepResearchModelName(name)) {
    return deepResearch.model(name, config);
  }
  // gemini, image, TTS and unknown model families
  return gemini.model(name, config);
}

function embedderRef(
  name: embedder.KnownModels | (embedder.EmbedderModelName & {}),
  config?: embedder.EmbeddingConfig
): EmbedderReference<embedder.EmbeddingConfigSchemaType> {
  warnDeprecatedPlugin('vertexAI');
  return embedder.model(name, config);
}

/**
 * Google Cloud Vertex AI plugin for Genkit.
 * Includes Gemini and Imagen models and text embedder.
 *
 * @deprecated Use `googleGenAI({ enterprise: true })` (models are named
 * `googlegenai/...`).
 */
export const vertexAI = Object.assign(vertexAIPlugin, {
  model,
  embedder: embedderRef,
});

export type VertexAIPlugin = typeof vertexAI;

export default vertexAI;
