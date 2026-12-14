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

import {
  GenkitError,
  type ActionMetadata,
  type EmbedderReference,
  type GenkitSchema,
  type ModelReference,
} from 'genkit';
import { embedderRef } from 'genkit/embedder';
import { modelRef } from 'genkit/model';
import {
  genkitPlugin,
  type GenkitPluginInstance,
  type ResolvableAction,
} from 'genkit/plugin';
import { type ActionType } from 'genkit/registry';
import { checkModelName, type PluginNamespace } from '../common/utils.js';
import * as googleAIBackend from '../googleai/index.js';
import { type GoogleAIPluginOptions } from '../googleai/types.js';
import * as vertexAIBackend from '../vertexai/index.js';
import { type VertexPluginOptions } from '../vertexai/types.js';
import {
  type GoogleGenAIAllOptions,
  type GoogleGenAIPluginOptions,
} from './types.js';

import * as antigravity from '../googleai/antigravity.js';
import * as googleAIDeepResearch from '../googleai/deep-research.js';
import * as googleAIEmbedder from '../googleai/embedder.js';
import * as googleAIGemini from '../googleai/gemini.js';
import * as googleAILyria from '../googleai/lyria.js';
import * as vertexAIDeepResearch from '../vertexai/deep-research.js';
import * as vertexAIEmbedder from '../vertexai/embedder.js';
import * as vertexAIGemini from '../vertexai/gemini.js';
import * as imagen from '../vertexai/imagen.js';
import * as vertexAILyria from '../vertexai/lyria.js';
import * as veo from '../vertexai/veo.js';

import {
  GoogleGenAIDeepResearchConfigSchema,
  GoogleGenAIEmbeddingConfigSchema,
  GoogleGenAIGeminiConfigSchema,
  GoogleGenAIImageConfigSchema,
  GoogleGenAILyriaConfigSchema,
  GoogleGenAITtsConfigSchema,
  GoogleGenAIVideoConfigSchema,
  type GoogleGenAIDeepResearchConfig,
  type GoogleGenAIDeepResearchConfigSchemaType,
  type GoogleGenAIEmbeddingConfig,
  type GoogleGenAIEmbeddingConfigSchemaType,
  type GoogleGenAIGeminiConfig,
  type GoogleGenAIGeminiConfigSchemaType,
  type GoogleGenAIImageConfig,
  type GoogleGenAIImageConfigSchemaType,
  type GoogleGenAILyriaConfig,
  type GoogleGenAILyriaConfigSchemaType,
  type GoogleGenAITtsConfig,
  type GoogleGenAITtsConfigSchemaType,
  type GoogleGenAIVideoConfig,
  type GoogleGenAIVideoConfigSchemaType,
} from './config.js';

export * from './config.js';
export {
  type GoogleGenAIAutoOptions,
  type GoogleGenAIDeveloperOptions,
  type GoogleGenAIEnterpriseOptions,
  type GoogleGenAIPluginOptions,
} from './types.js';

const NAMESPACE: PluginNamespace = 'googlegenai';

/**
 * The backend: `enterprise` when it's set, else
 * `GOOGLE_GENAI_USE_ENTERPRISE` ("true", any case, selects the Gemini
 * platform API, as in @google/genai), else the Gemini Developer API.
 */
function useEnterprise(options: GoogleGenAIAllOptions): boolean {
  if (options.enterprise !== undefined) {
    return options.enterprise;
  }
  return (
    process.env.GOOGLE_GENAI_USE_ENTERPRISE?.trim().toLowerCase() === 'true'
  );
}

const DEVELOPER_ONLY_OPTIONS = ['baseUrl', 'customHeaders'] as const;
const ENTERPRISE_ONLY_OPTIONS = [
  'projectId',
  'location',
  'googleAuth',
] as const;

/** Throws for an option the selected backend doesn't use. */
function checkOptions(options: GoogleGenAIAllOptions, enterprise: boolean) {
  const others = enterprise ? DEVELOPER_ONLY_OPTIONS : ENTERPRISE_ONLY_OPTIONS;
  for (const key of others) {
    if (options[key] !== undefined) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: enterprise
          ? `googleGenAI: '${key}' is only used by the Gemini Developer API, ` +
            'but the Gemini platform API is selected (enterprise: true or ' +
            'GOOGLE_GENAI_USE_ENTERPRISE=true). Remove it, or use ' +
            'enterprise: false.'
          : `googleGenAI: '${key}' needs enterprise: true (the Gemini ` +
            'platform API). Set enterprise: true (or ' +
            'GOOGLE_GENAI_USE_ENTERPRISE=true), or remove it.',
      });
    }
  }
}

function isVertexApiVersion(value: string): value is 'v1' | 'v1beta1' {
  return value === 'v1' || value === 'v1beta1';
}

function toGoogleAIOptions(
  options: GoogleGenAIAllOptions
): GoogleAIPluginOptions {
  return {
    apiKey: options.apiKey,
    apiVersion: options.apiVersion,
    baseUrl: options.baseUrl,
    customHeaders: options.customHeaders,
    store: options.store,
    legacyResponseSchema: options.legacyResponseSchema,
    experimental_debugTraces: options.experimental_debugTraces,
  };
}

function toVertexAIOptions(
  options: GoogleGenAIAllOptions
): VertexPluginOptions {
  const { apiVersion } = options;
  if (apiVersion !== undefined && !isVertexApiVersion(apiVersion)) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message:
        `googleGenAI: apiVersion '${apiVersion}' isn't a Gemini platform ` +
        "API version: use 'v1' or 'v1beta1'.",
    });
  }
  return {
    apiKey: options.apiKey,
    apiVersion,
    projectId: options.projectId,
    location: options.location,
    googleAuth: options.googleAuth,
    store: options.store,
    legacyResponseSchema: options.legacyResponseSchema,
    experimental_debugTraces: options.experimental_debugTraces,
  };
}

/**
 * Model families only one backend serves. Without this, the other backend
 * would resolve them as Gemini models and fail with a confusing error.
 */
function checkModelBackend(name: string, enterprise: boolean) {
  if (
    !enterprise &&
    (imagen.isImagenModelName(name) ||
      veo.isVeoModelName(name) ||
      name === 'lyria-002')
  ) {
    throw new GenkitError({
      status: 'NOT_FOUND',
      message:
        `Model '${name}' is only available on the Gemini platform API: ` +
        'use googleGenAI({ enterprise: true }).',
    });
  }
  if (
    enterprise &&
    (antigravity.isAntigravityModelName(name) ||
      googleAIGemini.isGemmaModelName(name) ||
      googleAIGemini.isTranscribeModelName(name))
  ) {
    throw new GenkitError({
      status: 'NOT_FOUND',
      message:
        `Model '${name}' isn't available on the Gemini platform API: it ` +
        'needs the Gemini Developer API (enterprise: false).',
    });
  }
}

/**
 * The Gemini Developer API only has the `gemini-embedding-*` embedders; the
 * others (e.g. text-embedding-005, multimodalembedding@001) are only on the
 * Gemini platform API.
 */
function checkEmbedderBackend(name: string, enterprise: boolean) {
  if (!enterprise && !googleAIEmbedder.isEmbedderName(name)) {
    throw new GenkitError({
      status: 'NOT_FOUND',
      message:
        `Embedder '${name}' is only available on the Gemini platform API: ` +
        'use googleGenAI({ enterprise: true }).',
    });
  }
}

function checkedResolver(
  enterprise: boolean,
  resolve: (
    actionType: ActionType,
    actionName: string
  ) => Promise<ResolvableAction | undefined>
) {
  return async (actionType: ActionType, actionName: string) => {
    if (actionType === 'model' || actionType === 'background-model') {
      checkModelBackend(actionName, enterprise);
    } else if (actionType === 'embedder') {
      checkEmbedderBackend(actionName, enterprise);
    }
    return await resolve(actionType, actionName);
  };
}

/**
 * Gemini plugin for both Google backends: the Gemini Developer API (the
 * default) and the Gemini platform API (`enterprise: true`, or
 * `GOOGLE_GENAI_USE_ENTERPRISE=true`). Actions are named `googlegenai/...`.
 */
function googleGenAIPlugin(
  options: GoogleGenAIPluginOptions = {}
): GenkitPluginInstance {
  const allOptions: GoogleGenAIAllOptions = options;
  const enterprise = useEnterprise(allOptions);
  checkOptions(allOptions, enterprise);
  let listActionsCache: ActionMetadata[] | undefined;

  if (enterprise) {
    const vertexOptions = toVertexAIOptions(allOptions);
    return genkitPlugin({
      name: NAMESPACE,
      init: async () =>
        await vertexAIBackend.initializer(vertexOptions, NAMESPACE),
      resolve: checkedResolver(enterprise, (actionType, actionName) =>
        vertexAIBackend.resolver(
          actionType,
          actionName,
          vertexOptions,
          NAMESPACE
        )
      ),
      list: async () => {
        if (listActionsCache) return listActionsCache;
        listActionsCache = await vertexAIBackend.listActions(
          vertexOptions,
          NAMESPACE
        );
        return listActionsCache;
      },
    });
  }

  const googleAIOptions = toGoogleAIOptions(allOptions);
  return genkitPlugin({
    name: NAMESPACE,
    init: async () =>
      await googleAIBackend.initializer(googleAIOptions, NAMESPACE),
    resolve: checkedResolver(enterprise, (actionType, actionName) =>
      googleAIBackend.resolver(
        actionType,
        actionName,
        googleAIOptions,
        NAMESPACE
      )
    ),
    list: async () => {
      if (listActionsCache) return listActionsCache;
      listActionsCache = await googleAIBackend.listActions(
        googleAIOptions,
        NAMESPACE
      );
      return listActionsCache;
    },
  });
}

/**
 * A ref with the combined config schema, keeping the name and info of the
 * backend's ref. The overloads of `model()` carry the config types.
 */
function combinedRef(
  base: ModelReference<GenkitSchema>,
  configSchema: GenkitSchema,
  config: Record<string, unknown> | undefined
): ModelReference<GenkitSchema> {
  return modelRef({ name: base.name, info: base.info, configSchema, config });
}

// Overloads give each model family its config type: families on one backend
// get that backend's config, the others the combined config. The
// implementation signature is general, so the overloads (not a cast) carry
// the types.
function model(
  name: googleAIGemini.KnownGemmaModels | (googleAIGemini.GemmaModelName & {}),
  config?: googleAIGemini.GemmaConfig
): ModelReference<googleAIGemini.GemmaConfigSchemaType>;
function model(
  name:
    | googleAIGemini.KnownTtsModels
    | vertexAIGemini.KnownTtsModels
    | (googleAIGemini.TTSModelName & {}),
  config?: GoogleGenAITtsConfig
): ModelReference<GoogleGenAITtsConfigSchemaType>;
function model(
  name:
    | googleAIGemini.KnownTranscribeModels
    | (googleAIGemini.TranscribeModelName & {}),
  config?: googleAIGemini.GeminiTranscribeConfig
): ModelReference<googleAIGemini.GeminiTranscribeConfigSchemaType>;
function model(
  name:
    | googleAIGemini.KnownImageModels
    | vertexAIGemini.KnownImageModels
    | (googleAIGemini.ImageModelName & {}),
  config?: GoogleGenAIImageConfig
): ModelReference<GoogleGenAIImageConfigSchemaType>;
function model(
  name:
    | googleAIGemini.KnownVideoModels
    | vertexAIGemini.KnownVideoModels
    | (googleAIGemini.VideoModelName & {}),
  config?: GoogleGenAIVideoConfig
): ModelReference<GoogleGenAIVideoConfigSchemaType>;
function model(
  name:
    | googleAIGemini.KnownGeminiModels
    | vertexAIGemini.KnownGeminiModels
    | (googleAIGemini.GeminiModelName & {}),
  config?: GoogleGenAIGeminiConfig
): ModelReference<GoogleGenAIGeminiConfigSchemaType>;
function model(
  name: imagen.KnownModels | (imagen.ImagenModelName & {}),
  config?: imagen.ImagenConfig
): ModelReference<imagen.ConfigSchemaType>;
function model(
  name: veo.KnownModels | (veo.VeoModelName & {}),
  config?: veo.VeoConfig
): ModelReference<veo.VeoConfigSchemaType>;
function model(
  name:
    | googleAIDeepResearch.KnownModels
    | vertexAIDeepResearch.KnownModels
    | (googleAIDeepResearch.DeepResearchModelName & {}),
  config?: GoogleGenAIDeepResearchConfig
): ModelReference<GoogleGenAIDeepResearchConfigSchemaType>;
function model(
  name: vertexAILyria.KnownLyriaLegacyModels,
  config?: vertexAILyria.LyriaConfig
): ModelReference<vertexAILyria.LyriaConfigSchemaType>;
function model(
  name:
    | googleAILyria.KnownModels
    | vertexAILyria.KnownLyriaInteractionsModels
    | (googleAILyria.LyriaModelName & {}),
  config?: GoogleGenAILyriaConfig
): ModelReference<GoogleGenAILyriaConfigSchemaType>;
function model(
  name: antigravity.KnownModels | (antigravity.AntigravityModelName & {}),
  config?: antigravity.AntigravityConfig
): ModelReference<antigravity.AntigravityConfigSchemaType>;
function model(
  name: string,
  config?: Record<string, unknown>
): ModelReference<GenkitSchema>;
function model(
  name: string,
  config?: Record<string, unknown>
): ModelReference<GenkitSchema> {
  const version = checkModelName(name);
  // One backend only: that backend's ref and config.
  if (imagen.isImagenModelName(version)) {
    return imagen.model(version, config, NAMESPACE);
  }
  if (veo.isVeoModelName(version)) {
    return veo.model(version, config, NAMESPACE);
  }
  if (antigravity.isAntigravityModelName(version)) {
    return antigravity.model(version, config, NAMESPACE);
  }
  if (version === 'lyria-002') {
    return vertexAILyria.model(version, config, NAMESPACE);
  }
  if (
    googleAIGemini.isGemmaModelName(version) ||
    googleAIGemini.isTranscribeModelName(version)
  ) {
    return googleAIGemini.model(version, config, NAMESPACE);
  }
  // Both backends: the combined config. The info comes from the Gemini
  // Developer API ref (the default backend).
  if (googleAIDeepResearch.isDeepResearchModelName(version)) {
    return combinedRef(
      googleAIDeepResearch.model(version, {}, NAMESPACE),
      GoogleGenAIDeepResearchConfigSchema,
      config
    );
  }
  if (googleAILyria.isLyriaModelName(version)) {
    return combinedRef(
      googleAILyria.model(version, {}, NAMESPACE),
      GoogleGenAILyriaConfigSchema,
      config
    );
  }
  const base = googleAIGemini.model(version, {}, NAMESPACE);
  if (googleAIGemini.isTTSModelName(version)) {
    return combinedRef(base, GoogleGenAITtsConfigSchema, config);
  }
  if (googleAIGemini.isImageModelName(version)) {
    return combinedRef(base, GoogleGenAIImageConfigSchema, config);
  }
  if (googleAIGemini.isVideoModelName(version)) {
    return combinedRef(base, GoogleGenAIVideoConfigSchema, config);
  }
  return combinedRef(base, GoogleGenAIGeminiConfigSchema, config);
}

/**
 * An embedder ref with the combined config. `gemini-embedding-*` names get
 * the Gemini Developer API's info, the others (e.g. text-embedding-005 and
 * multimodalembedding@001, only on the Gemini platform API) the platform's.
 */
function embedder(
  name:
    | googleAIEmbedder.KnownModels
    | vertexAIEmbedder.KnownModels
    | (vertexAIEmbedder.EmbedderModelName & {}),
  config?: GoogleGenAIEmbeddingConfig
): EmbedderReference<GoogleGenAIEmbeddingConfigSchemaType> {
  const version = checkModelName(name);
  const base = googleAIEmbedder.isEmbedderName(version)
    ? googleAIEmbedder.model(version, {}, NAMESPACE)
    : vertexAIEmbedder.model(
        version,
        { multimodal: config?.multimodal },
        NAMESPACE
      );
  return embedderRef({
    name: base.name,
    info: base.info,
    configSchema: GoogleGenAIEmbeddingConfigSchema,
    config,
  });
}

/**
 * Gemini plugin for both Google backends: the Gemini Developer API (the
 * default) and the Gemini platform API (`enterprise: true`, or
 * `GOOGLE_GENAI_USE_ENTERPRISE=true`).
 *
 * ```ts
 * const ai = genkit({ plugins: [googleGenAI()] });
 * await ai.generate({
 *   model: googleGenAI.model('gemini-3.8-flash'),
 *   prompt: 'Hi',
 * });
 * ```
 */
export const googleGenAI = Object.assign(googleGenAIPlugin, {
  model,
  embedder,
});

export type GoogleGenAIPlugin = typeof googleGenAI;

export default googleGenAI;
