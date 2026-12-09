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

import { ActionMetadata, modelActionMetadata, z } from 'genkit';
import { ModelAction, ModelInfo, ModelReference, modelRef } from 'genkit/model';
import { model as pluginModel } from 'genkit/plugin';
import type { InferOutput } from 'genkit/schema';
import {
  ensureToolIds,
  fromInteractionSync,
  toInteractionResponseFormat,
  toInteractionSteps,
  withBasicUsageStats,
} from '../common/interaction-converters.js';
import { openEnum } from '../common/types.js';
import {
  GEMINI_DEVELOPER_API,
  NEEDS_ENTERPRISE,
  isKnownKey,
  refuseConfigFields,
} from '../common/utils.js';
import { createInteraction } from './client.js';
import {
  ClientOptions,
  CreateInteractionRequest,
  GoogleAIPluginOptions,
  Model,
} from './types.js';
import {
  DEFAULT_NAMESPACE,
  calculateApiKey,
  checkApiKey,
  checkModelName,
  extractVersion,
  modelName,
  type PluginNamespace,
} from './utils.js';

export const LyriaConfigSchema = z
  .object({
    apiKey: z
      .string()
      .describe('Override the API key provided at plugin initialization.')
      .optional(),
    baseUrl: z
      .string()
      .describe(
        'Overrides the plugin-configured or default baseUrl, if specified.'
      )
      .optional(),
    apiVersion: z
      .string()
      .describe(
        'Overrides the plugin-configured or default apiVersion, if specified.'
      )
      .optional(),
    responseModalities: z
      .array(openEnum(['TEXT', 'IMAGE', 'AUDIO']))
      .describe(
        'The modalities to be used in response. Defaults to AUDIO and TEXT for Lyria.'
      )
      .optional(),
  })
  .passthrough();

export type LyriaConfigSchemaType = typeof LyriaConfigSchema;
export type LyriaConfig = InferOutput<LyriaConfigSchemaType>;

type ConfigSchemaType = LyriaConfigSchemaType;

function commonRef(
  name: string,
  info?: ModelInfo,
  configSchema: ConfigSchemaType = LyriaConfigSchema
): ModelReference<ConfigSchemaType> {
  // `model()` re-creates known refs under the requested namespace.
  return modelRef({
    name: `${DEFAULT_NAMESPACE}/${name}`,
    configSchema,
    info: info ?? {
      supports: {
        multiturn: false,
        media: true, // Lyria supports images as multimodal input
        tools: false,
        toolChoice: false,
        systemRole: false,
        output: ['media', 'text'],
      },
    },
  });
}

const GENERIC_MODEL = commonRef('lyria-3');

const KNOWN_MODELS = {
  'lyria-3.5': commonRef('lyria-3.5'),
  'lyria-3-clip-preview': commonRef('lyria-3-clip-preview'),
  'lyria-3-pro-preview': commonRef('lyria-3-pro-preview'),
} as const;

export type KnownModels = keyof typeof KNOWN_MODELS;

export type LyriaModelName = `lyria-${string}`;
export function isLyriaModelName(value?: string): value is LyriaModelName {
  return !!value?.startsWith('lyria-');
}

export function model(
  version: string,
  config: LyriaConfig = {},
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ModelReference<ConfigSchemaType> {
  const name = checkModelName(version);

  if (isKnownKey(name, KNOWN_MODELS)) {
    const known = KNOWN_MODELS[name];
    return modelRef({
      name: `${namespace}/${name}`,
      config,
      configSchema: known.configSchema,
      info: known.info,
    });
  }

  return modelRef({
    name: `${namespace}/${name}`,
    config,
    configSchema: LyriaConfigSchema,
    info: { ...GENERIC_MODEL.info },
  });
}

export function listActions(
  models: Model[],
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ActionMetadata[] {
  return (
    models
      .filter((m) => isLyriaModelName(modelName(m.name)))
      // lyria-realtime-exp only lists bidiGenerateMusic (a streaming API this
      // plugin doesn't call); every callable Lyria model lists generateContent.
      .filter((m) => m.supportedGenerationMethods?.includes('generateContent'))
      .filter((m) => !m.description || !m.description.includes('deprecated'))
      .map((m) => {
        const ref = model(m.name, {}, namespace);
        return modelActionMetadata({
          name: ref.name,
          info: ref.info,
          configSchema: ref.configSchema,
        });
      })
  );
}

export function listKnownModels(
  options?: GoogleAIPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
) {
  return Object.keys(KNOWN_MODELS).map((name: string) =>
    defineModel(name, options, namespace)
  );
}

export function defineModel(
  name: string,
  pluginOptions?: GoogleAIPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ModelAction<LyriaConfigSchemaType> {
  checkApiKey(pluginOptions?.apiKey);
  const ref = model(name, {}, namespace);
  const clientOptions: ClientOptions = {
    apiVersion: pluginOptions?.apiVersion,
    baseUrl: pluginOptions?.baseUrl,
    customHeaders: pluginOptions?.customHeaders,
    experimental_debugTraces: pluginOptions?.experimental_debugTraces,
  };

  return pluginModel(
    {
      name: ref.name,
      ...ref.info,
      configSchema: ref.configSchema,
    },
    async (request) => {
      const {
        apiKey: apiKeyConfig,
        baseUrl,
        apiVersion,
        responseModalities,
        ...rest
      } = request.config || {};
      // Gemini platform API fields (googleGenAI's combined config;
      // negativePrompt, seed and sampleCount are lyria-002's).
      refuseConfigFields(
        namespace,
        {
          location: rest.location,
          negativePrompt: rest.negativePrompt,
          seed: rest.seed,
          sampleCount: rest.sampleCount,
        },
        GEMINI_DEVELOPER_API,
        NEEDS_ENTERPRISE
      );

      const apiKey = calculateApiKey(pluginOptions?.apiKey, apiKeyConfig);
      const newClientOptions: ClientOptions = {
        ...clientOptions,
        apiKey,
        baseUrl: baseUrl || clientOptions.baseUrl,
        apiVersion: apiVersion || clientOptions.apiVersion,
      };

      const messages = structuredClone(request.messages);

      const req: CreateInteractionRequest = {
        model: extractVersion(ref),
        input: toInteractionSteps(ensureToolIds(messages)),
        // Audio and the lyrics/caption text by default.
        response_format: toInteractionResponseFormat({
          modalities: responseModalities ?? ['AUDIO', 'TEXT'],
        }),
        ...rest,
      };

      const response = await createInteraction(apiKey, req, newClientOptions);

      return withBasicUsageStats(
        fromInteractionSync(response),
        request.messages
      );
    }
  );
}

export const TEST_ONLY = { KNOWN_MODELS };
