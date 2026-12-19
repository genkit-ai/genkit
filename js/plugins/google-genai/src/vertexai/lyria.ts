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
  GenerateRequest,
  GenerateResponseData,
  modelActionMetadata,
  modelRef,
  ModelReference,
  z,
} from 'genkit';
import { ModelAction, ModelInfo } from 'genkit/model';
import { model as pluginModel } from 'genkit/plugin';
import type { InferOutput } from 'genkit/schema';
import {
  ensureToolIds,
  fromInteractionSync,
  toInteractionResponseFormat,
  toInteractionSteps,
  withBasicUsageStats,
} from '../common/interaction-converters.js';
import { CreateInteractionRequest } from '../common/interaction-types.js';
import { openEnum } from '../common/types.js';
import {
  GEMINI_PLATFORM_API,
  isKnownKey,
  refuseConfigFields,
} from '../common/utils.js';
import { createInteraction, lyriaPredict } from './client.js';
import { fromLyriaResponse, toLyriaPredictRequest } from './converters.js';
import { ClientOptions, Model, VertexPluginOptions } from './types.js';
import {
  calculateRequestOptions,
  checkModelName,
  DEFAULT_NAMESPACE,
  extractVersion,
  modelName,
  shouldUseLegacyEndpoint,
  type PluginNamespace,
  type RequestClientOptions,
} from './utils.js';

export const LyriaConfigSchema = z
  .object({
    negativePrompt: z
      .string()
      .optional()
      .describe(
        'Optional. A description of what to exclude from the generated audio.'
      ),
    seed: z
      .number()
      .optional()
      .describe(
        'Optional. A seed for deterministic generation. If provided, the model will attempt to produce the same audio given the same prompt and other parameters. Cannot be used with sample_count in the same request.'
      ),
    sampleCount: z
      .number()
      .optional()
      .describe(
        'Optional. The number of audio samples to generate. Default is 1 if not specified and seed is not used. Cannot be used with seed in the same request.'
      ),
    location: z
      .string()
      .describe(
        'Lyria is only available in global. If you initialize your plugin with a different region, you must set this to global.'
      )
      .optional(),
  })
  .passthrough();
export type LyriaConfigSchemaType = typeof LyriaConfigSchema;
export type LyriaConfig = InferOutput<LyriaConfigSchemaType>;

export const Lyria3ConfigSchema = z
  .object({
    location: z
      .string()
      .describe(
        'Lyria is only available in global. If you initialize your plugin with a different region, you must set this to global.'
      )
      .optional(),
    responseModalities: z
      .array(openEnum(['TEXT', 'IMAGE', 'AUDIO']))
      .describe(
        "The modalities to be used in response. When not set, the server's default (AUDIO and TEXT) is used."
      )
      .optional(),
  })
  .passthrough();
export type Lyria3ConfigSchemaType = typeof Lyria3ConfigSchema;
export type Lyria3Config = InferOutput<Lyria3ConfigSchemaType>;

type ConfigSchemaType = LyriaConfigSchemaType | Lyria3ConfigSchemaType;
type ConfigSchema = InferOutput<ConfigSchemaType>;

function commonRef(
  name: string,
  info?: ModelInfo,
  configSchema: ConfigSchemaType = Lyria3ConfigSchema
): ModelReference<ConfigSchemaType> {
  // `model()` re-creates known refs under the requested namespace.
  return modelRef({
    name: `${DEFAULT_NAMESPACE}/${name}`,
    configSchema,
    info: info ?? {
      supports: {
        media: true,
        multiturn: false,
        tools: false,
        systemRole: false,
        output: ['text', 'media'],
      },
    },
  });
}

const GENERIC_MODEL = commonRef('lyria');
const GENERIC_LEGACY_MODEL = commonRef(
  'lyria-002',
  {
    supports: {
      media: true,
      multiturn: false,
      tools: false,
      systemRole: false,
      output: ['media'],
    },
  },
  LyriaConfigSchema
);

const KNOWN_LYRIA_LEGACY_MODELS = {
  'lyria-002': commonRef(
    'lyria-002',
    { ...GENERIC_LEGACY_MODEL.info },
    LyriaConfigSchema
  ),
} as const;
export type KnownLyriaLegacyModels = keyof typeof KNOWN_LYRIA_LEGACY_MODELS; // For autocorrect
export type LyriaLegacyModelName = `lyria-002`;

const KNOWN_LYRIA_INTERACTIONS_MODELS = {
  'lyria-3-clip-preview': commonRef('lyria-3-clip-preview'),
  'lyria-3-pro-preview': commonRef('lyria-3-pro-preview'),
} as const;
export type KnownLyriaInteractionsModels =
  keyof typeof KNOWN_LYRIA_INTERACTIONS_MODELS;

const KNOWN_MODELS = {
  ...KNOWN_LYRIA_LEGACY_MODELS,
  ...KNOWN_LYRIA_INTERACTIONS_MODELS,
};
export type KnownModels = keyof typeof KNOWN_MODELS;

// Models we no longer suggest, but that still work: they still resolve and
// are still registered as actions, but aren't in the KnownModels type, so
// they don't show up in autocomplete. Set `stage` on each one (keeping the
// default `supports`). Remove a model once the server returns 404 for it.
const HIDDEN_MODELS = {} as const;

const ALL_MODELS = {
  ...HIDDEN_MODELS,
  ...KNOWN_MODELS,
};

export type LyriaModelName = `lyria-${string}`;
export function isLyriaModelName(value?: string): value is LyriaModelName {
  return !!value?.startsWith('lyria-');
}

export function model(
  version: string,
  config: ConfigSchema = {},
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ModelReference<ConfigSchemaType> {
  const name = checkModelName(version);

  if (isKnownKey(name, ALL_MODELS)) {
    const known = ALL_MODELS[name];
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
    configSchema: Lyria3ConfigSchema,
    info: { ...GENERIC_MODEL.info },
  });
}

export function listActions(
  models: Model[],
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ActionMetadata[] {
  return models
    .filter((m: Model) => isLyriaModelName(modelName(m.name)))
    .map((m: Model) => {
      const ref = model(m.name, {}, namespace);
      return modelActionMetadata({
        name: ref.name,
        info: ref.info,
        configSchema: ref.configSchema,
      });
    });
}

export function listKnownModels(
  clientOptions: ClientOptions,
  pluginOptions?: VertexPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
) {
  return Object.keys(ALL_MODELS).map((name: string) =>
    defineModel(name, clientOptions, pluginOptions, namespace)
  );
}

export function defineModel(
  name: string,
  clientOptions: ClientOptions,
  pluginOptions?: VertexPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ModelAction<ConfigSchemaType> {
  const ref = model(name, {}, namespace);

  return pluginModel(
    {
      name: ref.name,
      ...ref.info,
      configSchema: ref.configSchema,
    },
    async (request, { abortSignal }) => {
      // A Gemini Developer API option (googleGenAI's combined config); the
      // endpoint comes from the location.
      refuseConfigFields(
        namespace,
        { baseUrl: request.config?.baseUrl },
        GEMINI_PLATFORM_API,
        'Set the location instead, or use the Gemini Developer API: ' +
          'googleGenAI({ enterprise: false }).'
      );
      const clientOpt = calculateRequestOptions(
        { ...clientOptions, signal: abortSignal },
        request.config
      );
      // Dispatch on the model name rather than narrowing `request`: the two
      // config types are loose objects with all-optional fields, so TS treats
      // them as mutually assignable and a type guard can't tell them apart.
      // The model name determines which config schema applies, so narrowing
      // the request's config type here is safe.
      if (shouldUseLegacyEndpoint(name)) {
        return generateLegacyLyria(
          ref,
          request as GenerateRequest<LyriaConfigSchemaType>,
          clientOpt
        );
      }
      return generateLyria3(
        ref,
        request as GenerateRequest<Lyria3ConfigSchemaType>,
        clientOpt
      );
    }
  );
}

async function generateLegacyLyria(
  ref: ModelReference<ConfigSchemaType>,
  request: GenerateRequest<LyriaConfigSchemaType>,
  clientOpt: RequestClientOptions
): Promise<GenerateResponseData> {
  const lyriaPredictRequest = toLyriaPredictRequest(request);

  const response = await lyriaPredict(
    extractVersion(ref),
    lyriaPredictRequest,
    clientOpt
  );

  if (!response.predictions || response.predictions.length == 0) {
    throw new Error(
      'Model returned no predictions. Possibly due to content filters.'
    );
  }

  return fromLyriaResponse(response, request);
}

async function generateLyria3(
  ref: ModelReference<ConfigSchemaType>,
  request: GenerateRequest<Lyria3ConfigSchemaType>,
  clientOpt: RequestClientOptions
): Promise<GenerateResponseData> {
  const messages = [...request.messages];
  if (messages.length === 0) throw new Error('No messages provided');

  const {
    // Applied to the client options (calculateRequestOptions).
    apiKey: _apiKey,
    apiVersion: _apiVersion,
    location: _location,
    responseModalities,
    // Fields the plugin doesn't know are sent as given.
    ...rest
  } = request.config ?? {};

  const req: CreateInteractionRequest = {
    model: extractVersion(ref),
    input: toInteractionSteps(ensureToolIds(messages)),
    // Nothing by default: the server returns the lyrics, caption and
    // audio. An audio entry without a `bit_rate` is rejected here
    // with a 400 ("bit_rate must be positive", seen live Oct 2026),
    // although the Gemini API accepts it.
    response_format: toInteractionResponseFormat({
      modalities: responseModalities,
    }),
    ...rest,
  };

  // Lyria 3 is only on global (the default location).
  const response = await createInteraction(req, clientOpt);

  return withBasicUsageStats(fromInteractionSync(response), request.messages);
}

export const TEST_ONLY = {
  GENERIC_MODEL,
  KNOWN_MODELS,
  KNOWN_LYRIA_LEGACY_MODELS,
  KNOWN_LYRIA_INTERACTIONS_MODELS,
  HIDDEN_MODELS,
  ALL_MODELS,
};
