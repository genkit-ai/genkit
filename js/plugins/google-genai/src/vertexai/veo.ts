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
  ModelReference,
  modelActionMetadata,
  modelRef,
  z,
} from 'genkit';
import { BackgroundModelAction, ModelInfo } from 'genkit/model';
import { backgroundModel as pluginBackgroundModel } from 'genkit/plugin';
import type { InferOutput } from 'genkit/schema';
import { openEnum } from '../common/types.js';
import { isKnownKey } from '../common/utils.js';
import { veoCheckOperation, veoPredict } from './client.js';
import {
  fromVeoOperation,
  toVeoLocation,
  toVeoModel,
  toVeoOperationRequest,
  toVeoPredictRequest,
} from './converters.js';
import { ClientOptions, Model, VertexPluginOptions } from './types.js';
import {
  DEFAULT_NAMESPACE,
  applyContextOverrides,
  calculateRequestOptions,
  checkModelName,
  extractVersion,
  type PluginNamespace,
} from './utils.js';

export const VeoConfigSchema = z
  .object({
    sampleCount: z.number().optional().describe('Number of output videos'),
    storageUri: z
      .string()
      .optional()
      .describe('The gcs bucket where to save the generated videos'),
    fps: z
      .number()
      .optional()
      .describe('Frames per second for video generation'),
    durationSeconds: z
      .number()
      .optional()
      .describe('Duration of the clip for video generation in seconds'),
    seed: z
      .number()
      .optional()
      .describe(
        'The RNG seed. If RNG seed is exactly same for each request with unchanged ' +
          'inputs, the prediction results will be consistent. Otherwise, a random RNG ' +
          'seed will be used each time to produce a different result. If the sample ' +
          'count is greater than 1, random seeds will be used for each sample.'
      ),
    aspectRatio: openEnum(['9:16', '16:9'])
      .optional()
      .describe('The aspect ratio for the generated video'),
    resolution: openEnum(['720p', '1080p'])
      .optional()
      .describe(
        'The resolution for the generated video. The supported values ' +
          'depend on the model (e.g. 4k on some models).'
      ),
    // The server doesn't reject unknown values: it treats them like
    // allow_all (checked live, Dec 2026), so the description says so.
    personGeneration: openEnum(['allow_none', 'allow_adult', 'allow_all'])
      .optional()
      .describe(
        'Who may appear in the video: allow_none (no people), allow_adult ' +
          '(adults only) or allow_all (anyone, including children). ' +
          'dont_allow is the old name for allow_none. Leaving this out, or ' +
          'any other value (including typos), means allow_all.'
      ),
    pubsubTopic: z
      .string()
      .optional()
      .describe('The pubsub topic to publish the video generation progress to'),
    negativePrompt: z
      .string()
      .optional()
      .describe(
        'In addition to the text context, negative prompts can be explicitly stated here to help generate the video'
      ),
    enhancePrompt: z
      .boolean()
      .optional()
      .describe(
        'If true, the prompt will be improved before it is used to generate videos. ' +
          'The RNG seed, if provided, will not result in consistent results if prompts are enhanced.'
      ),
    generateAudio: z
      .boolean()
      .optional()
      .describe('If true, audio will be generated along with the video'),
    compressionQuality: z
      .enum(['optimized', 'lossless'])
      .default('optimized')
      .optional()
      .describe('Compression quality of the generated video'),
    resizeMode: z
      .enum(['pad', 'crop'])
      .default('pad')
      .optional()
      .describe('The resize mode that the model uses to resize the video'),
    location: z
      .string()
      .describe(
        'Overrides the plugin-configured Google Cloud location, e.g. ' +
          'us-central1 or global.'
      )
      .optional(),
  })
  .passthrough();
export type VeoConfigSchemaType = typeof VeoConfigSchema;
export type VeoConfig = InferOutput<VeoConfigSchemaType>;

// This contains all the Veo config schema types
type ConfigSchemaType = VeoConfigSchemaType;

// `longRunning` isn't in ModelInfo's `supports` type, but Genkit requires it
// at runtime for background models (generateOperation). Declaring `supports`
// separately keeps it without a cast (excess-property checks only apply to
// object literals written in place).
const VEO_SUPPORTS = {
  media: true,
  multiturn: false,
  tools: false,
  systemRole: false,
  output: ['media'],
  longRunning: true,
};
const VEO_INFO: ModelInfo = { supports: VEO_SUPPORTS };

function commonRef(
  name: string,
  info: ModelInfo = VEO_INFO,
  configSchema: ConfigSchemaType = VeoConfigSchema
): ModelReference<ConfigSchemaType> {
  // `model()` re-creates known refs under the requested namespace.
  return modelRef({
    name: `${DEFAULT_NAMESPACE}/${name}`,
    configSchema,
    info,
  });
}

const GENERIC_MODEL = commonRef('veo');

const KNOWN_MODELS = {
  'veo-3.1-lite-generate-001': commonRef('veo-3.1-lite-generate-001'),
  'veo-3.1-fast-generate-001': commonRef('veo-3.1-fast-generate-001'),
  'veo-3.1-generate-001': commonRef('veo-3.1-generate-001'),
} as const;
export type KnownModels = keyof typeof KNOWN_MODELS; // For autocomplete

// Models we no longer suggest, but that still work: they still resolve and
// are still registered as actions, but aren't in the KnownModels type, so
// they don't show up in autocomplete. Set `stage` on each one (keeping the
// default `supports`). Remove a model once the server returns 404 for it.
const HIDDEN_MODELS = {} as const;

const ALL_MODELS = {
  ...HIDDEN_MODELS,
  ...KNOWN_MODELS,
};

export type VeoModelName = `veo-${string}`;
export function isVeoModelName(value?: string): value is VeoModelName {
  return !!value?.startsWith('veo-');
}

export function model(
  version: string,
  config: VeoConfig = {},
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ModelReference<ConfigSchemaType> {
  const name = checkModelName(version);

  if (isKnownKey(name, ALL_MODELS)) {
    const known = ALL_MODELS[name];
    return modelRef({
      name: `${namespace}/${name}`,
      info: known.info,
      configSchema: known.configSchema,
      config,
    });
  }

  return modelRef({
    name: `${namespace}/${name}`,
    config,
    configSchema: VeoConfigSchema,
    info: { ...GENERIC_MODEL.info },
  });
}

// Takes a full list of models, filters for current Veo models only
// and returns a modelActionMetadata for each.
export function listActions(
  models: Model[],
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ActionMetadata[] {
  return models
    .filter((m: Model) => isVeoModelName(m.name))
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
): BackgroundModelAction<VeoConfigSchemaType> {
  const ref = model(name, {}, namespace);

  return pluginBackgroundModel({
    name: ref.name,
    ...ref.info,
    configSchema: ref.configSchema,
    async start(request, options) {
      const clientOpt = applyContextOverrides(
        calculateRequestOptions(clientOptions, request.config),
        options?.context
      );
      const veoPredictRequest = toVeoPredictRequest(request);

      const response = await veoPredict(
        extractVersion(ref),
        veoPredictRequest,
        clientOpt
      );

      return fromVeoOperation(response);
    },
    async check(operation, options) {
      // Poll the location the operation lives in (it's in the name the
      // server returned; another location rejects the name). A location
      // given in the call still wins. Nothing secret is read from the
      // operation: API keys must still be passed on each call.
      const checkClientOptions = applyContextOverrides(
        calculateRequestOptions(clientOptions, {
          location: toVeoLocation(operation),
        }),
        options?.context
      );
      const response = await veoCheckOperation(
        toVeoModel(operation),
        toVeoOperationRequest(operation),
        checkClientOptions
      );
      return fromVeoOperation(response);
    },
  });
}

export const TEST_ONLY = {
  GENERIC_MODEL,
  KNOWN_MODELS,
  HIDDEN_MODELS,
  ALL_MODELS,
};
