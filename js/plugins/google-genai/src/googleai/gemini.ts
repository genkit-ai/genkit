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
  GENKIT_UI_METADATA,
  GENKIT_UI_WIDGETS,
  GenkitError,
  annotateSchema,
  modelActionMetadata,
  z,
} from 'genkit';
import { logger } from 'genkit/logging';
import {
  CandidateData,
  ModelAction,
  ModelInfo,
  ModelReference,
  getBasicUsageStats,
  modelRef,
} from 'genkit/model';
import { model as pluginModel } from 'genkit/plugin';
import type { InferOutput } from 'genkit/schema';
import {
  fromGeminiCandidate,
  toGeminiFunctionModeEnum,
  toGeminiMessage,
  toGeminiSystemInstruction,
  toGeminiTool,
} from '../common/converters.js';
import {
  applyLatLngToGoogleMapsTools,
  createInteractionChunkConverter,
  ensureToolIds,
  fromInteractionSync,
  mergeStreamedAudio,
  removeId3FromAudio,
  selectInteractionInput,
  toInteractionConfigTool,
  toInteractionGenerationConfig,
  toInteractionResponseFormat,
  toInteractionSafetySettings,
  toInteractionSteps,
  toInteractionTool,
  toInteractionToolChoice,
  withBasicUsageStats,
} from '../common/interaction-converters.js';
import {
  InteractionTool,
  ModelGenerationConfig,
} from '../common/interaction-types.js';
import { isKnownKey, warnDroppedConfigField } from '../common/utils.js';
import {
  createInteraction,
  createInteractionStream,
  generateContent,
  generateContentStream,
} from './client.js';
import {
  ClientOptions,
  CreateInteractionRequest,
  Content as GeminiMessage,
  GenerateContentRequest,
  GenerateContentResponse,
  GenerationConfig,
  GoogleAIPluginOptions,
  Model,
  SafetySetting,
  Tool,
  ToolConfig,
} from './types.js';
import {
  DEFAULT_NAMESPACE,
  calculateApiKey,
  calculateRequestOptions,
  checkApiKey,
  checkModelName,
  cleanSchema,
  extractVersion,
  isObject,
  removeClientOptionOverrides,
  type PluginNamespace,
} from './utils.js';

/**
 * See https://ai.google.dev/gemini-api/docs/safety-settings#safety-filters.
 */
const SafetySettingsSchema = z
  .object({
    category: z.enum([
      'HARM_CATEGORY_UNSPECIFIED',
      'HARM_CATEGORY_HATE_SPEECH',
      'HARM_CATEGORY_SEXUALLY_EXPLICIT',
      'HARM_CATEGORY_HARASSMENT',
      'HARM_CATEGORY_DANGEROUS_CONTENT',
    ]),
    threshold: z.enum([
      'BLOCK_LOW_AND_ABOVE',
      'BLOCK_MEDIUM_AND_ABOVE',
      'BLOCK_ONLY_HIGH',
      'BLOCK_NONE',
    ]),
  })
  .passthrough();

const VoiceConfigSchema = z
  .object({
    prebuiltVoiceConfig: z
      .object({
        // TODO: Make this an array of objects so we can also specify the description
        // for each voiceName.
        voiceName: z
          .union([
            z.enum([
              'Zephyr',
              'Puck',
              'Charon',
              'Kore',
              'Fenrir',
              'Leda',
              'Orus',
              'Aoede',
              'Callirrhoe',
              'Autonoe',
              'Enceladus',
              'Iapetus',
              'Umbriel',
              'Algieba',
              'Despina',
              'Erinome',
              'Algenib',
              'Rasalgethi',
              'Laomedeia',
              'Achernar',
              'Alnilam',
              'Schedar',
              'Gacrux',
              'Pulcherrima',
              'Achird',
              'Zubenelgenubi',
              'Vindemiatrix',
              'Sadachbia',
              'Sadaltager',
              'Sulafat',
            ]),
            // To allow any new string values
            z.string(),
          ])
          .describe('Name of the preset voice to use')
          .optional(),
      })
      .passthrough()
      .describe('Configuration for the prebuilt speaker to use')
      .optional(),
  })
  .passthrough()
  .describe('Configuration for the voice to use');

export const GeminiConfigSchema = z.looseObject({
  version: z
    .string()
    .describe('A specific version of a model family, e.g. `gemini-3.6-flash`.')
    .optional(),
  temperature: z
    .number()
    .min(0)
    .max(2)
    .describe(
      'Controls the degree of randomness in token selection. A lower value is ' +
        'good for a more predictable response. A higher value leads to more ' +
        'diverse or unexpected results. The default value is 1.0.'
    )
    .optional(),
  maxOutputTokens: z
    .number()
    .describe('The maximum number of tokens to include in the response.')
    .optional(),
  topK: z
    .number()
    .describe('The maximum number of tokens to consider when sampling.')
    .optional(),
  topP: z
    .number()
    .min(0)
    .max(1)
    .describe(
      'Decides how many possible words to consider. A higher value means ' +
        'that the model looks at more possible words, even the less likely ' +
        'ones, which makes the generated text more diverse. The default value is 0.95.'
    )
    .optional(),
  stopSequences: z
    .array(z.string())
    .max(5)
    .describe(
      'Set of character sequences (up to 5) that will stop output generation.'
    )
    .optional(),
  apiKey: z
    .string()
    .describe('Overrides the plugin-configured API key, if specified.')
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
  safetySettings: annotateSchema(
    z
      .array(SafetySettingsSchema)
      .describe(
        'Adjust how likely you are to see responses that could be harmful. ' +
          'Content is blocked based on the probability that it is harmful.'
      )
      .optional(),
    { [GENKIT_UI_METADATA.WIDGET]: GENKIT_UI_WIDGETS.SAFETY_SETTINGS }
  ),
  codeExecution: z
    .union([z.boolean(), z.strictObject({})])
    .describe('Enables the model to generate and run code.')
    .optional(),
  functionCallingConfig: z
    .object({
      mode: z.enum(['MODE_UNSPECIFIED', 'AUTO', 'ANY', 'NONE']).optional(),
      allowedFunctionNames: z.array(z.string()).optional(),
    })
    .passthrough()
    .describe(
      'Controls how the model uses the provided tools (function declarations). ' +
        'With AUTO (Default) mode, the model decides whether to generate a ' +
        'natural language response or suggest a function call based on the ' +
        'prompt and context. With ANY, the model is constrained to always ' +
        'predict a function call and guarantee function schema adherence. ' +
        'With NONE, the model is prohibited from making function calls.'
    )
    .optional(),
  responseModalities: z
    .array(z.enum(['TEXT', 'IMAGE', 'AUDIO']))
    .describe('The modalities to be used in response.')
    .optional(),
  googleSearchRetrieval: z // some models use this, some use just googleSearch
    .union([z.boolean(), z.looseObject({})])
    .describe(
      'Retrieve public web data for grounding, powered by Google Search.'
    )
    .optional(),
  googleSearch: z
    .union([z.boolean(), z.looseObject({})])
    .describe(
      'Retrieve public web data for grounding, powered by Google Search.'
    )
    .optional(),
  fileSearch: z
    .object({
      fileSearchStoreNames: z
        .array(z.string())
        .describe(
          'The names of the fileSearchStores to retrieve from. ' +
            'Example: fileSearchStores/my-file-search-store-123'
        ),
      metadataFilter: z
        .string()
        .optional()
        .describe(
          'Metadata filter to apply to the semantic retrieval documents and chunks.'
        ),
      topK: z
        .number()
        .optional()
        .describe('The number of semantic retrieval chunks to retrieve.'),
    })
    .passthrough()
    .optional(),
  urlContext: z
    .union([z.boolean(), z.looseObject({})])
    .describe('Return grounding metadata from links included in the query')
    .optional(),
  retrievalConfig: z
    .object({
      latLng: z
        .object({
          latitude: z.number().optional(),
          longitude: z.number().optional(),
        })
        .optional(),
      languageCode: z.string().optional(),
    })
    .passthrough()
    .describe('Configuration for retrieval tools.')
    .optional(),
  serviceTier: z
    .union([z.enum(['standard', 'flex', 'priority']), z.string()])
    .describe('Service tier for the Gemini API.')
    .optional(),
  previousInteractionId: z
    .string()
    .describe('The ID of the previous interaction, if any.')
    .optional(),
  store: z
    .boolean()
    .describe(
      'Interactions API models: whether to store the interaction for later ' +
        'retrieval (defaults to false). generateContent models: whether ' +
        "the server logs the request for the API key's project; sent only " +
        "when set (otherwise the project's logging setting applies)."
    )
    .optional(),
  thinkingConfig: z
    .object({
      includeThoughts: z
        .boolean()
        .describe(
          'Indicates whether to include thoughts in the response.' +
            'If true, thoughts are returned only if the model supports ' +
            'thought and thoughts are available.'
        )
        .optional(),
      thinkingBudget: z
        .number()
        .min(0)
        .max(24576)
        .describe(
          'For Gemini 2.5 - Indicates the thinking budget in tokens. 0 is DISABLED. ' +
            '-1 is AUTOMATIC. The default values and allowed ranges are model ' +
            'dependent. The thinking budget parameter gives the model guidance ' +
            'on the number of thinking tokens it can use when generating a ' +
            'response. A greater number of tokens is typically associated with ' +
            'more detailed thinking, which is needed for solving more complex ' +
            'tasks. '
        )
        .optional(),
      thinkingLevel: z
        .enum(['MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH'])
        .describe(
          'For Gemini 3.0 and later - Indicates the thinking level. A higher ' +
            'level is associated with more detailed thinking, which is needed ' +
            'for solving more complex tasks. Supported levels depend on the ' +
            'model (e.g. XHIGH on gemini-4-neon and gemini-4-hydrogen; no ' +
            'MINIMAL on Gemini 4 models).'
        )
        .optional(),
    })
    .passthrough()
    .optional(),
});
export type GeminiConfigSchemaType = typeof GeminiConfigSchema;
export type GeminiConfig = InferOutput<GeminiConfigSchemaType>;

export const GeminiTtsConfigSchema = GeminiConfigSchema.extend({
  speechConfig: z
    .object({
      voiceConfig: VoiceConfigSchema.optional(),
      multiSpeakerVoiceConfig: z
        .object({
          speakerVoiceConfigs: z
            .array(
              z
                .object({
                  speaker: z.string().describe('Name of the speaker to use'),
                  voiceConfig: VoiceConfigSchema,
                })
                .passthrough()
                .describe(
                  'Configuration for a single speaker in a multi speaker setup'
                )
            )
            .describe('Configuration for all the enabled speaker voices'),
        })
        .passthrough()
        .describe('Configuration for multi-speaker setup')
        .optional(),
    })
    .passthrough()
    .describe('Speech generation config')
    .optional(),
  audioFormat: z
    .object({
      mimeType: z
        .union([
          z.enum(['audio/wav', 'audio/l16', 'audio/mulaw', 'audio/alaw']),
          // Allows other formats. `string & {}` (rather than z.string()) keeps
          // the listed ones in TypeScript autocomplete.
          z.custom<string & {}>((val) => typeof val === 'string'),
        ])
        .describe(
          'Audio encoding. Defaults to audio/wav (with a header) for ' +
            'non-streamed requests and audio/l16 (raw PCM, no header) for ' +
            'streamed requests.'
        )
        .optional(),
      sampleRate: z
        .number()
        .int()
        .describe('Sample rate in Hz, for example 24000, 16000 or 8000.')
        .optional(),
    })
    .passthrough()
    .describe(
      'Format of the generated audio. Supported by models that use the ' +
        'Interactions API (for example gemini-3.8-flash-tts).'
    )
    .optional(),
});
export type GeminiTtsConfigSchemaType = typeof GeminiTtsConfigSchema;
export type GeminiTtsConfig = InferOutput<GeminiTtsConfigSchemaType>;

/**
 * Config for speech-to-text models such as gemini-3.5-transcribe.
 * See https://ai.google.dev/gemini-api/docs/transcribe
 */
export const GeminiTranscribeConfigSchema = GeminiConfigSchema.extend({
  transcriptionConfig: z
    .object({
      languageCodes: z
        .array(z.string())
        .describe(
          'BCP-47 language codes of the audio (e.g. ["en-US"]). If not set ' +
            'or empty, the language is detected automatically.'
        )
        .optional(),
      customVocabulary: z
        .array(z.string())
        .describe(
          'Terms, acronyms or names to bias recognition toward (up to ' +
            '1,000). Not combinable with speaker diarization or word ' +
            'timestamps.'
        )
        .optional(),
      mode: z
        .union([
          z.enum(['smart', 'verbatim']),
          z
            .object({
              type: z.literal('smart'),
              sourceText: z
                .string()
                .describe(
                  'Existing text (up to 64 KiB) to edit or rewrite with ' +
                    'spoken instructions.'
                )
                .optional(),
            })
            .passthrough(),
          z
            .object({
              type: z.literal('verbatim'),
              timestampGranularities: z
                .array(
                  z.union([
                    z.enum(['word']),
                    z.custom<string & {}>((val) => typeof val === 'string'),
                  ])
                )
                .describe(
                  'Timestamps to return: ["word"] adds word start and end ' +
                    'offsets (word_info annotations).'
                )
                .optional(),
              diarizationMode: z
                .union([
                  z.enum(['speaker']),
                  z.custom<string & {}>((val) => typeof val === 'string'),
                ])
                .describe(
                  '"speaker" labels each word with its speaker (word_info ' +
                    'annotations).'
                )
                .optional(),
            })
            .passthrough(),
          z.custom<string & {}>((val) => typeof val === 'string'),
        ])
        .describe(
          'Transcription mode. Verbatim (the default) or "smart" (removes ' +
            'disfluencies, applies formatting and voice editing). Use the ' +
            'object form for mode options.'
        )
        .optional(),
    })
    .describe('Speech recognition settings.')
    .passthrough()
    .optional(),
}).passthrough();
export type GeminiTranscribeConfigSchemaType =
  typeof GeminiTranscribeConfigSchema;
export type GeminiTranscribeConfig = z.infer<GeminiTranscribeConfigSchemaType>;

export const GeminiImageConfigSchema = GeminiConfigSchema.extend({
  imageConfig: z
    .object({
      aspectRatio: z
        .enum([
          '1:1',
          '1:4',
          '1:8',
          '2:3',
          '3:2',
          '3:4',
          '4:1',
          '4:3',
          '4:5',
          '5:4',
          '8:1',
          '9:16',
          '16:9',
          '21:9',
        ])
        .optional(),
      imageSize: z
        .enum([
          '256',
          '256P',
          '256PX',
          '512',
          '512P',
          '512PX',
          '1K',
          '2K',
          '4K',
        ])
        .optional(),
    })
    .passthrough()
    .optional(),
  google_search: z
    .object({
      searchTypes: z
        .object({
          webSearch: z.object({}).optional(),
          imageSearch: z.object({}).optional(),
        })
        .optional(),
    })
    .passthrough()
    .describe(
      'Retrieve public web data for grounding, powered by Google Search.'
    )
    .optional(),
});
export type GeminiImageConfigSchemaType = typeof GeminiImageConfigSchema;
export type GeminiImageConfig = InferOutput<GeminiImageConfigSchemaType>;

/**
 * Config for video generation models such as gemini-omni-1.2-flash.
 * See https://ai.google.dev/gemini-api/docs/omni
 */
export const GeminiVideoConfigSchema = GeminiConfigSchema.extend({
  videoFormat: z
    .object({
      aspectRatio: z
        .union([
          z.enum(['16:9', '9:16']),
          // Allows other values. `string & {}` (rather than z.string()) keeps
          // the listed ones in TypeScript autocomplete.
          z.custom<string & {}>((val) => typeof val === 'string'),
        ])
        .describe(
          'Aspect ratio of the generated video. Defaults to 16:9 (landscape).'
        )
        .optional(),
      resolution: z
        .union([
          z.enum(['360p', '720p', '1080p', '4k']),
          z.custom<string & {}>((val) => typeof val === 'string'),
        ])
        .describe(
          'Resolution of the generated video. Defaults to 720p. 1080p and ' +
            '4k are upscaled.'
        )
        .optional(),
      delivery: z
        .union([
          z.enum(['uri']),
          z.custom<string & {}>((val) => typeof val === 'string'),
        ])
        .describe(
          'How the video is returned. By default it is returned inline. ' +
            '"uri" returns a Files API URI instead, which is recommended ' +
            'for large videos (requires store: true).'
        )
        .optional(),
      duration: z
        .string()
        .describe(
          'Length of the generated video in whole seconds, e.g. "8s". ' +
            'Defaults to 10s. Supported range depends on the model ' +
            '(gemini-omni-1.2-flash: 3s to 15s, 3s to 10s for first and last ' +
            'frame interpolation and extension).'
        )
        .optional(),
    })
    .passthrough()
    .describe('Format of the generated video.')
    .optional(),
  videoConfig: z
    .object({
      task: z
        .union([
          z.enum([
            'text_to_video',
            'image_to_video',
            'reference_to_video',
            'edit',
            'extend',
          ]),
          z.custom<string & {}>((val) => typeof val === 'string'),
        ])
        .describe(
          'The kind of generation to perform. If not set, the model infers ' +
            'it from the prompt and inputs. Setting it adds constraints, so ' +
            'only use it when prompting alone does not give the intended mode.'
        )
        .optional(),
    })
    .passthrough()
    .describe('Video generation settings.')
    .optional(),
});
export type GeminiVideoConfigSchemaType = typeof GeminiVideoConfigSchema;
export type GeminiVideoConfig = InferOutput<GeminiVideoConfigSchemaType>;

export const GemmaConfigSchema = GeminiConfigSchema.extend({
  // No range check: the accepted range depends on the model, so the value is
  // sent as is and the server validates it.
  temperature: z
    .number()
    .describe(
      'Controls the degree of randomness in token selection. A lower value is ' +
        'good for a more predictable response. A higher value leads to more ' +
        'diverse or unexpected results.'
    )
    .optional(),
});
export type GemmaConfigSchemaType = typeof GemmaConfigSchema;
export type GemmaConfig = InferOutput<GemmaConfigSchemaType>;

// This contains all the Gemini config schema types
type ConfigSchemaType =
  | GeminiConfigSchemaType
  | GeminiTtsConfigSchemaType
  | GeminiTranscribeConfigSchemaType
  | GeminiImageConfigSchemaType
  | GeminiVideoConfigSchemaType
  | GemmaConfigSchemaType;
type ConfigSchema = InferOutput<ConfigSchemaType>;

const modelInteractionsMap = new Map<string, boolean>();

function commonRef(
  name: string,
  info?: ModelInfo,
  configSchema: ConfigSchemaType = GeminiConfigSchema,
  useInteractions: boolean = true
): ModelReference<ConfigSchemaType> {
  modelInteractionsMap.set(name, useInteractions);

  // `model()` re-creates known refs under the requested namespace.
  return modelRef({
    name: `${DEFAULT_NAMESPACE}/${name}`,
    configSchema,
    info: info ?? {
      supports: {
        multiturn: true,
        media: true,
        tools: true,
        toolChoice: true,
        systemRole: true,
        constrained: 'all',
        output: ['text', 'json'],
      },
    },
  });
}

const GENERIC_MODEL = commonRef('gemini');
const GENERIC_TTS_MODEL = commonRef(
  'gemini-tts',
  {
    supports: {
      multiturn: false,
      media: false,
      tools: false,
      toolChoice: false,
      systemRole: false,
      constrained: 'none',
      output: ['media'],
    },
  },
  GeminiTtsConfigSchema
);
// Speech-to-text: audio in, the transcript out as text (with word_info
// annotations when word timestamps or diarization are on). No tools,
// thinking or structured output (per the model page).
const GENERIC_TRANSCRIBE_MODEL = commonRef(
  'gemini-transcribe',
  {
    supports: {
      multiturn: true,
      media: true,
      tools: false,
      toolChoice: false,
      systemRole: true,
      constrained: 'none',
      output: ['text'],
    },
  },
  GeminiTranscribeConfigSchema
);
const GENERIC_IMAGE_MODEL = commonRef(
  'gemini-image',
  {
    supports: {
      multiturn: true,
      media: true,
      tools: true,
      toolChoice: true,
      systemRole: true,
      constrained: 'all',
    },
  },
  GeminiImageConfigSchema
);
// Per the Omni guide: text, image and video in, video (with audio) out; edits
// continue a stored interaction. Tools and structured output aren't
// documented for video generation. The guide says system instructions aren't
// supported, but they are applied (checked live, Oct 2026).
const GENERIC_VIDEO_MODEL = commonRef(
  'gemini-video',
  {
    supports: {
      multiturn: true,
      media: true,
      tools: false,
      toolChoice: false,
      systemRole: true,
      constrained: 'none',
      output: ['media'],
    },
  },
  GeminiVideoConfigSchema
);
const GENERIC_GEMMA_MODEL = commonRef(
  'gemma-generic',
  undefined,
  GemmaConfigSchema
);

const KNOWN_GEMINI_MODELS = {
  'gemini-pro-latest': commonRef('gemini-pro-latest'),
  'gemini-flash-latest': commonRef('gemini-flash-latest'),
  'gemini-flash-lite-latest': commonRef('gemini-flash-lite-latest'),
  'gemini-4-carbon': commonRef('gemini-4-carbon'),
  'gemini-4-neon': commonRef('gemini-4-neon'),
  'gemini-4-hydrogen': commonRef('gemini-4-hydrogen'),
  'gemini-4-argon': commonRef('gemini-4-argon'),
  'gemini-3.8-flash': commonRef('gemini-3.8-flash'),
  'gemini-3.6-flash': commonRef('gemini-3.6-flash'),
  'gemini-3.5-flash-lite': commonRef('gemini-3.5-flash-lite'),

  'gemini-3.1-flash-lite': commonRef(
    'gemini-3.1-flash-lite',
    undefined,
    GeminiConfigSchema,
    false
  ),
  'gemini-3.1-pro-preview-customtools': commonRef(
    'gemini-3.1-pro-preview-customtools',
    undefined,
    GeminiConfigSchema,
    false
  ),
  'gemini-3.1-pro-preview': commonRef(
    'gemini-3.1-pro-preview',
    undefined,
    GeminiConfigSchema,
    false
  ),
  'gemini-3-flash-preview': commonRef(
    'gemini-3-flash-preview',
    undefined,
    GeminiConfigSchema,
    false
  ),
};
export type KnownGeminiModels = keyof typeof KNOWN_GEMINI_MODELS;
export type GeminiModelName = `gemini-${string}`;
export function isGeminiModelName(value: string): value is GeminiModelName {
  return (
    value.startsWith('gemini-') &&
    !isTTSModelName(value) &&
    !isTranscribeModelName(value) &&
    !isImageModelName(value) &&
    !isVideoModelName(value)
  );
}

const KNOWN_TTS_MODELS = {
  'gemini-3.8-flash-tts': commonRef(
    'gemini-3.8-flash-tts',
    { ...GENERIC_TTS_MODEL.info },
    GeminiTtsConfigSchema
  ),
  'gemini-3.8-flash-lite-tts': commonRef(
    'gemini-3.8-flash-lite-tts',
    { ...GENERIC_TTS_MODEL.info },
    GeminiTtsConfigSchema
  ),
} as const;
export type KnownTtsModels = keyof typeof KNOWN_TTS_MODELS;
export type TTSModelName = `gemini-${string}-tts${string}`;
export function isTTSModelName(value: string): value is TTSModelName {
  return value.startsWith('gemini-') && value.includes('-tts');
}

const KNOWN_TRANSCRIBE_MODELS = {
  'gemini-3.5-transcribe': commonRef(
    'gemini-3.5-transcribe',
    { ...GENERIC_TRANSCRIBE_MODEL.info },
    GeminiTranscribeConfigSchema
  ),
} as const;
export type KnownTranscribeModels = keyof typeof KNOWN_TRANSCRIBE_MODELS;
export type TranscribeModelName = `gemini-${string}-transcribe${string}`;
export function isTranscribeModelName(
  value: string
): value is TranscribeModelName {
  return value.startsWith('gemini-') && value.includes('-transcribe');
}

const KNOWN_IMAGE_MODELS = {
  // Function calling works, but structured output doesn't: with a schema the
  // model still returns only an image (checked live, Oct 2026). 'none' makes
  // Genkit ask for JSON in the prompt instead of sending a schema.
  'gemini-nano-banana-2.1': commonRef(
    'gemini-nano-banana-2.1',
    {
      ...GENERIC_IMAGE_MODEL.info,
      supports: { ...GENERIC_IMAGE_MODEL.info?.supports, constrained: 'none' },
    },
    GeminiImageConfigSchema
  ),
  'gemini-3.1-flash-lite-image': commonRef(
    'gemini-3.1-flash-lite-image',
    { ...GENERIC_IMAGE_MODEL.info },
    GeminiImageConfigSchema
  ),
  'gemini-3-pro-image': commonRef(
    'gemini-3-pro-image',
    { ...GENERIC_IMAGE_MODEL.info },
    GeminiImageConfigSchema,
    false
  ),
  'gemini-3.1-flash-image': commonRef(
    'gemini-3.1-flash-image',
    { ...GENERIC_IMAGE_MODEL.info },
    GeminiImageConfigSchema,
    false
  ),
} as const;
export type KnownImageModels = keyof typeof KNOWN_IMAGE_MODELS;
export type ImageModelName =
  `gemini-${string}-image${string}` | `gemini-nano-banana-${string}`;
/** Image models: `-image` names and the Nano Banana names (as in vertexAI). */
export function isImageModelName(value: string): value is ImageModelName {
  return (
    value.startsWith('gemini-') &&
    (value.includes('-image') || value.startsWith('gemini-nano-banana-'))
  );
}

const KNOWN_VIDEO_MODELS = {
  'gemini-omni-1.2-flash': commonRef(
    'gemini-omni-1.2-flash',
    { ...GENERIC_VIDEO_MODEL.info },
    GeminiVideoConfigSchema
  ),
} as const;
export type KnownVideoModels = keyof typeof KNOWN_VIDEO_MODELS;
export type VideoModelName = `gemini-omni-${string}`;
export function isVideoModelName(value: string): value is VideoModelName {
  return value.startsWith('gemini-omni-');
}

const KNOWN_GEMMA_MODELS = {
  'gemma-4-26b-a4b-it': commonRef(
    'gemma-4-26b-a4b-it',
    undefined,
    GemmaConfigSchema,
    false
  ),
  'gemma-4-31b-it': commonRef(
    'gemma-4-31b-it',
    undefined,
    GemmaConfigSchema,
    false
  ),
} as const;
export type KnownGemmaModels = keyof typeof KNOWN_GEMMA_MODELS;
export type GemmaModelName = `gemma-${string}`;
export function isGemmaModelName(value: string): value is GemmaModelName {
  return value.startsWith('gemma-');
}

// Models we no longer suggest, but that still work: they still resolve and
// are still registered as actions, but aren't in the Known*Models types, so
// they don't show up in autocomplete. Set `stage` on each one (keeping the
// default `supports`):
// - 'deprecated': < 30 days from its shutdown date, or the server already
//   routes it to another model. (A recommended replacement without a
//   shutdown date doesn't hide a model.)
// - 'legacy': not deprecated, but no longer offered to new projects.
const HIDDEN_MODELS = {
  // Deprecated: from Dec 1 2026 the server routes requests for these to
  // gemini-3.8-flash (2.5 Pro) and gemini-3.5-flash-lite (2.5 Flash). Still
  // sent through generateContent, as before: the routing happens on the
  // server.
  'gemini-2.5-pro': commonRef(
    'gemini-2.5-pro',
    { ...GENERIC_MODEL.info, stage: 'deprecated' },
    GeminiConfigSchema,
    false
  ),
  'gemini-2.5-flash': commonRef(
    'gemini-2.5-flash',
    { ...GENERIC_MODEL.info, stage: 'deprecated' },
    GeminiConfigSchema,
    false
  ),

  // Gemini 2.5: Google limits access to accounts that used it before; new
  // projects should use newer models.
  'gemini-2.5-flash-lite': commonRef(
    'gemini-2.5-flash-lite',
    { ...GENERIC_MODEL.info, stage: 'legacy' },
    GeminiConfigSchema,
    false
  ),
  'gemini-2.5-flash-image': commonRef(
    'gemini-2.5-flash-image',
    { ...GENERIC_IMAGE_MODEL.info, stage: 'legacy' },
    GeminiImageConfigSchema,
    false
  ),

  // Deprecated; shutdown date Dec 18 2026 (deprecations page, Nov 30 2026).
  // Still answered on Nov 30 2026. Remove once the server returns 404.
  'gemini-2.5-flash-preview-tts': commonRef(
    'gemini-2.5-flash-preview-tts',
    { ...GENERIC_TTS_MODEL.info, stage: 'deprecated' },
    GeminiTtsConfigSchema,
    false
  ),
  'gemini-2.5-pro-preview-tts': commonRef(
    'gemini-2.5-pro-preview-tts',
    { ...GENERIC_TTS_MODEL.info, stage: 'deprecated' },
    GeminiTtsConfigSchema,
    false
  ),
  'gemini-3.1-flash-tts-preview': commonRef(
    'gemini-3.1-flash-tts-preview',
    { ...GENERIC_TTS_MODEL.info, stage: 'deprecated' },
    GeminiTtsConfigSchema,
    false
  ),

  // Deprecated, not shutting down: the server routes requests for it to
  // gemini-3.6-flash (per the deprecations page, Oct 2026). Still sent through
  // generateContent, as before: the routing happens on the server.
  'gemini-3.5-flash': commonRef(
    'gemini-3.5-flash',
    { ...GENERIC_MODEL.info, stage: 'deprecated' },
    GeminiConfigSchema,
    false
  ),
} as const;

const KNOWN_MODELS = {
  ...KNOWN_GEMINI_MODELS,
  ...KNOWN_TTS_MODELS,
  ...KNOWN_TRANSCRIBE_MODELS,
  ...KNOWN_IMAGE_MODELS,
  ...KNOWN_VIDEO_MODELS,
  ...KNOWN_GEMMA_MODELS,
};

const ALL_MODELS = {
  ...HIDDEN_MODELS,
  ...KNOWN_MODELS,
};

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

  if (isTTSModelName(name)) {
    return modelRef({
      name: `${namespace}/${name}`,
      config,
      configSchema: GeminiTtsConfigSchema,
      info: { ...GENERIC_TTS_MODEL.info },
    });
  }

  if (isTranscribeModelName(name)) {
    return modelRef({
      name: `googleai/${name}`,
      config,
      configSchema: GeminiTranscribeConfigSchema,
      info: { ...GENERIC_TRANSCRIBE_MODEL.info },
    });
  }

  if (isImageModelName(name)) {
    return modelRef({
      name: `${namespace}/${name}`,
      config,
      configSchema: GeminiImageConfigSchema,
      info: { ...GENERIC_IMAGE_MODEL.info },
    });
  }

  if (isVideoModelName(name)) {
    return modelRef({
      name: `${namespace}/${name}`,
      config,
      configSchema: GeminiVideoConfigSchema,
      info: { ...GENERIC_VIDEO_MODEL.info },
    });
  }

  if (isGemmaModelName(name)) {
    return modelRef({
      name: `${namespace}/${name}`,
      config,
      configSchema: GemmaConfigSchema,
      info: { ...GENERIC_GEMMA_MODEL.info },
    });
  }

  return modelRef({
    name: `${namespace}/${name}`,
    config,
    configSchema: GeminiConfigSchema,
    info: { ...GENERIC_MODEL.info },
  });
}

// Takes a full list of models, filters for current Gemini models only
// and returns a modelActionMetadata for each.
export function listActions(
  models: Model[],
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ActionMetadata[] {
  return (
    models
      // Models without the list (e.g. genie-4) don't support generateContent.
      .filter((m) => m.supportedGenerationMethods?.includes('generateContent'))
      // Filter out deprecated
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
  return Object.keys(ALL_MODELS).map((name: string) =>
    defineModel(name, options, namespace)
  );
}

/**
 * Defines a new GoogleAI Gemini model.
 */
export function defineModel(
  name: string,
  pluginOptions?: GoogleAIPluginOptions,
  namespace: PluginNamespace = DEFAULT_NAMESPACE
): ModelAction {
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
    async (request, { streamingRequested, sendChunk, abortSignal }) => {
      const clientOpt = calculateRequestOptions(
        { ...clientOptions, signal: abortSignal },
        request.config
      );

      const modelVersion = request.config?.version || extractVersion(ref);
      const isGemma = isGemmaModelName(modelVersion);
      const useInteractions = modelInteractionsMap.get(modelVersion) ?? true;

      // Make a copy so that modifying the request will not produce side-effects
      const messages = request.messages.map((m) => ({ ...m }));
      if (messages.length === 0) throw new Error('No messages provided.');

      if (isGemma) {
        // Gemma does not allow previous thoughts
        messages.forEach((m) => {
          m.content = m.content.filter(
            (p) => !p.reasoning && !p.metadata?.thoughtSignature
          );
        });
      }

      // Gemini does not support messages with role system and instead expects
      // systemInstructions to be provided as a separate input. The first
      // message detected with role=system will be used for systemInstructions.
      let systemInstruction: GeminiMessage | undefined = undefined;
      let interactionsSystemInstruction: string | undefined = undefined;
      const systemMessage = messages.find((m) => m.role === 'system');
      if (systemMessage) {
        messages.splice(messages.indexOf(systemMessage), 1);
        systemInstruction = toGeminiSystemInstruction(systemMessage);
        if (
          useInteractions &&
          systemMessage.content.some((c) => c.text === undefined)
        ) {
          // Technically it's not the model itself, but 'useInteractions' or not,
          // however, useInteractions is determined by which model... so
          // this makes the most sense without dragging the user into
          // the nitty gritty of how their stuff is going through the backend.
          throw new GenkitError({
            status: 'INVALID_ARGUMENT',
            message:
              'System message contains non-text content which is not supported for this model.',
          });
        }
        interactionsSystemInstruction = systemMessage.content
          .map((c) => c.text)
          .join('\n');
      }

      const tools: Tool[] = [];
      const interactionsTools: InteractionTool[] = [];

      if (request.tools?.length) {
        if (useInteractions) {
          interactionsTools.push(...request.tools.map(toInteractionTool));
        } else {
          tools.push({
            functionDeclarations: request.tools.map(toGeminiTool),
          });
        }
      }

      const requestOptions: ConfigSchema = {
        ...request.config,
      };

      const {
        apiKey: apiKeyFromConfig,
        safetySettings: safetySettingsFromConfig,
        codeExecution: codeExecutionFromConfig,
        version: versionFromConfig,
        toolConfig: toolConfigConfig,
        functionCallingConfig,
        googleSearchRetrieval,
        google_search,
        googleSearch,
        fileSearch,
        urlContext,
        tools: toolsFromConfig,
        retrievalConfig,
        serviceTier,
        previousInteractionId: previousInteractionIdFromConfig,
        store: storeFromConfig,
        responseModalities: responseModalitiesFromConfig,
        // Not in the schema (passthrough); see jsonMode below.
        responseMimeType: responseMimeTypeFromConfig,
        // Interactions-only: sent as `response_format` below.
        audioFormat: audioFormatFromConfig,
        videoFormat: videoFormatFromConfig,
        ...restOfConfigOptions
      } = requestOptions;

      if (!useInteractions) {
        // generateContent rejects unknown generation_config fields with a
        // 400, and has no equivalent for these (e.g. the older preview TTS
        // models still use this schema).
        if (audioFormatFromConfig !== undefined) {
          warnDroppedConfigField(modelVersion, 'audioFormat');
        }
        if (videoFormatFromConfig !== undefined) {
          warnDroppedConfigField(modelVersion, 'videoFormat');
        }
      }

      if (codeExecutionFromConfig) {
        tools.push({
          codeExecution:
            codeExecutionFromConfig === true ? {} : codeExecutionFromConfig,
        });
      }

      if (toolsFromConfig) {
        tools.push(...(toolsFromConfig as any[]));
      }

      if (googleSearchRetrieval) {
        tools.push({
          googleSearch:
            googleSearchRetrieval === true ? {} : googleSearchRetrieval,
        });
      }

      if (googleSearch || google_search) {
        tools.push({
          google_search: google_search || googleSearch,
        });
      }

      if (fileSearch) {
        tools.push({
          fileSearch,
        });
      }

      if (urlContext) {
        tools.push({
          urlContext: urlContext === true ? {} : urlContext,
        });
      }

      if (useInteractions) {
        if (toolConfigConfig) {
          logger.warn(
            'toolConfig is not supported for this model with the Interactions API and will be ignored.'
          );
        }
        if (request.candidates && request.candidates > 1) {
          logger.warn(
            'Multiple candidates are not supported for this model with the Interactions API; only one candidate will be returned.'
          );
        }
        if (Array.isArray(toolsFromConfig)) {
          interactionsTools.push(
            ...toolsFromConfig.map(toInteractionConfigTool)
          );
        }
        if (codeExecutionFromConfig) {
          interactionsTools.push(
            toInteractionConfigTool({ codeExecution: codeExecutionFromConfig })
          );
        }
        if (googleSearchRetrieval) {
          interactionsTools.push(
            toInteractionConfigTool({ googleSearch: googleSearchRetrieval })
          );
        }
        if (googleSearch || google_search) {
          const gs = google_search || googleSearch;
          interactionsTools.push(
            toInteractionConfigTool({ google_search: gs })
          );
        }
        if (fileSearch) {
          interactionsTools.push(toInteractionConfigTool({ fileSearch }));
        }
        if (urlContext) {
          interactionsTools.push(toInteractionConfigTool({ urlContext }));
        }
        if (retrievalConfig) {
          // There is no retrieval config on the Interactions path; the user
          // location is set on the google_maps tool instead.
          const { latLng, ...unsupportedRetrievalConfig } = retrievalConfig;
          if (
            latLng &&
            !applyLatLngToGoogleMapsTools(interactionsTools, latLng)
          ) {
            logger.warn(
              'retrievalConfig.latLng is only used with the googleMaps tool for this model and will be ignored.'
            );
          }
          const unsupportedKeys = Object.keys(unsupportedRetrievalConfig);
          if (unsupportedKeys.length > 0) {
            logger.warn(
              `retrievalConfig.${unsupportedKeys.join(', retrievalConfig.')} ` +
                'is not supported for this model with the Interactions API and will be ignored.'
            );
          }
        }
      }

      let toolConfig: ToolConfig | undefined;

      if (functionCallingConfig) {
        toolConfig = {
          functionCallingConfig: {
            allowedFunctionNames: functionCallingConfig.allowedFunctionNames,
            mode: toGeminiFunctionModeEnum(functionCallingConfig.mode),
          },
        };
      } else if (request.toolChoice) {
        toolConfig = {
          functionCallingConfig: {
            mode: toGeminiFunctionModeEnum(request.toolChoice),
          },
        };
      }

      if (isObject(toolConfigConfig)) {
        // A copy: toolConfigConfig is the caller's own object (request.config
        // is only copied one level deep), and the key is renamed below.
        const userToolConfig = { ...toolConfigConfig };
        // We need it in snake case or it doesn't work
        if (
          Object.hasOwnProperty.call(
            userToolConfig,
            'includeServerSideToolInvocations'
          )
        ) {
          userToolConfig['include_server_side_tool_invocations'] =
            userToolConfig['includeServerSideToolInvocations'];
          delete userToolConfig['includeServerSideToolInvocations'];
        }
        toolConfig = {
          ...toolConfig,
          ...userToolConfig,
        };
      }

      if (retrievalConfig) {
        toolConfig = {
          ...toolConfig,
          retrievalConfig,
        };
      }

      // A config `responseMimeType` (the generateContent field) of
      // 'application/json' asks for JSON output, like `output.format: 'json'`.
      const configResponseMimeType =
        typeof responseMimeTypeFromConfig === 'string'
          ? responseMimeTypeFromConfig
          : undefined;
      const jsonMode =
        request.output?.format === 'json' ||
        request.output?.contentType === 'application/json' ||
        configResponseMimeType === 'application/json';

      const sanitizedConfigOptions = {
        ...removeClientOptionOverrides(restOfConfigOptions),
      };

      const interactionGenerationConfig: ModelGenerationConfig =
        toInteractionGenerationConfig(
          sanitizedConfigOptions,
          useInteractions
            ? (field) => warnDroppedConfigField(modelVersion, field)
            : undefined
        );

      if (useInteractions) {
        const toolChoice = toInteractionToolChoice(
          functionCallingConfig,
          request.toolChoice,
          (field) => warnDroppedConfigField(modelVersion, field)
        );
        if (toolChoice) {
          interactionGenerationConfig.tool_choice = toolChoice;
        }
        // There's no `response_mime_type` in the Interactions
        // `generation_config` (400 "Unknown parameter"). JSON is asked for
        // with a `response_format` text entry; other values have no
        // equivalent.
        if (configResponseMimeType && !jsonMode) {
          warnDroppedConfigField(modelVersion, 'responseMimeType');
        }
      }

      const generationConfig: GenerationConfig = {
        ...sanitizedConfigOptions,
        ...(responseModalitiesFromConfig
          ? { responseModalities: responseModalitiesFromConfig }
          : {}),
        candidateCount: request.candidates || undefined,
        responseMimeType: jsonMode
          ? 'application/json'
          : configResponseMimeType,
      };

      if (isTTSModelName(modelVersion)) {
        if (!generationConfig.responseModalities) {
          generationConfig.responseModalities = ['AUDIO'];
        }
      } else if (isImageModelName(modelVersion)) {
        if (!generationConfig.responseModalities) {
          generationConfig.responseModalities = ['TEXT', 'IMAGE'];
        }
      }

      if (request.output?.constrained && jsonMode) {
        if (pluginOptions?.legacyResponseSchema) {
          generationConfig.responseSchema = cleanSchema(request.output.schema);
        } else {
          generationConfig.responseJsonSchema = request.output.schema;
        }
      }

      const requestApiKey = calculateApiKey(
        pluginOptions?.apiKey,
        requestOptions.apiKey
      );

      if (useInteractions) {
        // The request's `store` wins over the plugin option (so a request
        // can turn off a plugin-wide `store: true`); stateless by default.
        const store = storeFromConfig ?? pluginOptions?.store ?? false;
        const { messages: newMessages, previousInteractionId } =
          selectInteractionInput(
            messages,
            store,
            previousInteractionIdFromConfig
          );

        // Turn-level speech metadata (speaker/style) is only accepted together
        // with a speech_config; without one the server returns a generic 400
        // ("Request contains an invalid argument"), so explain what to set.
        const speechConfig = interactionGenerationConfig.speech_config;
        if (!speechConfig) {
          const hasSpeechMetadata = newMessages
            .filter((m) => m.role === 'user')
            .flatMap((m) => m.content)
            .some(
              (p) =>
                p.text !== undefined && isObject(p.metadata?.speechMetadata)
            );
          if (hasSpeechMetadata) {
            throw new GenkitError({
              status: 'INVALID_ARGUMENT',
              message:
                `speechMetadata (speaker/style) requires a voice for model ` +
                `'${modelVersion}'. Set ` +
                'config.speechConfig.voiceConfig.prebuiltVoiceConfig.voiceName ' +
                '(or multiSpeakerVoiceConfig for multiple speakers).',
            });
          }
        }

        // Multi-speaker TTS requires every non-empty text part to name a
        // speaker that matches one of the configured speakers. The server's
        // own error talks about "text turns", so explain what to set instead.
        if (speechConfig && !Array.isArray(speechConfig)) {
          const speakerNames = speechConfig.speakers
            .map((s) => s.speaker)
            .filter((name): name is string => !!name);
          const textParts = newMessages
            .filter((m) => m.role === 'user')
            .flatMap((m) => m.content)
            .filter((p) => !!p.text?.trim());
          const invalidTurn = textParts.some((p) => {
            const speechMetadata = p.metadata?.speechMetadata;
            return (
              !isObject(speechMetadata) ||
              typeof speechMetadata.speaker !== 'string' ||
              !speakerNames.includes(speechMetadata.speaker)
            );
          });
          if (invalidTurn) {
            throw new GenkitError({
              status: 'INVALID_ARGUMENT',
              message:
                `Multi-speaker speech for model '${modelVersion}' requires ` +
                'each turn to be a separate text part with ' +
                '`metadata: { speechMetadata: { speaker } }` set to one of ' +
                `the configured speakers (${speakerNames.join(', ')}).`,
            });
          }
        }

        const req: CreateInteractionRequest = {
          system_instruction: interactionsSystemInstruction,
          model: modelVersion,
          tools: interactionsTools.length ? interactionsTools : undefined,
          generation_config: interactionGenerationConfig,
          stream: streamingRequested,
          // Tool requests/responses without a ref (e.g. a history saved from
          // generateContent) get IDs: the API rejects empty ones (400).
          input: toInteractionSteps(ensureToolIds(newMessages)),
          service_tier: serviceTier,
          store,
          // The Gemini API accepts `safety_settings` on interactions (lower
          // case, no HARM_CATEGORY_ prefix; seen live Nov 2026), but not
          // `block_none`: it's sent as `off`, which means the same.
          // See https://ai.google.dev/gemini-api/docs/safety-settings
          safety_settings: toInteractionSafetySettings(
            safetySettingsFromConfig,
            { blockNoneAsOff: true }
          ),
        };

        // One `response_format` with an entry per output type (the
        // deprecated `response_modalities` and `generation_config
        // .image_config` aren't sent). TTS and image models ask for the same
        // outputs as before by default.
        const responseFormat = toInteractionResponseFormat({
          modalities:
            responseModalitiesFromConfig ??
            (isTTSModelName(modelVersion)
              ? ['AUDIO']
              : isImageModelName(modelVersion)
                ? ['TEXT', 'IMAGE']
                : undefined),
          imageConfig:
            'imageConfig' in requestOptions
              ? requestOptions.imageConfig
              : undefined,
          audioFormat: audioFormatFromConfig,
          videoFormat: videoFormatFromConfig,
          json: jsonMode
            ? {
                // Without a schema the server answers in prose (seen live);
                // an empty schema gives JSON of any shape.
                schema:
                  (request.output?.constrained
                    ? pluginOptions?.legacyResponseSchema
                      ? cleanSchema(request.output.schema)
                      : request.output.schema
                    : undefined) ?? {},
              }
            : undefined,
        });
        if (responseFormat) {
          req.response_format = responseFormat;
        }

        if (
          previousInteractionId &&
          typeof previousInteractionId === 'string'
        ) {
          req.previous_interaction_id = previousInteractionId;
        }
        if (!streamingRequested) {
          const response = await createInteraction(
            requestApiKey,
            req,
            clientOpt
          );
          return withBasicUsageStats(
            fromInteractionSync(response),
            request.messages
          );
        } else {
          const result = await createInteractionStream(
            requestApiKey,
            req,
            clientOpt
          );
          const toChunkParts = createInteractionChunkConverter();
          for await (const event of result.stream) {
            const chunkParts = toChunkParts(event).map(removeId3FromAudio);
            if (chunkParts.length > 0) {
              sendChunk({
                index: 0,
                content: chunkParts,
              });
            }
          }
          const response = await result.response;
          const out = fromInteractionSync(response);
          // Streamed audio arrives as many headerless chunks (raw PCM by
          // default); the final response joins them into one part of the
          // same format.
          if (out.message?.content) {
            out.message.content = mergeStreamedAudio(
              out.message.content.map(removeId3FromAudio)
            );
          }
          return withBasicUsageStats(out, request.messages);
        }
      }

      // There's no stored conversation to continue on generateContent.
      if (previousInteractionIdFromConfig) {
        logger.warn(
          'previousInteractionId is not supported for this model and will be ignored.'
        );
      }

      // On generateContent, `store` only controls whether the server logs
      // this request for the API key's project (viewable in AI Studio's Logs
      // and Datasets); there's nothing to continue. Sent only when set;
      // otherwise the project's logging setting applies.
      const generateContentStore = storeFromConfig ?? pluginOptions?.store;

      let generateContentRequest: GenerateContentRequest = {
        systemInstruction,
        generationConfig,
        tools: tools.length ? tools : undefined,
        toolConfig,
        safetySettings: safetySettingsFromConfig?.filter(
          (setting) => setting.category !== 'HARM_CATEGORY_UNSPECIFIED'
        ) as SafetySetting[],
        contents: messages.map((message) => toGeminiMessage(message, ref)),
        serviceTier,
        store: generateContentStore,
      };

      let response: GenerateContentResponse;

      if (streamingRequested) {
        const result = await generateContentStream(
          requestApiKey,
          modelVersion,
          generateContentRequest,
          clientOpt
        );
        const chunks: CandidateData[] = [];
        for await (const item of result.stream) {
          item.candidates?.forEach((candidate) => {
            const c = fromGeminiCandidate(candidate, chunks);
            chunks.push(c);
            sendChunk({
              index: c.index,
              content: c.message.content,
            });
          });
        }
        response = await result.response;
      } else {
        response = await generateContent(
          requestApiKey,
          modelVersion,
          generateContentRequest,
          clientOpt
        );
      }

      const candidates = response.candidates || [];
      if (!candidates.length) {
        throw new GenkitError({
          status: 'FAILED_PRECONDITION',
          message: 'No valid candidates returned.',
        });
      }

      const candidateData = candidates.map((c) => fromGeminiCandidate(c)) || [];

      return {
        candidates: candidateData,
        raw: response,
        usage: {
          ...getBasicUsageStats(request.messages, candidateData),
          inputTokens: response.usageMetadata?.promptTokenCount,
          outputTokens: response.usageMetadata?.candidatesTokenCount,
          thoughtsTokens: response.usageMetadata?.thoughtsTokenCount,
          totalTokens: response.usageMetadata?.totalTokenCount,
          cachedContentTokens: response.usageMetadata?.cachedContentTokenCount,
          // Same key as on the Interactions API.
          ...(response.usageMetadata?.toolUsePromptTokenCount
            ? {
                custom: {
                  toolUseTokens: response.usageMetadata.toolUsePromptTokenCount,
                },
              }
            : {}),
        },
      };
    }
  );
}

export const TEST_ONLY = { KNOWN_MODELS, HIDDEN_MODELS };
