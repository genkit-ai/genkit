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

// Config schemas for the model families both backends serve: the fields of
// the Gemini Developer API and the Gemini platform API together. They type
// the refs from `googleGenAI.model()` / `googleGenAI.embedder()`; the model
// actions `googleGenAI()` registers use the selected backend's own schema.

import { z } from 'genkit';
import type { InferOutput } from 'genkit/schema';
import { openEnum } from '../common/types.js';
import { DeepResearchConfigSchema as GoogleAIDeepResearchConfigSchema } from '../googleai/deep-research.js';
import { EmbeddingConfigSchema as GoogleAIEmbeddingConfigSchema } from '../googleai/embedder.js';
import {
  GeminiConfigSchema as GoogleAIGeminiConfigSchema,
  GeminiImageConfigSchema as GoogleAIImageConfigSchema,
  GeminiTtsConfigSchema as GoogleAITtsConfigSchema,
  GeminiVideoConfigSchema as GoogleAIVideoConfigSchema,
} from '../googleai/gemini.js';
import { LyriaConfigSchema as GoogleAILyriaConfigSchema } from '../googleai/lyria.js';
import { DeepResearchConfigSchema as VertexAIDeepResearchConfigSchema } from '../vertexai/deep-research.js';
import { EmbeddingConfigSchema as VertexAIEmbeddingConfigSchema } from '../vertexai/embedder.js';
import {
  GeminiConfigSchema as VertexAIGeminiConfigSchema,
  GeminiTtsConfigSchema as VertexAITtsConfigSchema,
  GeminiVideoConfigSchema as VertexAIVideoConfigSchema,
} from '../vertexai/gemini.js';
import {
  Lyria3ConfigSchema as VertexAILyria3ConfigSchema,
  LyriaConfigSchema as VertexAILyriaConfigSchema,
} from '../vertexai/lyria.js';

/** Gemini models (both backends). */
export const GoogleGenAIGeminiConfigSchema = GoogleAIGeminiConfigSchema.extend({
  apiVersion: z
    .string()
    .describe(
      'Overrides the plugin-configured API version, if specified (v1 or ' +
        'v1beta1 on the Gemini platform API).'
    )
    .optional(),
  // The platform's version also has streamFunctionCallArguments.
  functionCallingConfig: VertexAIGeminiConfigSchema.shape.functionCallingConfig,
  // Gemini platform API only.
  labels: VertexAIGeminiConfigSchema.shape.labels,
  location: VertexAIGeminiConfigSchema.shape.location,
  vertexRetrieval: VertexAIGeminiConfigSchema.shape.vertexRetrieval,
  payGo: VertexAIGeminiConfigSchema.shape.payGo,
});
export type GoogleGenAIGeminiConfigSchemaType =
  typeof GoogleGenAIGeminiConfigSchema;
export type GoogleGenAIGeminiConfig =
  InferOutput<GoogleGenAIGeminiConfigSchemaType>;

/** Text-to-speech models (both backends). */
export const GoogleGenAITtsConfigSchema = GoogleGenAIGeminiConfigSchema.extend({
  // The platform's speechConfig takes `voice` as well as the googleAI
  // `prebuiltVoiceConfig` shape.
  speechConfig: VertexAITtsConfigSchema.shape.speechConfig,
  // The googleAI version also has sampleRate.
  audioFormat: GoogleAITtsConfigSchema.shape.audioFormat,
});
export type GoogleGenAITtsConfigSchemaType = typeof GoogleGenAITtsConfigSchema;
export type GoogleGenAITtsConfig = InferOutput<GoogleGenAITtsConfigSchemaType>;

/** Image models (both backends). */
export const GoogleGenAIImageConfigSchema =
  GoogleGenAIGeminiConfigSchema.extend({
    // The googleAI list of aspect ratios includes every platform one.
    imageConfig: GoogleAIImageConfigSchema.shape.imageConfig,
  });
export type GoogleGenAIImageConfigSchemaType =
  typeof GoogleGenAIImageConfigSchema;
export type GoogleGenAIImageConfig =
  InferOutput<GoogleGenAIImageConfigSchemaType>;

/** Video (Omni) models (both backends). */
export const GoogleGenAIVideoConfigSchema =
  GoogleGenAIGeminiConfigSchema.extend({
    videoFormat: GoogleAIVideoConfigSchema.shape.videoFormat
      .unwrap()
      .extend({
        delivery: openEnum(['inline', 'uri'])
          .describe(
            'How the video is returned. By default it is returned inline. ' +
              '"uri" returns a Files API URI on the Gemini Developer API ' +
              '(requires store: true) and stores it in Cloud Storage on the ' +
              'Gemini platform API (set gcsUri).'
          )
          .optional(),
        // Gemini platform API only.
        gcsUri:
          VertexAIVideoConfigSchema.shape.videoFormat.unwrap().shape.gcsUri,
      })
      .optional(),
    videoConfig: GoogleAIVideoConfigSchema.shape.videoConfig,
  });
export type GoogleGenAIVideoConfigSchemaType =
  typeof GoogleGenAIVideoConfigSchema;
export type GoogleGenAIVideoConfig =
  InferOutput<GoogleGenAIVideoConfigSchemaType>;

/** Lyria models (both backends). */
export const GoogleGenAILyriaConfigSchema = GoogleAILyriaConfigSchema.extend({
  // Gemini platform API only (negativePrompt, seed, sampleCount: lyria-002).
  location: VertexAILyria3ConfigSchema.shape.location,
  negativePrompt: VertexAILyriaConfigSchema.shape.negativePrompt,
  seed: VertexAILyriaConfigSchema.shape.seed,
  sampleCount: VertexAILyriaConfigSchema.shape.sampleCount,
});
export type GoogleGenAILyriaConfigSchemaType =
  typeof GoogleGenAILyriaConfigSchema;
export type GoogleGenAILyriaConfig =
  InferOutput<GoogleGenAILyriaConfigSchemaType>;

/** Deep Research agents (both backends). */
export const GoogleGenAIDeepResearchConfigSchema =
  GoogleAIDeepResearchConfigSchema.extend({
    // Gemini platform API only.
    location: VertexAIDeepResearchConfigSchema.shape.location,
  });
export type GoogleGenAIDeepResearchConfigSchemaType =
  typeof GoogleGenAIDeepResearchConfigSchema;
export type GoogleGenAIDeepResearchConfig =
  InferOutput<GoogleGenAIDeepResearchConfigSchemaType>;

/** Embedders (both backends). */
export const GoogleGenAIEmbeddingConfigSchema =
  GoogleAIEmbeddingConfigSchema.extend({
    // Gemini platform API only.
    location: VertexAIEmbeddingConfigSchema.shape.location,
    multimodal: VertexAIEmbeddingConfigSchema.shape.multimodal,
  });
export type GoogleGenAIEmbeddingConfigSchemaType =
  typeof GoogleGenAIEmbeddingConfigSchema;
export type GoogleGenAIEmbeddingConfig =
  InferOutput<GoogleGenAIEmbeddingConfigSchemaType>;
