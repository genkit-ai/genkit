/**
 * Copyright 2024 The Fire Company
 * Copyright 2024 Google LLC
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
export {
  SpeechConfigSchema,
  TranscriptionConfigSchema,
  compatOaiSpeechModelRef,
  compatOaiTranscriptionModelRef,
  defineCompatOpenAISpeechModel,
  defineCompatOpenAITranscriptionModel,
  type SpeechRequestBuilder,
  type TranscriptionRequestBuilder,
} from './audio.js';
export {
  defineCompatOpenAIEmbedder,
  type EmbedderRequestBuilder,
} from './embedder.js';
export {
  ImageGenerationCommonConfigSchema,
  compatOaiImageModelRef,
  defineCompatOpenAIImageModel,
  type ImageRequestBuilder,
} from './image.js';
export {
  ChatCompletionCommonConfigSchema,
  compatOaiModelRef,
  defineCompatOpenAIModel,
  openAIModelRunner,
  type ErrorStatusClassifier,
  type ModelRequestBuilder,
  type ModelRunnerOptions,
} from './model.js';
export {
  default,
  openAI,
  openAIPlugin,
  type OpenAIPlugin,
  type OpenAIPluginOptions,
  type OpenAITransport,
} from './openai/index.js';
export { openAICompatible, type PluginOptions } from './plugin.js';
export type {
  OpenAIMessageMetadata,
  OpenAIPartMetadata,
} from './responses-items.js';
export {
  TranslationConfigSchema,
  compatOaiTranslationModelRef,
  defineCompatOpenAITranslationModel,
  type TranslationRequestBuilder,
} from './translate.js';
