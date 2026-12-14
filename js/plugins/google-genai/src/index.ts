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

// Types of the generateContent data in message.metadata (grounding,
// urlContext, citations, safetyRatings).
export {
  HarmCategory,
  HarmProbability,
  HarmSeverity,
  type CitationSource,
  type GoogleDate,
  type GroundingChunk,
  type GroundingChunkCustomMetadata,
  type GroundingChunkImage,
  type GroundingChunkMaps,
  type GroundingChunkRetrievedContext,
  type GroundingChunkReviewSnippet,
  type GroundingChunkWeb,
  type GroundingMetadata,
  type GroundingSupport,
  type GroundingSupportSegment,
  type RetrievalMetadata,
  type SafetyRating,
  type SearchEntryPoint,
  type UrlContextMetadata,
  type UrlMetadata,
} from './common/types.js';
export {
  googleAI,
  type EmbeddingConfig,
  type GeminiConfig,
  type GeminiImageConfig,
  type GeminiInteraction,
  type GeminiTranscribeConfig,
  type GeminiTtsConfig,
  type GeminiVideoConfig,
  type GoogleAIPluginOptions,
  type TextAnnotation,
  type UrlCitation,
} from './googleai/index.js';
export {
  googleGenAI,
  type GoogleGenAIAutoOptions,
  type GoogleGenAIDeepResearchConfig,
  type GoogleGenAIDeveloperOptions,
  type GoogleGenAIEmbeddingConfig,
  type GoogleGenAIEnterpriseOptions,
  type GoogleGenAIGeminiConfig,
  type GoogleGenAIImageConfig,
  type GoogleGenAILyriaConfig,
  type GoogleGenAIPluginOptions,
  type GoogleGenAITtsConfig,
  type GoogleGenAIVideoConfig,
} from './googlegenai/index.js';
export { vertexAI } from './vertexai/index.js';
