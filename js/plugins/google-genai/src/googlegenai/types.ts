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

import type { GoogleAuthOptions } from 'google-auth-library';

/** Options both backends accept. */
interface GoogleGenAICommonOptions {
  /**
   * The API key. On the Gemini Developer API it's required, here or in
   * `GEMINI_API_KEY`, `GOOGLE_API_KEY` or `GOOGLE_GENAI_API_KEY`. On the
   * Gemini platform API it selects express mode (or `VERTEX_API_KEY`,
   * `GOOGLE_API_KEY`, `GOOGLE_GENAI_API_KEY`) when the options set no
   * `projectId`, `location` or `googleAuth`.
   *
   * `false`: each request must give the key in its config.
   */
  apiKey?: string | false;
  /**
   * Whether models on the Interactions API store conversations on the
   * server. Defaults to false (stateless). A request's `config.store` takes
   * precedence.
   */
  store?: boolean;
  /** Use the `responseSchema` field instead of `responseJsonSchema`. */
  legacyResponseSchema?: boolean;
  /** Enables additional debug traces (e.g. raw model API call details). */
  experimental_debugTraces?: boolean;
}

/** Options only the Gemini Developer API uses. */
interface GoogleGenAIDeveloperOnlyOptions {
  /** API version, e.g. `v1beta` (the default). */
  apiVersion?: string;
  /** Base URL. Defaults to https://generativelanguage.googleapis.com. */
  baseUrl?: string;
  /** Additional headers to send with each request. */
  customHeaders?: Record<string, string>;
}

/** Options only the Gemini platform API uses. */
interface GoogleGenAIEnterpriseOnlyOptions {
  /** The Google Cloud project ID. */
  projectId?: string;
  /**
   * The Google Cloud location, e.g. `global`, a multi-region (`us`, `eu`)
   * or a region such as `us-central1`.
   */
  location?: string;
  /** Custom authentication options. */
  googleAuth?: GoogleAuthOptions;
}

/** `googleGenAI({ enterprise: false, ... })`: the Gemini Developer API. */
export interface GoogleGenAIDeveloperOptions
  extends GoogleGenAICommonOptions, GoogleGenAIDeveloperOnlyOptions {
  enterprise: false;
}

/** `googleGenAI({ enterprise: true, ... })`: the Gemini platform API. */
export interface GoogleGenAIEnterpriseOptions
  extends GoogleGenAICommonOptions, GoogleGenAIEnterpriseOnlyOptions {
  enterprise: true;
  /** API version: `v1beta1` (the default) or `v1`. */
  apiVersion?: 'v1' | 'v1beta1';
}

/**
 * `enterprise` not set: `GOOGLE_GENAI_USE_ENTERPRISE=true` selects the
 * Gemini platform API, otherwise the Gemini Developer API is used. Options of
 * both backends are accepted; one the selected backend doesn't use throws
 * when the plugin is created.
 */
export interface GoogleGenAIAutoOptions
  extends
    GoogleGenAICommonOptions,
    GoogleGenAIDeveloperOnlyOptions,
    GoogleGenAIEnterpriseOnlyOptions {
  enterprise?: undefined;
}

/** Options for the `googleGenAI` plugin. */
export type GoogleGenAIPluginOptions =
  | GoogleGenAIDeveloperOptions
  | GoogleGenAIEnterpriseOptions
  | GoogleGenAIAutoOptions;

/**
 * Every option of both backends in one type. Each member of
 * `GoogleGenAIPluginOptions` is assignable to it, so the plugin reads the
 * options through it once the backend is known.
 */
export interface GoogleGenAIAllOptions
  extends
    GoogleGenAICommonOptions,
    GoogleGenAIDeveloperOnlyOptions,
    GoogleGenAIEnterpriseOnlyOptions {
  enterprise?: boolean;
}
