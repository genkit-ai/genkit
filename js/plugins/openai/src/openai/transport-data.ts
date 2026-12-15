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

/**
 * Model ids OpenAI serves only over `/v1/responses`. A suffixed id
 * (`o3-pro-2025-06-10`) routes like its base. All are reasoning models.
 */
export const RESPONSES_ONLY_MODELS = [
  'gpt-5-pro',
  'gpt-5.2-pro',
  'gpt-5.4-pro',
  'gpt-5.5-pro',
  'gpt-5-codex',
  'gpt-5.1-codex',
  'gpt-5.1-codex-mini',
  'gpt-5.1-codex-max',
  'gpt-5.2-codex',
  'gpt-5.3-codex',
  'codex-mini-latest',
  'o1-pro',
  'o3-pro',
  'gpt-5.6-cyber',
] as const;

/**
 * The {@link RESPONSES_ONLY_MODELS} that OpenAI still serves with no announced
 * shutdown. Only these register at startup; the others still route when named.
 */
export const SERVED_RESPONSES_ONLY_MODELS = [
  'gpt-5.2-pro',
  'gpt-5.4-pro',
  'gpt-5.5-pro',
  'gpt-5.3-codex',
] as const satisfies readonly (typeof RESPONSES_ONLY_MODELS)[number][];

/** Responses-only models that reject `stream: true`. */
export const RESPONSES_NON_STREAMING_MODELS = [
  'o1-pro',
  'o3-pro',
] as const satisfies readonly (typeof RESPONSES_ONLY_MODELS)[number][];

/**
 * Models served over both APIs that take function tools on the Responses API
 * but not on Chat Completions. Exact ids only.
 */
export const CHAT_NO_TOOLS_MODELS = [
  'gpt-6-astra',
  'gpt-6.1-sol',
  'gpt-6-astra-healthcare',
  'gpt-6.1-sol-healthcare',
] as const;
