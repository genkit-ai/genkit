/**
 * Copyright 2024 Bloom Labs Inc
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

import Anthropic, { APIError } from '@anthropic-ai/sdk';
import type {
  GenerateRequest,
  GenerateResponseData,
  GenkitSchema,
  ModelReference,
  StreamingCallback,
} from 'genkit';
import {
  GenkitError,
  z,
  type ErrorResponseMetadata,
  type StatusName,
} from 'genkit';
import type { GenerateResponseChunkData, ModelAction } from 'genkit/model';
import { modelRef } from 'genkit/model';
import { model } from 'genkit/plugin';

import type { ModelInfo } from 'genkit/model';
import { GOOGLE_CLOUD_BETA_APIS } from './runner/beta.js';
import { BetaRunner, Runner } from './runner/index.js';
import {
  AnthropicConfigSchema,
  calculateApiKey,
  resolveBetaEnabled,
  type AnthropicClient,
  type AnthropicConfigSchemaType,
  type ClaudeModelParams,
  type ClaudeRunnerParams,
} from './types.js';
import { checkModelName, isKnownKey } from './utils.js';

/**
 * Parses a `Retry-After` header value into milliseconds.
 * Supports delay-seconds and HTTP-date formats (RFC 7231 §7.1.3).
 */
function parseRetryAfterMs(value: string): number | undefined {
  if (!value || !value.trim()) return undefined;
  const seconds = Number(value);
  if (!isNaN(seconds) && seconds >= 0) return seconds * 1000;
  const date = new Date(value);
  if (!isNaN(date.getTime())) return Math.max(0, date.getTime() - Date.now());
  return undefined;
}

// This contains all the Anthropic config schema types
type ConfigSchemaType = AnthropicConfigSchemaType;

/**
 * Model info for model names that are not in KNOWN_MODELS. Output defaults to
 * text; pass `use: [simulateConstrainedGeneration()]` to simulate constrained
 * JSON output in the prompt when a model does not support it natively.
 */
export const GENERIC_MODEL_INFO: ModelInfo = {
  supports: {
    multiturn: true,
    tools: true,
    media: true,
    systemRole: true,
    output: ['text'],
  },
};

/**
 * Model info for the models in KNOWN_MODELS: text and image input, tool use,
 * system prompts, multi-turn, and native structured (JSON) output.
 */
export const ADVANCED_MODEL_INFO: ModelInfo = {
  supports: {
    multiturn: true,
    tools: true,
    media: true,
    systemRole: true,
    output: ['text', 'json'],
    constrained: 'all',
  },
};

/**
 * Creates a model reference for a Claude model.
 */
function commonRef(
  name: string,
  info?: ModelInfo,
  configSchema: ConfigSchemaType = AnthropicConfigSchema
): ModelReference<ConfigSchemaType> {
  return modelRef({
    name: `anthropic/${name}`,
    configSchema,
    info: info ?? GENERIC_MODEL_INFO,
  });
}

const KNOWN_MODELS = {
  'claude-fable-5-2': commonRef('claude-fable-5-2', ADVANCED_MODEL_INFO),
  'claude-fable-5-1': commonRef('claude-fable-5-1', ADVANCED_MODEL_INFO),
  'claude-fable-5': commonRef('claude-fable-5', ADVANCED_MODEL_INFO),
  'claude-opus-5-5': commonRef('claude-opus-5-5', ADVANCED_MODEL_INFO),
  'claude-opus-5': commonRef('claude-opus-5', ADVANCED_MODEL_INFO),
  'claude-opus-4-8': commonRef('claude-opus-4-8', ADVANCED_MODEL_INFO),
  'claude-opus-4-7': commonRef('claude-opus-4-7', ADVANCED_MODEL_INFO),
  'claude-opus-4-6': commonRef('claude-opus-4-6', ADVANCED_MODEL_INFO),
  'claude-opus-4-5': commonRef('claude-opus-4-5', ADVANCED_MODEL_INFO),
  'claude-sonnet-5-5': commonRef('claude-sonnet-5-5', ADVANCED_MODEL_INFO),
  'claude-sonnet-5': commonRef('claude-sonnet-5', ADVANCED_MODEL_INFO),
  'claude-sonnet-4-6': commonRef('claude-sonnet-4-6', ADVANCED_MODEL_INFO),
  'claude-haiku-5-5': commonRef('claude-haiku-5-5', ADVANCED_MODEL_INFO),
  'claude-haiku-4-5': commonRef('claude-haiku-4-5', ADVANCED_MODEL_INFO),
} as const;
export type KnownClaudeModels = keyof typeof KNOWN_MODELS;
export type ClaudeModelName = `claude-${string}`;

export function listKnownModels(
  params: Omit<ClaudeModelParams, 'name'>
): ModelAction<ConfigSchemaType>[] {
  return Object.keys(KNOWN_MODELS).map((name: string) =>
    claudeModel({ ...params, name })
  );
}

/**
 * Creates the runner used by Genkit to interact with the Claude model.
 * @param params Configuration for the Claude runner.
 * @param configSchema The config schema for this model (used for type inference).
 * @returns The runner that Genkit will call when the model is invoked.
 */
export function claudeRunner<TConfigSchema extends GenkitSchema>(
  params: ClaudeRunnerParams,
  configSchema: TConfigSchema
) {
  const {
    defaultApiVersion,
    pluginApiKey,
    testClient,
    googleCloudClient,
    name,
  } = params;

  return async (
    request: GenerateRequest<TConfigSchema>,
    {
      streamingRequested,
      sendChunk,
      abortSignal,
    }: {
      streamingRequested: boolean;
      sendChunk: StreamingCallback<GenerateResponseChunkData>;
      abortSignal: AbortSignal;
    }
  ): Promise<GenerateResponseData> => {
    // Cast to AnthropicConfigSchema for internal runner which expects the full schema
    const normalizedRequest = request as unknown as GenerateRequest<
      typeof AnthropicConfigSchema
    >;

    // Determine the client to use
    // Test client takes precedence, otherwise calculate API key at request time
    let client: AnthropicClient;
    if (googleCloudClient) {
      if (normalizedRequest.config?.apiKey) {
        throw new GenkitError({
          status: 'INVALID_ARGUMENT',
          message:
            'config.apiKey is not used with the Google Cloud backend, which authenticates with Application Default Credentials. Remove apiKey from the request config.',
        });
      }
      client =
        testClient ??
        (await googleCloudClient(normalizedRequest.config?.location));
    } else {
      // Without Google Cloud, a location would go to the Anthropic API as
      // an unknown field (the config is loose), or be dropped by a test client.
      if (normalizedRequest.config?.location) {
        throw new GenkitError({
          status: 'INVALID_ARGUMENT',
          message:
            'config.location is only used with the Google Cloud backend (anthropic({ backend: googleCloud(...) })). Remove location from the request config.',
        });
      }
      client =
        testClient ??
        new Anthropic({
          apiKey: calculateApiKey(
            pluginApiKey,
            normalizedRequest.config?.apiKey
          ),
        });
    }

    const isBeta = resolveBetaEnabled(
      normalizedRequest.config,
      defaultApiVersion
    );

    // Create runner with the client. On Google Cloud the beta runner sends
    // only the betas Vertex AI offers by default.
    const defaultBetas = googleCloudClient ? GOOGLE_CLOUD_BETA_APIS : undefined;
    const runner = isBeta
      ? new BetaRunner({ name, client, defaultBetas })
      : new Runner({ name, client });
    try {
      return await runner.run(normalizedRequest, {
        streamingRequested,
        sendChunk,
        abortSignal,
      });
    } catch (e) {
      if (e instanceof APIError) {
        let status: StatusName = 'UNKNOWN';
        switch (e.status) {
          case 429:
            status = 'RESOURCE_EXHAUSTED';
            break;
          case 401:
            status = 'UNAUTHENTICATED';
            break;
          case 403:
            status = 'PERMISSION_DENIED';
            break;
          case 400:
            status = 'INVALID_ARGUMENT';
            break;
          case 500:
            status = 'INTERNAL';
            break;
          case 503:
          case 529:
            status = 'UNAVAILABLE';
            break;
        }
        const retryAfterHeader = e.headers?.get?.('retry-after');
        const retryAfterMs = retryAfterHeader
          ? parseRetryAfterMs(retryAfterHeader)
          : undefined;
        const responseMetadata: ErrorResponseMetadata | undefined =
          retryAfterMs !== undefined ? { retryAfterMs } : undefined;
        throw new GenkitError({
          status,
          message: e.message,
          responseMetadata,
        });
      }
      throw e;
    }
  };
}

/**
 * Creates a model reference for a Claude model.
 * This allows referencing models without initializing the plugin.
 */
export function claudeModelReference(
  name: string,
  config: z.infer<typeof AnthropicConfigSchema> = {}
): ModelReference<ConfigSchemaType> {
  const modelName = checkModelName(name);

  if (isKnownKey(modelName, KNOWN_MODELS)) {
    return KNOWN_MODELS[modelName].withConfig(config);
  }

  return modelRef({
    name: `anthropic/${modelName}`,
    config: config,
    configSchema: AnthropicConfigSchema,
    info: {
      ...GENERIC_MODEL_INFO,
    },
  });
}

/**
 * Defines a Claude model with the given name and API key configuration.
 * Accepts any model name and lets the API validate it. If the model is in KNOWN_CLAUDE_MODELS, uses that modelRef
 * for better defaults; otherwise creates a generic model reference.
 */
export function claudeModel(
  params: ClaudeModelParams
): ModelAction<ConfigSchemaType> {
  const {
    name,
    pluginApiKey,
    defaultApiVersion: apiVersion,
    testClient,
    googleCloudClient,
  } = params;

  const ref = claudeModelReference(name);

  return model<ConfigSchemaType>(
    {
      name: ref.name,
      ...ref.info,
      configSchema: ref.configSchema!,
    },
    claudeRunner(
      {
        name,
        pluginApiKey,
        defaultApiVersion: apiVersion,
        testClient,
        googleCloudClient,
      },
      ref.configSchema!
    )
  );
}

export const TEST_ONLY = { KNOWN_MODELS };
