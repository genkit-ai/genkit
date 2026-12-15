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

import { GenkitError, type GenerateRequest } from 'genkit';
import type { ModelAction, ModelInfo } from 'genkit/model';
import { model } from 'genkit/plugin';
import OpenAI from 'openai';
import { openAIModelRunner, type InternalModelOptions } from '../model.js';
import type { PluginOptions } from '../plugin.js';
import { openAIResponsesModelRunner } from '../responses.js';
import { toModelName } from '../utils.js';
import { OpenAIChatCompletionConfigSchema, isReasoningModel } from './gpt.js';
import {
  OpenAIResponsesConfigSchema,
  RESPONSES_MODEL_INFO,
} from './responses.js';
import { CHAT_NO_TOOLS_MODELS } from './transport-data.js';
import {
  isNonStreamingResponsesModel,
  isOpenAIHost,
  resolveTransport,
  type OpenAITransport,
} from './transport.js';

/** Config schema registered on every OpenAI text model: both transports' keys. */
export const OpenAIDualTransportConfigSchema =
  OpenAIChatCompletionConfigSchema.extend(
    OpenAIResponsesConfigSchema.shape
  ).passthrough();

type Supports = NonNullable<ModelInfo['supports']>;

const CONSTRAINED_ORDER = ['none', 'no-tools', 'all'] as const;

/**
 * The capabilities of a model that serves both transports: each capability
 * either transport has. Per-transport limits are enforced per request.
 */
export function unionSupports(a: Supports, b: Supports): Supports {
  const out: Record<string, unknown> = { ...a };
  for (const [key, value] of Object.entries(b)) {
    const mine = out[key];
    if (typeof value === 'boolean') {
      out[key] = mine === true || value;
    } else if (Array.isArray(value)) {
      out[key] = [...new Set([...(Array.isArray(mine) ? mine : []), ...value])];
    } else if (key === 'constrained') {
      const rank = (c: unknown) =>
        CONSTRAINED_ORDER.indexOf(c as (typeof CONSTRAINED_ORDER)[number]);
      if (rank(value) > rank(mine)) out[key] = value;
    } else if (mine === undefined) {
      out[key] = value;
    }
  }
  return out as Supports;
}

/**
 * Model info of an OpenAI text action: its catalog info with the
 * capabilities of both transports.
 */
export function dualTransportInfo(catalogInfo: ModelInfo): ModelInfo {
  return {
    ...catalogInfo,
    supports: unionSupports(
      catalogInfo.supports ?? {},
      RESPONSES_MODEL_INFO.supports ?? {}
    ),
  };
}

/** Config keys that have no Chat Completions meaning. */
const RESPONSES_ONLY_CONFIG_KEYS = ['previousResponseId', 'reasoningSummary'];

/**
 * The request as Chat Completions takes it: no `transport` or `timeout`, and
 * `reasoningEffort` as `reasoning_effort`.
 */
function toChatRequest(request: GenerateRequest): GenerateRequest {
  const {
    transport: _transport,
    timeout: _timeout,
    reasoningEffort,
    ...config
  } = request.config ?? {};
  return {
    ...request,
    config:
      reasoningEffort == null || reasoningEffort === ''
        ? config
        : { ...config, reasoning_effort: reasoningEffort },
  };
}

/** Tool types Chat Completions takes in `tools`. */
const CHAT_TOOL_TYPES: ReadonlySet<string> = new Set(['function', 'custom']);

/**
 * Throws INVALID_ARGUMENT for a Chat Completions request this model cannot
 * serve there: Responses-only config keys, built-in tools in `config.tools`,
 * or tools (Genkit tools or `config.tools` entries) on a model that takes
 * none on Chat Completions. Tool limits describe OpenAI's own host only, so
 * behind another base URL tools are left to the server.
 */
function enforceChatLimits(
  modelName: string,
  info: ModelInfo,
  baseURL: string,
  request: GenerateRequest
) {
  const keys = RESPONSES_ONLY_CONFIG_KEYS.filter((key) => {
    const value = request.config?.[key];
    return value != null && value !== '';
  });
  if (keys.length) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Config ${keys.map((k) => `'${k}'`).join(', ')} is not supported on the 'chat_completions' transport (model ${modelName}). Use transport 'responses'.`,
    });
  }
  const configTools = request.config?.tools;
  const toolCount =
    (request.tools?.length ?? 0) +
    (Array.isArray(configTools) ? configTools.length : 0);
  if (toolCount === 0 || !isOpenAIHost(baseURL)) return;
  const responsesServesTools = (
    CHAT_NO_TOOLS_MODELS as readonly string[]
  ).includes(modelName);
  if (info.supports?.tools === false && !responsesServesTools) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `${modelName} does not support tools.`,
    });
  }
  const builtIn = Array.isArray(configTools)
    ? configTools.find(
        (t) => typeof t?.type === 'string' && !CHAT_TOOL_TYPES.has(t.type)
      )
    : undefined;
  if (builtIn) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Built-in tool '${String(builtIn.type)}' in config.tools is not supported on the 'chat_completions' transport (model ${modelName}). Use transport 'responses'.`,
    });
  }
  if (responsesServesTools) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `${modelName} does not support tools on the 'chat_completions' transport. Use transport 'responses'.`,
    });
  }
}

/**
 * Defines an OpenAI text model that serves each request over Chat Completions
 * or the Responses API, as the request's transport resolves. The action
 * advertises the union of both transports' capabilities and config keys.
 * A request's `config.version` replaces the model id for its transport
 * default, streaming, capability checks and body.
 * @param params.catalogInfo Model info of a model id from the model catalog:
 * its Chat Completions info, or the Responses API info for a Responses-only
 * model.
 * @param params.pluginTransport The plugin's `transport` option, validated.
 */
export function defineOpenAIModel(params: {
  name: string;
  client: OpenAI;
  catalogInfo: (modelId: string) => ModelInfo;
  pluginOptions: PluginOptions & InternalModelOptions;
  pluginTransport?: OpenAITransport;
}): ModelAction {
  const { name, client, catalogInfo, pluginOptions, pluginTransport } = params;
  const modelName = toModelName(name, pluginOptions.name);

  return model(
    {
      name: `${pluginOptions.name}/${modelName}`,
      ...dualTransportInfo(catalogInfo(modelName)),
      configSchema: OpenAIDualTransportConfigSchema,
    },
    (request, options) => {
      const { version, ...config } = request.config ?? {};
      const modelId =
        typeof version === 'string' && version ? version : modelName;
      const scoped = { ...request, config };
      const transport = resolveTransport({
        config,
        pluginTransport,
        modelName: modelId,
        baseURL: client.baseURL,
      });
      if (transport === 'responses') {
        return openAIResponsesModelRunner(modelId, client, pluginOptions, {
          streaming: !isNonStreamingResponsesModel(modelId),
          reasoning: isReasoningModel(modelId),
        })(scoped, options);
      }
      const info = catalogInfo(modelId);
      enforceChatLimits(modelId, info, client.baseURL, scoped);
      return openAIModelRunner(
        modelId,
        client,
        undefined,
        pluginOptions,
        undefined,
        info
      )(toChatRequest(scoped), {
        ...options,
        ...(typeof config.timeout === 'number'
          ? { timeout: config.timeout }
          : {}),
      });
    }
  );
}
