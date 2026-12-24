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

import { GenkitError } from 'genkit';
import {
  RESPONSES_NON_STREAMING_MODELS,
  RESPONSES_ONLY_MODELS,
} from './transport-data.js';

/** The values of the `transport` setting. */
export const OPENAI_TRANSPORTS = ['chat_completions', 'responses'] as const;

/** The OpenAI API a request is sent over. */
export type OpenAITransport = (typeof OPENAI_TRANSPORTS)[number];

type ResponsesOnlyBaseName = (typeof RESPONSES_ONLY_MODELS)[number];

/**
 * A model name served only over the Responses API: one of
 * {@link RESPONSES_ONLY_MODELS} or a suffixed form of one.
 */
export type ResponsesOnlyModelName =
  ResponsesOnlyBaseName | (`${ResponsesOnlyBaseName}-${string}` & {});

/**
 * Whether a bare model name (no plugin namespace) is a Responses-only model.
 */
export function isResponsesOnlyModelName(
  name: string
): name is ResponsesOnlyModelName {
  return RESPONSES_ONLY_MODELS.some(
    (base) => name === base || name.startsWith(`${base}-`)
  );
}

/**
 * Validates a transport value. `undefined` and `null` mean "not set".
 * @throws GenkitError INVALID_ARGUMENT for any other non-member value.
 */
export function parseTransport(
  value: unknown,
  source: 'config' | 'plugin option'
): OpenAITransport | undefined {
  if (value === undefined || value === null) return undefined;
  if ((OPENAI_TRANSPORTS as readonly unknown[]).includes(value)) {
    return value as OpenAITransport;
  }
  throw new GenkitError({
    status: 'INVALID_ARGUMENT',
    message: `Unknown transport '${String(value)}' (${source}). Use 'chat_completions' or 'responses'.`,
  });
}

/**
 * Whether an OpenAI client base URL points at OpenAI's own API host:
 * `api.openai.com` or a regional `*.api.openai.com` host, over HTTPS on the
 * default port.
 */
export function isOpenAIHost(baseURL: string): boolean {
  try {
    const url = new URL(baseURL);
    const host = url.hostname;
    return (
      url.protocol === 'https:' &&
      !url.port &&
      (host === 'api.openai.com' || host.endsWith('.api.openai.com'))
    );
  } catch {
    return false;
  }
}

/**
 * The transport a model uses when nothing sets one. Responses-only models
 * default to `responses` only on OpenAI's own host: a gateway or proxy may not
 * serve `/v1/responses`.
 * @param modelName The bare model name. `ft:` ids use the model they were
 * tuned from.
 * @param baseURL The base URL of the OpenAI client.
 */
export function defaultTransport(
  modelName: string,
  baseURL: string
): OpenAITransport {
  const base = modelName.startsWith('ft:')
    ? modelName.split(':')[1]
    : modelName;
  return isOpenAIHost(baseURL) && isResponsesOnlyModelName(base)
    ? 'responses'
    : 'chat_completions';
}

/**
 * Resolves the transport of one request: request config, then the plugin
 * option, then the model default.
 */
export function resolveTransport(params: {
  config: Record<string, unknown> | undefined;
  pluginTransport: OpenAITransport | undefined;
  modelName: string;
  baseURL: string;
}): OpenAITransport {
  return (
    parseTransport(params.config?.transport, 'config') ??
    params.pluginTransport ??
    defaultTransport(params.modelName, params.baseURL)
  );
}

/**
 * Whether a model rejects streaming on the Responses API. A suffixed id
 * matches like its base.
 */
export function isNonStreamingResponsesModel(modelName: string): boolean {
  return RESPONSES_NON_STREAMING_MODELS.some(
    (base) => modelName === base || modelName.startsWith(`${base}-`)
  );
}
