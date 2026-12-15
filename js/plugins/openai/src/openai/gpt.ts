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

import { z } from 'genkit';
import { ModelInfo, ModelReference } from 'genkit/model';
import {
  ChatCompletionCommonConfigSchema,
  compatOaiModelRef,
} from '../model.js';
import { toModelName } from '../utils.js';
import { CHAT_NO_TOOLS_MODELS } from './transport-data.js';
import { OPENAI_TRANSPORTS, isResponsesOnlyModelName } from './transport.js';

/** Config keys that OpenAI models declare on both APIs. */
export const OPENAI_SHARED_CONFIG_SHAPE = {
  store: z.boolean().optional(),
  strict: z.boolean().optional(),
  /** The API to send the request over; see the plugin README. */
  transport: z.enum(OPENAI_TRANSPORTS).optional(),
};

/** OpenAI Custom configuration schema. */
export const OpenAIChatCompletionConfigSchema =
  ChatCompletionCommonConfigSchema.extend(OPENAI_SHARED_CONFIG_SHAPE);

/** OpenAI ModelRef helper, with OpenAI specific config. */
export function openAIModelRef(params: {
  name: string;
  info?: ModelInfo;
  config?: any;
}): ModelReference<typeof OpenAIChatCompletionConfigSchema> {
  return compatOaiModelRef({
    ...params,
    info: params.info,
    configSchema: OpenAIChatCompletionConfigSchema,
    namespace: 'openai',
  });
}

/**
 * When a Chat Completions request may include function tools:
 * - `always`: no restriction.
 * - `effortNone`: only when the effective reasoning effort is `none`.
 * - `never`: not at all.
 */
type ToolsSupport = 'always' | 'effortNone' | 'never';

interface GptModelSpec {
  /** Capabilities other than `tools` and `toolChoice`, which `gptModelInfo` sets. */
  supports: Omit<NonNullable<ModelInfo['supports']>, 'tools' | 'toolChoice'>;
  /** Unset: `never` for the {@link CHAT_NO_TOOLS_MODELS}, else `always`. */
  tools?: ToolsSupport;
  /**
   * Shutdown date (YYYY-MM-DD) of the model, or for an alias, of the snapshot
   * it resolves to. Sets stage 'deprecated'.
   */
  shutdownDate?: string;
  /** Whether the model is a reasoning model, which emits reasoning items. */
  reasoning?: boolean;
}

const CHAT_SUPPORTS = {
  multiturn: true,
  media: true,
  systemRole: true,
  output: ['text', 'json'],
  constrained: 'all',
} as const satisfies GptModelSpec['supports'];
const O_SERIES_SUPPORTS = {
  multiturn: true,
  media: true,
  systemRole: false,
  output: ['text', 'json'],
  constrained: 'all',
} as const satisfies GptModelSpec['supports'];
const SEARCH_SUPPORTS = {
  multiturn: true,
  media: false,
  systemRole: true,
  output: ['text', 'json'],
  constrained: 'all',
} as const satisfies GptModelSpec['supports'];

/**
 * The OpenAI chat catalog: one entry per registered model id. Model info
 * (stage, supports.tools) is derived from these entries.
 */
const GPT_MODEL_SPECS = {
  'gpt-4o': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2027-01-14',
  },
  'gpt-4o-mini': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2027-01-14',
  },
  'gpt-4.1': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2027-01-14',
  },
  'gpt-4.1-mini': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2027-01-14',
  },
  o3: {
    supports: O_SERIES_SUPPORTS,
    tools: 'always',
    shutdownDate: '2026-12-11',
    reasoning: true,
  },
  'gpt-5': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2026-12-11',
    reasoning: true,
  },
  'gpt-5-mini': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2026-12-11',
    reasoning: true,
  },
  'gpt-5-nano': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2026-12-11',
    reasoning: true,
  },
  'gpt-5-search-api': { supports: SEARCH_SUPPORTS, tools: 'never' },
  'gpt-5.1': {
    supports: CHAT_SUPPORTS,
    tools: 'always',
    shutdownDate: '2027-04-01',
    reasoning: true,
  },
  'gpt-5.2': { supports: CHAT_SUPPORTS, tools: 'always', reasoning: true },
  'gpt-5.4': { supports: CHAT_SUPPORTS, tools: 'effortNone', reasoning: true },
  'gpt-5.4-mini': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    reasoning: true,
  },
  'gpt-5.4-nano': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    shutdownDate: '2027-04-01',
    reasoning: true,
  },
  'gpt-5.5': { supports: CHAT_SUPPORTS, tools: 'effortNone', reasoning: true },
  'gpt-5.6-luna': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    reasoning: true,
  },
  'gpt-5.6-terra': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    reasoning: true,
  },
  'gpt-5.6-sol': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    reasoning: true,
  },
  'gpt-6-astra': { supports: CHAT_SUPPORTS, reasoning: true },
  'gpt-6-sol': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    reasoning: true,
  },
  'gpt-6-luna': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    reasoning: true,
  },
  'gpt-6.1-sol': { supports: CHAT_SUPPORTS, reasoning: true },
  'gpt-6.1-terra': {
    supports: CHAT_SUPPORTS,
    tools: 'effortNone',
    reasoning: true,
  },
} as const satisfies Record<string, GptModelSpec>;

type GptModelId = keyof typeof GPT_MODEL_SPECS;

function gptModelInfo(id: GptModelId): ModelInfo {
  const spec: GptModelSpec = GPT_MODEL_SPECS[id];
  const tools =
    spec.tools ??
    ((CHAT_NO_TOOLS_MODELS as readonly string[]).includes(id)
      ? 'never'
      : 'always');
  return {
    supports: {
      ...spec.supports,
      tools: tools !== 'never',
      toolChoice: tools !== 'never',
    },
    ...(spec.shutdownDate ? { stage: 'deprecated' as const } : {}),
  };
}

export const SUPPORTED_GPT_MODELS = Object.fromEntries(
  Object.keys(GPT_MODEL_SPECS).map((id) => [
    id,
    openAIModelRef({ name: id, info: gptModelInfo(id as GptModelId) }),
  ])
) as {
  [K in GptModelId]: ModelReference<typeof OpenAIChatCompletionConfigSchema>;
};

const SNAPSHOT_DATE_SUFFIX = /-\d{4}-\d{2}-\d{2}$/;

/** Shut-down snapshots of catalogued aliases, which must not get live info. */
const SHUT_DOWN_SNAPSHOTS: ReadonlySet<string> = new Set(['gpt-4o-2024-05-13']);

function gptModelId(name: string): GptModelId | undefined {
  const id = toModelName(name, 'openai');
  const isId = (k: string): k is GptModelId =>
    Object.hasOwn(GPT_MODEL_SPECS, k);
  if (isId(id)) return id;
  if (SHUT_DOWN_SNAPSHOTS.has(id)) return undefined;
  const alias = id.replace(SNAPSHOT_DATE_SUFFIX, '');
  return isId(alias) ? alias : undefined;
}

/**
 * Whether an OpenAI model id names a known reasoning model: a Responses-only
 * model, or a catalogued chat model (or live dated snapshot) marked
 * `reasoning`. Other ids are not.
 */
export function isReasoningModel(name: string): boolean {
  if (isResponsesOnlyModelName(toModelName(name, 'openai'))) return true;
  const id = gptModelId(name);
  const spec: GptModelSpec | undefined = id && GPT_MODEL_SPECS[id];
  return spec?.reasoning === true;
}

/**
 * Returns a chat model reference for an OpenAI model id. Catalogued ids carry
 * catalog info (including stage). Live dated snapshots carry their alias's
 * info. Other ids get generic info.
 */
export function gptModelRef(
  name: string,
  config?: z.infer<typeof OpenAIChatCompletionConfigSchema>
): ModelReference<typeof OpenAIChatCompletionConfigSchema> {
  const id = gptModelId(name);
  return openAIModelRef({ name, info: id && gptModelInfo(id), config });
}
