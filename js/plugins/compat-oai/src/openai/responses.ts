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

import { modelRef, z } from 'genkit';
import { ModelInfo, ModelReference } from 'genkit/model';
import { ResponsesCommonConfigSchema } from '../responses.js';
import { OPENAI_SHARED_CONFIG_SHAPE } from './gpt.js';
import { SERVED_RESPONSES_ONLY_MODELS } from './transport-data.js';

/**
 * Config schema of OpenAI models served over the Responses API.
 *
 * - `store` defaults to `false`. With `store: true` the request chains onto
 *   the newest stored response in the history; see the plugin README.
 * - `strict` maps to `text.format.strict` of an output schema.
 * - `timeout` (ms) is a request option of the OpenAI SDK call.
 * - `tools` holds raw OpenAI built-in tools (`web_search`, `code_interpreter`,
 *   ...), sent after the Genkit tools. Function tools are Genkit tools.
 * - `previousResponseId` chains this request onto a stored response; see the
 *   plugin README.
 * - `reasoningEffort` / `reasoningSummary` map to `reasoning.effort` /
 *   `reasoning.summary`, over any raw `reasoning` object.
 * - `transport` selects the API; see the plugin README.
 *
 * Undeclared keys are sent to the API as they are.
 */
export const OpenAIResponsesConfigSchema = ResponsesCommonConfigSchema.extend({
  ...OPENAI_SHARED_CONFIG_SHAPE,
  timeout: z.number().int().positive().optional(),
  tools: z.array(z.object({ type: z.string() }).passthrough()).optional(),
  previousResponseId: z.string().optional(),
  reasoningEffort: z
    .enum(['none', 'minimal', 'low', 'medium', 'high', 'xhigh'])
    .optional(),
  reasoningSummary: z.enum(['auto', 'concise', 'detailed']).optional(),
});

/** Model info of OpenAI models served over the Responses API. */
export const RESPONSES_MODEL_INFO: ModelInfo = {
  supports: {
    multiturn: true,
    tools: true,
    toolChoice: true,
    media: true,
    systemRole: true,
    output: ['text', 'json'],
    constrained: 'all',
  },
};

/** Model reference for an OpenAI model served over the Responses API. */
export function openAIResponsesModelRef(params: {
  name: string;
  config?: z.infer<typeof OpenAIResponsesConfigSchema>;
}): ModelReference<typeof OpenAIResponsesConfigSchema> {
  return modelRef({
    name: params.name,
    namespace: 'openai',
    configSchema: OpenAIResponsesConfigSchema,
    info: RESPONSES_MODEL_INFO,
    config: params.config,
  });
}

/** References of the Responses-only models registered at startup. */
export const SUPPORTED_RESPONSES_MODELS = Object.fromEntries(
  SERVED_RESPONSES_ONLY_MODELS.map((id) => [
    id,
    openAIResponsesModelRef({ name: id }),
  ])
) as {
  [K in (typeof SERVED_RESPONSES_ONLY_MODELS)[number]]: ModelReference<
    typeof OpenAIResponsesConfigSchema
  >;
};
