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

import { MistralGCP } from '@mistralai/mistralai-gcp';
import {
  ChatCompletionChoiceFinishReason,
  type AssistantMessage,
  type ChatCompletionRequest,
  type ChatCompletionResponse,
  type CompletionChunk,
  type DeltaMessage,
  type FunctionCall,
  type Tool as MistralTool,
  type SystemMessage,
  type ToolCall,
  type ToolMessage,
  type UsageInfo,
  type UserMessage,
} from '@mistralai/mistralai-gcp/models/components/index.js';
import {
  ActionMetadata,
  z,
  type GenerateRequest,
  type MessageData,
  type ModelReference,
  type ModelResponseData,
  type Part,
  type Role,
  type ToolRequestPart,
} from 'genkit';
import { ModelInfo, modelRef, type ModelAction } from 'genkit/model';
import { model as pluginModel } from 'genkit/plugin';
import type { InferOutput } from 'genkit/schema';
import { getGenkitClientHeader } from '../../common/index.js';
import { PluginOptions } from './types.js';
import { checkModelName } from './utils.js';

/**
 * See https://docs.mistral.ai/api/#tag/chat/operation/chat_completion_v1_chat_completions_post
 */
export const MistralConfigSchema = z.looseObject({
  // TODO: Update this with all the parameters in
  // https://docs.mistral.ai/api/#tag/chat/operation/chat_completion_v1_chat_completions_post.
  temperature: z
    .number()
    .describe(
      'Controls the degree of randomness in token selection. A lower value is ' +
        'good for a more predictable response. A higher value leads to more ' +
        'diverse or unexpected results.'
    )
    .optional(),
  maxOutputTokens: z
    .number()
    .describe('The maximum number of tokens to include in the response.')
    .optional(),
  topP: z
    .number()
    .describe(
      'Decides how many possible words to consider. A higher value means ' +
        'that the model looks at more possible words, even the less likely ' +
        'ones, which makes the generated text more diverse. The default value is 1.'
    )
    .optional(),
  stopSequences: z
    .array(z.string())
    .max(5)
    .describe(
      'Set of character sequences (up to 5) that will stop output generation.'
    )
    .optional(),
  location: z.string().optional(),
});
export type MistralConfigSchemaType = typeof MistralConfigSchema;
export type MistralConfig = InferOutput<MistralConfigSchemaType>;

// This contains all the config schema types
type ConfigSchemaType = MistralConfigSchemaType;

function commonRef(
  name: string,
  info?: ModelInfo,
  configSchema: ConfigSchemaType = MistralConfigSchema
): ModelReference<ConfigSchemaType> {
  return modelRef({
    name: `vertex-model-garden/${name}`,
    configSchema,
    info: info ?? {
      supports: {
        multiturn: true,
        media: false,
        tools: true,
        systemRole: true,
        output: ['text'],
      },
    },
  });
}

export const GENERIC_MODEL = commonRef('mistral');

export const KNOWN_MODELS = {
  'mistral-medium-3': commonRef('mistral-medium-3'),
  'mistral-ocr-2505': commonRef('mistral-ocr-2505'),
  'mistral-small-2503': commonRef('mistral-small-2503'),
  'codestral-2': commonRef('codestral-2'),
};
export type KnownModels = keyof typeof KNOWN_MODELS;
export type MistralModelName = `${string}tral-${string}`;
export function isMistralModelName(value?: string): value is MistralModelName {
  return !!value?.includes('tral-');
}

export function model(
  version: string,
  options: MistralConfig = {}
): ModelReference<MistralConfigSchemaType> {
  const name = checkModelName(version);

  return modelRef({
    name: `vertex-model-garden/${name}`,
    config: options,
    configSchema: MistralConfigSchema,
    info: {
      ...GENERIC_MODEL.info,
    },
  });
}

export function listActions(clientOptions: ClientOptions): ActionMetadata[] {
  // TODO: figure out where to get a list of models maybe vertex list?
  return [];
}

interface ClientOptions {
  location: string;
  projectId: string;
}

export function listKnownModels(
  clientOptions: ClientOptions,
  pluginOptions?: PluginOptions
) {
  return Object.keys(KNOWN_MODELS).map((name) =>
    defineModel(name, clientOptions, pluginOptions)
  );
}

export function defineModel(
  name: string,
  clientOptions: ClientOptions,
  pluginOptions?: PluginOptions
): ModelAction {
  const ref = model(name);
  const getClient = createClientFactory(clientOptions.projectId);

  return pluginModel(
    {
      name: ref.name,
      ...ref.info,
      configSchema: ref.configSchema,
    },
    async (request, { streamingRequested, sendChunk }) => {
      const client = getClient(
        request.config?.location || clientOptions.location
      );
      const modelVersion = checkModelName(ref.name);
      const mistralRequest = toMistralRequest(modelVersion, request);
      const mistralOptions = {
        fetchOptions: {
          headers: {
            'X-Goog-Api-Client': getGenkitClientHeader(),
          },
        },
      };
      if (!streamingRequested) {
        // Non-streaming
        const response = await client.chat.complete(
          mistralRequest,
          mistralOptions
        );
        return fromMistralResponse(request, response);
      } else {
        // Streaming
        const stream = await client.chat.stream(mistralRequest, mistralOptions);
        const chunks: CompletionChunk[] = [];
        for await (const event of stream) {
          chunks.push(event.data);
          const parts = fromMistralCompletionChunk(event.data);
          if (parts.length > 0) {
            sendChunk({
              content: parts,
            });
          }
        }
        return fromMistralCompletionChunks(chunks);
      }
    }
  );
}

function createClientFactory(projectId: string) {
  const clients: Record<string, MistralGCP> = {};

  return (region: string): MistralGCP => {
    if (!region) {
      throw new Error('Region is required to create Mistral client');
    }

    try {
      if (!clients[region]) {
        clients[region] = new MistralGCP({
          region,
          projectId,
        });
      }
      return clients[region];
    } catch (error) {
      throw new Error(
        `Failed to create/retrieve Mistral client for region ${region}: ${error}`
      );
    }
  };
}

type MistralRole = 'assistant' | 'user' | 'tool' | 'system';

function toMistralRole(role: Role): MistralRole {
  switch (role) {
    case 'model':
      return 'assistant';
    case 'user':
      return 'user';
    case 'tool':
      return 'tool';
    case 'system':
      return 'system';
    default:
      throw new Error(`Unknwon role ${role}`);
  }
}
function toMistralToolRequest(toolRequest: Record<string, any>): FunctionCall {
  if (!toolRequest.name) {
    throw new Error('Tool name is required');
  }

  return {
    name: toolRequest.name,
    // Mistral expects arguments as either a string or object
    arguments:
      typeof toolRequest.input === 'string'
        ? toolRequest.input
        : JSON.stringify(toolRequest.input),
  };
}

export function toMistralRequest(
  model: string,
  input: GenerateRequest<typeof MistralConfigSchema>
): ChatCompletionRequest {
  const messages = input.messages.map((msg) => {
    // Handle regular text messages
    if (msg.content.every((part) => part.text)) {
      const content = msg.content.map((part) => part.text || '').join('');
      return {
        role: toMistralRole(msg.role),
        content,
      };
    }

    // Handle assistant's tool/function calls
    const toolRequest = msg.content.find((part) => part.toolRequest);
    if (toolRequest?.toolRequest) {
      const functionCall = toMistralToolRequest(toolRequest.toolRequest);
      return {
        role: 'assistant' as const,
        content: null,
        toolCalls: [
          {
            id: toolRequest.toolRequest.ref,
            type: 'function',
            function: {
              name: functionCall.name,
              arguments: functionCall.arguments,
            },
          },
        ],
      };
    }

    // Handle tool responses
    const toolResponse = msg.content.find((part) => part.toolResponse);
    if (toolResponse?.toolResponse) {
      return {
        role: 'tool' as const,
        name: toolResponse.toolResponse.name,
        content: JSON.stringify(toolResponse.toolResponse.output),
        toolCallId: toolResponse.toolResponse.ref, // This must match the id from tool_calls
      };
    }

    return {
      role: toMistralRole(msg.role),
      content: msg.content.map((part) => part.text || '').join(''),
    };
  });

  validateToolSequence(messages); // This line exists but might not be running?

  const request: ChatCompletionRequest = {
    model,
    messages,
    maxTokens: input.config?.maxOutputTokens ?? 1024,
    temperature: input.config?.temperature ?? 0.7,
    ...(input.config?.topP && { topP: input.config.topP }),
    ...(input.config?.stopSequences && { stop: input.config.stopSequences }),
    ...(input.tools && {
      tools: input.tools.map((tool) => ({
        type: 'function',
        function: {
          name: tool.name,
          description: tool.description,
          parameters: tool.inputSchema || {},
        },
      })) as MistralTool[],
    }),
  };

  return request;
}
// Helper to convert Mistral AssistantMessage content into Genkit parts
function fromMistralTextPart(content: string): Part {
  return {
    text: content,
  };
}

// Helper to convert Mistral ToolCall into Genkit parts
function fromMistralToolCall(toolCall: ToolCall): ToolRequestPart {
  if (!toolCall.function) {
    throw new Error('Tool call must include a function definition');
  }

  return {
    toolRequest: {
      ref: toolCall.id,
      name: toolCall.function.name,
      input:
        typeof toolCall.function.arguments === 'string'
          ? JSON.parse(toolCall.function.arguments)
          : toolCall.function.arguments,
    },
  };
}

// Converts Mistral AssistantMessage content into Genkit parts
function fromMistralMessage(message: AssistantMessage): Part[] {
  const parts: Part[] = [];

  // Handle textual content
  if (typeof message.content === 'string') {
    parts.push(fromMistralTextPart(message.content));
  } else if (Array.isArray(message.content)) {
    // If content is an array of ContentChunk, handle each chunk
    message.content.forEach((chunk) => {
      if (chunk.type === 'text') {
        parts.push(fromMistralTextPart(chunk.text));
      }
      // Add support for other ContentChunk types here if needed
    });
  }

  // Handle tool calls if present
  if (message.toolCalls) {
    message.toolCalls.forEach((toolCall) => {
      parts.push(fromMistralToolCall(toolCall));
    });
  }

  return parts;
}

// Maps Mistral finish reasons to Genkit finish reasons
export function fromMistralFinishReason(
  reason: ChatCompletionChoiceFinishReason | undefined
): 'length' | 'unknown' | 'stop' | 'blocked' | 'other' {
  switch (reason) {
    case ChatCompletionChoiceFinishReason.Stop:
      return 'stop';
    case ChatCompletionChoiceFinishReason.Length:
    case ChatCompletionChoiceFinishReason.ModelLength:
      return 'length';
    case ChatCompletionChoiceFinishReason.Error:
      return 'other'; // Map generic errors to "other"
    case ChatCompletionChoiceFinishReason.ToolCalls:
      return 'stop'; // Assuming tool calls signify a "stop" in processing
    default:
      return 'other'; // For undefined or unmapped reasons
  }
}

// Converts a Mistral response to a Genkit response
export function fromMistralResponse(
  _input: GenerateRequest<typeof MistralConfigSchema>,
  response: ChatCompletionResponse
): ModelResponseData {
  const firstChoice = response.choices?.[0];
  // Convert content from Mistral response to Genkit parts
  const contentParts: Part[] = firstChoice?.message
    ? fromMistralMessage(firstChoice.message)
    : [];

  const message: MessageData = {
    role: 'model',
    content: contentParts,
  };

  return {
    message,
    finishReason: fromMistralFinishReason(firstChoice?.finishReason),
    usage: {
      inputTokens: response.usage.promptTokens,
      outputTokens: response.usage.completionTokens,
    },
    raw: response, // Include the raw response for debugging or additional context
  };
}

type MistralMessage =
  AssistantMessage | ToolMessage | SystemMessage | UserMessage;

// Helper function to validate tool calls and responses match
function validateToolSequence(messages: MistralMessage[]) {
  const toolCalls = (
    messages.filter((m) => {
      return m.role === 'assistant' && m.toolCalls;
    }) as AssistantMessage[]
  ).reduce((acc: ToolCall[], m) => {
    if (m.toolCalls) {
      return [...acc, ...m.toolCalls];
    }
    return acc;
  }, []);

  const toolResponses = messages.filter(
    (m) => m.role === 'tool'
  ) as ToolMessage[];

  if (toolCalls.length !== toolResponses.length) {
    throw new Error(
      `Mismatch between tool calls (${toolCalls.length}) and responses (${toolResponses.length})`
    );
  }

  toolResponses.forEach((response) => {
    const matchingCall = toolCalls.find(
      (call) => call.id === response.toolCallId
    );
    if (!matchingCall) {
      throw new Error(
        `Tool response with ID ${response.toolCallId} has no matching call`
      );
    }
  });
}

function fromMistralDeltaText(content: DeltaMessage['content']): string {
  if (typeof content === 'string') return content;
  return (content ?? [])
    .map((chunk) => (chunk.type === 'text' ? chunk.text : ''))
    .join('');
}

export function fromMistralCompletionChunk(chunk: CompletionChunk): Part[] {
  if (!chunk.choices?.[0]?.delta) return [];

  const delta = chunk.choices[0].delta;
  const parts: Part[] = [];

  const text = fromMistralDeltaText(delta.content);
  if (text) {
    parts.push({ text });
  }

  if (delta.toolCalls) {
    delta.toolCalls.forEach((toolCall) => {
      if (!toolCall.function) return;

      parts.push({
        toolRequest: {
          ref: toolCall.id,
          name: toolCall.function.name,
          input:
            typeof toolCall.function.arguments === 'string'
              ? JSON.parse(toolCall.function.arguments)
              : toolCall.function.arguments,
        },
      });
    });
  }

  return parts;
}

export function fromMistralCompletionChunks(
  chunks: CompletionChunk[]
): ModelResponseData {
  const choices = chunks.flatMap((chunk) => chunk.choices?.slice(0, 1) ?? []);
  const finishReason = choices.reduce<
    ChatCompletionChoiceFinishReason | undefined
  >((last, choice) => choice.finishReason ?? last, undefined);
  const usage = chunks.reduce<UsageInfo | undefined>(
    (last, chunk) => chunk.usage ?? last,
    undefined
  );

  return {
    message: {
      role: 'model',
      content: fromMistralMessage({
        content:
          choices
            .map(({ delta }) => fromMistralDeltaText(delta?.content))
            .join('') || null,
        toolCalls: choices.flatMap(({ delta }) =>
          (delta?.toolCalls ?? []).filter((toolCall) => !!toolCall.function)
        ),
      }),
    },
    finishReason: fromMistralFinishReason(finishReason),
    usage: {
      inputTokens: usage?.promptTokens,
      outputTokens: usage?.completionTokens,
    },
    raw: chunks,
  };
}
