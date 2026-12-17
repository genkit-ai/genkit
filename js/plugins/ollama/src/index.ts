/**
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

import {
  embedderRef,
  modelActionMetadata,
  z,
  type ActionMetadata,
  type EmbedderReference,
  type ModelReference,
  type Part,
  type Role,
  type ToolRequest,
  type ToolRequestPart,
  type ToolResponse,
} from 'genkit';
import { logger } from 'genkit/logging';
import {
  getBasicUsageStats,
  modelRef,
  type GenerateRequest,
  type GenerateResponseData,
  type MessageData,
  type ModelInfo,
  type ToolDefinition,
} from 'genkit/model';
import {
  // Aliased: `model` is the ModelDefinition parameter name in ollamaModel().
  model as createModel,
  genkitPlugin,
  type GenkitPluginInstance,
} from 'genkit/plugin';
import type { ActionType } from 'genkit/registry';
import { ollamaEmbedder } from './embeddings.js';
import type {
  ApiType,
  ListLocalModelsResponse,
  LocalModel,
  Message,
  ModelDefinition,
  OllamaPluginParams,
  OllamaTool,
  OllamaToolCall,
  RequestHeaders,
} from './types.js';

export type { OllamaPluginParams };

export type OllamaPlugin = {
  (params?: OllamaPluginParams): GenkitPluginInstance;

  model(
    name: string,
    config?: z.infer<typeof OllamaConfigSchema>
  ): ModelReference<typeof OllamaConfigSchema>;
  embedder(name: string, config?: Record<string, any>): EmbedderReference;
};

const ANY_JSON_SCHEMA: Record<string, any> = {
  $schema: 'http://json-schema.org/draft-07/schema#',
};

const GENERIC_MODEL_INFO = {
  supports: {
    multiturn: true,
    media: true,
    tools: true,
    toolChoice: true,
    systemRole: true,
    constrained: 'all',
  },
} as ModelInfo;

const DEFAULT_OLLAMA_SERVER_ADDRESS = 'http://localhost:11434';

function initActions(serverAddress: string, params?: OllamaPluginParams) {
  return [
    ...(params?.models ?? []).map((model) =>
      ollamaModel(model, serverAddress, params?.requestHeaders)
    ),
    ...(params?.embedders ?? []).map((model) =>
      ollamaEmbedder({
        name: model.name,
        modelName: model.name,
        dimensions: model.dimensions,
        options: params!,
      })
    ),
  ];
}

function resolveAction(
  actionType: ActionType,
  actionName: string,
  serverAddress: string,
  requestHeaders?: RequestHeaders
) {
  // We can only dynamically resolve models, for embedders user must provide dimensions.
  if (actionType === 'model') {
    return ollamaModel(
      {
        name: actionName,
      },
      serverAddress,
      requestHeaders
    );
  }
  return undefined;
}

async function listActions(
  serverAddress: string,
  requestHeaders?: RequestHeaders
): Promise<ActionMetadata[]> {
  const models = await listLocalModels(serverAddress, requestHeaders);
  return (
    models
      // naively filter out embedders, unfortunately there's no better way.
      ?.filter((m) => m.model && !m.model.includes('embed'))
      .map((m) =>
        modelActionMetadata({
          name: m.model,
          info: GENERIC_MODEL_INFO,
        })
      ) || []
  );
}

function ollamaPlugin(params?: OllamaPluginParams): GenkitPluginInstance {
  if (!params) {
    params = {};
  }
  if (!params.serverAddress) {
    params.serverAddress = DEFAULT_OLLAMA_SERVER_ADDRESS;
  }
  const serverAddress = params.serverAddress;
  return genkitPlugin({
    name: 'ollama',
    init: () => initActions(serverAddress, params),
    resolve: (actionType, actionName) =>
      resolveAction(
        actionType,
        actionName,
        serverAddress,
        params?.requestHeaders
      ),
    list: () => listActions(serverAddress, params?.requestHeaders),
  });
}

async function listLocalModels(
  serverAddress: string,
  requestHeaders?: RequestHeaders
): Promise<LocalModel[]> {
  // We call the ollama list local models api: https://github.com/ollama/ollama/blob/main/docs/api.md#list-local-models
  let res;
  try {
    res = await fetch(serverAddress + '/api/tags', {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
        ...(await getHeaders(serverAddress, requestHeaders)),
      },
    });
  } catch (e) {
    throw new Error(`Make sure the Ollama server is running.`, {
      cause: e,
    });
  }
  const modelResponse = JSON.parse(await res.text()) as ListLocalModelsResponse;
  return modelResponse.models;
}

/**
 * Please refer to: https://github.com/ollama/ollama/blob/main/docs/modelfile.md
 * for further information. Unknown keys are forwarded as-is to the Ollama
 * `options` object.
 */
export const OllamaConfigSchema = z.looseObject({
  temperature: z
    .number()
    .min(0.0)
    .max(1.0)
    .describe(
      'Controls the degree of randomness in token selection. A lower value is ' +
        'good for a more predictable response. A higher value leads to more ' +
        'diverse or unexpected results. The default value is 0.8.'
    )
    .optional(),
  maxOutputTokens: z
    .number()
    .describe('The maximum number of tokens to include in the response.')
    .optional(),
  topK: z
    .number()
    .describe(
      'The maximum number of tokens to consider when sampling. The default value is 40.'
    )
    .optional(),
  topP: z
    .number()
    .min(0)
    .max(1.0)
    .describe(
      'Decides how many possible words to consider. A higher value means ' +
        'that the model looks at more possible words, even the less likely ' +
        'ones, which makes the generated text more diverse. The default value is 0.9.'
    )
    .optional(),
  stopSequences: z
    .array(z.string())
    .max(5)
    .describe(
      'Set of character sequences (up to 5) that will stop output generation.'
    )
    .optional(),
});

function ollamaModel(
  model: ModelDefinition,
  serverAddress: string,
  requestHeaders?: RequestHeaders
) {
  return createModel(
    {
      name: model.name,
      label: `Ollama - ${model.name}`,
      configSchema: OllamaConfigSchema,
      supports: {
        multiturn: !model.type || model.type === 'chat',
        systemRole: true,
        tools: model.supports?.tools,
      },
    },
    async (input, { streamingRequested, sendChunk }) => {
      const { topP, topK, stopSequences, maxOutputTokens, ...rest } =
        input.config as any;
      const options: Record<string, any> = { ...rest };
      if (topP !== undefined) {
        options.top_p = topP;
      }
      if (topK !== undefined) {
        options.top_k = topK;
      }
      if (stopSequences !== undefined) {
        options.stop = stopSequences.join('');
      }
      if (maxOutputTokens !== undefined) {
        options.num_predict = maxOutputTokens;
      }
      const type = model.type ?? 'chat';
      const request = toOllamaRequest(
        model.name,
        input,
        options,
        type,
        streamingRequested
      );
      logger.debug(request, `ollama request (${type})`);

      const extraHeaders = await getHeaders(
        serverAddress,
        requestHeaders,
        model,
        input
      );
      let res;
      try {
        res = await fetch(
          serverAddress + (type === 'chat' ? '/api/chat' : '/api/generate'),
          {
            method: 'POST',
            body: JSON.stringify(request),
            headers: {
              'Content-Type': 'application/json',
              ...extraHeaders,
            },
          }
        );
      } catch (e) {
        const cause = (e as any).cause;
        if (
          cause &&
          cause instanceof Error &&
          cause.message?.includes('ECONNREFUSED')
        ) {
          cause.message += '. Make sure the Ollama server is running.';
          throw cause;
        }
        throw e;
      }
      if (!res.body) {
        throw new Error('Response has no body');
      }

      let message: MessageData;

      if (streamingRequested) {
        const reader = res.body.getReader();
        const textDecoder = new TextDecoder();
        let textResponse = '';
        const toolRequests: ToolRequestPart[] = [];
        let buffer = '';

        const processLine = (line: string) => {
          const trimmed = line.trim();
          if (!trimmed) {
            return;
          }
          const json = JSON.parse(trimmed);
          if (json.error) {
            throw new Error(json.error);
          }
          if (type === 'chat' && json.message == null) {
            return;
          }
          if (type === 'generate' && json.response == null) {
            return;
          }
          const parsed = parseMessage(json, type);
          sendChunk({
            index: 0,
            content: parsed.content,
          });
          for (const part of parsed.content) {
            if (part.text) {
              textResponse += part.text;
            }
            if (part.toolRequest) {
              toolRequests.push(part as ToolRequestPart);
            }
          }
        };

        try {
          for await (const chunk of readChunks(reader)) {
            buffer += textDecoder.decode(chunk, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() ?? '';
            for (const line of lines) {
              processLine(line);
            }
          }
          buffer += textDecoder.decode();
          processLine(buffer);
        } finally {
          // Catch prevents unhandled promise rejection if the stream was already cleanly finalized
          reader.cancel().catch(() => {});
        }

        const content: Part[] = [];
        if (textResponse) {
          content.push({ text: textResponse });
        }
        if (toolRequests.length > 0) {
          content.push(...toolRequests);
        }
        if (content.length === 0) {
          content.push({ text: '' });
        }

        message = {
          role: 'model',
          content,
        };
      } else {
        const txtBody = await res.text();
        const json = JSON.parse(txtBody);
        logger.debug(txtBody, 'ollama raw response');

        message = parseMessage(json, type);
      }

      return {
        message,
        usage: getBasicUsageStats(input.messages, message),
        finishReason: 'stop',
      } as GenerateResponseData;
    }
  );
}

function parseMessage(response: any, type: ApiType): MessageData {
  if (response.error) {
    throw new Error(response.error);
  }
  if (type === 'chat') {
    // Tool calling is available only on the 'chat' API, not on 'generate'
    // https://github.com/ollama/ollama/blob/main/docs/api.md#chat-request-with-tools
    if (response.message.tool_calls && response.message.tool_calls.length > 0) {
      const content: Part[] = [];
      if (response.message.content) {
        content.push({ text: response.message.content });
      }
      content.push(...toGenkitToolRequest(response.message.tool_calls));
      return {
        role: toGenkitRole(response.message.role),
        content,
      };
    } else {
      return {
        role: toGenkitRole(response.message.role),
        content: [
          {
            text: response.message.content,
          },
        ],
      };
    }
  } else {
    return {
      role: 'model',
      content: [
        {
          text: response.response,
        },
      ],
    };
  }
}

async function getHeaders(
  serverAddress: string,
  requestHeaders?: RequestHeaders,
  model?: ModelDefinition,
  input?: GenerateRequest
): Promise<Record<string, string> | void> {
  return requestHeaders
    ? typeof requestHeaders === 'function'
      ? await requestHeaders({
          serverAddress,
          model,
          modelRequest: input,
        })
      : requestHeaders
    : {};
}

function toOllamaRequest(
  name: string,
  input: GenerateRequest,
  options: Record<string, any>,
  type: ApiType,
  stream: boolean
) {
  const request: any = {
    model: name,
    options,
    stream,
    tools: input.tools?.filter(isValidOllamaTool).map(toOllamaTool),
  };
  if (type === 'chat') {
    const messages: Message[] = [];
    input.messages.forEach((m) => {
      let messageText = '';
      const role = toOllamaRole(m.role);
      const images: string[] = [];
      const toolRequests: ToolRequest[] = [];
      const toolResponses: ToolResponse[] = [];
      m.content.forEach((c) => {
        if (c.text) {
          messageText += c.text;
        }
        if (c.media) {
          let imageUri = c.media.url;
          // ollama doesn't accept full data URIs, just the base64 encoded image,
          // strip out data URI prefix (ex. `data:image/jpeg;base64,`)
          if (imageUri.startsWith('data:')) {
            imageUri = imageUri.substring(imageUri.indexOf(',') + 1);
          }
          images.push(imageUri);
        }
        if (c.toolRequest) {
          toolRequests.push(c.toolRequest);
        }
        if (c.toolResponse) {
          toolResponses.push(c.toolResponse);
        }
      });
      if (toolResponses.length > 0) {
        // Tool messages only carry text: text content is appended to the
        // output, images are sent in a user message right after the tool
        // messages, anything else becomes a text note.
        const toolImages: string[] = [];
        toolResponses.forEach((t) => {
          const text: string[] =
            t.output === undefined
              ? []
              : [
                  typeof t.output === 'string'
                    ? t.output
                    : JSON.stringify(t.output),
                ];
          for (const p of t.content ?? []) {
            const image = p.media && toOllamaImage(p.media);
            if (p.text !== undefined) text.push(p.text);
            else if (image) toolImages.push(image);
            else if (p.resource) text.push(`Resource: ${p.resource.uri}`);
            else if (p.media) {
              text.push(
                `[${mediaContentType(p.media) || 'media'} content omitted: not supported by the model]`
              );
            } else text.push(JSON.stringify(p.data ?? p));
          }
          messages.push({
            role,
            content: text.join('\n\n'),
            tool_name: t.name,
          });
        });
        if (toolImages.length > 0) {
          messages.push({
            role: 'user',
            content: 'Images returned by the tool calls above:',
            images: toolImages,
          });
        }
      } else {
        messages.push({
          role: role,
          content: messageText,
          images: images.length > 0 ? images : undefined,
          tool_calls:
            toolRequests.length > 0
              ? toOllamaToolCall(toolRequests)
              : undefined,
        });
      }
    });
    request.messages = messages;
  } else {
    request.prompt = getPrompt(input);
    request.system = getSystemMessage(input);
  }
  return request;
}

/**
 * The base64 data of an inline image (Ollama takes images as bare base64), or
 * undefined for anything else.
 */
function toOllamaImage(media: { url: string; contentType?: string }) {
  if (!media.url.startsWith('data:')) return undefined;
  if (!mediaContentType(media).startsWith('image/')) return undefined;
  return media.url.substring(media.url.indexOf(',') + 1);
}

/** A media part's content type, from `contentType` or its data URL. */
function mediaContentType(media: { url: string; contentType?: string }) {
  if (media.contentType) return media.contentType;
  return media.url.match(/^data:([^;,]+)/)?.[1] ?? '';
}

function toOllamaRole(role: string) {
  if (role === 'model') {
    return 'assistant';
  }
  return role; // everything else seems to match
}

function toGenkitRole(role: string): Role {
  if (role === 'assistant') {
    return 'model';
  }
  return role as Role; // everything else seems to match
}

function toOllamaTool(tool: ToolDefinition): OllamaTool {
  return {
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.inputSchema ?? ANY_JSON_SCHEMA,
    },
  };
}

function toOllamaToolCall(toolRequests: ToolRequest[]): OllamaToolCall[] {
  return toolRequests.map((t) => ({
    function: {
      name: t.name,
      // This should be safe since we already filtered tools that don't accept
      // objects
      arguments: t.input as Record<string, any>,
    },
  }));
}

function toGenkitToolRequest(tool_calls: OllamaToolCall[]): ToolRequestPart[] {
  return tool_calls.map((t) => ({
    toolRequest: {
      name: t.function.name,
      ref: t.function.index ? t.function.index.toString() : undefined,
      input: t.function.arguments,
    },
  }));
}

function readChunks<T>(reader: ReadableStreamDefaultReader<T>) {
  return {
    async *[Symbol.asyncIterator]() {
      let readResult = await reader.read();
      while (!readResult.done) {
        yield readResult.value;
        readResult = await reader.read();
      }
    },
  };
}

function getPrompt(input: GenerateRequest): string {
  return input.messages
    .filter((m) => m.role !== 'system')
    .map((m) => m.content.map((c) => c.text).join())
    .join();
}

function getSystemMessage(input: GenerateRequest): string {
  return input.messages
    .filter((m) => m.role === 'system')
    .map((m) => m.content.map((c) => c.text).join())
    .join();
}

function isValidOllamaTool(tool: ToolDefinition): boolean {
  if (tool.inputSchema?.type !== 'object') {
    throw new Error(
      `Unsupported tool: '${tool.name}'. Ollama only supports tools with object inputs`
    );
  }
  return true;
}

export const ollama = ollamaPlugin as OllamaPlugin;
ollama.model = (
  name: string,
  config?: z.infer<typeof OllamaConfigSchema>
): ModelReference<typeof OllamaConfigSchema> => {
  return modelRef({
    name: `ollama/${name}`,
    config,
    configSchema: OllamaConfigSchema,
  });
};
ollama.embedder = (
  name: string,
  config?: Record<string, any>
): EmbedderReference => {
  return embedderRef({
    name: `ollama/${name}`,
    config,
  });
};
