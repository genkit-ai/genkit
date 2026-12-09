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

import type {
  GenerateRequest,
  GenerateResponseChunkData,
  GenerateResponseData,
  MessageData,
  Part,
  StatusName,
  StreamingCallback,
} from 'genkit';
import { GenkitError, z } from 'genkit';
import { parsePartialJson } from 'genkit/extract';
import { logger } from 'genkit/logging';
import type { ToolDefinition } from 'genkit/model';
import OpenAI, { APIError } from 'openai';
import type {
  FunctionTool,
  Response as OpenAIResponse,
  ResponseCreateParamsNonStreaming,
  ResponseIncludable,
  ResponseInputContent,
  ResponseInputItem,
} from 'openai/resources/responses/responses.mjs';
import { PluginOptions } from './index.js';
import {
  needsRootWrapper,
  toGenkitError,
  type InternalModelOptions,
} from './model.js';
import { streamOpenAIResponse } from './responses-stream.js';
import { unwrapValue, wrapSchemaRoot } from './schema-root.js';
import { closeObjectSchemas } from './strict-schema.js';
import { effectiveToolChoice } from './tool-choice.js';
import {
  extractDataFromBase64Url,
  generateFilenameFromContentType,
  isImageContentType,
  maybeCreateRequestScopedOpenAIClient,
} from './utils.js';

type VisualDetailLevel = 'auto' | 'low' | 'high';

/**
 * Generation config shared by models served over the OpenAI Responses API.
 * `topK` and `stopSequences` have no Responses API equivalent.
 */
export const ResponsesCommonConfigSchema = z.looseObject({
  version: z
    .string()
    .describe('A specific model version to call instead of the selected model.')
    .optional(),
  temperature: z.number().min(0).max(2).optional(),
  maxOutputTokens: z
    .number()
    .describe('The maximum number of tokens to include in the response.')
    .optional(),
  topP: z
    .number()
    .describe(
      'Decides how many possible words to consider. A higher value means ' +
        'that the model looks at more possible words, even the less likely ' +
        'ones, which makes the generated text more diverse.'
    )
    .optional(),
  apiKey: z
    .string()
    .describe(
      'API Key to use for the model call, overrides API key provided in plugin config.'
    )
    .optional(),
});

/** A Responses API request body; `top_logprobs` is missing from the openai v4 types. */
export type ResponsesRequestBody = ResponseCreateParamsNonStreaming & {
  top_logprobs?: number | null;
};

// Missing from the openai v4 `ResponseIncludable` union.
const LOGPROBS_INCLUDE = 'message.output_text.logprobs' as ResponseIncludable;

/** An assistant input message rebuilt from Genkit parts, with no item id. */
interface AssistantTextInput {
  role: 'assistant';
  content: { type: 'output_text'; text: string }[];
}

/** A media type without its parameters, lowercased. */
function bareMediaType(contentType: string | undefined): string | undefined {
  return contentType?.split(';', 1)[0].trim().toLowerCase();
}

/** The bare media type of a base64 data URL, or `undefined` if the URL is not one. */
function dataUrlMediaType(url: string): string | undefined {
  const match = url.match(/^data:([^;,]+)(?:;[^,]*)?;base64,./s);
  return match ? bareMediaType(match[1]) : undefined;
}

/**
 * Converts a Genkit user part into a Responses API input content entry.
 * @throws GenkitError if the part cannot be sent as Responses API input.
 */
export function toOpenAIResponsesContent(
  part: Part,
  visualDetailLevel: VisualDetailLevel = 'auto'
): ResponseInputContent {
  if (part.text !== undefined) {
    return { type: 'input_text', text: part.text };
  }
  if (part.media) {
    const isDataUrl = part.media.url.startsWith('data:');
    const dataType = isDataUrl ? dataUrlMediaType(part.media.url) : undefined;
    const contentType = bareMediaType(part.media.contentType) || dataType;
    if (
      contentType?.startsWith('audio/') ||
      contentType?.startsWith('video/')
    ) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `The OpenAI Responses API does not accept audio or video input; got ${contentType}.`,
      });
    }
    // Media with no content type is sent as an image, as on Chat Completions.
    if (!contentType || isImageContentType(contentType)) {
      return {
        type: 'input_image',
        detail: visualDetailLevel,
        image_url: part.media.url,
      };
    }
    if (isDataUrl) {
      if (!dataType) {
        throw new GenkitError({
          status: 'INVALID_ARGUMENT',
          message: `Invalid data URL format for media: ${part.media.url.substring(0, 50)}...`,
        });
      }
      return {
        type: 'input_file',
        filename: generateFilenameFromContentType(contentType),
        file_data: part.media.url,
      };
    }
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `File URLs are not supported. Only base64-encoded files and image URLs are supported. Content type: ${contentType}`,
    });
  }
  throw new GenkitError({
    status: 'INVALID_ARGUMENT',
    message: `Unsupported genkit part fields encountered for current message role: ${JSON.stringify(part)}.`,
  });
}

/**
 * Converts a Genkit tool definition into a Responses API function tool.
 * `strict` is `false`, as on the Chat Completions path, so a tool behaves the
 * same on either transport.
 */
export function toOpenAIResponsesTool(tool: ToolDefinition): FunctionTool {
  return {
    type: 'function',
    name: tool.name,
    description: tool.description,
    parameters: tool.inputSchema ?? null,
    strict: false,
  };
}

/**
 * Rebuilds a prior model message as Responses API input items from its Genkit
 * parts, in order. Neighbouring text and data parts become the `output_text`
 * entries of one assistant message; a tool request becomes a `function_call`
 * item. Reasoning and custom parts carry nothing the API can use. Media is
 * not sent, with a warning: assistant input carries text only.
 * @throws GenkitError for parts an assistant input message cannot hold.
 */
function toModelTurnItems(parts: Part[]): ResponseInputItem[] {
  const items: ResponseInputItem[] = [];
  let message: AssistantTextInput | undefined;
  const addText = (text: string) => {
    if (!message) {
      message = { role: 'assistant', content: [] };
      items.push(message as unknown as ResponseInputItem);
    }
    message.content.push({ type: 'output_text', text });
  };
  for (const part of parts) {
    if (part.text !== undefined) {
      addText(part.text);
    } else if (part.data !== undefined) {
      addText(JSON.stringify(part.data));
    } else if (part.toolRequest !== undefined) {
      message = undefined;
      items.push({
        type: 'function_call',
        call_id: part.toolRequest.ref ?? '',
        name: part.toolRequest.name,
        arguments: JSON.stringify(part.toolRequest.input ?? {}),
      });
    } else if (part.reasoning !== undefined || part.custom !== undefined) {
      continue;
    } else if (part.media !== undefined) {
      logger.warn(
        'Not sending media from a model message back to OpenAI: the Responses API takes only text in assistant input.'
      );
    } else {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Unsupported genkit part fields encountered for current message role: ${JSON.stringify(part)}.`,
      });
    }
  }
  return items;
}

/**
 * Converts a tool response content part to either text (folded into the tool
 * output) or input content (images, PDFs) for the user item after the
 * outputs. Anything else becomes a text note.
 */
function toToolResultContent(
  part: Part,
  visualDetailLevel: VisualDetailLevel
): string | ResponseInputContent {
  if (part.text !== undefined) return part.text;
  if (part.resource) return `Resource: ${part.resource.uri}`;
  if (!part.media) return JSON.stringify(part.data ?? part);
  const inline = extractDataFromBase64Url(part.media.url);
  const contentType = part.media.contentType || inline?.contentType || '';
  const note = `[${contentType || 'media'} content omitted: not supported by the model]`;
  if (contentType.startsWith('text/') && inline) {
    // atob/TextDecoder rather than Buffer: Genkit also runs outside Node.
    try {
      return new TextDecoder().decode(
        Uint8Array.from(atob(inline.data), (c) => c.charCodeAt(0))
      );
    } catch {
      return note;
    }
  }
  if (
    !contentType ||
    isImageContentType(contentType) ||
    (inline && contentType === 'application/pdf')
  ) {
    return toOpenAIResponsesContent(part, visualDetailLevel);
  }
  return note;
}

/**
 * Converts the tool responses of a tool message into `function_call_output`
 * items. Outputs carry only text, so media from the tools is sent in a user
 * item right after them.
 */
function toToolOutputItems(
  parts: Part[],
  visualDetailLevel: VisualDetailLevel
): ResponseInputItem[] {
  const items: ResponseInputItem[] = [];
  const media: ResponseInputContent[] = [];
  for (const part of parts) {
    if (part.toolResponse === undefined) continue;
    const { name, ref, output, content = [] } = part.toolResponse;
    const text: string[] =
      output === undefined
        ? []
        : [typeof output === 'string' ? output : JSON.stringify(output)];
    const toolMedia: ResponseInputContent[] = [];
    for (const p of content) {
      const converted = toToolResultContent(p, visualDetailLevel);
      if (typeof converted === 'string') text.push(converted);
      else toolMedia.push(converted);
    }
    if (toolMedia.length) {
      media.push(
        { type: 'input_text', text: `Media returned by tool "${name}":` },
        ...toolMedia
      );
      text.push(
        `[${toolMedia.length} media part(s) follow in the next message]`
      );
    }
    items.push({
      type: 'function_call_output',
      call_id: ref ?? '',
      output: text.join('\n\n'),
    });
  }
  if (media.length) items.push({ role: 'user', content: media });
  return items;
}

/**
 * Converts Genkit messages into Responses API `input` items.
 *
 * System messages before the first other message become `instructions`.
 * Later ones stay in place as `developer` items: moving them to the front
 * would change what they apply to.
 * @returns The `input` items and the joined `instructions`, if any.
 */
export function toOpenAIResponsesInput(
  messages: MessageData[],
  visualDetailLevel: VisualDetailLevel = 'auto'
): { input: ResponseInputItem[]; instructions?: string } {
  const input: ResponseInputItem[] = [];
  const instructions: string[] = [];
  for (const message of messages) {
    switch (message.role) {
      case 'system': {
        const nonText = message.content.find((p) => p.text === undefined);
        if (nonText) {
          throw new GenkitError({
            status: 'INVALID_ARGUMENT',
            message: `System messages may only contain text parts on the OpenAI Responses API transport; got ${JSON.stringify(nonText)}.`,
          });
        }
        const text = message.content.map((p) => p.text).join('');
        if (!text) break;
        if (input.length === 0) {
          instructions.push(text);
        } else {
          input.push({ role: 'developer', content: text });
        }
        break;
      }
      case 'user':
        input.push({
          role: 'user',
          content: message.content.map((part) =>
            toOpenAIResponsesContent(part, visualDetailLevel)
          ),
        });
        break;
      case 'model':
        input.push(...toModelTurnItems(message.content));
        break;
      case 'tool':
        input.push(...toToolOutputItems(message.content, visualDetailLevel));
        break;
    }
  }
  return {
    input,
    instructions: instructions.length ? instructions.join('\n\n') : undefined,
  };
}

/** Drops keys whose value is `undefined`. */
function stripUndefined<T extends object>(value: T): T {
  return Object.fromEntries(
    Object.entries(value).filter(([, v]) => v !== undefined)
  ) as T;
}

/**
 * Converts a Genkit request into an OpenAI Responses API request body.
 * Declared config fields win over raw passthrough keys of the same meaning.
 * @param modelName The model id sent when `config.version` is unset.
 * @param request The Genkit request.
 * @param pluginOptions Options of the plugin that owns the model.
 */
export function toOpenAIResponsesRequestBody(
  modelName: string,
  request: GenerateRequest,
  pluginOptions?: InternalModelOptions
): ResponsesRequestBody {
  const {
    temperature,
    maxOutputTokens,
    topP,
    topK,
    stopSequences,
    frequencyPenalty,
    presencePenalty,
    logProbs,
    topLogProbs,
    visualDetailLevel,
    version,
    store,
    strict,
    instructions: configInstructions,
    tools: configTools,
    transport: _transport,
    stream,
    background,
    apiKey: _apiKey,
    timeout: _timeout,
    ...passthrough
  } = request.config ?? {};

  const dropped = Object.entries({
    topK,
    stopSequences,
    frequencyPenalty,
    presencePenalty,
    logProbs: topLogProbs == null ? logProbs : undefined,
  })
    .filter(
      ([, v]) =>
        v != null &&
        v !== false &&
        v !== 0 &&
        !(Array.isArray(v) && v.length === 0)
    )
    .map(([key]) => key);
  if (dropped.length) {
    logger.warn(
      `Not sending ${dropped.join(', ')} to the OpenAI Responses API: it has no such setting.`
    );
  }

  // Either key would change the shape of the response this runner reads.
  if (stream !== undefined) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `'stream' is not a config option; use Genkit's streaming API (generateStream) instead.`,
    });
  }
  if (background !== undefined) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: 'Background responses are not supported.',
    });
  }
  if (configTools !== undefined) {
    throw new GenkitError({
      status: 'UNIMPLEMENTED',
      message:
        'Built-in tools (config.tools) are not yet supported on the OpenAI Responses API transport.',
    });
  }
  const format = request.output?.format;
  if (strict === true && (format !== 'json' || !request.output?.schema)) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message:
        'OpenAI strict output requires output.format="json" and an output schema.',
    });
  }

  const { input, instructions } = toOpenAIResponsesInput(
    request.messages,
    visualDetailLevel
  );
  const mergedInstructions =
    [instructions, configInstructions as string | undefined]
      .filter(Boolean)
      .join('\n\n') || undefined;

  const body: ResponsesRequestBody = {
    ...passthrough,
    model: version ?? modelName,
    input,
    instructions: mergedInstructions,
    max_output_tokens: maxOutputTokens ?? passthrough.max_output_tokens,
    temperature,
    top_p: topP ?? passthrough.top_p,
    top_logprobs: topLogProbs ?? passthrough.top_logprobs,
    store: store ?? false,
  };
  if (body.top_logprobs != null) {
    const callerInclude = Array.isArray(body.include) ? body.include : [];
    body.include = [...new Set([LOGPROBS_INCLUDE, ...callerInclude])];
  }

  const tools = (request.tools ?? []).map(toOpenAIResponsesTool);
  if (tools.length) body.tools = tools;
  const toolChoice = effectiveToolChoice(request, tools.length > 0);
  if (request.toolChoice !== undefined) body.tool_choice = toolChoice;

  if (format === 'json') {
    const schema = request.output?.schema;
    let wireSchema = schema;
    if (schema && needsRootWrapper(request, pluginOptions)) {
      wireSchema = wrapSchemaRoot(schema);
    }
    body.text = {
      ...body.text,
      format: wireSchema
        ? {
            type: 'json_schema',
            name: 'output',
            // The Responses API is strict unless told otherwise; Chat
            // Completions is not, and Genkit schemas are not written for it.
            strict: strict ?? false,
            schema:
              strict === true ? closeObjectSchemas(wireSchema) : wireSchema,
          }
        : { type: 'json_object' },
    };
  } else if (format === 'text') {
    body.text = { ...body.text, format: { type: 'text' } };
  }

  return stripUndefined(body);
}

/** Maps the terminal state of a Response onto a Genkit finish reason. */
function toFinishInfo(response: OpenAIResponse): {
  finishReason: GenerateResponseData['finishReason'];
  finishMessage?: string;
} {
  const reason = response.incomplete_details?.reason;
  if (reason === 'max_output_tokens') return { finishReason: 'length' };
  if (reason === 'content_filter') return { finishReason: 'blocked' };
  switch (response.status) {
    case undefined:
    case 'completed':
      return { finishReason: 'stop' };
    case 'incomplete':
      return {
        finishReason: 'other',
        finishMessage: `Response incomplete: ${reason ?? 'no reason given'}.`,
      };
    case 'cancelled':
      return { finishReason: 'aborted', finishMessage: 'Response cancelled.' };
    default:
      return { finishReason: 'unknown' };
  }
}

/** Maps the error code of a failed Response onto a Genkit status. */
function failureStatus(code: string | undefined): StatusName {
  switch (code) {
    case 'rate_limit_exceeded':
    case 'insufficient_quota':
      return 'RESOURCE_EXHAUSTED';
    case 'context_length_exceeded':
    case 'invalid_prompt':
      return 'INVALID_ARGUMENT';
    case 'server_error':
      return 'INTERNAL';
    case 'vector_store_timeout':
      return 'DEADLINE_EXCEEDED';
  }
  return code?.includes('image') ? 'INVALID_ARGUMENT' : 'UNKNOWN';
}

/**
 * Parses json-mode output text into a data part. Text truncated by the token
 * cap may hold partial JSON; the finish reason reports the truncation.
 */
function toJsonData(text: string, unwrapRoot: boolean): Part {
  const unwrap = (parsed: unknown) =>
    unwrapRoot ? unwrapValue(parsed) : parsed;
  try {
    return { data: unwrap(JSON.parse(text)) };
  } catch {
    try {
      return { data: unwrap(parsePartialJson(text)) };
    } catch {
      return { text };
    }
  }
}

/** The parsed `arguments` of a function call, or undefined if not JSON. */
function parseFunctionCallArguments(args: string): unknown {
  if (!args) return {};
  try {
    return JSON.parse(args);
  } catch {
    return undefined;
  }
}

/**
 * Converts an OpenAI Response into Genkit response data. A function call that
 * did not complete or whose arguments are not JSON becomes a `custom` part
 * that keeps the item at `metadata.openai.item`.
 * @param response The Response to convert.
 * @param options.jsonMode Whether the output text is JSON.
 * @param options.unwrapRoot Whether to unwrap a schema root wrapped for the
 * host.
 * @throws GenkitError if the response failed or holds an output item this
 * transport cannot represent.
 */
export function fromOpenAIResponse(
  response: OpenAIResponse,
  options: { jsonMode?: boolean; unwrapRoot?: boolean } = {}
): GenerateResponseData {
  const { jsonMode = false, unwrapRoot = false } = options;
  if (response.status === 'failed') {
    throw new GenkitError({
      status: failureStatus(response.error?.code),
      message: response.error
        ? `OpenAI Responses API request failed (${response.error.code}): ${response.error.message}`
        : 'OpenAI Responses API request failed without an error payload.',
    });
  }

  const content: Part[] = [];
  let refusal: string | undefined;
  // Text beside a function call is a preamble, not JSON output.
  const hasToolRequests = (response.output ?? []).some(
    (item) => item.type === 'function_call'
  );
  const incomplete =
    response.status !== undefined && response.status !== 'completed';
  for (const item of response.output ?? []) {
    if (item.type === 'reasoning') {
      for (const summary of item.summary ?? []) {
        if (summary.text) content.push({ reasoning: summary.text });
      }
    } else if (item.type === 'message') {
      for (const entry of item.content ?? []) {
        if (entry.type === 'output_text') {
          content.push(
            jsonMode && !hasToolRequests
              ? toJsonData(entry.text, unwrapRoot)
              : { text: entry.text }
          );
        } else if (entry.type === 'refusal') {
          refusal = [refusal, entry.refusal].filter(Boolean).join('\n');
        }
      }
    } else if (item.type === 'function_call') {
      const input =
        !incomplete &&
        (item.status === undefined || item.status === 'completed')
          ? parseFunctionCallArguments(item.arguments)
          : undefined;
      // Genkit runs every tool request, so a cut-off call must not become one.
      content.push(
        input === undefined
          ? {
              custom: { openai: { type: 'function_call' } },
              metadata: { openai: { item } },
            }
          : { toolRequest: { name: item.name, ref: item.call_id, input } }
      );
    } else {
      throw new GenkitError({
        status: 'UNIMPLEMENTED',
        message: `The OpenAI Responses API transport does not yet support '${item.type}' output items.`,
      });
    }
  }

  const finish =
    refusal !== undefined
      ? { finishReason: 'blocked' as const, finishMessage: refusal }
      : toFinishInfo(response);

  return {
    ...finish,
    message: { role: 'model', content },
    usage: {
      inputTokens: response.usage?.input_tokens,
      outputTokens: response.usage?.output_tokens,
      totalTokens: response.usage?.total_tokens,
      thoughtsTokens: response.usage?.output_tokens_details?.reasoning_tokens,
      cachedContentTokens: response.usage?.input_tokens_details?.cached_tokens,
    },
    raw: response,
  };
}

/**
 * Creates the runner that serves a model over the OpenAI Responses API.
 * @param name The model id.
 * @param defaultClient The OpenAI client of the plugin.
 * @param pluginOptions Options of the plugin that owns the model.
 * @param modelOptions `streaming: false` for models that reject streaming:
 * a streaming caller then gets the whole reply as one chunk.
 */
export function openAIResponsesModelRunner(
  name: string,
  defaultClient: OpenAI,
  pluginOptions?: Omit<PluginOptions, 'apiKey'> & InternalModelOptions,
  modelOptions?: { streaming?: boolean }
) {
  return async (
    request: GenerateRequest,
    options?: {
      streamingRequested?: boolean;
      sendChunk?: StreamingCallback<GenerateResponseChunkData>;
      abortSignal?: AbortSignal;
    }
  ): Promise<GenerateResponseData> => {
    const timeout = request.config?.timeout;
    const client = maybeCreateRequestScopedOpenAIClient(
      pluginOptions,
      request,
      defaultClient
    );
    const body = toOpenAIResponsesRequestBody(name, request, pluginOptions);
    const unwrapRoot = needsRootWrapper(request, pluginOptions);
    const requestOptions = {
      signal: options?.abortSignal,
      ...(typeof timeout === 'number' ? { timeout } : {}),
    };
    const sendChunk = options?.streamingRequested
      ? options.sendChunk
      : undefined;
    const streaming = modelOptions?.streaming !== false;
    const convert = (response: OpenAIResponse) =>
      fromOpenAIResponse(response, {
        jsonMode: request.output?.format === 'json',
        unwrapRoot,
      });
    try {
      if (sendChunk && streaming) {
        return await streamOpenAIResponse({
          client,
          body,
          requestOptions,
          unwrapRoot,
          sendChunk,
          convert,
        });
      }
      const converted = convert(
        await client.responses.create(body, requestOptions)
      );
      if (sendChunk) {
        sendChunk({ content: converted.message?.content ?? [] });
      }
      return converted;
    } catch (e) {
      if (e instanceof APIError) {
        throw toGenkitError(e);
      }
      throw e;
    }
  };
}
