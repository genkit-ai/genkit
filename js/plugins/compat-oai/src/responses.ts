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

import type {
  GenerateRequest,
  GenerateResponseChunkData,
  GenerateResponseData,
  MessageData,
  ModelReference,
  Part,
  StreamingCallback,
} from 'genkit';
import {
  GenerationCommonConfigSchema,
  GenkitError,
  Message,
  modelRef,
  z,
} from 'genkit';
import { parsePartialJson } from 'genkit/extract';
import type { ModelAction, ModelInfo } from 'genkit/model';
import { model } from 'genkit/plugin';
import OpenAI, { APIError } from 'openai';
import type {
  Response as OpenAIResponse,
  ResponseCreateParamsNonStreaming,
  ResponseInput,
  ResponseInputContent,
} from 'openai/resources/responses/responses.mjs';
import { PluginOptions } from './index.js';
import {
  needsRootWrapper,
  toGenkitError,
  type InternalModelOptions,
} from './model.js';
import { unwrapValue, wrapSchemaRoot } from './schema-root.js';
import {
  extractDataFromBase64Url,
  generateFilenameFromContentType,
  isImageContentType,
  maybeCreateRequestScopedOpenAIClient,
  toModelName,
} from './utils.js';

type VisualDetailLevel = 'auto' | 'low' | 'high';

/**
 * Generation config shared by models served over the OpenAI Responses API.
 *
 * `topK` and `stopSequences` are omitted because the Responses API has no
 * equivalent for either, so advertising them would offer fields that are
 * silently dropped. The schema is otherwise narrower than the Responses request
 * surface; anything not declared here still reaches the wire through the
 * passthrough in {@link toOpenAIResponsesRequestBody}.
 */
export const ResponsesCommonConfigSchema = GenerationCommonConfigSchema.omit({
  topK: true,
  stopSequences: true,
}).extend({
  temperature: z.number().min(0).max(2).optional(),
});

/**
 * Converts a Genkit Part into a Responses API input content item.
 * @param part The Genkit Part to convert.
 * @param visualDetailLevel The visual detail level to use for image parts.
 * @returns The corresponding Responses API input content item.
 * @throws GenkitError if the part cannot be represented as Responses API input.
 */
export function toOpenAIResponsesContent(
  part: Part,
  visualDetailLevel: VisualDetailLevel = 'auto'
): ResponseInputContent {
  if (part.text !== undefined) {
    return { type: 'input_text', text: part.text };
  }
  if (part.media) {
    let contentType = part.media.contentType;
    if (!contentType && part.media.url.startsWith('data:')) {
      contentType = extractDataFromBase64Url(part.media.url)?.contentType;
    }

    // Media without a content type is treated as an image, preserving the
    // behaviour of the Chat Completions converter for signed/remote URLs.
    if (!contentType || isImageContentType(contentType)) {
      return {
        type: 'input_image',
        detail: visualDetailLevel,
        image_url: part.media.url,
      };
    }

    if (part.media.url.startsWith('data:')) {
      const extracted = extractDataFromBase64Url(part.media.url);
      if (!extracted) {
        throw new GenkitError({
          status: 'INVALID_ARGUMENT',
          message: `Invalid data URL format for media: ${part.media.url.substring(0, 50)}...`,
        });
      }
      return {
        type: 'input_file',
        filename: generateFilenameFromContentType(extracted.contentType),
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
 * Serializes a prior model turn into the text of an assistant input message.
 *
 * Structured output comes back as a `data` part carrying no text, so replaying
 * only the turn's text would send an empty assistant message and lose the
 * model's own previous answer.
 * @param parts The content of the model message.
 * @returns The assistant message text, empty when the turn carries nothing
 * this transport can replay.
 * @throws GenkitError if a part cannot be represented in assistant history.
 */
function fromModelTurn(parts: Part[]): string {
  const chunks: string[] = [];
  for (const part of parts) {
    if (part.text !== undefined) {
      chunks.push(part.text);
    } else if (part.data !== undefined) {
      chunks.push(JSON.stringify(part.data));
    } else if (part.reasoning !== undefined) {
      // Reasoning is replayed through the encrypted round-trip, which this
      // slice does not implement; the plain summary adds nothing on its own.
      continue;
    } else if (part.media !== undefined) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Media in a model turn cannot be replayed on the OpenAI Responses API transport (assistant messages carry text only). Remove the generated media from the history before sending it.`,
      });
    } else {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Unsupported genkit part fields encountered for current message role: ${JSON.stringify(part)}.`,
      });
    }
  }
  // Newline-joined so adjacent parts (e.g. text then structured data) do not
  // fuse into one unreadable token run.
  return chunks.join('\n');
}

/**
 * Converts Genkit messages into Responses API `input` items.
 *
 * System messages before the first conversational message are hoisted into
 * `instructions`, which is where the Responses API takes them. Later system
 * messages stay in position as `developer` input items. Non-text parts of a
 * system message are rejected. The remaining messages keep their order.
 * @param messages The Genkit messages to convert.
 * @param visualDetailLevel The visual detail level to use for image parts.
 * @returns The `input` items and, when any system message was present, the
 * joined `instructions` string.
 */
export function toOpenAIResponsesInput(
  messages: MessageData[],
  visualDetailLevel: VisualDetailLevel = 'auto'
): { input: ResponseInput; instructions?: string } {
  const input: ResponseInput = [];
  const instructions: string[] = [];
  for (const message of messages) {
    const msg = new Message(message);
    switch (message.role) {
      case 'system': {
        const nonText = msg.content.find((p) => p.text === undefined);
        if (nonText) {
          throw new GenkitError({
            status: 'INVALID_ARGUMENT',
            message: `System messages may only contain text parts on the OpenAI Responses API transport; got ${JSON.stringify(nonText)}.`,
          });
        }
        if (!msg.text) break;
        if (input.length === 0) {
          instructions.push(msg.text);
        } else {
          // Hoisting a mid-conversation system message into `instructions`
          // would move it to the front and change its meaning, so it stays in
          // place as a `developer` input item (the SDK's input type allows it).
          input.push({ role: 'developer', content: msg.text });
        }
        break;
      }
      case 'user':
        input.push({
          role: 'user',
          content: msg.content.map((part) =>
            toOpenAIResponsesContent(part, visualDetailLevel)
          ),
        });
        break;
      case 'model': {
        // An assistant message with no content carries nothing and OpenAI
        // rejects it, so a turn that reduces to nothing is left out entirely.
        const content = fromModelTurn(msg.content);
        if (content) input.push({ role: 'assistant', content });
        break;
      }
      default:
        throw new GenkitError({
          status: 'UNIMPLEMENTED',
          message: `role ${message.role} is not supported by the OpenAI Responses API transport.`,
        });
    }
  }
  return {
    input,
    instructions: instructions.length ? instructions.join('\n\n') : undefined,
  };
}

/** Drops keys whose value is `undefined` so they never show up in traces. */
function stripUndefined<T extends object>(value: T): T {
  return Object.fromEntries(
    Object.entries(value).filter(([, v]) => v !== undefined)
  ) as T;
}

/**
 * Converts a Genkit request into an OpenAI Responses API request body.
 * @param modelName The name of the model to use.
 * @param request The Genkit GenerateRequest to convert.
 * @param pluginOptions Options of the plugin that owns the model.
 * @returns The Responses API request body.
 */
export function toOpenAIResponsesRequestBody(
  modelName: string,
  request: GenerateRequest,
  pluginOptions?: InternalModelOptions
): ResponseCreateParamsNonStreaming {
  // Genkit only warns when a model declares `supports.tools: false`, so without
  // this the tools would be dropped and the model would answer as if none had
  // been offered.
  if (request.tools?.length) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Tool calling is not yet supported on the OpenAI Responses API transport (model ${modelName}).`,
    });
  }

  const { input, instructions } = toOpenAIResponsesInput(
    request.messages,
    request.config?.visualDetailLevel
  );
  const {
    temperature,
    maxOutputTokens: max_output_tokens,
    topP: top_p,
    topK, // the Responses API has no equivalent
    stopSequences, // the Responses API has no equivalent
    visualDetailLevel, // consumed while building the input items above
    version: modelVersion,
    store,
    instructions: instructionsFromConfig,
    // Selects the OpenAI transport; it is a plugin concept, not a wire field.
    transport,
    stream,
    background,
    apiKey,
    timeout: _timeout, // a request option for the SDK call, not a body field
    ...restOfConfig
  } = request.config ?? {};

  // Policy shared with the Chat Completions builder in model.ts: a model
  // accepts its own transport and 'auto'; the other transport is an error.
  if (
    transport !== undefined &&
    transport !== 'responses' &&
    transport !== 'auto'
  ) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Unsupported transport '${transport}' for ${modelName}; this model is served over the Responses API ('responses' or 'auto').`,
    });
  }

  // Either key through the passthrough would change the response envelope out
  // from under this runner: a Stream or a queued response read as a completed
  // one comes back as an empty message with a clean finish.
  if (stream !== undefined) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `'stream' is not a config option; use Genkit's streaming API (generateStream) instead.`,
    });
  }
  if (background !== undefined) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Background responses are not supported.`,
    });
  }

  // Joined rather than passed through: a passthrough `instructions` landing
  // after the spread would silently discard every hoisted system message.
  const mergedInstructions =
    [instructions, instructionsFromConfig as string | undefined]
      .filter(Boolean)
      .join('\n\n') || undefined;

  const body: ResponseCreateParamsNonStreaming = {
    model: modelVersion ?? modelName,
    input,
    instructions: mergedInstructions,
    max_output_tokens,
    temperature,
    top_p,
    // The Responses API retains requests and responses server-side by default;
    // pinning it off matches the Chat Completions retention posture. A
    // `previous_response_id` passthrough still works against an earlier stored
    // response, but this response is then not itself chainable: pass
    // `store: true` to keep a chain going.
    store: store ?? false,
    ...restOfConfig,
  };

  // Composed onto any raw `text` object from the passthrough (e.g. verbosity)
  // rather than replacing it wholesale.
  const format = request.output?.format;
  if (format === 'json') {
    body.text = {
      ...body.text,
      format: request.output?.schema
        ? {
            type: 'json_schema',
            name: 'output',
            // Unlike Chat Completions, the Responses API validates the schema
            // under strict mode unless told otherwise, and genkit schemas are
            // not authored for it (`additionalProperties: false` everywhere).
            strict: false,
            schema: needsRootWrapper(request, pluginOptions)
              ? wrapSchemaRoot(request.output.schema)
              : request.output.schema,
          }
        : { type: 'json_object' },
    };
  } else if (format === 'text') {
    body.text = { ...body.text, format: { type: 'text' } };
  }

  return stripUndefined(body);
}

/**
 * Maps the terminal state of a Response onto a Genkit finish reason, keeping
 * whatever the API said about it as the finish message.
 */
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
      return { finishReason: 'other', finishMessage: 'Response cancelled.' };
    default:
      // 'failed' is unreachable: fromOpenAIResponse throws before mapping it.
      return { finishReason: 'unknown' };
  }
}

/**
 * Output items asking the caller to run a tool. Genkit has no way to answer one
 * on this transport yet, and dropping it would leave the caller with an empty
 * response instead of an error.
 */
const TOOL_CALL_ITEM_TYPES = new Set(['function_call', 'custom_tool_call']);

/**
 * Records of tools OpenAI ran itself whose caller-visible result arrives in the
 * message item alongside them, so they are safe to skip. Every other item type
 * either asks the caller to act (`local_shell_call`, `computer_call`,
 * `mcp_approval_request`, ...) or carries output of its own
 * (`image_generation_call`), and skipping it would lose that silently.
 */
const SKIPPABLE_ITEM_TYPES = new Set([
  'web_search_call',
  'file_search_call',
  'code_interpreter_call',
  'mcp_call',
  'mcp_list_tools',
]);

/**
 * Best-effort conversion of json-mode output text into a data part. A response
 * truncated by `max_output_tokens` or a content filter can end with partial
 * JSON, which must surface through the finish reason rather than as a
 * SyntaxError.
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

/**
 * Converts an OpenAI Response into Genkit response data.
 * @param response The Response to convert.
 * @param jsonMode Whether the response text is expected to be JSON.
 * @param unwrapRoot Whether to unwrap a schema root wrapped for the host.
 * @returns The converted Genkit GenerateResponseData object.
 * @throws GenkitError if the response failed or has an output item that
 * cannot be skipped or converted.
 */
export function fromOpenAIResponse(
  response: OpenAIResponse,
  jsonMode = false,
  unwrapRoot = false
): GenerateResponseData {
  // Returning a failed response as an empty completion would hide the failure
  // entirely: the message object is present, so genkit's validation passes.
  if (response.status === 'failed') {
    throw new GenkitError({
      status: 'INTERNAL',
      message: response.error
        ? `OpenAI Responses API request failed (${response.error.code}): ${response.error.message}`
        : 'OpenAI Responses API request failed without an error payload.',
    });
  }

  const content: Part[] = [];
  let refused = false;
  for (const item of response.output ?? []) {
    if (item.type === 'reasoning') {
      for (const summary of item.summary ?? []) {
        if (summary.text) content.push({ reasoning: summary.text });
      }
    } else if (item.type === 'message') {
      for (const contentItem of item.content ?? []) {
        if (contentItem.type === 'output_text') {
          content.push(
            jsonMode
              ? toJsonData(contentItem.text, unwrapRoot)
              : { text: contentItem.text }
          );
        } else if (contentItem.type === 'refusal') {
          refused = true;
          content.push({ text: contentItem.refusal });
        }
      }
    } else if (TOOL_CALL_ITEM_TYPES.has(item.type)) {
      throw new GenkitError({
        status: 'UNIMPLEMENTED',
        message: `Tool calling is not yet supported on the OpenAI Responses API transport; the model returned a '${item.type}' item.`,
      });
    } else if (!SKIPPABLE_ITEM_TYPES.has(item.type)) {
      throw new GenkitError({
        status: 'UNIMPLEMENTED',
        message: `The OpenAI Responses API transport does not support '${item.type}' output items.`,
      });
    }
  }

  const finish = refused
    ? { finishReason: 'blocked' as const }
    : toFinishInfo(response);

  return {
    ...finish,
    message: {
      role: 'model',
      content,
    },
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
 * Creates the runner used by Genkit to interact with a model over the OpenAI
 * Responses API.
 * @param name The name of the model.
 * @param defaultClient The OpenAI client instance.
 * @param pluginOptions Options of the plugin that owns the model.
 * @returns The runner that Genkit will call when the model is invoked.
 */
export function openAIResponsesModelRunner(
  name: string,
  defaultClient: OpenAI,
  pluginOptions?: Omit<PluginOptions, 'apiKey'> & InternalModelOptions
) {
  return async (
    request: GenerateRequest,
    options?: {
      streamingRequested?: boolean;
      sendChunk?: StreamingCallback<GenerateResponseChunkData>;
      abortSignal?: AbortSignal;
    }
  ): Promise<GenerateResponseData> => {
    const timeout = (request.config as { timeout?: unknown } | undefined)
      ?.timeout;
    const client = maybeCreateRequestScopedOpenAIClient(
      pluginOptions,
      request,
      defaultClient
    );
    try {
      const response = await client.responses.create(
        toOpenAIResponsesRequestBody(name, request, pluginOptions),
        // The SDK's default timeout is 10 minutes and this runner is
        // synchronous, so long `pro` runs can need a larger `timeout`.
        {
          signal: options?.abortSignal,
          ...(typeof timeout === 'number' ? { timeout } : {}),
        }
      );
      const converted = fromOpenAIResponse(
        response,
        request.output?.format === 'json',
        needsRootWrapper(request, pluginOptions)
      );
      // INTERIM (slice 2 replaces this): the Responses event protocol is not
      // mapped yet, so a streaming caller gets the completed response
      // delivered as a single chunk rather than nothing at all.
      if (options?.streamingRequested && options.sendChunk) {
        options.sendChunk({
          index: 0,
          content: converted.message?.content ?? [],
        });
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

/**
 * Method to define a new Genkit Model that is served over the OpenAI Responses
 * API.
 *
 * @param params An object containing parameters for defining the model.
 * @param params.name The name of the model.
 * @param params.client The OpenAI client instance.
 * @param params.modelRef Optional reference to the model's configuration and
 * custom options.
 * @param params.pluginOptions Options of the plugin that owns the model.
 * @returns the created {@link ModelAction}
 */
export function defineCompatOpenAIResponsesModel<
  CustomOptions extends z.ZodTypeAny = z.ZodTypeAny,
>(params: {
  name: string;
  client: OpenAI;
  modelRef?: ModelReference<CustomOptions>;
  pluginOptions?: PluginOptions;
}): ModelAction {
  const { name, client, pluginOptions, modelRef } = params;
  const modelName = toModelName(name, pluginOptions?.name);
  const actionName =
    modelRef?.name ?? `${pluginOptions?.name ?? 'compat-oai'}/${modelName}`;

  return model(
    {
      name: actionName,
      ...modelRef?.info,
      configSchema: modelRef?.configSchema,
    },
    openAIResponsesModelRunner(modelName, client, pluginOptions)
  );
}

const GENERIC_RESPONSES_MODEL_INFO: ModelInfo = {
  supports: {
    multiturn: true,
    media: true,
    tools: false,
    systemRole: true,
    output: ['text', 'json'],
    // Without this genkit wraps the model in simulateConstrainedGeneration,
    // which strips output.schema and appends it to the prompt instead of
    // letting the request carry `text.format`.
    constrained: 'all',
  },
};

/** ModelRef helper for models served over the OpenAI Responses API. */
export function compatOaiResponsesModelRef<
  CustomOptions extends z.ZodTypeAny = z.ZodTypeAny,
>(params: {
  name: string;
  info?: ModelInfo;
  configSchema?: CustomOptions;
  config?: any;
  namespace?: string;
}): ModelReference<CustomOptions> {
  const {
    name,
    info = GENERIC_RESPONSES_MODEL_INFO,
    configSchema,
    config = undefined,
    namespace,
  } = params;
  return modelRef({
    name,
    configSchema:
      configSchema ?? (ResponsesCommonConfigSchema as unknown as CustomOptions),
    info,
    config,
    namespace,
  });
}
