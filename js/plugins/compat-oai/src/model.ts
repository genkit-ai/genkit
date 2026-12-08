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

import type {
  GenerateRequest,
  GenerateResponseChunkData,
  GenerateResponseData,
  GenkitSchema,
  MessageData,
  ModelReference,
  Part,
  Role,
  StreamingCallback,
  ToolRequestPart,
} from 'genkit';
import {
  GenkitError,
  Message,
  StatusName,
  modelRef,
  z,
  type ErrorResponseMetadata,
} from 'genkit';
import { parsePartialJson } from 'genkit/extract';
import { logger } from 'genkit/logging';
import type { ModelAction, ModelInfo, ToolDefinition } from 'genkit/model';
import { model } from 'genkit/plugin';
import OpenAI, { APIError } from 'openai';
import type {
  ChatCompletion,
  ChatCompletionAssistantMessageParam,
  ChatCompletionChunk,
  ChatCompletionContentPart,
  ChatCompletionCreateParams,
  ChatCompletionCreateParamsNonStreaming,
  ChatCompletionMessageParam,
  ChatCompletionMessageToolCall,
  ChatCompletionRole,
  ChatCompletionStreamOptions,
  ChatCompletionTool,
} from 'openai/resources/index.mjs';
import { PluginOptions } from './index.js';
import {
  WrapperStreamUnwrapper,
  hasObjectRoot,
  unwrapValue,
  wrapSchemaRoot,
} from './schema-root.js';
import { closeObjectSchemas } from './strict-schema.js';
import { effectiveToolChoice } from './tool-choice.js';
import { maybeCreateRequestScopedOpenAIClient, toModelName } from './utils.js';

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

const VisualDetailLevelSchema = z.enum(['auto', 'low', 'high']).optional();

type VisualDetailLevel = z.infer<typeof VisualDetailLevelSchema>;

/**
 * Edits the chat request body before it is sent.
 * A builder that sets `max_tokens` or `max_completion_tokens` owns the cap.
 */
export type ModelRequestBuilder = (
  req: GenerateRequest,
  params: ChatCompletionCreateParams
) => void;

// Unknown keys are forwarded to the Chat Completions request body.
export const ChatCompletionCommonConfigSchema = z.looseObject({
  version: z
    .string()
    .describe('A specific model version to call instead of the selected model.')
    .optional(),
  temperature: z.number().min(0).max(2).optional(),
  maxOutputTokens: z
    .number()
    .describe(
      'Maximum number of tokens to generate. openAICompatible sends it only ' +
        'when tokenCapField is set.'
    )
    .optional(),
  topP: z
    .number()
    .describe(
      'Decides how many possible words to consider. A higher value means ' +
        'that the model looks at more possible words, even the less likely ' +
        'ones, which makes the generated text more diverse.'
    )
    .optional(),
  stopSequences: z
    .array(z.string())
    .max(5)
    .describe(
      'Set of character sequences (up to 5) that will stop output generation.'
    )
    .optional(),
  apiKey: z
    .string()
    .describe(
      'API Key to use for the model call, overrides API key provided in plugin config.'
    )
    .optional(),
  frequencyPenalty: z.number().min(-2).max(2).optional(),
  logProbs: z.boolean().optional(),
  presencePenalty: z.number().min(-2).max(2).optional(),
  topLogProbs: z.number().int().min(0).max(20).optional(),
});

export function toOpenAIRole(role: Role): ChatCompletionRole {
  switch (role) {
    case 'user':
      return 'user';
    case 'model':
      return 'assistant';
    case 'system':
      return 'system';
    case 'tool':
      return 'tool';
    default:
      throw new Error(`role ${role} doesn't map to an OpenAI role.`);
  }
}

/**
 * Converts a Genkit ToolDefinition to an OpenAI ChatCompletionTool object.
 * @param tool The Genkit ToolDefinition to convert.
 * @returns The converted OpenAI ChatCompletionTool object.
 */
export function toOpenAITool(tool: ToolDefinition): ChatCompletionTool {
  return {
    type: 'function',
    function: {
      name: tool.name,
      // Sent as written; one that is empty or only whitespace says nothing.
      ...(tool.description?.trim() ? { description: tool.description } : {}),
      parameters: tool.inputSchema !== null ? tool.inputSchema : undefined,
    },
  };
}

/**
 * Checks if a content type is an image type.
 * @param contentType The content type to check.
 * @returns True if the content type is an image type.
 */
function isImageContentType(contentType?: string): boolean {
  if (!contentType) return false;
  return contentType.startsWith('image/');
}

/**
 * Extracts the base64 data and content type from a data URL.
 * @param url The data URL to parse.
 * @returns The base64 data and content type, or null if invalid.
 */
function extractDataFromBase64Url(url: string): {
  data: string;
  contentType: string;
} | null {
  const match = url.match(/^data:([^;]+);base64,(.+)$/);
  return (
    match && {
      contentType: match[1],
      data: match[2],
    }
  );
}

/**
 * Map of content types to file extensions.
 */
const FILE_EXTENSIONS: Record<string, string> = {
  'application/pdf': 'pdf',
  'application/msword': 'doc',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
    'docx',
  'text/plain': 'txt',
  'text/csv': 'csv',
};

/**
 * Generates a filename from a content type.
 * @param contentType The content type.
 * @returns A filename with appropriate extension.
 */
function generateFilenameFromContentType(contentType: string): string {
  const ext = FILE_EXTENSIONS[contentType] || '';
  return ext ? `file.${ext}` : 'file';
}

/**
 * Converts a Genkit Part to the corresponding OpenAI ChatCompletionContentPart.
 * @param part The Genkit Part to convert.
 * @param visualDetailLevel The visual detail level to use for media parts.
 * @returns The corresponding OpenAI ChatCompletionContentPart.
 * @throws Error if the part contains unsupported fields for the current message role.
 */
export function toOpenAITextAndMedia(
  part: Part,
  visualDetailLevel: VisualDetailLevel
): ChatCompletionContentPart {
  if (part.text) {
    return {
      type: 'text',
      text: part.text,
    };
  } else if (part.media) {
    // Determine the content type from the media part or data URL
    let contentType = part.media.contentType;
    if (!contentType && part.media.url.startsWith('data:')) {
      const extracted = extractDataFromBase64Url(part.media.url);
      if (extracted) {
        contentType = extracted.contentType;
      }
    }

    // Check if this is an image type
    // If no contentType is provided, preserve legacy behavior by treating the media
    // as an image URL (e.g. signed URLs or remote images without metadata)
    if (!contentType || isImageContentType(contentType)) {
      return {
        type: 'image_url',
        image_url: {
          url: part.media.url,
          detail: visualDetailLevel,
        },
      };
    }

    // For non-image types (like PDF), use the file type
    // OpenAI expects the full data URL (with data: prefix) in file_data
    if (part.media.url.startsWith('data:')) {
      const extracted = extractDataFromBase64Url(part.media.url);
      if (!extracted) {
        throw Error(
          `Invalid data URL format for media: ${part.media.url.substring(0, 50)}...`
        );
      }
      return {
        type: 'file',
        file: {
          filename: generateFilenameFromContentType(extracted.contentType),
          file_data: part.media.url, // Full data URL with prefix
        },
      } as ChatCompletionContentPart;
    }

    // If it's a remote URL with non-image content type, this is not supported
    // for chat completions according to OpenAI docs
    throw Error(
      `File URLs are not supported for chat completions. Only base64-encoded files and image URLs are supported. Content type: ${contentType}`
    );
  }
  throw Error(
    `Unsupported genkit part fields encountered for current message role: ${JSON.stringify(part)}.`
  );
}

/**
 * Converts a tool response content part to either text (folded into the tool
 * message) or a user message content part (images, PDFs, wav/mp3 audio).
 * Anything else becomes a text note.
 */
function toOpenAIToolResultContent(
  part: Part,
  visualDetailLevel: VisualDetailLevel,
  mediaSupported: boolean
): string | ChatCompletionContentPart {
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
  if (!mediaSupported) return note;
  if (inline && (contentType === 'audio/wav' || contentType === 'audio/mpeg')) {
    return {
      type: 'input_audio',
      input_audio: {
        data: inline.data,
        format: contentType === 'audio/wav' ? 'wav' : 'mp3',
      },
    };
  }
  if (
    !contentType ||
    isImageContentType(contentType) ||
    (inline && contentType === 'application/pdf')
  ) {
    return toOpenAITextAndMedia(part, visualDetailLevel);
  }
  return note;
}

/**
 * Converts a Genkit MessageData array to an OpenAI ChatCompletionMessageParam array.
 * @param messages The Genkit MessageData array to convert.
 * @param visualDetailLevel The visual detail level to use for media parts.
 * @returns The converted OpenAI ChatCompletionMessageParam array.
 */
export function toOpenAIMessages(
  messages: MessageData[],
  visualDetailLevel: VisualDetailLevel = 'auto',
  options?: {
    /**
     * Whether the model accepts media. Tool response media is sent in a user
     * message when true, as a text note otherwise. Defaults to true.
     */
    media?: boolean;
  }
): ChatCompletionMessageParam[] {
  const apiMessages: ChatCompletionMessageParam[] = [];
  for (const message of messages) {
    const msg = new Message(message);
    const role = toOpenAIRole(message.role);
    switch (role) {
      case 'user':
        const content = msg.content.map((part) =>
          toOpenAITextAndMedia(part, visualDetailLevel)
        );
        // Check if we have only text content
        const onlyTextContent = content.some((item) => item.type !== 'text');

        // If all items are strings, just add them as text
        if (!onlyTextContent) {
          content.forEach((item) => {
            if (item.type === 'text') {
              apiMessages.push({
                role: role,
                content: item.text,
              });
            }
          });
        } else {
          apiMessages.push({
            role: role,
            content: content,
          });
        }
        break;
      case 'system':
        apiMessages.push({
          role: role,
          content: msg.text,
        });
        break;
      case 'assistant': {
        const toolCalls: ChatCompletionMessageToolCall[] = msg.content
          .filter(
            (
              part
            ): part is Part & {
              toolRequest: NonNullable<Part['toolRequest']>;
            } => Boolean(part.toolRequest)
          )
          .map((part) => ({
            id: part.toolRequest.ref ?? '',
            type: 'function',
            function: {
              name: part.toolRequest.name,
              arguments: JSON.stringify(part.toolRequest.input),
            },
          }));
        const text = msg.text;
        // Providers with thinking modes (e.g. DeepSeek) expect reasoning from
        // all previous assistant turns to be echoed back when the request
        // carries tools, so it is sent on every assistant message, not only
        // tool-calling ones. Most other providers ignore the field; providers
        // that reject unknown fields (e.g. Mistral) must remove it in their
        // request builder.
        const reasoning = msg.reasoning;
        // `reasoning_content` is a provider extension, not part of the
        // OpenAI SDK types.
        const assistantMessage: ChatCompletionAssistantMessageParam & {
          reasoning_content?: string;
        } =
          toolCalls.length > 0
            ? {
                role: role,
                ...(text ? { content: text } : {}),
                tool_calls: toolCalls,
              }
            : { role: role, content: text };
        if (reasoning) {
          assistantMessage.reasoning_content = reasoning;
        }
        apiMessages.push(assistantMessage);
        break;
      }
      case 'tool': {
        // Tool messages only carry text: text content is appended to the
        // output, and media is sent in a user message right after the tool
        // messages.
        const media: ChatCompletionContentPart[] = [];
        for (const part of msg.toolResponseParts()) {
          const { name, ref, output, content = [] } = part.toolResponse;
          const text: string[] =
            output === undefined
              ? []
              : [typeof output === 'string' ? output : JSON.stringify(output)];
          const toolMedia: ChatCompletionContentPart[] = [];
          for (const p of content) {
            const converted = toOpenAIToolResultContent(
              p,
              visualDetailLevel,
              options?.media ?? true
            );
            if (typeof converted === 'string') text.push(converted);
            else toolMedia.push(converted);
          }
          if (toolMedia.length) {
            media.push(
              { type: 'text', text: `Media returned by tool "${name}":` },
              ...toolMedia
            );
            text.push(
              `[${toolMedia.length} media part(s) follow in the next message]`
            );
          }
          apiMessages.push({
            role: role,
            tool_call_id: ref ?? '',
            content: text.join('\n\n'),
          });
        }
        if (media.length) {
          apiMessages.push({ role: 'user', content: media });
        }
        break;
      }
    }
  }
  return apiMessages;
}

/**
 * A content chunk in an assistant message or stream delta, in Mistral's
 * `ContentChunk` shape. OpenAI always sends `content` as a string; Mistral can
 * send an array of typed chunks, with reasoning in `thinking` chunks.
 */
interface ContentChunk {
  type?: string;
  text?: string;
  thinking?: { type?: string; text?: string }[];
  /** Signature of a `thinking` chunk, for replaying it on later turns. */
  signature?: string | null;
}

/** The text of a `thinking` chunk's `text` sub-chunks, joined. */
function thinkingText(chunk: ContentChunk): string {
  return (chunk.thinking ?? [])
    .map((t) => (t.type === 'text' ? (t.text ?? '') : ''))
    .join('');
}

/**
 * Converts an array of Mistral `ContentChunk`s to Genkit parts. `text` chunks
 * become text parts, with consecutive ones merged. Each `thinking` chunk
 * becomes its own reasoning part, with the chunk's `signature` (if any) in
 * `metadata.thoughtSignature`, so a signature only goes back with the text it
 * signed. Other chunk types (`image_url`, `reference`, `document_url` and so
 * on) are dropped.
 */
function fromContentChunks(chunks: ContentChunk[]): Part[] {
  const parts: Part[] = [];
  for (const chunk of chunks) {
    const last = parts[parts.length - 1];
    if (chunk.type === 'text') {
      if (!chunk.text) continue;
      if (last?.text !== undefined) {
        last.text += chunk.text;
      } else {
        parts.push({ text: chunk.text });
      }
    } else if (chunk.type === 'thinking') {
      const text = thinkingText(chunk);
      if (!text && !chunk.signature) continue;
      parts.push(
        chunk.signature
          ? { reasoning: text, metadata: { thoughtSignature: chunk.signature } }
          : { reasoning: text }
      );
    }
  }
  return parts;
}

/**
 * Joins streamed `ContentChunk` fragments back into whole chunks. A streamed
 * `thinking` chunk arrives as many fragments, so consecutive `thinking`
 * fragments are joined until one carries a `signature`, which closes the
 * chunk: the next `thinking` fragment starts a new chunk. Consecutive `text`
 * fragments are joined too. Other chunk types are kept as they are.
 */
function joinStreamedContentChunks(fragments: ContentChunk[]): ContentChunk[] {
  const chunks: ContentChunk[] = [];
  // The `thinking` chunk still taking fragments, if any.
  let open: ContentChunk | undefined;
  for (const fragment of fragments) {
    const last = chunks[chunks.length - 1];
    if (fragment.type === 'thinking') {
      if (!open) {
        open = { type: 'thinking', thinking: [] };
        chunks.push(open);
      }
      const text = thinkingText(fragment);
      if (text) open.thinking!.push({ type: 'text', text });
      if (fragment.signature) {
        open.signature = fragment.signature;
        open = undefined;
      }
      continue;
    }
    open = undefined;
    if (fragment.type === 'text' && last?.type === 'text') {
      last.text = (last.text ?? '') + (fragment.text ?? '');
    } else {
      chunks.push({ ...fragment });
    }
  }
  return chunks;
}

const finishReasonMap: Partial<
  Record<
    ChatCompletion.Choice['finish_reason'] | 'model_length',
    GenerateResponseData['finishReason']
  >
> = {
  length: 'length',
  // Mistral: generation hit the model's context length.
  model_length: 'length',
  stop: 'stop',
  tool_calls: 'stop',
  content_filter: 'blocked',
};

/**
 * Converts an OpenAI tool call to a Genkit ToolRequestPart.
 * @param toolCall The OpenAI tool call to convert.
 * @returns The converted Genkit ToolRequestPart.
 */
export function fromOpenAIToolCall(
  toolCall:
    ChatCompletionMessageToolCall | ChatCompletionChunk.Choice.Delta.ToolCall,
  choice: ChatCompletion.Choice | ChatCompletionChunk.Choice
): ToolRequestPart {
  if (!toolCall.function) {
    throw Error(
      `Unexpected openAI chunk choice. tool_calls was provided but one or more tool_calls is missing.`
    );
  }
  const f = toolCall.function;

  // Only parse arguments when it is a JSON object and the finish reason is tool_calls to avoid parsing errors
  if (choice.finish_reason === 'tool_calls') {
    return {
      toolRequest: {
        name: f.name!,
        ref: toolCall.id,
        input: f.arguments ? JSON.parse(f.arguments) : f.arguments,
      },
    };
  } else {
    return {
      toolRequest: {
        name: f.name!,
        ref: toolCall.id,
        input: '',
      },
    };
  }
}

/** Parses JSON message content, unwrapping a wrapped root if asked. */
function parseJsonContent(content: string, unwrapRoot: boolean): unknown {
  const parsed = JSON.parse(content);
  return unwrapRoot ? unwrapValue(parsed) : parsed;
}

/**
 * Converts an OpenAI message event to a Genkit GenerateResponseData object.
 * `message.content` is normally a string. An array is read as Mistral's
 * `ContentChunk` shape: text and thinking chunks are kept, other chunk types
 * (`image_url`, `reference` and so on) are dropped.
 * @param choice The OpenAI message event to convert.
 * @param jsonMode Whether the event is a JSON response.
 * @param unwrapRoot Whether to unwrap a schema root wrapped for the host.
 * @returns The converted Genkit GenerateResponseData object.
 */
export function fromOpenAIChoice(
  choice: ChatCompletion.Choice,
  jsonMode = false,
  unwrapRoot = false
): GenerateResponseData {
  const toolRequestParts = choice.message.tool_calls?.map((toolCall) =>
    fromOpenAIToolCall(toolCall, choice)
  );

  // Build content array based on what's present in the message
  const content: Part[] = [];
  const hasToolRequests = !!toolRequestParts && toolRequestParts.length > 0;

  // Handle reasoning_content if present
  if (
    'reasoning_content' in choice.message &&
    choice.message.reasoning_content
  ) {
    content.push({ reasoning: choice.message.reasoning_content as string });
  }

  const refusal = choice.message.refusal;

  // Handle regular content if present. Text that accompanies tool calls is a
  // preamble, not JSON output, so it is never parsed. An array is Mistral's
  // `ContentChunk` shape; in JSON mode its text chunks are joined and parsed.
  const messageContent: unknown = refusal ? null : choice.message.content;
  if (Array.isArray(messageContent)) {
    const chunkParts = fromContentChunks(messageContent);
    if (jsonMode && !hasToolRequests) {
      content.push(...chunkParts.filter((p) => p.reasoning !== undefined));
      const text = chunkParts.map((p) => p.text ?? '').join('');
      if (text) {
        content.push({ data: parseJsonContent(text, unwrapRoot) });
      }
    } else {
      content.push(...chunkParts);
    }
  } else if (typeof messageContent === 'string' && messageContent) {
    content.push(
      jsonMode && !hasToolRequests
        ? { data: parseJsonContent(messageContent, unwrapRoot) }
        : { text: messageContent }
    );
  }

  if (hasToolRequests) {
    content.push(...(toolRequestParts as ToolRequestPart[]));
  }

  return {
    finishReason: refusal
      ? 'blocked'
      : finishReasonMap[choice.finish_reason] || 'other',
    ...(refusal ? { finishMessage: refusal } : {}),
    message: {
      role: 'model',
      content,
    },
  };
}

/**
 * Accumulates the streamed fragments of a single tool call. OpenAI streams tool
 * calls incrementally: the first delta carries `name`/`id` (with empty or
 * partial `arguments`) and subsequent deltas carry only fragments of the
 * `arguments` JSON string, keyed by the tool call `index` within the message.
 */
export interface ToolCallAccumulator {
  ref?: string;
  name?: string;
  /** Concatenated `arguments` JSON string fragments received so far. */
  args: string;
}

/**
 * Converts a streamed tool-call delta into a partial Genkit ToolRequestPart,
 * accumulating `arguments` fragments across chunks so that the emitted
 * `toolRequest` carries the best-effort parsed input instead of `input: ''`.
 * @param toolCall The streamed tool-call delta.
 * @param accumulators Per-message tool-call accumulators, keyed by tool call
 *   index. Mutated in place as fragments arrive.
 * @returns The partial ToolRequestPart, or `undefined` if there is no
 *   meaningful data to emit yet.
 */
function fromOpenAIToolCallChunk(
  toolCall: ChatCompletionChunk.Choice.Delta.ToolCall,
  accumulators: ToolCallAccumulator[]
): ToolRequestPart | undefined {
  const index = toolCall.index ?? 0;
  const acc = (accumulators[index] ??= { args: '' });

  // The first delta for a tool call carries its `id` and function `name`;
  // subsequent deltas omit them, so carry the accumulated values forward.
  if (toolCall.id) {
    acc.ref = toolCall.id;
  }
  if (toolCall.function?.name) {
    acc.name = toolCall.function.name;
  }
  if (toolCall.function?.arguments) {
    acc.args += toolCall.function.arguments;
  }

  // Without a tool name there is nothing meaningful to emit yet; the name
  // arrives with the first delta of a tool call, so wait for it.
  if (!acc.name) {
    return undefined;
  }

  // Best-effort parse of the (possibly incomplete) accumulated arguments.
  let input: unknown = {};
  if (acc.args) {
    try {
      input = parsePartialJson(acc.args);
    } catch {
      input = {};
    }
  }

  return {
    toolRequest: {
      name: acc.name,
      ref: acc.ref,
      input,
      partial: true,
    },
  };
}

/**
 * Converts an OpenAI message stream event to a Genkit GenerateResponseData
 * object. `delta.content` is normally a string. An array is read as Mistral's
 * `ContentChunk` shape: text and thinking chunks are kept, other chunk types
 * (`image_url`, `reference` and so on) are dropped.
 * @param choice The OpenAI message stream event to convert.
 * @param _jsonMode Unused; kept for signature compatibility. Streamed content
 *   is always emitted as text, see the comment in the body.
 * @param toolCallAccumulators Optional per-message tool-call accumulators (keyed
 *   by tool call index) used to assemble streamed `arguments` fragments into
 *   partial tool requests. When omitted, tool-call deltas are converted
 *   statelessly (legacy behavior).
 * @returns The converted Genkit GenerateResponseData object.
 */
export function fromOpenAIChunkChoice(
  choice: ChatCompletionChunk.Choice,
  _jsonMode = false,
  toolCallAccumulators?: ToolCallAccumulator[]
): GenerateResponseData {
  const toolRequestParts = toolCallAccumulators
    ? choice.delta.tool_calls
        ?.map((toolCall) =>
          fromOpenAIToolCallChunk(toolCall, toolCallAccumulators)
        )
        .filter((p): p is ToolRequestPart => !!p)
    : choice.delta.tool_calls?.map((toolCall) =>
        fromOpenAIToolCall(toolCall, choice)
      );

  // Build content array based on what's present in the delta
  const content: Part[] = [];
  const hasToolRequests = !!toolRequestParts && toolRequestParts.length > 0;

  // Handle reasoning_content if present
  if ('reasoning_content' in choice.delta && choice.delta.reasoning_content) {
    content.push({ reasoning: choice.delta.reasoning_content as string });
  }

  // Deltas are always emitted as text, even in JSON mode. A delta is a fragment
  // of the response; one that happens to parse on its own (OpenAI streams
  // `{}` and `[]` as standalone tokens) is still part of a larger document.
  // Emitting it as `data` would drop it from `accumulatedText`, which the
  // JSON format parser uses to build partial output. The final message is
  // parsed from the complete response. An array is Mistral's `ContentChunk`
  // shape, see fromContentChunks.
  const deltaContent: unknown = choice.delta.content;
  if (Array.isArray(deltaContent)) {
    content.push(...fromContentChunks(deltaContent));
  } else if (choice.delta.content) {
    content.push({ text: choice.delta.content });
  }

  if (hasToolRequests) {
    content.push(...(toolRequestParts as ToolRequestPart[]));
  }

  return {
    finishReason: choice.finish_reason
      ? finishReasonMap[choice.finish_reason] || 'other'
      : 'unknown',
    message: {
      role: 'model',
      content,
    },
  };
}

/**
 * Settings that only the plugins in this package set on the options they pass
 * to their models. They are not part of the public {@link PluginOptions}.
 * @internal
 */
export interface InternalModelOptions {
  /**
   * The host only accepts a `json_schema` response format whose root is an
   * object (OpenAI), so other roots are wrapped and the reply unwrapped.
   */
  objectSchemaRoot?: boolean;
}

/**
 * Whether the request's output schema must be wrapped in an object (and the
 * reply unwrapped): the host only takes object roots and the schema has none.
 */
export function needsRootWrapper(
  request: GenerateRequest,
  pluginOptions?: InternalModelOptions
): boolean {
  const schema = request.output?.schema;
  return (
    pluginOptions?.objectSchemaRoot === true &&
    request.output?.format === 'json' &&
    !!schema &&
    !hasObjectRoot(schema)
  );
}

/**
 * Converts an OpenAI request to an OpenAI API request body.
 * @param modelName The name of the OpenAI model to use.
 * @param request The Genkit GenerateRequest to convert.
 * @returns The converted OpenAI API request body.
 * @throws An error if the specified model is not supported or if an unsupported output format is requested.
 */
export function toOpenAIRequestBody(
  modelName: string,
  request: GenerateRequest,
  requestBuilder?: ModelRequestBuilder,
  pluginOptions?: Pick<PluginOptions, 'tokenCapField'> & InternalModelOptions,
  mediaSupported = true
) {
  const messages = toOpenAIMessages(
    request.messages,
    request.config?.visualDetailLevel,
    { media: mediaSupported }
  );
  const {
    temperature,
    maxOutputTokens,
    // Not in the schema and not mapped; stripped so it isn't forwarded.
    topK,
    topP: top_p,
    frequencyPenalty: frequency_penalty,
    logProbs: logprobs,
    presencePenalty: presence_penalty,
    topLogProbs: top_logprobs,
    stopSequences: stop,
    version: modelVersion,
    tools: toolsFromConfig,
    apiKey,
    strict,
    visualDetailLevel,
    ...restOfConfig
  } = request.config ?? {};

  const tools: ChatCompletionTool[] = request.tools?.map(toOpenAITool) ?? [];
  if (toolsFromConfig) {
    tools.push(...(toolsFromConfig as any[]));
  }
  let body = {
    model: modelVersion ?? modelName,
    messages,
    tools: tools.length > 0 ? tools : undefined,
    temperature,
    top_p,
    stop,
    frequency_penalty,
    presence_penalty,
    top_logprobs,
    logprobs,
  } as ChatCompletionCreateParamsNonStreaming;
  const toolChoice = effectiveToolChoice(request, tools.length > 0);
  const tokenCapField = pluginOptions?.tokenCapField;
  if (requestBuilder) {
    body.tool_choice = toolChoice;
    // If override provided, apply the override to the OpenAI request.
    // User must control passthrough config too.
    requestBuilder(request, body);
    if (
      tokenCapField &&
      maxOutputTokens !== undefined &&
      !('max_tokens' in body) &&
      !('max_completion_tokens' in body)
    ) {
      body[tokenCapField] = maxOutputTokens;
    }
  } else {
    body = { ...body, ...restOfConfig }; // passthrough for other config
    if (tokenCapField && maxOutputTokens !== undefined) {
      delete body.max_tokens;
      delete body.max_completion_tokens;
      body[tokenCapField] = maxOutputTokens;
    }
    if (request.toolChoice !== undefined) {
      body.tool_choice = toolChoice;
    }
  }
  if (
    !tokenCapField &&
    maxOutputTokens !== undefined &&
    !('max_tokens' in body) &&
    !('max_completion_tokens' in body)
  ) {
    logger.warn(
      `maxOutputTokens is not sent to model "${modelName}": set tokenCapField ` +
        'in the plugin options to send it as max_tokens or max_completion_tokens.'
    );
  }
  const response_format = request.output?.format;
  if (
    strict === true &&
    (response_format !== 'json' || !request.output?.schema)
  ) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message:
        'OpenAI strict output requires output.format="json" and an output schema.',
    });
  }
  if (response_format === 'json') {
    if (request.output?.schema) {
      const schema = needsRootWrapper(request, pluginOptions)
        ? wrapSchemaRoot(request.output.schema)
        : request.output.schema;
      body.response_format = {
        type: 'json_schema',
        json_schema: {
          name: 'output',
          // Strict mode requires every object to be closed.
          schema: strict === true ? closeObjectSchemas(schema) : schema,
          ...(strict !== undefined ? { strict } : {}),
        },
      };
    } else {
      body.response_format = {
        type: 'json_object',
      };
    }
  } else if (response_format === 'text') {
    body.response_format = {
      type: 'text',
    };
  }
  const bodyRecord = body as unknown as Record<string, unknown>;
  for (const key in bodyRecord) {
    // `0` and `false` are real settings: drop only unset values and empty arrays.
    const value = bodyRecord[key];
    if (
      value == null ||
      value === '' ||
      Number.isNaN(value) ||
      (Array.isArray(value) && !value.length)
    )
      delete bodyRecord[key];
  }
  return body;
}

/** Runs streamed text parts through `unwrapper`, dropping emptied parts. */
function unwrapStreamedText(
  content: Part[],
  unwrapper: WrapperStreamUnwrapper
): Part[] {
  const out: Part[] = [];
  for (const part of content) {
    if (typeof part.text !== 'string') {
      out.push(part);
      continue;
    }
    const text = unwrapper.push(part.text);
    if (text) out.push({ ...part, text } as Part);
  }
  return out;
}

/** Options that change how {@link openAIModelRunner} calls the API. */
export interface ModelRunnerOptions {
  /**
   * `stream_options` sent with streaming requests. Defaults to
   * `{ include_usage: true }`. Set to `false` for providers that reject the
   * field.
   */
  streamOptions?: ChatCompletionStreamOptions | false;
  /**
   * Set for providers that stream `content` as an array of chunks (Mistral's
   * `ContentChunk` shape). The runner then keeps the streamed chunks and puts
   * them on the final completion, because the OpenAI SDK builds the final
   * message by concatenating `content` as strings. Off by default.
   */
  contentChunks?: boolean;
  /**
   * When set, every reasoning part the runner returns or streams is marked
   * with `metadata.reasoningSource` set to this value, so the provider can
   * tell its own reasoning apart from other models' in a mixed history. The
   * mark stays with the part through a JSON round trip of the history.
   */
  reasoningSource?: string;
  /**
   * Classifies API errors before the HTTP status code is used, for providers
   * whose error bodies say more than the status code, such as an unknown
   * model reported as HTTP 400.
   */
  errorStatus?: ErrorStatusClassifier;
}

/** Marks the reasoning parts in `parts` with `metadata.reasoningSource`. */
function markReasoningSource(parts: Part[] | undefined, source?: string) {
  if (!source || !parts) return;
  for (const part of parts) {
    if (part.reasoning !== undefined) {
      part.metadata = { ...part.metadata, reasoningSource: source };
    }
  }
}

/**
 * Classifies an API error from a provider, see
 * {@link ModelRunnerOptions.errorStatus}. Returns `undefined` to use the status
 * from the HTTP status code.
 */
export type ErrorStatusClassifier = (e: APIError) => StatusName | undefined;

/**
 * Converts an OpenAI SDK API error to a {@link GenkitError}, with a status
 * from `errorStatus` when it returns one, or else from the HTTP status code.
 */
export function toGenkitError(
  e: APIError,
  errorStatus?: ErrorStatusClassifier
): GenkitError {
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
    case 422:
      status = 'INVALID_ARGUMENT';
      break;
    case 500:
      status = 'INTERNAL';
      break;
    case 503:
      status = 'UNAVAILABLE';
      break;
  }
  // `headers` is a plain object in openai 4.x and a `Headers` in later
  // versions.
  const headers = e.headers as any;
  const retryAfterHeader =
    headers?.get?.('retry-after') ?? headers?.['retry-after'];
  const retryAfterMs = retryAfterHeader
    ? parseRetryAfterMs(retryAfterHeader)
    : undefined;
  const responseMetadata: ErrorResponseMetadata | undefined =
    retryAfterMs !== undefined ? { retryAfterMs } : undefined;
  const classified = errorStatus?.(e);
  if (classified) status = classified;
  return new GenkitError({
    status,
    message: e.message,
    responseMetadata,
  });
}

/**
 * Creates the runner used by Genkit to interact with an OpenAI compatible
 * model.
 * @param name The name of the GPT model.
 * @param client The OpenAI client instance.
 * @param requestBuilder Optional hook to modify the request body.
 * @param pluginOptions Optional plugin options, used for request scoped clients.
 * @param runnerOptions Optional options, see {@link ModelRunnerOptions}.
 * @returns The runner that Genkit will call when the model is invoked.
 */
export function openAIModelRunner(
  name: string,
  defaultClient: OpenAI,
  requestBuilder?: ModelRequestBuilder,
  pluginOptions?: Omit<PluginOptions, 'apiKey'> & InternalModelOptions,
  runnerOptions?: ModelRunnerOptions,
  info?: ModelInfo
) {
  const streamOptions = runnerOptions?.streamOptions ?? {
    include_usage: true,
  };
  return async (
    request: GenerateRequest,
    options?: {
      streamingRequested?: boolean;
      sendChunk?: StreamingCallback<GenerateResponseChunkData>;
      abortSignal?: AbortSignal;
    }
  ): Promise<GenerateResponseData> => {
    const client = maybeCreateRequestScopedOpenAIClient(
      pluginOptions,
      request,
      defaultClient
    );
    try {
      let response: ChatCompletion;
      const body = toOpenAIRequestBody(
        name,
        request,
        requestBuilder,
        pluginOptions,
        info?.supports?.media !== false
      );
      const unwrapRoot = needsRootWrapper(request, pluginOptions);
      if (options?.streamingRequested) {
        const stream = client.beta.chat.completions.stream(
          {
            ...body,
            stream: true,
            ...(streamOptions ? { stream_options: streamOptions } : {}),
          },
          { signal: options?.abortSignal }
        );
        // Tracks streamed tool-call argument fragments per choice index so we
        // can accumulate them and emit `partial` tool requests with parsed
        // input instead of a flurry of empty `input: ''` chunks. OpenAI streams
        // tool calls incrementally: the first delta carries `name`/`id` and
        // subsequent deltas carry only fragments of the `arguments` JSON string.
        const toolCallAccumulators = new Map<number, ToolCallAccumulator[]>();
        const unwrappers = new Map<number, WrapperStreamUnwrapper>();
        // Only for providers that opt in with `contentChunks` (Mistral): they
        // can stream `content` as an array of chunks, which the SDK's final
        // completion mangles by concatenating content as strings. Keep the
        // chunks per choice and restore them below.
        const contentChunks = runnerOptions?.contentChunks
          ? new Map<number, ContentChunk[]>()
          : undefined;
        let streamedContentChunks = false;
        for await (const chunk of stream) {
          chunk.choices?.forEach((chunk) => {
            if (contentChunks) {
              const deltaContent: unknown = chunk.delta?.content;
              let chunks = contentChunks.get(chunk.index);
              if (!chunks) {
                chunks = [];
                contentChunks.set(chunk.index, chunks);
              }
              if (Array.isArray(deltaContent)) {
                streamedContentChunks = true;
                chunks.push(...deltaContent);
              } else if (typeof deltaContent === 'string' && deltaContent) {
                chunks.push({ type: 'text', text: deltaContent });
              }
            }
            let accumulators = toolCallAccumulators.get(chunk.index);
            if (!accumulators) {
              accumulators = [];
              toolCallAccumulators.set(chunk.index, accumulators);
            }
            const c = fromOpenAIChunkChoice(chunk, undefined, accumulators);
            markReasoningSource(
              c.message?.content,
              runnerOptions?.reasoningSource
            );
            let content = c.message?.content ?? [];
            if (unwrapRoot) {
              let unwrapper = unwrappers.get(chunk.index);
              if (!unwrapper) {
                unwrapper = new WrapperStreamUnwrapper();
                unwrappers.set(chunk.index, unwrapper);
              }
              // Text beside a tool call is a preamble, not the output, so once
              // a tool call arrives the rest of the text passes through as
              // sent.
              if (chunk.delta?.tool_calls?.length) {
                const rest = unwrapper.passThrough();
                if (rest) content = [{ text: rest }, ...content];
              }
              content = unwrapStreamedText(content, unwrapper);
            }
            options?.sendChunk!({
              index: chunk.index,
              content,
            });
          });
        }
        if (unwrapRoot) {
          for (const [index, unwrapper] of unwrappers) {
            const rest = unwrapper.flush();
            if (rest) options?.sendChunk!({ index, content: [{ text: rest }] });
          }
        }
        response = await stream.finalChatCompletion();
        if (contentChunks && streamedContentChunks) {
          for (const choice of response.choices) {
            const chunks = contentChunks.get(choice.index);
            if (chunks) {
              (choice.message as { content: unknown }).content =
                joinStreamedContentChunks(chunks);
            }
          }
        }
      } else {
        response = await client.chat.completions.create(body, {
          signal: options?.abortSignal,
        });
      }
      const standardResponse: GenerateResponseData = {
        usage: {
          inputTokens: response.usage?.prompt_tokens,
          outputTokens: response.usage?.completion_tokens,
          totalTokens: response.usage?.total_tokens,
        },
        raw: response,
      };
      if (response.choices.length === 0) {
        return standardResponse;
      } else {
        const choice = response.choices[0];
        const converted = fromOpenAIChoice(
          choice,
          request.output?.format === 'json',
          unwrapRoot
        );
        markReasoningSource(
          converted.message?.content,
          runnerOptions?.reasoningSource
        );
        return {
          ...converted,
          ...standardResponse,
        };
      }
    } catch (e) {
      if (e instanceof APIError) {
        throw toGenkitError(e, runnerOptions?.errorStatus);
      }
      throw e;
    }
  };
}

/**
 * Method to define a new Genkit Model that is compatible with Open AI
 * Chat Completions API.
 *
 * These models are to be used to chat with a large language model.
 *
 * @param params An object containing parameters for defining the OpenAI
 * Chat model.
 * @param params.ai The Genkit AI instance.
 * @param params.name The name of the model.
 * @param params.client The OpenAI client instance.
 * @param params.modelRef Optional reference to the model's configuration and
 * custom options.
 * @param params.runnerOptions Optional options for the model runner, see
 * {@link ModelRunnerOptions}.

 * @returns the created {@link ModelAction}
 */
export function defineCompatOpenAIModel<
  CustomOptions extends GenkitSchema = GenkitSchema,
>(params: {
  name: string;
  client: OpenAI;
  modelRef?: ModelReference<CustomOptions>;
  requestBuilder?: ModelRequestBuilder;
  pluginOptions?: PluginOptions;
  runnerOptions?: ModelRunnerOptions;
}): ModelAction {
  const {
    name,
    client,
    pluginOptions,
    modelRef,
    requestBuilder,
    runnerOptions,
  } = params;
  const modelName = toModelName(name, pluginOptions?.name);
  const actionName =
    modelRef?.name ?? `${pluginOptions?.name ?? 'compat-oai'}/${modelName}`;

  return model(
    {
      name: actionName,
      ...modelRef?.info,
      configSchema: modelRef?.configSchema,
    },
    openAIModelRunner(
      modelName,
      client,
      requestBuilder,
      pluginOptions,
      runnerOptions,
      modelRef?.info
    )
  );
}

const GENERIC_MODEL_INFO: ModelInfo = {
  supports: {
    multiturn: true,
    media: true,
    tools: true,
    toolChoice: true,
    systemRole: true,
  },
};

/** ModelRef helper, with reasonable defaults for OpenAI-compatible providers */
export function compatOaiModelRef<
  CustomOptions extends GenkitSchema = GenkitSchema,
>(params: {
  name: string;
  info?: ModelInfo;
  configSchema?: CustomOptions;
  config?: any;
  namespace?: string;
}): ModelReference<CustomOptions> {
  const {
    name,
    info = GENERIC_MODEL_INFO,
    configSchema,
    config = undefined,
    namespace,
  } = params;
  return modelRef({
    name,
    // When configSchema is omitted, CustomOptions is its default (untyped), so the
    // common schema is a valid stand-in.
    configSchema:
      configSchema ??
      (ChatCompletionCommonConfigSchema as unknown as CustomOptions),
    info: info,
    config,
    namespace,
  });
}
