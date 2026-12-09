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
  GenerateResponseChunkData,
  GenerateResponseData,
  Part,
  StreamingCallback,
} from 'genkit';
import { GenkitError } from 'genkit';
import { parsePartialJson } from 'genkit/extract';
import type OpenAI from 'openai';
import type {
  Response as OpenAIResponse,
  ResponseCreateParamsNonStreaming,
  ResponseStreamEvent,
} from 'openai/resources/responses/responses.mjs';
import { failureStatus } from './responses-errors.js';
import { imagePart, type OpenAIOutputItem } from './responses-items.js';
import { WrapperStreamUnwrapper } from './schema-root.js';

interface ToolCallAccumulator {
  name: string;
  ref: string;
  /** The `arguments` JSON received so far. */
  args: string;
}

/** Per-request state of a Responses stream. */
export class ResponsesStreamState {
  /** Function calls being streamed, by `output_index`. */
  readonly toolCalls = new Map<number, ToolCallAccumulator>();
  /** Unwraps text deltas of a wrapped schema root, when set. */
  readonly unwrapper?: WrapperStreamUnwrapper;

  constructor(unwrapRoot: boolean) {
    if (unwrapRoot) this.unwrapper = new WrapperStreamUnwrapper();
  }
}

/** A partial tool request built from the arguments streamed so far. */
function partialToolRequest(acc: ToolCallAccumulator): Part {
  let input: unknown = {};
  try {
    input = acc.args ? parsePartialJson(acc.args) : {};
  } catch {
    input = {};
  }
  return {
    toolRequest: { name: acc.name, ref: acc.ref, input, partial: true },
  };
}

/**
 * Converts one Responses stream event into the parts of a chunk. Refusal,
 * annotation and built-in tool progress events give no parts: the final
 * response carries them.
 */
export function fromOpenAIResponsesStreamEvent(
  event: ResponseStreamEvent,
  state: ResponsesStreamState
): Part[] {
  switch (event.type) {
    case 'response.output_text.delta': {
      const text = state.unwrapper
        ? state.unwrapper.push(event.delta)
        : event.delta;
      return text ? [{ text }] : [];
    }
    case 'response.reasoning_summary_text.delta':
      return [{ reasoning: event.delta }];
    case 'response.output_item.added': {
      if (event.item.type !== 'function_call') return [];
      const acc: ToolCallAccumulator = {
        name: event.item.name,
        ref: event.item.call_id,
        args: event.item.arguments ?? '',
      };
      state.toolCalls.set(event.output_index, acc);
      // Text beside a tool call is a preamble, so held text goes out as sent.
      const rest = state.unwrapper?.passThrough();
      const part = partialToolRequest(acc);
      return rest ? [{ text: rest }, part] : [part];
    }
    case 'response.function_call_arguments.delta': {
      const acc = state.toolCalls.get(event.output_index);
      if (!acc) return [];
      acc.args += event.delta;
      return [partialToolRequest(acc)];
    }
    case 'response.output_item.done': {
      switch (event.item.type) {
        case 'function_call': {
          const acc = state.toolCalls.get(event.output_index);
          if (!acc || acc.args || !event.item.arguments) return [];
          acc.args = event.item.arguments;
          return [partialToolRequest(acc)];
        }
        case 'image_generation_call':
          return event.item.result
            ? [imagePart(event.item as unknown as OpenAIOutputItem)]
            : [];
        default:
          return [];
      }
    }
    default:
      return [];
  }
}

/**
 * Streams a Responses API request, sending a chunk for each event with
 * caller-visible content.
 * @returns The response of the terminal event (`completed`, `incomplete` or
 * `failed`), as converted by `convert`.
 * @throws The reason of `requestOptions.signal` if it aborted the stream
 * before a terminal event.
 * @throws GenkitError if the stream sends an error event or ends with no
 * terminal event, or what `convert` throws.
 */
export async function streamOpenAIResponse(params: {
  client: OpenAI;
  body: ResponseCreateParamsNonStreaming;
  requestOptions: { signal?: AbortSignal; timeout?: number };
  unwrapRoot: boolean;
  sendChunk: StreamingCallback<GenerateResponseChunkData>;
  /** Converts the terminal response; runs before held text is flushed. */
  convert: (response: OpenAIResponse) => GenerateResponseData;
}): Promise<GenerateResponseData> {
  const { client, body, requestOptions, sendChunk } = params;
  const stream = await client.responses.create(
    { ...body, stream: true },
    requestOptions
  );
  const state = new ResponsesStreamState(params.unwrapRoot);
  let terminal: OpenAIResponse | undefined;
  for await (const event of stream) {
    if (event.type === 'error') {
      throw new GenkitError({
        status: failureStatus(event.code ?? undefined),
        message: `OpenAI Responses API request failed${event.code ? ` (${event.code})` : ''}: ${event.message}`,
      });
    }
    if (
      event.type === 'response.completed' ||
      event.type === 'response.incomplete' ||
      event.type === 'response.failed'
    ) {
      terminal = event.response;
    }
    const content = fromOpenAIResponsesStreamEvent(event, state);
    if (content.length) sendChunk({ content });
  }
  if (!terminal) {
    // The SDK ends the stream without throwing when the request is aborted.
    requestOptions.signal?.throwIfAborted();
    throw new GenkitError({
      status: 'UNAVAILABLE',
      message:
        'The OpenAI Responses API stream ended before the response completed.',
    });
  }
  const converted = params.convert(terminal);
  const rest = state.unwrapper?.flush();
  if (rest) sendChunk({ content: [{ text: rest }] });
  return converted;
}
