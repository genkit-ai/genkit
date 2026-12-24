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

import { GenkitError, type Part } from 'genkit';
import { logger } from 'genkit/logging';
import type { ResponseInputItem } from 'openai/resources/responses/responses.mjs';
import { extractDataFromBase64Url } from './utils.js';

// Output items are handled as open records: the pinned SDK types lag the API
// (no `phase`, no newer item types), and every field the plugin does not name
// must survive a round trip.

/** Fields the plugin does not name are kept and replayed as they are. */
type Open = { [key: string]: unknown };

/** `message.metadata.openai` on a model message from the Responses API. */
export interface OpenAIMessageMetadata {
  /** Id of the Responses API response that produced the message. */
  responseId?: string;
  /** The `store` value of the request that produced the message. */
  stored?: boolean;
  /** `previous_response_id` of the response that produced the message. */
  previousResponseId?: string;
}

/** `part.metadata.openai` on a part made from a Responses API output item. */
export interface OpenAIPartMetadata {
  /**
   * The API's output item this part was made from, without the part's own
   * content. Opaque: its shape follows the API and may change.
   */
  item?: { type: string; id?: string; [key: string]: unknown };
  /** Raw `annotations` (citations) of the `output_text` entry of a text part. */
  annotations?: unknown[];
}

/** One `output_text` entry without `text` and `annotations`. */
export type OpenAIOutputTextEnvelope = Open & { type: 'output_text' };

/**
 * A `message` item holding only the content entry of its part: an
 * `output_text` entry without its text, or, on a `custom` part, a content
 * entry of a kind the plugin does not map, whole.
 */
export type OpenAIMessageEnvelope = Open & {
  type: 'message';
  id?: string;
  role: 'assistant';
  status?: string;
  phase?: string;
  content: [OpenAIOutputTextEnvelope | (Open & { type: string })];
};

/**
 * A `reasoning` item holding only the summary entry of its part, without its
 * `text`. Empty on the `custom` part of an item with no summary.
 */
export type OpenAIReasoningEnvelope = Open & {
  type: 'reasoning';
  id: string;
  encrypted_content?: string | null;
  summary: [] | [Open & { type: 'summary_text' }];
};

/** A `function_call` item without `name` and `arguments`. */
export type OpenAIFunctionCallEnvelope = Open & {
  type: 'function_call';
  id?: string;
  call_id: string;
  status?: string;
};

/** An `image_generation_call` item without `result`. */
export type OpenAIImageGenerationCallEnvelope = Open & {
  type: 'image_generation_call';
  id: string;
  status?: string;
  output_format?: string;
};

/** Any other item type: the whole item. */
export type OpenAIVerbatimEnvelope = Open & { type: string; id?: string };

/** The item a part was made from, with the part's own content removed. */
export type OpenAIItemEnvelope =
  | OpenAIMessageEnvelope
  | OpenAIReasoningEnvelope
  | OpenAIFunctionCallEnvelope
  | OpenAIImageGenerationCallEnvelope
  | OpenAIVerbatimEnvelope;

/**
 * Output items that ask the caller to act. Genkit cannot answer them, so they
 * fail loudly instead of being dropped.
 */
const CALLER_ACTION_ITEM_TYPES: ReadonlySet<string> = new Set([
  'computer_call',
  'local_shell_call',
  'shell_call',
  'apply_patch_call',
  'mcp_approval_request',
  'custom_tool_call',
]);

/**
 * Input item types that carry what the caller sends, not what the model
 * produced. A model message never replays them.
 */
const INPUT_ONLY_ITEM_TYPES: ReadonlySet<string> = new Set([
  'function_call_output',
  'custom_tool_call_output',
  'computer_call_output',
  'local_shell_call_output',
  'shell_call_output',
  'apply_patch_call_output',
  'mcp_approval_response',
  'item_reference',
  'compaction_trigger',
  'configuration_update',
]);

/** An output item, read as an open record. */
export type OpenAIOutputItem = Open & { type: string };

function without(item: Open, ...keys: string[]): Open {
  const copy = { ...item };
  for (const key of keys) delete copy[key];
  return copy;
}

function withMetadata(part: Part, metadata: OpenAIPartMetadata): Part {
  return { ...part, metadata: { openai: metadata } } as Part;
}

/** A `custom` part that carries an item with no Genkit equivalent. */
function carrierPart(item: OpenAIOutputItem): Part {
  return withMetadata(
    { custom: { openai: { type: item.type } } },
    { item: item as OpenAIVerbatimEnvelope }
  );
}

/**
 * Converts one Responses API output item into Genkit parts. Each part stores
 * its source item without its content at `metadata.openai.item`.
 * @param item The output item.
 * @param toText Builds the part for the text of an `output_text` entry (a
 * text part, or a data part in json mode).
 * @param options.incomplete Whether the response did not complete. Its
 * function calls then become `custom` parts, not tool requests.
 * @returns The parts and, for a refusal, its text.
 * @throws GenkitError UNIMPLEMENTED for items that ask the caller to act.
 */
export function fromOutputItem(
  item: OpenAIOutputItem,
  toText: (text: string) => Part,
  options: { incomplete?: boolean } = {}
): { parts: Part[]; refusal?: string } {
  switch (item.type) {
    case 'message': {
      const parts: Part[] = [];
      const refusals: string[] = [];
      const content = (item.content ?? []) as (Open & { type: string })[];
      const envelopeBase = without(item, 'content');
      for (const entry of content) {
        if (entry.type === 'refusal') {
          refusals.push(String(entry.refusal ?? ''));
          continue;
        }
        if (entry.type !== 'output_text') {
          parts.push(
            withMetadata(
              { custom: { openai: { type: 'message' } } },
              {
                item: {
                  ...envelopeBase,
                  content: [entry],
                } as OpenAIMessageEnvelope,
              }
            )
          );
          continue;
        }
        const annotations = entry.annotations as unknown[] | undefined;
        parts.push(
          withMetadata(toText(String(entry.text ?? '')), {
            item: {
              ...envelopeBase,
              content: [without(entry, 'text', 'annotations')],
            } as OpenAIMessageEnvelope,
            ...(annotations?.length ? { annotations } : {}),
          })
        );
      }
      return {
        parts,
        ...(refusals.length ? { refusal: refusals.join('\n') } : {}),
      };
    }
    case 'reasoning': {
      const summary = (item.summary ?? []) as (Open & { text?: string })[];
      if (!summary.length)
        return { parts: [carrierPart({ ...item, summary: [] })] };
      const envelopeBase = without(item, 'summary');
      return {
        parts: summary.map((entry) =>
          withMetadata(
            { reasoning: entry.text ?? '' },
            {
              item: {
                ...envelopeBase,
                summary: [without(entry, 'text')],
              } as OpenAIReasoningEnvelope,
            }
          )
        ),
      };
    }
    case 'function_call': {
      const input =
        !options.incomplete &&
        (item.status === undefined || item.status === 'completed')
          ? parseFunctionCallArguments(String(item.arguments ?? ''))
          : undefined;
      // Genkit runs every tool request, so a cut-off call must not become one.
      if (input === undefined) return { parts: [carrierPart(item)] };
      return {
        parts: [
          withMetadata(
            {
              toolRequest: {
                name: String(item.name),
                ref: String(item.call_id),
                input,
              },
            },
            {
              item: without(
                item,
                'name',
                'arguments'
              ) as OpenAIFunctionCallEnvelope,
            }
          ),
        ],
      };
    }
    case 'image_generation_call':
      return {
        parts: [
          typeof item.result === 'string' && item.result
            ? imagePart(item)
            : carrierPart(item),
        ],
      };
    default:
      if (CALLER_ACTION_ITEM_TYPES.has(item.type)) {
        throw new GenkitError({
          status: 'UNIMPLEMENTED',
          message: `The OpenAI Responses API transport cannot handle '${item.type}' output items: they need an action from the caller.`,
        });
      }
      return { parts: [carrierPart(item)] };
  }
}

const IMAGE_SIGNATURES: [number[], string][] = [
  [[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 'image/png'],
  [[0xff, 0xd8, 0xff], 'image/jpeg'],
  [[0x47, 0x49, 0x46, 0x38], 'image/gif'],
];

/**
 * The type of a generated image from its leading bytes, else from
 * `output_format`, else PNG.
 */
function generatedImageType(result: string, outputFormat: unknown): string {
  let head: string;
  try {
    head = atob(result.slice(0, 24));
  } catch {
    head = '';
  }
  for (const [signature, contentType] of IMAGE_SIGNATURES) {
    if (signature.every((b, i) => head.charCodeAt(i) === b)) return contentType;
  }
  if (head.slice(0, 4) === 'RIFF' && head.slice(8, 12) === 'WEBP') {
    return 'image/webp';
  }
  return typeof outputFormat === 'string' && outputFormat
    ? `image/${outputFormat}`
    : 'image/png';
}

/**
 * Converts a finished `image_generation_call` item into a media part that
 * keeps the item without its `result` at `metadata.openai.item`.
 * @param item An `image_generation_call` item with a base64 `result`.
 */
export function imagePart(item: OpenAIOutputItem): Part {
  const result = String(item.result);
  const contentType = generatedImageType(result, item.output_format);
  return withMetadata(
    { media: { url: `data:${contentType};base64,${result}`, contentType } },
    { item: without(item, 'result') as OpenAIImageGenerationCallEnvelope }
  );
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

/** The envelope of a part, or undefined when it has no usable one. */
function envelopeOf(part: Part): OpenAIItemEnvelope | undefined {
  const item = (part.metadata?.openai as OpenAIPartMetadata | undefined)
    ?.item as unknown;
  if (
    item !== null &&
    typeof item === 'object' &&
    typeof (item as Open).type === 'string'
  ) {
    return item as OpenAIItemEnvelope;
  }
  return undefined;
}

function annotationsOf(part: Part): unknown[] {
  const annotations = (part.metadata?.openai as OpenAIPartMetadata | undefined)
    ?.annotations;
  return Array.isArray(annotations) ? annotations : [];
}

/**
 * Whether a part is a data part. An explicit `data: null` beside another kind
 * of content does not make it one.
 */
function isData(part: Part): boolean {
  if (part.data !== undefined && part.data !== null) return true;
  return (
    part.data === null &&
    [
      part.text,
      part.media,
      part.toolRequest,
      part.toolResponse,
      part.reasoning,
      part.custom,
      part.resource,
    ].every((kind) => kind === undefined || kind === null)
  );
}

/** A run of parts replayed as one input item. */
interface Run {
  envelope?: OpenAIItemEnvelope;
  parts: Part[];
}

/** The kind of envelope a part's content can fill, or undefined for none. */
function replayKind(part: Part, env: OpenAIItemEnvelope | undefined) {
  if (!env) return undefined;
  switch (env.type) {
    case 'message':
      return (part.text !== undefined ||
        isData(part) ||
        part.custom !== undefined) &&
        Array.isArray(env.content) &&
        env.content.length === 1 &&
        env.content[0] !== null &&
        typeof env.content[0] === 'object'
        ? 'message'
        : undefined;
    case 'reasoning':
      return (part.reasoning !== undefined || part.custom !== undefined) &&
        Array.isArray(env.summary)
        ? 'reasoning'
        : undefined;
    case 'function_call':
      return part.toolRequest !== undefined ? 'function_call' : undefined;
    case 'image_generation_call':
      return part.media && typeof env.id === 'string' && env.id !== ''
        ? 'image_generation_call'
        : undefined;
    default:
      if (part.custom === undefined) return undefined;
      if (INPUT_ONLY_ITEM_TYPES.has(env.type)) {
        logger.warn(
          `Not sending a '${env.type}' item from a model message back to OpenAI: it is an input item, not model output.`
        );
        return undefined;
      }
      if (CALLER_ACTION_ITEM_TYPES.has(env.type)) {
        logger.warn(
          `Not sending a '${env.type}' item from a model message back to OpenAI: the plugin cannot handle it.`
        );
        return undefined;
      }
      if (env.role !== undefined && env.role !== 'assistant') {
        logger.warn(
          `Not sending a '${env.type}' item from a model message back to OpenAI: its role '${String(env.role)}' is not assistant.`
        );
        return undefined;
      }
      return 'verbatim';
  }
}

/**
 * Splits parts into runs. Neighbouring parts whose envelopes are the same
 * `message` or `reasoning` item (same `type` and `id`) form one run.
 */
function toRuns(parts: Part[]): Run[] {
  const runs: Run[] = [];
  for (const part of parts) {
    const env = envelopeOf(part);
    const kind = replayKind(part, env);
    const envelope = kind ? env : undefined;
    const last = runs[runs.length - 1];
    if (
      envelope &&
      last?.envelope &&
      (kind === 'message' || kind === 'reasoning') &&
      last.envelope.type === envelope.type &&
      typeof envelope.id === 'string' &&
      envelope.id !== '' &&
      last.envelope.id === envelope.id
    ) {
      last.parts.push(part);
    } else {
      runs.push({ envelope, parts: [part] });
    }
  }
  return runs;
}

/** The text a text or data part puts on the wire. */
function textOf(part: Part): string {
  return part.text !== undefined ? part.text : JSON.stringify(part.data);
}

/** Rebuilds an item from its envelope and the current content of its parts. */
function fromEnvelope(env: OpenAIItemEnvelope, parts: Part[]): Open {
  switch (env.type) {
    case 'message':
      return {
        ...env,
        role: 'assistant',
        content: parts.map((p) => {
          const entry = (envelopeOf(p) as OpenAIMessageEnvelope).content[0];
          return p.text !== undefined || isData(p)
            ? {
                ...entry,
                type: 'output_text',
                text: textOf(p),
                annotations: annotationsOf(p),
              }
            : { ...entry };
        }),
      };
    case 'reasoning':
      return {
        ...env,
        summary: parts.flatMap((p) =>
          p.reasoning === undefined
            ? []
            : (envelopeOf(p) as OpenAIReasoningEnvelope).summary.map((e) => ({
                ...e,
                text: p.reasoning,
              }))
        ),
      };
    case 'function_call': {
      const { name, ref, input } = parts[0].toolRequest!;
      return {
        ...env,
        call_id: ref ?? env.call_id,
        name,
        arguments: JSON.stringify(input ?? {}),
      };
    }
    case 'image_generation_call':
      return {
        ...env,
        result: extractDataFromBase64Url(parts[0].media!.url)?.data ?? null,
      };
    default:
      return { ...env };
  }
}

/** An assistant message rebuilt from Genkit parts, with no item id. */
interface AssistantTextInput {
  role: 'assistant';
  content: { type: 'output_text'; text: string }[];
}

/**
 * Rebuilds parts with no usable envelope from their Genkit fields, with no
 * ids. Neighbouring text and data parts become the entries of one assistant
 * message. Reasoning and custom parts carry nothing the API can use. Media is
 * not sent, with a warning: assistant input carries text only.
 */
function fromGenkitParts(parts: Part[], items: Open[]) {
  let message: AssistantTextInput | undefined;
  for (const part of parts) {
    if (part.text !== undefined || isData(part)) {
      if (!message) {
        message = { role: 'assistant', content: [] };
        items.push(message as unknown as Open);
      }
      message.content.push({ type: 'output_text', text: textOf(part) });
      continue;
    }
    message = undefined;
    if (part.toolRequest !== undefined) {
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
}

/**
 * Converts a prior model message into Responses API input items. A part made
 * from an output item replays that item: the envelope from
 * `metadata.openai.item`, the content from the part, so edits to the content
 * are sent. Other parts are rebuilt from their Genkit fields with no ids. A
 * generated image is replayed only with its item id; one whose media URL is
 * not a data URL is sent by id only, with `result: null`.
 *
 * With `stateless` (`store: false`), a message whose reasoning has no
 * `encrypted_content` (made under `store: true`) drops that reasoning and the
 * ids of its other items: the server cannot resolve them. A generated image
 * keeps its id: the server resolves it by id only.
 *
 * Generated images of a message that was not `stored` are not sent, with a
 * warning: the server kept no item to resolve them by.
 *
 * An item id already in `sentIds` is stripped, so one request never repeats
 * an id (a run broken by an edit). A generated image with such an id is not
 * sent, with a warning: the server resolves it by id only. Sent ids are added
 * to the set.
 */
export function toModelTurnItems(
  parts: Part[],
  options: { stateless: boolean; sentIds?: Set<string>; stored?: boolean }
): ResponseInputItem[] {
  const { stateless, sentIds = new Set<string>(), stored = false } = options;
  const runs = toRuns(parts);
  const mixed =
    stateless &&
    runs.some(
      (r) => r.envelope?.type === 'reasoning' && !r.envelope.encrypted_content
    );
  const items: Open[] = [];
  let pending: Part[] = [];
  const flush = () => {
    if (pending.length) fromGenkitParts(pending, items);
    pending = [];
  };
  for (const run of runs) {
    if (!run.envelope) {
      pending.push(...run.parts);
      continue;
    }
    flush();
    if (run.envelope.type === 'image_generation_call' && !stored) {
      logger.warn(
        `Not sending generated image ${String(run.envelope.id)} back to OpenAI: its message was not made with store: true, so the API cannot resolve it. Use store: true for multi-turn image work.`
      );
      continue;
    }
    if (mixed && run.envelope.type === 'reasoning') {
      if (!run.envelope.encrypted_content) continue;
      items.push(fromEnvelope(run.envelope, run.parts));
      continue;
    }
    const item = fromEnvelope(run.envelope, run.parts);
    if (mixed && item.type !== 'image_generation_call') delete item.id;
    items.push(item);
  }
  flush();
  const sent = items.filter((item) => {
    if (typeof item.id !== 'string') return true;
    if (!sentIds.has(item.id)) {
      sentIds.add(item.id);
      return true;
    }
    if (item.type === 'image_generation_call') {
      logger.warn(
        `Not sending generated image ${item.id} back to OpenAI again: this request already sends it, and the API rejects a repeated image item.`
      );
      return false;
    }
    delete item.id;
    return true;
  });
  return sent as unknown as ResponseInputItem[];
}
