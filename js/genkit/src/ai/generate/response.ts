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

import { StatusNameSchema } from '../../core/index.js';
import { parseSchema } from '../../core/schema.js';
import { Message, type MessageParser } from '../message.js';
import type {
  GenerateRequest,
  GenerateResponseData,
  GenerationUsage,
  MessageData,
  ModelResponseData,
  RuntimeError,
  ToolRequestPart,
} from '../model.js';
import type { OperationHandle } from '../operation-handle.js';
import {
  GenerationAbortedError,
  GenerationBlockedError,
  GenerationResponseError,
  errorCauseOf,
} from './errors.js';

/**
 * GenerateResponse is the result from a `generate()` call and contains one or
 * more generated candidate messages.
 *
 * A response can also carry the result of a generation that failed once the
 * request resolved. When the loop failed (`finishReason` `failed`) or was
 * stopped (`aborted`), the partial has no `message`, carries the cause on
 * `finishMessage` and classified on `error`, and its {@link messages} end at a
 * turn seam: the conversation the failing turn started from, which can be sent
 * again. Call {@link throwIfError} to turn a response with `error` into a
 * thrown {@link GenerationResponseError}.
 */
export class GenerateResponse<O = unknown> implements ModelResponseData {
  /** The generated message. */
  message?: Message<O>;
  /** The reason generation stopped for this request. */
  finishReason: ModelResponseData['finishReason'];
  /** Additional information about why the model stopped generating, if any. */
  finishMessage?: string;
  /**
   * Structured failure information for a response that accompanies an error:
   * the classified form of `finishMessage`, set whenever `finishReason` is
   * `failed` or `aborted`, so a response read back as data can branch on
   * `error.status` rather than matching a string.
   *
   * A set `error` means the generation failed, whoever set it (the loop or
   * the model itself): `output` is `null` and {@link throwIfError} throws,
   * even if the message parses.
   *
   * `message` is the cause's raw text (a provider SDK's, a tool's), meant for
   * in-process handling and logs, not for clients. Returning the response or
   * its `error` from a flow sends that text as-is; call {@link throwIfError}
   * instead, whose error sends clients only safe text (a `GenkitError`
   * cause's public message, otherwise a generic one).
   */
  error?: RuntimeError;
  /** Usage information. */
  usage: GenerationUsage;
  /** The provider's response, as received, for data Genkit doesn't convert. */
  raw: unknown;
  /**
   * Information about this response that doesn't come from the provider,
   * such as a report from a generate middleware, keyed by the component that
   * sets it.
   */
  metadata?: Record<string, unknown>;
  /** The request that generated this response. */
  request?: GenerateRequest;
  /**
   * The background operation, for a `generate({ background: true })` call
   * and for the response its `wait()` resolves to. Serializes as plain
   * operation data.
   */
  operation?: OperationHandle<O>;
  /** Name of the model used. */
  model?: string;
  /** The parser for output parsing of this response. */
  parser?: MessageParser<O>;

  constructor(
    response: GenerateResponseData,
    options?: {
      request?: GenerateRequest;
      parser?: MessageParser<O>;
    }
  ) {
    // Check for candidates in addition to message for backwards compatibility.
    const generatedMessage =
      response.message || response.candidates?.[0]?.message;
    if (generatedMessage) {
      if (
        options?.request?.output?.contentType ||
        options?.request?.output?.format
      ) {
        generatedMessage.metadata = {
          ...generatedMessage.metadata,
          generate: {
            output: {
              contentType: options?.request?.output?.contentType,
              format: options?.request?.output?.format,
            },
          },
        };
      }
      this.message = new Message<O>(generatedMessage, {
        parser: options?.parser,
      });
    }
    this.finishReason =
      response.finishReason || response.candidates?.[0]?.finishReason!;
    this.finishMessage =
      response.finishMessage || response.candidates?.[0]?.finishMessage;
    this.error = response.error;
    this.usage = response.usage || {};
    this.raw = response.raw;
    this.metadata = response.metadata;
    this.request = options?.request;
    // `response.operation` is plain data and needs a registry to become a
    // handle, so the caller that has one (`generate()`) attaches it.
  }

  /**
   * Throws an error if the response does not contain valid output.
   */
  assertValid(): void {
    if (this.finishReason === 'blocked') {
      throw new GenerationBlockedError(
        this,
        `Generation blocked${this.finishMessage ? `: ${this.finishMessage}` : '.'}`
      );
    }

    if (!this.message && !this.operation) {
      throw new GenerationResponseError(
        this,
        `Model did not generate a message. Finish reason: '${this.finishReason}': ${this.finishMessage}`
      );
    }
  }

  /**
   * Throws an error if the response does not conform to expected schema.
   */
  assertValidSchema(request?: GenerateRequest): void {
    if (request?.output?.schema || this.request?.output?.schema) {
      // Read the raw parsed message output rather than `this.output`, which
      // returns `null` whenever `this.error` is set (otherwise a nullable
      // schema would pass after a failure and a model-written error on valid
      // JSON would fail validation).
      const o = this.message?.output ?? null;
      parseSchema(o, {
        jsonSchema: request?.output?.schema || this.request?.output?.schema,
      });
    }
  }

  isValid(request?: GenerateRequest): boolean {
    try {
      this.assertValid();
      this.assertValidSchema(request);
      return true;
    } catch (e) {
      return false;
    }
  }

  /**
   * Throws a {@link GenerationResponseError} (or {@link GenerationBlockedError}
   * / {@link GenerationAbortedError}) if this response carries an `error`,
   * preserving its status and structured details; otherwise returns `this`.
   *
   * ```ts
   * const { text } = (await ai.generate({ model, prompt })).throwIfError();
   * ```
   */
  throwIfError(): this {
    const error = generationErrorOf(this);
    if (error) throw error;
    return this;
  }

  /**
   * If the generated message contains a `data` part, it is returned. Otherwise,
   * the `output()` method extracts the first valid JSON object or array from the text
   * contained in the selected candidate's message and returns it.
   *
   * Returns `null` when the response carries an `error` or finished with
   * `blocked` or `failed`, so callers never receive unvalidated data typed as
   * `O`.
   *
   * @returns The structured output contained in the selected candidate, or `null`.
   */
  get output(): O | null {
    if (
      this.error ||
      this.finishReason === 'blocked' ||
      this.finishReason === 'failed'
    ) {
      return null;
    }
    return this.message?.output ?? null;
  }

  /**
   * Concatenates all `text` parts present in the generated message with no delimiter.
   * @returns A string of all concatenated text parts.
   */
  get text(): string {
    return this.message?.text || '';
  }

  /**
   * Concatenates all `reasoning` parts present in the generated message with no delimiter.
   * @returns A string of all concatenated reasoning parts.
   */
  get reasoning(): string {
    return this.message?.reasoning || '';
  }

  /**
   * Returns the first detected media part in the generated message. Useful for
   * extracting (for example) an image from a generation expected to create one.
   * @returns The first detected `media` part in the candidate.
   */
  get media(): { url: string; contentType?: string } | null {
    return this.message?.media || null;
  }

  /**
   * Returns the first detected `data` part of the generated message.
   * @returns The first `data` part detected in the candidate (if any).
   */
  get data(): O | null {
    return this.message?.data ?? null;
  }

  /**
   * Returns all tool request found in the generated message.
   * @returns Array of all tool request found in the candidate.
   */
  get toolRequests(): ToolRequestPart[] {
    return this.message?.toolRequests || [];
  }

  /**
   * Returns all tool requests annotated as interrupts found in the generated message.
   * @returns A list of ToolRequestParts.
   */
  get interrupts(): ToolRequestPart[] {
    return this.message?.interrupts || [];
  }

  /**
   * Returns the message history for the request by concatenating the model
   * response to the list of messages from the request. The result of this
   * method can be safely serialized to JSON for persistence in a database.
   *
   * A response without a generated message (the partial a failed generation
   * carries) returns the request's messages alone: the conversation as it
   * stood when the failing turn began, which can be sent again.
   * @returns A serializable list of messages compatible with `generate({history})`.
   */
  get messages(): MessageData[] {
    if (!this.request)
      throw new Error(
        "Can't construct history for response without request reference."
      );
    if (!this.message) return [...this.request.messages];
    return [...this.request.messages, this.message.toJSON()];
  }

  toJSON(): ModelResponseData {
    const out = {
      message: this.message?.toJSON(),
      finishReason: this.finishReason,
      finishMessage: this.finishMessage,
      error: this.error,
      usage: this.usage,
      raw: this.raw,
      metadata: this.metadata,
      request: this.request,
      operation: this.operation?.toJSON(),
    };
    if (!out.message) delete out.message;
    if (!out.finishMessage) delete out.finishMessage;
    if (!out.error) delete out.error;
    if (out.raw === undefined) delete out.raw;
    if (!out.metadata) delete out.metadata;
    if (!out.request) delete out.request;
    if (!out.operation) delete out.operation;
    return out;
  }
}

/**
 * The error {@link GenerateResponse.throwIfError} throws for `response`, or
 * undefined when it carries no `error`. Also used to record the failure on a
 * span without throwing.
 */
export function generationErrorOf<O>(
  response: GenerateResponse<O>
): GenerationResponseError | undefined {
  if (!response.error) return undefined;
  const { status, message, details } = response.error;
  const Ctor =
    response.finishReason === 'blocked'
      ? GenerationBlockedError
      : response.finishReason === 'aborted'
        ? GenerationAbortedError
        : GenerationResponseError;
  const known = StatusNameSchema.safeParse(status);
  const detail =
    details !== undefined
      ? typeof details === 'object' &&
        details !== null &&
        !Array.isArray(details)
        ? (details as Record<string, unknown>)
        : { details }
      : undefined;
  return new Ctor(
    response,
    message,
    known.success ? known.data : 'INTERNAL',
    detail,
    // The underlying error stays in-process: `cause` for the caller, and
    // only its client-safe text on the wire.
    errorCauseOf(response)
  );
}
