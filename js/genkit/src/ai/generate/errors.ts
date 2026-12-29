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

// Generation errors and their classification. A leaf module (core imports
// only, types aside) so the response and operation types can use them without
// importing the generate loop.

import {
  GenkitError,
  StatusNameSchema,
  getErrorMessage,
  type HttpErrorWireFormat,
  type StatusName,
} from '../../core/index.js';
import type { RuntimeError } from '../model.js';
import type { GenerateResponse } from './response.js';

/**
 * Statuses retried by default: the call may succeed if made again. Shared by
 * the `retry` middleware and `OperationHandle.wait()`.
 */
export const TRANSIENT_STATUSES: readonly StatusName[] = [
  'UNAVAILABLE',
  'DEADLINE_EXCEEDED',
  'RESOURCE_EXHAUSTED',
  'ABORTED',
  'INTERNAL',
];

/**
 * An error that includes the {@link GenerateResponse} that triggered it, on
 * `detail.response`.
 *
 * Exposed as {@link GenerateResponse.error}, thrown by
 * {@link GenerateResponse.throwIfError} and
 * {@link GenerateResponse.assertValid}, and seen by `generate` middleware hooks
 * when the loop rejects a blocked or empty response or hits `maxTurns`.
 *
 * Only the failure's classification travels on the wire: {@link toJSON}
 * carries the status, the message, and the response's finish reason, never
 * the response itself, so an HTTP error body does not repeat the request's
 * messages.
 */
export class GenerationResponseError extends GenkitError {
  detail: {
    response: GenerateResponse;
    [otherDetails: string]: any;
  };

  constructor(
    response: GenerateResponse<any>,
    message: string,
    status?: GenkitError['status'],
    detail?: Record<string, any>,
    options?: {
      /** The underlying error, exposed as the standard `Error.cause`. */
      cause?: unknown;
      /** Overrides the message sent to a client; see {@link GenkitError.publicMessage}. */
      publicMessage?: string;
    }
  ) {
    const cause = options?.cause;
    super({
      status: status || 'FAILED_PRECONDITION',
      message,
      cause,
      publicMessage: options?.publicMessage,
      ...(cause instanceof GenkitError && {
        source: cause.source,
        responseMetadata: cause.responseMetadata,
      }),
    });
    const inherited = cause instanceof GenkitError ? cause.detail : undefined;
    this.detail = {
      ...(inherited &&
      typeof inherited === 'object' &&
      !Array.isArray(inherited)
        ? inherited
        : {}),
      ...detail,
      response,
    };
  }

  /**
   * The wire form: the status, the message, and the response's finish reason
   * and finish message, with the same text a client is allowed to see (see
   * {@link GenkitError.publicMessage}). Neither the response nor a request
   * rides along.
   */
  toJSON(): HttpErrorWireFormat {
    const { response, request: _request, ...details } = this.detail;
    const finishMessage = this.publicMessage ?? response?.finishMessage;
    return {
      details: {
        ...details,
        finishReason: response?.finishReason,
        ...(finishMessage && { finishMessage }),
      },
      status: this.status,
      message: this.publicMessage ?? this.originalMessage,
    };
  }
}

/**
 * Reports that the generate loop stopped because the caller stopped it rather
 * than because something broke. Exposed as {@link GenerateResponse.error} and
 * thrown by {@link GenerateResponse.throwIfError}
 * on an `aborted` response, and seen inside `generate` middleware hooks when
 * the loop hits `maxTurns` (with status `ABORTED`).
 *
 * The rule reads the request's `abortSignal` and the error's identity, never
 * a status: the loop stopped on the caller's behalf when the signal had fired
 * by the time a failure was classified, when the model call rejected with an
 * `AbortError` or `TimeoutError` (what the platform raises for a cancelled or
 * timed-out call, whether or not the loop's own signal fired), or when the
 * loop reached the `maxTurns` limit. A provider answering with a
 * `GenkitError` of status `ABORTED` or `DEADLINE_EXCEEDED` is a failure, not
 * a stop.
 *
 * `status` is `ABORTED` for the turn limit, `CANCELLED` or
 * `DEADLINE_EXCEEDED` for a bare cancellation or timeout, and, when the
 * signal fired while the model reported a `GenkitError`, that error's own
 * status. A tool that failed after the signal fired reports `CANCELLED`.
 */
export class GenerationAbortedError extends GenerationResponseError {}

/** A GenerationBlockedError is thrown when a generation is blocked. */
export class GenerationBlockedError extends GenerationResponseError {}

/**
 * Classifies a failure's cause as a status: a GenkitError's own, the status a
 * cancellation or timeout implies, otherwise INTERNAL.
 */
export function statusOf(
  cause: unknown,
  abortSignal?: AbortSignal
): StatusName {
  if (cause instanceof GenkitError) return cause.status;
  const c = cause as { name?: unknown; status?: unknown } | undefined;
  if (
    typeof c?.status === 'string' &&
    StatusNameSchema.safeParse(c.status).success
  ) {
    return c.status as StatusName;
  }
  if (c?.name === 'TimeoutError') return 'DEADLINE_EXCEEDED';
  if (c?.name === 'AbortError') return 'CANCELLED';
  if (abortSignal?.aborted) {
    return (abortSignal.reason as { name?: unknown } | undefined)?.name ===
      'TimeoutError'
      ? 'DEADLINE_EXCEEDED'
      : 'CANCELLED';
  }
  return 'INTERNAL';
}

/** The cause's own text, without the status prefix a GenkitError adds. */
function messageOf(cause: unknown): string {
  if (cause instanceof GenkitError) return cause.originalMessage;
  if (cause instanceof Error) return cause.message;
  const message = (cause as { message?: unknown } | undefined)?.message;
  return typeof message === 'string' ? message : getErrorMessage(cause);
}

/**
 * The structured error a partial response carries beside its finish message:
 * the cause classified, so a consumer reading the response as data branches on
 * a status rather than a string. Its details are the cause's own, without the
 * request or response payloads a nested loop error carries.
 */
export function runtimeErrorOf(
  cause: unknown,
  abortSignal?: AbortSignal
): RuntimeError {
  const details = errorDetailsOf(cause);
  return {
    status: statusOf(cause, abortSignal),
    message: messageOf(cause),
    ...(details !== undefined && { details }),
  };
}

// The error behind a response's `error`, in-process only: `GenerateResponse.error`
// chains it as `cause` and takes the client-safe text from it. A WeakMap rather
// than a field so it never serializes and doesn't take part in comparisons.
const errorCauses = new WeakMap<object, unknown>();

/**
 * Sets `response.error` to `cause` classified (see {@link runtimeErrorOf}) and
 * remembers `cause` for {@link GenerateResponse.error}.
 */
export function setResponseError<O>(
  response: GenerateResponse<O>,
  cause: unknown,
  abortSignal?: AbortSignal
): RuntimeError {
  const error = runtimeErrorOf(cause, abortSignal);
  // Assign before recording `cause`: `set error` clears any prior cause entry
  // and builds the cached GenerationResponseError lazily on read.
  response.error = error;
  errorCauses.set(response, cause);
  return error;
}

/** Removes any recorded in-process cause for `response`. */
export function clearErrorCause(response: object): void {
  errorCauses.delete(response);
}

/**
 * The cause and client-safe text for {@link GenerateResponse.error}. A
 * GenkitError's own `publicMessage` applies (unset means its message is
 * safe). Any other cause, such as a provider SDK's or a hook's exception, is
 * arbitrary in-process text, so the client gets a generic message, as the
 * HTTP handlers send for any non-Genkit error. A response without a recorded
 * cause (read back from data, or an operation that reported its own error)
 * keeps its message.
 */
export function errorCauseOf<O>(response: GenerateResponse<O>): {
  cause?: unknown;
  publicMessage?: string;
} {
  if (!errorCauses.has(response)) return {};
  const cause = errorCauses.get(response);
  if (cause instanceof GenkitError) {
    return { cause, publicMessage: cause.publicMessage };
  }
  const publicMessage =
    response.finishReason === 'aborted'
      ? 'generation aborted'
      : 'generation failed';
  return { cause, publicMessage };
}

/**
 * The structured details a cause contributes to the error that wraps it: a
 * GenkitError's own `detail`, without the request or response payloads a
 * generation error carries, which would otherwise repeat a conversation (or
 * nest one per agent depth) inside the wrapper's details.
 */
export function errorDetailsOf(cause: unknown): unknown {
  if (!(cause instanceof GenkitError)) return undefined;
  return withoutPayloads(cause.detail);
}

/**
 * An error's structured details without the `request` and `response`
 * payloads a generation error carries, which are a conversation and have no
 * place in a wire body or a persisted row. A detail that is not an object is
 * returned as is; one left empty by the strip is dropped.
 */
export function withoutPayloads(detail: unknown): unknown {
  if (!detail || typeof detail !== 'object' || Array.isArray(detail)) {
    return detail;
  }
  const {
    request: _request,
    response: _response,
    ...rest
  } = detail as Record<string, unknown>;
  return Object.keys(rest).length > 0 ? rest : undefined;
}
