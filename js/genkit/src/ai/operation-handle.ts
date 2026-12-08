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

import {
  GenkitError,
  StatusNameSchema,
  getErrorMessage,
  type Operation,
  type StatusName,
} from '../core/index.js';
import { logger } from '../core/logging.js';
import type { Registry } from '../core/registry.js';
import { cancelOperation } from './cancel-operation.js';
import { checkOperation } from './check-operation.js';
import { TRANSIENT_STATUSES, runtimeErrorOf } from './generate/errors.js';
import { GenerateResponse } from './generate/response.js';
import type { MessageParser } from './message.js';
import type { GenerateRequest, GenerateResponseData } from './model.js';
import { mergeConfig, type OperationOptions } from './operation.js';

/** Default delay between status checks in {@link OperationHandle.wait}. */
export const DEFAULT_POLL_INTERVAL_MS = 5_000;

/** Options for {@link OperationHandle.wait}. */
export interface WaitOptions extends OperationOptions {
  /**
   * Gives up after this many milliseconds with a `DEADLINE_EXCEEDED`
   * {@link GenkitError} whose `detail.operation` is the latest snapshot. The
   * remote operation keeps running. Unbounded by default.
   */
  timeoutMs?: number;
  /** Milliseconds between status checks. Defaults to 5000. */
  intervalMs?: number;
  /**
   * Stops polling and rejects with the signal's reason. Like `timeoutMs`, it
   * does not cancel the remote operation: use {@link OperationHandle.cancel}
   * for that.
   */
  abortSignal?: AbortSignal;
  /**
   * With `false`, an operation that finished with an error, or a response
   * that fails validation, resolves with a {@link GenerateResponse} that
   * reports it on `error` instead of rejecting, as with `generate()`.
   * Defaults to the `throwOnError` of the `generate()` call that started the
   * operation. Timeouts and aborts always reject: the operation has not
   * finished, so there is no response to report on.
   */
  throwOnError?: boolean;
  /**
   * Retries a status check that fails with a transient error (a network
   * failure, or a `GenkitError` with one of `statuses`), so one blip doesn't
   * end a long wait. On by default; `false` rejects on the first failure.
   * This is about the check call itself: an operation that finished with an
   * error is never retried.
   */
  retry?: WaitRetryOptions | false;
}

/**
 * Retry policy for failed status checks in {@link OperationHandle.wait}. Same
 * option names as the `retry` middleware.
 */
export interface WaitRetryOptions {
  /**
   * Consecutive failed checks to retry before rejecting with the last error.
   * A successful check resets the count. Defaults to 3.
   */
  maxRetries?: number;
  /**
   * `GenkitError` statuses to retry. Errors that aren't a `GenkitError` (e.g.
   * `fetch failed`) are always retried. Defaults to `UNAVAILABLE`,
   * `DEADLINE_EXCEEDED`, `RESOURCE_EXHAUSTED`, `ABORTED` and `INTERNAL`.
   */
  statuses?: StatusName[];
  /** Delay before the first retry. Defaults to the poll interval. */
  initialDelayMs?: number;
  /** Upper bound for the delay. Defaults to 60000. */
  maxDelayMs?: number;
  /** Multiplies the delay after each retry. Defaults to 2. */
  backoffFactor?: number;
  /** Disables the random extra delay (up to the delay itself). */
  noJitter?: boolean;
}

/**
 * In-memory state shared by every snapshot of one operation. It is never
 * serialized: {@link OperationHandle.toJSON} returns only the operation data.
 *
 * @internal
 */
export interface OperationHandleInit<O> {
  registry: Registry;
  /**
   * Defaults for every `check`/`cancel`/`wait`, e.g. the `context` and
   * `config` of the `generate()` call that started the operation. A per-call
   * `context` replaces the default; a per-call `config` merges over it.
   */
  defaults?: OperationOptions;
  /** The request that started the operation, for validation and `messages`. */
  request?: GenerateRequest;
  /** Parses `output.output` with the request's output format. */
  parser?: MessageParser<O>;
  throwOnError?: boolean;
}

/**
 * One snapshot of a background model operation, with helpers to poll,
 * cancel, and wait for it.
 *
 * Snapshots are immutable: {@link check} and {@link cancel} return a new
 * handle and never update this one. {@link toJSON} returns plain
 * {@link Operation} data for storage; restore it with `ai.operation(data)`.
 *
 * ```ts
 * const { operation } = await ai.generate({
 *   model: vertexAI.model('veo-3.1-lite-generate-001'),
 *   prompt: 'A banana riding a bicycle.',
 *   background: true,
 * });
 * const response = await operation!.wait({ timeoutMs: 10 * 60_000 });
 * console.log(response.media?.url);
 * ```
 */
export class OperationHandle<O = unknown> implements Operation<
  GenerateResponse<O>
> {
  readonly id: string;
  /** Key of the background model action that owns the operation. */
  readonly action: string;
  readonly done: boolean;
  /**
   * The result once `done`, as a {@link GenerateResponse} whose `operation`
   * is this handle. Unlike the one {@link wait} resolves to, it is not
   * validated: a blocked or empty response shows up here as is.
   */
  readonly output?: GenerateResponse<O>;
  readonly error?: Operation['error'];
  readonly metadata?: Record<string, any>;

  readonly #data: Operation<GenerateResponseData>;
  readonly #init: OperationHandleInit<O>;

  /**
   * Use `ai.operation(data)` to restore a handle: it checks that `data`
   * belongs to a background model.
   *
   * @internal
   */
  constructor(
    data: Operation<GenerateResponseData>,
    init: OperationHandleInit<O>
  ) {
    if (!data?.action) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Operation '${data?.id}' is missing 'action', the background model that started it.`,
      });
    }
    this.#data = data;
    this.#init = init;
    this.id = data.id;
    this.action = data.action;
    this.done = data.done ?? false;
    this.error = data.error;
    this.metadata = data.metadata;
    if (data.output) {
      this.output = this.#toResponse(data.output);
      this.output.operation = this;
    }
  }

  /** Fetches the latest status. Never throws for an operation that failed. */
  async check(options?: OperationOptions): Promise<OperationHandle<O>> {
    const next = await checkOperation(
      this.#init.registry,
      this.#data,
      this.#runOptions(options)
    );
    return new OperationHandle<O>(next, this.#init);
  }

  /** Requests cancellation and returns the resulting snapshot. */
  async cancel(options?: OperationOptions): Promise<OperationHandle<O>> {
    const next = await cancelOperation(
      this.#init.registry,
      this.#data,
      this.#runOptions(options)
    );
    return new OperationHandle<O>(next, this.#init);
  }

  /**
   * Polls until the operation is done and resolves to its response, checked
   * the way `generate()` checks one: a blocked response, one without a
   * message, or output that does not match the schema rejects. An operation
   * that finished with an error rejects with a {@link GenkitError} carrying
   * the error's status (`UNKNOWN` if it has none) and the final snapshot on
   * `detail.operation`. The response's `operation` is the final snapshot.
   *
   * A check that fails with a transient error is retried with backoff (see
   * {@link WaitOptions.retry}); other check failures reject with the error.
   */
  async wait(options?: WaitOptions): Promise<GenerateResponse<O>> {
    const {
      timeoutMs,
      intervalMs = DEFAULT_POLL_INTERVAL_MS,
      abortSignal,
      throwOnError = this.#init.throwOnError,
      retry,
      ...checkOptions
    } = options ?? {};
    // NaN, zero and Infinity (which overflows Node's timer to 1ms) would all
    // poll the provider in a tight loop.
    if (!(intervalMs > 0 && Number.isFinite(intervalMs))) {
      throw invalidWaitOption('a positive finite', 'intervalMs', intervalMs);
    }
    // NaN would never reach the deadline. Infinity is the same as no timeout.
    if (timeoutMs !== undefined && !(timeoutMs >= 0)) {
      throw invalidWaitOption('a non-negative', 'timeoutMs', timeoutMs);
    }
    const policy = retryPolicy(retry, intervalMs);
    const deadline =
      timeoutMs === undefined ? Infinity : Date.now() + timeoutMs;
    abortSignal?.throwIfAborted();
    let op: OperationHandle<O> = this;
    let failures = 0;
    let lastError: unknown;
    let delay = intervalMs;
    while (!op.done) {
      const remaining = deadline - Date.now();
      if (remaining <= 0) throw deadlineExceeded(op, timeoutMs, lastError);
      // Capped at the deadline so the last check lands on it rather than
      // giving up a full interval early.
      await sleep(Math.min(delay, remaining), abortSignal);
      try {
        op = await op.check(checkOptions);
        failures = 0;
        lastError = undefined;
        delay = intervalMs;
      } catch (e) {
        abortSignal?.throwIfAborted();
        if (failures >= policy.maxRetries || !isRetryable(e, policy)) throw e;
        delay = retryDelay(policy, failures, e);
        failures++;
        lastError = e;
        logger.warn(
          `Checking operation '${op.id}' failed, retry ${failures} of ${policy.maxRetries} in ${Math.round(delay)}ms: ${getErrorMessage(e)}`
        );
      }
      abortSignal?.throwIfAborted();
    }
    return op.#settle(throwOnError);
  }

  /** Plain operation data for storage and the wire. Context is not included. */
  toJSON(): Operation<GenerateResponseData> {
    return { ...this.#data };
  }

  #runOptions(options?: OperationOptions): OperationOptions {
    const defaults = this.#init.defaults;
    // A per-call context replaces the default one (it may carry different
    // credentials). Config merges key by key, so `check({ config: { location
    // } })` keeps e.g. a default `baseUrl`. Precedence, lowest first: the
    // default config, the chosen context's `config` (plugins apply it over
    // the request config when starting), then the per-call `config`.
    const context = options?.context ?? defaults?.context;
    return {
      ...defaults,
      ...options,
      context,
      config: mergeConfig(defaults?.config, context?.config, options?.config),
    };
  }

  #toResponse(data: GenerateResponseData): GenerateResponse<O> {
    return new GenerateResponse<O>(data, {
      request: data.request ?? this.#init.request,
      parser: this.#init.parser,
    });
  }

  /** The final response of a done operation, validated like `generate()`. */
  #settle(throwOnError: boolean | undefined): GenerateResponse<O> {
    if (this.error) {
      const status = operationErrorStatus(this.error);
      const message = this.error.message;
      if (throwOnError !== false) {
        throw new GenkitError({
          status,
          message,
          detail: { operation: this.toJSON() },
        });
      }
      // No details: the snapshot is already on `response.operation`.
      const partial = new GenerateResponse<O>(
        {
          finishReason: 'failed',
          finishMessage: message,
          error: { status, message },
        },
        { request: this.#init.request, parser: this.#init.parser }
      );
      partial.operation = this;
      return partial;
    }

    // A fresh response, not `this.output`: validation may set `error` on it,
    // and `operation` is attached only after validation, since
    // `assertValid()` accepts any response that carries one.
    const response = this.#toResponse(this.#data.output ?? {});
    let invalid: unknown;
    try {
      response.assertValid();
      // Background models don't run the tool loop; tool requests come back
      // to the caller as with `returnToolRequests`, so skip the schema check.
      // A cancelled operation (`aborted`) has no output to check either.
      if (
        response.finishReason !== 'aborted' &&
        response.toolRequests.length === 0
      ) {
        response.assertValidSchema();
      }
    } catch (e) {
      invalid = e;
    }
    response.operation = this;
    if (invalid !== undefined) {
      if (throwOnError !== false) throw invalid;
      response.error = runtimeErrorOf(invalid);
    }
    return response;
  }
}

/** Reports whether `value` is an {@link OperationHandle}. */
export function isOperationHandle(value: unknown): value is OperationHandle {
  return value instanceof OperationHandle;
}

function operationErrorStatus(error: Operation['error']): StatusName {
  const parsed = StatusNameSchema.safeParse(error?.status);
  // An error never has status OK, whatever the plugin reported.
  return parsed.success && parsed.data !== 'OK' ? parsed.data : 'UNKNOWN';
}

function deadlineExceeded(
  op: OperationHandle<unknown>,
  timeoutMs: number | undefined,
  lastError: unknown
): GenkitError {
  return new GenkitError({
    status: 'DEADLINE_EXCEEDED',
    message: `Operation '${op.id}' did not finish within ${timeoutMs}ms. It is still running: wait again, check it later, or cancel it.`,
    detail: { operation: op.toJSON() },
    // Set when the deadline hit while retrying a failed check.
    ...(lastError !== undefined && { cause: lastError }),
  });
}

type RetryPolicy = Required<Omit<WaitRetryOptions, 'statuses'>> & {
  statuses: readonly StatusName[];
};

function retryPolicy(
  retry: WaitRetryOptions | false | undefined,
  intervalMs: number
): RetryPolicy {
  const {
    maxRetries = 3,
    statuses = TRANSIENT_STATUSES,
    // Longer than the retry middleware's 1s: a status check is cheap and
    // idempotent, and riding out a short outage matters more for a wait that
    // may run for many minutes.
    initialDelayMs = intervalMs,
    maxDelayMs = 60_000,
    backoffFactor = 2,
    noJitter = false,
  } = retry === false ? { maxRetries: 0 } : (retry ?? {});
  if (!(maxRetries >= 0)) {
    throw invalidWaitOption('a non-negative', 'retry.maxRetries', maxRetries);
  }
  // Same tight-loop concern as `intervalMs`.
  if (!(initialDelayMs > 0 && Number.isFinite(initialDelayMs))) {
    throw invalidWaitOption(
      'a positive finite',
      'retry.initialDelayMs',
      initialDelayMs
    );
  }
  if (!(maxDelayMs > 0 && Number.isFinite(maxDelayMs))) {
    throw invalidWaitOption(
      'a positive finite',
      'retry.maxDelayMs',
      maxDelayMs
    );
  }
  if (!(backoffFactor > 0 && Number.isFinite(backoffFactor))) {
    throw invalidWaitOption(
      'a positive finite',
      'retry.backoffFactor',
      backoffFactor
    );
  }
  return {
    maxRetries,
    statuses,
    initialDelayMs,
    maxDelayMs,
    backoffFactor,
    noJitter,
  };
}

function invalidWaitOption(
  expected: string,
  name: string,
  value: unknown
): GenkitError {
  return new GenkitError({
    status: 'INVALID_ARGUMENT',
    message: `wait() needs ${expected} '${name}', got ${value}.`,
  });
}

function isRetryable(error: unknown, policy: RetryPolicy): boolean {
  if (error instanceof GenkitError)
    return policy.statuses.includes(error.status);
  // A deliberate stop, not a transient failure.
  const name = (error as { name?: unknown } | undefined)?.name;
  return name !== 'AbortError' && name !== 'TimeoutError';
}

/** Exponential backoff with jitter, honoring a provider's `Retry-After`. */
function retryDelay(
  policy: RetryPolicy,
  attempt: number,
  error: unknown
): number {
  let delay = Math.min(
    policy.initialDelayMs * Math.pow(policy.backoffFactor, attempt),
    policy.maxDelayMs
  );
  if (!policy.noJitter) delay += delay * Math.random();
  const retryAfterMs =
    error instanceof GenkitError
      ? error.responseMetadata?.retryAfterMs
      : undefined;
  // Retry-After wins over maxDelayMs: retrying sooner would just fail again.
  return retryAfterMs !== undefined
    ? Math.max(Math.min(delay, policy.maxDelayMs), retryAfterMs)
    : Math.min(delay, policy.maxDelayMs);
}

/** `setTimeout` as a promise that rejects with the signal's reason on abort. */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}
