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

/**
 * Transport-agnostic agent client core.
 *
 * This module is browser-safe: it has **no** runtime dependency on the rest of
 * `src/ai` (it only imports types, which are erased at compile time) and
 * no Node-specific APIs. Both the in-process server agent (`ai.defineAgent`)
 * and the HTTP `remoteAgent` client compose the same {@link AgentChatImpl} /
 * {@link createAgentAPI} core over a transport that implements
 * {@link AgentTransport}. Custom transports plug in the same way (both are
 * re-exported from `genkit/beta/client`).
 *
 * @module agent-core
 */

import { GenkitError } from '../core/error.js';
import type {
  AgentInit,
  AgentInput,
  AgentOutput,
  AgentStreamChunk,
  TurnEnd,
} from './agent.js';
import { applyPatch, type JsonPatch } from './json-patch.js';
import type { MessageData } from './model-types.js';
import type {
  Media,
  Part,
  ToolRequestPart,
  ToolResponsePart,
} from './parts.js';
import type {
  AgentFinishReason,
  Artifact,
  SessionSnapshot,
  SessionState,
} from './session.js';

// ---------------------------------------------------------------------------
// Public interfaces
// ---------------------------------------------------------------------------

/**
 * Identifies a snapshot to load: an exact `snapshotId`, or a `sessionId` (the
 * session's latest leaf snapshot). Provide exactly one.
 */
export type SnapshotLookup = { snapshotId: string } | { sessionId: string };

/**
 * Per-turn options: `abortSignal` plus any transport-specific options `Opts`
 * (ex. `context` for in-process agents).
 *
 * `Opts` defaults to `never`, meaning "no transport-specific options". We use
 * `never` rather than `{}` because TypeScript skips excess-property checks
 * against empty object types, so `{}` would silently accept (and drop)
 * options the transport cannot honor, like `context` on `remoteAgent`.
 */
export type AgentTurnOptions<Opts extends object = never> = {
  abortSignal?: AbortSignal;
} & ([Opts] extends [never] ? unknown : Opts);

/**
 * The transport-agnostic surface for talking to an agent. The same shape is
 * returned by `ai.defineAgent(...)` on the server and by `remoteAgent(...)` on
 * the client.
 *
 * `Opts` are transport-specific call options. Options passed to `chat` /
 * `loadChat` are bound to the returned chat and apply to all of its calls
 * (including {@link DetachedTask} polling); a per-call value replaces the
 * bound one key by key.
 */
export interface AgentAPI<State = unknown, Opts extends object = never> {
  /** Starts a new chat, or attaches to one via init. */
  chat(init?: AgentInit<State>, opts?: Opts): AgentChat<State, Opts>;

  /**
   * Loads a server snapshot and returns a chat with history restored. Accepts
   * either a `snapshotId` (an exact snapshot) or a `sessionId` (the session's
   * latest snapshot).
   */
  loadChat(
    lookup: SnapshotLookup,
    opts?: Opts
  ): Promise<AgentChat<State, Opts>>;

  /**
   * Reads a snapshot without starting a chat. Requires a server store. Accepts
   * a `snapshotId` string, or a lookup object (`{ snapshotId }` /
   * `{ sessionId }`).
   */
  getSnapshot(
    lookup: string | SnapshotLookup,
    opts?: Opts
  ): Promise<SessionSnapshot<State> | undefined>;

  /**
   * Blocks until a snapshot settles (`completed`, `failed`, `aborted`, or
   * `expired`) and returns it, or `undefined` when no such snapshot exists.
   * Requires a server store. The blocking counterpart of {@link getSnapshot}:
   * the waiting happens next to the store, so a caller follows a detached turn
   * in one call instead of a read per tick. Bound the wait with
   * `abortSignal` (e.g. `AbortSignal.timeout(ms)`); on abort the promise
   * rejects with the signal's reason and {@link getSnapshot} then reports where
   * the snapshot stands.
   */
  waitForSnapshot(
    snapshotId: string,
    opts?: WaitForSnapshotOptions<Opts>
  ): Promise<SessionSnapshot<State> | undefined>;

  /** Aborts a running snapshot. Requires a server store. */
  abort(
    snapshotId: string,
    opts?: Opts
  ): Promise<SessionSnapshot['status'] | undefined>;
}

/**
 * Options for waiting on a snapshot ({@link AgentAPI.waitForSnapshot},
 * {@link DetachedTask.wait}), plus any transport-specific options `Opts`
 * (ex. `context` for in-process agents), as with {@link AgentTurnOptions}.
 */
export type WaitForSnapshotOptions<Opts extends object = never> = {
  /**
   * Ends the wait early. The promise rejects with the signal's reason (an
   * `AbortError`, or a `TimeoutError` from `AbortSignal.timeout`), and the
   * snapshot keeps whatever status it has.
   */
  abortSignal?: AbortSignal;
  /**
   * How often (ms) the wait re-reads the snapshot. In process it is the
   * cadence at which a wait re-reads a pending snapshot to notice a stale
   * heartbeat or, on a store without change notifications, a settled row;
   * over a transport that cannot wait server-side it is the polling interval.
   * It has no effect on a transport that waits server-side, such as
   * `remoteAgent` against a server that mounts the wait action. Defaults to
   * the transport's own cadence.
   */
  intervalMs?: number;
} & ([Opts] extends [never] ? unknown : Opts);

/**
 * A stateful conversation with an agent. Tracks state across turns so callers
 * do not have to thread `snapshotId`/`state` by hand.
 */
export interface AgentChat<State = unknown, Opts extends object = never> {
  /**
   * Runs a single turn and resolves with the completed {@link AgentResponse}.
   * The non-streaming analog of {@link generate}; for incremental chunks use
   * {@link sendStream}.
   *
   * A failed turn rejects with an {@link AgentError} naming the resume point,
   * which the chat has already adopted. A turn the caller stopped resolves
   * with `finishReason: 'aborted'` and the same kind of resume point: the
   * chat keeps the message when the turn committed it and rolls it back when
   * it did not. An input with neither a message nor
   * `resume` (`send({})`) runs the turn again on the conversation as it
   * stands, which re-attempts a failed turn without repeating the tool calls
   * it completed; a new message continues from that point like any other.
   */
  send(
    input: string | AgentInput,
    opts?: AgentTurnOptions<Opts>
  ): Promise<AgentResponse<State>>;

  /**
   * Runs a single turn and returns an {@link AgentTurn} exposing `.stream` and
   * `.response`. The streaming analog of {@link generateStream}.
   */
  sendStream(
    input: string | AgentInput,
    opts?: AgentTurnOptions<Opts>
  ): AgentTurn<State>;

  /** Resumes after an interrupt. Sugar for `send({ resume })`. */
  resume(
    resume: AgentInput['resume'],
    opts?: AgentTurnOptions<Opts>
  ): Promise<AgentResponse<State>>;

  /** Streaming resume. Sugar for `sendStream({ resume })`. */
  resumeStream(
    resume: AgentInput['resume'],
    opts?: AgentTurnOptions<Opts>
  ): AgentTurn<State>;

  /**
   * Submits a detached (background) turn. The returned task keeps using the
   * resolved options for polling and aborting.
   */
  detach(
    input: string | AgentInput,
    opts?: Opts
  ): Promise<DetachedTask<State, Opts>>;

  /** Aborts the current snapshot. */
  abort(opts?: Opts): Promise<SessionSnapshot['status'] | undefined>;

  readonly snapshotId?: string;
  /** Stable identifier correlating snapshots/turns of this conversation. */
  readonly sessionId?: string;
  readonly state?: State;
  readonly messages: MessageData[];
  readonly artifacts: Artifact[];
}

/**
 * A single in-flight turn - the analog of `ai.generateStream`'s
 * `{ stream, response }`.
 */
export interface AgentTurn<State = unknown, O = unknown> {
  /** Chunks as the turn progresses. */
  readonly stream: AsyncIterable<AgentChunk<State>>;

  /** The completed turn, with generate-style accessors. */
  readonly response: Promise<AgentResponse<State, O>>;

  /** Aborts this in-flight turn. */
  abort(): void;
}

/**
 * The completed result of a turn. Mirrors `GenerateResponse` and adds the
 * agent fields (`snapshotId`, `state`, `artifacts`).
 */
export interface AgentResponse<State = unknown, O = unknown> {
  readonly message?: MessageData;
  readonly text: string;
  readonly reasoning: string;
  readonly media: Media | null;
  readonly data: O | null;
  readonly toolRequests: ToolRequestPart[];
  readonly interrupts: AgentInterrupt[];
  readonly messages: MessageData[];
  readonly finishReason: AgentFinishReason;
  readonly finishMessage?: string;
  readonly raw: AgentOutput<State>;
  assertValid(): void;

  readonly snapshotId?: string;
  /** Stable identifier correlating snapshots/turns of this conversation. */
  readonly sessionId?: string;
  readonly state?: State;
  readonly artifacts: Artifact[];
}

/**
 * A streamed chunk. Mirrors `GenerateResponseChunk` and adds the agent fields
 * (`artifact`, `custom`).
 */
export interface AgentChunk<State = unknown> {
  readonly text: string;
  readonly reasoning: string;
  readonly accumulatedText: string;
  readonly toolRequests: ToolRequestPart[];
  readonly data: unknown;
  readonly media: Media | null;

  readonly artifact?: Artifact;
  /**
   * The full, post-patch custom state. Present only on chunks that carry a
   * custom-state update; `undefined` on text / model chunks. Each value is a
   * fresh object reference (the client applies the streamed RFC 6902 JSON Patch
   * onto a clone), so it is safe to use for `===` change detection in UI
   * frameworks. Equivalent to the value {@link AgentChat.state} returns at the
   * moment this chunk is yielded.
   */
  readonly custom?: State;
  readonly raw: AgentStreamChunk;
}

/**
 * A single tool request a turn paused on. `respond`/`restart` are builders:
 * they return the part to put into a `resume` payload, they do not send.
 */
export interface AgentInterrupt<Input = unknown, Output = unknown> {
  name: string;
  ref?: string;
  input: Input;

  /** Builds a `respond` entry for this interrupt. Does not send. */
  respond(output: Output): ToolResponsePart;

  /** Builds a `restart` entry re-issuing the original tool request. */
  restart(): ToolRequestPart;
}

/**
 * A handle to a background (detached) task.
 */
export interface DetachedTask<State = unknown, Opts extends object = never> {
  readonly snapshotId: string;

  /**
   * Yields the snapshot on every poll until it settles: a terminal status.
   * An aborted task passes through `aborting` while its worker winds down,
   * and settles as `aborted` once the state the run kept is recorded.
   */
  poll(opts?: { intervalMs?: number }): AsyncIterable<SessionSnapshot<State>>;

  /**
   * Resolves with the settled snapshot once the task settles. A task that
   * failed, aborted, or expired still resolves with its snapshot (inspect
   * `status` and `error`); an aborted one carries the turns the run finished,
   * so the row it resolves with is the one to resume from. An `aborting` row
   * is not settled, so the wait goes on until its finalize lands. A rejection
   * means the wait itself could not proceed: the snapshot is gone, or
   * `abortSignal` ended the wait. The wait runs server-side where the
   * transport supports it and falls back to polling
   * {@link AgentTransport.getSnapshot} otherwise. Per-call transport options
   * override the ones resolved at detach time key by key, as with
   * {@link abort}.
   */
  wait(opts?: WaitForSnapshotOptions<Opts>): Promise<SessionSnapshot<State>>;

  /**
   * Aborts the task. Per-call options override the ones resolved at detach
   * time key by key (ex. to abort under an operator's identity).
   */
  abort(opts?: Opts): Promise<SessionSnapshot['status'] | undefined>;
}

/**
 * Thrown when a turn fails. Carries the resume point (`snapshotId` when
 * server-managed, `state` when client-managed): the failed turn's own snapshot
 * or state when the turn committed what it had done, otherwise the last
 * committed turn's. Whether the failure is worth another attempt is the
 * caller's decision, taken from `status`.
 */
export class AgentError<State = unknown> extends Error {
  readonly status: string;
  readonly details?: unknown;
  readonly state?: State;
  readonly snapshotId?: string;
  readonly response: AgentResponse<State>;

  constructor(opts: {
    message: string;
    status: string;
    details?: unknown;
    state?: State;
    snapshotId?: string;
    response: AgentResponse<State>;
  }) {
    super(opts.message);
    this.name = 'AgentError';
    this.status = opts.status;
    this.details = opts.details;
    this.state = opts.state;
    this.snapshotId = opts.snapshotId;
    this.response = opts.response;
    // Restore prototype chain for `instanceof` across transpilation targets.
    Object.setPrototypeOf(this, AgentError.prototype);
  }
}

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

/**
 * The pluggable backend the agent-client core runs over. Genkit ships two: the
 * in-process one behind `ai.defineAgent` (drives the agent action directly)
 * and the HTTP one behind `remoteAgent` (drives `streamFlow`/`runFlow`).
 * Implement it to talk to an agent over anything else (WebSocket, a callable
 * function, a queue, ...) and wrap it with {@link createAgentAPI}.
 *
 * `Opts` are the transport-specific call options it accepts (see
 * {@link AgentAPI}). The core passes them through untouched.
 *
 * ```ts
 * const transport: AgentTransport<{ traceId?: string }> = {
 *   runTurn(input, init, { abortSignal, traceId }) {
 *     const call = socket.startTurn({ input, init, traceId, abortSignal });
 *     return { stream: call.chunks, output: call.result };
 *   },
 *   getSnapshot: (lookup, opts) => socket.getSnapshot(lookup, opts?.traceId),
 *   abort: (snapshotId, opts) => socket.abort(snapshotId, opts?.traceId),
 * };
 * const agent = createAgentAPI<MyState, { traceId?: string }>(transport);
 * ```
 *
 * Error contract: a turn the agent itself failed should resolve `output` with
 * `finishReason: 'failed'` (and `error`), which surfaces as an
 * {@link AgentError}. Transport-level failures (network, auth, ...) may reject
 * `output` / throw from `stream`; a `GenkitError`'s `status` populates
 * `AgentError.status` (for other errors, a message of the form
 * `STATUS: message`, ex. `UNAUTHENTICATED: bad token`, does).
 */
export interface AgentTransport<Opts extends object = never> {
  /**
   * Declares server- vs client-managed state. Advisory metadata: the core
   * derives each turn's `init` from what the previous turn returned
   * (`snapshotId` or `state`), so it never reads (or writes) this field.
   */
  readonly stateManagement?: 'server' | 'client';

  /**
   * Runs a single turn. Returns the streamed chunks plus a promise for the
   * final {@link AgentOutput}.
   *
   * - `init` is always an object: `{ snapshotId }`, `{ state }`, or the chat's
   *   initial init (`{}` for a fresh session).
   * - `opts.abortSignal` is always present; stop the turn when it fires.
   * - `stream` MUST deliver chunks in order without loss: `customPatch` chunks
   *   are applied positionally to the chat's tracked state.
   */
  runTurn(
    input: AgentInput,
    init: AgentInit,
    opts: AgentTurnOptions<Opts> & { abortSignal: AbortSignal }
  ): {
    stream: AsyncIterable<AgentStreamChunk>;
    output: Promise<AgentOutput>;
  };

  /**
   * Reads a snapshot, or resolves `undefined` if it does not exist. Requires a
   * server store.
   */
  getSnapshot(
    lookup: SnapshotLookup,
    opts?: Opts
  ): Promise<SessionSnapshot<unknown> | undefined>;

  /**
   * Blocks until a snapshot settles and returns it (`undefined` when it does
   * not exist). Optional: a transport that cannot wait server-side omits it,
   * and {@link AgentAPI.waitForSnapshot} / {@link DetachedTask.wait} then poll
   * {@link getSnapshot} instead.
   *
   * The server may limit how long one wait holds and answer with a snapshot
   * that has not settled; the API then waits again. A transport that finds it
   * cannot wait server-side after all (the server has no wait route) rejects
   * with an error whose `status` is `UNIMPLEMENTED`, and the API polls.
   */
  waitForSnapshot?(
    snapshotId: string,
    opts?: WaitForSnapshotOptions<Opts>
  ): Promise<SessionSnapshot<any> | undefined>;

  /** Aborts a running snapshot. Requires a server store. */
  abort(
    snapshotId: string,
    opts?: Opts
  ): Promise<SessionSnapshot['status'] | undefined>;
}

/**
 * Whether a snapshot has settled into a state the client can act on. An
 * `aborting` row is not settled: its finalize has yet to stamp the state
 * the run committed, which is what makes the settled `aborted` row a resume
 * point. An absent status is the documented `completed` default, so it is
 * settled.
 */
function isSettled(snap: SessionSnapshot<unknown>): boolean {
  return snap.status !== 'pending' && snap.status !== 'aborting';
}

/**
 * Sleeps for `ms`, rejecting with the signal's reason if `signal` aborts
 * first.
 */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal!.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Waits for a snapshot to settle through `transport`: server-side where the
 * transport supports it, asking again while the server answers with a
 * snapshot that has not settled, otherwise by polling
 * {@link AgentTransport.getSnapshot} every `intervalMs` (default 1s).
 * Resolves `undefined` when the snapshot does not exist, and rejects with the
 * signal's reason when `abortSignal` ends the wait first. The transport
 * options in `opts` ride along on every request, the polling reads included.
 */
async function waitForSnapshotViaTransport<State, Opts extends object>(
  transport: AgentTransport<Opts>,
  snapshotId: string,
  opts?: WaitForSnapshotOptions<Opts>
): Promise<SessionSnapshot<State> | undefined> {
  if (transport.waitForSnapshot) {
    try {
      while (true) {
        const snap = (await transport.waitForSnapshot(snapshotId, opts)) as
          SessionSnapshot<State> | undefined;
        if (!snap || isSettled(snap)) {
          return snap;
        }
        opts?.abortSignal?.throwIfAborted();
      }
    } catch (e) {
      if ((e as { status?: unknown } | undefined)?.status !== 'UNIMPLEMENTED') {
        throw e;
      }
      // The server cannot wait; poll below.
    }
  }
  const intervalMs = opts?.intervalMs ?? 1000;
  const transportOpts = transportOptsOf(opts);
  while (true) {
    opts?.abortSignal?.throwIfAborted();
    const snap = (await transport.getSnapshot(
      { snapshotId },
      transportOpts
    )) as SessionSnapshot<State> | undefined;
    if (!snap || isSettled(snap)) {
      return snap;
    }
    await sleep(intervalMs, opts?.abortSignal);
  }
}

/**
 * The transport options carried by wait options: everything but the wait's
 * own fields. The cast is safe because what remains is exactly the `Opts`
 * half of {@link WaitForSnapshotOptions}; TypeScript cannot narrow its
 * deferred conditional for a generic `Opts`.
 */
function transportOptsOf<Opts extends object>(
  opts: WaitForSnapshotOptions<Opts> | undefined
): Opts | undefined {
  if (!opts) return undefined;
  const { abortSignal: _abortSignal, intervalMs: _intervalMs, ...rest } = opts;
  return rest as unknown as Opts;
}

/**
 * The queue a turn's stream reads from. `sendStream` drains the transport's
 * stream into it eagerly, so what the stream carried is known independently
 * of whether the caller reads it.
 */
class ChunkQueue<T> implements AsyncIterable<T> {
  private buffer: T[] = [];
  private closed = false;
  private failed = false;
  private error: unknown;
  private wake?: () => void;

  push(value: T): void {
    this.buffer.push(value);
    this.wake?.();
  }

  close(): void {
    this.closed = true;
    this.wake?.();
  }

  fail(error: unknown): void {
    this.failed = true;
    this.error = error;
    this.wake?.();
  }

  async *[Symbol.asyncIterator](): AsyncIterator<T> {
    while (true) {
      if (this.buffer.length) {
        yield this.buffer.shift()!;
        continue;
      }
      if (this.failed) throw this.error;
      if (this.closed) return;
      await new Promise<void>((resolve) => {
        this.wake = resolve;
      });
      this.wake = undefined;
    }
  }
}

function toAgentInput(input: string | AgentInput): AgentInput {
  if (typeof input === 'string') {
    return { message: { role: 'user', content: [{ text: input }] } };
  }
  return input;
}

// ── Message-derived accessor helpers (mirroring generate) ──────────────────

function partsText(parts?: Part[]): string {
  return (parts ?? []).map((p) => p.text ?? '').join('');
}

function partsReasoning(parts?: Part[]): string {
  return (parts ?? [])
    .filter((p) => p.reasoning !== undefined)
    .map((p) => p.reasoning ?? '')
    .join('');
}

function firstMedia(parts?: Part[]): Media | null {
  const p = (parts ?? []).find((p) => !!p.media);
  return p?.media
    ? { url: p.media.url, contentType: p.media.contentType }
    : null;
}

function firstData(parts?: Part[]): any {
  const p = (parts ?? []).find((p) => p.data !== undefined);
  return p?.data ?? null;
}

function toolRequestParts(parts?: Part[]): ToolRequestPart[] {
  return (parts ?? []).filter((p) => !!p.toolRequest) as ToolRequestPart[];
}

// ---------------------------------------------------------------------------
// AgentInterrupt
// ---------------------------------------------------------------------------

class AgentInterruptImpl<
  Input = unknown,
  Output = unknown,
> implements AgentInterrupt<Input, Output> {
  readonly name: string;
  readonly ref?: string;
  readonly input: Input;

  constructor(part: ToolRequestPart) {
    this.name = part.toolRequest.name;
    this.ref = part.toolRequest.ref;
    this.input = part.toolRequest.input as Input;
  }

  respond(output: Output): ToolResponsePart {
    return {
      toolResponse: {
        name: this.name,
        ...(this.ref !== undefined && { ref: this.ref }),
        output,
      },
    } as ToolResponsePart;
  }

  restart(): ToolRequestPart {
    return {
      toolRequest: {
        name: this.name,
        ...(this.ref !== undefined && { ref: this.ref }),
        input: this.input,
      },
    } as ToolRequestPart;
  }
}

// ---------------------------------------------------------------------------
// AgentResponse
// ---------------------------------------------------------------------------

class AgentResponseImpl<State = unknown, O = unknown> implements AgentResponse<
  State,
  O
> {
  constructor(
    private readonly _raw: AgentOutput<State>,
    private readonly _messages: MessageData[],
    /**
     * Fallback custom-state getter. Server-managed agents (with a store) do not
     * return `state` on the wire - they return a `snapshotId` and the chat
     * tracks custom state locally (via streamed `customPatch` chunks). In that
     * case `_raw.state` is undefined, so we fall back to the chat's tracked
     * custom state here, ensuring `res.state` matches `chat.state` as documented.
     */
    private readonly _fallbackState?: () => State | undefined,
    /**
     * Fallback sessionId getter. Server-managed agents may not echo `sessionId`
     * on every wire frame; fall back to the chat's tracked sessionId so
     * `res.sessionId` matches `chat.sessionId` as documented.
     */
    private readonly _fallbackSessionId?: () => string | undefined
  ) {}

  get message(): MessageData | undefined {
    return this._raw.message;
  }

  get text(): string {
    return partsText(this._raw.message?.content);
  }

  get reasoning(): string {
    return partsReasoning(this._raw.message?.content);
  }

  get media(): Media | null {
    return firstMedia(this._raw.message?.content);
  }

  get data(): O | null {
    return firstData(this._raw.message?.content) as O | null;
  }

  get toolRequests(): ToolRequestPart[] {
    return toolRequestParts(this._raw.message?.content);
  }

  get interrupts(): AgentInterrupt[] {
    return this.toolRequests
      .filter((p) => !!(p as any).metadata?.interrupt)
      .map((p) => new AgentInterruptImpl(p));
  }

  get messages(): MessageData[] {
    return this._messages;
  }

  get finishReason(): AgentFinishReason {
    return (this._raw.finishReason ?? 'unknown') as AgentFinishReason;
  }

  get finishMessage(): string | undefined {
    return this._raw.error?.message;
  }

  get raw(): AgentOutput<State> {
    return this._raw;
  }

  get snapshotId(): string | undefined {
    return this._raw.snapshotId;
  }

  get sessionId(): string | undefined {
    return this._raw.sessionId ?? this._fallbackSessionId?.();
  }

  get state(): State | undefined {
    const fromWire = this._raw.state?.custom as State | undefined;
    // Server-managed agents omit `state` on the wire; fall back to the chat's
    // locally tracked custom state so `res.state === chat.state` as documented.
    return fromWire !== undefined ? fromWire : this._fallbackState?.();
  }

  get artifacts(): Artifact[] {
    return this._raw.artifacts ?? this._raw.state?.artifacts ?? [];
  }

  assertValid(): void {
    if (this.finishReason === 'blocked') {
      throw new Error(
        `Generation blocked${this.finishMessage ? `: ${this.finishMessage}` : ''}.`
      );
    }
    if (!this._raw.message) {
      throw new Error('Agent response has no message.');
    }
  }
}

// ---------------------------------------------------------------------------
// AgentChunk
// ---------------------------------------------------------------------------

class AgentChunkImpl<State = unknown> implements AgentChunk<State> {
  /**
   * The post-patch custom state, set by the {@link AgentChatImpl.sendStream}
   * generator after it applies this chunk's `customPatch`. Left `undefined` on
   * chunks that do not carry a custom-state update.
   */
  private _custom?: State;

  constructor(
    private readonly _raw: AgentStreamChunk,
    private readonly _previousText: string
  ) {}

  /** Internal: records the post-patch custom state this chunk reports. */
  _setCustom(custom: State | undefined): void {
    this._custom = custom;
  }

  private get _content(): Part[] | undefined {
    return this._raw.modelChunk?.content as Part[] | undefined;
  }

  get text(): string {
    return partsText(this._content);
  }

  get reasoning(): string {
    return partsReasoning(this._content);
  }

  get accumulatedText(): string {
    return this._previousText + this.text;
  }

  get toolRequests(): ToolRequestPart[] {
    return toolRequestParts(this._content);
  }

  get data(): unknown {
    return firstData(this._content);
  }

  get media(): Media | null {
    return firstMedia(this._content);
  }

  get artifact(): Artifact | undefined {
    return this._raw.artifact;
  }

  get custom(): State | undefined {
    return this._custom;
  }

  get raw(): AgentStreamChunk {
    return this._raw;
  }
}

// ---------------------------------------------------------------------------
// DetachedTask
// ---------------------------------------------------------------------------

/**
 * Merges transport options: `bound` shallowly overridden by `perCall`.
 *
 * Shallow on purpose, so a per-call `context` replaces the bound one rather
 * than merging into it (merging auth objects would be surprising and easy to
 * get wrong). `undefined` per-call values are skipped so that ex.
 * `{ context: req.ctx }` with `ctx` unset does not silently drop the bound
 * identity.
 */
function mergeOpts<B extends object, P extends object>(
  bound: B | undefined,
  perCall: P | undefined
): (B & Partial<P>) | undefined {
  if (!bound && !perCall) {
    return undefined;
  }
  const defined: Partial<P> = { ...perCall };
  for (const key in defined) {
    if (defined[key] === undefined) {
      delete defined[key];
    }
  }
  return Object.assign({}, bound, defined);
}

class DetachedTaskImpl<
  State = unknown,
  Opts extends object = never,
> implements DetachedTask<State, Opts> {
  constructor(
    readonly snapshotId: string,
    private readonly transport: AgentTransport<Opts>,
    /** Transport options resolved at detach time, reused for every call. */
    private readonly transportOpts?: Opts
  ) {}

  async *poll(opts?: {
    intervalMs?: number;
  }): AsyncIterable<SessionSnapshot<State>> {
    const intervalMs = opts?.intervalMs ?? 1000;
    while (true) {
      const snap = (await this.transport.getSnapshot(
        { snapshotId: this.snapshotId },
        this.transportOpts
      )) as SessionSnapshot<State> | undefined;

      if (snap) {
        yield snap;
        if (isSettled(snap)) {
          return;
        }
      }
      await sleep(intervalMs);
    }
  }

  async wait(
    opts?: WaitForSnapshotOptions<Opts>
  ): Promise<SessionSnapshot<State>> {
    const snap = await waitForSnapshotViaTransport<State, Opts>(
      this.transport,
      this.snapshotId,
      mergeOpts(this.transportOpts, opts)
    );
    if (!snap) {
      throw new Error(`Snapshot ${this.snapshotId} not found.`);
    }
    return snap;
  }

  abort(opts?: Opts): Promise<SessionSnapshot['status'] | undefined> {
    return this.transport.abort(
      this.snapshotId,
      mergeOpts(this.transportOpts, opts)
    );
  }
}

// ---------------------------------------------------------------------------
// AgentChat
// ---------------------------------------------------------------------------

export class AgentChatImpl<
  State = unknown,
  Opts extends object = never,
> implements AgentChat<State, Opts> {
  snapshotId?: string;
  sessionId?: string;
  messages: MessageData[] = [];
  artifacts: Artifact[] = [];

  private clientState?: SessionState<State>;

  constructor(
    private readonly transport: AgentTransport<Opts>,
    private readonly connectInit?: AgentInit<State>,
    /** Transport options bound to this chat (see {@link AgentAPI}). */
    private readonly boundOpts?: Opts
  ) {
    if (connectInit?.snapshotId) {
      this.snapshotId = connectInit.snapshotId;
    }
    if (connectInit?.sessionId) {
      this.sessionId = connectInit.sessionId;
    }
    if (connectInit?.state) {
      this.hydrateFromState(connectInit.state);
    }
  }

  get state(): State | undefined {
    return this.clientState?.custom as State | undefined;
  }

  /** The chat's bound options, overridden by the per-call ones. */
  private resolveOpts(opts?: Opts): Opts | undefined {
    return mergeOpts(this.boundOpts, opts);
  }

  /**
   * Replaces the tracked `clientState`/`messages`/`artifacts` aggregates with
   * (copies of) those carried by a session state.
   */
  private hydrateFromState(state: SessionState<State> | undefined): void {
    this.clientState = state;
    this.messages = state?.messages ? [...state.messages] : [];
    this.artifacts = state?.artifacts ? [...state.artifacts] : [];
    if (state?.sessionId) {
      this.sessionId = state.sessionId;
    }
  }

  /** Loads aggregates from a server snapshot (used by `loadChat`). */
  _loadFromSnapshot(snapshot: SessionSnapshot<State>): void {
    this.snapshotId = snapshot.snapshotId;
    this.hydrateFromState(snapshot.state);
  }

  /**
   * Builds the init for the next turn from tracked aggregates. Always returns
   * an object (never `undefined`) because the agent validates `init` against
   * `AgentInitSchema` - an empty object is the valid "fresh session" init.
   */
  private buildInit(): AgentInit<State> {
    if (this.snapshotId) {
      return { snapshotId: this.snapshotId };
    }
    if (this.clientState) {
      return { state: this.clientState };
    }
    return this.connectInit ?? {};
  }

  /** Applies a completed turn's output to the running aggregates. */
  private applyOutput(raw: AgentOutput<State>): void {
    if (raw.snapshotId !== undefined) {
      this.snapshotId = raw.snapshotId;
    }
    if (raw.sessionId !== undefined) {
      this.sessionId = raw.sessionId;
    }

    if (raw.state !== undefined) {
      this.clientState = raw.state;
    }
    if (raw.state?.messages !== undefined) {
      this.messages = [...raw.state.messages];
    } else if (raw.message) {
      this.messages.push(raw.message);
    }
    if (raw.state?.artifacts !== undefined) {
      this.artifacts = [...raw.state.artifacts];
    } else if (raw.artifacts?.length) {
      for (const a of raw.artifacts) {
        const idx = a.name
          ? this.artifacts.findIndex((x) => x.name === a.name)
          : -1;
        if (idx >= 0) {
          this.artifacts[idx] = a;
        } else {
          this.artifacts.push(a);
        }
      }
    }
  }

  /**
   * Wires an optional external abort signal to a fresh {@link AbortController}
   * and returns it alongside a getter for whether the turn was aborted, and
   * `release`, which unhooks the caller's signal once the turn has settled so
   * a signal reused across turns does not keep every turn's controller alive.
   */
  private setupAbort(opts?: { abortSignal?: AbortSignal }): {
    controller: AbortController;
    isAborted: () => boolean;
    release: () => void;
  } {
    const controller = new AbortController();
    let aborted = false;
    let release = () => {};
    const signal = opts?.abortSignal;
    if (signal) {
      if (signal.aborted) {
        controller.abort();
        aborted = true;
      } else {
        const onAbort = () => {
          aborted = true;
          controller.abort();
        };
        signal.addEventListener('abort', onAbort, { once: true });
        release = () => signal.removeEventListener('abort', onAbort);
      }
    }
    return {
      controller,
      isAborted: () => aborted || controller.signal.aborted,
      release,
    };
  }

  /**
   * Resolves a turn's raw `output` into an {@link AgentResponse}, applying it to
   * the running aggregates and throwing an {@link AgentError} on a failed turn.
   * Aborted turns resolve to a synthetic `aborted` response. Shared by both
   * {@link send} and {@link sendStream}.
   */
  private buildResponse(
    output: Promise<AgentOutput>,
    isAborted: () => boolean,
    messageCountBeforeTurn: number,
    snapshotIdBeforeTurn: string | undefined,
    turnEnd: Promise<TurnEnd | undefined>
  ): Promise<AgentResponse<State>> {
    return (async (): Promise<AgentResponse<State>> => {
      let raw: AgentOutput<State>;
      try {
        raw = (await output) as AgentOutput<State>;
      } catch (e) {
        if (isAborted()) {
          raw = { finishReason: 'aborted' as AgentFinishReason };
        } else {
          throw this.toAgentError(e);
        }
      }
      // A failed/aborted turn that returns no authoritative messages leaves the
      // eagerly-pushed user message (see `sendStream`) orphaned in `this.messages`
      // with no reply. Roll it back so it isn't re-sent on the next turn, unless
      // the turn committed: a server-managed turn that advanced the snapshot
      // persisted the message as part of its resume point, and the next turn
      // continues from it. When the turn returns authoritative `state.messages`,
      // `applyOutput` replaces the array wholesale, so this rollback is a no-op.
      const terminal =
        raw.finishReason === 'failed' || raw.finishReason === 'aborted';
      let committed =
        raw.snapshotId !== undefined && raw.snapshotId !== snapshotIdBeforeTurn;
      if (terminal && committed && snapshotIdBeforeTurn === undefined) {
        // The resume point is a row this chat had no baseline for (a chat
        // opened on a `sessionId`), so it may be the previous turn's row
        // rather than this one's. The turn-end chunk settles it: a committed
        // turn names its snapshot there and a rolled-back one names none.
        const end = await turnEnd;
        if (end) {
          committed = end.snapshotId !== undefined;
        }
      }
      if (
        terminal &&
        raw.state?.messages === undefined &&
        !raw.message &&
        !committed
      ) {
        this.messages.length = messageCountBeforeTurn;
      }
      this.applyOutput(raw);
      const response = new AgentResponseImpl<State>(
        raw,
        [...this.messages],
        () => this.state,
        () => this.sessionId
      );
      if (raw.finishReason === 'failed') {
        throw new AgentError<State>({
          message: raw.error?.message ?? 'Agent turn failed.',
          status: raw.error?.status ?? 'UNKNOWN',
          details: raw.error?.details,
          state: raw.state?.custom as State | undefined,
          snapshotId: raw.snapshotId,
          response,
        });
      }
      return response;
    })();
  }

  async send(
    input: string | AgentInput,
    opts?: AgentTurnOptions<Opts>
  ): Promise<AgentResponse<State>> {
    // `send()` is a non-streaming veneer over the streaming path: we run the
    // turn via `sendStream` and drain its stream internally before resolving.
    //
    // Draining matters for server-managed agents (with a store): they do not
    // return custom `state` on the wire (only a `snapshotId`); the chat's
    // tracked custom state is kept live by applying the streamed `customPatch`
    // chunks. A non-streaming path would skip those chunks and leave
    // `chat.state` (and the `res.state` fallback) stale after a `send()`.
    // Consuming the stream here keeps `send()` and `sendStream()` consistent.
    // Client-managed agents are unaffected (they round-trip full state on the
    // wire either way).
    const turn = this.sendStream(input, opts);
    // Drain the stream so custom-state patches are applied to the chat.
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    for await (const _ of turn.stream) {
      // no-op: side effects (custom-state patches) happen as we iterate.
    }
    return turn.response;
  }

  sendStream(
    input: string | AgentInput,
    opts?: AgentTurnOptions<Opts>
  ): AgentTurn<State> {
    const agentInput = toAgentInput(input);

    // Bail before pushing the message or dispatching the turn if the caller's
    // signal is already aborted: there's no point starting work, and we must
    // not leave an orphaned user message in `this.messages`.
    if (opts?.abortSignal?.aborted) {
      const aborted = (async (): Promise<AgentResponse<State>> => {
        return new AgentResponseImpl<State>(
          { finishReason: 'aborted' as AgentFinishReason },
          [...this.messages],
          () => this.state,
          () => this.sessionId
        );
      })();
      aborted.catch(() => {});
      return {
        stream: (async function* (): AsyncIterable<AgentChunk<State>> {})(),
        response: aborted as Promise<AgentResponse<State, unknown>>,
        abort() {},
      };
    }

    // Remember the message count so a failed/aborted turn that returns no
    // authoritative messages can roll back the eager push below (see
    // `buildResponse`). Note: turns are assumed single-flight - this client
    // does not guard against overlapping `send`/`sendStream` calls on the same
    // chat (they would race on `messages`/`snapshotId`/`clientState`).
    const messageCountBeforeTurn = this.messages.length;
    const snapshotIdBeforeTurn = this.snapshotId;
    if (agentInput.message) {
      this.messages.push(agentInput.message);
    }
    const init = this.buildInit();

    const { controller, isAborted, release } = this.setupAbort(opts);

    // Transport-specific options (bound + per-call) ride along untouched; the
    // caller's `abortSignal` is replaced by the controller wired to it above.
    const turnOpts: AgentTurnOptions<Opts> & { abortSignal: AbortSignal } =
      Object.assign({}, mergeOpts(this.boundOpts, opts), {
        abortSignal: controller.signal,
      });
    const { stream: rawStream, output } = this.transport.runTurn(
      agentInput,
      init,
      turnOpts
    );
    output.then(release, release);

    // The transport's stream is drained eagerly into the queue the turn's
    // stream reads from, so what it carried is known whether or not the
    // caller reads it: `buildResponse` may need the turn-end chunk to tell a
    // committed failed turn from a rolled-back one. `turnEnd` resolves with
    // the last one the stream carried once it has been drained.
    const queue = new ChunkQueue<AgentStreamChunk>();
    const turnEnd = (async () => {
      let end: TurnEnd | undefined;
      try {
        for await (const raw of rawStream) {
          if (raw.turnEnd) end = raw.turnEnd;
          queue.push(raw);
        }
        queue.close();
      } catch (e) {
        queue.fail(e);
      }
      return end;
    })();

    const responsePromise = this.buildResponse(
      output,
      isAborted,
      messageCountBeforeTurn,
      snapshotIdBeforeTurn,
      turnEnd
    );
    // Avoid unhandled-rejection warnings when only the stream is consumed.
    responsePromise.catch(() => {});

    const self = this;
    const stream = (async function* (): AsyncIterable<AgentChunk<State>> {
      let previousText = '';
      try {
        for await (const raw of queue) {
          const chunk = new AgentChunkImpl<State>(raw, previousText);
          previousText = chunk.accumulatedText;
          // Keep the locally tracked custom state live mid-stream by applying
          // each streamed JSON Patch to it, then surface the resulting
          // post-patch custom state on the chunk as `chunk.custom` so consumers
          // get an explicit change notification (with a fresh object reference
          // for `===`-based change detection). The first patch of a turn is a
          // whole-document replace that re-bases us onto the server baseline.
          if (raw.customPatch) {
            self.applyCustomPatch(raw.customPatch);
            chunk._setCustom(self.state);
          }
          yield chunk;
        }
      } catch (e) {
        if (!isAborted()) {
          // Surface a failed turn / transport error as an AgentError.
          await responsePromise;
          throw self.toAgentError(e);
        }
      }
      // Re-surface a failed turn (which resolves the wire, but rejects here).
      await responsePromise;
    })();

    return {
      stream,
      response: responsePromise as Promise<AgentResponse<State, unknown>>,
      abort() {
        controller.abort();
      },
    };
  }

  resume(
    resume: AgentInput['resume'],
    opts?: AgentTurnOptions<Opts>
  ): Promise<AgentResponse<State>> {
    return this.send({ resume }, opts);
  }

  resumeStream(
    resume: AgentInput['resume'],
    opts?: AgentTurnOptions<Opts>
  ): AgentTurn<State> {
    return this.sendStream({ resume }, opts);
  }

  /**
   * Applies a streamed RFC 6902 JSON Patch to the locally tracked custom
   * state, keeping {@link state} live as the turn streams. The first patch of
   * a turn is a whole-document replace (rooted at `""`) that re-bases the
   * client onto the server's current baseline.
   *
   * Transport requirement: `customPatch` chunks carry no sequence number and
   * are applied positionally, so the transport MUST deliver them in order with
   * no loss. The in-order SSE channel used today satisfies this; a lossy or
   * reordering transport would yield silently-wrong state (each turn does begin
   * with a whole-document replace, so corruption cannot persist past a turn
   * boundary).
   */
  private applyCustomPatch(patch: JsonPatch): void {
    const current = this.clientState?.custom;
    const next = applyPatch(current, patch) as State;
    if (this.clientState) {
      this.clientState = { ...this.clientState, custom: next };
    } else {
      this.clientState = { custom: next } as SessionState<State>;
    }
  }

  async detach(
    input: string | AgentInput,
    opts?: Opts
  ): Promise<DetachedTask<State, Opts>> {
    const agentInput: AgentInput = { ...toAgentInput(input), detach: true };
    if (agentInput.message) {
      this.messages.push(agentInput.message);
    }
    const init = this.buildInit();
    const controller = new AbortController();
    const resolved = this.resolveOpts(opts);
    const turnOpts: AgentTurnOptions<Opts> & { abortSignal: AbortSignal } =
      Object.assign({}, resolved, { abortSignal: controller.signal });
    const { output } = this.transport.runTurn(agentInput, init, turnOpts);
    const raw = (await output) as AgentOutput<State>;
    this.applyOutput(raw);
    if (!raw.snapshotId) {
      throw new Error('detach did not return a snapshotId.');
    }
    return new DetachedTaskImpl<State, Opts>(
      raw.snapshotId,
      this.transport,
      resolved
    );
  }

  async abort(opts?: Opts): Promise<SessionSnapshot['status'] | undefined> {
    if (!this.snapshotId) {
      return undefined;
    }
    return this.transport.abort(this.snapshotId, this.resolveOpts(opts));
  }

  private toAgentError(e: unknown): AgentError<State> {
    if (e instanceof AgentError) {
      return e;
    }
    let status: string;
    let message: string;
    if (e instanceof GenkitError) {
      // `originalMessage` is the message without the `STATUS: ` prefix.
      status = e.status;
      message = e.originalMessage;
    } else {
      // Other errors may still name a status as a `STATUS: message` prefix.
      message = e instanceof Error ? e.message : String(e);
      const match = /^([A-Z_]+):/.exec(message);
      status = match ? match[1] : 'UNKNOWN';
    }
    const raw: AgentOutput<State> = {
      finishReason: 'failed' as AgentFinishReason,
      error: { status, message },
    };
    const response = new AgentResponseImpl<State>(
      raw,
      [...this.messages],
      () => this.clientState?.custom as State | undefined,
      () => this.sessionId
    );
    return new AgentError<State>({
      message,
      status,
      details: e,
      state: this.clientState?.custom as State | undefined,
      snapshotId: this.snapshotId,
      response,
    });
  }
}

// ---------------------------------------------------------------------------
// createAgentAPI - builds the AgentAPI surface over any transport.
// ---------------------------------------------------------------------------

/**
 * Composes the {@link AgentAPI} surface (`chat`/`loadChat`/`getSnapshot`/
 * `waitForSnapshot`/`abort`) over a {@link AgentTransport}. Shared by the
 * in-process server agent, the HTTP `remoteAgent`, and any custom transport.
 *
 * When passing type arguments, pass both: `createAgentAPI<MyState>(t)` resets
 * `Opts` to `never` (TypeScript does not infer the remaining ones), which
 * rejects the transport's options.
 *
 * ```ts
 * const agent = createAgentAPI<MyState, MyOpts>(myTransport);
 * const chat = agent.chat({}, { traceId: 'abc' });
 * ```
 */
export function createAgentAPI<State = unknown, Opts extends object = never>(
  transport: AgentTransport<Opts>
): AgentAPI<State, Opts> {
  return {
    chat(init?: AgentInit<State>, opts?: Opts): AgentChat<State, Opts> {
      return new AgentChatImpl<State, Opts>(transport, init, opts);
    },

    async loadChat(
      lookup: SnapshotLookup,
      opts?: Opts
    ): Promise<AgentChat<State, Opts>> {
      const snapshot = (await transport.getSnapshot(lookup, opts)) as
        SessionSnapshot<State> | undefined;
      if (!snapshot) {
        const id =
          'snapshotId' in lookup
            ? lookup.snapshotId
            : `session ${lookup.sessionId}`;
        throw new Error(`Snapshot ${id} not found.`);
      }
      const chat = new AgentChatImpl<State, Opts>(transport, undefined, opts);
      chat._loadFromSnapshot(snapshot);
      return chat;
    },

    getSnapshot(
      lookup: string | SnapshotLookup,
      opts?: Opts
    ): Promise<SessionSnapshot<State> | undefined> {
      const normalized: SnapshotLookup =
        typeof lookup === 'string' ? { snapshotId: lookup } : lookup;
      return transport.getSnapshot(normalized, opts) as Promise<
        SessionSnapshot<State> | undefined
      >;
    },

    waitForSnapshot(
      snapshotId: string,
      opts?: WaitForSnapshotOptions<Opts>
    ): Promise<SessionSnapshot<State> | undefined> {
      return waitForSnapshotViaTransport<State, Opts>(
        transport,
        snapshotId,
        opts
      );
    },

    abort(
      snapshotId: string,
      opts?: Opts
    ): Promise<SessionSnapshot['status'] | undefined> {
      return transport.abort(snapshotId, opts);
    },
  };
}
