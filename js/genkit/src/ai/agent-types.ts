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

//
// IMPORTANT: Please keep schema/type definitions in sync with
//   genkit-tools/common/src/types/agent.ts
//
// This file is the single home for the agent/session wire schemas (and their
// types) shared between the JS runtime and the canonical tools definitions. It
// mirrors the order and shape of the tools file so the two stay easy to diff.
//
// Two intentional differences from the tools file:
//
//   1. The runtime variants of `SessionState`, `SessionSnapshot`, `AgentInit`,
//      and `AgentOutput` are generic interfaces (`<S>`) so callers can type the
//      custom session state, rather than the tools file's non-generic
//      `z.infer` aliases.
//   2. The structured error shape (`RuntimeErrorSchema`) lives in
//      ./model-types.ts, where a model response carries it too, and is
//      re-exported here.
//

import { wireObject, z } from '../core/index.js';
import {
  GenerationUsageSchema,
  MessageSchema,
  ModelResponseChunkSchema,
  PartSchema,
  RuntimeErrorSchema,
  type GenerationUsage,
  type MessageData,
  type RuntimeError,
} from './model-types.js';
import { ToolRequestPartSchema, ToolResponsePartSchema } from './parts.js';

export { RuntimeErrorSchema, type RuntimeError } from './model-types.js';

/**
 * Schema for tracking persistent artifacts generated during a session turn.
 */
export const ArtifactSchema = wireObject({
  /** Name identifies the artifact (e.g., "generated_code.go", "diagram.png"). */
  name: z.string().optional(),
  /** Parts contains the artifact content (text, media, etc.). */
  parts: z.array(PartSchema),
  /** Metadata contains additional artifact-specific data. */
  metadata: z.record(z.string(), z.any()).optional(),
});

/**
 * Artifact generated during a session turn.
 */
export type Artifact = z.infer<typeof ArtifactSchema>;

/**
 * Schema for a snapshot's lifecycle status.
 *
 * - `pending`: a detached invocation is still processing the queued inputs.
 *   The snapshot's state is empty until the background work finishes, at
 *   which point it is rewritten with the cumulative final state and a
 *   terminal status.
 * - `aborting`: the `abort` companion action stopped a detached invocation
 *   and its worker is winding down toward the write that stamps the state
 *   on the row. Not terminal and not yet resumable: the worker keeps
 *   refreshing `heartbeatAt` while it drains, and the row settles as
 *   `aborted`.
 * - `completed`: the snapshot captures a settled state.
 * - `aborted`: the caller stopped the invocation: an attached caller aborted
 *   the signal it passed, a detached one called the `abort` companion action,
 *   or the run reached a limit the caller set, such as a prompt agent's
 *   `maxTurns`. Its `error`, when the stopped
 *   turn recorded one, says what stopped it, and its state is what the run
 *   committed before the stop: the turn in flight rolled back unless it
 *   committed. Resume is permitted, as for `failed`.
 * - `failed`: a turn ended with an error. The snapshot's `error` field
 *   describes the failure, and its state is what the turn committed before
 *   it: the conversation trimmed back to the last completed tool round.
 *   Resume is permitted, so whether the failure is worth another attempt is
 *   the client's decision, taken from `error.status`.
 * - `expired`: a `pending` or `aborting` snapshot whose detached background
 *   worker is presumed dead because its heartbeat went stale. Computed on
 *   read from a stale `heartbeatAt`; never persisted (the dead worker can no
 *   longer write a terminal status itself).
 */
export const SnapshotStatusSchema = z.enum([
  'pending',
  'aborting',
  'completed',
  'aborted',
  'failed',
  'expired',
]);

/**
 * Lifecycle status of a session snapshot.
 */
export type SnapshotStatus = z.infer<typeof SnapshotStatusSchema>;

/**
 * Reason an agent turn (or whole invocation) finished.
 *
 * The first group mirrors the model-level `FinishReason` so a turn backed by a
 * single `generate` call can forward its reason verbatim. The remaining values
 * are agent-specific outcomes with no `generate`-level equivalent: `aborted`
 * (the caller stopped the turn or invocation, including by a limit it set,
 * such as `maxTurns`), `detached` (the turn was moved to the
 * background), and `failed` (the turn ended in an error).
 */
export const AgentFinishReasonSchema = z.enum([
  // Mirror of generate's FinishReason:
  'stop',
  'length',
  'blocked',
  'interrupted',
  'other',
  'unknown',
  // Agent-specific additions:
  'aborted',
  'detached',
  'failed',
]);

/**
 * Reason an agent turn (or whole invocation) finished.
 */
export type AgentFinishReason = z.infer<typeof AgentFinishReasonSchema>;

/**
 * Schema for session execution state.
 */
export const SessionStateSchema = wireObject({
  sessionId: z.string().optional(),
  messages: z.array(MessageSchema).optional(),
  custom: z.any().optional(),
  artifacts: z.array(ArtifactSchema).optional(),
  /**
   * Usage of the agent's own model calls across the session, summed field
   * by field. Framework-owned. It is a ledger and never rolls back: a failed
   * turn's spend stays even when its messages do not. Excludes subagents,
   * which report usage in their own sessions.
   */
  usage: GenerationUsageSchema.optional(),
});

/**
 * State persisted for a session across turns.
 *
 * Runtime variant of {@link SessionStateSchema}, generic over the custom state
 * type `S` so callers can type `custom`.
 */
export interface SessionState<S = unknown> {
  sessionId?: string;
  messages?: MessageData[];
  custom?: S;
  artifacts?: Artifact[];
  /**
   * Usage of the agent's own model calls across the session, summed field
   * by field. Framework-owned. It is a ledger and never rolls back: a failed
   * turn's spend stays even when its messages do not. Excludes subagents,
   * which report usage in their own sessions.
   */
  usage?: GenerationUsage;
}

/**
 * Schema for agent input messages and commands.
 *
 * An input with neither `message` nor `resume` continues the conversation
 * from where it stands, which is how a failed turn is re-attempted: resume
 * the `failed` snapshot, send an empty input, and the agent runs the turn
 * again on the messages it committed. It is rejected on a conversation with
 * no messages to continue.
 */
export const AgentInputSchema = wireObject({
  /** User's input message for this turn. */
  message: MessageSchema.optional(),
  /** Options for resuming an interrupted generation. */
  resume: wireObject({
    respond: z.array(ToolResponsePartSchema).optional(),
    restart: z.array(ToolRequestPartSchema).optional(),
  }).optional(),
  detach: z.boolean().optional(),
});

/**
 * Input received by an agent turn.
 */
export type AgentInput = z.infer<typeof AgentInputSchema>;

/**
 * Schema for initializing an agent turn.
 */
export const AgentInitSchema = wireObject({
  snapshotId: z.string().optional(),
  sessionId: z.string().optional(),
  state: SessionStateSchema.optional(),
});

/**
 * Initialization options for an agent turn.
 *
 * For server-managed agents (with a `store`) provide a `snapshotId` (resume an
 * exact snapshot, required for branching/snapshotting clients) and/or a
 * `sessionId` (resume the session's latest snapshot - the simple case used by
 * `useChat`-style clients). When both are provided, `snapshotId` selects the
 * snapshot to resume and `sessionId` acts as an ownership guard: the snapshot
 * must belong to that session. A `failed` or `aborted` snapshot resumes with
 * what its run committed; a `pending` or `aborting` one is rejected while
 * its detached invocation is still writing to it. For client-managed agents (no store) provide the
 * full `state`.
 *
 * Runtime variant of {@link AgentInitSchema}, generic over the custom state
 * type `S`.
 */
export interface AgentInit<S = unknown> {
  snapshotId?: string;
  sessionId?: string;
  state?: SessionState<S>;
}

/**
 * Schema for final results of an agent execution.
 */
export const AgentResultSchema = wireObject({
  message: MessageSchema.optional(),
  artifacts: z.array(ArtifactSchema).optional(),
  /** The reason the whole invocation finished (e.g. `stop`, `interrupted`). */
  finishReason: AgentFinishReasonSchema.optional(),
});

/**
 * Result returned upon completing an agent execution.
 */
export type AgentResult = z.infer<typeof AgentResultSchema>;

/**
 * Schema for output returned at turn completion.
 */
export const AgentOutputSchema = wireObject({
  /**
   * ID of the session this invocation belongs to, assigned by the framework
   * when the invocation starts.
   */
  sessionId: z.string().optional(),
  snapshotId: z.string().optional(),
  state: SessionStateSchema.optional(),
  message: MessageSchema.optional(),
  artifacts: z.array(ArtifactSchema).optional(),
  /** The reason the invocation finished (e.g. `stop`, `interrupted`). */
  finishReason: AgentFinishReasonSchema.optional(),
  /**
   * Present when `finishReason` is `failed` or `aborted`. Carries the original
   * error details (RuntimeError shape; the runtime resolves gracefully instead
   * of throwing): what broke, or what stopped the run. The accompanying
   * `state`/`snapshotId` hold the resume point: what the turn committed, or
   * the last committed turn's state when the turn ended before committing
   * anything.
   */
  error: RuntimeErrorSchema.optional(),
  /**
   * Usage of the agent's own model calls during this invocation, summed
   * field by field, failed turns included. Excludes subagents. Omitted when
   * `finishReason` is `detached`, since the work continues.
   */
  usage: GenerationUsageSchema.optional(),
});

/**
 * Output returned at turn completion.
 *
 * Runtime variant of {@link AgentOutputSchema}, generic over the custom state
 * type `S`.
 */
export interface AgentOutput<S = unknown> {
  sessionId?: string;
  artifacts?: Artifact[];
  message?: MessageData;
  /**
   * ID of the most recent turn-end snapshot for this invocation. Empty when
   * no store is configured, or when nothing has been committed yet: a
   * first-turn failure that rolled back on a fresh session. On a resumed
   * session whose first turn rolls back it is the resumed snapshot's id. When
   * `finishReason` is `detached` it is the pending detach snapshot. When
   * `failed` or `aborted`, it is the resume point: the turn's own snapshot
   * when the turn committed anything, otherwise the last committed turn's
   * snapshot.
   */
  snapshotId?: string;
  /**
   * Final conversation state (only when client-managed). When `finishReason`
   * is `failed` or `aborted`, this is the resume point: what the turn
   * committed, or the last committed turn's state when the turn ended before
   * committing anything.
   */
  state?: SessionState<S>;
  finishReason?: AgentFinishReason;
  /**
   * Present when `finishReason` is `failed` or `aborted`. Carries the original
   * error details (RuntimeError shape): what broke, or what stopped the run;
   * `state`/`snapshotId` hold the resume point.
   */
  error?: RuntimeError;
  /**
   * Usage of the agent's own model calls during this invocation, summed
   * field by field, failed turns included. Excludes subagents. Omitted when
   * `finishReason` is `detached`, since the work continues.
   */
  usage?: GenerationUsage;
}

/**
 * Schema identifying a turn termination event.
 */
export const TurnEndSchema = wireObject({
  /**
   * ID of the snapshot persisted at the end of this turn, whether it
   * succeeded or failed. Empty if no snapshot was written (no store
   * configured, a turn that failed before committing anything, or snapshots
   * were suspended after detach).
   */
  snapshotId: z.string().optional(),
  /** The reason this turn finished (e.g. `stop`, `interrupted`). */
  finishReason: AgentFinishReasonSchema.optional(),
  /**
   * Usage of the agent's own model calls during this turn, summed field by
   * field, whether the turn succeeded or failed. Excludes subagents.
   */
  usage: GenerationUsageSchema.optional(),
});

/**
 * Identifies a turn termination event.
 */
export type TurnEnd = z.infer<typeof TurnEndSchema>;

/**
 * Schema for the operation kind of a JSON Patch operation (RFC 6902).
 */
export const JsonPatchOpSchema = z.enum([
  'add',
  'remove',
  'replace',
  'move',
  'copy',
  'test',
]);

/**
 * Operation kind of a JSON Patch (RFC 6902) operation.
 */
export type JsonPatchOp = z.infer<typeof JsonPatchOpSchema>;

/**
 * Schema for a single RFC 6902 (JSON Patch) operation.
 */
export const JsonPatchOperationSchema = wireObject({
  op: JsonPatchOpSchema,
  /** A JSON Pointer (RFC 6901) to the target location, e.g. `"/agentStatus"`. */
  path: z.string(),
  /** Source pointer; required for `move` and `copy`. */
  from: z.string().optional(),
  /** New value; required for `add`, `replace`, and `test`. */
  value: z.any().optional(),
});

/**
 * Schema for an RFC 6902 JSON Patch: an ordered list of operations.
 */
export const JsonPatchSchema = z.array(JsonPatchOperationSchema);

/**
 * Schema for stream chunks emitted during agent execution.
 */
export const AgentStreamChunkSchema = wireObject({
  modelChunk: ModelResponseChunkSchema.optional(),
  /**
   * An RFC 6902 JSON Patch describing a delta applied to the session's
   * `custom` state. The runtime auto-emits these whenever custom state is
   * mutated during a turn; clients apply them to keep their tracked custom
   * state live mid-stream.
   */
  customPatch: JsonPatchSchema.optional(),
  artifact: ArtifactSchema.optional(),
  turnEnd: TurnEndSchema.optional(),
});

/**
 * Streamed chunk emitted during agent execution.
 */
export type AgentStreamChunk = z.infer<typeof AgentStreamChunkSchema>;

/**
 * Zod schema mirroring {@link SessionSnapshot}. Used as the output schema for
 * the `getSnapshot` companion action so the snapshot shape is discoverable in
 * the registry (rather than an opaque `z.any()`).
 */
export const SessionSnapshotSchema = wireObject({
  snapshotId: z.string(),
  sessionId: z.string().optional(),
  parentId: z.string().optional(),
  createdAt: z.string(),
  updatedAt: z.string().optional(),
  heartbeatAt: z.string().optional(),
  status: SnapshotStatusSchema.optional(),
  finishReason: AgentFinishReasonSchema.optional(),
  error: RuntimeErrorSchema.optional(),
  state: SessionStateSchema.optional(),
});

/**
 * Saved snapshot of a session's state at a given event point.
 *
 * Runtime variant of {@link SessionSnapshotSchema}, generic over the custom
 * state type `S`.
 */
export interface SessionSnapshot<S = unknown> {
  snapshotId: string;

  /**
   * ID of the session this snapshot belongs to. Assigned by the agent
   * framework when the conversation's first invocation starts and stamped on
   * every later snapshot in the chain, including across resumed invocations.
   * Stores preserve it across rewrites; rows written without one (data from
   * before session IDs existed) belong to no session.
   */
  sessionId?: string;

  /**
   * ID of the previous snapshot in this timeline. Informational lineage (for
   * debugging and UI history trees); plays no part in resolving a session's
   * latest snapshot.
   */
  parentId?: string;
  createdAt: string;
  /** When the snapshot was last written (RFC 3339). Equals `createdAt` until rewritten. */
  updatedAt?: string;

  /**
   * Heartbeat timestamp (RFC 3339) refreshed periodically while a detached
   * (background) turn is in flight. Used to detect a dead background worker:
   * if a `pending` snapshot's heartbeat goes stale (older than the configured
   * timeout), reads surface its status as `expired` (the dead process can no
   * longer persist a terminal status itself).
   */
  heartbeatAt?: string;
  status?: SnapshotStatus;

  /**
   * Semantic reason the turn/invocation finished (e.g. `interrupted`,
   * `stop`). Distinct from `status`, which tracks the persistence lifecycle.
   */
  finishReason?: AgentFinishReason;

  /**
   * Structured failure information (RuntimeError shape). `status` is the
   * canonical error category (e.g. `INTERNAL`, `FAILED_PRECONDITION`).
   */
  error?: RuntimeError;

  /**
   * Conversation state captured at this point. Empty on a pending snapshot
   * (the live state is not yet committed); populated on terminal snapshots
   * with the cumulative final state.
   */
  state?: SessionState<S>;
}

/**
 * Schema for the input of an agent's `getSnapshot` companion action. Provide
 * exactly one of `snapshotId` or `sessionId`. The `waitForSnapshot` companion
 * action takes the same request but requires `snapshotId`, and ignores
 * `metadataOnly`: a settled snapshot is what a wait is for.
 */
export const GetSnapshotRequestSchema = wireObject({
  snapshotId: z.string().optional(),
  sessionId: z.string().optional(),
  /**
   * Returns the snapshot's metadata only: status, finish reason, parent,
   * session, timestamps, and error, with no state. The read is shaped exactly
   * as a full read (status defaulting and heartbeat expiry need only the
   * metadata), and a store that can read a row without loading its state
   * does so. For callers that dispatch on where a task stands, this skips
   * loading and serializing a potentially large conversation history.
   */
  metadataOnly: z.boolean().optional(),
});

/**
 * Input identifying which snapshot to fetch.
 */
export type GetSnapshotRequest = z.infer<typeof GetSnapshotRequestSchema>;

/**
 * Schema for the input of the `abort` companion action.
 */
export const AgentAbortRequestSchema = wireObject({
  snapshotId: z.string(),
});

/**
 * Input identifying which snapshot's invocation to abort.
 */
export type AgentAbortRequest = z.infer<typeof AgentAbortRequestSchema>;

/**
 * Schema for the output of the `abort` companion action.
 */
export const AgentAbortResponseSchema = wireObject({
  snapshotId: z.string(),
  status: SnapshotStatusSchema.optional(),
});

/**
 * Result of an abort attempt.
 */
export type AgentAbortResponse = z.infer<typeof AgentAbortResponseSchema>;

/**
 * Schema for who owns session state for an agent.
 *
 * - `server`: a session store is configured and snapshots are persisted
 *   server-side.
 * - `client`: no store; state flows through the agent's invocation init and
 *   output payloads.
 */
export const AgentStateManagementSchema = z.enum(['server', 'client']);

/**
 * Who owns session state for an agent.
 */
export type AgentStateManagement = z.infer<typeof AgentStateManagementSchema>;

/**
 * Schema for the agent capability metadata placed under `metadata.agent` on an
 * agent's action descriptor. Lets the Dev UI and other reflective callers
 * render the right surface (e.g. hide the Abort button when the configured
 * store doesn't support it) without round-tripping through the reflection API.
 */
export const AgentMetadataSchema = wireObject({
  /** Who owns session state for this agent. */
  stateManagement: AgentStateManagementSchema,
  /**
   * Whether the agent's invocations can be aborted. True only when the
   * configured store implements the abort lifecycle.
   */
  abortable: z.boolean(),
  /**
   * JSON schema for the agent's custom session state (the `custom` field of
   * `SessionState`), inferred from the agent's state type. Omitted when the
   * state type carries no schema to infer.
   */
  stateSchema: z.record(z.string(), z.any()).optional(),
});

/**
 * Agent capability metadata placed under `metadata.agent`.
 */
export type AgentMetadata = z.infer<typeof AgentMetadataSchema>;
