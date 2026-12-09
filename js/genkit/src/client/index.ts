/**
 * @license
 *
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

/**
 * A simple, browser-safe client library for remotely running/streaming deployed Genkit flows.
 *
 * ```ts
 * import { runFlow, streamFlow } from 'genkit/beta/client';
 *
 * const response = await runFlow({
 *   url: 'https://my-flow-deployed-url',
 *   input: 'foo',
 * });
 *
 * const response = streamFlow({
 *   url: 'https://my-flow-deployed-url',
 *   input: 'foo',
 * });
 * for await (const chunk of response.stream) {
 *   console.log(chunk);
 * }
 * console.log(await response.output);
 * ```
 *
 * @module beta/client
 */
export {
  AgentError,
  applyPatch,
  createAgentAPI,
  remoteAgent,
  remoteAgentTransport,
  type AgentAPI,
  type AgentChat,
  type AgentChunk,
  type AgentInterrupt,
  type AgentResponse,
  type AgentTransport,
  type AgentTurn,
  type AgentTurnOptions,
  type DetachedTask,
  type JsonPatch,
  type RemoteAgentOptions,
  type SnapshotLookup,
  type WaitForSnapshotOptions,
} from './agent.js';

export {
  GenkitError,
  type ErrorResponseMetadata,
  type StatusName,
} from '../core/error.js';
export { runFlow, streamFlow } from './client.js';
export type {
  AgentFinishReason,
  AgentInit,
  AgentInput,
  AgentOutput,
  AgentStreamChunk,
  Artifact,
  GenerationUsage,
  MessageData,
  Part,
  SessionSnapshot,
  SessionState,
  ToolRequestPart,
  ToolResponsePart,
} from './types.js';
