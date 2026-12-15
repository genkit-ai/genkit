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

import type { Action } from '@genkit-ai/tools-common';
import { isRecord } from '@genkit-ai/tools-common/utils';

export const ACTION_LIST_JSON_FIELDS = [
  'key',
  'type',
  'name',
  'description',
] as const;

export const ACTION_VIEW_JSON_FIELDS = [
  'key',
  'type',
  'name',
  'description',
  'inputSchema',
  'outputSchema',
  'metadata',
] as const;

export const ACTION_RUN_JSON_FIELDS = ['result', 'traceId'] as const;

/** Parsed components of a Genkit action key (e.g. `/flow/myFlow` or `/model/googleai/gemini-4-hydrogen`). */
export interface ParsedActionKey {
  type: string;
  name: string;
}

/** Concise summary of a registered action for list views and JSON output. */
export interface ActionSummary {
  key: string;
  type: string;
  name: string;
  description?: string;
}

/** Detailed representation of a registered action for view commands and JSON output. */
export interface ActionDetail extends ActionSummary {
  inputSchema?: Record<string, unknown>;
  outputSchema?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
}

/**
 * Splits a Genkit action key (`/<type>/<name>`) into its action type and name.
 * Preserves slashes inside `<name>` (e.g. `/model/googleai/gemini-4-hydrogen`).
 */
export function parseActionKey(key: string): ParsedActionKey {
  const match = /^\/([^/]+)\/(.+)$/.exec(key);
  if (!match) {
    return { type: '', name: key };
  }
  return { type: match[1], name: match[2] };
}

/**
 * Ensures an action key has a leading `/` (e.g. `flow/myFlow` -> `/flow/myFlow`).
 */
export function normalizeActionKey(key: string): string {
  return key.startsWith('/') ? key : `/${key}`;
}

/**
 * Action type aliases matching Dev UI grouping: filtering by a canonical type
 * includes its newer/variant action type, while explicit variant types still
 * match strictly.
 */
const ACTION_TYPE_ALIASES: Readonly<Record<string, readonly string[]>> = {
  tool: ['tool', 'tool.v2'],
  prompt: ['prompt', 'executable-prompt'],
  model: ['model', 'background-model'],
};

/**
 * Builds the ordered list of candidate action keys to check for a short
 * resource name or already-prefixed key, expanding `actionType` through
 * `ACTION_TYPE_ALIASES` (e.g. `model` -> `['/model/<name>', '/background-model/<name>']`).
 */
export function resolveActionCandidateKeys(
  nameOrKey: string,
  actionType: string
): string[] {
  const stripped = nameOrKey.startsWith('/') ? nameOrKey.slice(1) : nameOrKey;
  const prefixes = Object.hasOwn(ACTION_TYPE_ALIASES, actionType)
    ? ACTION_TYPE_ALIASES[actionType]
    : [actionType];
  if (prefixes.some((prefix) => stripped.startsWith(`${prefix}/`))) {
    return [`/${stripped}`];
  }
  return prefixes.map((prefix) => `/${prefix}/${stripped}`);
}

/**
 * Resolves a short resource name or already-prefixed key into a canonical
 * `/<actionType>/<name>` action key, preserving already-prefixed variant keys
 * belonging to `actionType` (e.g. `background-model` under `model`, `tool.v2`
 * under `tool`, `executable-prompt` under `prompt`).
 */
export function resolveActionKey(
  nameOrKey: string,
  actionType: string
): string {
  return resolveActionCandidateKeys(nameOrKey, actionType)[0];
}

/**
 * Versioned action pairs `[legacyType, newerType]` that can be double-registered
 * for the same action name; matches Dev UI's `resolveVersionedActions` by
 * preferring the newer key when both exist.
 */
const VERSIONED_ACTION_TYPE_PAIRS: readonly (readonly [string, string])[] = [
  ['tool', 'tool.v2'],
  ['prompt', 'executable-prompt'],
];

function deduplicateVersionedActions(actions: Action[]): Action[] {
  const supersededKeys = new Set<string>();
  for (const [legacyType, newerType] of VERSIONED_ACTION_TYPE_PAIRS) {
    const newerNames = new Set(
      actions
        .map((a) => parseActionKey(a.key))
        .filter((parsed) => parsed.type === newerType)
        .map((parsed) => parsed.name)
    );
    if (newerNames.size === 0) {
      continue;
    }
    for (const action of actions) {
      const parsed = parseActionKey(action.key);
      if (parsed.type === legacyType && newerNames.has(parsed.name)) {
        supersededKeys.add(action.key);
      }
    }
  }
  return supersededKeys.size > 0
    ? actions.filter((a) => !supersededKeys.has(a.key))
    : actions;
}

/**
 * Filters a map of registered actions by optional action type (smoothing
 * versioned/variant types and deduplicating `tool`/`tool.v2` and
 * `prompt`/`executable-prompt` pairs like Dev UI) and returns them sorted
 * deterministically by action key.
 */
export function filterActions(
  actions: Record<string, Action>,
  options?: { type?: string }
): Action[] {
  const entries = deduplicateVersionedActions(
    Object.entries(actions).map(([mapKey, action]) => ({
      ...action,
      key: action.key || mapKey,
    }))
  );

  let filtered = entries;
  if (options?.type) {
    const allowedTypes = Object.hasOwn(ACTION_TYPE_ALIASES, options.type)
      ? ACTION_TYPE_ALIASES[options.type]
      : [options.type];
    filtered = entries.filter((a) =>
      allowedTypes.includes(parseActionKey(a.key).type)
    );
  }

  return filtered.sort((a, b) => a.key.localeCompare(b.key));
}

/**
 * Looks up an action by exact or normalized key in a `listActions()` map.
 */
export function findActionByKey(
  actions: Record<string, Action>,
  key: string
): Action | undefined {
  const normalized = normalizeActionKey(key);
  const direct = Object.hasOwn(actions, key)
    ? actions[key]
    : Object.hasOwn(actions, normalized)
      ? actions[normalized]
      : undefined;
  if (direct) {
    return { ...direct, key: direct.key || normalized };
  }
  for (const [mapKey, action] of Object.entries(actions)) {
    const candidateKey = action.key || mapKey;
    if (normalizeActionKey(candidateKey) === normalized) {
      return { ...action, key: candidateKey };
    }
  }
  return undefined;
}

/**
 * Converts a Reflection API `Action` into a summary record for listing.
 */
export function toActionSummary(action: Action): ActionSummary {
  const parsed = parseActionKey(action.key);
  const summary: ActionSummary = {
    key: action.key,
    type: parsed.type,
    name: parsed.name || action.name,
  };
  if (action.description) {
    summary.description = action.description;
  }
  return summary;
}

/**
 * Converts a Reflection API `Action` into a detailed record for viewing.
 */
export function toActionDetail(action: Action): ActionDetail {
  const detail: ActionDetail = { ...toActionSummary(action) };
  if (isRecord(action.inputSchema)) {
    detail.inputSchema = action.inputSchema;
  }
  if (isRecord(action.outputSchema)) {
    detail.outputSchema = action.outputSchema;
  }
  if (isRecord(action.metadata) && Object.keys(action.metadata).length > 0) {
    detail.metadata = action.metadata;
  }
  return detail;
}
