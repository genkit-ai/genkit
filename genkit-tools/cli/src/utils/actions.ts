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

/**
 * Default per-field byte cap (4 KB pretty-printed) for each schema/metadata
 * block in `view` commands. Bounds individual oversized blocks while keeping
 * small user schemas inline.
 */
export const MAX_INLINE_SCHEMA_BYTES = 4096;

const MAX_SUMMARY_KEYS = 6;

function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${bytes} B`;
}

/**
 * Returns a copy of `metadata` without `keysToStrip`, or `undefined` when no
 * keys remain. Used by specialized `view` commands (`model view`, `agent view`)
 * to avoid duplicating promoted descriptor blocks (`metadata.model`,
 * `metadata.agent`) in both plain text and `--json` output.
 */
export function omitMetadataKeys(
  metadata: Record<string, unknown> | undefined,
  keysToStrip: readonly string[]
): Record<string, unknown> | undefined {
  if (!metadata) {
    return undefined;
  }
  const excluded = new Set(keysToStrip);
  const remaining = Object.fromEntries(
    Object.entries(metadata).filter(([k]) => !excluded.has(k))
  );
  return Object.keys(remaining).length > 0 ? remaining : undefined;
}

/**
 * Returns a compact 1-line summary for a schema or metadata value whose
 * pretty-printed JSON exceeds `maxBytes`, or `undefined` if it fits inline.
 */
export function summarizeOversizedSchema(
  value: unknown,
  fieldName: string,
  maxBytes: number = MAX_INLINE_SCHEMA_BYTES
): string | undefined {
  const serialized = JSON.stringify(value, undefined, 2);
  if (serialized === undefined) {
    return undefined;
  }
  const bytes = Buffer.byteLength(serialized, 'utf8');
  if (bytes <= maxBytes) {
    return undefined;
  }

  let keysSummary = '';
  if (isRecord(value)) {
    const props = isRecord(value['properties'])
      ? Object.keys(value['properties'])
      : undefined;
    const keys = props && props.length > 0 ? props : Object.keys(value);
    if (keys.length > 0) {
      const label = props && props.length > 0 ? 'properties' : 'keys';
      const shown = keys.slice(0, MAX_SUMMARY_KEYS).join(', ');
      const extra =
        keys.length > MAX_SUMMARY_KEYS
          ? `, ... (+${keys.length - MAX_SUMMARY_KEYS} more)`
          : '';
      keysSummary = ` — ${label}: ${shown}${extra}`;
    }
  }

  return `<omitted: ${formatByteSize(bytes)}${keysSummary}; use --full or --json --fields ${fieldName}>`;
}

/**
 * Omits oversized schema/metadata fields from a `view --json` payload unless
 * `--full` is set or the caller explicitly requested the field via `--fields`.
 * When any field is omitted in default `--json` output (without `--fields`),
 * includes an `omittedFields` array so callers can distinguish omitted fields
 * from absent ones and re-request them with `--full` or `--fields`.
 */
export function compactViewJson<T extends object>(
  payload: T,
  schemaFields: readonly string[],
  options: {
    full?: boolean;
    fields?: readonly string[];
    maxBytes?: number;
  } = {}
): Record<string, unknown> {
  const result: Record<string, unknown> = Object.fromEntries(
    Object.entries(payload)
  );
  if (options.full) {
    return result;
  }
  const requestedFields = options.fields ? new Set(options.fields) : undefined;
  const maxBytes = options.maxBytes ?? MAX_INLINE_SCHEMA_BYTES;
  const omittedFields: string[] = [];
  for (const field of schemaFields) {
    if (requestedFields?.has(field)) {
      continue;
    }
    if (
      result[field] !== undefined &&
      summarizeOversizedSchema(result[field], field, maxBytes) !== undefined
    ) {
      delete result[field];
      omittedFields.push(field);
    }
  }
  if (omittedFields.length > 0 && !requestedFields) {
    result.omittedFields = omittedFields;
  }
  return result;
}
