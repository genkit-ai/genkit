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

import * as clc from 'colorette';
import { InvalidArgumentError, Option, type Command } from 'commander';
import { formatHelpSection } from './help.js';
import { getStdoutColumns, isStdoutTTY, writeStdout } from './output.js';

/**
 * Mixin interface for command option objects using {@link addJsonOutputOption}.
 */
export interface JsonOutputOptions {
  /** If true, outputs machine-readable JSON to stdout. */
  json?: boolean;
  /** Validated list of top-level JSON fields to project (requires `--json`). */
  fields?: string[];
}

/**
 * Options for {@link formatJsonOutput}.
 */
export interface FormatJsonOutputOptions {
  /** Optional list of top-level fields to project from objects or arrays of objects. */
  fields?: readonly string[];
}

/**
 * Formats the self-documenting list of valid JSON fields for a command.
 */
export function formatFieldSchema(fields: readonly string[]): string {
  if (fields.length === 0) {
    return 'No JSON fields are available for this command.';
  }
  return [
    'Specify one or more comma-separated fields for `--fields`:',
    ...fields.map((field) => `  ${field}`),
  ].join('\n');
}

/**
 * Parses and validates a comma-separated `--fields <fields>` argument against
 * a command's allowed field list.
 *
 * Throws {@link InvalidArgumentError} containing the valid field schema when
 * the input is empty or contains any unknown field name so Commander prints
 * the schema to `stderr` and exits non-zero before the command action runs.
 */
export function parseJsonFields(
  value: string,
  validFields: readonly string[]
): string[] {
  const requested = value
    .split(',')
    .map((field) => field.trim())
    .filter((field) => field.length > 0);

  if (requested.length === 0) {
    throw new InvalidArgumentError(
      `No JSON fields specified.\n\n${formatFieldSchema(validFields)}`
    );
  }

  const validSet = new Set(validFields);
  const invalid = requested.filter((field) => !validSet.has(field));
  if (invalid.length > 0) {
    throw new InvalidArgumentError(
      `Unknown JSON field${invalid.length === 1 ? '' : 's'}: ${invalid.join(', ')}.\n\n${formatFieldSchema(validFields)}`
    );
  }

  return [...new Set(requested)];
}

/**
 * Attaches boolean `--json` and `--fields <fields>` options to a Commander
 * command, documents the supported fields in a `JSON FIELDS` help section, and
 * validates that `--fields` is only used together with `--json`.
 */
export function addJsonOutputOption(
  cmd: Command,
  fields: readonly string[]
): Command {
  cmd.addOption(new Option('--json', 'Output data as JSON').helpGroup('FLAGS'));
  if (fields.length > 0) {
    cmd
      .addOption(
        new Option(
          '--fields <fields>',
          'Comma-separated JSON fields to include (requires --json)'
        )
          .argParser((value: string) => parseJsonFields(value, fields))
          .helpGroup('FLAGS')
      )
      .addHelpText(
        'after',
        formatHelpSection('JSON FIELDS', [fields.join(', ')])
      )
      .hook('preAction', (thisCommand) => {
        const opts = thisCommand.opts<JsonOutputOptions>();
        if (opts.fields && opts.fields.length > 0 && !opts.json) {
          thisCommand.error('error: cannot use `--fields` without `--json`.');
        }
      });
  }
  return cmd;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === null || proto === Object.prototype;
}

function projectRecord(item: unknown, fields: readonly string[]): unknown {
  if (!isPlainRecord(item)) {
    return item;
  }
  const projected: Record<string, unknown> = {};
  for (const field of fields) {
    if (Object.hasOwn(item, field)) {
      projected[field] = item[field];
    }
  }
  return projected;
}

/**
 * Projects only the requested top-level fields from an object or array of
 * objects. Non-plain values and empty field lists are returned unchanged.
 */
export function projectFields(
  data: unknown,
  fields: readonly string[]
): unknown {
  if (fields.length === 0) {
    return data;
  }
  if (Array.isArray(data)) {
    return data.map((item) => projectRecord(item, fields));
  }
  return projectRecord(data, fields);
}

/**
 * Formats structured command output as pretty-printed JSON (without ANSI color
 * codes), applying optional field projection.
 */
export function formatJsonOutput(
  data: unknown,
  options?: FormatJsonOutputOptions
): string {
  const projected =
    options?.fields && options.fields.length > 0
      ? projectFields(data, options.fields)
      : data;
  return JSON.stringify(projected, undefined, 2) ?? 'null';
}

/**
 * Formats and writes machine-readable JSON output strictly to `stdout`.
 */
export function writeJsonOutput(
  data: unknown,
  options?: FormatJsonOutputOptions
): void {
  writeStdout(formatJsonOutput(data, options));
}

/**
 * Options for {@link formatTable}.
 */
export interface FormatTableOptions {
  /** Override TTY detection (defaults to {@link isStdoutTTY}). */
  tty?: boolean;
  /** Override terminal width in columns for TTY truncation (defaults to {@link getStdoutColumns}). */
  maxWidth?: number;
}

const TABLE_COL_GAP = 2;
const MIN_TRUNCATED_COL_WIDTH = 4;
const PREFERRED_MIN_LAST_COL_WIDTH = 10;

function truncateCell(text: string, maxLen: number): string {
  if (text.length <= maxLen) {
    return text;
  }
  if (maxLen <= 3) {
    return text.slice(0, Math.max(0, maxLen));
  }
  return `${text.slice(0, maxLen - 3)}...`;
}

function fitColumnWidths(
  widths: number[],
  headers: readonly string[],
  maxWidth: number
): number[] {
  const result = [...widths];
  const gapTotal = TABLE_COL_GAP * Math.max(0, result.length - 1);
  const totalWidth = () => result.reduce((sum, w) => sum + w, 0) + gapTotal;

  if (result.length === 0 || totalWidth() <= maxWidth) {
    return result;
  }

  const lastIdx = result.length - 1;
  const preferredLastMin = Math.min(
    result[lastIdx],
    Math.max(headers[lastIdx].length, PREFERRED_MIN_LAST_COL_WIDTH)
  );
  const excessAfterLast = totalWidth() - maxWidth;
  const shrinkLast = Math.min(
    excessAfterLast,
    Math.max(0, result[lastIdx] - preferredLastMin)
  );
  result[lastIdx] -= shrinkLast;

  // If still too wide, shrink intermediate columns (preserving column 0 primary ID)
  // down to their header length (at least MIN_TRUNCATED_COL_WIDTH).
  for (let i = lastIdx - 1; i >= 1 && totalWidth() > maxWidth; i--) {
    const minWidth = Math.min(
      result[i],
      Math.max(headers[i].length, MIN_TRUNCATED_COL_WIDTH)
    );
    const shrink = Math.min(
      totalWidth() - maxWidth,
      Math.max(0, result[i] - minWidth)
    );
    result[i] -= shrink;
  }

  // Final pass: allow the last column to shrink down to MIN_TRUNCATED_COL_WIDTH.
  if (totalWidth() > maxWidth) {
    const minLast = Math.min(result[lastIdx], MIN_TRUNCATED_COL_WIDTH);
    const shrink = Math.min(
      totalWidth() - maxWidth,
      Math.max(0, result[lastIdx] - minLast)
    );
    result[lastIdx] -= shrink;
  }

  return result;
}

/**
 * Formats rows into a TTY-aware table:
 * - **TTY (`isStdoutTTY()`)**: space-padded aligned columns with a bold header
 *   row and width-aware column truncation to prevent line wrapping.
 * - **Piped (`!isStdoutTTY()`)**: headerless, untruncated tab-separated values
 *   (`\t`) for clean Unix pipeline composition (`grep`, `cut`, `awk`, `wc -l`).
 */
export function formatTable(
  headers: readonly string[],
  rows: readonly (readonly string[])[],
  options?: FormatTableOptions
): string {
  const sanitize = (cell: string): string =>
    cell.replace(/[\r\n\t]+/g, ' ').trim();
  const sanitizedHeaders = headers.map(sanitize);
  const sanitizedRows = rows.map((row) =>
    sanitizedHeaders.map((_, i) => sanitize(row[i] ?? ''))
  );

  const tty = options?.tty ?? isStdoutTTY();
  if (!tty) {
    return sanitizedRows.map((row) => row.join('\t')).join('\n');
  }

  const naturalWidths = sanitizedHeaders.map((header, i) => {
    let max = header.length;
    for (const row of sanitizedRows) {
      const cell = row[i] ?? '';
      if (cell.length > max) {
        max = cell.length;
      }
    }
    return max;
  });

  const maxWidth = options?.maxWidth ?? getStdoutColumns();
  const widths =
    maxWidth !== undefined && maxWidth > 0
      ? fitColumnWidths(naturalWidths, sanitizedHeaders, maxWidth)
      : naturalWidths;

  const formatRow = (cells: readonly string[], bold = false): string => {
    const formatted = cells.map((cell, i) => {
      const clipped = truncateCell(cell, widths[i]);
      const text = i < cells.length - 1 ? clipped.padEnd(widths[i]) : clipped;
      return bold ? clc.bold(text) : text;
    });
    return formatted.join(' '.repeat(TABLE_COL_GAP)).trimEnd();
  };

  return [
    formatRow(sanitizedHeaders, true),
    ...sanitizedRows.map((row) => formatRow(row)),
  ].join('\n');
}
