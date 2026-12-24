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
import { writeStdout } from './output.js';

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
 * Formats a Unix epoch timestamp (ms) as an ISO-8601 UTC string, or `'-'`
 * when missing, non-finite, or out of valid `Date` range.
 */
export function formatIsoTimestamp(timestamp: number | undefined): string {
  if (typeof timestamp !== 'number' || !Number.isFinite(timestamp)) {
    return '-';
  }
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) {
    return '-';
  }
  return date.toISOString();
}

/**
 * Formats rows into an aligned plain-text table with a bold header row.
 */
export function formatTable(
  headers: readonly string[],
  rows: readonly (readonly string[])[]
): string {
  const sanitize = (cell: string): string =>
    cell.replace(/[\r\n]+/g, ' ').trim();
  const sanitizedHeaders = headers.map(sanitize);
  const sanitizedRows = rows.map((row) => row.map((cell) => sanitize(cell)));

  const widths = sanitizedHeaders.map((header, i) => {
    let max = header.length;
    for (const row of sanitizedRows) {
      const cell = row[i] ?? '';
      if (cell.length > max) {
        max = cell.length;
      }
    }
    return max;
  });

  const formatRow = (cells: readonly string[], bold = false): string => {
    const formatted = cells.map((cell, i) => {
      const text = i < cells.length - 1 ? cell.padEnd(widths[i]) : cell;
      return bold ? clc.bold(text) : text;
    });
    return formatted.join('  ').trimEnd();
  };

  return [
    formatRow(sanitizedHeaders, true),
    ...sanitizedRows.map((row) => formatRow(row)),
  ].join('\n');
}
