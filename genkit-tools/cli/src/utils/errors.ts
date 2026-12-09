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

import { GenkitToolsError } from '@genkit-ai/tools-common/manager';
import { isRecord, logger } from '@genkit-ai/tools-common/utils';

/** Exit code for expected CLI failures (user/input/runtime errors). */
export const CLI_ERROR_EXIT_CODE = 1;

/** Exit code for unexpected/unhandled CLI errors. */
export const UNEXPECTED_ERROR_EXIT_CODE = 2;

export interface CliErrorOptions extends ErrorOptions {
  /** Process exit code to set when handled. Defaults to `1`. */
  exitCode?: number;
  /** Optional machine-readable error code (e.g. `UNKNOWN_COMMAND`). */
  code?: string;
}

/**
 * Typed error representing an expected CLI failure (invalid arguments,
 * unknown command, failed runtime startup, etc.).
 */
export class CliError extends Error {
  public readonly exitCode: number;
  public readonly code?: string;

  constructor(message: string, options?: CliErrorOptions) {
    super(message, options);
    this.name = 'CliError';
    this.exitCode = options?.exitCode ?? CLI_ERROR_EXIT_CODE;
    this.code = options?.code;
  }
}

interface FormattedToolsErrorFields {
  code?: number | string;
  message: string;
  traceId?: string;
}

function extractToolsErrorFields(
  err: GenkitToolsError
): FormattedToolsErrorFields {
  const rawData: unknown = err.data;
  if (isRecord(rawData)) {
    const code =
      typeof rawData.code === 'number' || typeof rawData.code === 'string'
        ? rawData.code
        : undefined;
    const message =
      typeof rawData.message === 'string' && rawData.message.length > 0
        ? rawData.message
        : err.message;
    const details = isRecord(rawData.details) ? rawData.details : undefined;
    const nestedData = isRecord(rawData.data) ? rawData.data : undefined;
    const nestedDetails =
      nestedData && isRecord(nestedData.genkitErrorDetails)
        ? nestedData.genkitErrorDetails
        : undefined;
    const traceId =
      typeof details?.traceId === 'string'
        ? details.traceId
        : typeof nestedDetails?.traceId === 'string'
          ? nestedDetails.traceId
          : undefined;
    return { code, message, traceId };
  }

  if (
    typeof rawData === 'string' ||
    typeof rawData === 'number' ||
    typeof rawData === 'boolean'
  ) {
    return { message: String(rawData) };
  }

  return { message: err.message };
}

/**
 * Central CLI error handler invoked by `src/bin/genkit.ts`.
 *
 * Formats errors strictly to `stderr` via `logger` (never writing to `stdout`,
 * keeping `genkit mcp` JSON-RPC stdio streams pure) and sets `process.exitCode`:
 * - `CliError`: logs message, debug-logs cause/stack, sets `err.exitCode` (default `1`).
 * - `GenkitToolsError`: logs structured `Code`, `Message`, and `Trace ID` fields,
 *   debug-logs stack, sets exit code `1`.
 * - Unexpected errors: logs concise message, debug-logs stack trace only when
 *   debug logging is active, sets exit code `2`.
 */
export function handleCliError(err: unknown): void {
  if (err instanceof CliError) {
    logger.error(err.message);
    const debugStack =
      err.cause instanceof Error && err.cause.stack
        ? err.cause.stack
        : err.stack;
    if (debugStack) {
      logger.debug(debugStack);
    }
    process.exitCode = err.exitCode;
    return;
  }

  if (err instanceof GenkitToolsError) {
    const fields = extractToolsErrorFields(err);
    logger.error('Command exited with an Error:');
    if (fields.code !== undefined) {
      logger.error(`\tCode: ${fields.code}`);
    }
    logger.error(`\tMessage: ${fields.message}`);
    if (fields.traceId) {
      logger.error(`\tTrace ID: ${fields.traceId}`);
    }
    if (err.stack) {
      logger.debug('Stack trace:');
      logger.debug(err.stack);
    }
    process.exitCode = CLI_ERROR_EXIT_CODE;
    return;
  }

  const message = err instanceof Error ? err.message || err.name : String(err);
  logger.error(message);
  if (err instanceof Error && err.stack) {
    logger.debug(err.stack);
  }
  process.exitCode = UNEXPECTED_ERROR_EXIT_CODE;
}
