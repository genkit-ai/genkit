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

import { GenkitError } from '../core/error.js';
import {
  isStatusName,
  statusNameFromHttpStatus,
  type StatusName,
} from '../core/statusNames.js';

/** What a Genkit error payload states about the failure. */
interface WireError {
  status?: StatusName;
  message?: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Parses `text` as JSON, or returns `undefined` when it is not JSON. */
function tryParseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

/**
 * Reads the status and message from a Genkit error payload. Accepts the bare
 * shape (`{status, message, details?}`, the non-200 body) and the wrapped
 * ones (`{error: {...}}`, `{error: "..."}`). A status that is not a known
 * {@link StatusName} (a newer server's, a typo) is left out.
 */
function readWireError(payload: unknown): WireError {
  let error = payload;
  if (isRecord(error) && 'error' in error) {
    // `{"error": "rate limited"}`: the same envelope with a plain message,
    // sent by some proxies and hand-written servers.
    if (typeof error.error === 'string') {
      return { message: error.error || undefined };
    }
    error = error.error;
  }
  if (!isRecord(error)) return {};
  return {
    status: isStatusName(error.status) ? error.status : undefined,
    message:
      typeof error.message === 'string' && error.message
        ? error.message
        : undefined,
  };
}

/**
 * Whether `body` (a raw response body) is a Genkit error stating its own
 * status, as opposed to, say, a framework's or proxy's error page.
 */
export function isGenkitErrorBody(body: string): boolean {
  return readWireError(tryParseJson(body)).status !== undefined;
}

/**
 * Builds the {@link GenkitError} for a failed call from the raw error body
 * (a response body or a stream frame's payload), keeping the server's status
 * and message. The raw body is kept in `detail`, unless `opts.detail`
 * overrides it (ex. with the full response `body` was extracted from).
 *
 * `httpStatus` only decides the status when the body does not state a known
 * one (a proxy's HTML page, say): the HTTP mapping is lossy, e.g. both
 * `FAILED_PRECONDITION` and `INVALID_ARGUMENT` are sent as 400.
 */
export function errorFromBody(
  body: string,
  opts: { httpStatus?: number; fallbackMessage: string; detail?: string }
): GenkitError {
  const json = tryParseJson(body);
  const wire = readWireError(json);
  const { httpStatus } = opts;
  return new GenkitError({
    status:
      wire.status ??
      (httpStatus !== undefined && httpStatus >= 400
        ? statusNameFromHttpStatus(httpStatus)
        : 'UNKNOWN'),
    message:
      wire.message ??
      (json === undefined ? plainTextMessage(body) : undefined) ??
      opts.fallbackMessage,
    detail: opts.detail ?? body,
    responseMetadata: httpStatus === undefined ? undefined : { httpStatus },
  });
}

/**
 * A non-JSON body as an error message, when it reads like one: short plain
 * text (ex. `Unauthorized`). HTML pages and long bodies only stay in
 * `detail`, to keep messages readable.
 */
function plainTextMessage(body: string): string | undefined {
  const text = body.trim();
  if (!text || text.length > 200 || text.startsWith('<')) return undefined;
  return text;
}
