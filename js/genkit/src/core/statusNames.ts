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

// Status names and their HTTP mapping, without zod so that `GenkitError`
// (and through it `genkit/beta/client`) stays browser-safe. The zod schemas
// built from these live in statusTypes.ts.

/** All status names, in canonical code order. */
export const STATUS_NAMES = [
  'OK',
  'CANCELLED',
  'UNKNOWN',
  'INVALID_ARGUMENT',
  'DEADLINE_EXCEEDED',
  'NOT_FOUND',
  'ALREADY_EXISTS',
  'PERMISSION_DENIED',
  'UNAUTHENTICATED',
  'RESOURCE_EXHAUSTED',
  'FAILED_PRECONDITION',
  'ABORTED',
  'OUT_OF_RANGE',
  'UNIMPLEMENTED',
  'INTERNAL',
  'UNAVAILABLE',
  'DATA_LOSS',
] as const;

/** A string union of all supported status names (e.g. `'OK'`, `'NOT_FOUND'`, `'INTERNAL'`). */
export type StatusName = (typeof STATUS_NAMES)[number];

const statusCodeMap: Record<StatusName, number> = {
  OK: 200,
  CANCELLED: 499,
  UNKNOWN: 500,
  INVALID_ARGUMENT: 400,
  DEADLINE_EXCEEDED: 504,
  NOT_FOUND: 404,
  ALREADY_EXISTS: 409,
  PERMISSION_DENIED: 403,
  UNAUTHENTICATED: 401,
  RESOURCE_EXHAUSTED: 429,
  FAILED_PRECONDITION: 400,
  ABORTED: 409,
  OUT_OF_RANGE: 400,
  UNIMPLEMENTED: 501,
  INTERNAL: 500,
  UNAVAILABLE: 503,
  DATA_LOSS: 500,
};

/** Whether `value` is one of the {@link StatusName}s. */
export function isStatusName(value: unknown): value is StatusName {
  return typeof value === 'string' && Object.hasOwn(statusCodeMap, value);
}

/** The HTTP status code a {@link StatusName} is sent as. */
export function httpStatusCode(status: StatusName): number {
  if (!isStatusName(status)) {
    throw new Error(`Invalid status code ${status}`);
  }
  return statusCodeMap[status];
}

/**
 * The {@link StatusName} best describing an HTTP status code. Lossy: several
 * statuses share a code (400 is `INVALID_ARGUMENT`, `FAILED_PRECONDITION`
 * and `OUT_OF_RANGE`), so prefer a status the response states explicitly.
 */
export function statusNameFromHttpStatus(httpStatus: number): StatusName {
  switch (httpStatus) {
    case 200:
      return 'OK';
    case 400:
      return 'INVALID_ARGUMENT';
    case 401:
      return 'UNAUTHENTICATED';
    case 403:
      return 'PERMISSION_DENIED';
    case 404:
      return 'NOT_FOUND';
    case 409:
      return 'ABORTED';
    case 429:
      return 'RESOURCE_EXHAUSTED';
    case 499:
      return 'CANCELLED';
    case 500:
      return 'INTERNAL';
    case 501:
      return 'UNIMPLEMENTED';
    case 502:
    case 503:
      return 'UNAVAILABLE';
    case 504:
      return 'DEADLINE_EXCEEDED';
  }
  return httpStatus >= 500 && httpStatus < 600 ? 'INTERNAL' : 'UNKNOWN';
}
