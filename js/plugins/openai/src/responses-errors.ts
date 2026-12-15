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

import type { StatusName } from 'genkit';

/** Maps the error code of a failed Response onto a Genkit status. */
export function failureStatus(code: string | undefined): StatusName {
  switch (code) {
    case 'rate_limit_exceeded':
    case 'insufficient_quota':
      return 'RESOURCE_EXHAUSTED';
    case 'context_length_exceeded':
    case 'invalid_prompt':
      return 'INVALID_ARGUMENT';
    case 'server_error':
      return 'INTERNAL';
    case 'vector_store_timeout':
      return 'DEADLINE_EXCEEDED';
  }
  return code?.includes('image') ? 'INVALID_ARGUMENT' : 'UNKNOWN';
}
