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

import type { ActionContext, ContextProvider } from '../core/context.js';
import type { GenkitSchema, InferInput } from '../core/schema.js';

/**
 * Who may call a route: a context provider, or an explicit public opt-out.
 * There are no implicitly open routes, so one of the two is required (and
 * setting both is an error).
 *
 * The provider receives the raw request `data` as `input`, before the
 * action validates it against its input schema.
 */
export type Access<I extends GenkitSchema = GenkitSchema> =
  | {
      contextProvider: ContextProvider<ActionContext, InferInput<I>>;
      public?: never;
    }
  | { public: true; contextProvider?: never };

/**
 * The access choice after validation. `contextProvider` is `undefined` only
 * for public routes.
 */
export type ResolvedAccess =
  | { public: true; contextProvider: undefined }
  | { public: false; contextProvider: ContextProvider };

/**
 * Validates an access choice at runtime (plain JS callers bypass the
 * `Access` union) and falls back to `defaultProvider` when the options set
 * neither field.
 *
 * @param label names the route in error messages, e.g. `actionHandler('hello')`.
 * @param missingHint is appended to the "no contextProvider" error.
 */
export function resolveAccess(
  options: { contextProvider?: ContextProvider; public?: boolean } | undefined,
  {
    label,
    missingHint,
    defaultProvider,
  }: {
    label: string;
    missingHint: string;
    defaultProvider?: ContextProvider;
  }
): ResolvedAccess {
  const provider = options?.contextProvider;
  const isPublic = options?.public === true;
  if (provider !== undefined && typeof provider !== 'function') {
    throw new Error(
      `${label}: contextProvider must be a function, got ${typeof provider}.`
    );
  }
  if (provider && isPublic) {
    throw new Error(
      `${label} sets both contextProvider and public: true. Use one or the other.`
    );
  }
  if (provider) return { public: false, contextProvider: provider };
  if (isPublic) return { public: true, contextProvider: undefined };
  if (defaultProvider) {
    return { public: false, contextProvider: defaultProvider };
  }
  throw new Error(`${label} has no contextProvider. ${missingHint}`);
}
