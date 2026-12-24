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

/** Builds a test `Action` with sensible defaults and partial overrides. */
export function makeAction(overrides: Partial<Action> = {}): Action {
  return {
    key: '/flow/myFlow',
    name: 'myFlow',
    ...overrides,
  };
}

/** Builds a model or background-model `Action` with optional `metadata.model` fields. */
export function makeModelAction(
  name: string,
  modelMetadata?: Record<string, unknown>,
  options: {
    background?: boolean;
    metadata?: Record<string, unknown>;
  } = {}
): Action {
  const type = options.background ? 'background-model' : 'model';
  const metadata =
    modelMetadata !== undefined || options.metadata !== undefined
      ? {
          ...options.metadata,
          ...(modelMetadata !== undefined ? { model: modelMetadata } : {}),
        }
      : undefined;
  return makeAction({
    key: `/${type}/${name}`,
    name,
    ...(metadata ? { metadata } : {}),
  });
}

/** Builds an agent `Action` with optional `metadata.agent` fields. */
export function makeAgentAction(
  name: string,
  agentMetadata?: Record<string, unknown>,
  options: {
    description?: string;
    metadata?: Record<string, unknown>;
  } = {}
): Action {
  const metadata =
    agentMetadata !== undefined || options.metadata !== undefined
      ? {
          ...options.metadata,
          ...(agentMetadata !== undefined ? { agent: agentMetadata } : {}),
        }
      : undefined;
  return makeAction({
    key: `/agent/${name}`,
    name,
    ...(options.description !== undefined
      ? { description: options.description }
      : {}),
    ...(metadata ? { metadata } : {}),
  });
}

/** Builds an oversized JSON Schema object exceeding a byte cap for view tests. */
export function makeLargeSchema(
  descriptionLength: number = 5000,
  propertyName: string = 'messages'
): Record<string, unknown> {
  return {
    type: 'object',
    properties: {
      [propertyName]: {
        type: 'array',
        description: 'x'.repeat(descriptionLength),
      },
    },
  };
}
