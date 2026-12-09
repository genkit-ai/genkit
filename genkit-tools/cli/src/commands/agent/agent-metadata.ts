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

import type { Action, AgentStateManagement } from '@genkit-ai/tools-common';
import { isRecord } from '@genkit-ai/tools-common/utils';

/** Extracted agent capability metadata from `action.metadata.agent`. */
export interface ExtractedAgentMetadata {
  stateManagement?: AgentStateManagement;
  abortable?: boolean;
  stateSchema?: Record<string, unknown>;
}

/**
 * Extracts structured agent metadata (`stateManagement`, `abortable`, and
 * `stateSchema`) from a Reflection API `Action`.
 */
export function extractAgentMetadata(action: Action): ExtractedAgentMetadata {
  const agentMeta = isRecord(action.metadata)
    ? action.metadata['agent']
    : undefined;
  if (!isRecord(agentMeta)) {
    return {};
  }

  const extracted: ExtractedAgentMetadata = {};
  if (
    agentMeta['stateManagement'] === 'server' ||
    agentMeta['stateManagement'] === 'client'
  ) {
    extracted.stateManagement = agentMeta['stateManagement'];
  }
  if (typeof agentMeta['abortable'] === 'boolean') {
    extracted.abortable = agentMeta['abortable'];
  }
  if (
    isRecord(agentMeta['stateSchema']) &&
    Object.keys(agentMeta['stateSchema']).length > 0
  ) {
    extracted.stateSchema = agentMeta['stateSchema'];
  }
  return extracted;
}
