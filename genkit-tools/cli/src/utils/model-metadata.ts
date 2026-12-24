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

/** Extracted model metadata fields from `action.metadata.model`. */
export interface ExtractedModelMetadata {
  label?: string;
  stage?: string;
  versions?: string[];
  supports?: Record<string, unknown>;
  configSchema?: Record<string, unknown>;
}

/**
 * Extracts structured model metadata (`label`, `stage`, `versions`, `supports`,
 * and `configSchema` from `customOptions`) from a Reflection API `Action`.
 */
export function extractModelMetadata(action: Action): ExtractedModelMetadata {
  const modelMeta = isRecord(action.metadata)
    ? action.metadata['model']
    : undefined;
  if (!isRecord(modelMeta)) {
    return {};
  }

  const extracted: ExtractedModelMetadata = {};
  if (typeof modelMeta['label'] === 'string' && modelMeta['label'].length > 0) {
    extracted.label = modelMeta['label'];
  }
  if (typeof modelMeta['stage'] === 'string' && modelMeta['stage'].length > 0) {
    extracted.stage = modelMeta['stage'];
  }
  if (Array.isArray(modelMeta['versions'])) {
    const versions = modelMeta['versions'].filter(
      (v): v is string => typeof v === 'string'
    );
    if (versions.length > 0) {
      extracted.versions = versions;
    }
  }
  if (
    isRecord(modelMeta['supports']) &&
    Object.keys(modelMeta['supports']).length > 0
  ) {
    extracted.supports = modelMeta['supports'];
  }
  const rawConfigSchema =
    modelMeta['customOptions'] ?? modelMeta['configSchema'];
  if (isRecord(rawConfigSchema) && Object.keys(rawConfigSchema).length > 0) {
    extracted.configSchema = rawConfigSchema;
  }
  return extracted;
}

/**
 * Formats a model's `supports` capability map into a flat, whitespace-free,
 * comma-separated list (`flag` / `key=value`, expanding arrays to repeated
 * `key=item` tokens) so `CAPABILITIES` stays a single shell-parseable field.
 */
export function formatModelCapabilities(
  supports?: Record<string, unknown>
): string {
  if (!supports) {
    return '';
  }
  const tokens: string[] = [];
  for (const [key, value] of Object.entries(supports)) {
    if (value === true) {
      tokens.push(key);
    } else if (Array.isArray(value)) {
      for (const item of value) {
        const str = String(item);
        if (str.length > 0) {
          tokens.push(`${key}=${str}`);
        }
      }
    } else if (
      typeof value === 'string' &&
      value.length > 0 &&
      value !== 'none'
    ) {
      tokens.push(`${key}=${value}`);
    }
  }
  return tokens.join(',');
}
