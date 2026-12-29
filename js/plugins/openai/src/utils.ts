/**
 * Copyright 2025 Google LLC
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

import { GenerateRequest } from 'genkit';
import { EmbedRequest } from 'genkit/embedder';
import OpenAI from 'openai';
import type { PluginOptions } from './plugin.js';

/**
 * The options of the `openAICompatible` plugin that created each client.
 *
 * An `initializer` or `resolver` only receives the client, and the model it
 * defines with it needs the plugin's request settings (`tokenCapField`). This
 * lets the model find them without the caller threading `pluginOptions`
 * through by hand.
 */
const clientPluginOptions = new WeakMap<OpenAI, PluginOptions>();

/** Records the plugin options a client was created from. */
export function setClientPluginOptions(
  client: OpenAI,
  pluginOptions: PluginOptions
): void {
  clientPluginOptions.set(client, pluginOptions);
}

/** The options of the plugin that created `client`, if a plugin did. */
export function getClientPluginOptions(
  client: OpenAI
): PluginOptions | undefined {
  return clientPluginOptions.get(client);
}

/**
 * Inspects the request and if apiKey is provided in config, creates a new client.
 * Otherwise falls back on the `defaultClient`.
 */
export function maybeCreateRequestScopedOpenAIClient(
  pluginOptions: PluginOptions | undefined,
  request: GenerateRequest | EmbedRequest,
  defaultClient: OpenAI
): OpenAI {
  const requestApiKey =
    (request as GenerateRequest)?.config?.apiKey ??
    (request as EmbedRequest)?.options?.apiKey;
  if (!requestApiKey) {
    return defaultClient;
  }
  return new OpenAI({
    // if pluginOptions are not passed in we attempt to get options from the default client.
    ...(pluginOptions ?? defaultClient['_options']),
    apiKey: requestApiKey,
  });
}

/**
 * Checks if a content type is an image type.
 * @param contentType The content type to check.
 * @returns True if the content type is an image type.
 */
export function isImageContentType(contentType?: string): boolean {
  if (!contentType) return false;
  return contentType.startsWith('image/');
}

/**
 * Extracts the base64 data and content type from a data URL.
 * @param url The data URL to parse.
 * @returns The base64 data and content type, or null if invalid.
 */
export function extractDataFromBase64Url(url: string): {
  data: string;
  contentType: string;
} | null {
  const match = url.match(/^data:([^;]+);base64,(.+)$/);
  return (
    match && {
      contentType: match[1],
      data: match[2],
    }
  );
}

/**
 * Map of content types to file extensions.
 */
const FILE_EXTENSIONS: Record<string, string> = {
  'application/pdf': 'pdf',
  'application/msword': 'doc',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
    'docx',
  'text/plain': 'txt',
  'text/csv': 'csv',
};

/**
 * Generates a filename from a content type.
 * @param contentType The content type.
 * @returns A filename with appropriate extension.
 */
export function generateFilenameFromContentType(contentType: string): string {
  const ext = FILE_EXTENSIONS[contentType] || '';
  return ext ? `file.${ext}` : 'file';
}

/**
 * Gets the model name without certain prefixes.
 */
export function toModelName(name: string, prefix?: string): string {
  const pattern = '^/(background-model|model|models|embedder|embedders)/';
  const refPrefixes = new RegExp(pattern);
  const maybePluginRef = name.replace(refPrefixes, '');
  if (prefix) {
    const pluginPrefix = new RegExp(`^${prefix}/`, 'g');
    return maybePluginRef.replace(pluginPrefix, '');
  } else {
    return maybePluginRef;
  }
}

/**
 * Looks up a dynamic string key in a known-models map while preserving its value type.
 */
export function lookup<T extends object>(
  m: T,
  k: string
): T[keyof T] | undefined {
  return Object.hasOwn(m, k) ? (m as Record<string, T[keyof T]>)[k] : undefined;
}
