/**
 * Copyright 2024 Google LLC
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

import { stringify } from 'yaml';
import type { MessageData, Part } from '../types/model.js';
import type { PromptFrontmatter } from '../types/prompt.js';

const PICOSCHEMA_SCALAR_TYPES = new Set([
  'boolean',
  'integer',
  'null',
  'number',
  'string',
]);

const STRUCTURAL_SCHEMA_KEYWORDS = [
  '$ref',
  'allOf',
  'anyOf',
  'const',
  'else',
  'if',
  'not',
  'oneOf',
  'prefixItems',
  'then',
];

/**
 * Converts JSON Schema into Dotprompt's compact Picoschema notation.
 * Picoschema is a subset of JSON Schema, so constraints without a Picoschema
 * equivalent are omitted as part of this opt-in, best-effort conversion.
 * Returns undefined when the original JSON Schema must be retained to avoid
 * losing structure or producing notation that Dotprompt cannot parse.
 */
export function jsonSchemaToPicoschema(schema: unknown): unknown {
  if (!isRecord(schema) || Object.keys(schema).length === 0) return undefined;
  const converted = convertJsonSchemaNode(schema);
  // Dotprompt expands root `any` to an invalid JSON Schema type.
  if (
    typeof converted === 'string' &&
    (converted === 'any' || converted.startsWith('any,'))
  ) {
    return undefined;
  }
  // Dotprompt treats these root `type` values as JSON Schema, not properties.
  if (
    isRecord(converted) &&
    typeof converted.type === 'string' &&
    (PICOSCHEMA_SCALAR_TYPES.has(converted.type) || converted.type === 'any')
  ) {
    return undefined;
  }
  return converted;
}

function convertJsonSchemaNode(
  schema: Record<string, unknown>,
  optional = false
): unknown {
  const description =
    typeof schema.description === 'string' ? schema.description : undefined;
  const type = scalarType(schema.type);

  // Arrays and enums need a property-key annotation in Picoschema. Returning
  // just their items/values here would lose structure at the root or in items.
  if (
    requiresJsonSchema(schema, type) ||
    Array.isArray(schema.enum) ||
    type === 'array' ||
    isRecord(schema.items) ||
    (!optional && Array.isArray(schema.type) && schema.type.includes('null')) ||
    (description && /[\r\n\u2028\u2029]/.test(description))
  ) {
    return undefined;
  }

  if (type && PICOSCHEMA_SCALAR_TYPES.has(type)) {
    return description ? `${type}, ${description}` : type;
  }

  if (!type && schema.properties === undefined && schema.items === undefined) {
    return description ? `any, ${description}` : 'any';
  }

  if (type === 'object' || isRecord(schema.properties)) {
    return convertJsonSchemaObject(schema);
  }

  return undefined;
}

function requiresJsonSchema(
  schema: Record<string, unknown>,
  type: string | undefined
): boolean {
  if (schema.type !== undefined) {
    if (type === undefined) return true;
    if (
      type !== 'array' &&
      type !== 'object' &&
      !PICOSCHEMA_SCALAR_TYPES.has(type)
    ) {
      return true;
    }
  }
  return (
    STRUCTURAL_SCHEMA_KEYWORDS.some((keyword) =>
      Object.hasOwn(schema, keyword)
    ) ||
    Array.isArray(schema.items) ||
    schema.items === false
  );
}

function convertJsonSchemaObject(
  schema: Record<string, unknown>
): Record<string, unknown> | undefined {
  const properties = isRecord(schema.properties) ? schema.properties : {};
  const requiredProperties = new Set(
    Array.isArray(schema.required)
      ? schema.required.filter(
          (propertyName): propertyName is string =>
            typeof propertyName === 'string'
        )
      : []
  );
  const result: Record<string, unknown> = {};

  for (const [propertyName, value] of Object.entries(properties)) {
    if (!isPicoschemaPropertyName(propertyName) || !isRecord(value)) {
      return undefined;
    }

    const optional = !requiredProperties.has(propertyName);
    const key = optional ? `${propertyName}?` : propertyName;
    const type = scalarType(value.type);
    const isObject = type === 'object' || isRecord(value.properties);
    const description =
      typeof value.description === 'string' ? value.description : undefined;

    // Only optional fields can express nullable types compactly, and
    // Dotprompt adds a duplicate type if the field already has type null.
    if (
      requiresJsonSchema(value, type) ||
      (optional && type === 'null') ||
      (!optional && Array.isArray(value.type) && value.type.includes('null'))
    ) {
      return undefined;
    }

    if (
      description !== undefined &&
      (Array.isArray(value.enum) || type === 'array' || isObject) &&
      (description === '' ||
        description.startsWith(' ') ||
        /[()\r\n\u2028\u2029]/.test(description))
    ) {
      return undefined;
    }
    const annotation = description ? `, ${description}` : '';

    if (Array.isArray(value.enum)) {
      const values = value.enum.filter((enumValue) => enumValue !== null);
      if (values.length === 0) return undefined;
      result[`${key}(enum${annotation})`] = values;
    } else if (type === 'array') {
      const items =
        isRecord(value.items) && Object.keys(value.items).length > 0
          ? convertJsonSchemaNode(value.items)
          : 'any';
      if (items === undefined) return undefined;
      result[`${key}(array${annotation})`] = items;
    } else if (isObject) {
      const nestedObject = convertJsonSchemaObject(value);
      if (!nestedObject) return undefined;
      result[`${key}(object${annotation})`] = nestedObject;
    } else {
      const converted = convertJsonSchemaNode(value, optional);
      if (converted === undefined) return undefined;
      result[key] = converted;
    }
  }

  if (schema.additionalProperties === true) {
    result['(*)'] = 'any';
  } else if (isRecord(schema.additionalProperties)) {
    const additionalProperties = convertJsonSchemaNode(
      schema.additionalProperties
    );
    if (additionalProperties === undefined) return undefined;
    result['(*)'] = additionalProperties;
  }

  // Empty compact objects are removed by frontmatter cleanup. Retain the
  // original root JSON Schema instead of silently dropping the object/field.
  return Object.keys(result).length > 0 ? result : undefined;
}

function scalarType(type: unknown): string | undefined {
  if (typeof type === 'string') return type;
  if (!Array.isArray(type)) return undefined;
  const nonNullTypes = type.filter(
    (value): value is string => typeof value === 'string' && value !== 'null'
  );
  return nonNullTypes.length === 1 ? nonNullTypes[0] : undefined;
}

function isPicoschemaPropertyName(propertyName: string): boolean {
  return (
    propertyName.length > 0 &&
    propertyName !== '(*)' &&
    !['__proto__', 'constructor', 'prototype'].includes(propertyName) &&
    !propertyName.includes('(') &&
    !propertyName.endsWith('?')
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && !Array.isArray(value) && typeof value === 'object';
}

function hasJsonSchemaRoot(schema: Record<string, unknown>): boolean {
  const { type, properties } = schema;
  return (
    type === 'object' ||
    type === 'array' ||
    (typeof type === 'string' && PICOSCHEMA_SCALAR_TYPES.has(type)) ||
    (type === undefined && isRecord(properties))
  );
}

function toFrontmatterSchema(
  config?: {
    schema?: unknown;
    jsonSchema?: unknown;
  },
  picoSchema = false
): unknown {
  const schema = config?.jsonSchema ?? config?.schema;
  if (!schema || typeof schema !== 'object') return undefined;
  if (!picoSchema) return schema;
  return jsonSchemaToPicoschema(schema) ?? schema;
}

/**
 * Maps a generate request's output config onto `.prompt` frontmatter. The
 * frontmatter format is limited to json/text/media, so the JSON-producing
 * formats (json, jsonl, array, enum) map onto `json`. Returns undefined when
 * there is nothing to record.
 */
export function toFrontmatterOutput(
  output?: {
    format?: string;
    jsonSchema?: unknown;
    schema?: unknown;
  },
  picoSchema = false
): PromptFrontmatter['output'] | undefined {
  if (!output) return undefined;
  const result: NonNullable<PromptFrontmatter['output']> = {};
  if (output.format === 'text') {
    result.format = 'text';
  } else if (output.format === 'media') {
    result.format = 'media';
  } else if (output.format) {
    result.format = 'json';
  }
  const schema = toFrontmatterSchema(output, picoSchema);
  if (schema !== undefined) {
    result.schema = schema;
  }
  return result.format || result.schema ? result : undefined;
}

/**
 * Maps a request's input config onto `.prompt` frontmatter. Returns undefined
 * when there is nothing to record.
 */
export function toFrontmatterInput(
  input?: {
    schema?: unknown;
    jsonSchema?: unknown;
    default?: unknown;
  },
  picoSchema = false
): PromptFrontmatter['input'] | undefined {
  if (!input) return undefined;
  const result: NonNullable<PromptFrontmatter['input']> = {
    schema: toFrontmatterSchema(input, picoSchema),
    default: input.default,
  };
  return result.schema || result.default !== undefined ? result : undefined;
}

/**
 * Converts a prompt creation request into a complete `.prompt` template file string.
 */
export function toPromptFile(request: {
  model: string;
  messages: MessageData[];
  picoSchema?: boolean;
  config?: Record<string, unknown>;
  tools?: { name: string }[];
  use?: PromptFrontmatter['use'];
  input?: {
    schema?: unknown;
    jsonSchema?: unknown;
    default?: unknown;
  };
  output?: {
    format?: string;
    jsonSchema?: unknown;
    schema?: unknown;
  };
}): string {
  const frontmatter: PromptFrontmatter = {
    model: request.model.replace('/model/', ''),
    config: request.config,
    tools: request.tools?.map((toolDefinition) => toolDefinition.name),
    use: request.use,
    input: toFrontmatterInput(request.input, request.picoSchema),
    output: toFrontmatterOutput(request.output, request.picoSchema),
  };
  const cleaned = cleanupFrontmatter(frontmatter);
  if (request.picoSchema && isRecord(cleaned)) {
    for (const channel of ['input', 'output'] as const) {
      const schema = frontmatter[channel]?.schema;
      const original = request[channel]?.jsonSchema ?? request[channel]?.schema;
      if (
        isRecord(schema) &&
        schema === original &&
        hasJsonSchemaRoot(schema)
      ) {
        // Keep nested constraints on recognizable JSON Schema roots. Other
        // roots use the same serialization as the default export.
        const section = cleaned[channel];
        cleaned[channel] = { ...(isRecord(section) ? section : {}), schema };
      }
    }
  }
  return renderCleanPromptFile(cleaned, request.messages);
}

export function renderPromptFile(
  frontmatter: PromptFrontmatter,
  messages: MessageData[]
): string {
  return renderCleanPromptFile(cleanupFrontmatter(frontmatter), messages);
}

function renderCleanPromptFile(
  frontmatter: unknown,
  messages: MessageData[]
): string {
  const { rendered: renderedMessages, anyOmitted } = renderMessages(messages);

  const header = `---
${stringify(frontmatter, {
  collectionStyle: 'block',
  aliasDuplicateObjects: false,
}).trim()}
---`;

  if (anyOmitted) {
    return (
      `${header}

{{! Some advanced message types, such as tool requests/responses, have been omitted from the history. See comments inline for more details. }}

${renderedMessages}`.trimEnd() + '\n'
    );
  }

  return (
    `${header}

${renderedMessages}`.trimEnd() + '\n'
  );
}

/**
 * Renders an array of message data into a Dotprompt template string.
 */
function renderMessages(messages: MessageData[]): {
  rendered: string;
  anyOmitted: boolean;
} {
  let anyOmitted = false;
  let rendered = '';

  messages.forEach((message) => {
    const hasToolRequest = message.content.some((p) => 'toolRequest' in p);
    const hasToolResponse = message.content.some((p) => 'toolResponse' in p);
    const hasSupportedPart =
      message.content.length === 0 ||
      message.content.some((p) => 'text' in p || 'media' in p);
    const hasUnsupportedPart = message.content.some(
      (p) => !('text' in p) && !('media' in p)
    );

    if (hasToolRequest || hasToolResponse || !hasSupportedPart) {
      anyOmitted = true;
      let reason = 'unsupported content';
      if (hasToolRequest) {
        reason = 'toolRequest';
      } else if (hasToolResponse) {
        reason = 'toolResponse';
      }
      rendered += `{{! message with role "${message.role}" omitted (${reason}). }}\n\n`;
    } else {
      if (hasUnsupportedPart) {
        anyOmitted = true;
      }
      rendered += `{{role "${message.role}"}}\n`;
      rendered += message.content.map(partToString).join('');
      rendered += '\n\n';
    }
  });

  return { rendered, anyOmitted };
}

/**
 * Removes empty arrays, empty objects, and null/undefined values from the
 * frontmatter to ensure the generated YAML is clean and idiomatic.
 */
function cleanupFrontmatter(frontmatter: PromptFrontmatter): unknown {
  return recursiveCleanup(frontmatter) || {};
}

function recursiveCleanup(val: unknown): unknown {
  if (Array.isArray(val)) {
    const cleaned = val
      .map(recursiveCleanup)
      .filter((v) => v !== undefined && v !== null);
    return cleaned.length > 0 ? cleaned : undefined;
  }
  if (val !== null && typeof val === 'object' && !(val instanceof Date)) {
    const cleaned: Record<string, unknown> = {};
    let hasProps = false;
    for (const [key, entry] of Object.entries(val)) {
      const v = recursiveCleanup(entry);
      if (v !== undefined && v !== null) {
        cleaned[key] = v;
        hasProps = true;
      }
    }
    return hasProps ? cleaned : undefined;
  }
  return val === null || val === undefined ? undefined : val;
}

function partToString(part: Part): string {
  if ('text' in part && part.text !== undefined) {
    return part.text;
  } else if ('media' in part && part.media !== undefined) {
    return `{{media url:${part.media.url}}}`;
  }

  const type =
    Object.keys(part).find(
      (k) => k !== 'metadata' && part[k as keyof Part] !== undefined
    ) || 'unknown';
  return `{{! ${type} part omitted }}`;
}
