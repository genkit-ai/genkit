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

import JSON5 from 'json5';
import type { JSONSchema } from '../../core/index.js';
import { extractJson } from '../extract.js';
import type { Formatter } from './types.js';

export const jsonFormatter: Formatter<unknown, unknown> = {
  name: 'json',
  config: {
    format: 'json',
    contentType: 'application/json',
    constrained: true,
    defaultInstructions: false,
  },
  handler: (schema) => {
    let instructions: string | undefined;

    if (schema) {
      instructions = `Output should be in JSON format and conform to the following schema:

\`\`\`
${JSON.stringify(schema)}
\`\`\`
`;
    }
    const scalar = hasScalarRoot(schema);
    return {
      // A scalar root is left to the final message: any prefix of a number
      // is a number too, so a partial scalar can't be told from a whole one,
      // and brackets inside a string answer aren't the output.
      parseChunk: (chunk) => {
        return scalar ? null : extractJson(chunk.accumulatedText);
      },

      parseMessage: (message) => {
        // For a scalar root the whole text is tried first: extractJson would
        // pick an array or object out of a single-quoted string answer.
        if (scalar) {
          const whole = parseWholeText(message.text);
          if (whole !== null) return whole;
        }
        return extractJson(message.text);
      },

      instructions,
    };
  },
};

/**
 * Whether the schema's root is a number, boolean or string (enums and consts
 * included, with or without a `type`) rather than an object or array. A union counts when every branch does, so
 * nullable and optional scalars are included. A root without a `type`, such
 * as a `$ref`, doesn't count.
 */
function hasScalarRoot(schema?: JSONSchema): boolean {
  if (!schema || typeof schema !== 'object') return false;
  if ('const' in schema) return isScalar(schema.const);
  if (Array.isArray(schema.enum) && schema.enum.length > 0) {
    return schema.enum.every(isScalar);
  }
  const type = schema.type;
  if (typeof type === 'string') return type !== 'object' && type !== 'array';
  if (Array.isArray(type)) {
    return (
      type.length > 0 && !type.some((t) => t === 'object' || t === 'array')
    );
  }
  const branches = schema.anyOf ?? schema.oneOf;
  if (!Array.isArray(branches)) return false;
  // zod writes an optional value as anyOf [{not: {}}, value].
  const values = branches.filter(
    (b: JSONSchema) => !(b?.not && Object.keys(b.not).length === 0)
  );
  return values.length > 0 && values.every(hasScalarRoot);
}

/**
 * `text`, without whitespace or a code fence around it, as one JSON value.
 * JSON5, as extractJson uses, but NaN and Infinity are refused: JSON has no
 * way to write them, so they'd come back as null.
 */
function parseWholeText(text: string): unknown {
  const trimmed = text.trim();
  // Any language tag, kept apart from the value by whitespace so ```true```
  // still reads as true. One unbounded group keeps the match linear; JSON5
  // ignores the whitespace around the value.
  const fenced = /^```(?:[A-Za-z][\w-]*(?=\s))?([\s\S]*)```$/.exec(trimmed);
  let value: unknown;
  try {
    value = JSON5.parse(fenced ? fenced[1] : trimmed);
  } catch {
    return null;
  }
  return typeof value === 'number' && !Number.isFinite(value) ? null : value;
}

function isScalar(value: unknown): boolean {
  return value === null || typeof value !== 'object';
}
