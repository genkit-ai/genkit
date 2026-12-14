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

import type {
  ContentBlock,
  PromptMessage,
} from '@modelcontextprotocol/sdk/types.js';
import { type MessageData, type Part } from 'genkit';

const ROLE_MAP = {
  user: 'user',
  assistant: 'model',
} as const;

/**
 * Converts an MCP (Model Context Protocol) PromptMessage into Genkit's
 * MessageData format. This involves mapping MCP roles (user, assistant) to
 * Genkit roles (user, model) and transforming the MCP content part into a
 * Genkit Part.
 *
 * @param message The MCP PromptMessage to convert.
 * @returns The corresponding Genkit MessageData object.
 */
export function fromMcpPromptMessage(message: PromptMessage): MessageData {
  return {
    role: ROLE_MAP[message.role],
    content: [fromMcpPart(message.content)],
  };
}

/**
 * Converts an MCP content block (`text`, `image`, `audio`, embedded `resource`,
 * or `resource_link`) into a Genkit Part.
 * - Text blocks are mapped to text parts.
 * - Image and audio blocks are mapped to media parts with base64 data URLs.
 * - Embedded resource blocks with inline `text` or `blob` are mapped to text or
 *   media parts, with `uri` (and `mimeType` for text) preserved under
 *   `metadata.mcp`; embedded resources without an inline payload fall back to a
 *   resource reference part.
 * - Resource links are mapped to resource reference parts with link metadata
 *   preserved under `metadata.mcp`.
 * - Any block annotations are preserved under `metadata.mcp.annotations`.
 *
 * @param part The MCP content block to convert.
 * @returns The corresponding Genkit Part.
 */
export function fromMcpPart(part: ContentBlock): Part {
  const annotations =
    'annotations' in part && part.annotations
      ? { annotations: part.annotations }
      : {};
  const withMcp = (out: Part, mcp: Record<string, unknown> = {}): Part => {
    const meta = { ...annotations, ...mcp };
    return Object.keys(meta).length ? { ...out, metadata: { mcp: meta } } : out;
  };
  const dataUrl = (mimeType: string | undefined, data: string) => {
    // mimeType is optional on embedded resources; providers need one.
    const type = mimeType || 'application/octet-stream';
    return { url: `data:${type};base64,${data}`, contentType: type };
  };

  switch (part.type) {
    case 'text':
      return withMcp({ text: part.text });
    case 'image':
    case 'audio':
      return withMcp({ media: dataUrl(part.mimeType, part.data) });
    case 'resource': {
      const { uri, mimeType } = part.resource;
      if ('text' in part.resource && typeof part.resource.text === 'string') {
        return withMcp(
          { text: part.resource.text },
          { uri, ...(mimeType ? { mimeType } : {}) }
        );
      }
      if ('blob' in part.resource && typeof part.resource.blob === 'string') {
        return withMcp(
          { media: dataUrl(mimeType, part.resource.blob) },
          { uri }
        );
      }
      return withMcp({ resource: { uri } });
    }
    case 'resource_link': {
      const { uri, name, title, mimeType, description, size } = part;
      return withMcp(
        { resource: { uri } },
        Object.fromEntries(
          Object.entries({ name, title, mimeType, description, size }).filter(
            ([, v]) => v !== undefined
          )
        )
      );
    }
    default:
      return { text: JSON.stringify(part) };
  }
}
