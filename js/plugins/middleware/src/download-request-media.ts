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

import {
  GenkitError,
  generateMiddleware,
  z,
  type GenerateMiddleware,
  type Part,
} from 'genkit';

/** Config schema for the {@link downloadRequestMedia} middleware. */
export const DownloadRequestMediaOptionsSchema = z.object({
  /**
   * Maximum response size in bytes to download. Responses larger than this
   * limit throw an error.
   */
  maxBytes: z
    .number()
    .int()
    .positive()
    .optional()
    .describe('Maximum response size in bytes to download.'),
  /**
   * Hostnames whose HTTP(S) media URLs should be left untouched (for example
   * `['youtube.com', 'www.youtube.com', 'youtu.be']`).
   */
  skipHosts: z
    .array(z.string())
    .optional()
    .describe('Hostnames whose HTTP(S) media URLs should be left untouched.'),
});

/** Options for the {@link downloadRequestMedia} middleware. */
export type DownloadRequestMediaOptions = z.infer<
  typeof DownloadRequestMediaOptionsSchema
>;

/**
 * Names a media URL in an error message by scheme, host and path. A signed URL
 * carries its credential in the query string, and some carry one before the
 * host; an error message ends up in logs, traces and the response.
 */
function redactUrl(url: string): string {
  try {
    const parsed = new URL(url);
    return `${parsed.protocol}//${parsed.host}${parsed.pathname}`;
  } catch {
    return '(invalid URL)';
  }
}

async function readBytesWithLimit(
  response: Response,
  url: string,
  maxBytes?: number
): Promise<Buffer> {
  if (maxBytes !== undefined) {
    const contentLength = response.headers.get('content-length');
    if (contentLength !== null && Number(contentLength) > maxBytes) {
      await response.body?.cancel();
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Media '${redactUrl(url)}' exceeds maxBytes limit of ${maxBytes} bytes.`,
      });
    }
  }

  if (!response.body || maxBytes === undefined) {
    const arrayBuffer = await response.arrayBuffer();
    if (maxBytes !== undefined && arrayBuffer.byteLength > maxBytes) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Media '${redactUrl(url)}' exceeds maxBytes limit of ${maxBytes} bytes.`,
      });
    }
    return Buffer.from(arrayBuffer);
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel();
        throw new GenkitError({
          status: 'INVALID_ARGUMENT',
          message: `Media '${redactUrl(url)}' exceeds maxBytes limit of ${maxBytes} bytes.`,
        });
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  return Buffer.concat(chunks, total);
}

/**
 * Generate middleware that downloads referenced HTTP(S) media URLs in model
 * requests and inlines them as `data:` URIs. Useful for models or providers
 * that do not fetch remote HTTP(S) media URLs directly.
 *
 * ```ts
 * import { downloadRequestMedia } from '@genkit-ai/middleware';
 *
 * await ai.generate({
 *   model,
 *   prompt: [{ media: { url: 'https://example.com/photo.jpg' } }],
 *   use: [downloadRequestMedia({ maxBytes: 20 * 1024 * 1024 })],
 * });
 * ```
 */
export const downloadRequestMedia: GenerateMiddleware<
  typeof DownloadRequestMediaOptionsSchema
> = generateMiddleware(
  {
    name: 'downloadRequestMedia',
    description:
      'Downloads HTTP(S) media URLs in model requests and inlines them as base64 data URIs.',
    configSchema: DownloadRequestMediaOptionsSchema,
  },
  ({ config }) => {
    const maxBytes = config?.maxBytes;
    const skipHosts = config?.skipHosts?.length
      ? new Set(config.skipHosts.map((h) => h.toLowerCase()))
      : undefined;

    return {
      model: async (req, ctx, next) => {
        const hasHttpMedia = req.messages.some((m) =>
          m.content.some(
            (p) =>
              p.media &&
              (p.media.url.startsWith('http://') ||
                p.media.url.startsWith('https://'))
          )
        );
        if (!hasHttpMedia) {
          return next(req, ctx);
        }

        const messages = await Promise.all(
          req.messages.map(async (message) => {
            const content: Part[] = await Promise.all(
              message.content.map(async (part) => {
                if (
                  !part.media ||
                  (!part.media.url.startsWith('http://') &&
                    !part.media.url.startsWith('https://'))
                ) {
                  return part;
                }

                if (skipHosts) {
                  try {
                    const hostname = new URL(
                      part.media.url
                    ).hostname.toLowerCase();
                    if (skipHosts.has(hostname)) {
                      return part;
                    }
                  } catch {
                    // Invalid URL: let fetch surface the error.
                  }
                }

                const response = await fetch(part.media.url, {
                  signal: ctx.abortSignal,
                });
                if (!response.ok) {
                  // The reply to a failed request is not the media, and
                  // maxBytes does not cover it: drop it unread.
                  await response.body?.cancel().catch(() => {});
                  throw new Error(
                    `HTTP error downloading media '${redactUrl(part.media.url)}': ${response.status} ${response.statusText}`.trimEnd()
                  );
                }

                const contentType =
                  part.media.contentType ||
                  response.headers.get('content-type') ||
                  '';
                const bytes = await readBytesWithLimit(
                  response,
                  part.media.url,
                  maxBytes
                );

                return {
                  ...part,
                  media: {
                    contentType,
                    url: `data:${contentType};base64,${bytes.toString('base64')}`,
                  },
                };
              })
            );

            return { ...message, content };
          })
        );

        return next({ ...req, messages }, ctx);
      },
    };
  }
);
