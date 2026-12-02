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

import {
  GenkitError,
  StatusNameSchema,
  z,
  type StatusName,
} from '@genkit-ai/core';
import { logger } from '@genkit-ai/core/logging';
import { injectInstructions } from './formats/index.js';
import {
  generateMiddleware,
  type GenerateMiddleware,
} from './generate/middleware.js';
import type { MediaPart, MessageData, Part } from './model.js';

export {
  MiddlewareDescSchema,
  generateMiddleware,
  type GenerateMiddleware,
  type GenerateMiddlewareArgument,
  type GenerateMiddlewareDef,
  type MiddlewareDesc,
  type MiddlewareFnOptions,
} from './generate/middleware.js';

/** Config schema for the {@link retry} middleware. */
export const RetryOptionsSchema = z.looseObject({
  /**
   * The maximum number of times to retry a failed request.
   * @default 3
   */
  maxRetries: z
    .number()
    .gt(0)
    .optional()
    .describe('The maximum number of times to retry a failed request.'),
  /**
   * An array of `StatusName` values that should trigger a retry.
   * @default ['UNAVAILABLE', 'DEADLINE_EXCEEDED', 'RESOURCE_EXHAUSTED', 'ABORTED', 'INTERNAL']
   */
  statuses: z
    .array(StatusNameSchema)
    .optional()
    .describe('An array of StatusName values that should trigger a retry.'),
  /**
   * The initial delay between retries, in milliseconds.
   * @default 1000
   */
  initialDelayMs: z
    .number()
    .optional()
    .describe('The initial delay between retries, in milliseconds.'),
  /**
   * The maximum delay between retries, in milliseconds.
   * @default 60000
   */
  maxDelayMs: z
    .number()
    .gt(0)
    .optional()
    .describe('The maximum delay between retries, in milliseconds.'),
  /**
   * The factor by which the delay increases after each retry (exponential backoff).
   * @default 2
   */
  backoffFactor: z
    .number()
    .gt(0)
    .optional()
    .describe(
      'The factor by which the delay increases after each retry (exponential backoff).'
    ),
  /**
   * Whether to disable jitter on the delay. Jitter adds a random factor to the
   * delay to help prevent a "thundering herd" of clients all retrying at the
   * same time.
   * @default false
   */
  noJitter: z
    .boolean()
    .optional()
    .describe(
      'Whether to disable jitter on the delay. Jitter adds a random factor to the delay to help prevent a "thundering herd" of clients all retrying at the same time.'
    ),
});

/** Options for the {@link retry} middleware. */
export type RetryOptions = z.infer<typeof RetryOptionsSchema>;

const DEFAULT_RETRY_STATUSES: StatusName[] = [
  'UNAVAILABLE',
  'DEADLINE_EXCEEDED',
  'RESOURCE_EXHAUSTED',
  'ABORTED',
  'INTERNAL',
];

/**
 * Error names that should never be retried, even when the error is not a GenkitError.
 * - AbortError: User explicitly cancelled the operation via AbortController.
 * - ToolInterruptError: Deliberate control-flow signal for tool interrupt handling.
 */
const NEVER_RETRY_ERROR_NAMES = ['AbortError', 'ToolInterruptError'];

let __setTimeout: (
  callback: (...args: any[]) => void,
  ms?: number
) => NodeJS.Timeout = setTimeout;

/**
 * FOR TESTING ONLY.
 * @internal
 */
export const TEST_ONLY = {
  setRetryTimeout(
    impl: (callback: (...args: any[]) => void, ms?: number) => NodeJS.Timeout
  ) {
    __setTimeout = impl;
  },
};

/**
 * Creates a middleware that retries model requests on transient error statuses.
 *
 * ```ts
 * import { retry } from 'genkit/middleware';
 *
 * const { text } = await ai.generate({
 *   model: googleAI.model('gemini-flash-latest'),
 *   prompt: 'You are a helpful AI assistant named Walt, say hello',
 *   use: [
 *     retry({
 *       maxRetries: 2,
 *       initialDelayMs: 1000,
 *       backoffFactor: 2,
 *     }),
 *   ],
 * });
 * ```
 */
export const retry: GenerateMiddleware<typeof RetryOptionsSchema> =
  generateMiddleware(
    {
      name: 'retry',
      description:
        'Retries a request a specified number of times when a specific set of errors occurs',
      configSchema: RetryOptionsSchema,
    },
    (options) => {
      const {
        maxRetries = 3,
        statuses = DEFAULT_RETRY_STATUSES,
        initialDelayMs = 1000,
        maxDelayMs = 60000,
        backoffFactor = 2,
        noJitter = false,
      } = options.config || {};

      return {
        model: async (req, ctx, next) => {
          let lastError: unknown;
          let currentDelay = initialDelayMs;
          for (let i = 0; i <= maxRetries; i++) {
            try {
              return await next(req, ctx);
            } catch (e) {
              lastError = e;
              const error = e as Error;
              if (i < maxRetries) {
                let shouldRetry = false;
                let reason = '';
                if (NEVER_RETRY_ERROR_NAMES.includes(error?.name)) {
                  shouldRetry = false;
                  reason = `error name "${error?.name}" is non-retryable`;
                } else if (error instanceof GenkitError) {
                  if ((statuses as string[]).includes(error.status)) {
                    shouldRetry = true;
                  } else {
                    reason = `status "${error.status}" is not retryable`;
                  }
                } else {
                  shouldRetry = true;
                }

                if (shouldRetry) {
                  let delay = currentDelay;
                  // Honor provider's Retry-After if available
                  if (
                    error instanceof GenkitError &&
                    error.responseMetadata?.retryAfterMs
                  ) {
                    delay = Math.max(
                      delay,
                      error.responseMetadata.retryAfterMs
                    );
                  }
                  if (!noJitter) {
                    delay = delay + 1000 * Math.pow(2, i) * Math.random();
                  }
                  const maxLimit =
                    error instanceof GenkitError &&
                    error.responseMetadata?.retryAfterMs
                      ? Math.max(
                          maxDelayMs,
                          error.responseMetadata.retryAfterMs
                        )
                      : maxDelayMs;
                  delay = Math.min(delay, maxLimit);
                  logger.warn(
                    `Retry ${i + 1} of ${maxRetries} in ${Math.round(delay)}ms due to error: ${error?.message || String(error)}`,
                    {
                      'genkit.middleware.name': 'retry',
                      'genkit.middleware.retry.attempt': i + 1,
                      'genkit.middleware.retry.max_attempts': maxRetries,
                      'genkit.middleware.retry.delay_ms': Math.round(delay),
                    },
                    error
                  );
                  await new Promise((resolve) => __setTimeout(resolve, delay));
                  currentDelay = Math.min(
                    currentDelay * backoffFactor,
                    maxDelayMs
                  );
                  continue;
                } else {
                  logger.warn(
                    `Retry skipped for ${error?.message || String(error)} because of ${reason}`,
                    {
                      'genkit.middleware.name': 'retry',
                      'genkit.middleware.retry.skipped_reason': reason,
                      'genkit.middleware.retry.max_attempts': maxRetries,
                    },
                    error
                  );
                }
              } else {
                logger.warn(
                  `Retry attempts exhausted (${maxRetries}). Last error: ${error?.message || String(error)}`,
                  {
                    'genkit.middleware.name': 'retry',
                    'genkit.middleware.retry.max_attempts': maxRetries,
                  },
                  error
                );
              }
              throw error;
            }
          }
          throw lastError;
        },
      };
    }
  );

/** Config schema for the {@link foldToolResponseContent} middleware. */
export const FoldToolResponseContentOptionsSchema = z.object({
  media: z
    .boolean()
    .describe(
      'Whether the model accepts media in user messages. When true, media parts ' +
        'from tool responses are sent in a user message right after the tool ' +
        'message; otherwise they are replaced with a text note. Defaults to true.'
    )
    .optional(),
});

/** Options for the {@link foldToolResponseContent} middleware. */
export type FoldToolResponseContentOptions = z.infer<
  typeof FoldToolResponseContentOptionsSchema
>;

/**
 * Generate middleware that folds `toolResponse.content` into what models
 * without native support for multipart tool responses can consume:
 *
 * - text parts (and resource parts, as a line with their URI) are appended to
 *   the tool response `output`;
 * - media parts are sent in a user message right after the tool message, or
 *   replaced with a text note when `media` is false.
 *
 * Opt-in workaround for model providers that don't handle multipart tool
 * responses themselves: pass `use: [foldToolResponseContent()]` to `generate()`.
 */
export const foldToolResponseContent: GenerateMiddleware<
  typeof FoldToolResponseContentOptionsSchema
> = generateMiddleware(
  {
    name: 'foldToolResponseContent',
    description:
      'Folds toolResponse.content into tool output text and trailing user media messages for models without native multipart tool response support.',
    configSchema: FoldToolResponseContentOptionsSchema,
  },
  ({ config }) => {
    const mediaSupported = config?.media ?? true;
    return {
      model: (req, ctx, next) => {
        if (
          !req.messages.some((m) =>
            m.content.some((p) => p.toolResponse?.content !== undefined)
          )
        ) {
          return next(req, ctx);
        }
        const messages: MessageData[] = [];
        for (const message of req.messages) {
          const media: Part[] = [];
          const content = message.content.map((part): Part => {
            if (!part.toolResponse || part.toolResponse.content === undefined) {
              return part;
            }
            // `content` is always removed: providers without native support may
            // reject the field even when it's empty.
            const { content: toolContent, ...toolResponse } = part.toolResponse;
            const notes: string[] = [];
            const toolMedia: MediaPart[] = [];
            for (const p of toolContent) {
              if (p.text !== undefined) notes.push(p.text);
              else if (p.resource) notes.push(`Resource: ${p.resource.uri}`);
              else if (p.media && mediaSupported)
                toolMedia.push(p as MediaPart);
              else if (p.media) {
                notes.push(
                  `[${p.media.contentType || 'media'} omitted: the model does not accept media]`
                );
              } else notes.push(JSON.stringify(p.data ?? p));
            }
            if (toolMedia.length) {
              media.push(
                { text: `Media returned by tool "${toolResponse.name}":` },
                ...toolMedia
              );
              notes.push(
                `[${toolMedia.length} media part(s) follow in the next message]`
              );
            }
            return {
              ...part,
              toolResponse: {
                ...toolResponse,
                output: foldText(toolResponse.output, notes.join('\n')),
              },
            };
          });
          messages.push({ ...message, content });
          if (media.length) messages.push({ role: 'user', content: media });
        }
        return next({ ...req, messages }, ctx);
      },
    };
  }
);

/**
 * Appends text to a tool output. Strings are concatenated; any other output is
 * kept under `output` next to the text, so neither is lost.
 */
function foldText(output: unknown, text: string): unknown {
  if (!text) return output;
  if (output === undefined || output === null || output === '') return text;
  if (typeof output === 'string') return `${output}\n\n${text}`;
  return { output, text };
}

/** Config schema for the {@link simulateConstrainedGeneration} middleware. */
export const SimulateConstrainedGenerationOptionsSchema = z.object({
  instructionsTemplate: z
    .string()
    .describe(
      'Custom instructions template with a `{{schema}}` placeholder that will be replaced with the JSON schema.'
    )
    .optional(),
});

/** Options for the {@link simulateConstrainedGeneration} middleware. */
export type SimulateConstrainedGenerationOptions = z.infer<
  typeof SimulateConstrainedGenerationOptionsSchema
>;

const DEFAULT_CONSTRAINED_GENERATION_TEMPLATE = `Output should be in JSON format and conform to the following schema:

\`\`\`
{{schema}}
\`\`\`
`;

/**
 * Generate middleware that simulates constrained JSON generation by injecting
 * schema instructions into the prompt and disabling native constrained output
 * on the underlying model request.
 *
 * Opt-in workaround for models that do not natively support constrained JSON
 * output: pass `use: [simulateConstrainedGeneration()]` to `generate()`.
 */
export const simulateConstrainedGeneration: GenerateMiddleware<
  typeof SimulateConstrainedGenerationOptionsSchema
> = generateMiddleware(
  {
    name: 'simulateConstrainedGeneration',
    description:
      'Simulates constrained JSON generation by injecting schema instructions into the prompt.',
    configSchema: SimulateConstrainedGenerationOptionsSchema,
  },
  ({ config }) => {
    const template =
      config?.instructionsTemplate ?? DEFAULT_CONSTRAINED_GENERATION_TEMPLATE;
    return {
      model: (req, ctx, next) => {
        if (req.output?.constrained && req.output?.schema) {
          const instructions = template.replace(
            '{{schema}}',
            JSON.stringify(req.output.schema)
          );
          const {
            format: _format,
            contentType: _contentType,
            schema: _schema,
            ...restOutput
          } = req.output;
          req = {
            ...req,
            messages: injectInstructions(req.messages, instructions),
            output: {
              ...restOutput,
              // We're simulating it, so to the underlying model it's unconstrained.
              constrained: false,
            },
          };
        }
        return next(req, ctx);
      },
    };
  }
);
