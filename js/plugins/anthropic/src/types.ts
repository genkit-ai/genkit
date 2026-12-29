/**
 * Copyright 2024 Bloom Labs Inc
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

import type Anthropic from '@anthropic-ai/sdk';
import type { CacheControlEphemeral } from '@anthropic-ai/sdk/resources/messages';
import { GenkitError, z } from 'genkit';
import type {
  GoogleCloudBackend,
  ModelGardenPageFetcher,
} from './google-cloud.js';

export type { CacheControlEphemeral as AnthropicCacheControl };

/**
 * Internal symbol for dependency injection in tests.
 * Not part of the public API.
 * @internal
 */
export const __testClient = Symbol('testClient');

/**
 * Internal symbol for injecting the Model Garden page fetcher in tests.
 * Not part of the public API.
 * @internal
 */
export const __testModelGardenPages = Symbol('testModelGardenPages');

/**
 * Plugin configuration options for the Anthropic plugin.
 */
export interface PluginOptions {
  /**
   * The API key for Anthropic. Can be:
   * - A string: Used as the default API key for all requests
   * - `false`: Defers API key requirement to request time (must provide via config.apiKey)
   * - `undefined`: Falls back to ANTHROPIC_API_KEY environment variable
   */
  apiKey?: string | false;
  /** Default API surface for all requests unless overridden per-request. */
  apiVersion?: 'stable' | 'beta';
  /**
   * Serve Claude from somewhere other than the Anthropic API. Today:
   * `googleCloud(...)` (Vertex AI, Application Default Credentials). Model
   * names stay the same (`anthropic/<model>`). Can't be combined with
   * `apiKey`.
   */
  backend?: GoogleCloudBackend;
}

/**
 * Internal plugin options that include test client injection.
 * @internal
 */
export interface InternalPluginOptions extends PluginOptions {
  [__testClient]?: Anthropic;
  /** Lists models on the Google Cloud backend instead of Vertex AI. */
  [__testModelGardenPages]?: ModelGardenPageFetcher;
}

/**
 * Shared parameters required to construct Claude helpers.
 */
interface ClaudeHelperParamsBase {
  name: string;
  /**
   * The plugin-level API key. Can be:
   * - A string: The default API key
   * - `false`: No plugin-level key, must be provided per-request
   * - `undefined`: Will use ANTHROPIC_API_KEY env var
   */
  pluginApiKey: string | false | undefined;
  defaultApiVersion?: 'stable' | 'beta';
  /**
   * Set when the plugin uses the Google Cloud backend: gives its Vertex AI
   * client for the request's location (the plugin's location if none).
   */
  googleCloudClient?: (location?: string) => Promise<AnthropicClient>;
  /**
   * Test client for dependency injection in tests.
   * @internal
   */
  testClient?: Anthropic;
}

/**
 * Parameters for creating a Claude model action.
 */
export interface ClaudeModelParams extends ClaudeHelperParamsBase {}

/**
 * Parameters for creating a Claude runner (used by claudeRunner function).
 */
export interface ClaudeRunnerParams extends ClaudeHelperParamsBase {}

/**
 * Parameters for constructing a Runner instance (internal use).
 * @internal
 */
export interface RunnerConstructorParams {
  name: string;
  client: AnthropicClient;
  /**
   * Beta headers the beta runner sends when the request config has no
   * `betas`. Defaults to the runner's own list; the Google Cloud backend
   * passes GOOGLE_CLOUD_BETA_APIS (task budgets only, the one Vertex AI
   * needs a header for).
   */
  defaultBetas?: readonly string[];
}

/**
 * The part of an Anthropic client the runners use. Both the Anthropic API
 * client and the Vertex AI client (`AnthropicVertex`, which has no batches
 * API) provide it.
 * @internal
 */
export interface AnthropicClient {
  messages: Pick<Anthropic['messages'], 'create' | 'stream'>;
  beta: {
    messages: Pick<Anthropic['beta']['messages'], 'create' | 'stream'>;
  };
}

export const ThinkingConfigSchema = z
  .object({
    enabled: z.boolean().optional(),
    budgetTokens: z.number().min(1_024).optional(),
    adaptive: z.boolean().optional(),
    display: z.enum(['summarized', 'omitted']).optional(),
  })
  .passthrough()
  .superRefine((value, ctx) => {
    if (value.enabled && value.adaptive) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['adaptive'],
        message:
          'Cannot use both enabled and adaptive thinking modes simultaneously',
      });
    }

    if (value.enabled) {
      if (value.budgetTokens === undefined) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['budgetTokens'],
          message: 'budgetTokens is required when thinking is enabled',
        });
      } else if (!Number.isInteger(value.budgetTokens)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['budgetTokens'],
          message: 'budgetTokens must be an integer',
        });
      }
    }
  });

export const AnthropicConfigSchema = z.looseObject({
  version: z
    .string()
    .describe(
      'A specific model version to call instead of the selected model, ' +
        'e.g. `claude-sonnet-4-6`.'
    )
    .optional(),
  temperature: z
    .number()
    .describe(
      'Controls the degree of randomness in token selection. A lower value is ' +
        'good for a more predictable response. A higher value leads to more ' +
        'diverse or unexpected results.'
    )
    .optional(),
  maxOutputTokens: z
    .number()
    .describe('The maximum number of tokens to include in the response.')
    .optional(),
  topK: z
    .number()
    .describe('The maximum number of tokens to consider when sampling.')
    .optional(),
  topP: z
    .number()
    .describe(
      'Decides how many possible words to consider. A higher value means ' +
        'that the model looks at more possible words, even the less likely ' +
        'ones, which makes the generated text more diverse.'
    )
    .optional(),
  stopSequences: z
    .array(z.string())
    .max(5)
    .describe(
      'Set of character sequences (up to 5) that will stop output generation.'
    )
    .optional(),
  apiKey: z
    .string()
    .optional()
    .describe(
      'Overrides the plugin-configured API key for this request. Use this for per-request API key authentication.'
    ),
  location: z
    .string()
    .optional()
    .describe(
      'The Vertex AI location for this request, e.g. `us-east5`. Overrides the plugin location. Google Cloud backend only.'
    ),
  tool_choice: z
    .union([
      z
        .object({
          type: z.literal('auto'),
        })
        .passthrough(),
      z
        .object({
          type: z.literal('any'),
        })
        .passthrough(),
      z
        .object({
          type: z.literal('tool'),
          name: z.string(),
        })
        .passthrough(),
    ])
    .describe(
      'The tool choice to use for the request. This can be used to specify the tool to use for the request. If not specified, the model will choose the tool to use.'
    )
    .optional(),
  metadata: z
    .object({
      user_id: z.string().optional(),
    })
    .passthrough()
    .describe('The metadata to include in the request.')
    .optional(),
  /** Optional shorthand to pick API surface for this request. */
  apiVersion: z
    .enum(['stable', 'beta'])
    .optional()
    .describe(
      'The API version to use for the request. Both stable and beta features are available on the beta API surface. Setting `betas` selects the beta surface, even when the plugin default is stable.'
    ),
  betas: z
    .array(z.string())
    .optional()
    .describe(
      'Anthropic beta feature flags to send with the request. Requires the beta API, which is selected automatically when this is non-empty.'
    ),
  thinking: ThinkingConfigSchema.optional().describe(
    'The thinking configuration to use for the request. Thinking is a feature that allows the model to think about the request and provide a better response.'
  ),
  output_config: z
    .object({
      effort: z.enum(['low', 'medium', 'high', 'xhigh', 'max']).optional(),
      task_budget: z
        .object({
          type: z.literal('tokens').default('tokens'),
          total: z.number().min(20000),
        })
        .optional(),
    })
    .passthrough()
    .describe(
      'Configuration for output generation, such as setting the effort parameter and task budgets.'
    )
    .optional(),
});

export type ThinkingConfig = z.infer<typeof ThinkingConfigSchema>;
export type ClaudeConfig = z.infer<typeof AnthropicConfigSchema>;
export type AnthropicConfigSchemaType = typeof AnthropicConfigSchema;

/**
 * Media object representation with URL and optional content type.
 */
export interface Media {
  url: string;
  contentType?: string;
}

export const MediaSchema = z.object({
  url: z.string(),
  contentType: z.string().optional(),
});

export const MediaTypeSchema = z.enum([
  'image/jpeg',
  'image/png',
  'image/gif',
  'image/webp',
]);

export type MediaType = z.infer<typeof MediaTypeSchema>;

export const MEDIA_TYPES = {
  JPEG: 'image/jpeg',
  PNG: 'image/png',
  GIF: 'image/gif',
  WEBP: 'image/webp',
} as const satisfies Record<string, MediaType>;

/**
 * Resolve whether beta API should be used for this call.
 * Priority:
 *   1. request.config.apiVersion (per-request override - explicit stable or beta)
 *   2. request.config.betas (non-empty: only the beta surface can send them)
 *   3. pluginDefaultApiVersion (plugin-wide default)
 *   4. otherwise stable
 *
 * Throws when `betas` is set alongside an explicit per-request
 * `apiVersion: 'stable'`, since the stable surface would silently drop them.
 */
export function resolveBetaEnabled(
  cfg: ClaudeConfig | undefined,
  pluginDefaultApiVersion?: 'stable' | 'beta'
): boolean {
  const hasBetas = Array.isArray(cfg?.betas) && cfg.betas.length > 0;
  if (cfg?.apiVersion !== undefined) {
    if (hasBetas && cfg.apiVersion === 'stable') {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message:
          "anthropic: 'betas' requires the beta API surface, but apiVersion is 'stable'. " +
          "Remove apiVersion or set it to 'beta'.",
      });
    }
    return cfg.apiVersion === 'beta';
  }
  if (hasBetas) return true;
  if (pluginDefaultApiVersion === 'beta') return true;
  return false;
}

/** Plain text document source. */
export interface AnthropicTextSource {
  type: 'text';
  data: string;
  mediaType?: string;
}

/** Base64-encoded document source (e.g., PDF). */
export interface AnthropicBase64Source {
  type: 'base64';
  data: string;
  mediaType: string;
}

/** File reference source (from Files API). */
export interface AnthropicFileSource {
  type: 'file';
  fileId: string;
}

/** Custom content blocks for granular citation control. */
export interface AnthropicContentSource {
  type: 'content';
  content: Array<
    | { type: 'text'; text: string }
    | {
        type: 'image';
        source: { type: 'base64'; mediaType: string; data: string };
      }
  >;
}

/** URL source for PDFs. */
export interface AnthropicURLSource {
  type: 'url';
  url: string;
}

/** Union of all document source types. */
export type AnthropicDocumentSource =
  | AnthropicTextSource
  | AnthropicBase64Source
  | AnthropicFileSource
  | AnthropicContentSource
  | AnthropicURLSource;

/** Options for creating an Anthropic document with optional citations. */
export interface AnthropicDocumentOptions {
  source: AnthropicDocumentSource;
  title?: string;
  context?: string;
  citations?: { enabled: boolean };
}

/** Citation from a plain text document (character indices). */
export interface CharLocationCitation {
  type: 'char_location';
  citedText: string;
  documentIndex: number;
  documentTitle?: string;
  fileId?: string;
  startCharIndex: number;
  endCharIndex: number;
}

/** Citation from a PDF document (page numbers). */
export interface PageLocationCitation {
  type: 'page_location';
  citedText: string;
  documentIndex: number;
  documentTitle?: string;
  fileId?: string;
  startPageNumber: number;
  endPageNumber: number;
}

/** Citation from a custom content document (block indices). */
export interface ContentBlockLocationCitation {
  type: 'content_block_location';
  citedText: string;
  documentIndex: number;
  documentTitle?: string;
  fileId?: string;
  startBlockIndex: number;
  endBlockIndex: number;
}

/** Union of all citation types for documents. */
export type AnthropicCitation =
  CharLocationCitation | PageLocationCitation | ContentBlockLocationCitation;

/**
 * Calculates the API key to use for a request.
 * Priority:
 *   1. Request config apiKey (per-request override)
 *   2. Plugin apiKey (if not false)
 *   3. ANTHROPIC_API_KEY environment variable
 *
 * @throws Error if no API key is available
 */
export function calculateApiKey(
  pluginApiKey: string | false | undefined,
  requestApiKey: string | undefined
): string {
  // 1. Request-level API key (highest priority)
  if (requestApiKey) {
    return requestApiKey;
  }

  // If apiKey is explicitly false at plugin level, we require it per-request.
  // Since requestApiKey is not present at this point, we must throw.
  if (pluginApiKey === false) {
    throw new Error(
      'Anthropic API key must be provided via config.apiKey when plugin is initialized with apiKey: false.'
    );
  }

  // 2. Plugin-level API key
  if (pluginApiKey) {
    return pluginApiKey;
  }

  // 3. Environment variable (lowest priority)
  const envApiKey = process.env.ANTHROPIC_API_KEY;
  if (envApiKey) {
    return envApiKey;
  }

  throw new Error(
    'Anthropic API key is required. Provide it via config.apiKey, plugin options, or ANTHROPIC_API_KEY environment variable.'
  );
}
