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

import type { BaseAnthropic } from '@anthropic-ai/sdk';
import { GenkitError, getClientHeader, z } from 'genkit';
import type { AnthropicClient } from './types.js';

/**
 * Where Claude runs when the plugin uses Google Cloud (Vertex AI) instead of
 * the Anthropic API.
 */
export interface GoogleCloudOptions {
  /**
   * Google Cloud project ID. Defaults to `GOOGLE_CLOUD_PROJECT`, then
   * `GCLOUD_PROJECT`, then the Anthropic Vertex SDK's own lookup
   * (`ANTHROPIC_VERTEX_PROJECT_ID`, then the project of the Application
   * Default Credentials).
   */
  projectId?: string;
  /**
   * Vertex AI location. Defaults to `GOOGLE_CLOUD_LOCATION`, then
   * `GCLOUD_LOCATION`, then `global` (every project that enables Claude gets
   * quota on the global endpoint; regional endpoints need regional quota).
   */
  location?: string;
}

/** A Google Cloud backend, made with {@link googleCloud}. */
export interface GoogleCloudBackend extends GoogleCloudOptions {
  kind: 'googleCloud';
}

/**
 * Every key of {@link GoogleCloudBackend}. A Record over its keys, so adding
 * an option without listing it here fails to compile.
 */
const BACKEND_KEYS: Record<keyof GoogleCloudBackend, true> = {
  kind: true,
  projectId: true,
  location: true,
};

/**
 * The keys of `backend` the plugin doesn't know, among those that are set.
 * A typo, or another package's `googleCloud()` with options of its own (its
 * object can type-check here too), would otherwise be ignored silently. A key
 * left undefined sets nothing, so it isn't reported.
 */
export function unknownBackendOptions(backend: GoogleCloudBackend): string[] {
  return Object.entries(backend)
    .filter(
      ([key, value]) =>
        value !== undefined &&
        !Object.prototype.hasOwnProperty.call(BACKEND_KEYS, key)
    )
    .map(([key]) => key);
}

/**
 * Serves Claude from Google Cloud (Vertex AI) with Application Default
 * Credentials. Needs the optional `@anthropic-ai/vertex-sdk` package.
 *
 * @example
 * ```ts
 * import { anthropic, googleCloud } from '@genkit-ai/anthropic';
 *
 * const ai = genkit({
 *   plugins: [anthropic({ backend: googleCloud({ projectId: 'my-project' }) })],
 * });
 * ```
 */
export function googleCloud(
  options: GoogleCloudOptions = {}
): GoogleCloudBackend {
  return { ...options, kind: 'googleCloud' };
}

/** Where requests go, after the defaults are applied. */
export interface ResolvedGoogleCloud {
  /** Undefined: left to the Anthropic Vertex SDK (see GoogleCloudOptions). */
  projectId?: string;
  location: string;
}

const DEFAULT_LOCATION = 'global';

/**
 * What a Vertex AI location looks like: a DNS label (lowercase letters,
 * digits, single inner hyphens; at most 63 characters, the longest real
 * region is 23). The location goes into the host that gets the access token
 * (`<loc>-aiplatform.googleapis.com`, `aiplatform.<loc>.rep.googleapis.com`,
 * or the global host), and this shape keeps that host inside
 * googleapis.com. A well-formed but unknown location just fails at Google.
 */
const LOCATION_SHAPE = /^[a-z0-9]+(-[a-z0-9]+)*$/;
const MAX_LOCATION_LENGTH = 63;

/** Throws unless `location` looks like a Vertex AI location. */
function checkLocation(location: string): void {
  if (location.length > MAX_LOCATION_LENGTH || !LOCATION_SHAPE.test(location)) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `${JSON.stringify(location)} is not a valid Vertex AI location: use global, us, eu or a region such as us-east5.`,
    });
  }
}

export function resolveGoogleCloud(
  backend: GoogleCloudBackend
): ResolvedGoogleCloud {
  return {
    projectId:
      backend.projectId ||
      process.env.GOOGLE_CLOUD_PROJECT ||
      process.env.GCLOUD_PROJECT ||
      undefined,
    location:
      backend.location ||
      process.env.GOOGLE_CLOUD_LOCATION ||
      process.env.GCLOUD_LOCATION ||
      DEFAULT_LOCATION,
  };
}

const VERTEX_SDK = '@anthropic-ai/vertex-sdk';

/** Genkit's client header, as the Gemini plugins send it to Google Cloud. */
function genkitClientHeader(): string {
  if (process.env.MONOSPACE_ENV === 'true') {
    return getClientHeader() + ' firebase-studio-vm';
  }
  return getClientHeader();
}

/**
 * The plugin's Vertex AI client: what the runners use, plus the SDK's generic
 * `get`, which lists models with the client's credentials.
 */
export type GoogleCloudClient = AnthropicClient & Pick<BaseAnthropic, 'get'>;

/**
 * Makes the Vertex AI client. The SDK is an optional peer dependency, so it's
 * loaded only when the Google Cloud backend is used. The SDK gets the access
 * token from Application Default Credentials and refreshes it as needed.
 */
export async function createGoogleCloudClient(
  resolved: ResolvedGoogleCloud
): Promise<GoogleCloudClient> {
  checkLocation(resolved.location);
  let sdk: typeof import('@anthropic-ai/vertex-sdk');
  try {
    sdk = await import('@anthropic-ai/vertex-sdk');
  } catch (e) {
    throw new GenkitError({
      status: 'FAILED_PRECONDITION',
      message: `Claude on Google Cloud needs the ${VERTEX_SDK} package: npm install ${VERTEX_SDK}. (${e instanceof Error ? e.message : String(e)})`,
    });
  }
  return new sdk.AnthropicVertex({
    region: resolved.location,
    projectId: resolved.projectId,
    defaultHeaders: { 'X-Goog-Api-Client': genkitClientHeader() },
  });
}

/**
 * Most clients the provider keeps. `config.location` may come from user
 * input, so the cache is bounded; real apps use a few locations.
 */
const MAX_CACHED_CLIENTS = 50;

/**
 * Returns a function that gives the plugin's Vertex AI client for a location
 * (the request's `config.location`, else the plugin's location). A client
 * covers one region, so there is one per location, made on first use (so the
 * SDK and credentials load only when Claude is called). A failed attempt
 * isn't kept, so the next request tries again. The backend is resolved on
 * every call and clients are kept per project and location, so env vars set
 * after the plugin is made still apply.
 */
export function googleCloudClientProvider(
  backend: GoogleCloudBackend
): (location?: string) => Promise<GoogleCloudClient> {
  const clients = new Map<string, Promise<GoogleCloudClient>>();
  return (location) => {
    const defaults = resolveGoogleCloud(backend);
    const resolved = { ...defaults, location: location || defaults.location };
    // Before caching, so malformed locations never get a client or a cache entry.
    try {
      checkLocation(resolved.location);
    } catch (e) {
      return Promise.reject(e);
    }
    // JSON keeps the pair unambiguous; an unknown project (left to the SDK)
    // is null.
    const key = JSON.stringify([resolved.projectId ?? null, resolved.location]);
    let client = clients.get(key);
    if (!client) {
      // Full: drop the oldest entry (a Map keeps insertion order).
      if (clients.size >= MAX_CACHED_CLIENTS) {
        const oldest = clients.keys().next();
        if (!oldest.done) clients.delete(oldest.value);
      }
      const attempt = createGoogleCloudClient(resolved);
      client = attempt;
      clients.set(key, attempt);
      attempt.catch(() => {
        if (clients.get(key) === attempt) clients.delete(key);
      });
    }
    return client;
  };
}

/**
 * Fetches one page of the Model Garden list of Claude models (the next page
 * when given the previous page's `nextPageToken`) and returns the response
 * body as received.
 */
export type ModelGardenPageFetcher = (pageToken?: string) => Promise<unknown>;

/**
 * Model Garden's list of Anthropic models. Listing isn't location-specific,
 * so it always goes to the global host.
 */
const MODEL_GARDEN_URL =
  'https://aiplatform.googleapis.com/v1beta1/publishers/anthropic/models';

/**
 * Fetches Model Garden pages with the plugin's Vertex AI client, so the
 * client's credentials (and token refresh) are used. The SDK sends absolute
 * URLs as given and adds the auth headers to every request.
 *
 * @param projectId The project billed for the call, sent as
 *   `x-goog-user-project`. Left out when unknown: the credentials may carry a
 *   quota project, which the auth headers then send instead.
 */
export function modelGardenPageFetcher(
  getClient: () => Promise<Pick<BaseAnthropic, 'get'>>,
  projectId: string | undefined
): ModelGardenPageFetcher {
  return async (pageToken) => {
    const client = await getClient();
    return client.get<unknown>(MODEL_GARDEN_URL, {
      query: pageToken ? { pageSize: 100, pageToken } : { pageSize: 100 },
      headers: projectId ? { 'x-goog-user-project': projectId } : undefined,
    });
  };
}

const ModelGardenPageSchema = z.object({
  // Left out of the response when there are no models.
  publisherModels: z.array(z.object({ name: z.string() })).optional(),
  nextPageToken: z.string().optional(),
});

const ANTHROPIC_MODEL_NAME = /^publishers\/anthropic\/models\/([^/]+)$/;

/**
 * Lists the IDs of the Claude models Model Garden offers (e.g.
 * `claude-haiku-4-5`), following `nextPageToken` through every page.
 */
export async function listModelGardenModelIds(
  fetchPage: ModelGardenPageFetcher
): Promise<string[]> {
  const ids: string[] = [];
  const seenTokens = new Set<string>();
  let pageToken: string | undefined;
  do {
    const parsed = ModelGardenPageSchema.safeParse(await fetchPage(pageToken));
    if (!parsed.success) {
      throw new GenkitError({
        status: 'INTERNAL',
        message: `Unexpected response from the Vertex AI Model Garden models list: ${parsed.error.message}`,
      });
    }
    for (const { name } of parsed.data.publisherModels ?? []) {
      const id = ANTHROPIC_MODEL_NAME.exec(name)?.[1];
      if (id) ids.push(id);
    }
    pageToken = parsed.data.nextPageToken || undefined;
    // A token seen before would page forever.
    if (pageToken) {
      if (seenTokens.has(pageToken)) {
        throw new GenkitError({
          status: 'INTERNAL',
          message: `The Vertex AI Model Garden models list repeated the page token ${pageToken}.`,
        });
      }
      seenTokens.add(pageToken);
    }
  } while (pageToken);
  return ids;
}
