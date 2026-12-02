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

/**
 * Serve Genkit actions over HTTP with fetch-native handlers
 * (`(request: Request) => Promise<Response>`). Uses only the Fetch API, so
 * it runs on Node, Bun, Deno, Cloudflare Workers and edge runtimes, and plugs
 * into Next.js, Hono, SvelteKit and other fetch-based frameworks as is.
 *
 * ```ts
 * import { actionHandler, genkitRouter } from 'genkit/http';
 *
 * // One action
 * export const POST = actionHandler(helloFlow, { public: true });
 *
 * // Many actions behind one handler
 * export const api = genkitRouter({ basePath: '/api', contextProvider: bearerAuth })
 *   .add(helloFlow, { public: true })
 *   .add(storyFlow);
 * Bun.serve({ fetch: api.fetch });
 * ```
 *
 * @module http
 */

export type { Access } from './http/access.js';
export type { CorsOptions } from './http/cors.js';
export {
  actionHandler,
  type FetchHandler,
  type HandlerOptions,
} from './http/handler.js';
export {
  genkitRouter,
  type AgentRouteOptions,
  type GenkitRouter,
  type GenkitRouterOptions,
  type OptionalAccess,
  type RouteArgs,
  type RouteInfo,
  type RouteOptions,
} from './http/router.js';
