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
 * Serve `genkit/http` routers and handlers from Node: `node:http`, Express,
 * Connect, Firebase Functions `onRequest`, or a standalone server for Cloud
 * Run and containers.
 *
 * ```ts
 * import { serve, toNodeHandler } from 'genkit/http/node';
 *
 * // Standalone server on 0.0.0.0:$PORT (falls back to 3400)
 * const server = await serve(api);
 *
 * // Express: unknown /api/* paths fall through to later routes
 * app.use('/api', toNodeHandler(api));
 * ```
 *
 * `toWebRequest` and `sendWebResponse` are the building blocks underneath,
 * for adapting other Node frameworks.
 *
 * @module http/node
 */

export { toNodeHandler, type NodeHandler } from './http/node/handler.js';
export {
  toWebRequest,
  type ParsedBody,
  type WebRequestOptions,
} from './http/node/request.js';
export { sendWebResponse } from './http/node/response.js';
export {
  serve,
  type GenkitServer,
  type ServeOptions,
} from './http/node/serve.js';
