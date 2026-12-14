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

// Type-level assertions for `genkit/http/node`. Never executed: type-checked
// by `tsconfig.test.json` (part of `pnpm check`).

import express from 'express';
import { createServer } from 'node:http';
import type { ContextProvider } from '../../src/context.js';
import {
  serve,
  toNodeHandler,
  type GenkitServer,
  type NodeHandler,
} from '../../src/http-node.js';
import { actionHandler, genkitRouter } from '../../src/http.js';
import { genkit, z } from '../../src/index.js';

const ai = genkit({});
const helloFlow = ai.defineFlow(
  { name: 'hello', inputSchema: z.object({ name: z.string() }) },
  async ({ name }) => `hello ${name}`
);
const bearerAuth: ContextProvider = () => ({});

// Routers with and without a default provider, and single handlers.
const withDefault = genkitRouter({ contextProvider: bearerAuth }).add(
  helloFlow
);
const withoutDefault = genkitRouter().add(helloFlow, { public: true });
const single = actionHandler(helloFlow, { public: true });

// Express / Connect middleware and routes, without casts.
export function expressApp() {
  const app = express();
  app.use(toNodeHandler(withDefault));
  app.use('/api', toNodeHandler(withoutDefault));
  app.post('/hello', toNodeHandler(single));
  app.all('/hello2', toNodeHandler(single));
}

// A plain node:http request listener.
export function nodeServer() {
  const handler: NodeHandler = toNodeHandler(withDefault);
  createServer(handler);
  createServer((req, res) => handler(req, res, () => res.end()));
}

export async function serveIt(): Promise<GenkitServer[]> {
  return [
    await serve(withDefault),
    await serve(withoutDefault, { port: 0, host: '127.0.0.1' }),
    await serve(single, { signal: AbortSignal.timeout(1000) }),
  ];
}

export function rejectsOtherHandlers() {
  // @ts-expect-error not a router or fetch handler.
  toNodeHandler({ fetch: single });
  // @ts-expect-error a Node handler is not a fetch handler.
  toNodeHandler((req: { url: string }) => req.url);
}
