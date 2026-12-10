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

// Type-level assertions for `genkit/http`. Never executed: type-checked by
// `tsconfig.test.json` (part of `pnpm check`), since the runtime test runner
// strips types without checking.

import {
  genkitRouter as genkitBetaRouter,
  type AgentRouteOptions,
  type GenkitBetaRouter,
} from '../../src/beta-http.js';
import {
  InMemorySessionStore,
  InMemoryStreamManager,
  genkit as genkitBeta,
} from '../../src/beta.js';
import { apiKey, type ContextProvider } from '../../src/context.js';
import { toNodeHandler } from '../../src/http-node.js';
import {
  actionHandler,
  genkitRouter,
  type Access,
  type FetchHandler,
  type GenkitRouter,
} from '../../src/http.js';
import { genkit, z } from '../../src/index.js';

const ai = genkit({});
const helloFlow = ai.defineFlow(
  { name: 'hello', inputSchema: z.object({ name: z.string() }) },
  async ({ name }) => `hello ${name}`
);
const bearerAuth: ContextProvider<{ auth: { userId: string } }> = () => ({
  auth: { userId: 'u' },
});

// Every handler states who may call it.
export function accessIsRequired() {
  // @ts-expect-error options are required.
  actionHandler(helloFlow);
  // @ts-expect-error one of contextProvider or public is required.
  actionHandler(helloFlow, {});
  // @ts-expect-error a stream manager is not an access choice.
  actionHandler(helloFlow, { streamManager: new InMemoryStreamManager() });
  // @ts-expect-error public must be `true`.
  actionHandler(helloFlow, { public: false });
  // @ts-expect-error contextProvider and public are exclusive.
  actionHandler(helloFlow, { contextProvider: bearerAuth, public: true });
}

export function validAccess(): FetchHandler[] {
  return [
    actionHandler(helloFlow, { public: true }),
    actionHandler(helloFlow, { contextProvider: bearerAuth }),
    actionHandler(helloFlow, { contextProvider: apiKey('secret') }),
    actionHandler(helloFlow, {
      contextProvider: bearerAuth,
      streamManager: new InMemoryStreamManager(),
    }),
  ];
}

// The provider sees the action's (unvalidated) input type.
export function providerInputIsTyped() {
  actionHandler(helloFlow, {
    contextProvider: ({ input }) => {
      const name: string = input.name;
      return { auth: { name } };
    },
  });
  const numberFlow = ai.defineFlow(
    { name: 'n', inputSchema: z.number() },
    async (n) => n
  );
  const wantsName: ContextProvider<{}, { name: string }> = () => ({});
  // @ts-expect-error provider expects a different input shape.
  actionHandler(numberFlow, { contextProvider: wantsName });
}

// `Access` is usable on its own, e.g. for wrapper helpers.
export const publicAccess: Access = { public: true };

// A router without a default provider needs an access choice on every route.
export function routerWithoutDefault() {
  const api = genkitRouter({ basePath: '/api' });
  const typed: GenkitRouter<false> = api;
  // @ts-expect-error options are required.
  api.add(helloFlow);
  // @ts-expect-error one of contextProvider or public is required.
  api.add(helloFlow, {});
  // @ts-expect-error a path is not an access choice.
  api.add(helloFlow, { path: '/hi' });
  // @ts-expect-error contextProvider and public are exclusive.
  api.add(helloFlow, { contextProvider: bearerAuth, public: true });
  // @ts-expect-error public must be `true`.
  api.add(helloFlow, { public: false });
  const chained = typed
    .add(helloFlow, { public: true })
    .add(helloFlow, { contextProvider: bearerAuth, path: '/secure' })
    .add(helloFlow, {
      public: true,
      path: '/durable',
      streamManager: new InMemoryStreamManager(),
    });
  // @ts-expect-error still no default after chaining.
  chained.add(helloFlow);
  return chained;
}

// With a default provider, route options are optional.
export function routerWithDefault(): GenkitRouter<true> {
  const api = genkitRouter({ contextProvider: bearerAuth, cors: true });
  // @ts-expect-error contextProvider and public are exclusive.
  api.add(helloFlow, { contextProvider: bearerAuth, public: true });
  return api
    .add(helloFlow)
    .add(helloFlow, { path: '/b' })
    .add(helloFlow, { path: '/c', public: true })
    .add(helloFlow, { path: '/d', contextProvider: apiKey('secret') });
}

// A plain `GenkitRouter` (either kind, e.g. a helper's parameter) may lack a
// default provider, so it requires an access choice. Both kinds are
// assignable to it.
export function mountOnAnyRouter(api: GenkitRouter) {
  // @ts-expect-error options are required.
  api.add(helloFlow);
  // @ts-expect-error a path is not an access choice.
  api.add(helloFlow, { path: '/x' });
  api.add(helloFlow, { public: true, path: '/y' });
  api.add(helloFlow, { contextProvider: bearerAuth, path: '/z' });
  mountOnAnyRouter(genkitRouter());
  mountOnAnyRouter(genkitRouter({ contextProvider: bearerAuth }));
}

// Route providers see the action's input type, like `actionHandler`.
export function routeProviderInputIsTyped() {
  genkitRouter().add(helloFlow, {
    contextProvider: ({ input }) => ({ auth: { name: input.name } }),
  });
  genkitRouter({ contextProvider: bearerAuth }).add(helloFlow, {
    contextProvider: ({ input }) => ({ auth: { name: input.name } }),
  });
}

export function routerOptions() {
  genkitRouter({ cors: { allowedOrigins: ['https://myapp.dev'] } });
  genkitRouter({ cors: { allowedOrigins: (o) => o.endsWith('.myapp.dev') } });
  // @ts-expect-error origins are strings.
  genkitRouter({ cors: { allowedOrigins: [42] } });
  const api = genkitRouter();
  const fetch: FetchHandler = api.fetch;
  const handle: (req: Request) => Promise<Response | undefined> = api.handle;
  const paths: string[] = api.routes.filter((r) => r.public).map((r) => r.path);
  return { fetch, handle, paths };
}

const betaAi = genkitBeta({});
const weatherAgent = betaAi.defineCustomAgent<{ city: string }>(
  { name: 'weather', store: new InMemorySessionStore() },
  async () => ({ artifacts: [] })
);

// `addAgent` is beta: only the `genkit/beta/http` router has it.
export function stableRouterHasNoAddAgent() {
  // @ts-expect-error addAgent is only on the genkit/beta/http router.
  genkitRouter({ contextProvider: bearerAuth }).addAgent(weatherAgent);
  // @ts-expect-error not even after add().
  genkitRouter().add(helloFlow, { public: true }).addAgent(weatherAgent, {
    public: true,
  });
}

// Agents follow the same access rules as actions; one choice covers the turn
// and every companion route.
export function addAgentAccess() {
  const open = genkitBetaRouter();
  // @ts-expect-error options are required without a default provider.
  open.addAgent(weatherAgent);
  // @ts-expect-error hide flags are not an access choice.
  open.addAgent(weatherAgent, { hideAbort: true });
  // @ts-expect-error contextProvider and public are exclusive.
  open.addAgent(weatherAgent, { contextProvider: bearerAuth, public: true });
  // @ts-expect-error add() keeps its access rules on the beta router.
  open.add(helloFlow);
  const a: GenkitBetaRouter<false> = open
    .addAgent(weatherAgent, { public: true })
    .addAgent(weatherAgent, {
      contextProvider: bearerAuth,
      path: '/w',
      hideGetSnapshot: true,
      hideWaitForSnapshot: true,
      hideAbort: true,
      streamManager: new InMemoryStreamManager(),
    });

  const options: AgentRouteOptions = { path: '/x', hideAbort: true };
  return { a, options };
}

// The chain stays beta after add(), and a beta router is still a
// GenkitRouter, so Node bridges and adapters accept it.
export function betaRouterChain() {
  const api = genkitBetaRouter({ contextProvider: bearerAuth })
    .add(helloFlow)
    .addAgent(weatherAgent)
    .add(helloFlow, { path: '/pub', public: true })
    .addAgent(weatherAgent, { path: '/w' });
  const beta: GenkitBetaRouter<true> = api;
  const stable: GenkitRouter<true> = api;
  const loose: GenkitRouter = genkitBetaRouter().add(helloFlow, {
    public: true,
  });
  toNodeHandler(api);
  return { beta, stable, loose };
}
