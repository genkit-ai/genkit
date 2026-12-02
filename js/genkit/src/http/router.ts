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

// Type-only: `genkit/http` is stable while agents are beta, so this module
// must not load agent code. `addAgent` only reads the agent's metadata and
// companion actions.
import type { AgentMetadata } from '../ai/agent-types.js';
import type { Agent } from '../ai/agent.js';
import type { Action } from '../core/action.js';
import type { ContextProvider } from '../core/context.js';
import type { GenkitSchema } from '../core/schema.js';
import type { StreamManager } from '../core/streaming.js';
import { resolveAccess, type Access, type ResolvedAccess } from './access.js';
import {
  resolveCors,
  withCors,
  type CorsOptions,
  type ResolvedCors,
} from './cors.js';
import {
  handleActionRequest,
  type ActionRequestOptions,
  type FetchHandler,
  type HandlerOptions,
} from './handler.js';

/** Options for {@link genkitRouter}. */
export interface GenkitRouterOptions {
  /**
   * Prefix for every route, e.g. `'/api'`. Not needed when the framework
   * strips the mount path itself (Hono and Elysia `mount`, Express `use`).
   */
  basePath?: string;
  /**
   * Enables CORS, including preflight `OPTIONS`. Off by default (no CORS
   * headers). `true` uses the defaults of {@link CorsOptions}.
   */
  cors?: boolean | CorsOptions;
  /**
   * Default for routes that set neither their own `contextProvider` nor
   * `public: true`. With a default, route options become optional.
   */
  contextProvider?: ContextProvider;
}

/** Options for one route added with {@link GenkitRouter.add}. */
export interface RouteOptions extends HandlerOptions {
  /**
   * Path relative to `basePath`. Defaults to `'/' + action name`, e.g.
   * `'/googleai/gemini-flash-latest'`.
   */
  path?: string;
}

/**
 * Options for an agent added with {@link GenkitRouter.addAgent}. `path` and
 * `streamManager` apply to the turn route; companion routes live under it.
 */
export interface AgentRouteOptions extends RouteOptions {
  /** Don't mount `<path>/getSnapshot`, even for a server-managed agent. */
  hideGetSnapshot?: boolean;
  /**
   * Don't mount `<path>/waitForSnapshot`, even for a server-managed agent.
   * `remoteAgent` then polls `<path>/getSnapshot` instead.
   */
  hideWaitForSnapshot?: boolean;
  /** Don't mount `<path>/abort`, even when the agent's store can abort. */
  hideAbort?: boolean;
}

/**
 * For routers with a default provider: override it, opt out with
 * `public: true`, or set neither to inherit it.
 */
export type OptionalAccess<I extends GenkitSchema = GenkitSchema> =
  Access<I> | { contextProvider?: never; public?: never };

/**
 * Route options are required, with an access choice, unless the router has a
 * default provider. Non-distributive on purpose: a `GenkitRouter<boolean>`
 * (the default type argument, e.g. a helper's parameter type) may not have a
 * default, so it requires an access choice too.
 */
export type RouteArgs<HasDefault extends boolean, I extends GenkitSchema, O> = [
  HasDefault,
] extends [true]
  ? [options?: OptionalAccess<I> & O]
  : [options: Access<I> & O];

/** A mounted route, as listed by {@link GenkitRouter.routes}. */
export interface RouteInfo {
  /** Full path, including `basePath`. */
  readonly path: string;
  /** Name of the served action. */
  readonly action: string;
  /** `true` when the route runs without a context provider. */
  readonly public: boolean;
}

/**
 * Serves many actions over the Genkit HTTP protocol, one POST route each.
 * Create it with {@link genkitRouter}.
 *
 * `HasDefault` tracks whether the router has a default `contextProvider`,
 * which decides whether {@link GenkitRouter.add} requires an access choice.
 */
export interface GenkitRouter<HasDefault extends boolean = boolean> {
  /**
   * Serves `action` at `basePath + path` (POST). Throws on a duplicate path,
   * a path that doesn't start with `/` or ends with `/`, or a missing or
   * conflicting access choice.
   *
   * ```ts
   * genkitRouter({ contextProvider: bearerAuth })
   *   .add(storyFlow) // bearerAuth
   *   .add(adminFlow, { contextProvider: adminAuth }) // replaces the default
   *   .add(helloFlow, { public: true, path: '/hi' });
   * ```
   */
  add<
    I extends GenkitSchema,
    O extends GenkitSchema,
    S extends GenkitSchema,
    Init extends GenkitSchema,
  >(
    action: Action<I, O, S, any, Init>,
    ...options: RouteArgs<HasDefault, I, RouteOptions>
  ): GenkitRouter<HasDefault>;
  /**
   * Serves `agent` with the routes `remoteAgent` expects, all under one
   * access choice so companion routes can't be less protected than the turn:
   *
   * - `<path>` runs a turn (streaming); always mounted.
   * - `<path>/getSnapshot` and `<path>/waitForSnapshot` when the agent has
   *   server-managed state.
   * - `<path>/abort` when the agent's store supports abort.
   *
   * `path` defaults to `'/' + agent name`. Throws, without mounting anything,
   * on any path conflict or a missing or conflicting access choice.
   *
   * ```ts
   * genkitRouter({ basePath: '/api', contextProvider: bearerAuth })
   *   .addAgent(weatherAgent) // /api/weatherAgent + companions, bearerAuth
   *   .addAgent(statelessAgent, { public: true }) // client-managed: turn only
   *   .addAgent(bankingAgent, { contextProvider: bankAuth, hideAbort: true });
   * ```
   */
  addAgent<State>(
    agent: Agent<State>,
    ...options: RouteArgs<HasDefault, GenkitSchema, AgentRouteOptions>
  ): GenkitRouter<HasDefault>;
  /**
   * Answers every request: 404 (plain text, not a Genkit error body) when no
   * route matches. Bound, so it can be passed around as is.
   *
   * ```ts
   * export const POST = api.fetch; // Next.js catch-all route
   * Bun.serve({ fetch: api.fetch });
   * ```
   */
  readonly fetch: FetchHandler;
  /**
   * Like {@link GenkitRouter.fetch}, but resolves to `undefined` when no
   * route matches, so the caller can fall through to its own routes. Bound,
   * like `fetch`.
   *
   * ```ts
   * Deno.serve(async (req) => (await api.handle(req)) ?? myRoutes(req));
   * ```
   */
  readonly handle: (request: Request) => Promise<Response | undefined>;
  /** Mounted routes, in the order they were added. For logging and tests. */
  readonly routes: readonly RouteInfo[];
}

/**
 * Creates a {@link GenkitRouter}. Every route must say who may call it: its
 * own `contextProvider`, the router's default `contextProvider`, or
 * `public: true`. Forgetting is a type error, and a throw at `add()` for
 * plain JS callers.
 *
 * ```ts
 * import { genkitRouter } from 'genkit/http';
 *
 * export const api = genkitRouter({ basePath: '/api', contextProvider: bearerAuth })
 *   .add(helloFlow, { public: true }) // POST /api/hello
 *   .add(storyFlow); // POST /api/story, bearerAuth
 *
 * // Next.js: app/api/[...genkit]/route.ts
 * export const POST = api.fetch;
 * ```
 */
export function genkitRouter(
  options: GenkitRouterOptions & { contextProvider: ContextProvider }
): GenkitRouter<true>;
export function genkitRouter(
  options?: GenkitRouterOptions
): GenkitRouter<false>;
export function genkitRouter(
  options: GenkitRouterOptions = {}
): GenkitRouter<true> | GenkitRouter<false> {
  return new Router(options);
}

/** The untyped view of route options, as plain JS callers may pass them. */
type RouteInput = AgentRouteOptions & {
  contextProvider?: ContextProvider;
  public?: boolean;
};

interface Route {
  readonly info: RouteInfo;
  readonly action: Action;
  readonly options: ActionRequestOptions;
}

/**
 * Not exported: callers only see the {@link GenkitRouter} interface, so the
 * `HasDefault` typing can't be bypassed through the class.
 */
class Router<HasDefault extends boolean> implements GenkitRouter<HasDefault> {
  private readonly basePath: string;
  private readonly defaultProvider: ContextProvider | undefined;
  private readonly cors: ResolvedCors | undefined;
  private readonly table = new Map<string, Route>();
  private readonly routeList: RouteInfo[] = [];

  constructor(options: GenkitRouterOptions) {
    this.basePath = normalizeBasePath(options.basePath);
    // Per-route providers are checked at `add()`; check the default here so
    // a plain JS caller passing e.g. a string fails at construction rather
    // than with a 403 on every request.
    if (
      options.contextProvider !== undefined &&
      typeof options.contextProvider !== 'function'
    ) {
      throw new Error(
        `genkitRouter(): contextProvider must be a function, got ${typeof options.contextProvider}.`
      );
    }
    this.defaultProvider = options.contextProvider;
    this.cors = options.cors ? resolveCors(options.cors) : undefined;
  }

  get routes(): readonly RouteInfo[] {
    return this.routeList;
  }

  add<
    I extends GenkitSchema,
    O extends GenkitSchema,
    S extends GenkitSchema,
    Init extends GenkitSchema,
  >(
    action: Action<I, O, S, any, Init>,
    ...args: RouteArgs<HasDefault, I, RouteOptions>
  ): GenkitRouter<HasDefault> {
    const options: RouteInput | undefined = args[0];
    const path = options?.path ?? `/${action.__action.name}`;
    validatePath(path);
    const fullPath = this.basePath + path;
    const access = resolveAccess(options, {
      label: `Route '${fullPath}'`,
      missingHint:
        'Pass one, set public: true, or give genkitRouter() a default.',
      defaultProvider: this.defaultProvider,
    });
    this.assertFree(fullPath);
    this.mount(fullPath, action, access, options?.streamManager);
    return this;
  }

  addAgent<State>(
    agent: Agent<State>,
    ...args: RouteArgs<HasDefault, GenkitSchema, AgentRouteOptions>
  ): GenkitRouter<HasDefault> {
    const options: RouteInput | undefined = args[0];
    const path = options?.path ?? `/${agent.__action.name}`;
    validatePath(path);
    const fullPath = this.basePath + path;
    const access = resolveAccess(options, {
      label: `Agent route '${fullPath}'`,
      missingHint:
        'Pass one, set public: true, or give genkitRouter() a default.',
      defaultProvider: this.defaultProvider,
    });

    // The agent publishes what its store supports, so the caller doesn't
    // have to keep the layout in sync with the store by hand.
    const meta: Partial<AgentMetadata> | undefined =
      agent.__action.metadata?.agent;
    const serverState = meta?.stateManagement === 'server';
    // Durable streams only apply to the streaming turn route; companion
    // routes are unary.
    const routes: [string, Action, StreamManager | undefined][] = [
      [fullPath, agent, options?.streamManager],
    ];
    if (serverState && !options?.hideGetSnapshot) {
      routes.push([
        `${fullPath}/getSnapshot`,
        agent.getSnapshotDataAction,
        undefined,
      ]);
    }
    if (serverState && !options?.hideWaitForSnapshot) {
      routes.push([
        `${fullPath}/waitForSnapshot`,
        agent.waitForSnapshotAction,
        undefined,
      ]);
    }
    if (meta?.abortable && !options?.hideAbort) {
      routes.push([`${fullPath}/abort`, agent.abortAgentAction, undefined]);
    }

    // Check every path first, so a conflict leaves no half-mounted agent.
    // Companion paths can't collide with each other (distinct suffixes).
    for (const [p] of routes) this.assertFree(p);
    for (const [p, action, streamManager] of routes) {
      this.mount(p, action, access, streamManager);
    }
    return this;
  }

  private assertFree(fullPath: string): void {
    if (this.table.has(fullPath)) {
      throw new Error(`Route '${fullPath}' is already registered.`);
    }
  }

  /**
   * Registers a route with an already validated path and resolved access
   * choice. Shared by `add` and `addAgent`.
   */
  private mount(
    fullPath: string,
    action: Action,
    access: ResolvedAccess,
    streamManager: StreamManager | undefined
  ): void {
    const info: RouteInfo = {
      path: fullPath,
      action: action.__action.name,
      public: access.public,
    };
    this.table.set(fullPath, {
      info,
      action,
      options: { contextProvider: access.contextProvider, streamManager },
    });
    this.routeList.push(info);
  }

  // Arrow properties, so `api.handle` and `api.fetch` can be passed without
  // binding.
  readonly handle = (request: Request): Promise<Response | undefined> => {
    const route = this.match(request);
    if (!route) return Promise.resolve(undefined);
    return this.respond(request, () => this.run(route, request));
  };

  readonly fetch: FetchHandler = (request) => {
    const route = this.match(request);
    // CORS covers misses too (including their preflight), so browser code on
    // another origin sees the 404 instead of a CORS failure. `remoteAgent`
    // relies on that to detect routes the server doesn't mount.
    return this.respond(request, async () =>
      route ? this.run(route, request) : notFound()
    );
  };

  private match(request: Request): Route | undefined {
    // Exact match on the pathname; the query string (e.g. `?stream=true`)
    // is ignored.
    return this.table.get(new URL(request.url).pathname);
  }

  private run(route: Route, request: Request): Promise<Response> {
    return handleActionRequest(request, route.action, route.options);
  }

  private respond(
    request: Request,
    inner: () => Promise<Response>
  ): Promise<Response> {
    // Without `cors`, OPTIONS reaches the action handler, which answers 405.
    return this.cors ? withCors(this.cors, request, inner) : inner();
  }
}

/**
 * Deliberately not a Genkit error body: `remoteAgent` treats a 404 with a
 * Genkit-shaped body as a real error, and anything else as a missing route.
 */
function notFound(): Response {
  return new Response('Not Found', {
    status: 404,
    headers: { 'Content-Type': 'text/plain' },
  });
}

/** `''` and `'/'` mean no prefix; a trailing `/` is dropped. */
function normalizeBasePath(basePath: string | undefined): string {
  if (!basePath) return '';
  if (!basePath.startsWith('/')) {
    throw new Error(`basePath '${basePath}' must start with '/'.`);
  }
  return basePath.replace(/\/+$/, '');
}

function validatePath(path: string): void {
  if (!path.startsWith('/')) {
    throw new Error(`Route path '${path}' must start with '/'.`);
  }
  if (path.endsWith('/')) {
    throw new Error(`Route path '${path}' must not end with '/'.`);
  }
}
