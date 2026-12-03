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

// Type-only: `addAgent` just reads the agent's metadata and companion
// actions, so serving agents doesn't load the agent runtime.
import type { AgentMetadata } from '../../ai/agent-types.js';
import type { Agent } from '../../ai/agent.js';
import type { Action } from '../../core/action.js';
import type { ContextProvider } from '../../core/context.js';
import type { GenkitSchema } from '../../core/schema.js';
import type { StreamManager } from '../../core/streaming.js';
import {
  Router,
  type GenkitRouter,
  type GenkitRouterOptions,
  type RouteArgs,
  type RouteInput,
  type RouteOptions,
} from '../router.js';

/**
 * Options for an agent added with {@link GenkitBetaRouter.addAgent}. `path`
 * and `streamManager` apply to the turn route; companion routes live under it.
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
 * A {@link GenkitRouter} that can also serve agents. Create it with
 * `genkitRouter` from `genkit/beta/http`. Every method returns the beta
 * router, so `addAgent` stays available after `add`. It's still a
 * `GenkitRouter`, so `toNodeHandler`, `serve` and framework adapters accept it.
 */
export interface GenkitBetaRouter<
  HasDefault extends boolean = boolean,
> extends GenkitRouter<HasDefault> {
  add<
    I extends GenkitSchema,
    O extends GenkitSchema,
    S extends GenkitSchema,
    Init extends GenkitSchema,
  >(
    action: Action<I, O, S, any, Init>,
    ...options: RouteArgs<HasDefault, I, RouteOptions>
  ): GenkitBetaRouter<HasDefault>;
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
  ): GenkitBetaRouter<HasDefault>;
}

/**
 * Creates a {@link GenkitBetaRouter}: the `genkit/http` router plus
 * {@link GenkitBetaRouter.addAgent}. Access rules are the same: every route
 * needs its own `contextProvider`, the router's default, or `public: true`.
 *
 * ```ts
 * import { genkitRouter } from 'genkit/beta/http';
 *
 * export const api = genkitRouter({ basePath: '/api', contextProvider: bearerAuth })
 *   .add(jokeFlow) // POST /api/joke, bearerAuth
 *   .addAgent(weatherAgent); // POST /api/weatherAgent + companions
 * ```
 */
export function genkitRouter(
  options: GenkitRouterOptions & { contextProvider: ContextProvider }
): GenkitBetaRouter<true>;
export function genkitRouter(
  options?: GenkitRouterOptions
): GenkitBetaRouter<false>;
export function genkitRouter(
  options: GenkitRouterOptions = {}
): GenkitBetaRouter<true> | GenkitBetaRouter<false> {
  return new BetaRouter(options);
}

/** The untyped view of agent route options, as plain JS callers may pass them. */
type AgentRouteInput = RouteInput & AgentRouteOptions;

class BetaRouter<HasDefault extends boolean>
  extends Router<HasDefault>
  implements GenkitBetaRouter<HasDefault>
{
  addAgent<State>(
    agent: Agent<State>,
    ...args: RouteArgs<HasDefault, GenkitSchema, AgentRouteOptions>
  ): this {
    const options: AgentRouteInput | undefined = args[0];
    const fullPath = this.fullPath(options?.path ?? `/${agent.__action.name}`);
    const access = this.resolveRouteAccess(
      options,
      `Agent route '${fullPath}'`
    );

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
}
