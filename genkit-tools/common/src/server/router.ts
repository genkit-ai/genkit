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
import { initTRPC } from '@trpc/server';
import { z } from 'zod';
import type { BaseRuntimeManager } from '../manager/manager.js';
import type { AppProcessStatus } from '../manager/process-manager.js';
import { isLoopbackHost } from '../manager/reflection-auth.js';
import { GenkitToolsError, type RuntimeInfo } from '../manager/types.js';
import type { Action } from '../types/action.js';
import * as apis from '../types/apis.js';
import { CancelActionRequestSchema } from '../types/apis.js';
import type { EnvironmentVariable } from '../types/env.js';
import { TraceDataSchema } from '../types/index.js';
import {
  PageViewEvent,
  SelectContentEvent,
  createToolsRequestEvent,
  record,
  recordRequestEvent,
} from '../utils/analytics.js';
import { toolsPackage } from '../utils/package.js';
import { toPromptFile } from '../utils/prompt.js';

/** Per-request context handed to procedures by the express adapter. */
export interface ToolsServerContext {
  /** Incoming request headers, when the router is mounted on express. */
  req?: { headers: Record<string, string | string[] | undefined> };
}

const t = initTRPC.context<ToolsServerContext>().create({
  errorFormatter(opts) {
    const { shape, error } = opts;
    if (error.cause instanceof GenkitToolsError && error.cause.data) {
      return {
        ...shape,
        data: {
          ...shape.data,
          genkitErrorMessage: error.cause.data.message,
          genkitErrorDetails: error.cause.data.details,
        },
      };
    }
    return shape;
  },
});

const analyticsEventForRoute = (
  path: string,
  durationMs: number,
  status: string
) => {
  return createToolsRequestEvent(path, durationMs, status);
};

const parseEnv = (environ: NodeJS.ProcessEnv): EnvironmentVariable[] => {
  const environmentVars: EnvironmentVariable[] = [];

  Object.entries(environ)
    .sort((a, b) => {
      // sort by name
      if (a[0] < b[0]) {
        return -1;
      }
      if (a[0] > b[0]) {
        return 1;
      }
      return 0;
    })
    .forEach(([name, value]) => {
      environmentVars.push({ name, value: value || '' });
    });

  return environmentVars;
};

/** Base handler that will send an analytics event */
const loggedProcedure = t.procedure.use(async (opts) => {
  const start = Date.now();
  const result = await opts.next();
  const durationMs = Date.now() - start;

  const analyticsEvent = analyticsEventForRoute(
    opts.path,
    durationMs,
    result.ok ? 'success' : 'failure'
  );

  recordRequestEvent(analyticsEvent);

  return result;
});

/** First value of a header that may be repeated. */
function firstHeaderValue(value: string | string[] | undefined): string {
  return (Array.isArray(value) ? value[0] : value) ?? '';
}

/**
 * Blocks cross-origin CSRF (`Sec-Fetch-Site`) and DNS rebinding (`Host`) on
 * state-changing GET procedures. Non-browser clients omit `Sec-Fetch-Site` and
 * pass; the `Host` check only applies when `boundToLoopback` is true so
 * `--host` deployments remain reachable under non-loopback hostnames.
 */
const localBrowserOnly = (boundToLoopback: boolean) =>
  t.middleware(({ ctx, next }) => {
    const headers = ctx.req?.headers;
    if (headers) {
      const site = firstHeaderValue(headers['sec-fetch-site']);
      if (site === 'cross-site' || site === 'same-site') {
        throw new TRPCError({
          code: 'FORBIDDEN',
          message: 'Cross-site requests to this procedure are refused.',
        });
      }
      const host = firstHeaderValue(headers.host)
        .replace(/:\d+$/, '')
        .toLowerCase();
      if (boundToLoopback && !isLoopbackHost(host)) {
        throw new TRPCError({
          code: 'FORBIDDEN',
          message: 'Unexpected Host header for a loopback server.',
        });
      }
    }
    return next();
  });

/** Options for {@link TOOLS_SERVER_ROUTER}. */
export interface ToolsServerRouterOptions {
  /**
   * Whether the server is bound to a loopback address. Enables the `Host`
   * check on state-changing procedures. Defaults to true.
   */
  boundToLoopback?: boolean;
}

export const TOOLS_SERVER_ROUTER = (
  manager: BaseRuntimeManager,
  options: ToolsServerRouterOptions = {}
) => {
  const stateChanging = t.procedure.use(
    localBrowserOnly(options.boundToLoopback ?? true)
  );
  return t.router({
    /** Retrieves all runnable actions. */
    listActions: loggedProcedure
      .input(apis.ListActionsRequestSchema)
      .query(async ({ input }): Promise<Record<string, Action>> => {
        return manager.listActions(input);
      }),

    /** Retrieves all values. */
    listValues: loggedProcedure
      .input(apis.ListValuesRequestSchema)
      .query(async ({ input }): Promise<Record<string, unknown>> => {
        return manager.listValues(input);
      }),

    /** Generate a .prompt file from messages and model config. */
    createPrompt: loggedProcedure
      .input(apis.CreatePromptRequestSchema)
      .mutation(async ({ input }) => toPromptFile(input)),

    /** Retrieves all traces for a given environment (e.g. dev or prod). */
    listTraces: loggedProcedure
      .input(apis.ListTracesRequestSchema)
      .query(async ({ input }) => {
        return manager.listTraces(input);
      }),

    /** Retrieves all logs. */
    listLogs: loggedProcedure
      .input(apis.ListLogsRequestSchema)
      .query(async ({ input }) => {
        return manager.listLogs(input);
      }),

    /** Retrieves a trace for a given ID. */
    getTrace: loggedProcedure
      .input(apis.GetTraceRequestSchema)
      .query(async ({ input }) => {
        return manager.getTrace(input);
      }),

    /** Adds a trace to the trace store */
    addTrace: loggedProcedure
      .input(TraceDataSchema)
      .output(z.void())
      .mutation(async ({ input }) => {
        return manager.addTrace(input);
      }),

    /** Send a screen view analytics event */
    sendPageView: t.procedure
      .input(apis.PageViewSchema)
      .query(async ({ input }) => {
        await record(new PageViewEvent(input.pageTitle));
      }),

    /** Send a select content analytics event */
    sendSelectContent: t.procedure
      .input(apis.SelectContentSchema)
      .query(async ({ input }) => {
        await record(
          new SelectContentEvent(
            input.contentType,
            input.contentId,
            input.pageTitle
          )
        );
      }),

    /** Genkit Environment Information */
    getGenkitEnvironment: t.procedure.query(() => {
      return {
        cliPackageVersion: toolsPackage.version,
        //TODO(michaeldoyle): packageVersion: ???,
        environmentVars: parseEnv(process.env),
      };
    }),

    /**
     * Get the current active Genkit Runtime.
     *
     * Currently used by the Dev UI to "poll", since IDX cannot support SSE at
     * this time.
     */
    getCurrentRuntime: t.procedure.query(() => {
      return manager.getMostRecentRuntime() ?? ({} as RuntimeInfo);
    }),

    /**
     * Get all active Genkit Runtimes.
     *
     * Currently used by the Dev UI to "poll", since IDX cannot support SSE at
     * this time.
     */
    getActiveRuntimes: t.procedure.query(() => {
      return manager.listRuntimes();
    }),

    getAppProcessStatus: t.procedure.query((): AppProcessStatus => {
      if (!manager.processManager) {
        return { status: 'unconfigured' };
      }
      return manager.processManager.status();
    }),

    // Kept as queries so the published Dev UI keeps working; the guard above
    // is what refuses cross-site and rebinding requests.
    restartAppProcess: stateChanging.query(async () => {
      await manager.processManager?.restart();
      return true;
    }),

    killAppProcess: stateChanging.query(async () => {
      await manager.processManager?.kill();
      return true;
    }),

    /** Cancels a long-running action. */
    cancelAction: loggedProcedure
      .input(CancelActionRequestSchema)
      .mutation(async ({ input }) => {
        return manager.cancelAction(input);
      }),
  });
};

export type ToolsServerRouter = ReturnType<typeof TOOLS_SERVER_ROUTER>;
