/**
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

import {
  ActionRunOptions,
  GenkitError,
  deepEqual,
  getErrorMessage,
  stripUndefinedProps,
} from '../../core/index.js';
import { logger } from '../../core/logging.js';
import type { Registry } from '../../core/registry.js';
import {
  SPAN_TYPE_ATTR,
  recordSpanError,
  runInNewSpan,
} from '../../core/tracing.js';
import type {
  GenerateActionOptions,
  GenerateResponseData,
  MessageData,
  Part,
  ToolRequestPart,
  ToolResponsePart,
} from '../model.js';
import type { ToolResponse } from '../parts.js';

import {
  ToolInterruptError,
  isToolRequest,
  resolveTools,
  type ToolAction,
  type ToolRunOptions,
} from '../tool.js';
import { errorDetailsOf } from './errors.js';
import { type GenerateMiddlewareDef } from './middleware.js';

export function toToolMap(tools: ToolAction[]): Record<string, ToolAction> {
  assertValidToolNames(tools);
  const out: Record<string, ToolAction> = {};
  for (const tool of tools) {
    const name = tool.__action.name;
    const shortName = name.substring(name.lastIndexOf('/') + 1);
    out[shortName] = tool;
  }
  return out;
}

/** Ensures that each tool has a unique name. */
export function assertValidToolNames(tools: ToolAction[]) {
  const nameMap: Record<string, string> = {};
  for (const tool of tools) {
    const name = tool.__action.name;
    const shortName = name.substring(name.lastIndexOf('/') + 1);
    if (nameMap[shortName]) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Cannot provide two tools with the same name: '${name}' and '${nameMap[shortName]}'`,
      });
    }
    nameMap[shortName] = name;
  }
}

/** Options the loop passes to a tool: the request's metadata and the call's abort signal. */
export interface ToolResolveOptions {
  /** The generate call's abort signal, handed to every tool it runs. */
  abortSignal?: AbortSignal;
}

function toRunOptions(
  part: ToolRequestPart,
  options?: ToolResolveOptions
): ToolRunOptions {
  const out: ToolRunOptions = { metadata: part.metadata };
  if (part.metadata?.resumed) out.resumed = part.metadata.resumed;
  if (options?.abortSignal) out.abortSignal = options.abortSignal;
  return out;
}

/**
 * Classifies a tool's error for the loop. A tool that failed on its own terms
 * is an INTERNAL failure of the generation, since a tool's failure is not a
 * failure of the caller's request, and the tool's own error is the `cause`. A
 * tool that stopped because the call's abort signal fired is not a tool
 * failure at all: that error carries CANCELLED, so the partial response
 * reports `aborted` rather than blaming the tool for a stop the caller asked
 * for. The check keys on the call's signal, so a tool that throws an abort
 * error on its own terms is still a tool failure.
 *
 * The tool's own text stays in-process unless it is already a GenkitError: an
 * HTTP handler sends a GenkitError's message to the client, and a tool's
 * arbitrary exception is not written for one.
 */
function toolFailureError(
  name: string,
  cause: unknown,
  abortSignal?: AbortSignal
): GenkitError {
  const stopped = !!abortSignal?.aborted;
  const verb = stopped ? 'stopped' : 'failed';
  const isGenkit = cause instanceof GenkitError;
  const text = isGenkit ? cause.originalMessage : getErrorMessage(cause);
  return new ToolFailureError({
    status: stopped ? 'CANCELLED' : 'INTERNAL',
    message: `tool "${name}" ${verb}: ${text}`,
    detail: errorDetailsOf(cause),
    cause,
    publicMessage: isGenkit
      ? cause.publicMessage && `tool "${name}" ${verb}: ${cause.publicMessage}`
      : `tool "${name}" ${verb}`,
  });
}

/**
 * A tool's failure as the loop classifies it (see `toolFailureError`). The
 * tool's own error is the `cause`, which is what `generate` throws for it by
 * default: the classification is for the partial response and the wire, not
 * for a caller that was catching the tool's error before the loop classified
 * it.
 */
export class ToolFailureError extends GenkitError {}

/**
 * Records a resolved tool call's response on its request part so a later
 * resume replays it instead of running the tool again (see
 * `resolveResumedToolRequest`). The response's multipart content and its
 * metadata ride under their own keys; `pendingOutput` itself stays
 * output-only for cross-SDK parity.
 */
export function toPendingOutput(
  part: ToolRequestPart,
  response: ToolResponsePart
): ToolRequestPart {
  const metadata: Record<string, any> = {
    ...part.metadata,
    // A void output is stashed as null: it must survive a session store's
    // JSON, which drops a key holding undefined.
    pendingOutput: response.toolResponse.output ?? null,
  };
  if (response.toolResponse.content?.length) {
    metadata.pendingContent = response.toolResponse.content;
  }
  if (response.metadata && Object.keys(response.metadata).length > 0) {
    metadata.pendingMetadata = response.metadata;
  }
  return { ...part, metadata };
}

/**
 * Builds the error tool response returned to the model when a tool fails and
 * `failOnToolError` is not set. Carries `metadata.isError = true` so callers
 * and model plugins with native error flags can distinguish it from a normal
 * tool output.
 */
function toolErrorResponse(
  part: ToolRequestPart,
  cause: unknown
): ToolResponsePart {
  const message =
    cause instanceof GenkitError
      ? cause.originalMessage
      : getErrorMessage(cause);
  return stripUndefinedProps({
    toolResponse: {
      name: part.toolRequest.name,
      ref: part.toolRequest.ref,
      output: { error: message },
    },
    metadata: { isError: true },
  });
}

/**
 * Emits a failed tool-shaped span for tool errors that occur before the tool's
 * own action span opens (for example, an unknown tool name, input schema
 * validation failure, or an error raised by tool middleware).
 */
async function recordFailedToolSpan(
  name: string,
  input: unknown,
  error: unknown
): Promise<void> {
  await runInNewSpan(
    {
      metadata: {
        name,
        input,
      },
      labels: {
        [SPAN_TYPE_ATTR]: 'action',
        'genkit:metadata:subtype': 'tool.v2',
      },
    },
    async () => {
      recordSpanError(error);
    }
  );
}

export async function resolveToolRequest(
  rawRequest: GenerateActionOptions,
  part: ToolRequestPart,
  toolMap: Record<string, ToolAction>,
  middleware: GenerateMiddlewareDef[] = [],
  runOptions?: ToolRunOptions
): Promise<{
  response?: ToolResponsePart;
  interrupt?: ToolRequestPart;
}> {
  const initialCtx = runOptions ?? toRunOptions(part);
  const tool = toolMap[part.toolRequest.name];
  if (!tool) {
    const notFound = new GenkitError({
      status: 'NOT_FOUND',
      message: `Tool ${part.toolRequest.name} not found`,
      detail: { request: rawRequest },
    });
    if (initialCtx.abortSignal?.aborted) {
      throw toolFailureError(
        part.toolRequest.name,
        notFound,
        initialCtx.abortSignal
      );
    }
    if (rawRequest.failOnToolError) {
      throw notFound;
    }
    logger.debug(
      `tool '${part.toolRequest.name}' not found, returning error to the model`
    );
    await recordFailedToolSpan(
      part.toolRequest.name,
      part.toolRequest.input,
      notFound
    );
    return { response: toolErrorResponse(part, notFound) };
  }

  let toolSpanStarted = false;

  const dispatch = async (
    index: number,
    req: ToolRequestPart,
    ctx: ActionRunOptions<any>
  ): Promise<ToolResponsePart | undefined> => {
    if (index === middleware.length) {
      return executeTool(req, ctx);
    }
    const currentMiddleware = middleware[index];
    if (currentMiddleware.tool) {
      return currentMiddleware.tool(req, ctx, async (modifiedReq, opts) =>
        dispatch(index + 1, modifiedReq || req, opts || ctx)
      );
    } else {
      return dispatch(index + 1, req, ctx);
    }
  };

  const executeTool = async (
    req: ToolRequestPart,
    ctx: ActionRunOptions<any>
  ): Promise<ToolResponsePart> => {
    // execute the tool and catch interrupts
    const existingOnTraceStart = ctx.onTraceStart;
    const response = await tool(req.toolRequest.input, {
      ...(ctx as ToolRunOptions),
      // Set here rather than in toRunOptions: middleware can hand `next` a
      // rewritten request (e.g. sanitized input) or fresh options, and the
      // tool must see the request it is actually running.
      toolRequest: req.toolRequest,
      onTraceStart: (info) => {
        toolSpanStarted = true;
        existingOnTraceStart?.(info);
      },
    });
    return stripUndefinedProps({
      toolResponse: {
        name: req.toolRequest.name,
        ref: req.toolRequest.ref,
        output: response.output,
        content: response.content,
      } as ToolResponse,
      metadata: response.metadata,
    });
  };

  try {
    const dispatchResult = await dispatch(0, part, initialCtx);
    return dispatchResult ? { response: dispatchResult } : {};
  } catch (e) {
    if (
      e instanceof ToolInterruptError ||
      // There's an inexplicable case when the above type check fails, only in tests.
      (e as Error).name === 'ToolInterruptError'
    ) {
      const ie = e as ToolInterruptError;
      logger.debug(
        `tool '${part.toolRequest.name}' triggered an interrupt${ie.metadata ? `: ${JSON.stringify(ie.metadata)}` : ''}`
      );
      return {
        // The model's original request, not one rewritten by middleware: this
        // goes back into the model message, and a restart runs it through
        // middleware again.
        interrupt: {
          toolRequest: part.toolRequest,
          metadata: { ...part.metadata, interrupt: ie.metadata || true },
        },
      };
    }
    if (rawRequest.failOnToolError || initialCtx.abortSignal?.aborted) {
      throw toolFailureError(part.toolRequest.name, e, initialCtx.abortSignal);
    }
    logger.debug(
      `tool '${part.toolRequest.name}' failed, returning error to the model: ${getErrorMessage(e)}`
    );
    if (!toolSpanStarted) {
      await recordFailedToolSpan(
        part.toolRequest.name,
        part.toolRequest.input,
        e
      );
    }
    return { response: toolErrorResponse(part, e) };
  }
}

/**
 * resolveToolRequests is responsible for executing the tools requested by the model for a single turn. it
 * returns either a toolMessage to append or a revisedModelMessage when an interrupt occurs.
 */
export async function resolveToolRequests(
  rawRequest: GenerateActionOptions,
  generatedMessage: MessageData,
  tools: ToolAction[],
  middleware: GenerateMiddlewareDef[] = [],
  options?: ToolResolveOptions
): Promise<{
  revisedModelMessage?: MessageData;
  toolMessage?: MessageData;
}> {
  const toolMap = toToolMap(tools);

  // Tools run concurrently and finish in any order. Responses are keyed by
  // their request's position in the model message and emitted in that order
  // below, so the tool message is deterministic across runs.
  const responseByIndex = new Map<number, ToolResponsePart>();
  let hasInterrupts = false;

  const revisedModelMessage = {
    ...generatedMessage,
    content: [...generatedMessage.content],
  };

  await Promise.all(
    revisedModelMessage.content.map(async (part, i) => {
      if (!part.toolRequest) return; // skip non-tool-request parts

      const { response, interrupt } = await resolveToolRequest(
        rawRequest,
        part as ToolRequestPart,
        toolMap,
        middleware,
        toRunOptions(part as ToolRequestPart, options)
      );

      if (response) {
        responseByIndex.set(i, response);
        revisedModelMessage.content[i] = toPendingOutput(part, response);
      }

      if (interrupt) {
        revisedModelMessage.content[i] = interrupt;
        hasInterrupts = true;
      }
    })
  );

  if (hasInterrupts) {
    return { revisedModelMessage };
  }

  if (responseByIndex.size === 0) {
    return {};
  }

  return {
    toolMessage: { role: 'tool', content: inRequestOrder(responseByIndex) },
  };
}

/** Returns the collected tool responses ordered by their request's position. */
function inRequestOrder(
  responseByIndex: Map<number, ToolResponsePart>
): ToolResponsePart[] {
  return [...responseByIndex.keys()]
    .sort((a, b) => a - b)
    .map((i) => responseByIndex.get(i)!);
}

/**
 * Pairs each tool request in `requests` with its reply or restart from
 * `resume`. Returns one entry per request, `{}` when nothing was paired.
 *
 * A model that sends no tool call ids (Gemini without ids, Ollama, many
 * OpenAI-compatible servers) can ask for the same tool twice in one turn, and
 * then both requests carry the same name and an undefined ref. Each directive
 * is therefore handed out at most once, tracked by its index in its list (so
 * the same object passed twice still counts as two directives):
 *
 * 1. Restarts are paired first with the request whose input equals the
 *    restart's original input (`metadata.replacedInput` when `replaceInput`
 *    was used, otherwise its input), so a restart reaches the request it was
 *    made from whatever its position and whatever replies are mixed in.
 * 2. The remaining requests then take, in request order, the next unused reply
 *    with the same name and ref, or else the next unused restart, so the n-th
 *    such request gets the n-th such directive, just as `tool.respond()` and
 *    `tool.restart()` were called on the n-th interrupt.
 */
function pairResumeDirectives(
  requests: Part[],
  resume: GenerateActionOptions['resume']
): Array<{ respond?: ToolResponsePart; restart?: ToolRequestPart }> {
  const respond = (resume?.respond || []) as ToolResponsePart[];
  const restart = (resume?.restart || []) as ToolRequestPart[];
  const usedRespond = new Set<number>();
  const usedRestart = new Set<number>();
  const sameCall = (
    a: { name: string; ref?: string } | undefined,
    b: { name: string; ref?: string }
  ) => !!a && a.name === b.name && a.ref === b.ref;
  const takeIndex = (
    list: Part[],
    used: Set<number>,
    accept: (p: Part) => boolean
  ) => {
    const i = list.findIndex((p, j) => !used.has(j) && accept(p));
    if (i >= 0) used.add(i);
    return i;
  };

  const pending = (part: Part): part is ToolRequestPart =>
    isToolRequest(part) && !(part.metadata && 'pendingOutput' in part.metadata);

  const directives: Array<{
    respond?: ToolResponsePart;
    restart?: ToolRequestPart;
  }> = requests.map(() => ({}));

  // Pass 1: restarts whose original input equals the request's input.
  requests.forEach((part, i) => {
    if (!pending(part)) return;
    const j = takeIndex(
      restart,
      usedRestart,
      (r) =>
        sameCall(r.toolRequest, part.toolRequest) &&
        deepEqual(
          r.metadata && 'replacedInput' in r.metadata
            ? r.metadata.replacedInput
            : r.toolRequest?.input,
          part.toolRequest.input
        )
    );
    if (j >= 0) directives[i] = { restart: restart[j] };
  });

  // Pass 2: remaining requests, in request order, reply first then restart.
  requests.forEach((part, i) => {
    if (!pending(part) || directives[i].restart) return;
    const j = takeIndex(respond, usedRespond, (r) =>
      sameCall(r.toolResponse, part.toolRequest)
    );
    if (j >= 0) {
      directives[i] = { respond: respond[j] };
      return;
    }
    const k = takeIndex(restart, usedRestart, (r) =>
      sameCall(r.toolRequest, part.toolRequest)
    );
    if (k >= 0) directives[i] = { restart: restart[k] };
  });

  return directives;
}

async function resolveResumedToolRequest(
  rawRequest: GenerateActionOptions,
  part: ToolRequestPart,
  directive: { respond?: ToolResponsePart; restart?: ToolRequestPart },
  toolMap: Record<string, ToolAction>,
  middleware: GenerateMiddlewareDef[] = [],
  options?: ToolResolveOptions
): Promise<{
  toolRequest?: ToolRequestPart;
  toolResponse?: ToolResponsePart;
  interrupt?: ToolRequestPart;
}> {
  // Key presence, not truthiness: a tool that legitimately returned a falsy
  // output still completed, and its outcome is what the replay restores.
  if (part.metadata && 'pendingOutput' in part.metadata) {
    const { pendingOutput, pendingContent, pendingMetadata, ...metadata } =
      part.metadata;
    // Restore the multipart content and the response metadata the original
    // call carried, stashed next to pendingOutput by `toPendingOutput`. Both
    // may have been through a JSON round-trip, so they are taken as-is.
    const toolResponse: ToolResponsePart = {
      toolResponse: {
        name: part.toolRequest.name,
        ref: part.toolRequest.ref,
        output: pendingOutput,
        ...(Array.isArray(pendingContent) &&
          pendingContent.length > 0 && { content: pendingContent }),
      },
      metadata: {
        ...metadata,
        source: 'pending',
        ...(pendingMetadata && typeof pendingMetadata === 'object'
          ? pendingMetadata
          : {}),
      },
    };

    // strip the pending keys from metadata when returning
    return stripUndefinedProps({
      toolResponse,
      toolRequest: { ...part, metadata },
    });
  }

  // if there's a corresponding reply, append it to toolResponses
  const providedResponse = directive.respond;
  if (providedResponse) {
    const toolResponse = providedResponse;

    // remove the 'interrupt' but leave a 'resolvedInterrupt'
    const { interrupt, ...metadata } = part.metadata || {};
    return stripUndefinedProps({
      toolResponse,
      toolRequest: {
        ...part,
        metadata: { ...metadata, resolvedInterrupt: interrupt },
      },
    });
  }

  // if there's a corresponding restart, execute then add to toolResponses
  const restartRequest = directive.restart;
  if (restartRequest) {
    const { response, interrupt } = await resolveToolRequest(
      rawRequest,
      restartRequest,
      toolMap,
      middleware,
      toRunOptions(restartRequest, options)
    );

    // if there's a new interrupt, return it
    if (interrupt) return { interrupt };

    if (response) {
      const toolResponse = response;

      // remove the 'interrupt' but leave a 'resolvedInterrupt'
      const { interrupt, ...metadata } = part.metadata || {};
      return stripUndefinedProps({
        toolResponse,
        toolRequest: {
          ...part,
          metadata: { ...metadata, resolvedInterrupt: interrupt },
        },
      });
    }
  }

  throw new GenkitError({
    status: 'INVALID_ARGUMENT',
    message: `Unresolved tool request '${part.toolRequest.name}${part.toolRequest.ref ? `#${part.toolRequest.ref}` : ''}' was not handled by the 'resume' argument. You must supply replies or restarts for all interrupted tool requests.'`,
  });
}

/** Amends message history to handle `resume` arguments. Returns the amended history. */
export async function resolveResumeOption(
  registry: Registry,
  rawRequest: GenerateActionOptions,
  tools: ToolAction[],
  middleware: GenerateMiddlewareDef[] = [],
  options?: ToolResolveOptions
): Promise<{
  revisedRequest?: GenerateActionOptions;
  interruptedResponse?: GenerateResponseData;
  toolMessage?: MessageData;
}> {
  if (!rawRequest.resume) return { revisedRequest: rawRequest }; // no-op if no resume option
  const toolMap = toToolMap(tools);

  const messages = rawRequest.messages;
  const lastMessage = messages.at(-1);

  if (
    !lastMessage ||
    lastMessage.role !== 'model' ||
    !lastMessage.content.find((p) => p.toolRequest)
  ) {
    throw new GenkitError({
      status: 'FAILED_PRECONDITION',
      message: `Cannot 'resume' generation unless the previous message is a model message with at least one tool request.`,
    });
  }

  // Directives resolve concurrently; responses are keyed by their request's
  // position so the resumed tool message is emitted in request order, matching
  // a first-run tool message.
  const responseByIndex = new Map<number, ToolResponsePart>();
  let interrupted = false;

  // Pair each tool request with its reply or restart up front, so that two
  // requests with the same name and ref (a model that sends no ids) each get
  // their own directive instead of both getting the first.
  const directives = pairResumeDirectives(
    lastMessage.content,
    rawRequest.resume
  );

  const newContent = await Promise.all(
    lastMessage.content.map(async (part, i) => {
      if (!isToolRequest(part)) return part;
      const resolved = await resolveResumedToolRequest(
        rawRequest,
        part,
        directives[i],
        toolMap,
        middleware,
        options
      );
      if (resolved.interrupt) {
        interrupted = true;
        return resolved.interrupt;
      }

      responseByIndex.set(i, resolved.toolResponse!);
      return resolved.toolRequest!;
    })
  );

  if (interrupted) {
    // Siblings resolved in this resume (restarted runs, supplied responses,
    // replayed pending outputs) are preserved as pendingOutput on their
    // request parts, the way a first-run interrupt preserves completed
    // siblings, so the next resume replays their outcomes instead of
    // demanding new directives.
    for (const [i, response] of responseByIndex) {
      newContent[i] = toPendingOutput(
        newContent[i] as ToolRequestPart,
        response
      );
    }
    lastMessage.content = newContent;
    return {
      interruptedResponse: {
        finishReason: 'interrupted',
        finishMessage:
          'One or more tools triggered interrupts while resuming generation. The model was not called.',
        message: lastMessage,
      },
    };
  }
  lastMessage.content = newContent;

  const numToolRequests = lastMessage.content.filter(
    (p) => !!p.toolRequest
  ).length;
  if (responseByIndex.size !== numToolRequests) {
    throw new GenkitError({
      status: 'FAILED_PRECONDITION',
      message: `Expected ${numToolRequests} tool responses but resolved to ${responseByIndex.size}.`,
      detail: {
        toolResponses: inRequestOrder(responseByIndex),
        message: lastMessage,
      },
    });
  }

  const toolMessage: MessageData = {
    role: 'tool',
    content: inRequestOrder(responseByIndex),
    metadata: {
      resumed: rawRequest.resume.metadata || true,
    },
  };

  return stripUndefinedProps({
    revisedRequest: {
      ...rawRequest,
      resume: undefined,
      messages: [...messages, toolMessage],
    },
    toolMessage,
  });
}

export async function resolveRestartedTools(
  registry: Registry,
  rawRequest: GenerateActionOptions,
  middleware: GenerateMiddlewareDef[] = [],
  options?: ToolResolveOptions
): Promise<ToolRequestPart[]> {
  const tools = await resolveTools(registry, rawRequest.tools);
  // rawRequest.tools only holds user-provided tools (treated as immutable). We must
  // harvest active middleware tools here to ensure we can resolve tools dynamically
  // injected by plugins.
  tools.push(...middleware.flatMap((m) => m.tools || []));
  const toolMap = toToolMap(tools);
  const lastMessage = rawRequest.messages.at(-1);
  if (!lastMessage || lastMessage.role !== 'model') return [];

  const restarts = lastMessage.content.filter(
    (p) => p.toolRequest && p.metadata?.resumed
  ) as ToolRequestPart[];

  return await Promise.all(
    restarts.map(async (p) => {
      const { response, interrupt } = await resolveToolRequest(
        rawRequest,
        p,
        toolMap,
        middleware,
        toRunOptions(p, options)
      );

      // this means that it interrupted *again* after the restart
      if (interrupt) return interrupt;
      return toPendingOutput(p, response!);
    })
  );
}
