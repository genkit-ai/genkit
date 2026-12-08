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

import { Channel } from '../core/async.js';
import {
  GenkitError,
  isAction,
  runWithContext,
  sentinelNoopStreamingCallback,
  type Action,
  type ActionContext,
  type GenkitSchema,
  type HttpErrorWireFormat,
  type InferOutput,
  type StreamingCallback,
} from '../core/index.js';
import { Registry } from '../core/registry.js';
import { toJsonSchema } from '../core/schema.js';
import {
  injectInstructions,
  resolveFormat,
  resolveInstructions,
} from './formats/index.js';
import {
  generateHelper,
  loopFailureOf,
  shouldInjectFormatInstructions,
  type LoopRecord,
} from './generate/action.js';
import { GenerateResponseChunk } from './generate/chunk.js';
import {
  GenerateMiddleware,
  GenerateMiddlewareDef,
  resolveMiddleware,
  type GenerateMiddlewareArgument,
} from './generate/middleware.js';
import { GenerateResponse } from './generate/response.js';
import { Message } from './message.js';
import {
  GenerateResponseData,
  ResolvedModel,
  resolveModel,
  type GenerateActionOptions,
  type GenerateRequest,
  type MessageData,
  type MiddlewareRef,
  type ModelArgument,
  type Part,
  type ToolRequestPart,
  type ToolResponsePart,
} from './model.js';
import { isExecutablePrompt, type ExecutablePrompt } from './prompt.js';
import {
  ResourceAction,
  ResourceArgument,
  isDynamicResourceAction,
  resolveResources,
} from './resource.js';
import {
  assertNotPrompt,
  isDynamicTool,
  resolveTools,
  toToolDefinition,
  type ToolArgument,
} from './tool.js';

export { GenerateResponse, GenerateResponseChunk };

/** Specifies how tools should be called by the model. */
export type ToolChoice = 'auto' | 'required' | 'none';

/** Configuration for the desired output format and schema of a generate request. */
export interface OutputOptions<O extends GenkitSchema = GenkitSchema> {
  format?: string;
  contentType?: string;
  instructions?: boolean | string;
  schema?: O;
  jsonSchema?: any;
  constrained?: boolean;
}

/** ResumeOptions configure how to resume generation after an interrupt. */
export interface ResumeOptions {
  /**
   * respond should contain a single or list of `toolResponse` parts corresponding
   * to interrupt `toolRequest` parts from the most recent model message. Each
   * entry must have a matching `name` and `ref` (if supplied) for its `toolRequest`
   * counterpart.
   *
   * Tools have a `.respond` helper method to construct a reply ToolResponse and validate
   * the data against its schema. Call `myTool.respond(interruptToolRequest, yourReplyData)`.
   */
  respond?: ToolResponsePart | ToolResponsePart[];
  /**
   * restart will run a tool again with additionally supplied metadata passed through as
   * a `resumed` option in the second argument. This allows for scenarios like conditionally
   * requesting confirmation of an LLM's tool request.
   *
   * Tools have a `.restart` helper method to construct a restart ToolRequest. Call
   * `myTool.restart(interruptToolRequest, resumeMetadata)`.
   *
   */
  restart?: ToolRequestPart | ToolRequestPart[];
  /** Additional metadata to annotate the created tool message with in the "resume" key. */
  metadata?: Record<string, any>;
}

/**
 * Options for making a generation request using {@link Genkit.generate} or {@link Genkit.generateStream}.
 */
export interface GenerateOptions<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
> {
  /** A model name (e.g. `googleai/gemini-flash-latest`) or reference. */
  model?: ModelArgument<CustomOptions>;
  /**
   * Runs the model as a background (long running) operation. `model` is
   * resolved as a background model only, and the response carries an
   * `operation` to poll with `checkOperation()` instead of a message:
   *
   * ```ts
   * let { operation } = await ai.generate({
   *   model: googleAI.model('deep-research-preview-04-2026'),
   *   prompt: 'Research the history of the bicycle.',
   *   background: true,
   * });
   * while (!operation?.done) {
   *   await new Promise((r) => setTimeout(r, 5000));
   *   operation = await ai.checkOperation(operation!);
   * }
   * ```
   *
   * Defaults to `false`: `model` is resolved as a regular model only. The
   * tool loop, structured output parsing and streaming do not apply to a
   * background call.
   */
  background?: boolean;
  /** The system prompt to be included in the generate request. Can be a string for a simple text prompt or one or more parts for multi-modal prompts (subject to model support). */
  system?: string | Part | Part[];
  /** The prompt for which to generate a response. Can be a string for a simple text prompt or one or more parts for multi-modal prompts. */
  prompt?: string | Part | Part[];
  /** Conversation messages (history) for multi-turn prompting when supported by the underlying model. */
  messages?: (MessageData & { content: Part[] | string | (string | Part)[] })[];
  /** List of registered tool names or actions to treat as a tool for this generation if supported by the underlying model. */
  tools?: ToolArgument[];
  /** List of dynamic resources to be made available to this generate request. */
  resources?: ResourceArgument[];
  /** Specifies how tools should be called by the model.  */
  toolChoice?: ToolChoice;
  /** Configuration for the generation request. */
  config?: InferOutput<CustomOptions>;
  /** Configuration for the desired output of the request. Defaults to the model's default output if unspecified. */
  output?: OutputOptions<O>;
  /**
   * resume provides convenient capabilities for continuing generation
   * after an interrupt is triggered. Example:
   *
   * ```ts
   * const myInterrupt = ai.defineInterrupt({...});
   *
   * const response = await ai.generate({
   *   tools: [myInterrupt],
   *   prompt: "Call myInterrupt",
   * });
   *
   * const interrupt = response.interrupts[0];
   *
   * const resumedResponse = await ai.generate({
   *   messages: response.messages,
   *   resume: myInterrupt.respond(interrupt, {note: "this is the reply data"}),
   * });
   * ```
   *
   * @beta
   */
  resume?: ResumeOptions;
  /** When true, return tool calls for manual processing instead of automatically resolving them. */
  returnToolRequests?: boolean;
  /** Maximum number of tool call iterations that can be performed in a single generate call (default 5). */
  maxTurns?: number;
  /** When provided, models supporting streaming will call the provided callback with chunks as generation progresses. */
  onChunk?: StreamingCallback<GenerateResponseChunk>;
  /**
   * Generate middleware to apply to this call, e.g. `use: [retry()]`. Each
   * entry is what calling a `generateMiddleware(...)` factory returns.
   */
  use?: GenerateMiddlewareArgument[];
  /** Additional context (data, like e.g. auth) to be passed down to tools, prompts and other sub actions. */
  context?: ActionContext;
  /** Abort signal for the generate request. */
  abortSignal?: AbortSignal;
  /**
   * Whether a failed generation throws (the default) or resolves with a
   * response that reports it. With `false`, a failure once the request has
   * resolved returns a {@link GenerateResponse} carrying `error` and the
   * conversation the loop completed, ending at a turn seam (see
   * {@link generate}); a failure before that (an unknown model or tool,
   * invalid options) still throws, since there is nothing to return.
   */
  throwOnError?: boolean;
  /** Custom step name for this generate call to display in trace views. Defaults to "generate". */
  stepName?: string;
  /**
   * Additional metadata describing the GenerateOptions, used by tooling. If
   * this is an instance of a rendered dotprompt, will contain any prompt
   * metadata contained in the original frontmatter.
   **/
  metadata?: Record<string, any>;
}

export async function toGenerateRequest(
  registry: Registry,
  options: GenerateOptions
): Promise<GenerateRequest> {
  const messages: MessageData[] = [];
  if (options.system) {
    messages.push({
      role: 'system',
      content: Message.parseContent(options.system),
    });
  }
  if (options.messages) {
    messages.push(...options.messages.map((m) => Message.parseData(m)));
  }
  if (options.prompt) {
    messages.push({
      role: 'user',
      content: Message.parseContent(options.prompt),
    });
  }
  if (messages.length === 0) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: 'at least one message is required in generate request',
    });
  }
  if (
    options.resume &&
    !(
      messages.at(-1)?.role === 'model' &&
      messages.at(-1)?.content.find((p) => !!p.toolRequest)
    )
  ) {
    throw new GenkitError({
      status: 'FAILED_PRECONDITION',
      message: `Last message must be a 'model' role with at least one tool request to 'resume' generation.`,
      detail: messages.at(-1),
    });
  }
  let tools: Action<any, any>[] | undefined;
  if (options.tools) {
    tools = await resolveTools(registry, options.tools);
  }
  let resources: ResourceAction[] | undefined;
  if (options.resources) {
    resources = await resolveResources(registry, options.resources);
  }

  const resolvedSchema = toJsonSchema({
    schema: options.output?.schema,
    jsonSchema: options.output?.jsonSchema,
  });

  const resolvedFormat = await resolveFormat(registry, options.output);
  const instructions = resolveInstructions(
    resolvedFormat,
    resolvedSchema,
    options?.output?.instructions
  );

  const out = {
    messages: shouldInjectFormatInstructions(
      resolvedFormat?.config,
      options.output
    )
      ? injectInstructions(messages, instructions)
      : messages,
    config: options.config,
    tools: tools?.map(toToolDefinition) || [],
    resources: resources?.map((a) => a.__action) || [],
    output: {
      ...(resolvedFormat?.config || {}),
      ...options.output,
      schema: resolvedSchema,
    },
  } as GenerateRequest;
  if (!out?.output?.schema) delete out?.output?.schema;
  return out;
}

/**
 * An error that includes the partial {@link GenerateResponse} that triggered
 * it, on `detail.response`.
 *
 * A caller catches one when the model returned a blocked response or none, or
 * when the loop refused to run past `maxTurns`. At `maxTurns`,
 * `detail.response` is the round the loop refused to run, the raw last turn:
 * it ends in tool requests nothing answered, so it is not a conversation to
 * send again (`throwOnError: false` returns one that is). The `generate`
 * action (the reflection API) also reports every other failure once the
 * request has resolved as one, wrapping the cause (available as `cause`)
 * with the conversation the loop completed on `detail.response`. See
 * {@link generate} for the contract.
 *
 * Only the failure's classification travels on the wire: {@link toJSON}
 * carries the status, the message, and the response's finish reason, never
 * the response itself, so an HTTP error body does not repeat the request's
 * messages.
 */
export class GenerationResponseError extends GenkitError {
  detail: {
    response: GenerateResponse;
    [otherDetails: string]: any;
  };

  constructor(
    response: GenerateResponse<any>,
    message: string,
    status?: GenkitError['status'],
    detail?: Record<string, any>,
    options?: {
      /** The underlying error, exposed as the standard `Error.cause`. */
      cause?: unknown;
      /** Overrides the message sent to a client; see {@link GenkitError.publicMessage}. */
      publicMessage?: string;
    }
  ) {
    const cause = options?.cause;
    super({
      status: status || 'FAILED_PRECONDITION',
      message,
      cause,
      publicMessage: options?.publicMessage,
      ...(cause instanceof GenkitError && {
        source: cause.source,
        responseMetadata: cause.responseMetadata,
      }),
    });
    const inherited = cause instanceof GenkitError ? cause.detail : undefined;
    this.detail = {
      ...(inherited &&
      typeof inherited === 'object' &&
      !Array.isArray(inherited)
        ? inherited
        : {}),
      ...detail,
      response,
    };
  }

  /**
   * The wire form: the status, the message, and the response's finish reason
   * and finish message, with the same text a client is allowed to see (see
   * {@link GenkitError.publicMessage}). Neither the response nor a request
   * rides along.
   */
  toJSON(): HttpErrorWireFormat {
    const { response, request: _request, ...details } = this.detail;
    const finishMessage = this.publicMessage ?? response?.finishMessage;
    return {
      details: {
        ...details,
        finishReason: response?.finishReason,
        ...(finishMessage && { finishMessage }),
      },
      status: this.status,
      message: this.publicMessage ?? this.originalMessage,
    };
  }
}

/**
 * Reports that the generate loop stopped because the caller stopped it rather
 * than because something broke. A caller catches one for the `maxTurns`
 * limit, with status `ABORTED` and the round the loop refused to run on
 * `detail.response`; every other stop reaches a caller as the cancellation or
 * timeout error itself, or, with `throwOnError: false`, as a response that
 * reports `aborted`. The `generate` action reports every stop as one, with a
 * partial response that reports `finishReason` `aborted` on
 * `detail.response`.
 *
 * The rule reads the request's `abortSignal` and the error's identity, never
 * a status: the loop stopped on the caller's behalf when the signal had fired
 * by the time a failure was classified, when the model call rejected with an
 * `AbortError` or `TimeoutError` (what the platform raises for a cancelled or
 * timed-out call, whether or not the loop's own signal fired), or when the
 * loop reached the `maxTurns` limit. A provider answering with a
 * `GenkitError` of status `ABORTED` or `DEADLINE_EXCEEDED` is a failure, not
 * a stop.
 *
 * `status` is `ABORTED` for the turn limit, `CANCELLED` or
 * `DEADLINE_EXCEEDED` for a bare cancellation or timeout, and, when the
 * signal fired while the model reported a `GenkitError`, that error's own
 * status. A tool that failed after the signal fired reports `CANCELLED`.
 */
export class GenerationAbortedError extends GenerationResponseError {}

async function toolsToActionRefs(
  registry: Registry,
  toolOpt?: ToolArgument[]
): Promise<string[] | undefined> {
  if (!toolOpt) return;

  const tools: string[] = [];

  for (const t of toolOpt) {
    if (typeof t === 'string') {
      const names = await resolveFullToolNames(registry, t);
      tools.push(...names);
    } else if (isAction(t) || isDynamicTool(t)) {
      assertNotPrompt(t);
      tools.push(`/${t.__action.metadata?.type}/${t.__action.name}`);
    } else if (isExecutablePrompt(t)) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `Prompt '${(t as ExecutablePrompt).ref.name}' cannot be used as a tool.`,
      });
    } else {
      throw new Error(`Unable to determine type of tool: ${JSON.stringify(t)}`);
    }
  }
  return tools;
}

async function resourcesToActionRefs(
  registry: Registry,
  resOpt?: ResourceArgument[]
): Promise<string[] | undefined> {
  if (!resOpt) return;

  const resources: string[] = [];

  for (const r of resOpt) {
    if (typeof r === 'string') {
      const names = await resolveFullResourceNames(registry, r);
      resources.push(...names);
    } else if (isAction(r)) {
      resources.push(`/resource/${r.__action.name}`);
    } else {
      throw new Error(`Unable to resolve resource: ${JSON.stringify(r)}`);
    }
  }
  return resources;
}

function messagesFromOptions(options: GenerateOptions): MessageData[] {
  const messages: MessageData[] = [];
  if (options.system) {
    messages.push({
      role: 'system',
      content: Message.parseContent(options.system),
    });
  }
  if (options.messages) {
    messages.push(...options.messages);
  }
  if (options.prompt) {
    messages.push({
      role: 'user',
      content: Message.parseContent(options.prompt),
    });
  }
  if (messages.length === 0) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: 'at least one message is required in generate request',
    });
  }
  return messages;
}

/** A GenerationBlockedError is thrown when a generation is blocked. */
export class GenerationBlockedError extends GenerationResponseError {}

/**
 * Converts the `use` list of a generate call into plain `MiddlewareRef`s,
 * registering each ref's middleware definition (`__def`, set by calling a
 * `generateMiddleware(...)` factory) if nothing is registered under its name
 * yet. A middleware registered up front (e.g. via `myMiddleware.plugin()`)
 * takes precedence, so its plugin options apply.
 *
 * Throws INVALID_ARGUMENT for anything else, including plain middleware
 * functions: wrap those with `generateMiddleware`.
 *
 * @param registry The registry to look up and register middleware in.
 * @param middlewareList The `use` entries.
 * @returns The refs, without their definitions.
 */
export async function normalizeMiddleware(
  registry: Registry,
  middlewareList?: readonly GenerateMiddlewareArgument[]
): Promise<MiddlewareRef[]> {
  const refs: MiddlewareRef[] = [];
  // Widened to `unknown`: plain JS callers can pass anything, so each entry
  // is checked at runtime.
  const entries: readonly unknown[] = middlewareList ?? [];
  for (const middleware of entries) {
    if (typeof middleware === 'function') {
      throw invalidMiddlewareError(middleware);
    }
    if (isMiddlewareRef(middleware)) {
      const registered = await registry.lookupValue<GenerateMiddleware>(
        'middleware',
        middleware.name
      );
      if (!registered && middleware.__def) {
        registry.registerValue('middleware', middleware.name, middleware.__def);
      }
      refs.push({ name: middleware.name, config: middleware.config });
      continue;
    }
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Unsupported entry in 'use': ${describeUseEntry(middleware)}. Expected generate middleware, e.g. 'use: [retry()]'.`,
    });
  }
  return refs;
}

function assertGenerateOptionsObject(
  options: unknown,
  fnName: 'generate' | 'generateStream'
): void {
  if (typeof options === 'string' || Array.isArray(options)) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `${fnName}() takes an options object: use ai.${fnName}({ prompt }) instead of ai.${fnName}(prompt).`,
    });
  }
}

/**
 * Short description of a rejected `use` entry for error messages. Avoids
 * JSON.stringify, which throws on circular objects and could dump large or
 * sensitive values into the error.
 */
function describeUseEntry(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value !== 'object') return `${typeof value} ${String(value)}`;
  const ctor = Object.getPrototypeOf(value)?.constructor?.name;
  return `object (${ctor || 'no prototype'}) with keys [${Object.keys(value).join(', ')}]`;
}

/** A `MiddlewareRef` as returned by a `generateMiddleware(...)` factory. */
type MiddlewareRefWithDef = MiddlewareRef & { __def?: GenerateMiddleware };

function isMiddlewareRef(value: unknown): value is MiddlewareRefWithDef {
  return (
    typeof value === 'object' &&
    value !== null &&
    'name' in value &&
    typeof value.name === 'string'
  );
}

function invalidMiddlewareError(fn: { name: string }): GenkitError {
  if ('instantiate' in fn) {
    return new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Middleware '${fn.name}' must be called with () when used in 'use', e.g. 'use: [${fn.name}()]'.`,
    });
  }
  return new GenkitError({
    status: 'INVALID_ARGUMENT',
    message:
      `'use' in generate and prompt options only accepts generate middleware ` +
      `(created with generateMiddleware()), got a function. Wrap it with ` +
      `generateMiddleware({ name }, () => ({ model: (req, ctx, next) => ... })).`,
  });
}

/**
 * Rejects the removed `docs` option. Typed callers get a compile error, but
 * plain JS callers and options built in a variable or spread from another
 * object would otherwise have their retrieved context dropped silently.
 *
 * @param options Generate options or prompt config to check.
 * @param where Name of the API for the error message, e.g. `generate`.
 */
export function assertNoDocsOption(options: object, where: string): void {
  if ('docs' in options && options.docs !== undefined) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message:
        `'docs' is no longer supported in ${where} options. Inject the ` +
        `document content into the prompt or messages yourself, e.g. ` +
        `append docs.map((d) => d.text).join('\\n') to the prompt.`,
    });
  }
}

/**
 * Generate calls a generative model based on the provided prompt and configuration. If
 * `history` is provided, the generation will include a conversation history in its
 * request. If `tools` are provided, the generate method will automatically resolve
 * tool calls returned from the model unless `returnToolRequests` is set to `true`.
 *
 * See `GenerateOptions` for detailed information about available options.
 *
 * A failed generation throws by default: a tool's own error, the model's own
 * error, the validation error for structured output that does not match the
 * schema, a {@link GenerationBlockedError} for a blocked response, a
 * {@link GenerationResponseError} for a response without a message, a
 * {@link GenerationAbortedError} for the `maxTurns` limit, and a middleware
 * hook's own error. At `maxTurns`, `detail.response` is the round the loop
 * refused to run: it ends in tool requests nothing answered, so it is not a
 * conversation to send again.
 *
 * With `throwOnError: false`, a failure once the request has resolved
 * resolves instead with a {@link GenerateResponse} that reports it. The
 * response's `error` is the failure classified (a status, a message, and the
 * error's own structured details) and its `finishMessage` the same text. It
 * reports `finishReason` `failed` when something broke (a model call, a
 * tool, a hook) and `aborted` when the caller stopped the loop: the
 * `abortSignal` fired, the model call was cancelled or timed out, or
 * `maxTurns` was reached. Such a response has no `message`, and its
 * `messages` end at a turn seam: the messages the failing turn started from,
 * which are the caller's own or a run of completed [model with tool requests,
 * tool with every response] rounds, and nothing from the failing turn, since
 * a conversation ending in a tool request nothing answered is one no provider
 * accepts. A failed tool discards the whole round it opened and is reported
 * as INTERNAL under `tool "<name>" failed`; text streamed before a failure
 * still reached `onChunk`. Three failures keep the model's own message and
 * finish reason beside `error`: a blocked response, a response without a
 * message, and a response the model completed but post-processing rejected
 * (structured output that does not match the schema). A resume whose
 * restarted tool interrupted again keeps `finishReason` `interrupted` under
 * its FAILED_PRECONDITION error and is answered with `resume` rather than
 * sent again.
 *
 * Errors raised before the request resolves (an unknown model, tool, or
 * resource, invalid options, or a `generate` middleware hook that fails
 * before running the first turn) throw in both modes: there is no response
 * to return.
 *
 * @param options The options for this generation request.
 * @returns The generated response based on the provided parameters.
 */
export async function generate<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  options:
    | GenerateOptions<O, CustomOptions>
    | PromiseLike<GenerateOptions<O, CustomOptions>>
): Promise<GenerateResponse<InferOutput<O>>> {
  const rawOptions = await Promise.resolve(options);
  assertGenerateOptionsObject(rawOptions, 'generate');
  const resolvedOptions: GenerateOptions<O, CustomOptions> = {
    ...rawOptions,
  };
  assertNoDocsOption(resolvedOptions, 'generate');
  // Before any resolution, so a bad combination fails fast and the same way
  // whether or not the model exists.
  const streamingCallback = stripNoop(resolvedOptions.onChunk);
  if (resolvedOptions.background && streamingCallback) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message:
        'Background generation does not stream: drop `onChunk`, or use ' +
        '`generate()` instead of `generateStream()`.',
    });
  }
  const resolvedFormat = await resolveFormat(registry, resolvedOptions.output);

  registry = Registry.withParent(registry);

  maybeRegisterDynamicTools(registry, resolvedOptions);
  maybeRegisterDynamicResources(registry, resolvedOptions);

  const middlewareRefs = await normalizeMiddleware(
    registry,
    resolvedOptions.use
  );
  resolvedOptions.use = middlewareRefs;

  const params = await toGenerateActionOptions(registry, resolvedOptions);

  const tools = await toolsToActionRefs(registry, resolvedOptions.tools);
  const resources = await resourcesToActionRefs(
    registry,
    resolvedOptions.resources
  );

  const resolvedMiddleware = await resolveMiddleware(registry, middlewareRefs);
  maybeRegisterDynamicMiddlewareTools(registry, resolvedMiddleware);

  let response: GenerateResponseData;
  const record: LoopRecord = {};
  try {
    response = await runWithContext(resolvedOptions.context, () =>
      generateHelper(registry, {
        rawRequest: params,
        middleware: resolvedMiddleware,
        abortSignal: resolvedOptions.abortSignal,
        streamingCallback,
        record,
      })
    );
  } catch (e) {
    // The loop records a failure with the conversation it completed. A
    // caller that asked for failures on the response gets that response.
    const failure = loopFailureOf(record, e);
    if (failure && resolvedOptions.throwOnError === false) {
      // Safe: a failed or aborted partial has no message, so its `output` is
      // null, and a rejected completion's partial is the turn's own response,
      // parsed with this request's output format.
      return failure.partial as GenerateResponse<InferOutput<O>>;
    }
    throw e;
  }
  const request = await toGenerateRequest(registry, {
    ...resolvedOptions,
    tools,
    resources,
  });
  return new GenerateResponse<InferOutput<O>>(response, {
    request: response.request ?? request,
    parser: resolvedFormat?.handler(request.output?.schema).parseMessage,
  });
}

export function maybeRegisterDynamicMiddlewareTools(
  registry: Registry,
  middlewares?: GenerateMiddlewareDef[]
) {
  middlewares?.forEach((mw) => {
    mw.tools?.forEach((t) => {
      if (isDynamicTool(t)) {
        registry.registerAction('tool.v2', t);
      }
    });
  });
}

function maybeRegisterDynamicTools<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(registry: Registry, options: GenerateOptions<O, CustomOptions>) {
  options?.tools?.forEach((t) => {
    if (isDynamicTool(t)) {
      registry.registerAction('tool.v2', t);
    }
  });
}

function maybeRegisterDynamicResources<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(registry: Registry, options: GenerateOptions<O, CustomOptions>) {
  options?.resources?.forEach((r) => {
    if (isDynamicResourceAction(r)) {
      registry.registerAction('resource', r);
    }
  });
}

export async function toGenerateActionOptions<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  options: GenerateOptions<O, CustomOptions>
): Promise<GenerateActionOptions> {
  let resolvedModel: ResolvedModel<CustomOptions> | undefined;
  if (options.model) {
    resolvedModel = await resolveModel(registry, options.model, {
      background: options.background,
    });
  }
  const tools = await toolsToActionRefs(registry, options.tools);
  const resources = await resourcesToActionRefs(registry, options.resources);
  const messages: MessageData[] = messagesFromOptions(options);

  const resolvedSchema = toJsonSchema({
    schema: options.output?.schema,
    jsonSchema: options.output?.jsonSchema,
  });

  // If is schema is set but format is not explicitly set, default to `json` format.
  if (
    (options.output?.schema || options.output?.jsonSchema) &&
    !options.output?.format
  ) {
    options.output.format = 'json';
  }

  // `schema` is a live validator object (zod, etc.), not wire data: the
  // action options carry its JSON Schema form instead. Keeping it would leak
  // into span input and action output, and a recursive zod v4 schema holds a
  // real object cycle, so serializing it throws.
  const { schema: _schema, ...wireOutput } = options.output ?? {};

  const params: GenerateActionOptions = {
    model: resolvedModel?.modelAction.__action.name,
    // Only set when true, so regular requests (and their traces) look the
    // same as before the field existed.
    ...(options.background ? { background: true } : {}),
    messages: messages,
    tools,
    resources,
    toolChoice: options.toolChoice,
    config: {
      version: resolvedModel?.version,
      ...stripUndefinedOptions(resolvedModel?.config),
      ...stripUndefinedOptions(options.config),
    },
    output: options.output && {
      ...wireOutput,
      format: options.output.format,
      jsonSchema: resolvedSchema,
    },
    // coerce reply and restart into arrays for the action schema
    resume: options.resume && {
      respond: [options.resume.respond || []].flat(),
      restart: [options.resume.restart || []].flat(),
      metadata: options.resume.metadata,
    },
    returnToolRequests: options.returnToolRequests,
    maxTurns: options.maxTurns,
    stepName: options.stepName,
    use: options.use,
  };
  // if config is empty and it was not explicitly passed in, we delete it, don't want {}
  if (Object.keys(params.config).length === 0 && !options.config) {
    delete params.config;
  }
  return params;
}

/**
 * Check if the callback is a noop callback and return undefined -- downstream models
 * expect undefined if no streaming is requested.
 */
function stripNoop<T>(
  callback: StreamingCallback<T> | undefined
): StreamingCallback<T> | undefined {
  if (callback === sentinelNoopStreamingCallback) {
    return undefined;
  }
  return callback;
}

function stripUndefinedOptions(input?: any): any {
  if (!input) return input;
  const copy = { ...input };
  Object.keys(input).forEach((key) => {
    if (copy[key] === undefined) {
      delete copy[key];
    }
  });
  return copy;
}

async function resolveFullToolNames(
  registry: Registry,
  name: string
): Promise<string[]> {
  let names: string[];
  const parts = name.split(':');
  if (parts.length > 1) {
    // Dynamic Action Provider
    names = await registry.resolveActionNames(
      `/dynamic-action-provider/${name}`
    );
    if (names.length) {
      return names;
    }
  }
  if (await registry.lookupAction(`/tool.v2/${name}`)) {
    return [`/tool.v2/${name}`];
  }
  // Legacy: nothing in Genkit registers `tool` actions anymore, but other code
  // might. A plugin that only resolves `'tool'` may register the returned
  // `tool()` under `/tool.v2/`, so re-check `/tool.v2/` after.
  if (await registry.lookupAction(`/tool/${name}`)) {
    return [`/tool/${name}`];
  }
  if (await registry.lookupAction(`/tool.v2/${name}`)) {
    return [`/tool.v2/${name}`];
  }
  throw new Error(`Unable to resolve tool: ${name}`);
}

async function resolveFullResourceNames(
  registry: Registry,
  name: string
): Promise<string[]> {
  let names: string[];
  const parts = name.split(':');
  if (parts.length > 1) {
    // Dynamic Action Provider
    names = await registry.resolveActionNames(
      `/dynamic-action-provider/${name}`
    );
    if (names.length) {
      return names;
    }
  }
  if (await registry.lookupAction(`/resource/${name}`)) {
    return [`/resource/${name}`];
  }
  throw new Error(`Unable to resolve resource: ${name}`);
}

/**
 * Options for {@link Genkit.generateStream}. Same as {@link GenerateOptions},
 * minus `background`: a background call returns an operation, not a stream.
 */
export type GenerateStreamOptions<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
> = Omit<GenerateOptions<O, CustomOptions>, 'background'>;

/** The return type of {@link Genkit.generateStream}, providing both a stream of chunks and the final response. */
export interface GenerateStreamResponse<O = unknown> {
  get stream(): AsyncIterable<GenerateResponseChunk>;
  get response(): Promise<GenerateResponse<O>>;
}

export function generateStream<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  options:
    | GenerateStreamOptions<O, CustomOptions>
    | PromiseLike<GenerateStreamOptions<O, CustomOptions>>
): GenerateStreamResponse<InferOutput<O>> {
  assertGenerateOptionsObject(options, 'generateStream');
  const channel = new Channel<GenerateResponseChunk>();

  const generated = Promise.resolve(options).then((resolvedOptions) => {
    assertGenerateOptionsObject(resolvedOptions, 'generateStream');
    return generate<O, CustomOptions>(registry, {
      ...resolvedOptions,
      onChunk: (chunk) => channel.send(chunk),
    });
  });
  generated.then(
    () => channel.close(),
    (err) => channel.error(err)
  );

  return {
    response: generated,
    stream: channel,
  };
}
