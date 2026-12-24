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

import {
  ActionFnArg,
  GenkitError,
  action,
  assertUnstable,
  isAction,
  stripUndefinedProps,
  z,
  type Action,
  type ActionContext,
  type ActionRunOptions,
  type GenkitSchema,
  type InferInput,
  type InferOutput,
  type JSONSchema7,
} from '../core/index.js';
import type { Registry } from '../core/registry.js';
import { parseSchema, parseSchemaAsync, toJsonSchema } from '../core/schema.js';
import { setCustomMetadataAttributes } from '../core/tracing.js';
import {
  type Part,
  type ToolDefinition,
  type ToolRequestPart,
  type ToolResponsePart,
} from './model.js';
import {
  MultipartToolResponseSchema,
  type MultipartToolResponse,
  type ToolRequest,
} from './parts.js';

/**
 * Interface for tools that support the interrupts / human-in-the-loop pattern.
 * Provides `respond` and `restart` methods for resuming interrupted tool calls.
 * @beta
 */
export interface Resumable<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
> {
  /**
   * respond constructs a tool response corresponding to the provided interrupt tool request
   * using the provided reply data, validating it against the output schema of the tool if
   * it exists.
   *
   * @beta
   */
  respond(
    /** The interrupt tool request to which you want to respond. */
    interrupt: ToolRequestPart,
    /**
     * The data with which you want to respond. Must conform to a tool's output schema or an
     * interrupt's input schema.
     **/
    outputData: InferInput<O>,
    options?: ToolRespondOptions
  ): ToolResponsePart;

  /**
   * restart constructs a tool request corresponding to the provided interrupt tool request
   * that will then re-trigger the tool after e.g. a user confirms. The `resumedMetadata`
   * supplied to this method will be passed to the tool to allow for custom handling of
   * restart logic.
   *
   * @param interrupt The interrupt tool request you want to restart.
   * @param resumedMetadata The metadata you want to provide to the tool to aide in reprocessing. Defaults to `true` if none is supplied.
   * @param options Additional options for restarting the tool.
   *
   * @beta
   */
  restart(
    interrupt: ToolRequestPart,
    resumedMetadata?: any,
    options?: {
      /**
       * Replace the existing input arguments to the tool with different ones, for example
       * if the user revised an action before confirming. When input is replaced, the existing
       * tool request will be amended in the message history.
       **/
      replaceInput?: InferInput<I>;
    }
  ): ToolRequestPart;
}

/** Options for {@link Resumable.respond} and {@link respondTool}. */
export interface ToolRespondOptions {
  /** Metadata recorded as the `interruptResponse` of the tool response part. */
  metadata?: Record<string, any>;
  /** Content parts (media, text, etc.) to include alongside the output. */
  content?: Part[];
}

/**
 * Type-level view of {@link MultipartToolResponseSchema} with `output` typed by
 * the tool's output schema `O`. The runtime schema can't embed an arbitrary
 * output schema, so only the types carry `O`.
 */
export type ToolResponseSchema<O extends GenkitSchema = GenkitSchema> =
  GenkitSchema<
    MultipartToolResponse<InferInput<O>>,
    MultipartToolResponse<InferOutput<O>>
  >;

/**
 * A tool: an action of type `tool.v2` that returns a {@link MultipartToolResponse}
 * (`{ output, content, metadata }`), with `output` typed by the tool's output
 * schema `O`.
 */
export type ToolAction<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
> = Action<I, ToolResponseSchema<O>, GenkitSchema, ToolRunOptions> &
  Resumable<I, O> & {
    __action: {
      metadata: {
        type: 'tool.v2';
      };
    };
  };

/**
 * @deprecated Every tool is multipart now, use {@link ToolAction}.
 */
export type MultipartToolAction<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
> = ToolAction<I, O>;

/** Runtime options passed to a tool when it is executed by the framework. */
export interface ToolRunOptions extends ActionRunOptions<GenkitSchema> {
  /**
   * If resumed is supplied to a tool at runtime, that means that it was previously interrupted and this is a second
   * @beta
   **/
  resumed?: boolean | Record<string, any>;
  /** The metadata from the tool request that triggered this run. */
  metadata?: Record<string, any>;
  /**
   * The tool request that triggered this run. `ref` is the model's tool call
   * id: it stays the same when the tool is restarted after an interrupt, so it
   * can key idempotency. It is absent when the provider sends no id, and
   * `toolRequest` itself is absent when the tool is called directly rather
   * than by `generate`. Providers only keep refs unique within a conversation,
   * so combine it with a session or conversation id.
   *
   * `input` is what the model sent, before schema parsing. The tool's first
   * argument is the parsed input (defaults and transforms applied); use that.
   */
  toolRequest?: ToolRequest;
}

/**
 * Configuration for a tool.
 */
export interface ToolConfig<I extends GenkitSchema, O extends GenkitSchema> {
  /** Unique name of the tool to use as a key in the registry. */
  name: string;
  /** Description of the tool. This is passed to the model to help understand what the tool is used for. */
  description: string;
  /** Input Zod schema. Mutually exclusive with `inputJsonSchema`. */
  inputSchema?: I;
  /** Input JSON schema. Mutually exclusive with `inputSchema`. */
  inputJsonSchema?: JSONSchema7;
  /** Output Zod schema. Mutually exclusive with `outputJsonSchema`. */
  outputSchema?: O;
  /** Output JSON schema. Mutually exclusive with `outputSchema`. */
  outputJsonSchema?: JSONSchema7;
  /** Metadata to be passed to the tool. */
  metadata?: Record<string, any>;
}

/**
 * A reference to a tool in the form of a name, definition, or the action itself.
 */
export type ToolArgument<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
> = string | ToolAction<I, O> | Action<I, O>;

/**
 * Converts an action to a tool action. Tools are returned as is; any other
 * action (a flow, or a legacy `tool` action registered by other code) is
 * adapted so that its result becomes the tool response `output`.
 */
export function asTool<I extends GenkitSchema, O extends GenkitSchema>(
  registry: Registry,
  action: Action<I, O> | ToolAction<I, O>
): ToolAction<I, O> {
  if (isToolAction(action)) {
    return action as ToolAction<I, O>;
  }

  const fn = (async (input, options) => ({
    output: await action(input, options),
  })) as ToolAction<I, O>;
  fn.__action = {
    ...action.__action,
    metadata: { ...action.__action.metadata, type: 'tool.v2' },
  } as ToolAction<I, O>['__action'];
  return fn;
}

/**
 * Resolves a mix of various formats of tool references to a list of tool actions by looking them up in the registry.
 */
export async function resolveTools<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  tools?: (ToolArgument | ToolDefinition)[]
): Promise<ToolAction[]> {
  if (!tools || tools.length === 0) {
    return [];
  }

  return await Promise.all(
    tools.map(async (ref): Promise<ToolAction> => {
      if (typeof ref === 'string') {
        return await lookupToolByName(registry, ref);
      } else if (isAction(ref)) {
        assertNotPrompt(ref);
        return asTool(registry, ref);
      } else if ((ref as ToolDefinition).name) {
        return await lookupToolByName(
          registry,
          (ref as ToolDefinition).metadata?.originalName ||
            (ref as ToolDefinition).name
        );
      }
      throw new Error('Tools must be strings, tool definitions, or actions.');
    })
  );
}

export async function lookupToolByName(
  registry: Registry,
  name: string
): Promise<ToolAction> {
  const tool =
    (await registry.lookupAction(name)) ||
    (await registry.lookupAction(`/tool.v2/${name}`)) ||
    (await registry.lookupAction(`/dynamic-action-provider/${name}`)) ||
    // Legacy: nothing in Genkit registers `tool` actions anymore, but other
    // code might. A plugin that only resolves `'tool'` may register the
    // returned `tool()` under `/tool.v2/`, so re-check `/tool.v2/` after.
    (await registry.lookupAction(`/tool/${name}`)) ||
    (await registry.lookupAction(`/tool.v2/${name}`));
  if (!tool) {
    throw new Error(`Tool ${name} not found`);
  }
  assertNotPrompt(tool);
  return asTool(registry, tool);
}

/**
 * Throws if an action is a prompt: prompts can't be used as tools (that only
 * served the removed Chat API's multi-agent transfers).
 */
export function assertNotPrompt(action: Action<any, any, any>): void {
  const types = [action.__action?.actionType, action.__action?.metadata?.type];
  if (types.includes('prompt') || types.includes('executable-prompt')) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: `Prompt '${action.__action.name}' cannot be used as a tool.`,
    });
  }
}

/**
 * Converts a tool action to a definition of the tool to be passed to a model.
 */
export function toToolDefinition(
  tool: Action<GenkitSchema, GenkitSchema>
): ToolDefinition {
  const originalName = tool.__action.name;
  let name = originalName;
  if (originalName.includes('/')) {
    name = originalName.substring(originalName.lastIndexOf('/') + 1);
  }

  const out: ToolDefinition = {
    name,
    description: tool.__action.description || '',
    outputSchema: toJsonSchema({
      schema: tool.__action.outputSchema ?? z.void(),
      jsonSchema: tool.__action.outputJsonSchema,
    })!,
    inputSchema: toJsonSchema({
      schema: tool.__action.inputSchema ?? z.void(),
      jsonSchema: tool.__action.inputJsonSchema,
    })!,
  };

  if (tool.__action.key) {
    out.key = tool.__action.key;
  }

  if (originalName !== name) {
    out.metadata = { originalName };
  }

  return out;
}

/** Options available inside a tool's implementation function, including `interrupt` and `context`. */
export interface ToolFnOptions extends ActionFnArg<never> {
  /**
   * A function that can be called during tool execution that will result in the tool
   * getting interrupted (immediately) and tool request returned to the upstream caller.
   */
  interrupt: (metadata?: Record<string, any>) => never;

  context: ActionContext;
}

/** The implementation function for a standard tool. Receives typed input and {@link ToolFnOptions}. */
export type ToolFn<I extends GenkitSchema, O extends GenkitSchema> = (
  input: InferOutput<I>,
  ctx: ToolFnOptions & ToolRunOptions
) => Promise<InferInput<O>>;

/** The implementation function for a multipart tool that can return structured output, content parts, and metadata. */
export type MultipartToolFn<I extends GenkitSchema, O extends GenkitSchema> = (
  input: InferOutput<I>,
  ctx: ToolFnOptions & ToolRunOptions
) => Promise<MultipartToolResponse<InferInput<O>>>;

export function defineTool<I extends GenkitSchema, O extends GenkitSchema>(
  registry: Registry,
  config: { multipart: true } & ToolConfig<I, O>,
  fn?: MultipartToolFn<I, O>
): ToolAction<I, O>;
export function defineTool<I extends GenkitSchema, O extends GenkitSchema>(
  registry: Registry,
  config: ToolConfig<I, O>,
  fn?: ToolFn<I, O>
): ToolAction<I, O>;

/**
 * Defines a tool.
 *
 * A tool is an action that can be passed to a model to be called automatically if it so chooses.
 */
export function defineTool<I extends GenkitSchema, O extends GenkitSchema>(
  registry: Registry,
  config: { multipart?: true } & ToolConfig<I, O>,
  fn?: ToolFn<I, O> | MultipartToolFn<I, O>
): ToolAction<I, O> {
  const a = buildTool(config, fn);
  delete a.__action.metadata.dynamic;
  registry.registerAction('tool.v2', a);
  return a;
}

function implementTool<I extends GenkitSchema, O extends GenkitSchema>(
  a: ToolAction<I, O>,
  config: ToolConfig<I, O>,
  registry?: Registry
) {
  (a as ToolAction<I, O>).respond = (interrupt, responseData, options) => {
    if (registry) {
      assertUnstable(
        registry,
        'beta',
        "The 'tool.reply' method is part of the 'interrupts' beta feature."
      );
    }
    responseData = parseSchema(responseData, {
      jsonSchema: config.outputJsonSchema,
      schema: config.outputSchema,
    });
    return respondTool(interrupt, responseData, options);
  };

  (a as ToolAction<I, O>).restart = (interrupt, resumedMetadata, options) => {
    if (registry) {
      assertUnstable(
        registry,
        'beta',
        "The 'tool.restart' method is part of the 'interrupts' beta feature."
      );
    }
    const replaceInput = options?.replaceInput;
    if (replaceInput) {
      // Validate only: the raw input goes into the tool request and is parsed
      // when the tool runs (parsing twice would re-apply transforms).
      parseSchema(replaceInput, {
        schema: config.inputSchema,
        jsonSchema: config.inputJsonSchema,
      });
    }
    return restartTool(interrupt, resumedMetadata, { replaceInput });
  };
}

/** InterruptConfig defines the options for configuring an interrupt. */
export type InterruptConfig<
  I extends GenkitSchema = GenkitSchema,
  R extends GenkitSchema = GenkitSchema,
> = ToolConfig<I, R> & {
  /** requestMetadata adds additional `interrupt` metadata to the `toolRequest` generated by the interrupt */
  requestMetadata?:
    | Record<string, any>
    | ((
        input: InferOutput<I>
      ) => Record<string, any> | Promise<Record<string, any>>);
};

/**
 * restartTool constructs a tool request corresponding to the provided interrupt tool request
 * that will then re-trigger the tool after e.g. a user confirms. In contrast to ToolAction.restart,
 * this is a standalone utility that does not require an active ToolAction instance.
 *
 * @param interrupt The interrupt tool request you want to restart.
 * @param resumedMetadata The metadata you want to provide to the tool to aide in reprocessing. Defaults to `true` if none is supplied.
 * @param options Additional options for restarting the tool.
 *
 * @beta
 */
export function restartTool(
  interrupt: ToolRequestPart,
  resumedMetadata?: any,
  options?: {
    /**
     * Replace the existing input arguments to the tool with different ones.
     **/
    replaceInput?: any;
  }
): ToolRequestPart {
  let replaceInput = options?.replaceInput;
  return {
    toolRequest: stripUndefinedProps({
      name: interrupt.toolRequest.name,
      ref: interrupt.toolRequest.ref,
      input: replaceInput ?? interrupt.toolRequest.input,
    }),
    metadata: stripUndefinedProps({
      ...interrupt.metadata,
      resumed: resumedMetadata ?? true,
      // annotate the original input if replacing it
      replacedInput:
        replaceInput !== undefined ? interrupt.toolRequest.input : undefined,
    }),
  };
}

/**
 * respondTool constructs a tool response part corresponding to the provided interrupt tool request
 * that bypasses normal tool execution and sends a manual output result. In contrast to ToolAction.respond,
 * this is a standalone utility that does not require an active ToolAction instance.
 *
 * @param interrupt The interrupt tool request you are responding to.
 * @param responseData The manual output result you want to send back to the model.
 * @param options Additional options for responding to the tool.
 *
 * @beta
 */
export function respondTool(
  interrupt: ToolRequestPart,
  responseData: any,
  options?: ToolRespondOptions
): ToolResponsePart {
  return {
    toolResponse: stripUndefinedProps({
      name: interrupt.toolRequest.name,
      ref: interrupt.toolRequest.ref,
      output: responseData,
      content: options?.content,
    }),
    metadata: stripUndefinedProps({
      interruptResponse: options?.metadata ?? true,
    }),
  };
}

export function isToolRequest(part: Part): part is ToolRequestPart {
  return !!part.toolRequest;
}

export function isToolResponse(part: Part): part is ToolResponsePart {
  return !!part.toolResponse;
}

/**
 * Reports whether a part is a tool response that answered a tool call with an
 * error for the model to handle (`metadata.isError === true`).
 */
export function isToolError(part: Part): part is ToolResponsePart {
  return !!part.toolResponse && part.metadata?.isError === true;
}

export function isDynamicTool(t: unknown): t is ToolAction {
  return isToolAction(t) && t.__action?.metadata?.dynamic === true;
}

/** Whether `t` is a tool action (type `tool.v2`). */
export function isToolAction(t: unknown): t is ToolAction {
  return isAction(t) && t.__action?.metadata?.type === 'tool.v2';
}

export function interrupt<I extends GenkitSchema, O extends GenkitSchema>(
  config: InterruptConfig<I, O>
): ToolAction<I, O> {
  const { requestMetadata, ...toolConfig } = config;

  return tool<I, O>(
    {
      ...toolConfig,
      metadata: {
        ...(toolConfig.metadata || {}),
        tool: { ...toolConfig.metadata?.tool, restartable: false },
      },
    },
    // interrupt() always throws, so this never resolves with a value.
    async (input, { interrupt }): Promise<never> => {
      if (!config.requestMetadata) interrupt();
      else if (typeof config.requestMetadata === 'object')
        interrupt(config.requestMetadata);
      else interrupt(await Promise.resolve(config.requestMetadata(input)));
      throw new Error('unreachable: interrupt() throws');
    }
  );
}

export function defineInterrupt<I extends GenkitSchema, O extends GenkitSchema>(
  registry: Registry,
  config: InterruptConfig<I, O>
): ToolAction<I, O> {
  const i = interrupt(config);
  delete i.__action.metadata.dynamic;
  registry.registerAction('tool.v2', i);
  return i;
}

/**
 * Thrown when tools execution is interrupted. It's meant to be caugh by the framework, not public API.
 */
export class ToolInterruptError extends Error {
  constructor(readonly metadata?: Record<string, any>) {
    super();
    this.name = 'ToolInterruptError';
  }
}

/**
 * Interrupts current tool execution causing tool request to be returned in the generation response.
 * Should only be called within a tool.
 */
function interruptTool(registry?: Registry) {
  return (metadata?: Record<string, any>): never => {
    if (registry) {
      assertUnstable(registry, 'beta', 'Tool interrupts are a beta feature.');
    }
    if (metadata) {
      setCustomMetadataAttributes({
        interrupt: JSON.stringify(metadata),
      });
    }
    throw new ToolInterruptError(metadata);
  };
}

export function tool<I extends GenkitSchema, O extends GenkitSchema>(
  config: { multipart: true } & ToolConfig<I, O>,
  fn?: MultipartToolFn<I, O>
): ToolAction<I, O>;
export function tool<I extends GenkitSchema, O extends GenkitSchema>(
  config: ToolConfig<I, O>,
  fn?: ToolFn<I, O>
): ToolAction<I, O>;

/**
 * Defines a dynamic tool. Dynamic tools are just like regular tools but will not be registered in the
 * Genkit registry and can be defined dynamically at runtime.
 */
export function tool<I extends GenkitSchema, O extends GenkitSchema>(
  config: { multipart?: true } & ToolConfig<I, O>,
  fn?: ToolFn<I, O> | MultipartToolFn<I, O>
): ToolAction<I, O> {
  return buildTool(config, fn);
}

function recordResumedMetadata(runOptions: any) {
  const optionsMetadata = runOptions.metadata;
  if (optionsMetadata?.resumed) {
    setCustomMetadataAttributes({
      resumed: JSON.stringify(optionsMetadata.resumed),
    });
  }
}

/**
 * Builds a (dynamic) tool action. Every tool returns a multipart tool response:
 * `multipart: true` tools return it themselves, the result of any other tool
 * becomes its `output`.
 */
function buildTool<I extends GenkitSchema, O extends GenkitSchema>(
  config: { multipart?: true } & ToolConfig<I, O>,
  fn?: ToolFn<I, O> | MultipartToolFn<I, O>
): ToolAction<I, O> {
  const a = action(
    {
      ...config,
      // The action returns the multipart envelope, validated below. The tool's
      // own output schema describes `output` only, so it isn't the action's.
      outputSchema: undefined,
      outputJsonSchema: undefined,
      actionType: 'tool.v2',
      metadata: {
        ...(config.metadata || {}),
        type: 'tool.v2',
        tool: { ...config.metadata?.tool, multipart: true },
        dynamic: true,
      },
    },
    async (i, runOptions): Promise<MultipartToolResponse> => {
      recordResumedMetadata(runOptions);
      const interrupt = interruptTool(runOptions.registry);
      if (!fn) {
        return interrupt();
      }
      const ctx = {
        ...runOptions,
        context: { ...runOptions.context },
        interrupt,
      };
      const response = await parseSchemaAsync<MultipartToolResponse>(
        config.multipart
          ? // Tolerate a multipart tool that returns nothing.
            ((await (fn as MultipartToolFn<I, O>)(i, ctx)) ?? {})
          : { output: await (fn as ToolFn<I, O>)(i, ctx) },
        { schema: MultipartToolResponseSchema }
      );
      // Parse `output` with the tool's own schema. Multipart tools may return
      // only `content`; a regular tool's result is always parsed (defaults,
      // required checks), even when it's `undefined`.
      if (response.output === undefined && config.multipart) return response;
      return {
        ...response,
        output: await parseSchemaAsync(response.output, {
          schema: config.outputSchema,
          jsonSchema: config.outputJsonSchema,
        }),
      };
    }
  ) as unknown as ToolAction<I, O>;
  // Manifests (Dev UI, reflection) and model-facing tool definitions describe
  // the tool's declared output (what `output` holds), not the envelope, like
  // Genkit Dart. Set after construction so the action layer doesn't validate
  // the envelope against it.
  a.__action.outputJsonSchema =
    toJsonSchema({
      schema: config.outputSchema,
      jsonSchema: config.outputJsonSchema,
    }) ?? undefined;
  implementTool(a, config);
  return a;
}
