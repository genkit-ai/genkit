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

import { Message as DpMessage, PromptFunction } from 'dotprompt';
import { existsSync, readFileSync, readdirSync } from 'fs';
import type Handlebars from 'handlebars';
import { basename, join, resolve } from 'path';
import { lazy } from '../core/async.js';
import {
  GenkitError,
  defineActionAsync,
  getContext,
  isAction,
  stripUndefinedProps,
  type Action,
  type ActionAsyncParams,
  type ActionContext,
  type GenkitSchema,
  type InferInput,
  type InferOutput,
  type JSONSchema7,
} from '../core/index.js';
import { logger } from '../core/logging.js';
import type { Registry } from '../core/registry.js';
import { parseSchemaAsync, toJsonSchema, z } from '../core/schema.js';
import { SPAN_TYPE_ATTR, runInNewSpan } from '../core/tracing.js';
import {
  assertNoDocsOption,
  generate,
  generateStream,
  toGenerateActionOptions,
  toGenerateRequest,
  type GenerateOptions,
  type GenerateResponse,
  type GenerateStreamResponse,
  type OutputOptions,
  type ToolChoice,
} from './generate.js';
import type { GenerateMiddlewareArgument } from './generate/middleware.js';
import { generationErrorOf } from './generate/response.js';
import { Message } from './message.js';
import {
  GenerateActionOptionsSchema,
  type GenerateActionOptions,
  type GenerateRequest,
  type GenerateRequestSchema,
  type GenerateResponseChunkSchema,
  type GenerateResponseSchema,
  type MessageData,
  type ModelAction,
  type ModelArgument,
  type ModelReference,
  type Part,
} from './model.js';
import { getCurrentSession, type Session } from './session.js';
import type { ToolArgument } from './tool.js';

/**
 * Prompt action.
 */
export type PromptAction<I extends GenkitSchema = GenkitSchema> = Action<
  I,
  typeof GenerateRequestSchema,
  z.ZodNever
> & {
  __action: {
    metadata: {
      type: 'prompt';
    };
  };
  __executablePrompt: ExecutablePrompt<InferInput<I>>;
};

/**
 * Prompt action.
 */
export type ExecutablePromptAction<I extends GenkitSchema = GenkitSchema> =
  Action<
    I,
    typeof GenerateResponseSchema,
    typeof GenerateResponseChunkSchema
  > & {
    __action: {
      metadata: {
        type: 'executablePrompt';
      };
    };
    __executablePrompt: ExecutablePrompt<InferInput<I>>;
  };

/**
 * Configuration for a prompt action.
 */
export interface PromptConfig<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
> {
  name: string;
  variant?: string;
  model?: ModelArgument<CustomOptions>;
  config?: InferOutput<CustomOptions>;
  description?: string;
  input?: {
    schema?: I;
    jsonSchema?: JSONSchema7;
    /**
     * Values for input fields the caller leaves out (missing or `undefined`),
     * filled in before the input is validated, so a default can also fill a
     * required field. Set a key to `null` to leave it unset. Templates and
     * resolver functions both see the filled-in input. Set from
     * `input.default` in a `.prompt` file. For a zod schema, prefer
     * `.default()` on the field: it also types the field as always set.
     */
    default?: Partial<InferInput<I>>;
  };
  system?: string | Part | Part[] | PartsResolver<InferOutput<I>>;
  prompt?: string | Part | Part[] | PartsResolver<InferOutput<I>>;
  messages?: string | MessageData[] | MessagesResolver<InferOutput<I>>;
  output?: OutputOptions<O>;
  maxTurns?: number;
  returnToolRequests?: boolean;
  failOnToolError?: boolean;
  metadata?: Record<string, any>;
  tools?: ToolArgument[];
  toolChoice?: ToolChoice;
  /**
   * Generate middleware to apply when the prompt runs: `generateMiddleware`
   * refs (e.g. `retry()`) or names of registered middleware.
   */
  use?: (GenerateMiddlewareArgument | string)[];
  context?: ActionContext;
}

/**
 * Generate options of a prompt.
 */
export type PromptGenerateOptions<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
> = Omit<GenerateOptions<O, CustomOptions>, 'prompt' | 'system'>;

/**
 * Stream options of a prompt. Same as {@link PromptGenerateOptions}, minus
 * `background`: a background call returns an operation, not a stream.
 */
export type PromptStreamOptions<
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
> = Omit<PromptGenerateOptions<O, CustomOptions>, 'background'>;

/**
 * A prompt that can be executed as a function.
 */
export interface ExecutablePrompt<
  I = undefined,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
> {
  /** Prompt reference. */
  ref: { name: string; metadata?: Record<string, any> };

  /**
   * Generates a response by rendering the prompt template with given user input and then calling the model.
   *
   * @param input Prompt inputs.
   * @param opt Options for the prompt template, including user input variables and custom model configuration options.
   * @returns the model response as a promise of `GenerateStreamResponse`.
   */
  (
    input?: I,
    opts?: PromptGenerateOptions<O, CustomOptions>
  ): Promise<GenerateResponse<InferOutput<O>>>;

  /**
   * Generates a response by rendering the prompt template with given user input and then calling the model.
   * @param input Prompt inputs.
   * @param opt Options for the prompt template, including user input variables and custom model configuration options.
   * @returns the model response as a promise of `GenerateStreamResponse`.
   */
  stream(
    input?: I,
    opts?: PromptStreamOptions<O, CustomOptions>
  ): GenerateStreamResponse<InferOutput<O>>;

  /**
   * Renders the prompt template based on user input.
   *
   * @param opt Options for the prompt template, including user input variables and custom model configuration options.
   * @returns a `GenerateOptions` object to be used with `generate()`.
   */
  render(
    input?: I,
    opts?: PromptGenerateOptions<O, CustomOptions>
  ): Promise<GenerateOptions<O, CustomOptions>>;
}

export type PartsResolver<I, S = any> = (
  input: I,
  options: {
    state?: S;
    context: ActionContext;
  }
) => Part[] | Promise<string | Part | Part[]>;

export type MessagesResolver<I, S = any> = (
  input: I,
  options: {
    history?: MessageData[];
    state?: S;
    context: ActionContext;
  }
) => MessageData[] | Promise<MessageData[]>;

interface PromptCache {
  userPrompt?: PromptFunction;
  system?: PromptFunction;
  messages?: PromptFunction;
}

/**
 * Defines a prompt which can be used to generate content or render a request.
 *
 * @returns The new `ExecutablePrompt`.
 */
export function definePrompt<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  options: PromptConfig<I, O, CustomOptions>
): ExecutablePrompt<InferInput<I>, O, CustomOptions> {
  assertNoDocsOption(options, 'definePrompt');
  return definePromptAsync(
    registry,
    `${options.name}${options.variant ? `.${options.variant}` : ''}`,
    Promise.resolve(options),
    options.metadata
  );
}

function definePromptAsync<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  name: string,
  optionsPromise: PromiseLike<PromptConfig<I, O, CustomOptions>>,
  metadata?: Record<string, any>
): ExecutablePrompt<InferInput<I>, O, CustomOptions> {
  const promptCache = {} as PromptCache;

  const renderOptionsFn = async (
    input: InferOutput<I>,
    renderOptions: PromptGenerateOptions<O, CustomOptions> | undefined
  ): Promise<GenerateOptions> => {
    return await runInNewSpan(
      {
        metadata: {
          name: 'render',
          input,
          metadata: {
            promptName: name,
          },
        },
        labels: {
          [SPAN_TYPE_ATTR]: 'promptTemplate',
        },
      },
      async (metadata) => {
        const messages: MessageData[] = [];
        renderOptions = { ...renderOptions }; // make a copy, we will be trimming
        const session = getCurrentSession(registry);
        const resolvedOptions = await optionsPromise;

        // order of these matters:
        await renderSystemPrompt(
          registry,
          session,
          input,
          messages,
          resolvedOptions,
          promptCache,
          renderOptions
        );
        await renderMessages(
          registry,
          session,
          input,
          messages,
          resolvedOptions,
          renderOptions,
          promptCache
        );
        await renderUserPrompt(
          registry,
          session,
          input,
          messages,
          resolvedOptions,
          promptCache,
          renderOptions
        );

        const opts: GenerateOptions = stripUndefinedProps({
          model: resolvedOptions.model,
          maxTurns: resolvedOptions.maxTurns,
          messages,
          tools: resolvedOptions.tools,
          returnToolRequests: resolvedOptions.returnToolRequests,
          failOnToolError: resolvedOptions.failOnToolError,
          toolChoice: resolvedOptions.toolChoice,
          context: resolvedOptions.context,
          output: resolvedOptions.output,
          use: resolvedOptions.use?.map((m) =>
            typeof m === 'string' ? { name: m } : m
          ),
          ...stripUndefinedProps(renderOptions),
          config: {
            ...resolvedOptions?.config,
            ...renderOptions?.config,
          },
          metadata: resolvedOptions.metadata?.metadata
            ? {
                prompt: resolvedOptions.metadata?.metadata,
              }
            : undefined,
        });

        // Fix for issue #3348: Preserve AbortSignal object
        // AbortSignal needs its prototype chain and shouldn't be processed by stripUndefinedProps
        if (renderOptions?.abortSignal) {
          opts.abortSignal = renderOptions.abortSignal;
        }
        // if config is empty and it was not explicitly passed in, we delete it, don't want {}
        if (Object.keys(opts.config).length === 0 && !renderOptions?.config) {
          delete opts.config;
        }
        metadata.output = opts;
        return opts;
      }
    );
  };
  const rendererActionConfig = lazy(() =>
    optionsPromise.then((options: PromptConfig<I, O, CustomOptions>) => {
      const metadata = promptMetadata(options);
      const actionInput = inputSchemaWithDefaults(options.input);
      return {
        name: `${options.name}${options.variant ? `.${options.variant}` : ''}`,
        inputJsonSchema: actionInput.jsonSchema,
        inputSchema: actionInput.schema,
        description: options.description,
        actionType: 'prompt',
        metadata,
        fn: async (
          input: InferOutput<I>
        ): Promise<GenerateRequest<GenkitSchema>> => {
          return toGenerateRequest(
            registry,
            await renderOptionsFn(
              await completeInput(input, options.input),
              undefined
            )
          );
        },
      } as ActionAsyncParams<any, any, any>;
    })
  );
  const rendererAction = defineActionAsync(
    registry,
    'prompt',
    name,
    rendererActionConfig,
    (action) => {
      (action as PromptAction<I>).__executablePrompt =
        executablePrompt as never as ExecutablePrompt<InferInput<I>>;
    }
  ) as Promise<PromptAction<I>>;

  const executablePromptActionConfig = lazy(() =>
    optionsPromise.then((options: PromptConfig<I, O, CustomOptions>) => {
      const metadata = promptMetadata(options);
      const actionInput = inputSchemaWithDefaults(options.input);
      return {
        name: `${options.name}${options.variant ? `.${options.variant}` : ''}`,
        inputJsonSchema: actionInput.jsonSchema,
        inputSchema: actionInput.schema,
        outputSchema: GenerateActionOptionsSchema,
        description: options.description,
        actionType: 'executable-prompt',
        metadata,
        fn: async (input: InferOutput<I>): Promise<GenerateActionOptions> => {
          return await toGenerateActionOptions(
            registry,
            await renderOptionsFn(
              await completeInput(input, options.input),
              undefined
            )
          );
        },
      } as ActionAsyncParams<any, any, any>;
    })
  );

  defineActionAsync(
    registry,
    'executable-prompt',
    name,
    executablePromptActionConfig,
    (action) => {
      (action as ExecutablePromptAction<I>).__executablePrompt =
        executablePrompt as never as ExecutablePrompt<InferInput<I>>;
    }
  ) as Promise<ExecutablePromptAction<I>>;

  // Direct calls fill in input.default first and then parse the input with
  // the prompt's schema, so defaults, transforms and refinements apply, and a
  // default can fill a required field. A missing input with no defaults is
  // passed through as is rather than failing an object schema (e.g.
  // `prompt()` with all-optional fields).
  const parseInput = async (
    input: InferInput<I> | undefined
  ): Promise<InferOutput<I>> => {
    const options = await optionsPromise;
    const defaults = options.input?.default;
    const data =
      input === undefined
        ? isPlainObject(defaults)
          ? { ...defaults }
          : undefined
        : withDefaults(input, defaults);
    return data === undefined
      ? (input as InferOutput<I>)
      : parseSchemaAsync<InferOutput<I>>(data, {
          schema: options.input?.schema,
          jsonSchema: options.input?.jsonSchema,
        });
  };

  const executablePrompt = wrapInExecutablePrompt({
    registry,
    name,
    renderOptionsFn,
    rendererAction,
    parseInput,
    metadata,
  });

  return executablePrompt;
}

/**
 * Strips the variant from a prompt name such as `support/main.casual`. The
 * variant follows the first dot of the last path segment, so a directory such
 * as `v1.0/` stays part of the name.
 */
function withoutVariant(name: string): string {
  const dot = name.indexOf('.', name.lastIndexOf('/') + 1);
  return dot === -1 ? name : name.substring(0, dot);
}

function promptMetadata(options: PromptConfig<any, any, any>) {
  const metadata = {
    ...options.metadata,
    prompt: {
      ...options.metadata?.prompt,
      config: options.config,
      input: {
        schema: options.input ? toJsonSchema(options.input) : undefined,
        ...(options.input?.default ? { default: options.input.default } : {}),
      },
      name: withoutVariant(options.name),
      model: modelName(options.model),
      tools: (options.tools ?? []).map(toolName).filter(Boolean) as string[],
      toolChoice: options.toolChoice,
      use: (options.use ?? []).map(toMiddlewareMetadata).filter(Boolean) as {
        name: string;
        config?: any;
      }[],
    },
    type: 'prompt',
  };

  if (options.variant) {
    metadata.prompt.variant = options.variant;
  }

  return metadata;
}

function wrapInExecutablePrompt<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(wrapOpts: {
  registry: Registry;
  name: string;
  renderOptionsFn: (
    input: InferOutput<I>,
    renderOptions: PromptGenerateOptions<O, CustomOptions> | undefined
  ) => Promise<GenerateOptions>;
  rendererAction: Promise<PromptAction<I>>;
  parseInput: (input: InferInput<I> | undefined) => Promise<InferOutput<I>>;
  metadata?: Record<string, any>;
}) {
  const { parseInput } = wrapOpts;

  const executablePrompt = (async (
    input?: InferInput<I>,
    opts?: PromptGenerateOptions<O, CustomOptions>
  ): Promise<GenerateResponse<InferOutput<O>>> => {
    return await runInNewSpan(
      {
        metadata: {
          name: (await wrapOpts.rendererAction).__action.name,
          input,
        },
        labels: {
          [SPAN_TYPE_ATTR]: 'dotprompt',
        },
      },
      async (metadata, span) => {
        const output = await generate(wrapOpts.registry, {
          ...(await wrapOpts.renderOptionsFn(await parseInput(input), opts)),
        });
        // A failed generation comes back as data; mark the prompt span failed
        // with the error `throwIfError()` would throw.
        const error = generationErrorOf(output);
        if (error) span.recordError(error);
        metadata.output = output;
        return output;
      }
    );
  }) as ExecutablePrompt<InferInput<I>, O, CustomOptions>;

  executablePrompt.ref = { name: wrapOpts.name, metadata: wrapOpts.metadata };

  executablePrompt.render = async (
    input?: InferInput<I>,
    opts?: PromptGenerateOptions<O, CustomOptions>
  ): Promise<GenerateOptions<O, CustomOptions>> => {
    return {
      ...(await wrapOpts.renderOptionsFn(await parseInput(input), opts)),
    } as GenerateOptions<O, CustomOptions>;
  };

  executablePrompt.stream = (
    input?: InferInput<I>,
    opts?: PromptStreamOptions<O, CustomOptions>
  ): GenerateStreamResponse<InferOutput<O>> => {
    return generateStream(
      wrapOpts.registry,
      parseInput(input).then((parsed) => wrapOpts.renderOptionsFn(parsed, opts))
    );
  };

  return executablePrompt;
}

async function renderSystemPrompt<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  session: Session | undefined,
  input: InferOutput<I>,
  messages: MessageData[],
  options: PromptConfig<I, O, CustomOptions>,
  promptCache: PromptCache,
  renderOptions: PromptGenerateOptions<O, CustomOptions> | undefined
) {
  if (typeof options.system === 'function') {
    messages.push({
      role: 'system',
      content: normalizeParts(
        await options.system(input, {
          state: session?.getCustom(),
          context: renderOptions?.context || getContext() || {},
        })
      ),
    });
  } else if (typeof options.system === 'string') {
    const staticText = staticTemplateText(registry, options.system);
    if (staticText !== undefined) {
      messages.push({ role: 'system', content: [{ text: staticText }] });
      return;
    }
    // memoize compiled prompt
    if (!promptCache.system) {
      promptCache.system = await registry.dotprompt.compile(options.system);
    }
    messages.push({
      role: 'system',
      content: await renderDotpromptToParts(
        registry,
        promptCache.system,
        input,
        session,
        options,
        renderOptions
      ),
    });
  } else if (options.system) {
    messages.push({
      role: 'system',
      content: normalizeParts(options.system),
    });
  }
}

async function renderMessages<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  session: Session | undefined,
  input: InferOutput<I>,
  messages: MessageData[],
  options: PromptConfig<I, O, CustomOptions>,
  renderOptions: PromptGenerateOptions<O, CustomOptions>,
  promptCache: PromptCache
) {
  if (options.messages) {
    if (typeof options.messages === 'function') {
      messages.push(
        ...(await options.messages(input, {
          state: session?.getCustom(),
          context: renderOptions?.context || getContext() || {},
          history: renderOptions?.messages,
        }))
      );
    } else if (typeof options.messages === 'string') {
      // memoize compiled prompt
      if (!promptCache.messages) {
        promptCache.messages = await registry.dotprompt.compile(
          options.messages
        );
      }
      const promptFn = promptCache.messages;
      const rendered = await rethrowCodegenError(() =>
        promptFn({
          input,
          context: {
            ...(renderOptions?.context || getContext()),
            state: session?.getCustom(),
          },
          messages: renderOptions?.messages?.map((m) =>
            Message.parseData(m)
          ) as DpMessage[],
        })
      );
      messages.push(...(rendered.messages as MessageData[]));
    } else {
      messages.push(...options.messages);
    }
  } else {
    if (renderOptions.messages) {
      messages.push(...renderOptions.messages);
    }
  }
  if (renderOptions?.messages) {
    // delete messages from opts so that we don't override messages downstream
    delete renderOptions.messages;
  }
}

async function renderUserPrompt<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  session: Session | undefined,
  input: InferOutput<I>,
  messages: MessageData[],
  options: PromptConfig<I, O, CustomOptions>,
  promptCache: PromptCache,
  renderOptions: PromptGenerateOptions<O, CustomOptions> | undefined
) {
  if (typeof options.prompt === 'function') {
    messages.push({
      role: 'user',
      content: normalizeParts(
        await options.prompt(input, {
          state: session?.getCustom(),
          context: renderOptions?.context || getContext() || {},
        })
      ),
    });
  } else if (typeof options.prompt === 'string') {
    const staticText = staticTemplateText(registry, options.prompt);
    if (staticText !== undefined) {
      messages.push({ role: 'user', content: [{ text: staticText }] });
      return;
    }
    // memoize compiled prompt
    if (!promptCache.userPrompt) {
      promptCache.userPrompt = await registry.dotprompt.compile(options.prompt);
    }
    messages.push({
      role: 'user',
      content: await renderDotpromptToParts(
        registry,
        promptCache.userPrompt,
        input,
        session,
        options,
        renderOptions
      ),
    });
  } else if (options.prompt) {
    messages.push({
      role: 'user',
      content: normalizeParts(options.prompt),
    });
  }
}

function modelName(
  modelArg: ModelArgument<any> | undefined
): string | undefined {
  if (modelArg === undefined) {
    return undefined;
  }
  if (typeof modelArg === 'string') {
    return modelArg;
  }
  if ((modelArg as ModelReference<any>).name) {
    return (modelArg as ModelReference<any>).name;
  }
  return (modelArg as ModelAction).__action.name;
}

function toolName(tool: ToolArgument): string | undefined {
  if (typeof tool === 'string') {
    return tool;
  }
  if (isAction(tool)) {
    return tool.__action.name;
  }
  return undefined;
}

function toMiddlewareMetadata(
  middleware: any
): { name: string; config?: any } | undefined {
  if (typeof middleware === 'string') {
    return { name: middleware };
  }
  if (
    typeof middleware === 'object' &&
    middleware !== null &&
    middleware.name
  ) {
    return { name: middleware.name, config: middleware.config };
  }
  return undefined;
}

function normalizeParts(parts: string | Part | Part[]): Part[] {
  if (Array.isArray(parts)) return parts;
  if (typeof parts === 'string') {
    return [
      {
        text: parts,
      },
    ];
  }
  return [parts as Part];
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * The input with `defaults` filled in for the keys that are missing or
 * `undefined` (`null` is a value: it leaves the field unset). Only a plain
 * object input takes defaults, and only plain object defaults are used.
 */
function withDefaults<T>(input: T, defaults: unknown): T {
  if (!isPlainObject(defaults) || !isPlainObject(input)) return input;
  const missing: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(defaults)) {
    if (input[key] === undefined) missing[key] = value;
  }
  return { ...input, ...missing };
}

/** The input settings of a prompt, as far as defaults are concerned. */
interface PromptInputConfig {
  schema?: GenkitSchema;
  jsonSchema?: JSONSchema7;
  default?: unknown;
}

/**
 * The input schema the prompt actions validate with. Core validates an
 * action's input before the prompt sees it, so fields with a default must be
 * allowed to be missing there: a JSON schema drops them from `required`
 * (completeInput then fills them and validates with the prompt's own
 * schema); a zod object schema fills them itself with `.prefault()`, which
 * runs the default through the field's schema. Other schemas are unchanged.
 */
function inputSchemaWithDefaults(config: PromptInputConfig | undefined): {
  schema?: GenkitSchema;
  jsonSchema?: JSONSchema7;
} {
  const defaults = config?.default;
  if (!config || !isPlainObject(defaults)) {
    return { schema: config?.schema, jsonSchema: config?.jsonSchema };
  }
  const { schema, jsonSchema } = config;
  if (jsonSchema) {
    const required = jsonSchema.required?.filter(
      (key) => !Object.hasOwn(defaults, key)
    );
    return {
      schema,
      jsonSchema: { ...jsonSchema, ...(required ? { required } : {}) },
    };
  }
  if (schema instanceof z.ZodObject) {
    const prefaults: Record<string, z.ZodType> = {};
    for (const [key, value] of Object.entries(defaults)) {
      const field: z.ZodType | undefined = schema.shape[key];
      if (field) prefaults[key] = field.prefault(value);
    }
    return { schema: schema.safeExtend(prefaults) };
  }
  return { schema };
}

/**
 * Finishes an input the prompt actions validated with
 * inputSchemaWithDefaults: fills in the defaults and, for a JSON schema,
 * validates the result with the prompt's own schema.
 */
async function completeInput<T>(
  input: T,
  config: PromptInputConfig | undefined
): Promise<T> {
  const defaults = config?.default;
  if (!isPlainObject(defaults)) return input;
  const filled = withDefaults(input, defaults);
  return config?.jsonSchema
    ? parseSchemaAsync<T>(filled, { jsonSchema: config.jsonSchema })
    : filled;
}

/**
 * The text a template renders to when it has no template syntax, or
 * `undefined` when it needs the Dotprompt compiler.
 *
 * Handlebars compiles templates with `new Function`, which runtimes that
 * disallow code generation from strings (e.g. Cloudflare Workers) reject.
 * Plain text renders to itself, so it can skip the compiler and keep working
 * there.
 */
function staticTemplateText(
  registry: Registry,
  source: string
): string | undefined {
  // Blank templates take the compiler path, which rejects them.
  if (source.includes('{{') || source.trim() === '') return undefined;
  // Frontmatter is stripped from the template. Dotprompt's own parser decides
  // what counts (it needs no code generation), so a Markdown `---` rule in
  // plain text is not mistaken for it.
  return registry.dotprompt.parse(source).template === source
    ? source
    : undefined;
}

/**
 * Runs a template render, replacing the runtime's bare `EvalError` with one
 * that says what to do about it. Handlebars compiles on first render, so this
 * is where a runtime that disallows code generation rejects a template.
 */
async function rethrowCodegenError<T>(render: () => Promise<T>): Promise<T> {
  try {
    return await render();
  } catch (e) {
    // Matched by name: the error may come from another realm.
    if ((e as Error | undefined)?.name !== 'EvalError') throw e;
    throw new GenkitError({
      status: 'FAILED_PRECONDITION',
      message:
        'Prompt templates are compiled at runtime, which this runtime ' +
        '(e.g. Cloudflare Workers) does not allow. Use plain text without ' +
        '`{{...}}` expressions, or build the message in a function ' +
        `instead of a template. (${(e as Error).message})`,
      cause: e,
    });
  }
}

async function renderDotpromptToParts<
  I extends GenkitSchema = GenkitSchema,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  promptFn: PromptFunction,
  input: any,
  session: Session | undefined,
  options: PromptConfig<I, O, CustomOptions>,
  renderOptions: PromptGenerateOptions<O, CustomOptions> | undefined
): Promise<Part[]> {
  const renderred = await rethrowCodegenError(() =>
    promptFn({
      input,
      context: {
        ...(renderOptions?.context || getContext()),
        state: session?.getCustom(),
      },
    })
  );
  if (renderred.messages.length !== 1) {
    throw new Error('parts tempate must produce only one message');
  }
  return renderred.messages[0].content;
}

/**
 * Checks whether the provided object is an executable prompt.
 */
export function isExecutablePrompt(obj: any): obj is ExecutablePrompt {
  return (
    !!(obj as ExecutablePrompt)?.render && !!(obj as ExecutablePrompt)?.stream
  );
}

export function loadPromptFolder(
  registry: Registry,
  dir = './prompts',
  ns: string
): void {
  const promptsPath = resolve(dir);
  if (existsSync(promptsPath)) {
    loadPromptFolderRecursively(registry, dir, ns, '');
  }
}

/**
 * Loads the prompts and partials in `subDir` of `dir`, then recurses into its
 * subdirectories.
 *
 * A partial file `_name.prompt` in subdirectory `sub` registers as `sub/name`.
 * It also registers as `name` if no other partial has that name yet. Root-level
 * partials load first, so they keep their name. When two nested partials share
 * a base name, only the first one in walk order gets the short name.
 */
export function loadPromptFolderRecursively(
  registry: Registry,
  dir: string,
  ns: string,
  subDir: string,
  partials = new Set<string>()
): void {
  const promptsPath = resolve(dir);
  const parentPath = join(promptsPath, subDir);
  // Subdirectory paths use "/" on every platform because they become prompt
  // and partial names.
  const prefix = subDir ? `${subDir}/` : '';
  // Sorted so that the walk order, and with it which partial gets a short
  // name, does not depend on the filesystem.
  const dirEnts = readdirSync(parentPath, { withFileTypes: true }).sort(
    (a, b) => (a.name < b.name ? -1 : 1)
  );
  // Files load before subdirectories so that a shallower partial claims its
  // short name first.
  for (const dirEnt of dirEnts) {
    const fileName = dirEnt.name;
    if (!dirEnt.isFile() || !fileName.endsWith('.prompt')) {
      continue;
    }
    if (!fileName.startsWith('_')) {
      // If this prompt is in a subdirectory, we need to include that
      // in the namespace to prevent naming conflicts.
      loadPrompt(registry, promptsPath, fileName, prefix, ns);
      continue;
    }
    const filePath = join(parentPath, fileName);
    const shortName = fileName.substring(1, fileName.length - 7);
    const names = [`${prefix}${shortName}`];
    if (subDir) {
      if (partials.has(shortName)) {
        logger.debug(
          `Dotprompt partial name "${shortName}" is taken, registering "${names[0]}" from "${filePath}" only`
        );
      } else {
        names.push(shortName);
      }
    }
    const source = readFileSync(filePath, { encoding: 'utf8' });
    for (const name of names) {
      definePartial(registry, name, source);
      partials.add(name);
      logger.debug(`Registered Dotprompt partial "${name}" from "${filePath}"`);
    }
  }
  for (const dirEnt of dirEnts) {
    if (dirEnt.isDirectory()) {
      loadPromptFolderRecursively(
        registry,
        dir,
        ns,
        `${prefix}${dirEnt.name}`,
        partials
      );
    }
  }
}

export function definePartial(
  registry: Registry,
  name: string,
  source: string
) {
  registry.dotprompt.definePartial(name, source);
}

export function defineHelper(
  registry: Registry,
  name: string,
  fn: Handlebars.HelperDelegate
) {
  registry.dotprompt.defineHelper(name, fn);
}

function loadPrompt(
  registry: Registry,
  path: string,
  filename: string,
  prefix = '',
  ns = 'dotprompt'
): void {
  // The variant comes from the file name only, so a directory such as "v1.0/"
  // stays part of the name.
  let name = basename(filename, '.prompt');
  let variant: string | null = null;
  if (name.includes('.')) {
    const parts = name.split('.');
    name = parts[0];
    variant = parts[1];
  }
  name = `${prefix}${name}`;
  const source = readFileSync(join(path, prefix, filename), 'utf8');
  const parsedPrompt = registry.dotprompt.parse(source);
  definePromptAsync(
    registry,
    registryDefinitionKey(name, variant ?? undefined, ns),
    // We use a lazy promise here because we only want prompt loaded when it's first used.
    // This is important because otherwise the loading may happen before the user has configured
    // all the schemas, etc., which will result in dotprompt.renderMetadata errors.
    lazy(async () => {
      const promptMetadata =
        await registry.dotprompt.renderMetadata(parsedPrompt);
      if (variant) {
        promptMetadata.variant = variant;
      }

      // dotprompt can set null description on the schema, which can confuse downstream schema consumers
      if (promptMetadata.output?.schema?.description === null) {
        delete promptMetadata.output.schema.description;
      }
      if (promptMetadata.input?.schema?.description === null) {
        delete promptMetadata.input.schema.description;
      }

      const metadata: Record<string, any> = {
        ...promptMetadata.metadata,
        type: 'prompt',
        prompt: {
          ...promptMetadata,
          use: (Array.isArray(promptMetadata.raw?.['use'])
            ? promptMetadata.raw?.['use']
            : []
          )
            .map(toMiddlewareMetadata)
            .filter(Boolean),
          toolChoice: promptMetadata.raw?.['toolChoice'],
          template: parsedPrompt.template,
        },
      };
      if (promptMetadata.raw?.['metadata']) {
        metadata['metadata'] = { ...promptMetadata.raw?.['metadata'] };
      }

      return {
        name: registryDefinitionKey(name, variant ?? undefined, ns),
        model: promptMetadata.model,
        config: promptMetadata.config,
        tools: promptMetadata.tools,
        description: promptMetadata.description,
        output: {
          jsonSchema: promptMetadata.output?.schema,
          format: promptMetadata.output?.format,
        },
        input: {
          jsonSchema: promptMetadata.input?.schema,
          default: promptMetadata.input?.default,
        },
        metadata,
        maxTurns: promptMetadata.raw?.['maxTurns'],
        toolChoice: promptMetadata.raw?.['toolChoice'],
        returnToolRequests: promptMetadata.raw?.['returnToolRequests'],
        failOnToolError: promptMetadata.raw?.['failOnToolError'],
        use: promptMetadata.raw?.['use'],
        messages: parsedPrompt.template,
      };
    })
  );
}

export async function prompt<
  I = undefined,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  name: string,
  options?: { variant?: string; dir?: string | null }
): Promise<ExecutablePrompt<I, O, CustomOptions>> {
  return await lookupPrompt<I, O, CustomOptions>(
    registry,
    name,
    options?.variant
  );
}

function registryLookupKey(name: string, variant?: string, ns?: string) {
  return `/prompt/${registryDefinitionKey(name, variant, ns)}`;
}

async function lookupPrompt<
  I = undefined,
  O extends GenkitSchema = GenkitSchema,
  CustomOptions extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  name: string,
  variant?: string
): Promise<ExecutablePrompt<I, O, CustomOptions>> {
  const registryPrompt = await registry.lookupAction(
    registryLookupKey(name, variant)
  );
  if (registryPrompt) {
    return (registryPrompt as PromptAction)
      .__executablePrompt as never as ExecutablePrompt<I, O, CustomOptions>;
  }
  throw new GenkitError({
    status: 'NOT_FOUND',
    message: `Prompt ${name + (variant ? ` (variant ${variant})` : '')} not found`,
  });
}

function registryDefinitionKey(name: string, variant?: string, ns?: string) {
  // "ns/prompt.variant" where ns and variant are optional
  return `${ns ? `${ns}/` : ''}${name}${variant ? `.${variant}` : ''}`;
}
