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

import { performance } from 'node:perf_hooks';
import {
  ActionFnArg,
  BackgroundAction,
  BackgroundActionFnArg,
  GenkitError,
  Operation,
  OperationSchema,
  action,
  backgroundAction,
  defineAction,
  isBackgroundAction,
  registerBackgroundAction,
  z,
  type Action,
  type ActionMetadata,
  type ActionParams,
  type GenkitSchema,
  type InferOutput,
} from '../core/index.js';
import { logger } from '../core/logging.js';
import type { Registry } from '../core/registry.js';
import { toJsonSchema } from '../core/schema.js';
import {
  CandidateData,
  GenerateRequest,
  GenerateRequestSchema,
  GenerateResponseChunkData,
  GenerateResponseChunkSchema,
  GenerateResponseData,
  GenerateResponseSchema,
  GenerationUsage,
  MessageData,
  ModelInfo,
  Part,
} from './model-types.js';
import {
  CustomPartSchema,
  DataPartSchema,
  MediaPartSchema,
  MultipartToolResponseSchema,
  ReasoningPartSchema,
  ResourcePartSchema,
  TextPartSchema,
  ToolRequestPartSchema,
  ToolResponsePartSchema,
  type CustomPart,
  type DataPart,
  type Media,
  type MediaPart,
  type MultipartToolResponse,
  type ReasoningPart,
  type ResourcePart,
  type TextPart,
  type ToolRequestPart,
  type ToolResponsePart,
} from './parts.js';
export { defineGenerateAction } from './generate/action.js';
export * from './model-types.js';
export {
  CustomPartSchema,
  DataPartSchema,
  MediaPartSchema,
  MultipartToolResponseSchema,
  ReasoningPartSchema,
  ResourcePartSchema,
  TextPartSchema,
  ToolRequestPartSchema,
  ToolResponsePartSchema,
  type CustomPart,
  type DataPart,
  type Media,
  type MediaPart,
  type MultipartToolResponse,
  type ReasoningPart,
  type ResourcePart,
  type TextPart,
  type ToolRequestPart,
  type ToolResponsePart,
};

/** An action that represents a generative AI model, accepting a {@link GenerateRequest} and returning a {@link GenerateResponseData}. */
export type ModelAction<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
> = Action<
  typeof GenerateRequestSchema,
  typeof GenerateResponseSchema,
  typeof GenerateResponseChunkSchema
> & {
  __configSchema: CustomOptionsSchema;
};

/** An action that represents a generative AI model that runs in the background (asynchronously). */
export type BackgroundModelAction<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
> = BackgroundAction<
  typeof GenerateRequestSchema,
  typeof GenerateResponseSchema
> & {
  __configSchema: CustomOptionsSchema;
};

/**
 * The function that implements a model. Receives the request and the action
 * runtime options (`sendChunk`, `streamingRequested`, `abortSignal`, `context`, etc.).
 */
export type ModelFn<CustomOptionsSchema extends GenkitSchema = GenkitSchema> = (
  request: GenerateRequest<CustomOptionsSchema>,
  options: ActionFnArg<GenerateResponseChunkData>
) => Promise<GenerateResponseData>;

/** Options for defining a new model via {@link defineModel} or {@link model}. */
export type DefineModelOptions<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
> = {
  name: string;
  /** Known version names for this model, e.g. `gemini-flash-latest`. */
  versions?: string[];
  /** Capabilities this model supports. */
  supports?: ModelInfo['supports'];
  /** Custom options schema for this model. */
  configSchema?: CustomOptionsSchema;
  /** Descriptive name for this model e.g. 'Google AI - Gemini Pro'. */
  label?: string;
  /** At which stage of development this model is (e.g. `'featured'`, `'stable'`, `'deprecated'`). */
  stage?: ModelInfo['stage'];
};

/**
 * Creates a {@link ModelAction} without registering it. Useful for plugin authors
 * who need to return a model action from a resolver.
 */
export function model<CustomOptionsSchema extends GenkitSchema = GenkitSchema>(
  options: DefineModelOptions<CustomOptionsSchema>,
  runner: ModelFn<CustomOptionsSchema>
): ModelAction<CustomOptionsSchema> {
  const act = action(modelActionOptions(options), withLatency(runner));
  return withConfigSchema<CustomOptionsSchema>(act, options.configSchema);
}

/** Wraps a model runner to stamp `latencyMs` onto the response. */
function withLatency<CustomOptionsSchema extends GenkitSchema>(
  runner: ModelFn<CustomOptionsSchema>
): ModelFn<CustomOptionsSchema> {
  return async (request, options) => {
    const startTimeMs = performance.now();
    const response = await runner(request, options);
    return { ...response, latencyMs: performance.now() - startTimeMs };
  };
}

/** Attaches the config schema, turning a plain action into a {@link ModelAction}. */
function withConfigSchema<CustomOptionsSchema extends GenkitSchema>(
  act: Action<
    typeof GenerateRequestSchema,
    typeof GenerateResponseSchema,
    typeof GenerateResponseChunkSchema
  >,
  configSchema: CustomOptionsSchema | undefined
): ModelAction<CustomOptionsSchema> {
  Object.assign(act, { __configSchema: configSchema || z.unknown() });
  return act as ModelAction<CustomOptionsSchema>;
}

function modelActionOptions<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
>(
  options: DefineModelOptions<CustomOptionsSchema>
): ActionParams<
  typeof GenerateRequestSchema,
  typeof GenerateResponseSchema,
  typeof GenerateResponseChunkSchema
> {
  const label = options.label || options.name;
  return {
    actionType: 'model',
    name: options.name,
    description: label,
    inputSchema: GenerateRequestSchema,
    outputSchema: GenerateResponseSchema,
    metadata: {
      model: {
        label,
        customOptions: options.configSchema
          ? toJsonSchema(
              { schema: options.configSchema },
              `configSchema of model "${options.name}"`
            )
          : undefined,
        versions: options.versions,
        supports: options.supports,
        stage: options.stage,
      },
    },
  };
}

/**
 * Defines a new model and adds it to the registry.
 */
export function defineModel<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  options: DefineModelOptions<CustomOptionsSchema>,
  runner: ModelFn<CustomOptionsSchema>
): ModelAction<CustomOptionsSchema> {
  // Goes through defineAction (rather than model() + register) for its
  // runtime-context guard and lazy plugin initialization.
  const act = defineAction(
    registry,
    modelActionOptions(options),
    withLatency(runner)
  );
  return withConfigSchema<CustomOptionsSchema>(act, options.configSchema);
}

/** Options for defining a background model that processes requests asynchronously. */
export type DefineBackgroundModelOptions<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
> = DefineModelOptions<CustomOptionsSchema> & {
  start: (
    request: GenerateRequest<CustomOptionsSchema>,
    options?: BackgroundActionFnArg<unknown>
  ) => Promise<Operation<GenerateResponseData>>;
  check: (
    operation: Operation<GenerateResponseData>,
    options?: BackgroundActionFnArg<unknown>
  ) => Promise<Operation<GenerateResponseData>>;
  cancel?: (
    operation: Operation<GenerateResponseData>,
    options?: BackgroundActionFnArg<unknown>
  ) => Promise<Operation<GenerateResponseData>>;
};

/**
 * Defines a new model that runs in the background.
 */
export function defineBackgroundModel<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
>(
  registry: Registry,
  options: DefineBackgroundModelOptions<CustomOptionsSchema>
): BackgroundModelAction<CustomOptionsSchema> {
  const act = backgroundModel(options);
  registerBackgroundAction(registry, act);
  return act;
}
/**
 * Defines a new model that runs in the background.
 */
export function backgroundModel<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
>(
  options: DefineBackgroundModelOptions<CustomOptionsSchema>
): BackgroundModelAction<CustomOptionsSchema> {
  const label = options.label || options.name;
  const act = backgroundAction({
    actionType: 'background-model',
    name: options.name,
    description: label,
    inputSchema: GenerateRequestSchema,
    outputSchema: GenerateResponseSchema,
    metadata: {
      model: {
        label,
        customOptions: options.configSchema
          ? toJsonSchema(
              { schema: options.configSchema },
              `configSchema of model "${options.name}"`
            )
          : undefined,
        versions: options.versions,
        supports: options.supports,
        stage: options.stage,
      },
    },
    async start(request, opts) {
      const startTimeMs = performance.now();
      const response = await options.start(request, opts);
      Object.assign(response, {
        latencyMs: performance.now() - startTimeMs,
      });
      return response;
    },
    async check(op, opts) {
      return options.check(op, opts);
    },
    cancel: options.cancel
      ? async (op, opts) => {
          if (!options.cancel) {
            throw new GenkitError({
              status: 'UNIMPLEMENTED',
              message: 'cancel not implemented',
            });
          }
          return options.cancel(op, opts);
        }
      : undefined,
  }) as BackgroundModelAction<CustomOptionsSchema>;
  Object.assign(act, {
    __configSchema: options.configSchema || z.unknown(),
  });
  return act;
}

/** Zod schema for a {@link ModelReference}. */
export const ModelReferenceSchema = z.object({
  name: z.string(),
  config: z.any().optional(),
});

/**
 * A reference to a model that includes optional configuration and version info.
 * Can be passed anywhere a {@link ModelArgument} is accepted.
 */
export interface ModelReference<
  CustomOptions extends GenkitSchema,
> extends z.infer<typeof ModelReferenceSchema> {
  name: string;
  configSchema?: CustomOptions;
  info?: ModelInfo;
  version?: string;
  config?: InferOutput<CustomOptions>;

  withConfig(cfg: InferOutput<CustomOptions>): ModelReference<CustomOptions>;
  withVersion(version: string): ModelReference<CustomOptions>;
}

/**
 * Packages model information into ActionMetadata object.
 */
export function modelActionMetadata({
  name,
  info,
  configSchema,
  background,
}: {
  name: string;
  info?: ModelInfo;
  configSchema?: GenkitSchema;
  background?: boolean;
}): ActionMetadata {
  return {
    actionType: background ? 'background-model' : 'model',
    name: name,
    inputJsonSchema: toJsonSchema({ schema: GenerateRequestSchema }),
    outputJsonSchema: background
      ? toJsonSchema({ schema: OperationSchema })
      : toJsonSchema({ schema: GenerateResponseSchema }),
    metadata: {
      model: {
        ...info,
        customOptions: configSchema
          ? toJsonSchema(
              { schema: configSchema },
              `configSchema of model "${name}"`
            )
          : undefined,
      },
    },
  } as ActionMetadata;
}

/** Cretes a model reference. */
export function modelRef<
  CustomOptionsSchema extends GenkitSchema = GenkitSchema,
>(
  options: Omit<
    ModelReference<CustomOptionsSchema>,
    'withConfig' | 'withVersion'
  > & {
    namespace?: string;
  }
): ModelReference<CustomOptionsSchema> {
  let name = options.name;
  if (options.namespace && !name.startsWith(options.namespace + '/')) {
    name = `${options.namespace}/${name}`;
  }
  const ref: Partial<ModelReference<CustomOptionsSchema>> = {
    ...options,
    name,
  };
  ref.withConfig = (
    cfg: InferOutput<CustomOptionsSchema>
  ): ModelReference<CustomOptionsSchema> => {
    return modelRef({
      ...options,
      name,
      config: cfg,
    });
  };
  ref.withVersion = (version: string): ModelReference<CustomOptionsSchema> => {
    return modelRef({
      ...options,
      name,
      version,
    });
  };
  return ref as ModelReference<CustomOptionsSchema>;
}

/** Container for counting usage stats for a single input/output {Part} */
type PartCounts = {
  characters: number;
  images: number;
  videos: number;
  audio: number;
};

/**
 * Calculates basic usage statistics from the given model inputs and outputs.
 */
export function getBasicUsageStats(
  input: MessageData[],
  response: MessageData | CandidateData[]
): GenerationUsage {
  const inputCounts = getPartCounts(input.flatMap((md) => md.content));
  const outputCounts = getPartCounts(
    Array.isArray(response)
      ? response.flatMap((c) => c.message.content)
      : response.content
  );
  return {
    inputCharacters: inputCounts.characters,
    inputImages: inputCounts.images,
    inputVideos: inputCounts.videos,
    inputAudioFiles: inputCounts.audio,
    outputCharacters: outputCounts.characters,
    outputImages: outputCounts.images,
    outputVideos: outputCounts.videos,
    outputAudioFiles: outputCounts.audio,
  };
}

function getPartCounts(parts: Part[]): PartCounts {
  return parts.reduce(
    (counts, part) => {
      const isImage =
        part.media?.contentType?.startsWith('image') ||
        part.media?.url?.startsWith('data:image');
      const isVideo =
        part.media?.contentType?.startsWith('video') ||
        part.media?.url?.startsWith('data:video');
      const isAudio =
        part.media?.contentType?.startsWith('audio') ||
        part.media?.url?.startsWith('data:audio');
      return {
        characters: counts.characters + (part.text?.length || 0),
        images: counts.images + (isImage ? 1 : 0),
        videos: counts.videos + (isVideo ? 1 : 0),
        audio: counts.audio + (isAudio ? 1 : 0),
      };
    },
    { characters: 0, images: 0, videos: 0, audio: 0 }
  );
}

/**
 * Union type for all the ways a model can be specified: by name string,
 * {@link ModelAction}, {@link BackgroundModelAction}, or {@link ModelReference}.
 */
export type ModelArgument<CustomOptions extends GenkitSchema = GenkitSchema> =
  | ModelAction<CustomOptions>
  | BackgroundModelAction<CustomOptions>
  | ModelReference<CustomOptions>
  | string;

/**
 * The action a background model registers under `/background-model/`: it
 * takes a {@link GenerateRequest} and starts an operation.
 */
export type BackgroundModelStartAction = BackgroundModelAction['startAction'];

/** The result of resolving a {@link ModelArgument} to a concrete action, config, and version. */
export interface ResolvedModel<
  CustomOptions extends GenkitSchema = GenkitSchema,
> {
  /**
   * A {@link ModelAction} for a regular call, or the start action of a
   * background model when resolved with `background: true`.
   */
  modelAction: ModelAction | BackgroundModelStartAction;
  config?: InferOutput<CustomOptions>;
  version?: string;
}

/** Options for {@link resolveModel}. */
export interface ResolveModelOptions {
  /**
   * Resolve a background model (`/background-model/...`) instead of a regular
   * one (`/model/...`). Exactly one of the two is looked up, never both: the
   * same name can be registered as either, and the caller picks.
   */
  background?: boolean;
  warnDeprecated?: boolean;
}

/**
 * Model actions already reported as deprecated. A model is resolved on every
 * generate call and every turn, and one warning per action is enough. Keyed
 * by action rather than name, so a model registered again (another Genkit
 * instance, a test) is reported again.
 */
const warnedDeprecated = new WeakSet<object>();

export async function resolveModel<C extends GenkitSchema = GenkitSchema>(
  registry: Registry,
  model: ModelArgument<C> | undefined,
  options?: ResolveModelOptions
): Promise<ResolvedModel<C>> {
  const background = options?.background ?? false;
  let out: ResolvedModel<C> | undefined;
  let modelId: string;

  if (!model) {
    model = await registry.lookupValue('defaultModel', 'defaultModel');
  }
  if (!model) {
    throw new GenkitError({
      status: 'INVALID_ARGUMENT',
      message: 'Must supply a `model` to `generate()` calls.',
    });
  }
  if (typeof model === 'string') {
    modelId = model;
    out = await lookupModel(registry, model, background);
  } else if (isBackgroundModelAction(model)) {
    modelId = model.__action.name;
    assertModelKind(modelId, 'background-model', background);
    out = { modelAction: model.startAction };
  } else if (model.hasOwnProperty('__action')) {
    const action = model as ModelAction;
    modelId = action.__action.name;
    // A registered background model looked up by key is its start action,
    // with actionType `background-model`.
    assertModelKind(modelId, action.__action.actionType, background);
    out = { modelAction: action };
  } else {
    const ref = model as ModelReference<any>;
    modelId = ref.name;
    const found = await lookupModel(registry, ref.name, background);
    out = found && {
      ...found,
      config: {
        ...ref.config,
      },
      version: ref.version,
    };
  }

  if (!out?.modelAction) {
    throw new GenkitError({
      status: 'NOT_FOUND',
      message: background
        ? `Background model '${modelId}' not found. If it is a regular model, drop \`background: true\`.`
        : `Model '${modelId}' not found. If it is a background model, pass \`background: true\`.`,
    });
  }

  if (
    options?.warnDeprecated &&
    out.modelAction.__action.metadata?.model?.stage === 'deprecated' &&
    !warnedDeprecated.has(out.modelAction)
  ) {
    warnedDeprecated.add(out.modelAction);
    logger.warn(
      `Model '${out.modelAction.__action.name}' is deprecated and may be removed in a future release.`
    );
  }

  return out;
}

/**
 * Typed wrapper over {@link isBackgroundAction}: the core guard narrows to an
 * untyped `BackgroundAction`, which would intersect with every member of the
 * {@link ModelArgument} union.
 */
function isBackgroundModelAction<C extends GenkitSchema>(
  model: ModelArgument<C>
): model is BackgroundModelAction<C> {
  return isBackgroundAction(model);
}

/** Throws when a model action of `actionType` is used in the other mode. */
function assertModelKind(
  name: string,
  actionType: string | undefined,
  background: boolean
) {
  const isBackground = actionType === 'background-model';
  if (isBackground === background) return;
  throw new GenkitError({
    status: 'INVALID_ARGUMENT',
    message: isBackground
      ? `Model '${name}' is a background model. Pass \`background: true\` to call it.`
      : `Model '${name}' is not a background model. Drop \`background: true\` to call it.`,
  });
}

async function lookupModel<C extends GenkitSchema>(
  registry: Registry,
  name: string,
  background: boolean
): Promise<ResolvedModel<C> | undefined> {
  // `lookupAction` is typed as always returning an action, but resolves to
  // undefined when nothing is registered under the key.
  const lookup: Promise<ResolvedModel['modelAction'] | undefined> = background
    ? registry.lookupAction<
        typeof GenerateRequestSchema,
        typeof OperationSchema,
        BackgroundModelStartAction
      >(`/background-model/${name}`)
    : registry.lookupAction<
        typeof GenerateRequestSchema,
        typeof GenerateResponseSchema,
        ModelAction
      >(`/model/${name}`);
  const modelAction = await lookup;
  return modelAction ? { modelAction } : undefined;
}
