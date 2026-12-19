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

import {
  GENKIT_UI_METADATA,
  GENKIT_UI_WIDGETS,
  GenkitError,
  ModelReferenceSchema,
  StatusNameSchema,
  annotateSchema,
  generateMiddleware,
  z,
  type GenerateMiddleware,
  type StatusName,
} from 'genkit';
import { logger } from 'genkit/logging';
import { ModelAction } from 'genkit/model';
import { Registry } from 'genkit/registry';

const DEFAULT_FALLBACK_STATUSES: StatusName[] = [
  'UNAVAILABLE',
  'DEADLINE_EXCEEDED',
  'RESOURCE_EXHAUSTED',
  'ABORTED',
  'INTERNAL',
  'NOT_FOUND',
  'UNIMPLEMENTED',
];

export const FallbackOptionsSchema = z.looseObject({
  /**
   * An array of models to try in order. The schema describes the serializable
   * form, a model reference. In code a model action (e.g. the result of
   * `ai.defineModel`) works too.
   */
  models: annotateSchema(
    z
      .array(ModelReferenceSchema)
      .describe('An array of models to try in order.'),
    { [GENKIT_UI_METADATA.WIDGET]: GENKIT_UI_WIDGETS.MODEL_LIST }
  ),
  /**
   * An array of `StatusName` values that should trigger a fallback.
   * @default ['UNAVAILABLE', 'DEADLINE_EXCEEDED', 'RESOURCE_EXHAUSTED', 'ABORTED', 'INTERNAL', 'NOT_FOUND', 'UNIMPLEMENTED']
   */
  statuses: z
    .array(StatusNameSchema)
    .optional()
    .describe('An array of StatusName values that should trigger a fallback.'),
  /**
   * If true, the fallback model will not inherit the original request's configuration.
   * @default false
   */
  isolateConfig: z
    .boolean()
    .optional()
    .describe(
      "If true, the fallback model will not inherit the original request's configuration."
    ),
});

export type FallbackOptions = z.infer<typeof FallbackOptionsSchema>;

/**
 * Creates a middleware that falls back to a different model on specific error statuses.
 *
 * ```ts
 * const { text } = await ai.generate({
 *   model: googleGenAI.model('gemini-pro-latest'),
 *   prompt: 'You are a helpful AI assistant named Walt, say hello',
 *   use: [
 *     fallback({
 *       models: [googleGenAI.model('gemini-flash-latest')],
 *       statuses: ['RESOURCE_EXHAUSTED'],
 *     }),
 *   ],
 * });
 * ```
 */
export const fallback: GenerateMiddleware<typeof FallbackOptionsSchema> =
  generateMiddleware(
    {
      name: 'fallback',
      description: 'Fallback to a different model on specific error statuses.',
      configSchema: FallbackOptionsSchema,
    },
    (options) => {
      const {
        models = [],
        statuses = DEFAULT_FALLBACK_STATUSES,
        isolateConfig = false,
      } = options.config || {};

      return {
        model: async (req, ctx, next) => {
          try {
            return await next(req, ctx);
          } catch (e: any) {
            const isHandled =
              e instanceof GenkitError &&
              statuses.includes(e.status as StatusName);
            if (isHandled) {
              let lastError: any = e;
              const candidates: FallbackModel[] = models;
              for (const model of candidates) {
                const modelName = fallbackModelName(model);
                logger.warn(
                  `Falling back to model ${modelName} due to error: ${lastError.status} ${lastError.message}`,
                  {
                    'genkit.middleware.name': 'fallback',
                    'genkit.middleware.fallback.target_model': modelName,
                  },
                  lastError
                );
                try {
                  const normalizedModel = await resolveModel(
                    options.ai.registry,
                    model
                  );
                  return await normalizedModel.model(
                    {
                      ...req,
                      config: isolateConfig
                        ? normalizedModel.config
                        : (normalizedModel.config ?? req.config),
                    },
                    ctx
                  );
                } catch (e2: any) {
                  lastError = e2;
                  if (
                    e2 instanceof GenkitError &&
                    statuses.includes(e2.status as StatusName)
                  ) {
                    continue;
                  }
                  logger.warn(
                    `Aborting fallback sequence for unrecoverable error: ${e2.message || String(e2)}`,
                    {
                      'genkit.middleware.name': 'fallback',
                      'genkit.middleware.fallback.target_model': modelName,
                    },
                    e2
                  );
                  throw e2;
                }
              }
              logger.warn(
                `Fallback options exhausted. Last error: ${lastError.message || String(lastError)}`,
                {
                  'genkit.middleware.name': 'fallback',
                },
                lastError
              );
              throw lastError;
            } else {
              logger.warn(
                `Skipping fallback for unhandled error: ${e.message || String(e)}`,
                {
                  'genkit.middleware.name': 'fallback',
                },
                e
              );
              throw e;
            }
          }
        },
      };
    }
  );

/**
 * What `models` may hold at runtime. Only the reference is in the config
 * schema, but a model action satisfies its `{ name: string }` shape (every
 * function has a `name`), and untyped callers pass plain names.
 */
type FallbackModel =
  z.infer<typeof ModelReferenceSchema> | ModelAction | string;

function isModelAction(model: FallbackModel): model is ModelAction {
  // Not just any function: a model factory passed uninvoked, or a tool or flow
  // action, also fits the config type. Those fall through to a lookup by name
  // and are reported as not found.
  return (
    typeof model === 'function' &&
    '__action' in model &&
    model.__action?.actionType === 'model'
  );
}

/** The registry name of a fallback model, for logs and lookups. */
function fallbackModelName(model: FallbackModel): string {
  if (typeof model === 'string') return model;
  // Not `model.name`: on an action that is the function's own name.
  return isModelAction(model) ? model.__action.name : model.name;
}

async function resolveModel(
  registry: Registry,
  model: FallbackModel
): Promise<{ model: ModelAction; config?: unknown }> {
  if (isModelAction(model)) {
    return { model };
  }
  const name = fallbackModelName(model);
  const action: ModelAction | undefined = await registry.lookupAction(
    `/model/${name}`
  );
  if (!action) {
    throw new GenkitError({
      status: 'NOT_FOUND',
      message: `Fallback model '${name}' not found.`,
    });
  }
  return {
    model: action,
    config: typeof model === 'string' ? undefined : model.config,
  };
}
