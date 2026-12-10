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
  GenkitError,
  getContext,
  run,
  type ActionContext,
  type GenkitSchema,
  type InferOutput,
  type Operation,
} from '../core/index.js';
import { type Registry } from '../core/registry.js';
import { cancelOperation } from './cancel-operation.js';
import { checkOperation } from './check-operation.js';
import { type DocumentData } from './document.js';
import {
  embed,
  embedMany,
  type EmbedderArgument,
  type EmbedderParams,
  type Embedding,
  type EmbeddingBatch,
} from './embedder.js';
import {
  generate,
  generateStream,
  type GenerateOptions,
  type GenerateResponse,
  type GenerateStreamOptions,
  type GenerateStreamResponse,
} from './generate.js';
import { type GenerateResponseData } from './model.js';
import { OperationHandle, isOperationHandle } from './operation-handle.js';
import { type OperationOptions } from './operation.js';
import { Session, getCurrentSession } from './session.js';

/**
 * `GenkitAI` encapsulates Genkit's AI APIs.
 */
export class GenkitAI {
  readonly registry: Registry;

  constructor(registry: Registry) {
    this.registry = registry;
  }

  /**
   * Embeds the given `content` using the specified `embedder`.
   */
  embed<CustomOptions extends GenkitSchema>(
    params: EmbedderParams<CustomOptions>
  ): Promise<Embedding[]> {
    return embed(this.registry, params);
  }

  /**
   * A veneer for interacting with embedder models in bulk.
   */
  embedMany<ConfigSchema extends GenkitSchema = GenkitSchema>(params: {
    embedder: EmbedderArgument<ConfigSchema>;
    content: string[] | DocumentData[];
    metadata?: Record<string, unknown>;
    options?: InferOutput<ConfigSchema>;
  }): Promise<EmbeddingBatch> {
    return embedMany(this.registry, params);
  }

  /**
   * Generate calls a generative model based on the provided prompt and configuration. If
   * `messages` is provided, the generation will include a conversation history in its
   * request. If `tools` are provided, the generate method will automatically resolve
   * tool calls returned from the model unless `returnToolRequests` is set to `true`.
   *
   * See {@link GenerateOptions} for detailed information about available options.
   *
   * ```ts
   * const ai = genkit({
   *   plugins: [googleAI()],
   * })
   *
   * const { text } = await ai.generate({
   *   system: 'talk like a pirate',
   *   prompt: [
   *     { media: { url: 'http://....' } },
   *     { text: 'describe this image' }
   *   ],
   *   messages: conversationHistory,
   *   tools: [ userInfoLookup ],
   *   model: googleAI.model('gemini-flash-latest'),
   * });
   * ```
   */
  generate<
    O extends GenkitSchema = GenkitSchema,
    CustomOptions extends GenkitSchema = GenkitSchema,
  >(
    opts: GenerateOptions<O, CustomOptions>
  ): Promise<GenerateResponse<InferOutput<O>>> {
    // Deliberately a single, options-only signature (also for generateStream):
    // overloads, or a `string | Part[] | GenerateOptions` union, make tsc
    // report "No overload matches this call" or check the object against the
    // wrong union member, instead of pointing at the offending property.
    return generate(this.registry, opts);
  }

  /**
   * Streaming generate calls a generative model based on the provided prompt and configuration. If
   * `messages` is provided, the generation will include a conversation history in its
   * request. If `tools` are provided, the generate method will automatically resolve
   * tool calls returned from the model unless `returnToolRequests` is set to `true`.
   *
   * See {@link GenerateOptions} for detailed information about available options.
   *
   * ```ts
   * const ai = genkit({
   *   plugins: [googleAI()],
   * })
   *
   * const { response, stream } = ai.generateStream({
   *   system: 'talk like a pirate',
   *   prompt: [
   *     { media: { url: 'http://....' } },
   *     { text: 'describe this image' }
   *   ],
   *   messages: conversationHistory,
   *   tools: [ userInfoLookup ],
   *   model: googleAI.model('gemini-flash-latest'),
   * });
   * for await (const chunk of stream) {
   *   console.log(chunk.text);
   * }
   * console.log((await response).text);
   * ```
   */
  generateStream<
    O extends GenkitSchema = GenkitSchema,
    CustomOptions extends GenkitSchema = GenkitSchema,
  >(
    opts: GenerateStreamOptions<O, CustomOptions>
  ): GenerateStreamResponse<InferOutput<O>> {
    return generateStream(this.registry, opts);
  }

  /**
   * Checks the status of a background operation and returns the new
   * snapshot. An {@link OperationHandle} (what `generate({ background: true })`
   * returns) gets a handle back and reuses the context and config of the call
   * that started it; plain {@link Operation} data gets plain data back.
   *
   * ```ts
   * let { operation } = await ai.generate({
   *   model: vertexAI.model('veo-3.1-generate-001'),
   *   prompt: 'A banana riding a bicycle.',
   *   background: true,
   * });
   *
   * while (!operation?.done) {
   *   await new Promise((resolve) => setTimeout(resolve, 5000));
   *   operation = await ai.checkOperation(operation!);
   * }
   * ```
   *
   * `operation.wait()` does the polling for you. Critical configuration (e.g.
   * `baseUrl`) and secrets (e.g. `apiKey`) that can't be inferred from the
   * operation can be supplied at call time. Config overrides go in the
   * top-level `config`, secrets go in `context`:
   *
   * ```ts
   * operation = await ai.checkOperation(operation, {
   *   config: { baseUrl: '...' },
   *   context: { secrets: { apiKey: '...' } },
   * });
   * ```
   */
  checkOperation<Op extends Operation>(
    operation: Op,
    options?: OperationOptions
  ): Promise<Op> {
    if (isOperationHandle(operation)) {
      // Safe: a handle's `check()` returns a handle of the same type.
      return operation.check(options) as Promise<Op & OperationHandle>;
    }
    // Safe: background actions return the operation they were given, updated.
    return checkOperation(this.registry, operation, options) as Promise<Op>;
  }

  /**
   * Cancels a background operation and returns the new snapshot. Like
   * {@link checkOperation}, a handle gets a handle back and plain data gets
   * plain data back.
   *
   * Critical configuration (e.g. `baseUrl`) and secrets (e.g. `apiKey`) that
   * can't be inferred from the operation can be supplied at call time. Config
   * overrides go in the top-level `config`, secrets go in `context`:
   *
   * ```ts
   * operation = await ai.cancelOperation(operation, {
   *   config: { baseUrl: '...' },
   *   context: { secrets: { apiKey: '...' } },
   * });
   * ```
   */
  cancelOperation<Op extends Operation>(
    operation: Op,
    options?: OperationOptions
  ): Promise<Op> {
    if (isOperationHandle(operation)) {
      // Safe: a handle's `cancel()` returns a handle of the same type.
      return operation.cancel(options) as Promise<Op & OperationHandle>;
    }
    // Safe: background actions return the operation they were given, updated.
    return cancelOperation(this.registry, operation, options) as Promise<Op>;
  }

  /**
   * Restores an {@link OperationHandle} from operation data saved with
   * `operation.toJSON()`, e.g. to keep waiting in another request or process.
   * Context and config are not part of the data, so supply them again. The
   * restored handle has no output parser: `text`, `media` and `message` work,
   * but `output` is not parsed with the original request's format.
   *
   * ```ts
   * await db.save(operation.id, operation.toJSON());
   * // ...later, anywhere:
   * const restored = ai.operation(await db.load(id), {
   *   context: { secrets: { apiKey } },
   * });
   * const response = await restored.wait({ timeoutMs: 10 * 60_000 });
   * ```
   */
  operation(
    data: Operation<GenerateResponseData>,
    options?: OperationOptions
  ): OperationHandle {
    // Saved data comes back untyped (a DB row, a request body), so check it.
    if (!data || typeof data !== 'object') {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `ai.operation() expects operation data, got ${data === null ? 'null' : typeof data}.`,
      });
    }
    // Plain data only: a handle's `output` is a GenerateResponse, not data.
    const plain = isOperationHandle(data) ? data.toJSON() : data;
    if (typeof plain.id !== 'string' || !plain.id) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `ai.operation() expects a non-empty string 'id', got ${typeof plain.id}.`,
      });
    }
    if (
      typeof plain.action !== 'string' ||
      !plain.action.startsWith('/background-model/')
    ) {
      throw new GenkitError({
        status: 'INVALID_ARGUMENT',
        message: `ai.operation() restores background model operations, got action '${plain.action}'.`,
      });
    }
    return new OperationHandle(plain, {
      registry: this.registry,
      defaults: options,
    });
  }

  /**
   * A flow step that executes the provided function. Each run step is recorded separately in the trace.
   *
   * ```ts
   * ai.defineFlow('hello', async() => {
   *   await ai.run('step1', async () => {
   *     // ... step 1
   *   });
   *   await ai.run('step2', async () => {
   *     // ... step 2
   *   });
   *   return result;
   * })
   * ```
   */
  run<T>(name: string, func: () => Promise<T>): Promise<T>;

  /**
   * A flow step that executes the provided function. Each run step is recorded separately in the trace.
   *
   * ```ts
   * ai.defineFlow('hello', async(name) => {
   *   const greeting = await ai.run('step1', name, async (input) => {
   *     return `Hello, ${input}!`;
   *   });
   *   const result = await ai.run('step2', greeting, async (input) => {
   *     // ... step 2
   *   });
   *   return result;
   * })
   */
  run<T>(
    name: string,
    input: any,
    func: (input?: any) => Promise<T>
  ): Promise<T>;

  run<T>(
    name: string,
    funcOrInput: () => Promise<T> | any,
    maybeFunc?: (input?: any) => Promise<T>
  ): Promise<T> {
    if (maybeFunc) {
      return run(name, funcOrInput, maybeFunc, this.registry);
    }
    return run(name, funcOrInput, this.registry);
  }

  /**
   * Gets the current session if running within one, otherwise throws a {@link GenkitError}.
   *
   * @beta
   */
  currentSession<S = any>(): Session<S> {
    const currentSession = getCurrentSession(this.registry);
    if (!currentSession) {
      throw new GenkitError({
        status: 'FAILED_PRECONDITION',
        message: 'not running within a session',
      });
    }
    return currentSession as any as Session<S>;
  }

  /**
   * Returns current action (or flow) invocation context. Can be used to access things like auth
   * data set by HTTP server frameworks. If invoked outside of an action (e.g. flow or tool) will
   * return `undefined`.
   */
  currentContext(): ActionContext | undefined {
    return getContext();
  }
}
