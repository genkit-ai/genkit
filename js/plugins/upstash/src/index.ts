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

import { Redis } from '@upstash/redis';
import {
  GenkitError,
  StreamNotFoundError,
  type ActionStreamInput,
  type ActionStreamSubscriber,
  type StreamManager,
} from 'genkit/beta';

// How long a single XREAD waits for new entries before reading again. BLOCK
// works over the Upstash REST API for up to ~30s. A read that is in flight
// when the subscriber unsubscribes finishes (up to BLOCK_MS) and is ignored.
const BLOCK_MS = 10000;

export interface UpstashStreamManagerOptions {
  /** Upstash Redis client. Defaults to `Redis.fromEnv()`. */
  redis?: Redis;
  /** Prefix for stream keys. Defaults to `genkit-streams:`. */
  keyPrefix?: string;
  /** Subscriber timeout in milliseconds without new events. Defaults to 60000. */
  timeout?: number;
}

class UpstashActionStream<S, O> implements ActionStreamInput<S, O> {
  private redis: Redis;
  private key: string;

  constructor(redis: Redis, key: string) {
    this.redis = redis;
    this.key = key;
  }

  private async push(event: any): Promise<void> {
    await this.redis.xadd(this.key, '*', { event: JSON.stringify(event) });
  }

  async write(chunk: S): Promise<void> {
    await this.push({ type: 'chunk', chunk });
  }

  async done(output: O): Promise<void> {
    await this.push({ type: 'done', output });
  }

  async error(err: any): Promise<void> {
    const serializableError = {
      message: err.message,
      stack: err.stack,
      ...err,
    };
    await this.push({ type: 'error', err: serializableError });
  }
}

/**
 * A `StreamManager` that persists stream state in an Upstash Redis stream.
 */
export class UpstashStreamManager implements StreamManager {
  private redis: Redis;
  private keyPrefix: string;
  private timeout: number;

  constructor(opts: UpstashStreamManagerOptions = {}) {
    this.redis = opts.redis ?? Redis.fromEnv();
    this.keyPrefix = opts.keyPrefix ?? 'genkit-streams:';
    this.timeout = opts.timeout ?? 60000;
  }

  async open<S, O>(streamId: string): Promise<ActionStreamInput<S, O>> {
    const key = this.keyPrefix + streamId;
    await this.redis
      .multi()
      .del(key)
      .xadd(key, '*', { event: JSON.stringify({ type: 'open' }) })
      .exec();
    return new UpstashActionStream(this.redis, key);
  }

  async subscribe<S, O>(
    streamId: string,
    callbacks: ActionStreamSubscriber<S, O>
  ): Promise<{
    unsubscribe: () => void;
  }> {
    const key = this.keyPrefix + streamId;
    if (!(await this.redis.exists(key))) {
      throw new StreamNotFoundError(`Stream ${streamId} not found.`);
    }
    let active = true;
    let timeoutId: NodeJS.Timeout;
    const resetTimeout = () => {
      clearTimeout(timeoutId);
      timeoutId = setTimeout(() => {
        callbacks.onError?.(
          new GenkitError({
            status: 'DEADLINE_EXCEEDED',
            message: 'Stream timed out.',
          })
        );
        unsubscribe();
      }, this.timeout);
    };
    const handleEvent = (event: any) => {
      resetTimeout();
      if (event.type === 'chunk') {
        callbacks.onChunk?.(event.chunk);
      } else if (event.type === 'done') {
        clearTimeout(timeoutId);
        callbacks.onDone?.(event.output);
        unsubscribe();
      } else if (event.type === 'error') {
        clearTimeout(timeoutId);
        callbacks.onError?.(event.err);
        unsubscribe();
      }
    };
    const unsubscribe = () => {
      active = false;
      clearTimeout(timeoutId);
    };
    const read = async () => {
      let lastId = '0-0';
      while (active) {
        const result = (await this.redis.xread(key, lastId, {
          blockMS: BLOCK_MS,
        })) as [string, [string, [string, unknown]][]][] | null;
        for (const [id, [, event]] of result?.[0]?.[1] ?? []) {
          if (!active) {
            return;
          }
          lastId = id;
          handleEvent(typeof event === 'string' ? JSON.parse(event) : event);
        }
      }
    };
    read().catch((err) => {
      if (active) {
        unsubscribe();
        callbacks.onError?.(err);
      }
    });
    resetTimeout();
    return { unsubscribe };
  }
}
