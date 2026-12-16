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
import * as assert from 'assert';
import { randomUUID } from 'crypto';
import { after, beforeEach, describe, it } from 'node:test';
import { UpstashStreamManager } from '../src/index.js';

// These tests run against a real Upstash Redis database and are skipped
// unless UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN are set.
describe(
  'UpstashStreamManager',
  { skip: !process.env.UPSTASH_REDIS_REST_URL },
  () => {
    const keyPrefix = `genkit-streams-test-${randomUUID()}:`;
    let redis: Redis;
    let streamManager: UpstashStreamManager;

    beforeEach(() => {
      redis = Redis.fromEnv();
      streamManager = new UpstashStreamManager({ redis, keyPrefix });
    });

    after(async () => {
      await redis.del(
        ...[1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(
          (i) => `${keyPrefix}test-stream-${i}`
        )
      );
    });

    async function readEvents(streamId: string) {
      const entries = await redis.xrange(keyPrefix + streamId, '-', '+');
      return Object.values(entries).map((e) => e.event as any);
    }

    it('should open a stream and write chunks', async () => {
      const streamId = 'test-stream-1';
      const stream = await streamManager.open(streamId);

      await stream.write({ foo: 'bar' });
      await stream.write({ bar: 'baz' });

      assert.deepStrictEqual(await readEvents(streamId), [
        { type: 'open' },
        { type: 'chunk', chunk: { foo: 'bar' } },
        { type: 'chunk', chunk: { bar: 'baz' } },
      ]);
    });

    it('should open a stream and write done', async () => {
      const streamId = 'test-stream-2';
      const stream = await streamManager.open(streamId);

      await stream.done({ result: 'success' });

      assert.deepStrictEqual(await readEvents(streamId), [
        { type: 'open' },
        { type: 'done', output: { result: 'success' } },
      ]);
    });

    it('should open a stream and write error', async () => {
      const streamId = 'test-stream-3';
      const stream = await streamManager.open(streamId);

      await stream.error(new Error('test error'));

      const events = await readEvents(streamId);
      assert.strictEqual(events.length, 2);
      assert.strictEqual(events[1].type, 'error');
      assert.strictEqual(events[1].err.message, 'test error');
    });

    it('should store only the message and status of an error', async () => {
      const streamId = 'test-stream-8';
      const stream = await streamManager.open(streamId);
      const err: any = new Error('test error');
      err.status = 'INTERNAL';
      err.headers = { authorization: 'Bearer secret' };

      await stream.error(err);

      const events = await readEvents(streamId);
      assert.deepStrictEqual(events[1].err, {
        message: 'test error',
        status: 'INTERNAL',
      });
    });

    it('should store a thrown non-object value as the error message', async () => {
      const streamId = 'test-stream-10';
      const stream = await streamManager.open(streamId);

      await stream.error('plain string failure');

      const events = await readEvents(streamId);
      assert.deepStrictEqual(events[1].err, {
        message: 'plain string failure',
      });
    });

    it('should expire a stream and refresh the TTL on each write', async () => {
      const streamId = 'test-stream-9';
      streamManager = new UpstashStreamManager({
        redis,
        keyPrefix,
        ttlSeconds: 120,
      });
      const stream = await streamManager.open(streamId);
      const ttlAfterOpen = await redis.ttl(keyPrefix + streamId);
      assert.ok(ttlAfterOpen > 0 && ttlAfterOpen <= 120);

      await redis.expire(keyPrefix + streamId, 10);
      await stream.write('a');
      const ttlAfterWrite = await redis.ttl(keyPrefix + streamId);
      assert.ok(ttlAfterWrite > 10 && ttlAfterWrite <= 120);
    });

    it('should reject invalid stream ids', async () => {
      for (const streamId of ['a:b', 'a*', 'a,b', '']) {
        await assert.rejects(streamManager.open(streamId), (err: any) => {
          assert.strictEqual(err.status, 'INVALID_ARGUMENT');
          return true;
        });
        await assert.rejects(
          streamManager.subscribe(streamId, {
            onChunk: () => {},
            onDone: () => {},
            onError: () => {},
          }),
          (err: any) => {
            assert.strictEqual(err.status, 'INVALID_ARGUMENT');
            return true;
          }
        );
      }
    });

    it('should subscribe to a stream', async () => {
      const streamId = 'test-stream-4';
      const stream = await streamManager.open<any, any>(streamId);
      const chunks: any[] = [];

      const finalOutput = new Promise((resolve, reject) => {
        streamManager.subscribe(streamId, {
          onChunk: (chunk) => chunks.push(chunk),
          onDone: resolve,
          onError: reject,
        });
      });

      await stream.write({ foo: 'bar' });
      await stream.write({ bar: 'baz' });
      await stream.done({ result: 'success' });

      assert.deepStrictEqual(await finalOutput, { result: 'success' });
      assert.deepStrictEqual(chunks, [{ foo: 'bar' }, { bar: 'baz' }]);
    });

    it('should replay a finished stream to a late subscriber', async () => {
      const streamId = 'test-stream-5';
      const stream = await streamManager.open<any, any>(streamId);
      await stream.write('a');
      await stream.write('1');
      await stream.done('done');

      const chunks: any[] = [];
      const finalOutput = await new Promise((resolve, reject) => {
        streamManager.subscribe(streamId, {
          onChunk: (chunk) => chunks.push(chunk),
          onDone: resolve,
          onError: reject,
        });
      });

      assert.deepStrictEqual(chunks, ['a', '1']);
      assert.strictEqual(finalOutput, 'done');
    });

    it('should deliver a stream error to the subscriber', async () => {
      const streamId = 'test-stream-7';
      const stream = await streamManager.open(streamId);

      const err: any = new Promise((resolve) => {
        streamManager.subscribe(streamId, {
          onChunk: () => {},
          onDone: () => assert.fail('should not have received done'),
          onError: resolve,
        });
      });
      await stream.error(new Error('test error'));

      assert.strictEqual((await err).message, 'test error');
    });

    it('should throw an error when subscribing to a non-existent stream', async () => {
      await assert.rejects(
        streamManager.subscribe('non-existent-stream', {
          onChunk: () => {},
          onDone: () => {},
          onError: () => {},
        }),
        (err: any) => {
          assert.strictEqual(err.name, 'StreamNotFoundError');
          return true;
        }
      );
    });

    it('should time out when no chunks are received', async () => {
      const streamId = 'test-stream-6';
      streamManager = new UpstashStreamManager({
        redis,
        keyPrefix,
        timeout: 100,
      });
      await streamManager.open(streamId);

      const err: any = await new Promise((resolve) => {
        streamManager.subscribe(streamId, {
          onChunk: () => assert.fail('should not have received a chunk'),
          onDone: () => assert.fail('should not have received done'),
          onError: resolve,
        });
      });

      assert.strictEqual(err.status, 'DEADLINE_EXCEEDED');
    });
  }
);
