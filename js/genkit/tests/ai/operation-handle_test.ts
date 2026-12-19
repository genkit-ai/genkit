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

import * as assert from 'assert';
import { afterEach, beforeEach, describe, it, mock } from 'node:test';
import {
  GenerationBlockedError,
  GenerationResponseError,
} from '../../src/ai/generate.js';
import type { GenerateResponseData } from '../../src/ai/model-types.js';
import { modelRef } from '../../src/ai/model.js';
import {
  OperationHandle,
  isOperationHandle,
  type WaitOptions,
} from '../../src/ai/operation-handle.js';
import {
  GenkitError,
  runWithContext,
  z,
  type ActionContext,
  type Operation,
} from '../../src/core/index.js';
import { genkit, type Genkit } from '../../src/index.js';

type ModelOp = Operation<GenerateResponseData>;

/**
 * A background model whose `check` replays `checks` in order. An `Error`
 * entry makes that check throw it.
 */
function defineScriptedModel(
  ai: Genkit,
  checks: (Omit<ModelOp, 'id'> | Error)[],
  opts: { cancel?: Omit<ModelOp, 'id'> } = {}
) {
  const calls = {
    checks: 0,
    checkContexts: [] as (ActionContext | undefined)[],
  };
  ai.defineBackgroundModel({
    name: 'bkg',
    async start() {
      return { id: 'op-1' };
    },
    async check(op, options) {
      calls.checkContexts.push(options?.context);
      const next = checks[Math.min(calls.checks++, checks.length - 1)];
      if (next instanceof Error) throw next;
      return { ...next, id: op.id };
    },
    async cancel(op) {
      return { ...opts.cancel, id: op.id };
    },
  });
  return calls;
}

/** Drops the start call's `latencyMs`, which varies per run. */
function withoutLatency(data: object): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(data).filter(([key]) => key !== 'latencyMs')
  );
}

function textOutput(text: string): GenerateResponseData {
  return {
    finishReason: 'stop',
    message: { role: 'model', content: [{ text }] },
  };
}

describe('OperationHandle', () => {
  let ai: Genkit;

  beforeEach(() => {
    ai = genkit({});
  });

  async function start(extra: { context?: ActionContext } = {}) {
    const { operation } = await ai.generate({
      model: 'bkg',
      prompt: 'hi',
      background: true,
      ...extra,
    });
    assert.ok(operation);
    return operation;
  }

  it('is returned by a background generate', async () => {
    defineScriptedModel(ai, [{ done: false }]);
    const operation = await start();
    assert.ok(isOperationHandle(operation));
    assert.strictEqual(operation.id, 'op-1');
    assert.strictEqual(operation.action, '/background-model/bkg');
    assert.strictEqual(operation.done, false);
  });

  it('check() returns a new snapshot and leaves the old one as is', async () => {
    defineScriptedModel(ai, [{ done: true, output: textOutput('done') }]);
    const first = await start();
    const second = await first.check();

    assert.notStrictEqual(first, second);
    assert.strictEqual(first.done, false);
    assert.strictEqual(first.output, undefined);
    assert.strictEqual(second.done, true);
    assert.strictEqual(second.output?.text, 'done');
    // A done snapshot's output points back at the snapshot.
    assert.strictEqual(second.output?.operation, second);
  });

  it('check() reports an operation error without throwing', async () => {
    defineScriptedModel(ai, [{ done: true, error: { message: 'boom' } }]);
    const op = await (await start()).check();
    assert.strictEqual(op.done, true);
    assert.deepStrictEqual(op.error, { message: 'boom' });
  });

  it('cancel() returns a new snapshot', async () => {
    defineScriptedModel(ai, [{ done: false }], {
      cancel: { done: true, error: { message: 'cancelled' } },
    });
    const op = await start();
    const cancelled = await op.cancel();
    assert.ok(isOperationHandle(cancelled));
    assert.strictEqual(op.done, false);
    assert.strictEqual(cancelled.done, true);
    assert.strictEqual(cancelled.error?.message, 'cancelled');
  });

  describe('wait()', () => {
    it('polls until done and resolves to the response', async () => {
      const calls = defineScriptedModel(ai, [
        { done: false },
        { done: false },
        { done: true, output: textOutput('finally') },
      ]);
      const op = await start();
      const response = await op.wait({ intervalMs: 1 });

      assert.strictEqual(calls.checks, 3);
      assert.strictEqual(response.text, 'finally');
      assert.strictEqual(response.operation?.done, true);
      assert.strictEqual(response.operation?.id, 'op-1');
      assert.deepStrictEqual(response.messages.at(-1), {
        role: 'model',
        content: [{ text: 'finally' }],
      });
    });

    it('parses output with the request format', async () => {
      defineScriptedModel(ai, [
        {
          done: true,
          output: textOutput('```json\n{"name": "Bob", "age": 42}\n```'),
        },
      ]);
      const { operation } = await ai.generate({
        model: 'bkg',
        prompt: 'hi',
        background: true,
        output: { schema: z.object({ name: z.string(), age: z.number() }) },
      });
      const response = await operation!.wait({ intervalMs: 1 });
      // Typed by the schema: no cast needed.
      const age: number | undefined = response.output?.age;
      assert.strictEqual(age, 42);
      assert.deepStrictEqual(response.output, { name: 'Bob', age: 42 });
    });

    it('reports output that does not match the schema on `error`', async () => {
      defineScriptedModel(ai, [
        { done: true, output: textOutput('{"name": 42}') },
      ]);
      const { operation } = await ai.generate({
        model: 'bkg',
        prompt: 'hi',
        background: true,
        output: { schema: z.object({ name: z.string() }) },
      });
      const response = await operation!.wait({ intervalMs: 1 });
      assert.strictEqual(response.error?.status, 'INVALID_ARGUMENT');
      assert.strictEqual(response.text, '{"name": 42}');
      assert.strictEqual(response.output, null);
      assert.strictEqual(response.operation?.done, true);
      assert.throws(
        () => response.throwIfError(),
        (e: unknown) =>
          e instanceof GenerationResponseError &&
          e.status === 'INVALID_ARGUMENT'
      );
    });

    it('skips the schema check for a cancelled operation', async () => {
      defineScriptedModel(ai, [
        {
          done: true,
          output: {
            finishReason: 'aborted',
            finishMessage: 'Operation cancelled',
            message: {
              role: 'model',
              content: [{ text: 'Operation cancelled.' }],
            },
          },
        },
      ]);
      const { operation } = await ai.generate({
        model: 'bkg',
        prompt: 'hi',
        background: true,
        output: { schema: z.object({ name: z.string() }) },
      });
      const response = await operation!.wait({ intervalMs: 1 });
      assert.strictEqual(response.finishReason, 'aborted');
      assert.strictEqual(response.error, undefined);
    });

    it('reports a blocked response on `error`', async () => {
      defineScriptedModel(ai, [
        {
          done: true,
          output: { finishReason: 'blocked', finishMessage: 'safety' },
        },
      ]);
      const op = await start();
      const response = await op.wait({ intervalMs: 1 });
      assert.strictEqual(response.finishReason, 'blocked');
      assert.strictEqual(response.error?.status, 'FAILED_PRECONDITION');
      assert.strictEqual(response.operation?.done, true);
      assert.throws(
        () => response.throwIfError(),
        (e: unknown) =>
          e instanceof GenerationBlockedError &&
          e.detail.response.finishReason === 'blocked'
      );
    });

    it('reports a done operation without a message on `error`', async () => {
      defineScriptedModel(ai, [{ done: true }]);
      const op = await start();
      const response = await op.wait({ intervalMs: 1 });
      assert.strictEqual(response.error?.status, 'FAILED_PRECONDITION');
      assert.strictEqual(response.operation?.done, true);
      assert.throws(
        () => response.throwIfError(),
        (e: unknown) => e instanceof GenerationResponseError
      );
    });

    it('reports an operation error on `error` with its status and snapshot', async () => {
      defineScriptedModel(ai, [
        {
          done: true,
          error: { message: 'quota', status: 'RESOURCE_EXHAUSTED' },
        },
      ]);
      const op = await start();
      const response = await op.wait({ intervalMs: 1 });
      assert.strictEqual(response.finishReason, 'failed');
      // No details: the snapshot is on `response.operation`, not repeated.
      assert.ok(response.error instanceof GenerationResponseError);
      assert.strictEqual(response.error.status, 'RESOURCE_EXHAUSTED');
      assert.strictEqual(response.error.originalMessage, 'quota');
      assert.deepStrictEqual(response.toJSON().error, {
        status: 'RESOURCE_EXHAUSTED',
        message: 'quota',
      });
      assert.strictEqual(response.operation?.done, true);
      assert.strictEqual(response.operation?.error?.message, 'quota');
      assert.throws(
        () => response.throwIfError(),
        (e: unknown) =>
          e instanceof GenerationResponseError &&
          e.status === 'RESOURCE_EXHAUSTED' &&
          e.originalMessage === 'quota' &&
          e.detail.response === response
      );
    });

    it('defaults the status of an operation error to UNKNOWN', async () => {
      defineScriptedModel(ai, [{ done: true, error: { message: 'boom' } }]);
      const op = await start();
      const response = await op.wait({ intervalMs: 1 });
      assert.strictEqual(response.finishReason, 'failed');
      assert.ok(response.error instanceof GenerationResponseError);
      assert.strictEqual(response.error.status, 'UNKNOWN');
      assert.strictEqual(response.error.originalMessage, 'boom');
      assert.deepStrictEqual(response.toJSON().error, {
        status: 'UNKNOWN',
        message: 'boom',
      });
      assert.strictEqual(response.operation?.error?.message, 'boom');
    });

    it('reports an operation error with status OK as UNKNOWN', async () => {
      defineScriptedModel(ai, [
        { done: true, error: { message: 'boom', status: 'OK' } },
      ]);
      const op = await start();
      const response = await op.wait({ intervalMs: 1 });
      assert.strictEqual(response.error?.status, 'UNKNOWN');
    });

    it('rejects timing options that would poll in a tight loop', async () => {
      const calls = defineScriptedModel(ai, [{ done: false }]);
      const op = await start();
      const invalid: WaitOptions[] = [
        ...[0, -1, NaN, Infinity].map((intervalMs) => ({ intervalMs })),
        ...[-1, NaN].map((timeoutMs) => ({ timeoutMs })),
        { retry: { maxRetries: -1 } },
        { retry: { initialDelayMs: NaN } },
        { retry: { maxDelayMs: 0 } },
        { retry: { backoffFactor: Infinity } },
      ];
      for (const options of invalid) {
        await assert.rejects(
          op.wait(options),
          { status: 'INVALID_ARGUMENT' },
          JSON.stringify(options, (_, v) =>
            typeof v === 'number' && !Number.isFinite(v) ? String(v) : v
          )
        );
      }
      assert.strictEqual(calls.checks, 0);
    });

    it('times out with DEADLINE_EXCEEDED and the latest snapshot', async () => {
      const calls = defineScriptedModel(ai, [
        { done: false, metadata: { progress: 0.5 } },
      ]);
      const op = await start();
      await assert.rejects(
        op.wait({ timeoutMs: 30, intervalMs: 5 }),
        (e: GenkitError) => {
          assert.strictEqual(e.status, 'DEADLINE_EXCEEDED');
          assert.deepStrictEqual(e.detail.operation.metadata, {
            progress: 0.5,
          });
          return true;
        }
      );
      assert.ok(calls.checks > 0);
    });

    it('stops polling on abort', async () => {
      const calls = defineScriptedModel(ai, [{ done: false }]);
      const op = await start();
      const controller = new AbortController();
      const waiting = op.wait({
        intervalMs: 60_000,
        abortSignal: controller.signal,
      });
      controller.abort(new Error('stop'));
      await assert.rejects(waiting, { message: 'stop' });
      assert.strictEqual(calls.checks, 0);
    });

    it('resolves at once for a done snapshot', async () => {
      const calls = defineScriptedModel(ai, [
        { done: true, output: textOutput('done') },
      ]);
      const done = await (await start()).check();
      const response = await done.wait({ intervalMs: 60_000 });
      assert.strictEqual(response.text, 'done');
      assert.strictEqual(calls.checks, 1);
    });

    describe('retry', () => {
      // Fast, deterministic backoff for tests.
      const fast = { initialDelayMs: 1, noJitter: true };
      const unavailable = () =>
        new GenkitError({ status: 'UNAVAILABLE', message: 'try later' });

      it('retries a network failure and resolves', async () => {
        const calls = defineScriptedModel(ai, [
          new Error('fetch failed'),
          unavailable(),
          { done: true, output: textOutput('done') },
        ]);
        const op = await start();
        const response = await op.wait({ intervalMs: 1, retry: fast });
        assert.strictEqual(response.text, 'done');
        assert.strictEqual(calls.checks, 3);
      });

      it('retries by default', async () => {
        const calls = defineScriptedModel(ai, [
          new Error('fetch failed'),
          { done: true, output: textOutput('done') },
        ]);
        const op = await start();
        // initialDelayMs defaults to the poll interval.
        const response = await op.wait({ intervalMs: 1 });
        assert.strictEqual(response.text, 'done');
        assert.strictEqual(calls.checks, 2);
      });

      it('rejects with the last error after maxRetries consecutive failures', async () => {
        const calls = defineScriptedModel(ai, [
          new Error('fetch failed 1'),
          new Error('fetch failed 2'),
          new Error('fetch failed 3'),
        ]);
        const op = await start();
        await assert.rejects(
          op.wait({ intervalMs: 1, retry: { ...fast, maxRetries: 2 } }),
          { message: 'fetch failed 3' }
        );
        assert.strictEqual(calls.checks, 3);
      });

      it('resets the failure count after a successful check', async () => {
        const calls = defineScriptedModel(ai, [
          new Error('fetch failed'),
          { done: false },
          new Error('fetch failed'),
          { done: true, output: textOutput('done') },
        ]);
        const op = await start();
        const response = await op.wait({
          intervalMs: 1,
          retry: { ...fast, maxRetries: 1 },
        });
        assert.strictEqual(response.text, 'done');
        assert.strictEqual(calls.checks, 4);
      });

      it('does not retry other statuses', async () => {
        const calls = defineScriptedModel(ai, [
          new GenkitError({ status: 'PERMISSION_DENIED', message: 'no' }),
        ]);
        const op = await start();
        await assert.rejects(op.wait({ intervalMs: 1, retry: fast }), {
          status: 'PERMISSION_DENIED',
        });
        assert.strictEqual(calls.checks, 1);
      });

      it('retries the given statuses only', async () => {
        const calls = defineScriptedModel(ai, [
          new GenkitError({ status: 'NOT_FOUND', message: 'not yet' }),
          unavailable(),
        ]);
        const op = await start();
        await assert.rejects(
          op.wait({
            intervalMs: 1,
            retry: { ...fast, statuses: ['NOT_FOUND'] },
          }),
          { status: 'UNAVAILABLE' }
        );
        assert.strictEqual(calls.checks, 2);
      });

      it('rejects on the first failure with retry: false', async () => {
        const calls = defineScriptedModel(ai, [new Error('fetch failed')]);
        const op = await start();
        await assert.rejects(op.wait({ intervalMs: 1, retry: false }), {
          message: 'fetch failed',
        });
        assert.strictEqual(calls.checks, 1);
      });

      it('times out while retrying, with the last error as the cause', async () => {
        defineScriptedModel(ai, [new Error('fetch failed')]);
        const op = await start();
        await assert.rejects(
          op.wait({
            timeoutMs: 30,
            intervalMs: 1,
            retry: { initialDelayMs: 5, backoffFactor: 1, maxRetries: 100 },
          }),
          (e: GenkitError) => {
            assert.strictEqual(e.status, 'DEADLINE_EXCEEDED');
            assert.strictEqual((e.cause as Error).message, 'fetch failed');
            return true;
          }
        );
      });

      for (const name of ['AbortError', 'TimeoutError']) {
        it(`does not retry a non-GenkitError ${name}`, async () => {
          const error = new Error('stopped');
          error.name = name;
          const calls = defineScriptedModel(ai, [error]);
          const op = await start();
          await assert.rejects(op.wait({ intervalMs: 1, retry: fast }), {
            name,
          });
          assert.strictEqual(calls.checks, 1);
        });
      }

      it('rejects with the abort reason when aborted during a failing check', async () => {
        const controller = new AbortController();
        let checks = 0;
        ai.defineBackgroundModel({
          name: 'bkg',
          async start() {
            return { id: 'op-1' };
          },
          async check() {
            checks++;
            // Aborted while this check is in flight; its retryable failure
            // must not schedule a retry.
            controller.abort(new Error('stop'));
            throw new Error('fetch failed');
          },
          async cancel(op) {
            return op;
          },
        });
        const op = await start();
        await assert.rejects(
          op.wait({
            intervalMs: 1,
            retry: fast,
            abortSignal: controller.signal,
          }),
          { message: 'stop' }
        );
        assert.strictEqual(checks, 1);
      });

      describe('delays', () => {
        // Records each sleep's delay and runs it at once.
        let delays: number[];
        beforeEach(() => {
          delays = [];
          const realSetTimeout = globalThis.setTimeout;
          mock.method(
            globalThis,
            'setTimeout',
            (callback: () => void, ms?: number) => {
              delays.push(ms ?? 0);
              return realSetTimeout(callback, 0);
            }
          );
        });
        afterEach(() => {
          mock.restoreAll();
        });

        const failing = (n: number) =>
          Array.from({ length: n }, () => new Error('fetch failed'));

        it('backs off exponentially up to maxDelayMs', async () => {
          defineScriptedModel(ai, [
            ...failing(4),
            { done: true, output: textOutput('done') },
          ]);
          const op = await start();
          await op.wait({
            intervalMs: 10,
            retry: {
              initialDelayMs: 100,
              maxDelayMs: 300,
              maxRetries: 5,
              noJitter: true,
            },
          });
          // The first poll, then 100 * 2^n capped at 300.
          assert.deepStrictEqual(delays, [10, 100, 200, 300, 300]);
        });

        it('adds jitter but still caps at maxDelayMs', async () => {
          mock.method(Math, 'random', () => 0.5);
          defineScriptedModel(ai, [
            ...failing(3),
            { done: true, output: textOutput('done') },
          ]);
          const op = await start();
          await op.wait({
            intervalMs: 10,
            retry: { initialDelayMs: 100, maxDelayMs: 300, maxRetries: 5 },
          });
          // 100 + 50% jitter, then 200 + 100 and 300 + 150, capped at 300.
          assert.deepStrictEqual(delays, [10, 150, 300, 300]);
        });

        it('waits for retryAfterMs even past maxDelayMs', async () => {
          defineScriptedModel(ai, [
            new GenkitError({
              status: 'RESOURCE_EXHAUSTED',
              message: 'slow down',
              responseMetadata: { retryAfterMs: 500 },
            }),
            { done: true, output: textOutput('done') },
          ]);
          const op = await start();
          await op.wait({
            intervalMs: 10,
            retry: { initialDelayMs: 20, maxDelayMs: 50, noJitter: true },
          });
          assert.deepStrictEqual(delays, [10, 500]);
        });
      });
    });
  });

  it('reuses the context of the generate call, overridable per call', async () => {
    const calls = defineScriptedModel(ai, [
      { done: false },
      { done: true, output: textOutput('done') },
    ]);
    const op = await start({ context: { secrets: { apiKey: 'original' } } });

    await op.check();
    await op.check({ context: { secrets: { apiKey: 'override' } } });
    assert.deepStrictEqual(
      calls.checkContexts.map((c) => c?.secrets),
      [{ apiKey: 'original' }, { apiKey: 'override' }]
    );
  });

  it('forwards the generate config to check as context.config', async () => {
    const calls = defineScriptedModel(ai, [{ done: false }]);
    const { operation } = await ai.generate({
      model: 'bkg',
      prompt: 'hi',
      background: true,
      config: { location: 'us-east4' },
    });
    await operation!.check();
    assert.deepStrictEqual(calls.checkContexts[0]?.config, {
      location: 'us-east4',
    });
  });

  it('merges context.config over the generate config, and per-call config over both', async () => {
    const calls = defineScriptedModel(ai, [{ done: false }]);
    const { operation } = await ai.generate({
      model: 'bkg',
      prompt: 'hi',
      background: true,
      config: { location: 'us-east4', apiVersion: 'v1' },
      context: { config: { location: 'us-central1' } },
    });
    await operation!.check();
    await operation!.check({ config: { apiVersion: 'v1beta1' } });
    assert.deepStrictEqual(
      calls.checkContexts.map((c) => c?.config),
      [
        { location: 'us-central1', apiVersion: 'v1' },
        { location: 'us-central1', apiVersion: 'v1beta1' },
      ]
    );
  });

  it('keeps the context.config of a per-call context', async () => {
    const calls = defineScriptedModel(ai, [{ done: false }]);
    const { operation } = await ai.generate({
      model: 'bkg',
      prompt: 'hi',
      background: true,
      config: { location: 'us-east4', apiVersion: 'v1' },
    });
    await operation!.check({
      context: { config: { location: 'europe-west4' } },
    });
    assert.deepStrictEqual(calls.checkContexts[0]?.config, {
      location: 'europe-west4',
      apiVersion: 'v1',
    });
  });

  it('does not send the original context.config with a per-call context', async () => {
    const calls = defineScriptedModel(ai, [{ done: false }]);
    const { operation } = await ai.generate({
      model: 'bkg',
      prompt: 'hi',
      background: true,
      config: { apiVersion: 'v1' },
      context: { config: { location: 'us-central1' } },
    });
    await operation!.check({ context: { secrets: { apiKey: 'other' } } });
    assert.deepStrictEqual(calls.checkContexts[0]?.config, {
      apiVersion: 'v1',
    });
  });

  it('adds no config to the context when none was set', async () => {
    const calls = defineScriptedModel(ai, [{ done: false }]);
    const op = await start();
    await op.check();
    assert.strictEqual(calls.checkContexts[0]?.config, undefined);
  });

  it('reuses the ambient context of the generate call', async () => {
    const calls = defineScriptedModel(ai, [{ done: false }]);
    const operation = await runWithContext(
      { secrets: { apiKey: 'ambient' } },
      async () => {
        const { operation } = await ai.generate({
          model: 'bkg',
          prompt: 'hi',
          background: true,
          config: { location: 'us-east4' },
        });
        return operation!;
      }
    );
    // Outside the flow now: the handle carries the context it started with.
    await operation.check();
    assert.deepStrictEqual(calls.checkContexts[0]?.secrets, {
      apiKey: 'ambient',
    });
    assert.deepStrictEqual(calls.checkContexts[0]?.config, {
      location: 'us-east4',
    });
  });

  it('forwards ModelReference config to check', async () => {
    const calls = defineScriptedModel(ai, [{ done: false }]);
    const { operation } = await ai.generate({
      model: modelRef({ name: 'bkg', config: { location: 'us-east4' } }),
      prompt: 'hi',
      background: true,
      config: { apiVersion: 'v1' },
    });
    await operation!.check();
    assert.deepStrictEqual(calls.checkContexts[0]?.config, {
      location: 'us-east4',
      apiVersion: 'v1',
    });
  });

  it('serializes as plain operation data', async () => {
    defineScriptedModel(ai, [{ done: true, output: textOutput('done') }]);
    const started = await ai.generate({
      model: 'bkg',
      prompt: 'hi',
      background: true,
      context: { secrets: { apiKey: 'never-serialized' } },
    });
    const expected = { id: 'op-1', action: '/background-model/bkg' };
    assert.deepStrictEqual(
      withoutLatency(started.operation!.toJSON()),
      expected
    );
    assert.deepStrictEqual(
      withoutLatency(started.toJSON().operation!),
      expected
    );
    assert.deepStrictEqual(
      withoutLatency(JSON.parse(JSON.stringify(started.operation))),
      expected
    );
    assert.ok(!JSON.stringify(started).includes('never-serialized'));

    const done = await started.operation!.check();
    assert.deepStrictEqual(JSON.parse(JSON.stringify(done)), {
      ...expected,
      done: true,
      output: textOutput('done'),
    });
  });

  describe('ai.operation()', () => {
    it('restores a handle from saved data', async () => {
      const calls = defineScriptedModel(ai, [
        { done: true, output: textOutput('restored') },
      ]);
      const saved = JSON.parse(JSON.stringify(await start()));

      const restored = ai.operation(saved, {
        context: { secrets: { apiKey: 'again' } },
      });
      assert.ok(restored instanceof OperationHandle);
      const response = await restored.wait({ intervalMs: 1 });
      assert.strictEqual(response.text, 'restored');
      assert.deepStrictEqual(calls.checkContexts[0]?.secrets, {
        apiKey: 'again',
      });
    });

    it('accepts a handle', async () => {
      defineScriptedModel(ai, [{ done: false }]);
      const op = await start();
      const restored = ai.operation(op);
      assert.notStrictEqual(restored, op);
      assert.deepStrictEqual(restored.toJSON(), op.toJSON());
    });

    it('merges a per-call config over the restored context.config', async () => {
      const calls = defineScriptedModel(ai, [{ done: false }]);
      const saved = JSON.parse(JSON.stringify(await start()));
      const restored = ai.operation(saved, {
        context: { config: { location: 'us-central1', apiVersion: 'v1' } },
      });
      await restored.check({ config: { apiVersion: 'v1beta1' } });
      assert.deepStrictEqual(calls.checkContexts[0]?.config, {
        location: 'us-central1',
        apiVersion: 'v1beta1',
      });
    });

    it('keeps the ambient context when a config is given', async () => {
      const calls = defineScriptedModel(ai, [{ done: false }]);
      const saved = JSON.parse(JSON.stringify(await start()));
      const restored = ai.operation(saved, { config: { location: 'eu' } });
      await runWithContext(
        { auth: { uid: 'u1' }, config: { location: 'us', apiVersion: 'v1' } },
        () => restored.check()
      );
      assert.deepStrictEqual(calls.checkContexts[0]?.auth, { uid: 'u1' });
      // The given config merges over the ambient one.
      assert.deepStrictEqual(calls.checkContexts[0]?.config, {
        location: 'eu',
        apiVersion: 'v1',
      });
    });

    it('rejects operations that are not background model operations', () => {
      assert.throws(() => ai.operation({ id: 'x' }), {
        status: 'INVALID_ARGUMENT',
      });
      assert.throws(
        () => ai.operation({ id: 'x', action: '/flow/something' }),
        { status: 'INVALID_ARGUMENT' }
      );
    });

    it('rejects a missing id or a non-string id or action', () => {
      const action = '/background-model/bkg';
      // Saved data is untyped at runtime; simulate bad DB rows.
      const rows: unknown[] = [
        { action },
        { id: '', action },
        { id: 7, action },
        { id: 'x', action: 42 },
      ];
      for (const row of rows) {
        assert.throws(() => ai.operation(row as ModelOp), {
          status: 'INVALID_ARGUMENT',
        });
      }
    });

    it('rejects data that is not an object', () => {
      for (const data of [null, undefined, 'op-1']) {
        // Saved data is untyped at runtime; simulate a bad DB row.
        const untyped: unknown = data;
        assert.throws(() => ai.operation(untyped as ModelOp), {
          status: 'INVALID_ARGUMENT',
        });
      }
    });
  });

  describe('ai.checkOperation() / ai.cancelOperation()', () => {
    it('return a handle for a handle, reusing its context', async () => {
      const calls = defineScriptedModel(ai, [
        { done: false },
        { done: true, output: textOutput('done') },
      ]);
      let { operation } = await ai.generate({
        model: 'bkg',
        prompt: 'hi',
        background: true,
        context: { secrets: { apiKey: 'original' } },
      });
      // The pre-handle polling loop still compiles and works.
      while (!operation?.done) {
        operation = await ai.checkOperation(operation!);
      }
      assert.ok(isOperationHandle(operation));
      assert.strictEqual(operation.output?.text, 'done');
      assert.deepStrictEqual(calls.checkContexts[0]?.secrets, {
        apiKey: 'original',
      });

      const cancelled = await ai.cancelOperation(operation);
      assert.ok(isOperationHandle(cancelled));
    });

    it('keep the ambient context when a config is given', async () => {
      const calls = defineScriptedModel(ai, [{ done: false }]);
      const plain: ModelOp = { id: 'op-1', action: '/background-model/bkg' };
      await runWithContext(
        { auth: { uid: 'u1' }, config: { location: 'us', apiVersion: 'v1' } },
        () => ai.checkOperation(plain, { config: { location: 'eu' } })
      );
      assert.deepStrictEqual(calls.checkContexts[0]?.auth, { uid: 'u1' });
      assert.deepStrictEqual(calls.checkContexts[0]?.config, {
        location: 'eu',
        apiVersion: 'v1',
      });
    });

    it('merge config over the given context.config', async () => {
      const calls = defineScriptedModel(ai, [{ done: false }]);
      const plain: ModelOp = { id: 'op-1', action: '/background-model/bkg' };
      await ai.checkOperation(plain, {
        context: { config: { location: 'us', apiVersion: 'v1' } },
        config: { location: 'eu' },
      });
      assert.deepStrictEqual(calls.checkContexts[0]?.config, {
        location: 'eu',
        apiVersion: 'v1',
      });
    });

    it('return plain data for plain data', async () => {
      defineScriptedModel(ai, [{ done: true, output: textOutput('done') }]);
      const plain: ModelOp = { id: 'op-1', action: '/background-model/bkg' };
      const checked = await ai.checkOperation(plain);
      assert.ok(!isOperationHandle(checked));
      assert.deepStrictEqual(checked, {
        id: 'op-1',
        action: '/background-model/bkg',
        done: true,
        output: textOutput('done'),
      });
    });
  });
});
