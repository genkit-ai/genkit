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
import { afterEach, beforeEach, describe, it } from 'node:test';
import { InMemoryStreamManager } from '../../src/beta.js';
import { GenkitError, runFlow, streamFlow } from '../../src/client/index.js';
import type { ContextProvider, RequestData } from '../../src/context.js';
import { actionHandler, type FetchHandler } from '../../src/http.js';
import { UserFacingError, genkit, z, type Genkit } from '../../src/index.js';

const BASE = 'http://genkit.test';

/**
 * Routes the client's `fetch` straight to handlers, so `runFlow` and
 * `streamFlow` exercise the real wire protocol without a server.
 */
const routes = new Map<string, FetchHandler>();
const originalFetch = globalThis.fetch;

function serve(path: string, handler: FetchHandler): string {
  routes.set(path, handler);
  return BASE + path;
}

function post(
  path: string,
  body: string,
  headers: Record<string, string> = {}
): Request {
  return new Request(BASE + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body,
  });
}

/** Resolves with a function that settles the promise; for test sync points. */
function signal(): { promise: Promise<void>; fire: () => void } {
  let fire: () => void = () => {};
  const promise = new Promise<void>((resolve) => {
    fire = resolve;
  });
  return { promise, fire };
}

async function rejection(promise: Promise<unknown>): Promise<GenkitError> {
  try {
    await promise;
  } catch (e) {
    assert.ok(e instanceof GenkitError, `not a GenkitError: ${e}`);
    return e;
  }
  assert.fail('expected a rejection');
}

async function collect<T>(stream: AsyncIterable<T>): Promise<T[]> {
  const out: T[] = [];
  for await (const chunk of stream) out.push(chunk);
  return out;
}

const TRACE_ID = /^[0-9a-f]{32}$/;
const SPAN_ID = /^[0-9a-f]{16}$/;

interface AuthContext {
  auth: { user: string };
}

const openSesame: ContextProvider<AuthContext> = ({ headers }) => {
  if (headers['authorization'] !== 'open sesame') {
    throw new UserFacingError('UNAUTHENTICATED', 'not authorized');
  }
  return { auth: { user: 'Ali Baba' } };
};

describe('actionHandler', () => {
  let ai: Genkit;

  beforeEach(() => {
    ai = genkit({});
    routes.clear();
    globalThis.fetch = async (
      input: string | URL | Request,
      init?: RequestInit
    ) => {
      const request = new Request(input, init);
      const handler = routes.get(new URL(request.url).pathname);
      if (!handler) return new Response(null, { status: 404 });
      // Like a real fetch, reject when the request is aborted before the
      // response arrives.
      return new Promise<Response>((resolve, reject) => {
        request.signal.addEventListener('abort', () =>
          reject(request.signal.reason)
        );
        handler(request).then(resolve, reject);
      });
    };
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  function defineCounter(name = 'counter') {
    return ai.defineFlow(
      { name, inputSchema: z.number(), streamSchema: z.number() },
      async (count, { sendChunk }) => {
        for (let i = 1; i <= count; i++) sendChunk(i);
        return `counted to ${count}`;
      }
    );
  }

  describe('unary', () => {
    it('runs a flow', async () => {
      const flow = ai.defineFlow(
        { name: 'hello', inputSchema: z.object({ name: z.string() }) },
        async ({ name }) => `hello ${name}`
      );
      const url = serve('/hello', actionHandler(flow, { public: true }));
      assert.strictEqual(
        await runFlow({ url, input: { name: 'Genkit' } }),
        'hello Genkit'
      );
    });

    it('runs a flow without input', async () => {
      const flow = ai.defineFlow('banana', async () => 'banana');
      const url = serve('/banana', actionHandler(flow, { public: true }));
      // The client omits `data` when there is no input.
      assert.strictEqual(await runFlow({ url }), 'banana');
    });

    it('sends a void result as null', async () => {
      const flow = ai.defineFlow('voidUnary', async () => {});
      const handler = actionHandler(flow, { public: true });
      const response = await handler(post('/voidUnary', '{"data":null}'));
      assert.strictEqual(await response.text(), '{"result":null}');

      const url = serve('/voidUnary', handler);
      assert.strictEqual(await runFlow({ url }), null);
    });

    it('passes init to the action and validates it', async () => {
      const flow = ai.defineFlow(
        {
          name: 'withInit',
          inputSchema: z.string(),
          initSchema: z.object({ sessionId: z.string() }),
        },
        async (input, { init }) => `${input} in ${init.sessionId}`
      );
      const url = serve('/withInit', actionHandler(flow, { public: true }));
      assert.strictEqual(
        await runFlow({ url, input: 'hi', init: { sessionId: 's1' } }),
        'hi in s1'
      );
      const err = await rejection(
        runFlow({ url, input: 'hi', init: { sessionId: 1 } })
      );
      assert.strictEqual(err.status, 'INVALID_ARGUMENT');
    });

    it('maps an invalid input to INVALID_ARGUMENT', async () => {
      const flow = ai.defineFlow(
        { name: 'strict', inputSchema: z.object({ q: z.string() }) },
        async ({ q }) => q
      );
      const url = serve('/strict', actionHandler(flow, { public: true }));
      const err = await rejection(runFlow({ url, input: { bad: 1 } }));
      assert.strictEqual(err.status, 'INVALID_ARGUMENT');
      assert.strictEqual(err.responseMetadata?.httpStatus, 400);
    });

    it('keeps the status and message of a GenkitError', async () => {
      const flow = ai.defineFlow('picky', async () => {
        throw new UserFacingError('FAILED_PRECONDITION', 'not yet', {
          retry: false,
        });
      });
      const handler = actionHandler(flow, { public: true });
      const response = await handler(post('/picky', '{"data":null}'));
      assert.strictEqual(response.status, 400);
      // Bare wire format, no `{error}` wrapper.
      assert.deepStrictEqual(await response.json(), {
        status: 'FAILED_PRECONDITION',
        message: 'not yet',
        details: { retry: false },
      });

      const url = serve('/picky', handler);
      const err = await rejection(runFlow({ url }));
      assert.strictEqual(err.status, 'FAILED_PRECONDITION');
      assert.strictEqual(err.originalMessage, 'not yet');
    });

    it('hides the message of other errors', async () => {
      const flow = ai.defineFlow('broken', async () => {
        throw new Error('db password is hunter2');
      });
      const response = await actionHandler(flow, { public: true })(
        post('/broken', '{"data":null}')
      );
      assert.strictEqual(response.status, 500);
      assert.deepStrictEqual(await response.json(), {
        status: 'INTERNAL',
        message: 'Internal Error',
      });
    });

    it('sends trace headers', async () => {
      const flow = ai.defineFlow('traced', async () => 'ok');
      const response = await actionHandler(flow, { public: true })(
        post('/traced', '{"data":null}')
      );
      assert.strictEqual(response.status, 200);
      assert.match(response.headers.get('x-genkit-trace-id') ?? '', TRACE_ID);
      assert.match(response.headers.get('x-genkit-span-id') ?? '', SPAN_ID);
      assert.deepStrictEqual(await response.json(), { result: 'ok' });
    });

    it('aborts the action when the client hangs up', async () => {
      const started = signal();
      const finished = signal();
      let sawAbort = false;
      const flow = ai.defineFlow('slow', async (_, { abortSignal }) => {
        started.fire();
        await new Promise<void>((resolve) => {
          const timer = setTimeout(resolve, 5000);
          abortSignal.addEventListener('abort', () => {
            clearTimeout(timer);
            resolve();
          });
        });
        sawAbort = abortSignal.aborted;
        finished.fire();
        return 'done';
      });
      const url = serve('/slow', actionHandler(flow, { public: true }));
      const controller = new AbortController();
      const result = runFlow({ url, abortSignal: controller.signal });
      await started.promise;
      controller.abort();
      await assert.rejects(result);
      await finished.promise;
      assert.strictEqual(sawAbort, true);
    });
  });

  describe('request validation', () => {
    const handler = () =>
      actionHandler(
        ai.defineFlow('echo', async (input: unknown) => input),
        { public: true }
      );

    for (const method of ['GET', 'PUT', 'OPTIONS']) {
      it(`answers ${method} with 405`, async () => {
        const response = await handler()(
          new Request(BASE + '/echo', { method })
        );
        assert.strictEqual(response.status, 405);
        assert.strictEqual(response.headers.get('allow'), 'POST');
      });
    }

    for (const [name, body] of [
      ['a non-JSON body', 'not json'],
      ['an empty body', ''],
      ['a JSON array', '[1]'],
      ['a JSON string', '"data"'],
    ]) {
      it(`rejects ${name} with 400`, async () => {
        const response = await handler()(post('/echo', body));
        assert.strictEqual(response.status, 400);
        const json = await response.json();
        assert.strictEqual(json.status, 'INVALID_ARGUMENT');
        assert.strictEqual(typeof json.message, 'string');
      });
    }
  });

  describe('access', () => {
    function defineWhoAmI() {
      return ai.defineFlow(
        { name: 'whoami', inputSchema: z.object({ q: z.string() }) },
        async ({ q }, { context }) =>
          `${q} - ${JSON.stringify(context?.auth ?? null)}`
      );
    }

    it('passes request data to the context provider', async () => {
      let seen: RequestData | undefined;
      const provider: ContextProvider = (request) => {
        seen = request;
        return { auth: { user: 'x' } };
      };
      const url = serve(
        '/whoami',
        actionHandler(defineWhoAmI(), { contextProvider: provider })
      );
      await runFlow({ url, input: { q: 'hi' }, headers: { 'X-Custom': 'v' } });
      assert.strictEqual(seen?.method, 'POST');
      assert.strictEqual(seen?.headers['x-custom'], 'v');
      assert.deepStrictEqual(seen?.input, { q: 'hi' });
    });

    it('runs the action with the provided context', async () => {
      const url = serve(
        '/whoami',
        actionHandler(defineWhoAmI(), { contextProvider: openSesame })
      );
      assert.strictEqual(
        await runFlow({
          url,
          input: { q: 'hi' },
          headers: { Authorization: 'open sesame' },
        }),
        'hi - {"user":"Ali Baba"}'
      );
    });

    it('keeps the status of a GenkitError thrown by the provider', async () => {
      const url = serve(
        '/whoami',
        actionHandler(defineWhoAmI(), { contextProvider: openSesame })
      );
      const err = await rejection(
        runFlow({
          url,
          input: { q: 'hi' },
          headers: { Authorization: 'thief' },
        })
      );
      assert.strictEqual(err.status, 'UNAUTHENTICATED');
      assert.strictEqual(err.originalMessage, 'not authorized');
      assert.strictEqual(err.responseMetadata?.httpStatus, 401);
    });

    it('turns other provider errors into a 403 without the message', async () => {
      const handler = actionHandler(defineWhoAmI(), {
        contextProvider: () => {
          throw new Error('jwks fetch failed for key abc');
        },
      });
      const response = await handler(post('/whoami', '{"data":{"q":"hi"}}'));
      assert.strictEqual(response.status, 403);
      assert.deepStrictEqual(await response.json(), {
        status: 'PERMISSION_DENIED',
        message: 'Permission denied',
      });
    });

    it('checks access on streaming requests too', async () => {
      const url = serve(
        '/whoami',
        actionHandler(defineWhoAmI(), { contextProvider: openSesame })
      );
      const { stream, output } = streamFlow({ url, input: { q: 'hi' } });
      const err = await rejection(output);
      await assert.rejects(collect(stream));
      assert.strictEqual(err.status, 'UNAUTHENTICATED');
    });

    it('runs public routes with an empty context', async () => {
      const url = serve(
        '/whoami',
        actionHandler(defineWhoAmI(), { public: true })
      );
      assert.strictEqual(
        await runFlow({
          url,
          input: { q: 'hi' },
          headers: { Authorization: 'open sesame' },
        }),
        'hi - null'
      );
    });

    it('throws at creation without an access choice', () => {
      const flow = defineWhoAmI();
      assert.throws(
        // @ts-expect-error options are required.
        () => actionHandler(flow),
        /actionHandler\('whoami'\) has no contextProvider\. Pass one or set public: true\./
      );
      assert.throws(
        // @ts-expect-error one of contextProvider or public is required.
        () => actionHandler(flow, {}),
        /has no contextProvider/
      );
      assert.throws(
        // @ts-expect-error public must be true.
        () => actionHandler(flow, { public: false }),
        /has no contextProvider/
      );
    });

    it('throws at creation with both access choices', () => {
      assert.throws(
        () =>
          actionHandler(defineWhoAmI(), {
            contextProvider: openSesame,
            // @ts-expect-error contextProvider and public are exclusive.
            public: true,
          }),
        /sets both contextProvider and public: true/
      );
    });

    it('throws at creation when contextProvider is not a function', () => {
      assert.throws(
        () =>
          actionHandler(defineWhoAmI(), {
            // @ts-expect-error not a function.
            contextProvider: 'open sesame',
          }),
        /contextProvider must be a function, got string/
      );
    });
  });

  describe('streaming', () => {
    it('streams chunks and the result', async () => {
      const url = serve(
        '/counter',
        actionHandler(defineCounter(), { public: true })
      );
      const { stream, output } = streamFlow<string, number>({ url, input: 3 });
      assert.deepStrictEqual(await collect(stream), [1, 2, 3]);
      assert.strictEqual(await output, 'counted to 3');
    });

    it('speaks the SSE wire format', async () => {
      const response = await actionHandler(defineCounter(), { public: true })(
        post('/counter', '{"data":2}', { Accept: 'text/event-stream' })
      );
      assert.strictEqual(
        response.headers.get('content-type'),
        'text/event-stream'
      );
      assert.strictEqual(response.headers.get('cache-control'), 'no-cache');
      assert.match(response.headers.get('x-genkit-trace-id') ?? '', TRACE_ID);
      assert.match(response.headers.get('x-genkit-span-id') ?? '', SPAN_ID);
      assert.strictEqual(response.headers.get('x-genkit-stream-id'), null);
      assert.strictEqual(
        await response.text(),
        'data: {"message":1}\n\n' +
          'data: {"message":2}\n\n' +
          'data: {"result":"counted to 2"}\n\n'
      );
    });

    it('streams with ?stream=true and a mixed-case Accept list', async () => {
      const handler = actionHandler(defineCounter(), { public: true });
      for (const request of [
        new Request(BASE + '/counter?stream=true', {
          method: 'POST',
          body: '{"data":1}',
        }),
        post('/counter', '{"data":1}', { Accept: 'Text/Event-Stream, */*' }),
      ]) {
        const response = await handler(request);
        assert.strictEqual(
          response.headers.get('content-type'),
          'text/event-stream'
        );
        assert.match(await response.text(), /^data: \{"message":1\}/);
      }
    });

    it('sends chunks as they are produced', async () => {
      const release = signal();
      const flow = ai.defineFlow(
        { name: 'gated', streamSchema: z.string() },
        async (_, { sendChunk }) => {
          sendChunk('first');
          await release.promise;
          return 'done';
        }
      );
      const url = serve('/gated', actionHandler(flow, { public: true }));
      const { stream, output } = streamFlow<string, string>({ url });
      const iterator = stream[Symbol.asyncIterator]();
      // Arrives while the action is still blocked.
      assert.deepStrictEqual(await iterator.next(), {
        done: false,
        value: 'first',
      });
      release.fire();
      assert.strictEqual(await output, 'done');
    });

    it('ends a failed stream with an error frame', async () => {
      const flow = ai.defineFlow(
        { name: 'failing', streamSchema: z.string() },
        async (_, { sendChunk }) => {
          sendChunk('partial');
          throw new UserFacingError('RESOURCE_EXHAUSTED', 'quota');
        }
      );
      const handler = actionHandler(flow, { public: true });

      const response = await handler(
        post('/failing', '{"data":null}', { Accept: 'text/event-stream' })
      );
      assert.strictEqual(response.status, 200);
      assert.strictEqual(
        await response.text(),
        'data: {"message":"partial"}\n\n' +
          'data: {"error":{"status":"RESOURCE_EXHAUSTED","message":"quota"}}\n\n'
      );

      const url = serve('/failing', handler);
      const { stream, output } = streamFlow<string, string>({ url });
      const chunks: string[] = [];
      const err = await rejection(
        (async () => {
          for await (const chunk of stream) chunks.push(chunk);
        })()
      );
      assert.deepStrictEqual(chunks, ['partial']);
      assert.strictEqual(err.status, 'RESOURCE_EXHAUSTED');
      assert.strictEqual(err.originalMessage, 'quota');
      await assert.rejects(output);
    });

    it('sends a void result and undefined chunks as null', async () => {
      const flow = ai.defineFlow('voidFlow', async (_, { sendChunk }) => {
        sendChunk(undefined);
      });
      const handler = actionHandler(flow, { public: true });
      const response = await handler(
        post('/voidFlow', '{"data":null}', { Accept: 'text/event-stream' })
      );
      assert.strictEqual(
        await response.text(),
        'data: {"message":null}\n\n' + 'data: {"result":null}\n\n'
      );

      const url = serve('/voidFlow', handler);
      const { stream, output } = streamFlow<void, undefined>({ url });
      assert.deepStrictEqual(await collect(stream), [null]);
      assert.strictEqual(await output, null);
    });

    it('ends the stream with INTERNAL when the result is not serializable', async () => {
      const flow = ai.defineFlow(
        'bigint',
        async (): Promise<unknown> => undefined
      );
      // A custom action can return anything; JSON.stringify throws on BigInt.
      flow.run = async () => ({
        result: 10n,
        telemetry: { traceId: '', spanId: '' },
      });
      const response = await actionHandler(flow, { public: true })(
        post('/bigint', '{"data":null}', { Accept: 'text/event-stream' })
      );
      assert.strictEqual(
        await response.text(),
        'data: {"error":{"status":"INTERNAL","message":"Failed to serialize the stream result."}}\n\n'
      );
    });

    it('hides the message of other errors in the error frame', async () => {
      const flow = ai.defineFlow('brokenStream', async () => {
        throw new Error('secret');
      });
      const response = await actionHandler(flow, { public: true })(
        post('/brokenStream', '{"data":null}', { Accept: 'text/event-stream' })
      );
      assert.strictEqual(
        await response.text(),
        'data: {"error":{"message":"Internal Error","status":"INTERNAL"}}\n\n'
      );
    });

    it('does not wait for onTraceStart when the action never calls it', async () => {
      for (const sendsChunk of [true, false]) {
        const flow = ai.defineFlow(
          {
            name: 'noTrace',
            inputSchema: z.string(),
            streamSchema: z.string(),
          },
          async (input, { sendChunk }) => {
            if (sendsChunk) sendChunk('chunk');
            return `done ${input}`;
          }
        );
        // Like a custom action whose `run` doesn't report its span.
        const run = flow.run.bind(flow);
        flow.run = (input, options) =>
          run(input, { ...options, onTraceStart: undefined });

        const url = serve('/noTrace', actionHandler(flow, { public: true }));
        const { stream, output } = streamFlow<string, string>({
          url,
          input: 'x',
        });
        assert.deepStrictEqual(
          await collect(stream),
          sendsChunk ? ['chunk'] : []
        );
        assert.strictEqual(await output, 'done x');

        const response = await actionHandler(flow, { public: true })(
          post('/noTrace', '{"data":"y"}', { Accept: 'text/event-stream' })
        );
        assert.strictEqual(response.headers.get('x-genkit-trace-id'), null);
        await response.text();
      }
    });

    describe('cancellation', () => {
      function defineEndless(started: () => void, aborted: () => void) {
        return ai.defineFlow(
          { name: 'endless', streamSchema: z.string() },
          async (_, { sendChunk, abortSignal }) => {
            abortSignal.addEventListener('abort', aborted);
            sendChunk('tick');
            started();
            while (!abortSignal.aborted) {
              await new Promise((r) => setTimeout(r, 10));
              sendChunk('tick');
            }
            return 'stopped';
          }
        );
      }

      it('aborts the action when the client aborts the request', async () => {
        const started = signal();
        const aborted = signal();
        const url = serve(
          '/endless',
          actionHandler(defineEndless(started.fire, aborted.fire), {
            public: true,
          })
        );
        const controller = new AbortController();
        const { stream } = streamFlow({ url, abortSignal: controller.signal });
        const drained = collect(stream).catch(() => {});
        await started.promise;
        controller.abort();
        await aborted.promise;
        await drained;
      });

      it('aborts the action when the client cancels the body', async () => {
        const started = signal();
        const aborted = signal();
        const response = await actionHandler(
          defineEndless(started.fire, aborted.fire),
          { public: true }
        )(post('/endless', '{"data":null}', { Accept: 'text/event-stream' }));
        const reader = response.body!.getReader();
        await reader.read();
        await started.promise;
        await reader.cancel();
        await aborted.promise;
      });
    });
  });

  describe('durable streams', () => {
    it('resubscribes to a finished stream', async () => {
      const url = serve(
        '/counter',
        actionHandler(defineCounter(), {
          public: true,
          streamManager: new InMemoryStreamManager(),
        })
      );
      const first = streamFlow<string, number>({ url, input: 3 });
      const streamId = await first.streamId;
      assert.ok(streamId);
      assert.deepStrictEqual(await collect(first.stream), [1, 2, 3]);
      assert.strictEqual(await first.output, 'counted to 3');

      const again = streamFlow<string, number>({ url, input: 3, streamId });
      assert.strictEqual(await again.streamId, streamId);
      assert.deepStrictEqual(await collect(again.stream), [1, 2, 3]);
      assert.strictEqual(await again.output, 'counted to 3');
    });

    it('resubscribes to a stream in progress', async () => {
      const release = signal();
      const flow = ai.defineFlow(
        { name: 'gated', streamSchema: z.string() },
        async (_, { sendChunk }) => {
          sendChunk('before');
          await release.promise;
          sendChunk('after');
          return 'done';
        }
      );
      const url = serve(
        '/gated',
        actionHandler(flow, {
          public: true,
          streamManager: new InMemoryStreamManager(),
        })
      );
      const first = streamFlow<string, string>({ url });
      const streamId = await first.streamId;
      assert.ok(streamId);

      const again = streamFlow<string, string>({ url, streamId });
      const chunks = collect(again.stream);
      release.fire();
      assert.deepStrictEqual(await chunks, ['before', 'after']);
      assert.strictEqual(await again.output, 'done');
      assert.strictEqual(await first.output, 'done');
    });

    it('keeps running when the client goes away', async () => {
      const release = signal();
      const flow = ai.defineFlow(
        { name: 'gated', streamSchema: z.string() },
        async (_, { sendChunk, abortSignal }) => {
          sendChunk('before');
          await release.promise;
          sendChunk(abortSignal.aborted ? 'aborted' : 'after');
          return 'done';
        }
      );
      const url = serve(
        '/gated',
        actionHandler(flow, {
          public: true,
          streamManager: new InMemoryStreamManager(),
        })
      );
      const controller = new AbortController();
      const first = streamFlow<string, string>({
        url,
        abortSignal: controller.signal,
      });
      const streamId = await first.streamId;
      assert.ok(streamId);
      first.output.catch(() => {});
      collect(first.stream).catch(() => {});
      controller.abort();

      const again = streamFlow<string, string>({ url, streamId });
      const chunks = collect(again.stream);
      release.fire();
      assert.deepStrictEqual(await chunks, ['before', 'after']);
      assert.strictEqual(await again.output, 'done');
    });

    it('replays a failed stream with its error', async () => {
      const flow = ai.defineFlow('failing', async () => {
        throw new UserFacingError('ABORTED', 'gave up');
      });
      const url = serve(
        '/failing',
        actionHandler(flow, {
          public: true,
          streamManager: new InMemoryStreamManager(),
        })
      );
      const first = streamFlow({ url });
      const streamId = await first.streamId;
      assert.ok(streamId);
      await assert.rejects(first.output);

      const again = streamFlow({ url, streamId });
      const err = await rejection(again.output);
      assert.strictEqual(err.status, 'ABORTED');
      assert.strictEqual(err.originalMessage, 'gave up');
    });

    it('detaches a resubscriber when its request is aborted', async () => {
      const release = signal();
      const flow = ai.defineFlow(
        { name: 'gated', streamSchema: z.string() },
        async (_, { sendChunk }) => {
          sendChunk('before');
          await release.promise;
          return 'done';
        }
      );
      const streamManager = new InMemoryStreamManager();
      let unsubscribed = 0;
      const subscribe = streamManager.subscribe.bind(streamManager);
      streamManager.subscribe = async (streamId, callbacks) => {
        const { unsubscribe } = await subscribe(streamId, callbacks);
        return {
          unsubscribe: () => {
            unsubscribed++;
            unsubscribe();
          },
        };
      };
      const url = serve(
        '/gated',
        actionHandler(flow, { public: true, streamManager })
      );
      const first = streamFlow<string, string>({ url });
      const streamId = await first.streamId;
      assert.ok(streamId);

      // Aborted mid-stream: the subscription is dropped.
      const controller = new AbortController();
      const aborted = streamFlow<string, string>({
        url,
        streamId,
        abortSignal: controller.signal,
      });
      assert.strictEqual(await aborted.streamId, streamId);
      aborted.output.catch(() => {});
      collect(aborted.stream).catch(() => {});
      controller.abort();
      assert.strictEqual(unsubscribed, 1);

      // Aborted after the stream ended: the listener is already gone.
      const lateController = new AbortController();
      const late = streamFlow<string, string>({
        url,
        streamId,
        abortSignal: lateController.signal,
      });
      release.fire();
      assert.strictEqual(await late.output, 'done');
      assert.strictEqual(await first.output, 'done');
      lateController.abort();
      assert.strictEqual(unsubscribed, 1);
    });

    it('answers an unknown stream id with 204', async () => {
      const handler = actionHandler(defineCounter(), {
        public: true,
        streamManager: new InMemoryStreamManager(),
      });
      const response = await handler(
        post('/counter', '{"data":1}', {
          Accept: 'text/event-stream',
          'x-genkit-stream-id': 'nope',
        })
      );
      assert.strictEqual(response.status, 204);

      const url = serve('/counter', handler);
      const { output } = streamFlow({ url, input: 1, streamId: 'nope' });
      const err = await rejection(output);
      assert.strictEqual(err.status, 'NOT_FOUND');
    });

    it('reports a subscribe failure in the stream', async () => {
      const streamManager = new InMemoryStreamManager();
      streamManager.subscribe = async () => {
        throw new GenkitError({
          status: 'DEADLINE_EXCEEDED',
          message: 'Stream timed out.',
        });
      };
      const handler = actionHandler(defineCounter(), {
        public: true,
        streamManager,
      });
      const response = await handler(
        post('/counter', '{"data":1}', {
          Accept: 'text/event-stream',
          'x-genkit-stream-id': 'stalled',
        })
      );
      assert.strictEqual(response.status, 200);
      assert.strictEqual(
        await response.text(),
        'data: {"error":{"status":"DEADLINE_EXCEEDED","message":"Stream timed out."}}\n\n'
      );
    });

    /** A stream manager whose `subscribe` waits for `gate`, then counts unsubscribes. */
    function countingSubscribeManager(gate: Promise<void> = Promise.resolve()) {
      const streamManager = new InMemoryStreamManager();
      const counts = { subscribed: 0, unsubscribed: 0 };
      streamManager.subscribe = async () => {
        counts.subscribed++;
        await gate;
        return { unsubscribe: () => counts.unsubscribed++ };
      };
      return { streamManager, counts };
    }

    function resubscribeRequest(signal?: AbortSignal): Request {
      return new Request(BASE + '/counter', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
          'x-genkit-stream-id': 'live',
        },
        body: '{"data":1}',
        signal,
      });
    }

    it('detaches a resubscriber when it cancels the body', async () => {
      const { streamManager, counts } = countingSubscribeManager();
      const response = await actionHandler(defineCounter(), {
        public: true,
        streamManager,
      })(resubscribeRequest());
      assert.strictEqual(response.status, 200);
      assert.strictEqual(counts.unsubscribed, 0);
      await response.body!.getReader().cancel();
      assert.strictEqual(counts.unsubscribed, 1);
    });

    it('unsubscribes when the request aborts while subscribe is pending', async () => {
      const gate = signal();
      const { streamManager, counts } = countingSubscribeManager(gate.promise);
      const controller = new AbortController();
      const pending = actionHandler(defineCounter(), {
        public: true,
        streamManager,
      })(resubscribeRequest(controller.signal));
      // Let the handler reach `subscribe` before aborting.
      while (counts.subscribed === 0) await new Promise((r) => setTimeout(r));
      controller.abort();
      assert.strictEqual(counts.unsubscribed, 0);
      gate.fire();
      const response = await pending;
      assert.strictEqual(counts.unsubscribed, 1);
      assert.strictEqual(await response.text(), '');
    });

    it('does not subscribe when the request is already aborted', async () => {
      const { streamManager, counts } = countingSubscribeManager();
      const response = await actionHandler(defineCounter(), {
        public: true,
        streamManager,
      })(resubscribeRequest(AbortSignal.abort()));
      assert.strictEqual(counts.subscribed, 0);
      assert.strictEqual(response.status, 200);
      assert.strictEqual(
        response.headers.get('content-type'),
        'text/event-stream'
      );
      assert.strictEqual(response.headers.get('x-genkit-stream-id'), 'live');
      assert.strictEqual(await response.text(), '');
    });

    it('answers a failure to open the stream with the error status', async () => {
      for (const [failure, status, body] of [
        [
          new GenkitError({ status: 'UNAVAILABLE', message: 'store down' }),
          503,
          { status: 'UNAVAILABLE', message: 'store down' },
        ],
        [
          new Error('redis://admin:pw@host refused'),
          500,
          { status: 'INTERNAL', message: 'Internal Error' },
        ],
      ] as const) {
        const streamManager = new InMemoryStreamManager();
        streamManager.open = async () => {
          throw failure;
        };
        const response = await actionHandler(defineCounter(), {
          public: true,
          streamManager,
        })(post('/counter', '{"data":1}', { Accept: 'text/event-stream' }));
        assert.strictEqual(response.status, status);
        assert.deepStrictEqual(await response.json(), body);
      }
    });

    it('keeps streaming when a durable chunk write fails', async () => {
      const streamManager = new InMemoryStreamManager();
      const open = streamManager.open.bind(streamManager);
      streamManager.open = async (streamId) => {
        const stream = await open(streamId);
        return {
          ...stream,
          write: async () => {
            throw new Error('store timed out');
          },
        };
      };
      const url = serve(
        '/counter',
        actionHandler(defineCounter(), { public: true, streamManager })
      );
      const live = streamFlow<string, number>({ url, input: 2 });
      assert.deepStrictEqual(await collect(live.stream), [1, 2]);
      assert.strictEqual(await live.output, 'counted to 2');
    });

    it('still ends the live stream when the stream manager fails to finish', async () => {
      const failingManager = () => {
        const manager = new InMemoryStreamManager();
        const open = manager.open.bind(manager);
        manager.open = async (streamId) => {
          const stream = await open(streamId);
          return {
            ...stream,
            write: (chunk) => stream.write(chunk),
            done: async () => {
              throw new Error('store timed out');
            },
            error: async () => {
              throw new Error('store timed out');
            },
          };
        };
        return manager;
      };

      const okUrl = serve(
        '/counter',
        actionHandler(defineCounter(), {
          public: true,
          streamManager: failingManager(),
        })
      );
      const ok = streamFlow<string, number>({ url: okUrl, input: 2 });
      assert.deepStrictEqual(await collect(ok.stream), [1, 2]);
      assert.strictEqual(await ok.output, 'counted to 2');

      const flow = ai.defineFlow('failing', async () => {
        throw new UserFacingError('ABORTED', 'gave up');
      });
      const failUrl = serve(
        '/failing',
        actionHandler(flow, { public: true, streamManager: failingManager() })
      );
      const err = await rejection(streamFlow({ url: failUrl }).output);
      assert.strictEqual(err.status, 'ABORTED');
    });

    it('still checks access before resubscribing', async () => {
      const handler = actionHandler(defineCounter(), {
        contextProvider: openSesame,
        streamManager: new InMemoryStreamManager(),
      });
      const response = await handler(
        post('/counter', '{"data":1}', {
          Accept: 'text/event-stream',
          'x-genkit-stream-id': 'any',
        })
      );
      assert.strictEqual(response.status, 401);
    });

    it('ignores the stream id without a stream manager', async () => {
      const response = await actionHandler(defineCounter(), { public: true })(
        post('/counter', '{"data":1}', {
          Accept: 'text/event-stream',
          'x-genkit-stream-id': 'whatever',
        })
      );
      assert.strictEqual(response.status, 200);
      assert.match(await response.text(), /"result":"counted to 1"/);
    });
  });
});
