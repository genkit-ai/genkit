/**
 * Copyright 2025 Google LLC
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
import Fastify, { type FastifyInstance } from 'fastify';
import { UserFacingError, z, type Genkit } from 'genkit';
import {
  InMemorySessionStore,
  InMemoryStreamManager,
  genkit,
  type GenkitBeta,
} from 'genkit/beta';
import {
  GenkitError,
  remoteAgent,
  runFlow,
  streamFlow,
} from 'genkit/beta/client';
import { genkitRouter } from 'genkit/beta/http';
import type { ContextProvider } from 'genkit/context';
import type { GenerateResponseChunkData, ModelAction } from 'genkit/model';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { fastifyHandler } from '../src/index.js';

/** 401 without credentials, 403 with the wrong ones. */
const openSesame: ContextProvider<{ auth: { user: string } }> = ({
  headers,
}) => {
  const token = headers['authorization'];
  if (!token) throw new UserFacingError('UNAUTHENTICATED', 'sign in first');
  if (token !== 'open sesame') {
    throw new UserFacingError('PERMISSION_DENIED', 'not authorized');
  }
  return { auth: { user: 'Ali Baba' } };
};

/** A promise with its resolver, to hold a flow until the test lets it go. */
function gate<T = void>(): { promise: Promise<T>; open: (value: T) => void } {
  let open!: (value: T) => void;
  const promise = new Promise<T>((resolve) => (open = resolve));
  return { promise, open };
}

async function rejection(promise: Promise<unknown>): Promise<GenkitError> {
  try {
    await promise;
  } catch (e) {
    assert.ok(e instanceof GenkitError, `expected GenkitError, got ${e}`);
    return e;
  }
  assert.fail('expected a rejection');
}

async function listen(app: FastifyInstance): Promise<string> {
  return app.listen({ port: 0, host: '127.0.0.1' });
}

describe('fastifyHandler(action)', () => {
  let ai: Genkit;
  let app: FastifyInstance;
  let url: string;
  /** Released by the test to let `gatedFlow` finish. */
  let release: ReturnType<typeof gate>;
  /** Resolves with whether the flow saw its abort signal fire. */
  let aborted: ReturnType<typeof gate<boolean>>;
  /** Opened once `abortableFlow` is running. */
  let started: ReturnType<typeof gate>;
  /** Opened once a request reaches the `/afterDisconnect` hook. */
  let arrived: ReturnType<typeof gate>;

  beforeEach(async () => {
    release = gate();
    aborted = gate<boolean>();
    started = gate();
    arrived = gate();
    ai = genkit({});
    const echoModel = defineEchoModel(ai);

    const voidInput = ai.defineFlow('voidInput', async () => 'banana');

    const objectInput = ai.defineFlow(
      { name: 'objectInput', inputSchema: z.object({ question: z.string() }) },
      async ({ question }) => {
        const { text } = await ai.generate({
          model: echoModel,
          prompt: question,
        });
        return text;
      }
    );

    const streamingFlow = ai.defineFlow(
      { name: 'streamingFlow', inputSchema: z.string() },
      async (question, { sendChunk }) => {
        const { text } = await ai.generate({
          model: echoModel,
          prompt: question,
          onChunk: sendChunk,
        });
        return text;
      }
    );

    // Sends one chunk, then waits for the test, so a chunk can only arrive
    // before the result if it is not buffered.
    const gatedFlow = ai.defineFlow(
      { name: 'gatedFlow', streamSchema: z.string() },
      async (_, { sendChunk }) => {
        sendChunk('first');
        await release.promise;
        return 'done';
      }
    );

    // Holds until the client goes away.
    const abortableFlow = ai.defineFlow(
      { name: 'abortableFlow', streamSchema: z.string() },
      async (_, { sendChunk, abortSignal }) => {
        sendChunk('started');
        started.open();
        await new Promise((resolve) => {
          // Aborted before the flow ran: 'abort' already fired.
          if (abortSignal.aborted) return resolve(undefined);
          const timer = setTimeout(resolve, 5000);
          abortSignal.addEventListener('abort', () => {
            clearTimeout(timer);
            resolve(undefined);
          });
        });
        aborted.open(abortSignal.aborted);
        return 'finished';
      }
    );

    // Sends nothing until the test lets it go.
    const slowStart = ai.defineFlow(
      { name: 'slowStart', streamSchema: z.string() },
      async (_, { sendChunk }) => {
        await release.promise;
        sendChunk('late');
        return 'done';
      }
    );

    const failingStream = ai.defineFlow(
      { name: 'failingStream', streamSchema: z.string() },
      async (_, { sendChunk }) => {
        sendChunk('partial');
        throw new UserFacingError('RESOURCE_EXHAUSTED', 'slow down');
      }
    );

    const whoAmI = ai.defineFlow('whoAmI', async (_, { context }) => {
      const user: unknown = context.auth?.user;
      return typeof user === 'string' ? user : 'anonymous';
    });

    const withInit = ai.defineFlow(
      {
        name: 'withInit',
        inputSchema: z.string(),
        initSchema: z.object({ sessionId: z.string() }),
      },
      async (input, { init }) => `${input} in ${init.sessionId}`
    );

    app = Fastify();
    // Stands in for plugins like @fastify/cors that set headers in a hook.
    app.addHook('onRequest', async (_req, reply) => {
      reply.header('x-from-hook', 'kept');
    });
    app.post('/voidInput', fastifyHandler(voidInput, { public: true }));
    app.post('/objectInput', fastifyHandler(objectInput, { public: true }));
    app.post('/streamingFlow', fastifyHandler(streamingFlow, { public: true }));
    app.post('/gatedFlow', fastifyHandler(gatedFlow, { public: true }));
    app.post('/abortableFlow', fastifyHandler(abortableFlow, { public: true }));
    // A header Node refuses to write makes the hijacked send fail up front.
    app.post(
      '/badHeaderStream',
      {
        onRequest: async (_req, reply) => {
          reply.header('x-bad', 'line\nbreak');
        },
      },
      fastifyHandler(abortableFlow, { public: true })
    );
    app.post('/failingStream', fastifyHandler(failingStream, { public: true }));
    // Stands in for a slow hook that only finishes after the client left.
    app.post(
      '/afterDisconnect',
      {
        preHandler: async (_req, reply) => {
          arrived.open();
          await new Promise((resolve) => reply.raw.once('close', resolve));
        },
      },
      fastifyHandler(abortableFlow, { public: true })
    );
    app.post('/withInit', fastifyHandler(withInit, { public: true }));
    app.post(
      '/whoAmI',
      fastifyHandler(whoAmI, { contextProvider: openSesame })
    );
    app.post(
      '/echoModel',
      fastifyHandler(echoModel, { contextProvider: openSesame })
    );
    app.post(
      '/durable',
      fastifyHandler(gatedFlow, {
        public: true,
        streamManager: new InMemoryStreamManager(),
      })
    );
    app.post(
      '/durableSlowStart',
      fastifyHandler(slowStart, {
        public: true,
        streamManager: new InMemoryStreamManager(),
      })
    );
    url = await listen(app);
  });

  afterEach(async () => {
    release.open();
    await app.close();
  });

  describe('unary', () => {
    it('runs a flow without input', async () => {
      assert.strictEqual(await runFlow({ url: `${url}/voidInput` }), 'banana');
    });

    it('runs a flow with object input', async () => {
      const result = await runFlow({
        url: `${url}/objectInput`,
        input: { question: 'hello' },
      });
      assert.strictEqual(result, 'Echo: hello');
    });

    it('passes init through', async () => {
      const result = await runFlow({
        url: `${url}/withInit`,
        input: 'hi',
        init: { sessionId: 's1' },
      });
      assert.strictEqual(result, 'hi in s1');
    });

    it('rejects invalid input with 400 INVALID_ARGUMENT', async () => {
      const err = await rejection(
        runFlow({ url: `${url}/objectInput`, input: { nope: 1 } })
      );
      assert.strictEqual(err.status, 'INVALID_ARGUMENT');
    });

    it('rejects a body that is not a JSON object with 400', async () => {
      // Fastify parses text/plain into a string, which the handler rejects.
      const res = await fetch(`${url}/voidInput`, {
        method: 'POST',
        headers: { 'content-type': 'text/plain' },
        body: 'hello',
      });
      assert.strictEqual(res.status, 400);
      assert.strictEqual((await res.json()).status, 'INVALID_ARGUMENT');
    });

    it('rejects a JSON string primitive body with 400', async () => {
      // Fastify's JSON parser turns this into the JS string '{"data":null}',
      // which must not be parsed a second time and run the action.
      const res = await fetch(`${url}/voidInput`, {
        method: 'POST',
        headers: { 'content-type': 'Application/JSON; charset=utf-8' },
        body: JSON.stringify(JSON.stringify({ data: null })),
      });
      assert.strictEqual(res.status, 400);
      assert.strictEqual((await res.json()).status, 'INVALID_ARGUMENT');
    });

    for (const body of ['null', '42']) {
      it(`rejects a JSON ${body} body with 400 INVALID_ARGUMENT`, async () => {
        const res = await fetch(`${url}/voidInput`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body,
        });
        assert.strictEqual(res.status, 400);
        assert.strictEqual((await res.json()).status, 'INVALID_ARGUMENT');
      });
    }

    it('rejects an empty body with 400', async () => {
      // Without a content type Fastify leaves the body undefined, and the
      // Genkit handler rejects it.
      const bare = await fetch(`${url}/voidInput`, { method: 'POST' });
      assert.strictEqual(bare.status, 400);
      assert.strictEqual((await bare.json()).status, 'INVALID_ARGUMENT');
      // With a JSON content type Fastify's parser rejects it first, with its
      // own error body.
      const json = await fetch(`${url}/voidInput`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
      });
      assert.strictEqual(json.status, 400);
    });

    it('sends trace headers and headers set by hooks', async () => {
      const res = await fetch(`${url}/voidInput`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ data: null }),
      });
      assert.deepStrictEqual(await res.json(), { result: 'banana' });
      assert.match(
        res.headers.get('x-genkit-trace-id') ?? '',
        /^[0-9a-f]{32}$/
      );
      assert.match(res.headers.get('x-genkit-span-id') ?? '', /^[0-9a-f]{16}$/);
      assert.strictEqual(res.headers.get('x-from-hook'), 'kept');
    });

    it('answers non-POST methods on an action route with 405', async () => {
      // Fastify itself 404s methods without a route, so register one.
      const ai2 = genkit({});
      const flow = ai2.defineFlow('flow', async () => 'ok');
      const app2 = Fastify();
      app2.all('/flow', fastifyHandler(flow, { public: true }));
      const base = await listen(app2);
      try {
        const res = await fetch(`${base}/flow`);
        assert.strictEqual(res.status, 405);
        assert.strictEqual(res.headers.get('allow'), 'POST');
      } finally {
        await app2.close();
      }
    });
  });

  describe('access', () => {
    it('passes the provider context to the action', async () => {
      const result = await runFlow({
        url: `${url}/whoAmI`,
        headers: { authorization: 'open sesame' },
      });
      assert.strictEqual(result, 'Ali Baba');
    });

    it('maps UNAUTHENTICATED to 401', async () => {
      const res = await fetch(`${url}/whoAmI`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ data: null }),
      });
      assert.strictEqual(res.status, 401);
      const err = await rejection(runFlow({ url: `${url}/whoAmI` }));
      assert.strictEqual(err.status, 'UNAUTHENTICATED');
    });

    it('maps PERMISSION_DENIED to 403', async () => {
      const err = await rejection(
        runFlow({ url: `${url}/whoAmI`, headers: { authorization: 'nope' } })
      );
      assert.strictEqual(err.status, 'PERMISSION_DENIED');
      assert.match(err.message, /not authorized/);
    });

    it('protects models too', async () => {
      const input = { messages: [{ role: 'user', content: [{ text: 'hi' }] }] };
      const err = await rejection(runFlow({ url: `${url}/echoModel`, input }));
      assert.strictEqual(err.status, 'UNAUTHENTICATED');
      const result = await runFlow({
        url: `${url}/echoModel`,
        input,
        headers: { authorization: 'open sesame' },
      });
      assert.strictEqual(result.message.content[0].text, 'Echo: hi');
    });

    it('throws for plain JS callers without an access choice', () => {
      const flow = ai.defineFlow('noAccess', async () => 'x');
      // @ts-expect-error options are required
      assert.throws(() => fastifyHandler(flow), /has no contextProvider/);
      assert.throws(
        // @ts-expect-error one access choice is required
        () => fastifyHandler(flow, {}),
        /has no contextProvider/
      );
    });
  });

  describe('streaming', () => {
    it('streams a flow', async () => {
      const { stream, output } = streamFlow<string, GenerateResponseChunkData>({
        url: `${url}/streamingFlow`,
        input: 'olleh',
      });
      const chunks: GenerateResponseChunkData[] = [];
      for await (const chunk of stream) chunks.push(chunk);
      assert.deepStrictEqual(
        chunks.map((c) => c.content[0].text),
        ['3', '2', '1']
      );
      assert.strictEqual(await output, 'Echo: olleh');
    });

    it('delivers chunks before the flow finishes', async () => {
      const { stream, output } = streamFlow<string, string>({
        url: `${url}/gatedFlow`,
      });
      const iterator = stream[Symbol.asyncIterator]();
      // The flow is still waiting on `release` here.
      assert.deepStrictEqual(await iterator.next(), {
        done: false,
        value: 'first',
      });
      release.open();
      assert.strictEqual(await output, 'done');
    });

    it('uses SSE and keeps headers set by hooks', async () => {
      release.open();
      const res = await fetch(`${url}/gatedFlow`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          accept: 'text/event-stream',
        },
        body: JSON.stringify({ data: null }),
      });
      assert.strictEqual(res.headers.get('content-type'), 'text/event-stream');
      assert.strictEqual(res.headers.get('x-from-hook'), 'kept');
      assert.ok(res.headers.get('x-genkit-trace-id'));
      assert.strictEqual(
        await res.text(),
        'data: {"message":"first"}\n\ndata: {"result":"done"}\n\n'
      );
    });

    it('reports errors mid-stream with their status', async () => {
      const { stream, output } = streamFlow<string, string>({
        url: `${url}/failingStream`,
      });
      const chunks: string[] = [];
      const err = await rejection(
        (async () => {
          for await (const chunk of stream) chunks.push(chunk);
        })()
      );
      assert.deepStrictEqual(chunks, ['partial']);
      assert.strictEqual(err.status, 'RESOURCE_EXHAUSTED');
      await rejection(output);
    });

    it('streams a model behind a context provider', async () => {
      const { stream, output } = streamFlow({
        url: `${url}/echoModel`,
        input: { messages: [{ role: 'user', content: [{ text: 'hi' }] }] },
        headers: { authorization: 'open sesame' },
      });
      const chunks: unknown[] = [];
      for await (const chunk of stream) chunks.push(chunk);
      assert.strictEqual(chunks.length, 3);
      assert.strictEqual((await output).message.content[0].text, 'Echo: hi');
    });

    it('aborts the action when the client disconnects', async () => {
      const controller = new AbortController();
      const { stream } = streamFlow<string, string>({
        url: `${url}/abortableFlow`,
        abortSignal: controller.signal,
      });
      const iterator = stream[Symbol.asyncIterator]();
      assert.strictEqual((await iterator.next()).value, 'started');
      controller.abort();
      assert.strictEqual(await aborted.promise, true);
    });

    it('aborts a unary action when the client disconnects', async () => {
      const controller = new AbortController();
      const call = runFlow({
        url: `${url}/abortableFlow`,
        abortSignal: controller.signal,
      });
      // Let the request reach the flow before disconnecting.
      await started.promise;
      controller.abort();
      await assert.rejects(call);
      assert.strictEqual(await aborted.promise, true);
    });

    it('aborts the action when the client left before the handler ran', async () => {
      const controller = new AbortController();
      const call = runFlow({
        url: `${url}/afterDisconnect`,
        abortSignal: controller.signal,
      });
      call.catch(() => {});
      await arrived.promise;
      controller.abort();
      assert.strictEqual(await aborted.promise, true);
    });

    it('answers 500 and stops the action when a stream cannot be sent', async () => {
      const res = await fetch(`${url}/badHeaderStream`, {
        method: 'POST',
        headers: {
          accept: 'text/event-stream',
          'content-type': 'application/json',
        },
        body: JSON.stringify({ data: null }),
      });
      assert.strictEqual(res.status, 500);
      assert.strictEqual(await aborted.promise, true);
    });
  });

  describe('durable streams', () => {
    it('sends the stream id before the first chunk', async () => {
      const first = streamFlow<string, string>({
        url: `${url}/durableSlowStart`,
      });
      // The flow hasn't sent anything yet, so only flushed headers get here.
      assert.ok(await first.streamId);
      release.open();
      assert.strictEqual(await first.output, 'done');
    });

    it('resubscribes to a stream in progress', async () => {
      const first = streamFlow<string, string>({ url: `${url}/durable` });
      const streamId = await first.streamId;
      assert.ok(streamId);
      const resumed = streamFlow<string, string>({
        url: `${url}/durable`,
        streamId,
      });
      const iterator = resumed.stream[Symbol.asyncIterator]();
      assert.strictEqual((await iterator.next()).value, 'first');
      release.open();
      assert.strictEqual(await resumed.output, 'done');
      assert.strictEqual(await first.output, 'done');
    });

    it('reports an unknown stream as NOT_FOUND', async () => {
      const { stream } = streamFlow({
        url: `${url}/durable`,
        streamId: 'does-not-exist',
      });
      const err = await rejection(
        (async () => {
          for await (const _ of stream) {
            // drain
          }
        })()
      );
      assert.strictEqual(err.status, 'NOT_FOUND');
    });
  });
});

describe('fastifyHandler(router)', () => {
  let ai: GenkitBeta;
  let app: FastifyInstance;
  let url: string;

  beforeEach(async () => {
    ai = genkit({});
    const hello = ai.defineFlow(
      { name: 'hello', inputSchema: z.string() },
      async (name) => `Hello, ${name}!`
    );
    const whoAmI = ai.defineFlow('whoAmI', async (_, { context }) => {
      const user: unknown = context.auth?.user;
      return typeof user === 'string' ? user : 'anonymous';
    });
    const count = ai.defineFlow(
      { name: 'count', streamSchema: z.number() },
      async (_, { sendChunk }) => {
        for (let i = 1; i <= 3; i++) sendChunk(i);
        return 'done';
      }
    );
    const echoAgent = ai.defineCustomAgent(
      { name: 'echoAgent', store: new InMemorySessionStore() },
      async (sess, { sendChunk, context }) => {
        let reply = '';
        await sess.run(async (input) => {
          const text =
            input.message?.content.map((p) => p.text ?? '').join('') ?? '';
          const user: unknown = context?.auth?.user;
          reply = `${text} from ${typeof user === 'string' ? user : 'anyone'}`;
          sendChunk({
            modelChunk: { role: 'model', content: [{ text: reply }] },
          });
        });
        return {
          artifacts: [],
          message: { role: 'model', content: [{ text: reply }] },
        };
      }
    );

    const api = genkitRouter({ basePath: '/api', contextProvider: openSesame })
      .add(hello, { public: true })
      .add(whoAmI)
      .add(count, { public: true })
      .addAgent(echoAgent);

    app = Fastify();
    app.get('/health', async () => 'ok');
    app.all('/api/*', fastifyHandler(api));
    // Awaits before sending, so the miss test also checks that fastifyHandler
    // hands the reply over to the not-found handler instead of resolving
    // with nothing (Fastify would answer 500 first).
    app.setNotFoundHandler(async (_req, reply) => {
      await new Promise((resolve) => setTimeout(resolve, 10));
      return reply.code(404).send({ from: 'fastify' });
    });
    url = await listen(app);
  });

  afterEach(async () => {
    await app.close();
  });

  it('serves routes under the base path', async () => {
    const result = await runFlow({ url: `${url}/api/hello`, input: 'Pavel' });
    assert.strictEqual(result, 'Hello, Pavel!');
  });

  it('applies the default context provider', async () => {
    const err = await rejection(runFlow({ url: `${url}/api/whoAmI` }));
    assert.strictEqual(err.status, 'UNAUTHENTICATED');
    const result = await runFlow({
      url: `${url}/api/whoAmI`,
      headers: { authorization: 'open sesame' },
    });
    assert.strictEqual(result, 'Ali Baba');
  });

  it('streams', async () => {
    const { stream, output } = streamFlow<string, number>({
      url: `${url}/api/count`,
    });
    const chunks: number[] = [];
    for await (const chunk of stream) chunks.push(chunk);
    assert.deepStrictEqual(chunks, [1, 2, 3]);
    assert.strictEqual(await output, 'done');
  });

  it("falls through to Fastify's not-found handler on a miss", async () => {
    const res = await fetch(`${url}/api/nope`, { method: 'POST' });
    assert.strictEqual(res.status, 404);
    assert.deepStrictEqual(await res.json(), { from: 'fastify' });
  });

  it('answers other methods on a mounted route with 405', async () => {
    const res = await fetch(`${url}/api/hello`);
    assert.strictEqual(res.status, 405);
    assert.strictEqual(res.headers.get('allow'), 'POST');
  });

  it('leaves other Fastify routes alone', async () => {
    const res = await fetch(`${url}/health`);
    assert.strictEqual(await res.text(), 'ok');
  });

  it('serves an agent to remoteAgent', async () => {
    const agent = remoteAgent({
      url: `${url}/api/echoAgent`,
      headers: { authorization: 'open sesame' },
    });
    const chat = agent.chat();
    const turn = chat.sendStream('hi');
    const texts: string[] = [];
    for await (const chunk of turn.stream) {
      if (chunk.text) texts.push(chunk.text);
    }
    assert.deepStrictEqual(texts, ['hi from Ali Baba']);
    const first = await turn.response;
    assert.ok(first.snapshotId);

    const second = await chat.send('again');
    assert.strictEqual(second.text, 'again from Ali Baba');

    const snapshot = await agent.getSnapshot(second.snapshotId!);
    assert.strictEqual(snapshot?.status, 'completed');
  });

  it('protects agent companion routes with the same provider', async () => {
    const res = await fetch(`${url}/api/echoAgent/getSnapshot`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ data: { snapshotId: 'x' } }),
    });
    assert.strictEqual(res.status, 401);
  });
});

function defineEchoModel(ai: Genkit): ModelAction {
  return ai.defineModel(
    { name: 'echoModel' },
    async (request, { sendChunk }) => {
      sendChunk({ content: [{ text: '3' }] });
      sendChunk({ content: [{ text: '2' }] });
      sendChunk({ content: [{ text: '1' }] });
      const prompt = request.messages
        .map((m) => m.content.map((c) => c.text ?? '').join(''))
        .join('');
      return {
        message: { role: 'model', content: [{ text: `Echo: ${prompt}` }] },
        finishReason: 'stop',
      };
    }
  );
}
