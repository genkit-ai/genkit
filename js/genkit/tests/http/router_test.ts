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
import type { ContextProvider } from '../../src/context.js';
import { genkitRouter, type FetchHandler } from '../../src/http.js';
import { resolveCors, withCors } from '../../src/http/cors.js';
import { UserFacingError, genkit, z, type Genkit } from '../../src/index.js';

const BASE = 'http://genkit.test';
const originalFetch = globalThis.fetch;

/**
 * Routes the client's `fetch` straight to `handler`, so `runFlow` and
 * `streamFlow` exercise the real wire protocol without a server.
 */
function serve(handler: FetchHandler): void {
  globalThis.fetch = async (
    input: string | URL | Request,
    init?: RequestInit
  ) => handler(new Request(input, init));
}

function request(
  path: string,
  init: { method?: string; headers?: Record<string, string>; body?: string }
): Request {
  const method = init.method ?? 'POST';
  return new Request(BASE + path, {
    method,
    headers: init.headers,
    body: method === 'POST' ? (init.body ?? '{"data":null}') : undefined,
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

function corsHeaders(response: Response): Record<string, string> {
  const out: Record<string, string> = {};
  response.headers.forEach((value, key) => {
    if (key.startsWith('access-control-') || key === 'vary') out[key] = value;
  });
  return out;
}

const openSesame: ContextProvider<{ auth: { user: string } }> = ({
  headers,
}) => {
  if (headers['authorization'] !== 'open sesame') {
    throw new UserFacingError('UNAUTHENTICATED', 'not authorized');
  }
  return { auth: { user: 'Ali Baba' } };
};

describe('genkitRouter', () => {
  let ai: Genkit;

  beforeEach(() => {
    ai = genkit({});
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  function defineEcho(name = 'echo') {
    return ai.defineFlow(
      { name, inputSchema: z.string(), streamSchema: z.string() },
      async (input, { sendChunk, context }) => {
        sendChunk(input);
        return `${input} from ${context?.auth?.user ?? 'anyone'}`;
      }
    );
  }

  describe('routing', () => {
    it('serves an action at its name by default', async () => {
      serve(genkitRouter().add(defineEcho(), { public: true }).fetch);
      assert.strictEqual(
        await runFlow({ url: `${BASE}/echo`, input: 'hi' }),
        'hi from anyone'
      );
    });

    it('serves at a custom path under basePath', async () => {
      const api = genkitRouter({ basePath: '/api' }).add(defineEcho(), {
        public: true,
        path: '/say',
      });
      serve(api.fetch);
      assert.strictEqual(
        await runFlow({ url: `${BASE}/api/say`, input: 'hi' }),
        'hi from anyone'
      );
      assert.strictEqual(
        (await api.fetch(request('/say', {}))).status,
        404,
        'basePath is required'
      );
    });

    it('keeps slashes in action names', async () => {
      const api = genkitRouter({ basePath: '/api' }).add(
        defineEcho('googleai/echo'),
        { public: true }
      );
      serve(api.fetch);
      assert.strictEqual(
        await runFlow({ url: `${BASE}/api/googleai/echo`, input: 'hi' }),
        'hi from anyone'
      );
    });

    it('serves actions whose paths require percent-encoding', async () => {
      const names = ['my flow', '要約', 'a{b}', 'café', 'what?', 'item#1'];
      const api = genkitRouter({ basePath: '/api' });
      for (const name of names) {
        api.add(defineEcho(name), { public: true });
      }
      api.add(defineEcho('encoded'), { public: true, path: '/pre%20encoded' });
      assert.deepStrictEqual(
        api.routes.map((r) => r.path),
        [...names.map((n) => `/api/${n}`), '/api/pre%20encoded']
      );

      serve(api.fetch);
      for (const name of ['my flow', '要約', 'a{b}', 'café']) {
        assert.strictEqual(
          await runFlow({ url: `${BASE}/api/${name}`, input: name }),
          `${name} from anyone`,
          `raw: ${name}`
        );
      }
      for (const name of names) {
        assert.strictEqual(
          await runFlow({
            url: `${BASE}/api/${encodeURIComponent(name)}`,
            input: name,
          }),
          `${name} from anyone`,
          `encoded: ${name}`
        );
      }
      assert.strictEqual(
        await runFlow({ url: `${BASE}/api/pre%20encoded`, input: 'ok' }),
        'ok from anyone'
      );
    });

    it('streams, ignoring the query string', async () => {
      serve(genkitRouter().add(defineEcho(), { public: true }).fetch);
      const { stream, output } = streamFlow<string, string>({
        url: `${BASE}/echo?stream=true`,
        input: 'hi',
      });
      assert.deepStrictEqual(await collect(stream), ['hi']);
      assert.strictEqual(await output, 'hi from anyone');
    });

    it('supports durable streams per route', async () => {
      serve(
        genkitRouter().add(defineEcho(), {
          public: true,
          streamManager: new InMemoryStreamManager(),
        }).fetch
      );
      const url = `${BASE}/echo`;
      const first = streamFlow<string, string>({ url, input: 'hi' });
      const streamId = await first.streamId;
      assert.ok(streamId);
      assert.strictEqual(await first.output, 'hi from anyone');
      const again = streamFlow<string, string>({ url, input: 'hi', streamId });
      assert.deepStrictEqual(await collect(again.stream), ['hi']);
    });

    it('normalizes basePath', async () => {
      const flow = defineEcho();
      assert.deepStrictEqual(
        genkitRouter({ basePath: '/api/' }).add(flow, { public: true }).routes,
        [{ path: '/api/echo', action: 'echo', public: true }]
      );
      assert.strictEqual(
        genkitRouter({ basePath: '/' }).add(flow, { public: true }).routes[0]
          .path,
        '/echo'
      );
      assert.throws(
        () => genkitRouter({ basePath: 'api' }),
        /basePath 'api' must start with '\/'/
      );
    });

    it('rejects bad and duplicate paths', () => {
      const flow = defineEcho();
      const api = genkitRouter({ basePath: '/api' }).add(flow, {
        public: true,
      });
      assert.throws(() => api.add(flow, { public: true }), {
        message: "Route '/api/echo' is already registered.",
      });
      assert.throws(
        () => api.add(flow, { public: true, path: 'x' }),
        /must start with '\/'/
      );
      assert.throws(
        () => api.add(flow, { public: true, path: '/x/' }),
        /must not end with '\/'/
      );
      assert.throws(
        () => api.add(flow, { public: true, path: '/' }),
        /must not end with '\/'/
      );

      for (const path of [' /x', '/x ', '/a\tb', '/a\nb', '/a\rb', '/a\\b']) {
        assert.throws(
          () => api.add(flow, { public: true, path }),
          /must not contain backslashes, tabs, newlines, or leading\/trailing whitespace/,
          `rejected whitespace/control/backslash: ${JSON.stringify(path)}`
        );
      }
      for (const path of [
        '/.',
        '/..',
        '/a/./b',
        '/a/../b',
        '/a/%2e/b',
        '/a/%2e%2e/b',
        '/a/.%2E/b',
      ]) {
        assert.throws(
          () => api.add(flow, { public: true, path }),
          /must not contain '\.' or '\.\.' segments/,
          `rejected dot segment: ${path}`
        );
      }

      api.add(defineEcho('my flow'), { public: true });
      assert.throws(() => api.add(flow, { public: true, path: '/my%20flow' }), {
        message:
          "Route '/api/my%20flow' is already registered (as '/api/my flow').",
      });
      api.add(flow, { public: true, path: '/caf%C3%A9' });
      assert.throws(() => api.add(defineEcho('café'), { public: true }), {
        message:
          "Route '/api/café' is already registered (as '/api/caf%C3%A9').",
      });
    });

    it('lists routes with their access', () => {
      const api = genkitRouter({
        basePath: '/api',
        contextProvider: openSesame,
      })
        .add(defineEcho('a'))
        .add(defineEcho('b'), { public: true })
        .add(defineEcho('c'), { contextProvider: () => ({}), path: '/see' });
      assert.deepStrictEqual(api.routes, [
        { path: '/api/a', action: 'a', public: false },
        { path: '/api/b', action: 'b', public: true },
        { path: '/api/see', action: 'c', public: false },
      ]);
    });
  });

  describe('misses', () => {
    it('fetch answers 404 with a body that is not a Genkit error', async () => {
      const api = genkitRouter().add(defineEcho(), { public: true });
      const response = await api.fetch(request('/nope', {}));
      assert.strictEqual(response.status, 404);
      assert.strictEqual(await response.text(), 'Not Found');
    });

    it('lets the client tell a missing route from an error', async () => {
      serve(genkitRouter().fetch);
      const e = await rejection(runFlow({ url: `${BASE}/nope`, input: 1 }));
      assert.strictEqual(e.status, 'NOT_FOUND');
      assert.strictEqual(e.responseMetadata?.httpStatus, 404);
      // What remoteAgent checks to detect an unmounted companion route.
      assert.strictEqual(e.detail, 'Not Found');
    });

    it('handle resolves to undefined on a miss', async () => {
      const api = genkitRouter().add(defineEcho(), { public: true });
      assert.strictEqual(await api.handle(request('/nope', {})), undefined);
      const hit = await api.handle(request('/echo', { body: '{"data":"x"}' }));
      assert.deepStrictEqual(await hit?.json(), { result: 'x from anyone' });
    });

    it('fetch is bound', async () => {
      const { fetch } = genkitRouter().add(defineEcho(), { public: true });
      const response = await fetch(request('/echo', { body: '{"data":"x"}' }));
      assert.strictEqual(response.status, 200);
    });

    it('handle is bound', async () => {
      const { handle } = genkitRouter().add(defineEcho(), { public: true });
      const response = await handle(request('/echo', { body: '{"data":"x"}' }));
      assert.strictEqual(response?.status, 200);
      assert.strictEqual(await handle(request('/nope', {})), undefined);
    });

    it('answers other methods on a route with 405', async () => {
      const api = genkitRouter().add(defineEcho(), { public: true });
      for (const method of ['GET', 'OPTIONS']) {
        const response = await api.fetch(request('/echo', { method }));
        assert.strictEqual(response.status, 405, method);
        assert.strictEqual(response.headers.get('allow'), 'POST');
      }
    });
  });

  describe('access', () => {
    it('applies the default provider', async () => {
      serve(
        genkitRouter({ contextProvider: openSesame }).add(defineEcho()).fetch
      );
      const url = `${BASE}/echo`;
      const e = await rejection(runFlow({ url, input: 'hi' }));
      assert.strictEqual(e.status, 'UNAUTHENTICATED');
      assert.strictEqual(
        await runFlow({
          url,
          input: 'hi',
          headers: { authorization: 'open sesame' },
        }),
        'hi from Ali Baba'
      );
    });

    it("replaces the default with a route's own provider", async () => {
      let defaultCalls = 0;
      const api = genkitRouter({
        contextProvider: () => {
          defaultCalls++;
          return {};
        },
      }).add(defineEcho(), { contextProvider: openSesame });
      serve(api.fetch);
      assert.strictEqual(
        await runFlow({
          url: `${BASE}/echo`,
          input: 'hi',
          headers: { authorization: 'open sesame' },
        }),
        'hi from Ali Baba'
      );
      assert.strictEqual(defaultCalls, 0);
    });

    it('skips the default for public routes', async () => {
      const api = genkitRouter({ contextProvider: openSesame }).add(
        defineEcho(),
        { public: true }
      );
      serve(api.fetch);
      assert.strictEqual(
        await runFlow({ url: `${BASE}/echo`, input: 'hi' }),
        'hi from anyone'
      );
    });

    it('keeps access options per route', async () => {
      const seen: string[] = [];
      const tagging =
        (tag: string): ContextProvider<{ auth: { user: string } }> =>
        () => {
          seen.push(tag);
          return { auth: { user: tag } };
        };
      const api = genkitRouter({ contextProvider: tagging('default') })
        .add(defineEcho('a'))
        .add(defineEcho('b'), {
          contextProvider: tagging('override'),
          streamManager: new InMemoryStreamManager(),
        })
        .add(defineEcho('c'), { public: true })
        .add(defineEcho('d'));
      const call = async (path: string) => {
        const response = await api.fetch(
          request(path, {
            headers: { 'content-type': 'application/json' },
            body: '{"data":"hi"}',
          })
        );
        return (await response.json()).result;
      };

      assert.strictEqual(await call('/a'), 'hi from default');
      assert.strictEqual(await call('/b'), 'hi from override');
      assert.strictEqual(await call('/c'), 'hi from anyone');
      assert.strictEqual(await call('/d'), 'hi from default');
      // Each request ran exactly its own route's provider, none for public.
      assert.deepStrictEqual(seen, ['default', 'override', 'default']);

      // Only the route given a stream manager hands out stream ids.
      const streamId = async (path: string) => {
        const response = await api.fetch(
          request(path, {
            headers: { accept: 'text/event-stream' },
            body: '{"data":"hi"}',
          })
        );
        await response.text();
        return response.headers.get('x-genkit-stream-id');
      };
      assert.ok(await streamId('/b'));
      assert.strictEqual(await streamId('/a'), null);
    });

    it('throws at add() without an access choice', () => {
      const api = genkitRouter({ basePath: '/api' });
      // Plain JS callers bypass the types; `Reflect.apply` stands in for them.
      assert.throws(() => Reflect.apply(api.add, api, [defineEcho('other')]), {
        message:
          "Route '/api/other' has no contextProvider. Pass one, set public: true, or give genkitRouter() a default.",
      });
      assert.deepStrictEqual(api.routes, []);
    });

    it('throws at add() with both access choices', () => {
      const api = genkitRouter({ contextProvider: openSesame });
      assert.throws(
        () =>
          Reflect.apply(api.add, api, [
            defineEcho(),
            { contextProvider: openSesame, public: true },
          ]),
        /sets both contextProvider and public: true/
      );
    });

    it('throws at creation when the default contextProvider is not a function', () => {
      assert.throws(
        () =>
          Reflect.apply(genkitRouter, undefined, [
            { contextProvider: 'secret' },
          ]),
        {
          message:
            'genkitRouter(): contextProvider must be a function, got string.',
        }
      );
    });
  });

  describe('cors', () => {
    function preflight(path: string, origin: string): Request {
      return request(path, {
        method: 'OPTIONS',
        headers: {
          origin,
          'access-control-request-method': 'POST',
          'access-control-request-headers': 'content-type',
        },
      });
    }

    function echoRequest(origin?: string): Request {
      return request('/echo', {
        headers: {
          'content-type': 'application/json',
          ...(origin ? { origin } : {}),
        },
        body: '{"data":"x"}',
      });
    }

    it('sends no CORS headers without the option', async () => {
      const api = genkitRouter().add(defineEcho(), { public: true });
      const response = await api.fetch(echoRequest('https://a.dev'));
      assert.deepStrictEqual(corsHeaders(response), {});
    });

    it('answers preflight with the defaults', async () => {
      const api = genkitRouter({ cors: true }).add(defineEcho(), {
        public: true,
      });
      const response = await api.fetch(preflight('/echo', 'https://a.dev'));
      assert.strictEqual(response.status, 204);
      assert.deepStrictEqual(corsHeaders(response), {
        'access-control-allow-origin': '*',
        'access-control-allow-methods': 'POST, OPTIONS',
        'access-control-allow-headers':
          'content-type, authorization, x-genkit-stream-id',
        'access-control-expose-headers':
          'x-genkit-trace-id, x-genkit-span-id, x-genkit-stream-id',
      });
    });

    it('adds headers to responses', async () => {
      const api = genkitRouter({ cors: {} }).add(defineEcho(), {
        public: true,
      });
      const response = await api.fetch(echoRequest('https://a.dev'));
      assert.strictEqual(response.status, 200);
      assert.deepStrictEqual(corsHeaders(response), {
        'access-control-allow-origin': '*',
        'access-control-expose-headers':
          'x-genkit-trace-id, x-genkit-span-id, x-genkit-stream-id',
      });
      assert.deepStrictEqual(await response.json(), {
        result: 'x from anyone',
      });
    });

    it('echoes an allowed origin with Vary', async () => {
      const api = genkitRouter({
        cors: {
          allowedOrigins: ['https://a.dev'],
          allowedHeaders: ['content-type'],
          exposedHeaders: [],
          maxAge: 600,
        },
      }).add(defineEcho(), { public: true });
      assert.deepStrictEqual(
        corsHeaders(await api.fetch(preflight('/echo', 'https://a.dev'))),
        {
          'access-control-allow-origin': 'https://a.dev',
          'access-control-allow-methods': 'POST, OPTIONS',
          'access-control-allow-headers': 'content-type',
          'access-control-max-age': '600',
          vary: 'Origin',
        }
      );
      assert.deepStrictEqual(
        corsHeaders(await api.fetch(echoRequest('https://a.dev'))),
        { 'access-control-allow-origin': 'https://a.dev', vary: 'Origin' }
      );
    });

    it('sends only Vary to other origins', async () => {
      const api = genkitRouter({
        cors: { allowedOrigins: ['https://a.dev'] },
      }).add(defineEcho(), { public: true });
      const pre = await api.fetch(preflight('/echo', 'https://evil.dev'));
      assert.strictEqual(pre.status, 204);
      assert.deepStrictEqual(corsHeaders(pre), { vary: 'Origin' });
      assert.deepStrictEqual(
        corsHeaders(await api.fetch(echoRequest('https://evil.dev'))),
        { vary: 'Origin' }
      );
      assert.deepStrictEqual(corsHeaders(await api.fetch(echoRequest())), {
        vary: 'Origin',
      });
    });

    it('accepts an origin predicate', async () => {
      const api = genkitRouter({
        cors: { allowedOrigins: (origin) => origin.endsWith('.a.dev') },
      }).add(defineEcho(), { public: true });
      const allowed = await api.fetch(echoRequest('https://app.a.dev'));
      assert.strictEqual(
        allowed.headers.get('access-control-allow-origin'),
        'https://app.a.dev'
      );
      const denied = await api.fetch(echoRequest('https://b.dev'));
      assert.strictEqual(
        denied.headers.get('access-control-allow-origin'),
        null
      );
    });

    it('covers misses in fetch but not in handle', async () => {
      const api = genkitRouter({ cors: true });
      const pre = await api.fetch(preflight('/nope', 'https://a.dev'));
      assert.strictEqual(pre.status, 204);
      const miss = await api.fetch(echoRequest('https://a.dev'));
      assert.strictEqual(miss.status, 404);
      assert.strictEqual(miss.headers.get('access-control-allow-origin'), '*');
      assert.strictEqual(
        await api.handle(preflight('/nope', 'https://a.dev')),
        undefined
      );
    });

    it('answers preflight on a protected route without auth', async () => {
      let providerCalls = 0;
      let actionCalls = 0;
      const flow = ai.defineFlow('guarded', async () => {
        actionCalls++;
        return 'ok';
      });
      const api = genkitRouter({
        cors: true,
        contextProvider: (request) => {
          providerCalls++;
          return openSesame(request);
        },
      }).add(flow);
      const response = await api.fetch(preflight('/guarded', 'https://a.dev'));
      assert.strictEqual(response.status, 204);
      assert.strictEqual(
        response.headers.get('access-control-allow-origin'),
        '*'
      );
      assert.strictEqual(providerCalls, 0);
      assert.strictEqual(actionCalls, 0);
    });

    it('rejects allowedOrigins that is not an array or a function', () => {
      for (const allowedOrigins of ['https://a.dev', '*']) {
        assert.throws(
          () =>
            Reflect.apply(genkitRouter, undefined, [
              { cors: { allowedOrigins } },
            ]),
          {
            message:
              'genkitRouter(): cors.allowedOrigins must be an array of origins or a function, got string.',
          }
        );
      }
    });

    it('rejects cors that is not true or an options object', () => {
      const cases: [unknown, string][] = [
        [['https://a.dev'], 'an array'],
        ['https://a.dev', 'string'],
        [() => true, 'function'],
      ];
      for (const [cors, got] of cases) {
        assert.throws(
          () => Reflect.apply(genkitRouter, undefined, [{ cors }]),
          {
            message: `genkitRouter(): cors must be true or an options object like { allowedOrigins: [...] }, got ${got}.`,
          }
        );
      }
    });

    it('leaves CORS off for false', async () => {
      const api = genkitRouter({ cors: false }).add(defineEcho(), {
        public: true,
      });
      const response = await api.fetch(echoRequest('https://a.dev'));
      assert.strictEqual(response.status, 200);
      assert.strictEqual(
        response.headers.get('access-control-allow-origin'),
        null
      );
    });

    it('adds headers to error responses', async () => {
      const api = genkitRouter({
        cors: true,
        contextProvider: openSesame,
      }).add(defineEcho());
      const response = await api.fetch(echoRequest('https://a.dev'));
      assert.strictEqual(response.status, 401);
      assert.strictEqual(
        response.headers.get('access-control-allow-origin'),
        '*'
      );
    });

    it('does not buffer streams', async () => {
      const release = signal();
      const flow = ai.defineFlow(
        { name: 'gated', streamSchema: z.string() },
        async (_, { sendChunk }) => {
          sendChunk('first');
          await release.promise;
          return 'done';
        }
      );
      serve(genkitRouter({ cors: true }).add(flow, { public: true }).fetch);
      const { stream, output } = streamFlow<string, string>({
        url: `${BASE}/gated`,
      });
      const iterator = stream[Symbol.asyncIterator]();
      // Arrives while the action is still blocked.
      assert.deepStrictEqual(await iterator.next(), {
        done: false,
        value: 'first',
      });
      release.fire();
      assert.strictEqual(await output, 'done');
    });

    it('propagates a body cancel through CORS', async () => {
      const started = signal();
      const aborted = signal();
      const flow = ai.defineFlow(
        { name: 'endless', streamSchema: z.number() },
        async (_, { sendChunk, abortSignal }) => {
          sendChunk(1);
          started.fire();
          await new Promise<void>((resolve) =>
            abortSignal.addEventListener('abort', () => resolve())
          );
          aborted.fire();
        }
      );
      const api = genkitRouter({ cors: true }).add(flow, { public: true });
      const response = await api.fetch(
        request('/endless', { headers: { accept: 'text/event-stream' } })
      );
      const reader = response.body!.getReader();
      await reader.read();
      await started.promise;
      await reader.cancel();
      await aborted.promise;
    });

    describe('withCors', () => {
      const cors = resolveCors({ allowedOrigins: ['https://a.dev'] });
      const req = request('/x', { headers: { origin: 'https://a.dev' } });

      it('appends to an existing Vary', async () => {
        const response = await withCors(cors, req, async () =>
          Response.json({}, { headers: { vary: 'Accept-Encoding' } })
        );
        assert.strictEqual(
          response.headers.get('vary'),
          'Accept-Encoding, Origin'
        );
      });

      it('re-wraps responses with immutable headers', async () => {
        // Redirect responses have immutable headers, like fetch() results.
        const immutable = Response.redirect(`${BASE}/elsewhere`, 302);
        assert.throws(() => immutable.headers.set('x', 'y'));
        const response = await withCors(cors, req, async () => immutable);
        assert.strictEqual(response.status, 302);
        assert.strictEqual(
          response.headers.get('location'),
          `${BASE}/elsewhere`
        );
        assert.strictEqual(
          response.headers.get('access-control-allow-origin'),
          'https://a.dev'
        );
      });

      it('re-wraps a null-body status without its body', async () => {
        // Stands in for a runtime whose fetch() hands back a 204 with an
        // (empty) body stream and immutable headers, which `new Response`
        // refuses to copy as is.
        const proxied = new Response('');
        Object.defineProperty(proxied, 'status', { value: 204 });
        Object.defineProperty(proxied, 'headers', {
          value: Response.redirect(`${BASE}/x`, 302).headers,
        });
        const response = await withCors(cors, req, async () => proxied);
        assert.strictEqual(response.status, 204);
        assert.strictEqual(response.body, null);
        assert.strictEqual(
          response.headers.get('access-control-allow-origin'),
          'https://a.dev'
        );
      });
    });
  });
});
