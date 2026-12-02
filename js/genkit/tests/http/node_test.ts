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
import express, {
  type Request as ExpressRequest,
  type Response as ExpressResponse,
  type NextFunction,
} from 'express';
import { getEventListeners } from 'node:events';
import {
  Agent,
  IncomingMessage,
  createServer,
  request as httpRequest,
  type Server,
  type ServerResponse,
} from 'node:http';
import { Socket, type AddressInfo } from 'node:net';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { GenkitError, runFlow, streamFlow } from '../../src/client/index.js';
import {
  sendWebResponse,
  serve,
  toNodeHandler,
  toWebRequest,
  type GenkitServer,
  type ParsedBody,
} from '../../src/http-node.js';
import {
  actionHandler,
  genkitRouter,
  type FetchHandler,
} from '../../src/http.js';
import { toWebRequest } from '../../src/http/node/request.js';
import { genkit, z, type Genkit } from '../../src/index.js';

/** Resolves with a function that settles the promise; for test sync points. */
function signal(): { promise: Promise<void>; fire: () => void } {
  let fire: () => void = () => {};
  const promise = new Promise<void>((resolve) => {
    fire = resolve;
  });
  return { promise, fire };
}

function address(server: Server): AddressInfo {
  const info = server.address();
  assert.ok(info && typeof info === 'object', 'not listening on TCP');
  return info;
}

async function listen(server: Server): Promise<string> {
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  return `http://127.0.0.1:${address(server).port}`;
}

async function freePort(): Promise<number> {
  const server = createServer();
  const url = await listen(server);
  await new Promise((resolve) => server.close(resolve));
  return Number(new URL(url).port);
}

function post(url: string, body: string, contentType = 'application/json') {
  return fetch(url, {
    method: 'POST',
    headers: { 'content-type': contentType },
    body,
  });
}

/**
 * Sends `path` verbatim (fetch would normalize it), optionally with a
 * custom Host header.
 */
function rawGet(
  url: string,
  path: string,
  headers: Record<string, string> = {}
): Promise<{ status: number; body: string }> {
  const { hostname, port } = new URL(url);
  return new Promise((resolve, reject) => {
    httpRequest({ hostname, port, path, headers }, (res) => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', (chunk: string) => (body += chunk));
      res.on('end', () => resolve({ status: res.statusCode ?? 0, body }));
    })
      .on('error', reject)
      .end();
  });
}

describe('genkit/http/node', () => {
  let ai: Genkit;
  const cleanup: (() => Promise<unknown>)[] = [];

  beforeEach(() => {
    ai = genkit({});
  });

  afterEach(async () => {
    await Promise.all(cleanup.splice(0).map((fn) => fn()));
  });

  /** Starts `serve()` on a free local port, closed after the test. */
  async function start(handler: Parameters<typeof serve>[0]) {
    const server = await serve(handler, { port: 0, host: '127.0.0.1' });
    cleanup.push(() => server.close());
    return server;
  }

  /** Starts an Express app on a free local port, closed after the test. */
  async function startApp(app: express.Express): Promise<string> {
    const server = createServer(app);
    cleanup.push(
      () =>
        new Promise((resolve) => {
          server.closeAllConnections();
          server.close(resolve);
        })
    );
    return listen(server);
  }

  function defineEcho(name = 'echo') {
    return ai.defineFlow(
      { name, inputSchema: z.string(), streamSchema: z.string() },
      async (input, { sendChunk }) => {
        sendChunk(input);
        return `echo: ${input}`;
      }
    );
  }

  describe('serve', () => {
    it('serves a router end to end', async () => {
      const { url } = await start(
        genkitRouter({ basePath: '/api' }).add(defineEcho(), { public: true })
      );
      assert.strictEqual(
        await runFlow({ url: `${url}/api/echo`, input: 'hi' }),
        'echo: hi'
      );
      const { stream, output } = streamFlow<string, string>({
        url: `${url}/api/echo`,
        input: 'hi',
      });
      const chunks: string[] = [];
      for await (const chunk of stream) chunks.push(chunk);
      assert.deepStrictEqual(chunks, ['hi']);
      assert.strictEqual(await output, 'echo: hi');
    });

    it('answers router misses with a plain-text 404', async () => {
      const { url } = await start(genkitRouter());
      const res = await post(`${url}/nope`, '{}');
      assert.strictEqual(res.status, 404);
      assert.strictEqual(await res.text(), 'Not Found');
    });

    it('applies router CORS to misses and their preflight', async () => {
      const { url } = await start(genkitRouter({ cors: true }));
      const origin = 'https://app.example';
      const miss = await fetch(`${url}/nope`, {
        method: 'POST',
        headers: { origin },
        body: '{}',
      });
      assert.strictEqual(miss.status, 404);
      assert.ok(miss.headers.get('access-control-allow-origin'));
      const preflight = await fetch(`${url}/nope`, {
        method: 'OPTIONS',
        headers: { origin, 'access-control-request-method': 'POST' },
      });
      assert.strictEqual(preflight.status, 204);
      assert.ok(preflight.headers.get('access-control-allow-origin'));
    });

    it('serves a single handler on every path', async () => {
      const { url } = await start(
        actionHandler(defineEcho(), { public: true })
      );
      assert.strictEqual(
        await runFlow({ url: `${url}/anything`, input: 'hi' }),
        'echo: hi'
      );
    });

    it('maps Genkit errors through the real client', async () => {
      const flow = ai.defineFlow('denied', async () => {
        throw new GenkitError({ status: 'NOT_FOUND', message: 'gone' });
      });
      const { url } = await start(actionHandler(flow, { public: true }));
      await assert.rejects(runFlow({ url }), (e: unknown) => {
        assert.ok(e instanceof GenkitError);
        assert.strictEqual(e.status, 'NOT_FOUND');
        return true;
      });
    });

    it('reports the actual port for port 0', async () => {
      const server = await start(genkitRouter());
      const { port } = address(server.server);
      assert.strictEqual(server.url, `http://127.0.0.1:${port}`);
      assert.notStrictEqual(port, 0);
    });

    it('defaults to $PORT on all interfaces', async () => {
      const port = await freePort();
      const saved = process.env.PORT;
      process.env.PORT = String(port);
      let server: GenkitServer;
      try {
        server = await serve(genkitRouter());
      } finally {
        if (saved === undefined) delete process.env.PORT;
        else process.env.PORT = saved;
      }
      cleanup.push(() => server.close());
      assert.strictEqual(server.url, `http://localhost:${port}`);
      assert.strictEqual(address(server.server).address, '0.0.0.0');
    });

    it('closes when the signal aborts', async () => {
      const controller = new AbortController();
      const { server, close } = await serve(genkitRouter(), {
        port: 0,
        host: '127.0.0.1',
        signal: controller.signal,
      });
      const closed = new Promise((resolve) => server.once('close', resolve));
      controller.abort();
      await closed;
      assert.strictEqual(server.listening, false);
      await close(); // idempotent
    });

    it('detaches from the signal when closed directly', async () => {
      const controller = new AbortController();
      const { close } = await serve(genkitRouter(), {
        port: 0,
        host: '127.0.0.1',
        signal: controller.signal,
      });
      assert.strictEqual(
        getEventListeners(controller.signal, 'abort').length,
        1
      );
      await close();
      assert.strictEqual(
        getEventListeners(controller.signal, 'abort').length,
        0
      );
    });

    it('rejects an already aborted signal', async () => {
      await assert.rejects(
        serve(genkitRouter(), { port: 0, signal: AbortSignal.abort() })
      );
    });

    it('rejects and frees the port when the signal aborts while listening', async () => {
      const port = await freePort();
      const controller = new AbortController();
      const pending = serve(genkitRouter(), {
        port,
        host: '127.0.0.1',
        signal: controller.signal,
      });
      controller.abort();
      await assert.rejects(pending, { name: 'AbortError' });
      // The port is free again, so nothing is left listening.
      const again = await serve(genkitRouter(), { port, host: '127.0.0.1' });
      cleanup.push(() => again.close());
      assert.strictEqual(again.url, `http://127.0.0.1:${port}`);
    });

    it('close() does not wait for idle keep-alive connections', async () => {
      const { url, close } = await serve(genkitRouter(), {
        port: 0,
        host: '127.0.0.1',
      });
      const agent = new Agent({ keepAlive: true });
      try {
        // Leaves an idle keep-alive socket open on the server.
        await new Promise<void>((resolve, reject) => {
          httpRequest(`${url}/nope`, { method: 'POST', agent }, (res) => {
            res.resume();
            res.on('end', resolve);
          })
            .on('error', reject)
            .end('{}');
        });
        await close();
      } finally {
        agent.destroy();
      }
    });
  });

  describe('responses', () => {
    it('streams chunks as they are sent', async () => {
      const release = signal();
      const flow = ai.defineFlow(
        { name: 'slow', streamSchema: z.string() },
        async (_, { sendChunk }) => {
          sendChunk('first');
          await release.promise;
          sendChunk('second');
          return 'done';
        }
      );
      const { url } = await start(actionHandler(flow, { public: true }));
      const { stream, output } = streamFlow<string, string>({ url });
      const iterator = stream[Symbol.asyncIterator]();
      // The action is still blocked, so this only passes without buffering.
      assert.deepStrictEqual(await iterator.next(), {
        done: false,
        value: 'first',
      });
      release.fire();
      assert.deepStrictEqual(await iterator.next(), {
        done: false,
        value: 'second',
      });
      assert.strictEqual(await output, 'done');
    });

    it('keeps multiple Set-Cookie headers apart', async () => {
      const handler: FetchHandler = async () => {
        const headers = new Headers();
        headers.append(
          'set-cookie',
          'a=1; Expires=Wed, 21 Oct 2037 07:28:00 GMT'
        );
        headers.append('set-cookie', 'b=2');
        return new Response('ok', { headers });
      };
      const { url } = await start(handler);
      const res = await fetch(url);
      assert.deepStrictEqual(res.headers.getSetCookie(), [
        'a=1; Expires=Wed, 21 Oct 2037 07:28:00 GMT',
        'b=2',
      ]);
    });

    it('answers 500 when the handler throws', async () => {
      const { url } = await start(async () => {
        throw new Error('boom');
      });
      const res = await post(url, '{}');
      assert.strictEqual(res.status, 500);
      assert.strictEqual(await res.text(), 'Internal Server Error');
    });

    it('passes the request through', async () => {
      const { url } = await start(async (request) =>
        Response.json({
          method: request.method,
          url: request.url,
          header: request.headers.get('x-test'),
          body: await request.text(),
        })
      );
      const res = await fetch(`${url}/a/b?c=d`, {
        method: 'PUT',
        headers: { 'x-test': 'yes', 'x-forwarded-proto': 'https' },
        body: 'payload',
      });
      const host = new URL(url).host;
      assert.deepStrictEqual(await res.json(), {
        method: 'PUT',
        url: `https://${host}/a/b?c=d`,
        header: 'yes',
        body: 'payload',
      });
    });

    describe('request URL', () => {
      const echoUrl: FetchHandler = async (request) =>
        Response.json({ url: request.url });

      it('keeps a protocol-relative path on the server origin', async () => {
        const { url } = await start(echoUrl);
        const host = new URL(url).host;
        for (const path of ['//evil.com/echo', '/\\evil.com/echo']) {
          const res = await rawGet(url, path);
          const seen = new URL(JSON.parse(res.body).url);
          assert.strictEqual(seen.host, host, path);
          assert.notStrictEqual(seen.pathname, '/echo', path);
        }
      });

      it('does not fail on a malformed path or Host', async () => {
        const { url } = await start(echoUrl);
        const res = await rawGet(url, '//[::1/echo');
        assert.strictEqual(res.status, 200);
        assert.strictEqual(
          new URL(JSON.parse(res.body).url).host,
          new URL(url).host
        );
        for (const host of ['[::1', 'evil.com/injected']) {
          const bad = await rawGet(url, '/a?b=c', { host });
          assert.strictEqual(bad.status, 200, host);
          const seen = new URL(JSON.parse(bad.body).url);
          assert.strictEqual(`${seen.pathname}${seen.search}`, '/a?b=c', host);
        }
      });

      it('treats x-forwarded-proto case-insensitively', async () => {
        const { url } = await start(echoUrl);
        for (const proto of ['HTTPS', ' Https , http']) {
          const res = await rawGet(url, '/a', { 'x-forwarded-proto': proto });
          assert.strictEqual(
            new URL(JSON.parse(res.body).url).protocol,
            'https:',
            proto
          );
        }
      });

      it('falls back to http when the socket is gone', () => {
        const req = new IncomingMessage(new Socket());
        req.method = 'GET';
        req.url = '/a';
        req.headers = { host: 'example.com' };
        // Node nulls `socket` once a request is detached from it.
        Object.defineProperty(req, 'socket', { value: null });
        assert.strictEqual(toWebRequest(req).url, 'http://example.com/a');
      });

      it('answers a router request with a smuggled host by path', async () => {
        const { url } = await start(
          genkitRouter().add(defineEcho(), { public: true })
        );
        const res = await rawGet(url, '//evil.com/echo');
        assert.strictEqual(res.status, 404);
      });
    });

    describe('response lifecycle', () => {
      /** A body that never ends on its own; `cancelled` fires on cancel. */
      function endlessBody(chunk: Uint8Array) {
        const cancelled = signal();
        const body = new ReadableStream<Uint8Array>({
          pull(controller) {
            controller.enqueue(chunk);
          },
          cancel: () => cancelled.fire(),
        });
        return { body, cancelled };
      }

      it('cancels the body when the client left before the response', async () => {
        const { body, cancelled } = endlessBody(new Uint8Array(1));
        const arrived = signal();
        const { url } = await start(async (request) => {
          arrived.fire();
          // toNodeHandler aborts the request once the client is gone.
          await new Promise((resolve) =>
            request.signal.addEventListener('abort', resolve)
          );
          return new Response(body);
        });
        const controller = new AbortController();
        const res = fetch(url, { signal: controller.signal });
        res.catch(() => {});
        await arrived.promise;
        controller.abort();
        await cancelled.promise;
      });

      /** Fires once `res.write` reports a full buffer (returns `false`). */
      function watchBackPressure(res: ServerResponse): Promise<void> {
        const full = signal();
        const write = res.write;
        res.write = function (this: ServerResponse, ...args: unknown[]) {
          const ok: boolean = Reflect.apply(write, this, args);
          if (!ok) full.fire();
          return ok;
        };
        return full.promise;
      }

      /** A plain node:http server around `toNodeHandler`, closed after the test. */
      async function startNode(
        listener: (req: IncomingMessage, res: ServerResponse) => void
      ): Promise<string> {
        const server = createServer(listener);
        cleanup.push(
          () =>
            new Promise((resolve) => {
              server.closeAllConnections();
              server.close(resolve);
            })
        );
        return listen(server);
      }

      it('cancels the body when the client leaves during back-pressure', async () => {
        const { body, cancelled } = endlessBody(new Uint8Array(64 * 1024));
        const node = toNodeHandler(async () => new Response(body));
        let backPressured: Promise<void> | undefined;
        const url = await startNode((req, res) => {
          backPressured = watchBackPressure(res);
          node(req, res);
        });
        const controller = new AbortController();
        const res = await fetch(url, { signal: controller.signal });
        // Read one chunk, then stop reading until the server's buffer fills.
        await res.body?.getReader().read();
        await backPressured;
        controller.abort();
        await cancelled.promise;
      });

      it('leaves no listeners behind after a back-pressured stream', async () => {
        const chunk = new Uint8Array(64 * 1024);
        let sent = 0;
        const handler: FetchHandler = async () =>
          new Response(
            new ReadableStream<Uint8Array>({
              pull(controller) {
                if (sent++ < 64) controller.enqueue(chunk);
                else controller.close();
              },
            })
          );
        const node = toNodeHandler(handler);
        let response: ServerResponse | undefined;
        let closeListeners = 0;
        let backPressured = false;
        const url = await startNode((req, res) => {
          response = res;
          closeListeners = res.listenerCount('close');
          watchBackPressure(res).then(() => (backPressured = true));
          node(req, res);
        });
        const res = await fetch(url);
        assert.strictEqual(
          (await res.arrayBuffer()).byteLength,
          64 * 64 * 1024
        );
        assert.ok(response);
        assert.strictEqual(backPressured, true);
        assert.strictEqual(response.listenerCount('drain'), 0);
        assert.strictEqual(response.listenerCount('close'), closeListeners);
      });

      it('aborts right away when the response closed before the handler ran', async () => {
        const seen = signal();
        let abortedOnEntry: boolean | undefined;
        const node = toNodeHandler(async (request) => {
          abortedOnEntry = request.signal.aborted;
          seen.fire();
          return new Response('late');
        });
        const arrived = signal();
        const url = await startNode((req, res) => {
          arrived.fire();
          // Like slow middleware that only hands over after the client left.
          res.once('close', () => node(req, res));
        });
        const controller = new AbortController();
        fetch(url, { signal: controller.signal }).catch(() => {});
        await arrived.promise;
        controller.abort();
        await seen.promise;
        assert.strictEqual(abortedOnEntry, true);
      });

      it('removes its close listener when a miss falls through to next()', async () => {
        const node = toNodeHandler(genkitRouter());
        let before = -1;
        let after = -1;
        const url = await startNode((req, res) => {
          before = res.listenerCount('close');
          node(req, res, () => {
            // The listener is removed once toNodeHandler unwinds.
            setImmediate(() => {
              after = res.listenerCount('close');
              res.end('fell through');
            });
          });
        });
        const res = await post(`${url}/nope`, '{}');
        assert.strictEqual(await res.text(), 'fell through');
        assert.strictEqual(after, before);
      });

      it('answers 500 for a body that is already locked', async () => {
        const url = await startNode(
          toNodeHandler(async () => {
            const response = new Response('unreadable', {
              status: 418,
              statusText: 'Short And Stout',
              headers: {
                'set-cookie': 'session=abc',
                'x-custom': 'leaked',
              },
            });
            response.body?.getReader();
            return response;
          })
        );
        const res = await fetch(url);
        assert.strictEqual(res.status, 500);
        assert.strictEqual(res.statusText, 'Internal Server Error');
        // Nothing from the failed response leaks into the 500.
        assert.strictEqual(res.headers.get('set-cookie'), null);
        assert.strictEqual(res.headers.get('x-custom'), null);
        assert.strictEqual(await res.text(), 'Internal Server Error');
      });

      it('passes a clean head to next(err) for a locked body', async () => {
        const node = toNodeHandler(async () => {
          const response = new Response('unreadable', {
            status: 418,
            headers: { 'set-cookie': 'session=abc' },
          });
          response.body?.getReader();
          return response;
        });
        const url = await startNode((req, res) => {
          // Set by earlier middleware; kept.
          res.setHeader('x-before', 'kept');
          node(req, res, (err) => {
            res.end(
              JSON.stringify({
                err: err instanceof Error,
                status: res.statusCode,
                cookie: res.getHeader('set-cookie') ?? null,
                before: res.getHeader('x-before') ?? null,
              })
            );
          });
        });
        const res = await fetch(url);
        assert.deepStrictEqual(await res.json(), {
          err: true,
          status: 200,
          cookie: null,
          before: 'kept',
        });
      });

      it('destroys the request when its body is cancelled unread', async () => {
        let incoming: IncomingMessage | undefined;
        const node = toNodeHandler(async (request) => {
          await request.body?.cancel();
          return new Response('ok');
        });
        const server = createServer((req, res) => {
          incoming = req;
          node(req, res);
        });
        cleanup.push(
          () =>
            new Promise((resolve) => {
              server.closeAllConnections();
              server.close(resolve);
            })
        );
        const url = await listen(server);
        await post(url, '{}').catch(() => {});
        assert.strictEqual(incoming?.destroyed, true);
      });
    });
  });

  describe('client disconnect', () => {
    it('aborts a unary action', async () => {
      const started = signal();
      const aborted = signal();
      const flow = ai.defineFlow('hang', async (_, { abortSignal }) => {
        abortSignal.addEventListener('abort', aborted.fire);
        started.fire();
        await aborted.promise;
        return 'never seen';
      });
      const { url } = await start(actionHandler(flow, { public: true }));
      const controller = new AbortController();
      const result = runFlow({ url, abortSignal: controller.signal });
      await started.promise;
      controller.abort();
      await assert.rejects(result);
      await aborted.promise;
    });

    it('aborts a streaming action', async () => {
      const aborted = signal();
      const flow = ai.defineFlow(
        { name: 'endless', streamSchema: z.number() },
        async (_, { sendChunk, abortSignal }) => {
          abortSignal.addEventListener('abort', aborted.fire);
          for (let i = 0; !abortSignal.aborted; i++) {
            sendChunk(i);
            await new Promise((resolve) => setTimeout(resolve, 5));
          }
          return 'stopped';
        }
      );
      const { url } = await start(actionHandler(flow, { public: true }));
      const controller = new AbortController();
      const { stream, output } = streamFlow<string, number>({
        url,
        abortSignal: controller.signal,
      });
      output.catch(() => {}); // rejects after the abort
      for await (const chunk of stream) {
        assert.strictEqual(chunk, 0);
        break;
      }
      controller.abort();
      await aborted.promise;
    });
  });

  describe('express', () => {
    it('reuses a body parsed by express.json()', async () => {
      const app = express();
      app.use(express.json());
      app.use(
        '/api',
        toNodeHandler(genkitRouter().add(defineEcho(), { public: true }))
      );
      const url = await startApp(app);
      // Mount path stripping: the router has no basePath.
      assert.strictEqual(
        await runFlow({ url: `${url}/api/echo`, input: 'hi' }),
        'echo: hi'
      );
      const { stream, output } = streamFlow<string, string>({
        url: `${url}/api/echo`,
        input: 'hi',
      });
      for await (const chunk of stream) assert.strictEqual(chunk, 'hi');
      assert.strictEqual(await output, 'echo: hi');
    });

    it('reads the raw body when the parser skipped the request', async () => {
      const app = express();
      app.use(express.json()); // sets req.body = {} without reading text/plain
      app.use(toNodeHandler(actionHandler(defineEcho(), { public: true })));
      const url = await startApp(app);
      const res = await post(url, '{"data":"raw"}', 'text/plain');
      assert.deepStrictEqual(await res.json(), { result: 'echo: raw' });
    });

    it('falls through to later routes with an unread body', async () => {
      const app = express();
      app.use(
        '/api',
        toNodeHandler(genkitRouter().add(defineEcho(), { public: true }))
      );
      app.post('/api/other', express.json(), (req, res) => {
        res.json({ other: req.body });
      });
      const url = await startApp(app);
      const res = await post(`${url}/api/other`, '{"x":1}');
      assert.deepStrictEqual(await res.json(), { other: { x: 1 } });
    });

    it('serves a single action on its own route', async () => {
      const app = express();
      app.post(
        '/hello',
        toNodeHandler(actionHandler(defineEcho(), { public: true }))
      );
      const url = await startApp(app);
      assert.strictEqual(
        await runFlow({ url: `${url}/hello`, input: 'hi' }),
        'echo: hi'
      );
    });

    it('passes handler errors to next()', async () => {
      const app = express();
      app.use(
        toNodeHandler(async () => {
          throw new Error('boom');
        })
      );
      app.use(
        (
          err: unknown,
          _req: ExpressRequest,
          res: ExpressResponse,
          _next: NextFunction
        ) => {
          res.status(418).send(err instanceof Error ? err.message : 'unknown');
        }
      );
      const url = await startApp(app);
      const res = await post(url, '{}');
      assert.strictEqual(res.status, 418);
      assert.strictEqual(await res.text(), 'boom');
    });
  });

  describe('toWebRequest and sendWebResponse', () => {
    /** A hand-written adapter, the way a framework plugin would use them. */
    async function startCustom(
      handler: FetchHandler,
      body?: (req: IncomingMessage) => Promise<ParsedBody>
    ): Promise<string> {
      const server = createServer(async (req, res) => {
        const request = toWebRequest(req, {
          body: body ? await body(req) : undefined,
        });
        await sendWebResponse(res, await handler(request));
      });
      cleanup.push(
        () =>
          new Promise((resolve) => {
            server.closeAllConnections();
            server.close(resolve);
          })
      );
      return listen(server);
    }

    it('streams the request body when none was parsed', async () => {
      const url = await startCustom(
        actionHandler(defineEcho(), { public: true })
      );
      assert.strictEqual(await runFlow({ url, input: 'hi' }), 'echo: hi');
    });

    it('uses an already parsed body', async () => {
      // Reads the body up front, like a framework's body parser would.
      const url = await startCustom(
        actionHandler(defineEcho(), { public: true }),
        async (req) => {
          let raw = '';
          for await (const chunk of req) raw += chunk;
          const parsed: { data: string } = JSON.parse(raw);
          return { data: `${parsed.data} (parsed)` };
        }
      );
      const { stream, output } = streamFlow<string, string>({
        url,
        input: 'hi',
      });
      const chunks: string[] = [];
      for await (const chunk of stream) chunks.push(chunk);
      assert.deepStrictEqual(chunks, ['hi (parsed)']);
      assert.strictEqual(await output, 'echo: hi (parsed)');
    });

    it('sends status, headers and body', async () => {
      const url = await startCustom(async (request) => {
        const headers = new Headers({
          'x-path': new URL(request.url).pathname,
        });
        headers.append('set-cookie', 'a=1');
        headers.append('set-cookie', 'b=2');
        return new Response(await request.text(), { status: 201, headers });
      });
      const res = await post(`${url}/some/path?q=1`, 'raw body', 'text/plain');
      assert.strictEqual(res.status, 201);
      assert.strictEqual(res.headers.get('x-path'), '/some/path');
      assert.deepStrictEqual(res.headers.getSetCookie(), ['a=1', 'b=2']);
      assert.strictEqual(await res.text(), 'raw body');
    });
  });
});
