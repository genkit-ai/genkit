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
import {
  Agent,
  createServer,
  request as httpRequest,
  type Server,
} from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { GenkitError, runFlow, streamFlow } from '../../src/client/index.js';
import {
  serve,
  toNodeHandler,
  type GenkitServer,
} from '../../src/http-node.js';
import {
  actionHandler,
  genkitRouter,
  type FetchHandler,
} from '../../src/http.js';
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
});
