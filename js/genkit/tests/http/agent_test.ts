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
import { genkitRouter, type FetchHandler } from '../../src/beta-http.js';
import {
  InMemorySessionStore,
  InMemoryStreamManager,
  genkit,
  type GenkitBeta,
  type SessionStore,
} from '../../src/beta.js';
import { remoteAgent } from '../../src/client/agent.js';
import type { ContextProvider } from '../../src/context.js';
import { serve as serveNode } from '../../src/http-node.js';
import { UserFacingError, z } from '../../src/index.js';

const BASE = 'http://genkit.test';
const originalFetch = globalThis.fetch;

/**
 * Routes the client's `fetch` straight to `handler`, so `remoteAgent`
 * exercises the real wire protocol without a server. Returns the requested
 * paths, in order.
 */
function serve(handler: FetchHandler): string[] {
  const paths: string[] = [];
  globalThis.fetch = async (
    input: string | URL | Request,
    init?: RequestInit
  ) => {
    const request = new Request(input, init);
    paths.push(new URL(request.url).pathname);
    return handler(request);
  };
  return paths;
}

/** A raw protocol request, for checks below the client. */
function post(path: string, data: unknown, init?: unknown): Request {
  return new Request(BASE + path, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ data, init }),
  });
}

const openSesame: ContextProvider<{ auth: { user: string } }> = ({
  headers,
}) => {
  if (headers['authorization'] !== 'open sesame') {
    throw new UserFacingError('UNAUTHENTICATED', 'not authorized');
  }
  return { auth: { user: 'Ali Baba' } };
};

describe('genkitRouter.addAgent', () => {
  let ai: GenkitBeta;

  beforeEach(() => {
    ai = genkit({});
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  /**
   * Streams back `<text> from <user>`. The text `block` holds the turn until
   * it's aborted, to exercise detached turns.
   */
  function defineEchoAgent(
    name = 'echoAgent',
    store: SessionStore | null = new InMemorySessionStore()
  ) {
    return ai.defineCustomAgent(
      // `null` means client-managed state.
      { name, store: store ?? undefined },
      async (sess, { sendChunk, abortSignal, context }) => {
        let reply = '';
        await sess.run(async (input) => {
          const text =
            input.message?.content.map((p) => p.text ?? '').join('') ?? '';
          if (text === 'block') {
            await new Promise((resolve) =>
              abortSignal?.addEventListener('abort', resolve)
            );
          }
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
  }

  describe('routes', () => {
    it('mounts the turn and every companion of a server-managed agent', () => {
      const api = genkitRouter({
        basePath: '/api',
        contextProvider: openSesame,
      }).addAgent(defineEchoAgent());
      assert.deepStrictEqual(api.routes, [
        { path: '/api/echoAgent', action: 'echoAgent', public: false },
        {
          path: '/api/echoAgent/getSnapshot',
          action: 'echoAgent',
          public: false,
        },
        {
          path: '/api/echoAgent/waitForSnapshot',
          action: 'echoAgent',
          public: false,
        },
        { path: '/api/echoAgent/abort', action: 'echoAgent', public: false },
      ]);
    });

    it('mounts only the turn for a client-managed agent', () => {
      const api = genkitRouter().addAgent(defineEchoAgent('local', null), {
        public: true,
      });
      assert.deepStrictEqual(
        api.routes.map((r) => r.path),
        ['/local']
      );
    });

    it('skips abort when the store cannot abort', () => {
      // A store without change notifications reports `abortable: false`.
      const memory = new InMemorySessionStore();
      const store: SessionStore = {
        getSnapshot: (opts) => memory.getSnapshot(opts),
        saveSnapshot: (id, mutator, opts) =>
          memory.saveSnapshot(id, mutator, opts),
      };
      const api = genkitRouter().addAgent(defineEchoAgent('plain', store), {
        public: true,
      });
      assert.deepStrictEqual(
        api.routes.map((r) => r.path),
        ['/plain', '/plain/getSnapshot', '/plain/waitForSnapshot']
      );
    });

    it('honors a custom path and the hide options', () => {
      const api = genkitRouter()
        .addAgent(defineEchoAgent('a'), {
          public: true,
          path: '/support',
          hideAbort: true,
        })
        .addAgent(defineEchoAgent('b'), {
          public: true,
          hideGetSnapshot: true,
          hideWaitForSnapshot: true,
        });
      assert.deepStrictEqual(
        api.routes.map((r) => r.path),
        [
          '/support',
          '/support/getSnapshot',
          '/support/waitForSnapshot',
          '/b',
          '/b/abort',
        ]
      );
    });

    it('validates every path before mounting any', () => {
      const flow = ai.defineFlow({ name: 'f', inputSchema: z.string() }, (s) =>
        Promise.resolve(s)
      );
      const api = genkitRouter().add(flow, {
        public: true,
        path: '/echoAgent/abort',
      });
      assert.throws(
        () => api.addAgent(defineEchoAgent(), { public: true }),
        /Route '\/echoAgent\/abort' is already registered/
      );
      // Neither the turn nor the companions before the conflict are mounted,
      // so the agent can be added again elsewhere.
      assert.deepStrictEqual(
        api.routes.map((r) => r.path),
        ['/echoAgent/abort']
      );
      api.addAgent(defineEchoAgent('again'), { public: true, path: '/ok' });
      assert.strictEqual(api.routes.length, 5);

      assert.throws(
        () => api.addAgent(defineEchoAgent('x'), { public: true, path: '/ok' }),
        /Route '\/ok' is already registered/
      );
      assert.throws(
        () => api.addAgent(defineEchoAgent('y'), { public: true, path: 'y/' }),
        /must start with '\/'/
      );
      assert.strictEqual(api.routes.length, 5);
    });
  });

  describe('remoteAgent', () => {
    it('streams turns and continues server-managed sessions', async () => {
      serve(
        genkitRouter({ contextProvider: openSesame }).addAgent(
          defineEchoAgent()
        ).fetch
      );
      const agent = remoteAgent({
        url: `${BASE}/echoAgent`,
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
      assert.strictEqual(first.text, 'hi from Ali Baba');
      assert.ok(first.snapshotId);

      const second = await chat.send('again');
      assert.strictEqual(second.text, 'again from Ali Baba');
      assert.notStrictEqual(second.snapshotId, first.snapshotId);

      const snapshot = await agent.getSnapshot(second.snapshotId!);
      assert.strictEqual(snapshot?.snapshotId, second.snapshotId);
      assert.strictEqual(snapshot?.status, 'completed');
    });

    it('follows and aborts a detached turn', async () => {
      const paths = serve(
        genkitRouter().addAgent(defineEchoAgent(), { public: true }).fetch
      );
      const agent = remoteAgent({ url: `${BASE}/echoAgent` });
      const task = await agent.chat().detach('block');
      assert.strictEqual(
        (await agent.getSnapshot(task.snapshotId))?.status,
        'pending'
      );

      assert.strictEqual(await task.abort(), 'pending');
      const settled = await task.wait();
      assert.strictEqual(settled.status, 'aborted');
      assert.deepStrictEqual(paths, [
        '/echoAgent',
        '/echoAgent/getSnapshot',
        '/echoAgent/abort',
        '/echoAgent/waitForSnapshot',
      ]);
    });

    it('falls back to polling when waitForSnapshot is hidden', async () => {
      const paths = serve(
        genkitRouter().addAgent(defineEchoAgent(), {
          public: true,
          hideWaitForSnapshot: true,
        }).fetch
      );
      const agent = remoteAgent({ url: `${BASE}/echoAgent` });
      const task = await agent.chat().detach('hi');
      const settled = await task.wait({ intervalMs: 5 });
      assert.strictEqual(settled.status, 'completed');
      // The router's plain 404 tells the client the route is missing, not
      // that the snapshot is.
      assert.deepStrictEqual(paths.slice(0, 3), [
        '/echoAgent',
        '/echoAgent/waitForSnapshot',
        '/echoAgent/getSnapshot',
      ]);
    });

    it('threads client-managed state through the turn route', async () => {
      serve(
        genkitRouter().addAgent(defineEchoAgent('local', null), {
          public: true,
        }).fetch
      );
      const agent = remoteAgent({ url: `${BASE}/local` });
      const chat = agent.chat();
      assert.strictEqual((await chat.send('one')).text, 'one from anyone');
      const second = await chat.send('two');
      assert.strictEqual(second.text, 'two from anyone');
      // The whole session state rides on the wire instead of a snapshot id.
      assert.ok(second.raw.state);
      assert.strictEqual(second.snapshotId, undefined);
    });

    it('serves an agent whose name requires percent-encoding', async () => {
      const api = genkitRouter({ basePath: '/api' }).addAgent(
        defineEchoAgent('my agent 要約'),
        { public: true }
      );
      assert.deepStrictEqual(
        api.routes.map((r) => r.path),
        [
          '/api/my agent 要約',
          '/api/my agent 要約/getSnapshot',
          '/api/my agent 要約/waitForSnapshot',
          '/api/my agent 要約/abort',
        ]
      );
      serve(api.fetch);
      const agent = remoteAgent({ url: `${BASE}/api/my agent 要約` });
      const res = await agent.chat().send('hi');
      assert.strictEqual(res.text, 'hi from anyone');
      assert.strictEqual(
        (await agent.getSnapshot(res.snapshotId!))?.status,
        'completed'
      );

      const task = await agent.chat().detach('block');
      assert.strictEqual(await task.abort(), 'pending');
      assert.strictEqual((await task.wait()).status, 'aborted');
    });
  });

  describe('access', () => {
    it('applies the provider to the turn and every companion', async () => {
      const api = genkitRouter({ contextProvider: openSesame }).addAgent(
        defineEchoAgent()
      );
      assert.strictEqual(api.routes.length, 4);
      for (const { path } of api.routes) {
        const response = await api.fetch(post(path, { snapshotId: 'nope' }));
        assert.strictEqual(response.status, 401, path);
      }
    });

    it('applies a route provider to every companion', async () => {
      const api = genkitRouter({
        contextProvider: () => ({ auth: { user: 'default' } }),
      }).addAgent(defineEchoAgent(), { contextProvider: openSesame });
      for (const { path } of api.routes) {
        const response = await api.fetch(post(path, { snapshotId: 'nope' }));
        assert.strictEqual(response.status, 401, path);
      }

      // With credentials, both the turn and the companions go through.
      serve(api.fetch);
      const agent = remoteAgent({
        url: `${BASE}/echoAgent`,
        headers: { authorization: 'open sesame' },
      });
      const res = await agent.chat().send('hi');
      assert.strictEqual(res.text, 'hi from Ali Baba');
      assert.strictEqual(
        (await agent.getSnapshot(res.snapshotId!))?.status,
        'completed'
      );
    });

    it('throws at addAgent without an access choice', () => {
      const api = genkitRouter();
      // Plain JS callers bypass the types; `Reflect.apply` stands in for them.
      assert.throws(
        () => Reflect.apply(api.addAgent, api, [defineEchoAgent()]),
        /Agent route '\/echoAgent' has no contextProvider/
      );
      assert.strictEqual(api.routes.length, 0);
    });
  });

  it('enables durable streams on the turn route', async () => {
    const api = genkitRouter().addAgent(defineEchoAgent(), {
      public: true,
      streamManager: new InMemoryStreamManager(),
    });
    const message = { role: 'user', content: [{ text: 'hi' }] };
    const turn = await api.fetch(
      new Request(`${BASE}/echoAgent?stream=true`, {
        method: 'POST',
        headers: { accept: 'text/event-stream' },
        body: JSON.stringify({ data: { message }, init: {} }),
      })
    );
    assert.ok(turn.headers.get('x-genkit-stream-id'));
    await turn.text();
  });

  it('serves remoteAgent over a real socket', async () => {
    const server = await serveNode(
      genkitRouter({ basePath: '/api' }).addAgent(defineEchoAgent(), {
        public: true,
      }),
      { host: '127.0.0.1', port: 0 }
    );
    try {
      const agent = remoteAgent({ url: `${server.url}/api/echoAgent` });
      const turn = agent.chat().sendStream('hi');
      const texts: string[] = [];
      for await (const chunk of turn.stream) {
        if (chunk.text) texts.push(chunk.text);
      }
      assert.deepStrictEqual(texts, ['hi from anyone']);
      const res = await turn.response;
      assert.strictEqual(
        (await agent.getSnapshot(res.snapshotId!))?.status,
        'completed'
      );

      const task = await agent.chat().detach('block');
      assert.strictEqual(await task.abort(), 'pending');
      assert.strictEqual((await task.wait()).status, 'aborted');
    } finally {
      await server.close();
    }
  });
});
