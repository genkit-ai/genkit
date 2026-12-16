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
import * as http from 'http';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { action } from '../../src/core/action.js';
import { GenkitError } from '../../src/core/error.js';
import { initNodeFeatures } from '../../src/core/node.js';
import { ReflectionServer } from '../../src/core/reflection.js';
import { Registry } from '../../src/core/registry.js';
import { configureInstrumentation } from '../../src/core/tracing.js';
import { TestInstrumentation } from './utils.js';

initNodeFeatures();
const spanRecorder = new TestInstrumentation();
configureInstrumentation(spanRecorder);

describe('ReflectionServer API', () => {
  let registry: Registry;
  let server: ReflectionServer;
  let port: number;

  beforeEach(async () => {
    registry = new Registry();
    // 0: OS-assigned. A port from getPort() would now be bound exactly and
    // could race other test files running in parallel.
    server = new ReflectionServer(registry, { port: 0 });
    await server.start();
    port = (server as any).server.address().port;
  });

  afterEach(async () => {
    await server.stop();
  });

  async function fetchApi(path: string) {
    return new Promise<{ status: number; body: any }>((resolve, reject) => {
      http
        .get(`http://127.0.0.1:${port}${path}`, (res) => {
          let data = '';
          res.on('data', (chunk) => {
            data += chunk;
          });
          res.on('end', () => {
            try {
              resolve({
                status: res.statusCode || 200,
                body: JSON.parse(data),
              });
            } catch (e) {
              resolve({
                status: res.statusCode || 200,
                body: data,
              });
            }
          });
        })
        .on('error', reject);
    });
  }

  it('rejects missing type parameter for /api/values', async () => {
    const res = await fetchApi('/api/values');
    assert.strictEqual(res.status, 400);
    assert.strictEqual(res.body, 'Query parameter "type" is required.');
  });

  it('rejects unsupported type parameter for /api/values', async () => {
    const res = await fetchApi('/api/values?type=foo');
    assert.strictEqual(res.status, 400);
    assert.match(res.body, /is not supported/);
  });

  it('returns defaultModel values', async () => {
    registry.registerValue('defaultModel', 'testModel', 'my-model');
    const res = await fetchApi('/api/values?type=defaultModel');
    assert.strictEqual(res.status, 200);
    assert.deepStrictEqual(res.body, { testModel: 'my-model' });
  });

  it('returns middleware values mapped via toJson if available', async () => {
    registry.registerValue('middleware', 'mw1', {
      name: 'mw1',
      __def: {},
      toJson: () => ({ name: 'mw1', description: 'test mw1' }),
    });
    registry.registerValue('middleware', 'mw2', {
      name: 'mw2', // No toJson
    });
    // What generateMiddleware registers: a callable with toJson attached.
    registry.registerValue(
      'middleware',
      'mw3',
      Object.assign(() => ({}), {
        toJson: () => ({ name: 'mw3', description: 'test mw3' }),
      })
    );

    const res = await fetchApi('/api/values?type=middleware');
    assert.strictEqual(res.status, 200);
    assert.deepStrictEqual(res.body, {
      mw1: { name: 'mw1', description: 'test mw1' },
      mw2: { name: 'mw2' },
      mw3: { name: 'mw3', description: 'test mw3' },
    });
  });

  async function postApi(path: string, body: any) {
    return new Promise<{ status: number; body: any }>((resolve, reject) => {
      const payload = JSON.stringify(body);
      const req = http.request(
        `http://127.0.0.1:${port}${path}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Content-Length': Buffer.byteLength(payload),
          },
        },
        (res) => {
          let data = '';
          res.on('data', (chunk) => {
            data += chunk;
          });
          res.on('end', () => {
            try {
              resolve({
                status: res.statusCode || 200,
                body: JSON.parse(data),
              });
            } catch (e) {
              resolve({
                status: res.statusCode || 200,
                body: data,
              });
            }
          });
        }
      );
      req.on('error', reject);
      req.write(payload);
      req.end();
    });
  }

  it('returns code 5 (NOT_FOUND) when an action throws NOT_FOUND via /api/runAction', async () => {
    registry.registerAction(
      'custom',
      action({ name: 'missingAction', actionType: 'custom' }, async () => {
        throw new GenkitError({
          status: 'NOT_FOUND',
          message: 'Snapshot not found for action test',
        });
      })
    );

    const res = await postApi('/api/runAction', {
      key: '/custom/missingAction',
      input: {},
    });
    assert.strictEqual(res.status, 200);
    assert.strictEqual(res.body.error.code, 5); // StatusCodes.NOT_FOUND === 5
    assert.match(
      res.body.error.message,
      /NOT_FOUND: Snapshot not found for action test/
    );
  });

  it('tolerates concurrent stop() calls', async () => {
    // A quit request racing a signal handler must not close the server twice
    // (the second close would reject with ERR_SERVER_NOT_RUNNING).
    await Promise.all([server.stop(), server.stop()]);
    await assert.rejects(() => fetchApi('/api/__health'));
  });
});

describe('ReflectionServer HTTP', () => {
  let registry: Registry;
  let server: ReflectionServer | undefined;
  let base: string;
  let ran: unknown[];

  async function start(options: { bodyLimit?: string | number } = {}) {
    registry = new Registry();
    ran = [];
    registry.registerAction(
      'custom',
      action(
        { name: 'echo', actionType: 'custom' },
        async (input, { sendChunk }) => {
          ran.push(input);
          sendChunk('chunk-1');
          return { echoed: input };
        }
      )
    );
    const started = new ReflectionServer(registry, { port: 0, ...options });
    server = started;
    await started.start();
    base = `http://127.0.0.1:${(started as any).server.address().port}`;
  }

  afterEach(async () => {
    // Not every test starts a server.
    await server?.stop();
    server = undefined;
  });

  function post(path: string, body: string, headers: Record<string, string>) {
    return fetch(base + path, { method: 'POST', body, headers });
  }

  const JSON_HEADERS = { 'Content-Type': 'application/json' };
  const RUN_ECHO = JSON.stringify({ key: '/custom/echo', input: 'hi' });

  describe('responses', () => {
    beforeEach(() => start());

    it('stamps every response with the version and nosniff', async () => {
      for (const path of ['/api/__health', '/api/nope']) {
        const res = await fetch(base + path);
        assert.ok(res.headers.get('x-genkit-version'));
        assert.strictEqual(
          res.headers.get('x-content-type-options'),
          'nosniff'
        );
      }
    });

    it('never serves echoed input as HTML', async () => {
      const res = await fetch(
        base +
          '/api/values?type=' +
          encodeURIComponent('<script>alert(1)</script>')
      );
      assert.strictEqual(res.status, 400);
      assert.match(res.headers.get('content-type') ?? '', /^text\/plain/);
      assert.match(await res.text(), /<script>/);
    });

    it('sends no CORS headers, also to a preflight', async () => {
      const res = await fetch(base + '/api/runAction', {
        method: 'OPTIONS',
        headers: {
          Origin: 'https://example.com',
          'Access-Control-Request-Method': 'POST',
          'Access-Control-Request-Headers': 'content-type',
        },
      });
      assert.strictEqual(res.status, 404);
      for (const [name] of res.headers) {
        assert.doesNotMatch(name, /^access-control-/i);
      }
    });
  });

  describe('routing', () => {
    beforeEach(() => start());

    it('answers 404 for unknown paths and for the wrong method', async () => {
      assert.strictEqual((await fetch(base + '/api/nope')).status, 404);
      assert.strictEqual((await fetch(base + '/api/runAction')).status, 404);
      assert.strictEqual(
        (await post('/api/actions', '{}', JSON_HEADERS)).status,
        404
      );
      assert.deepStrictEqual(ran, []);
    });

    it('accepts a trailing slash and HEAD', async () => {
      assert.strictEqual((await fetch(base + '/api/envs/')).status, 200);
      const head = await fetch(base + '/api/__health', { method: 'HEAD' });
      assert.strictEqual(head.status, 200);
    });

    it('checks the health probe id', async () => {
      assert.strictEqual((await fetch(base + '/api/__health')).status, 200);
      const wrong = await fetch(base + '/api/__health?id=not-this-runtime');
      assert.strictEqual(wrong.status, 503);
    });

    it('refuses requests a browser marks as cross-site', async () => {
      const get = await fetch(base + '/api/actions', {
        headers: { 'Sec-Fetch-Site': 'cross-site' },
      });
      assert.strictEqual(get.status, 403);
      const run = await post('/api/runAction', RUN_ECHO, {
        ...JSON_HEADERS,
        'Sec-Fetch-Site': 'cross-site',
      });
      assert.strictEqual(run.status, 403);
      assert.deepStrictEqual(ran, []);

      // What a browser sends for a URL typed into the address bar.
      const direct = await fetch(base + '/api/envs', {
        headers: { 'Sec-Fetch-Site': 'none' },
      });
      assert.strictEqual(direct.status, 200);
    });
  });

  describe('request bodies', () => {
    it('only accepts a body declared as JSON', async () => {
      await start();
      // The content types a page can POST cross-origin without a preflight.
      for (const type of [
        'text/plain',
        'application/x-www-form-urlencoded',
        'multipart/form-data; boundary=x',
      ]) {
        const res = await post('/api/runAction', RUN_ECHO, {
          'Content-Type': type,
        });
        assert.strictEqual(res.status, 415, type);
      }
      const noType = await fetch(base + '/api/runAction', {
        method: 'POST',
        body: new TextEncoder().encode(RUN_ECHO),
      });
      assert.strictEqual(noType.status, 415);
      assert.deepStrictEqual(ran, []);

      const ok = await post('/api/runAction', RUN_ECHO, {
        'Content-Type': 'application/json; charset=utf-8',
      });
      assert.strictEqual(ok.status, 200);
      assert.deepStrictEqual(ran, ['hi']);
    });

    it('rejects malformed JSON and non-object JSON', async () => {
      await start();
      for (const body of ['{"key":', '[1,2]', '"text"', 'null']) {
        const res = await post('/api/runAction', body, JSON_HEADERS);
        assert.strictEqual(res.status, 400, body);
      }
      const badUtf8 = await fetch(base + '/api/runAction', {
        method: 'POST',
        headers: JSON_HEADERS,
        body: new Uint8Array([0x7b, 0x22, 0xff, 0x22, 0x7d]),
      });
      assert.strictEqual(badUtf8.status, 400);
    });

    it('rejects a compressed body', async () => {
      await start();
      const res = await post('/api/runAction', RUN_ECHO, {
        ...JSON_HEADERS,
        'Content-Encoding': 'gzip',
      });
      assert.strictEqual(res.status, 415);
    });

    it('enforces the body limit on a declared length', async () => {
      await start({ bodyLimit: 64 });
      const big = JSON.stringify({
        key: '/custom/echo',
        input: 'x'.repeat(100),
      });
      const res = await post('/api/runAction', big, JSON_HEADERS);
      assert.strictEqual(res.status, 413);
      assert.deepStrictEqual(ran, []);

      const small = await post('/api/runAction', RUN_ECHO, JSON_HEADERS);
      assert.strictEqual(small.status, 200);
    });

    it('enforces the body limit on a chunked body with no declared length', async () => {
      await start({ bodyLimit: '1kb' });
      const status = await new Promise<number>((resolve, reject) => {
        const req = http.request(
          base + '/api/runAction',
          { method: 'POST', headers: JSON_HEADERS },
          (res) => {
            res.resume();
            resolve(res.statusCode ?? 0);
          }
        );
        req.on('error', reject);
        // No Content-Length, so this goes out with chunked encoding.
        req.write('{"key":"/custom/echo","input":"');
        req.write('x'.repeat(4096));
        req.end('"}');
      });
      assert.strictEqual(status, 413);
      assert.deepStrictEqual(ran, []);
    });

    it('rejects an invalid body limit when the server is created', () => {
      assert.throws(
        () => new ReflectionServer(new Registry(), { bodyLimit: 'lots' }),
        /Invalid body size limit/
      );
    });
  });

  describe('runAction', () => {
    beforeEach(() => start());

    it('returns the result with trace headers', async () => {
      const res = await post('/api/runAction', RUN_ECHO, JSON_HEADERS);
      assert.strictEqual(res.status, 200);
      assert.ok(res.headers.get('x-genkit-trace-id'));
      assert.match(res.headers.get('content-type') ?? '', /application\/json/);
      const body = await res.json();
      assert.deepStrictEqual(body.result, { echoed: 'hi' });
      assert.ok(body.telemetry.traceId);
    });

    it('streams chunks as JSON lines, then the result', async () => {
      const res = await post(
        '/api/runAction?stream=true',
        RUN_ECHO,
        JSON_HEADERS
      );
      assert.strictEqual(res.status, 200);
      const lines = (await res.text()).split('\n');
      assert.strictEqual(lines.length, 2);
      assert.strictEqual(JSON.parse(lines[0]), 'chunk-1');
      assert.deepStrictEqual(JSON.parse(lines[1]).result, { echoed: 'hi' });
    });

    it('rejects a missing key and an unknown action', async () => {
      const noKey = await post('/api/runAction', '{}', JSON_HEADERS);
      assert.strictEqual(noKey.status, 400);
      // A key that cannot be turned into a string must not get as far as a log line.
      const badKey = await post(
        '/api/runAction',
        JSON.stringify({ key: { toString: 1 } }),
        JSON_HEADERS
      );
      assert.strictEqual(badKey.status, 400);
      const unknown = await post(
        '/api/runAction',
        JSON.stringify({ key: '/custom/nope' }),
        JSON_HEADERS
      );
      assert.strictEqual(unknown.status, 404);
      assert.strictEqual(await unknown.text(), 'action /custom/nope not found');
    });

    it('validates cancelAction input', async () => {
      const noId = await post('/api/cancelAction', '{}', JSON_HEADERS);
      assert.strictEqual(noId.status, 400);
      const unknown = await post(
        '/api/cancelAction',
        JSON.stringify({ traceId: 'nope' }),
        JSON_HEADERS
      );
      assert.strictEqual(unknown.status, 404);
    });
  });
});
