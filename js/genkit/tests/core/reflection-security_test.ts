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
import { initNodeFeatures } from '../../src/core/node.js';
import {
  extractHostnameFromHostHeader,
  isCrossSiteBrowserRequest,
  isLoopbackHostHeader,
} from '../../src/core/reflection-security.js';
import { ReflectionServer } from '../../src/core/reflection.js';
import { Registry } from '../../src/core/registry.js';

initNodeFeatures();

const HOST_REFUSED = 'Forbidden: non-loopback Host header';
const CROSS_SITE_REFUSED = 'Forbidden: cross-site request rejected';

/** Env keys this suite sets, restored after each test. */
const MANAGED_ENV = [
  'GENKIT_ENV',
  'GENKIT_REFLECTION_SECRET_TOKEN',
  'GENKIT_REFLECTION_PORT',
  'GENKIT_REFLECTION_HOST',
  'GENKIT_REFLECTION_ENABLED',
  'GENKIT_REFLECTION_V2_SERVER',
] as const;

interface Reply {
  status: number;
  body: string;
  headers: http.IncomingHttpHeaders;
}

/**
 * One request on a connection of its own that closes with the response, so a
 * server that stops itself while answering is not left waiting on it. A header
 * given as a list goes out once per value.
 */
function request(
  method: 'GET' | 'POST',
  port: number,
  path: string,
  headers: Record<string, string | string[]> = {},
  json?: unknown
): Promise<Reply> {
  const payload = json === undefined ? undefined : JSON.stringify(json);
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        path,
        method,
        agent: false,
        headers: {
          ...(payload === undefined
            ? {}
            : {
                'content-type': 'application/json',
                'content-length': String(Buffer.byteLength(payload)),
              }),
          ...headers,
        },
      },
      (res) => {
        let data = '';
        res.on('data', (chunk) => (data += chunk));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            body: data,
            headers: res.headers,
          })
        );
      }
    );
    req.on('error', reject);
    req.end(payload);
  });
}

describe('extractHostnameFromHostHeader', () => {
  it('reads the hostname with or without a port', () => {
    assert.strictEqual(extractHostnameFromHostHeader('localhost'), 'localhost');
    assert.strictEqual(
      extractHostnameFromHostHeader('LOCALHOST:3100'),
      'localhost'
    );
    assert.strictEqual(
      extractHostnameFromHostHeader(' 127.0.0.1:3100 '),
      '127.0.0.1'
    );
  });

  it('keeps the brackets of an IPv6 literal', () => {
    assert.strictEqual(extractHostnameFromHostHeader('[::1]'), '[::1]');
    assert.strictEqual(extractHostnameFromHostHeader('[::1]:3100'), '[::1]');
  });

  it('returns undefined for an empty or malformed value', () => {
    for (const value of [
      '',
      '   ',
      ':3100',
      'localhost:port',
      'a:b:c',
      '[::1',
      '[::1]3100',
      '[::1]:port',
      'attacker.example@127.0.0.1',
      'attacker.example@localhost:3100',
      'localhost/attacker.example',
      '127.0.0.1?attacker.example',
      '127.0.0.1#attacker.example',
      'localhost\\attacker.example',
      'local host',
      'local\thost:3100',
    ]) {
      assert.strictEqual(
        extractHostnameFromHostHeader(value),
        undefined,
        JSON.stringify(value)
      );
    }
  });
});

describe('isLoopbackHostHeader', () => {
  it('accepts every spelling of loopback', () => {
    for (const value of [
      'localhost',
      'localhost:3100',
      'LocalHost:3100',
      '127.0.0.1',
      '127.0.0.1:3100',
      '127.0.0.2:3100',
      '[::1]',
      '[::1]:3100',
    ]) {
      assert.strictEqual(isLoopbackHostHeader(value), true, value);
    }
  });

  it('refuses everything else', () => {
    for (const value of [
      undefined,
      '',
      'attacker.example',
      'attacker.example:3100',
      '127.0.0.1.attacker.example',
      'localhost.attacker.example:3100',
      '0.0.0.0:3100',
      '192.168.1.10:3100',
      '[2001:db8::1]:3100',
      '[::1',
    ]) {
      assert.strictEqual(isLoopbackHostHeader(value), false, String(value));
    }
  });

  it('refuses a loopback name that sits next to a URL delimiter', () => {
    // Read as a URL, each of these has a loopback host.
    for (const value of [
      'attacker.example@127.0.0.1',
      'attacker.example@127.0.0.1:3100',
      'attacker.example@localhost:3100',
      'localhost/attacker.example',
      '127.0.0.1?attacker.example',
      '127.0.0.1#attacker.example',
      'localhost\\attacker.example',
      'local\thost:3100',
    ]) {
      assert.strictEqual(
        isLoopbackHostHeader(value),
        false,
        JSON.stringify(value)
      );
    }
  });
});

describe('isCrossSiteBrowserRequest', () => {
  const HOST = '127.0.0.1:3100';

  it('refuses cross-site and same-site Fetch Metadata', () => {
    assert.strictEqual(isCrossSiteBrowserRequest('cross-site'), true);
    assert.strictEqual(isCrossSiteBrowserRequest('same-site'), true);
    assert.strictEqual(isCrossSiteBrowserRequest(' Cross-Site '), true);
    assert.strictEqual(
      isCrossSiteBrowserRequest(['same-origin', 'cross-site']),
      true
    );
  });

  it('lets same-origin and user-initiated requests pass', () => {
    assert.strictEqual(isCrossSiteBrowserRequest('same-origin'), false);
    assert.strictEqual(isCrossSiteBrowserRequest('none'), false);
    assert.strictEqual(isCrossSiteBrowserRequest(' Same-Origin '), false);
    assert.strictEqual(isCrossSiteBrowserRequest(['same-origin']), false);
  });

  it('refuses a Sec-Fetch-Site value it does not recognize', () => {
    for (const value of [
      '',
      '   ',
      'cross-origin',
      // Node joins a repeated header into one value.
      'same-origin, cross-site',
      'same-origin, same-origin',
      [],
      ['same-origin', ''],
    ]) {
      assert.strictEqual(
        isCrossSiteBrowserRequest(value),
        true,
        JSON.stringify(value)
      );
    }
    // A matching Origin does not make up for it.
    assert.strictEqual(
      isCrossSiteBrowserRequest('', `http://${HOST}`, HOST),
      true
    );
  });

  it('goes by Fetch Metadata when it is present', () => {
    assert.strictEqual(
      isCrossSiteBrowserRequest(
        'same-origin',
        'https://attacker.example',
        HOST
      ),
      false
    );
    assert.strictEqual(
      isCrossSiteBrowserRequest('cross-site', `http://${HOST}`, HOST),
      true
    );
  });

  it('lets a request with neither header pass', () => {
    assert.strictEqual(isCrossSiteBrowserRequest(undefined), false);
    assert.strictEqual(
      isCrossSiteBrowserRequest(undefined, undefined, HOST),
      false
    );
  });

  it('compares Origin with Host when there is no Fetch Metadata', () => {
    assert.strictEqual(
      isCrossSiteBrowserRequest(undefined, `http://${HOST}`, HOST),
      false
    );
    assert.strictEqual(
      isCrossSiteBrowserRequest(
        undefined,
        'http://LOCALHOST:3100',
        'localhost:3100'
      ),
      false
    );
    for (const origin of [
      'https://attacker.example',
      'http://attacker.example:3100',
      'http://127.0.0.1:4000',
      'http://localhost:3100',
      'null',
      '',
    ]) {
      assert.strictEqual(
        isCrossSiteBrowserRequest(undefined, origin, HOST),
        true,
        JSON.stringify(origin)
      );
    }
  });

  it('refuses an Origin when there is no usable Host to compare it with', () => {
    assert.strictEqual(
      isCrossSiteBrowserRequest(undefined, `http://${HOST}`, undefined),
      true
    );
    assert.strictEqual(
      isCrossSiteBrowserRequest(undefined, `http://${HOST}`, `${HOST}/path`),
      true
    );
  });
});

describe('ReflectionServer request checks', () => {
  let server: ReflectionServer | undefined;
  let saved: Record<string, string | undefined>;

  beforeEach(() => {
    saved = {};
    for (const key of MANAGED_ENV) {
      saved[key] = process.env[key];
      delete process.env[key];
    }
  });

  afterEach(async () => {
    await server?.stop();
    server = undefined;
    for (const key of MANAGED_ENV) {
      if (saved[key] === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = saved[key];
      }
    }
  });

  async function start(): Promise<number> {
    // Port 0 (OS-assigned): the port is bound exactly, so a probed one could
    // be taken by a parallel test file between the probe and the bind.
    process.env.GENKIT_REFLECTION_PORT = '0';
    server = new ReflectionServer(new Registry());
    await server.start();
    return (server as any).server.address().port;
  }

  /** Every route of the server, with a body its handler answers without work. */
  const ROUTES: Array<['GET' | 'POST', string, unknown?]> = [
    ['GET', '/api/__health'],
    ['GET', '/api/actions'],
    ['GET', '/api/values?type=defaultModel'],
    ['GET', '/api/envs'],
    ['POST', '/api/runAction', { key: '/flow/doesNotExist' }],
    ['POST', '/api/cancelAction', {}],
    ['POST', '/api/notify', {}],
  ];

  /** The routes that change something, and what each answers once reached. */
  const MUTATING: Array<[string, unknown, number]> = [
    ['/api/runAction', { key: '/flow/doesNotExist' }, 404],
    ['/api/cancelAction', {}, 400],
    ['/api/notify', {}, 200],
  ];

  describe('Host header, bound to loopback', () => {
    it('refuses a host that is not loopback on every route', async () => {
      const port = await start();
      for (const [method, path, json] of ROUTES) {
        const res = await request(
          method,
          port,
          path,
          { host: `attacker.example:${port}` },
          json
        );
        assert.strictEqual(res.status, 403, `${method} ${path}`);
        assert.strictEqual(res.body, HOST_REFUSED, `${method} ${path}`);
      }
    });

    it('refuses a name that only begins like loopback', async () => {
      const port = await start();
      for (const host of [
        `127.0.0.1.attacker.example:${port}`,
        `localhost.attacker.example:${port}`,
      ]) {
        const res = await request('GET', port, '/api/actions', { host });
        assert.strictEqual(res.status, 403, host);
      }
    });

    it('refuses a loopback name that sits next to a URL delimiter', async () => {
      const port = await start();
      for (const host of [
        `attacker.example@127.0.0.1:${port}`,
        `attacker.example@localhost:${port}`,
        'localhost/attacker.example',
        '127.0.0.1?attacker.example',
        '127.0.0.1#attacker.example',
      ]) {
        const res = await request('GET', port, '/api/actions', { host });
        assert.strictEqual(res.status, 403, host);
        assert.strictEqual(res.body, HOST_REFUSED, host);
      }
    });

    it('accepts every spelling of loopback', async () => {
      const port = await start();
      for (const host of [
        `127.0.0.1:${port}`,
        `127.0.0.2:${port}`,
        `localhost:${port}`,
        `LOCALHOST:${port}`,
        `[::1]:${port}`,
      ]) {
        const res = await request('GET', port, '/api/actions', { host });
        assert.strictEqual(res.status, 200, host);
      }
    });

    it('answers the default request of a local client on every route', async () => {
      const port = await start();
      for (const [method, path, json] of ROUTES) {
        const res = await request(method, port, path, {}, json);
        assert.notStrictEqual(res.status, 403, `${method} ${path}`);
      }
    });
  });

  describe('Host header, bound to another interface', () => {
    it('is not checked', async () => {
      process.env.GENKIT_REFLECTION_HOST = '0.0.0.0';
      const port = await start();
      const res = await request('GET', port, '/api/actions', {
        host: `genkit.internal:${port}`,
      });
      assert.strictEqual(res.status, 200);
    });
  });

  describe('routes that change something', () => {
    it('refuse a request a browser sent from another site or port', async () => {
      const port = await start();
      const refused: Array<Record<string, string>> = [
        { 'sec-fetch-site': 'cross-site' },
        { 'sec-fetch-site': 'same-site' },
        { origin: 'https://attacker.example' },
        { origin: `http://127.0.0.1:${port + 1}` },
        { origin: 'null' },
      ];
      for (const [path, json] of MUTATING) {
        for (const headers of refused) {
          const res = await request('POST', port, path, headers, json);
          const label = `${path} ${JSON.stringify(headers)}`;
          assert.strictEqual(res.status, 403, label);
          assert.strictEqual(res.body, CROSS_SITE_REFUSED, label);
        }
      }
    });

    it('refuse a Sec-Fetch-Site value they do not recognize', async () => {
      const port = await start();
      const refused: Array<Record<string, string | string[]>> = [
        { 'sec-fetch-site': ['same-origin', 'cross-site'] },
        { 'sec-fetch-site': ['cross-site', 'same-origin'] },
        { 'sec-fetch-site': '', origin: 'https://attacker.example' },
        { 'sec-fetch-site': '', origin: `http://127.0.0.1:${port}` },
        { 'sec-fetch-site': 'cross-origin' },
      ];
      for (const [path, json] of MUTATING) {
        for (const headers of refused) {
          const res = await request('POST', port, path, headers, json);
          const label = `${path} ${JSON.stringify(headers)}`;
          assert.strictEqual(res.status, 403, label);
          assert.strictEqual(res.body, CROSS_SITE_REFUSED, label);
        }
      }
    });

    it('reach the handler from a local client and from the same origin', async () => {
      const port = await start();
      const allowed: Array<Record<string, string>> = [
        {},
        { 'sec-fetch-site': 'same-origin' },
        { 'sec-fetch-site': 'none' },
        { origin: `http://127.0.0.1:${port}` },
      ];
      for (const [path, json, status] of MUTATING) {
        for (const headers of allowed) {
          const res = await request('POST', port, path, headers, json);
          assert.strictEqual(
            res.status,
            status,
            `${path} ${JSON.stringify(headers)}`
          );
        }
      }
    });

    it('refuse a cross-site request when bound to another interface too', async () => {
      process.env.GENKIT_REFLECTION_HOST = '0.0.0.0';
      const port = await start();
      const res = await request(
        'POST',
        port,
        '/api/cancelAction',
        { host: `genkit.internal:${port}`, 'sec-fetch-site': 'cross-site' },
        {}
      );
      assert.strictEqual(res.status, 403);
      assert.strictEqual(res.body, CROSS_SITE_REFUSED);
    });
  });

  describe('text replies', () => {
    const MARKUP = '<b>markup</b>';

    function assertPlainText(res: Reply, label: string) {
      assert.match(
        String(res.headers['content-type']),
        /^text\/plain\b/,
        label
      );
      assert.strictEqual(
        res.headers['x-content-type-options'],
        'nosniff',
        label
      );
    }

    it('repeat request input as text, not as a page', async () => {
      const port = await start();
      const values = await request(
        'GET',
        port,
        `/api/values?type=${encodeURIComponent(MARKUP)}`
      );
      assert.strictEqual(values.status, 400);
      assert.ok(values.body.includes(MARKUP), values.body);
      assertPlainText(values, 'values');

      const run = await request(
        'POST',
        port,
        '/api/runAction',
        {},
        { key: MARKUP }
      );
      assert.strictEqual(run.status, 404);
      assert.ok(run.body.includes(MARKUP), run.body);
      assertPlainText(run, 'runAction');
    });

    it('are text/plain wherever the server answers with text', async () => {
      const port = await start();
      const replies: Array<[string, Reply]> = [
        ['health', await request('GET', port, '/api/__health')],
        ['wrong id', await request('GET', port, '/api/__health?id=other')],
        ['values without type', await request('GET', port, '/api/values')],
        ['notify', await request('POST', port, '/api/notify', {}, {})],
        [
          'foreign host',
          await request('GET', port, '/api/actions', {
            host: 'attacker.example',
          }),
        ],
        [
          'cross-site',
          await request(
            'POST',
            port,
            '/api/notify',
            { 'sec-fetch-site': 'cross-site' },
            {}
          ),
        ],
      ];
      for (const [label, res] of replies) {
        assertPlainText(res, label);
      }
    });

    it('carry nosniff on JSON replies as well', async () => {
      const port = await start();
      const res = await request('GET', port, '/api/actions');
      assert.strictEqual(res.status, 200);
      assert.match(String(res.headers['content-type']), /^application\/json\b/);
      assert.strictEqual(res.headers['x-content-type-options'], 'nosniff');
    });
  });

  describe('/api/__quitquitquit in dev', () => {
    async function startDev(): Promise<number> {
      process.env.GENKIT_ENV = 'dev';
      return start();
    }

    async function assertStillServing(port: number) {
      const health = await request('GET', port, '/api/__health');
      assert.strictEqual(health.status, 200);
    }

    it('does not answer GET', async () => {
      const port = await startDev();
      const res = await request('GET', port, '/api/__quitquitquit');
      assert.strictEqual(res.status, 404);
      await assertStillServing(port);
    });

    it('refuses a POST from another site and keeps running', async () => {
      const port = await startDev();
      const refused: Array<Record<string, string>> = [
        { 'sec-fetch-site': 'cross-site' },
        { 'sec-fetch-site': 'same-site' },
        { origin: 'https://attacker.example' },
      ];
      for (const headers of refused) {
        const res = await request('POST', port, '/api/__quitquitquit', headers);
        assert.strictEqual(res.status, 403, JSON.stringify(headers));
        assert.strictEqual(res.body, CROSS_SITE_REFUSED);
      }
      await assertStillServing(port);
    });

    it('refuses a POST under a host that is not loopback and keeps running', async () => {
      const port = await startDev();
      const res = await request('POST', port, '/api/__quitquitquit', {
        host: `attacker.example:${port}`,
      });
      assert.strictEqual(res.status, 403);
      assert.strictEqual(res.body, HOST_REFUSED);
      await assertStillServing(port);
    });

    it('stops the server on a POST from a local client', async () => {
      const port = await startDev();
      const res = await request('POST', port, '/api/__quitquitquit');
      assert.strictEqual(res.status, 200);
      // The handler answers first and stops afterwards.
      const deadline = Date.now() + 5000;
      let refused = false;
      while (!refused && Date.now() < deadline) {
        try {
          await request('GET', port, '/api/__health');
          await new Promise((resolve) => setTimeout(resolve, 20));
        } catch (e) {
          refused = (e as NodeJS.ErrnoException).code === 'ECONNREFUSED';
          if (!refused) {
            throw e;
          }
        }
      }
      assert.strictEqual(refused, true, 'the server kept listening');
    });
  });
});
