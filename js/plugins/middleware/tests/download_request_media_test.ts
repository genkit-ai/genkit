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
import { genkit } from 'genkit';
import type { GenerateRequest } from 'genkit/model';
import { describe, it, mock } from 'node:test';
import { downloadRequestMedia } from '../src/download-request-media.js';

describe('downloadRequestMedia', () => {
  it('downloads HTTP(S) media URLs and inlines them as data URIs', async () => {
    const fetchMock = mock.method(globalThis, 'fetch', async () => {
      return new Response(Buffer.from('png-bytes'), {
        status: 200,
        headers: { 'content-type': 'image/png' },
      });
    });

    try {
      const ai = genkit({});
      let seen: GenerateRequest | undefined;
      const pm = ai.defineModel({ name: 'spyModel' }, async (req) => {
        seen = req;
        return { message: { role: 'model', content: [{ text: 'ok' }] } };
      });

      await ai.generate({
        model: pm,
        prompt: [
          { text: 'describe' },
          { media: { url: 'https://example.com/cat.png' } },
          {
            media: {
              url: 'data:image/jpeg;base64,AAA',
              contentType: 'image/jpeg',
            },
          },
        ],
        use: [downloadRequestMedia()],
      });

      assert.strictEqual(fetchMock.mock.calls.length, 1);
      assert.deepStrictEqual(seen?.messages[0].content, [
        { text: 'describe' },
        {
          media: {
            contentType: 'image/png',
            url: `data:image/png;base64,${Buffer.from('png-bytes').toString('base64')}`,
          },
        },
        {
          media: {
            url: 'data:image/jpeg;base64,AAA',
            contentType: 'image/jpeg',
          },
        },
      ]);
    } finally {
      fetchMock.mock.restore();
    }
  });

  it('skips URLs matching skipHosts', async () => {
    const fetchMock = mock.method(globalThis, 'fetch', async () => {
      throw new Error('should not fetch skipped host');
    });

    try {
      const ai = genkit({});
      let seen: GenerateRequest | undefined;
      const pm = ai.defineModel({ name: 'spyModel' }, async (req) => {
        seen = req;
        return { message: { role: 'model', content: [{ text: 'ok' }] } };
      });

      await ai.generate({
        model: pm,
        prompt: [{ media: { url: 'https://www.youtube.com/watch?v=123' } }],
        use: [downloadRequestMedia({ skipHosts: ['www.youtube.com'] })],
      });

      assert.strictEqual(fetchMock.mock.calls.length, 0);
      assert.deepStrictEqual(seen?.messages[0].content, [
        { media: { url: 'https://www.youtube.com/watch?v=123' } },
      ]);
    } finally {
      fetchMock.mock.restore();
    }
  });

  // readBytesWithLimit has two mutually exclusive paths: an early reject on a
  // declared content-length, and incremental counting of a streamed body.
  async function expectMaxBytesRejection(response: Response) {
    const fetchMock = mock.method(globalThis, 'fetch', async () => response);
    try {
      const ai = genkit({});
      const pm = ai.defineModel({ name: 'spyModel' }, async () => ({
        message: { role: 'model', content: [{ text: 'ok' }] },
      }));

      const res = await ai.generate({
        model: pm,
        prompt: [{ media: { url: 'https://example.com/big.png' } }],
        use: [downloadRequestMedia({ maxBytes: 5 })],
      });
      assert.strictEqual(res.finishReason, 'failed');
      assert.strictEqual(res.error?.status, 'INVALID_ARGUMENT');
      assert.ok(res.error?.message.includes('exceeds maxBytes limit'));
    } finally {
      fetchMock.mock.restore();
    }
  }

  it('enforces maxBytes on content-length and cancels the body', async () => {
    let cancelled = false;
    let pulled = false;
    // highWaterMark 0: pull only runs if the middleware actually reads.
    const body = new ReadableStream<Uint8Array>(
      {
        pull(controller) {
          pulled = true;
          controller.enqueue(new Uint8Array(10));
          controller.close();
        },
        cancel() {
          cancelled = true;
        },
      },
      { highWaterMark: 0 }
    );

    await expectMaxBytesRejection(
      new Response(body, {
        status: 200,
        headers: { 'content-type': 'image/png', 'content-length': '10' },
      })
    );
    assert.strictEqual(cancelled, true);
    assert.strictEqual(pulled, false);
  });

  it('enforces maxBytes on a streamed body without content-length', async () => {
    let cancelled = false;
    let chunksPulled = 0;
    // An endless stream of 3-byte chunks: only stopping at the limit (5) lets
    // this test finish. highWaterMark 0 keeps the stream from pulling ahead.
    const body = new ReadableStream<Uint8Array>(
      {
        pull(controller) {
          chunksPulled++;
          controller.enqueue(new Uint8Array(3));
        },
        cancel() {
          cancelled = true;
        },
      },
      { highWaterMark: 0 }
    );

    const response = new Response(body, {
      status: 200,
      headers: { 'content-type': 'image/png' },
    });
    assert.strictEqual(response.headers.get('content-length'), null);
    await expectMaxBytesRejection(response);
    assert.strictEqual(cancelled, true);
    assert.strictEqual(chunksPulled, 2);
  });

  it('enforces maxBytes when response.body is null', async () => {
    const fetchMock = mock.method(globalThis, 'fetch', async () => {
      const res = new Response(Buffer.from('0123456789'), {
        status: 200,
        headers: { 'content-type': 'image/png' },
      });
      Object.defineProperty(res, 'body', { value: null });
      return res;
    });

    try {
      const ai = genkit({});
      const pm = ai.defineModel({ name: 'spyModel' }, async () => ({
        message: { role: 'model', content: [{ text: 'ok' }] },
      }));

      const res = await ai.generate({
        model: pm,
        prompt: [{ media: { url: 'https://example.com/nullbody.png' } }],
        use: [downloadRequestMedia({ maxBytes: 5 })],
      });
      assert.strictEqual(res.finishReason, 'failed');
      assert.strictEqual(res.error?.status, 'INVALID_ARGUMENT');
      assert.ok(res.error?.message.includes('exceeds maxBytes limit'));
    } finally {
      fetchMock.mock.restore();
    }
  });

  it('reports error on non-2xx HTTP status', async () => {
    const fetchMock = mock.method(globalThis, 'fetch', async () => {
      return new Response('not found', { status: 404 });
    });

    try {
      const ai = genkit({});
      const pm = ai.defineModel({ name: 'spyModel' }, async () => ({
        message: { role: 'model', content: [{ text: 'ok' }] },
      }));

      const res = await ai.generate({
        model: pm,
        prompt: [{ media: { url: 'https://example.com/missing.png' } }],
        use: [downloadRequestMedia()],
      });
      assert.strictEqual(res.finishReason, 'failed');
      assert.match(res.error?.message ?? '', /HTTP error downloading media/);
    } finally {
      fetchMock.mock.restore();
    }
  });

  // Runs one request whose media download fails and returns the error message.
  async function failureMessage(
    response: Response,
    url: string,
    maxBytes?: number
  ): Promise<string> {
    const fetchMock = mock.method(globalThis, 'fetch', async () => response);
    try {
      const ai = genkit({});
      const pm = ai.defineModel({ name: 'spyModel' }, async () => ({
        message: { role: 'model', content: [{ text: 'ok' }] },
      }));

      const res = await ai.generate({
        model: pm,
        prompt: [{ media: { url } }],
        use: [downloadRequestMedia({ maxBytes })],
      });
      assert.strictEqual(res.finishReason, 'failed');
      return res.error?.message ?? '';
    } finally {
      fetchMock.mock.restore();
    }
  }

  it('reports the status of a non-2xx reply without reading its body', async () => {
    let cancelled = false;
    let pulled = false;
    // highWaterMark 0: pull only runs if the middleware actually reads.
    const body = new ReadableStream<Uint8Array>(
      {
        pull(controller) {
          pulled = true;
          controller.enqueue(new TextEncoder().encode('reply-body-marker'));
          controller.close();
        },
        cancel() {
          cancelled = true;
        },
      },
      { highWaterMark: 0 }
    );

    const message = await failureMessage(
      new Response(body, { status: 503, statusText: 'Service Unavailable' }),
      'https://example.com/missing.png',
      5
    );
    assert.match(message, /HTTP error downloading media/);
    assert.match(message, /503 Service Unavailable/);
    assert.ok(!message.includes('reply-body-marker'));
    assert.strictEqual(pulled, false);
    assert.strictEqual(cancelled, true);
  });

  describe('URLs in error messages', () => {
    const signedUrl =
      'https://user:pass-marker@example.com/bucket/cat.png?X-Signature=sig-marker#frag-marker';

    function assertRedacted(message: string) {
      assert.ok(message.includes("'https://example.com/bucket/cat.png'"));
      for (const secret of ['sig-marker', 'pass-marker', 'frag-marker']) {
        assert.ok(!message.includes(secret), `${secret} in: ${message}`);
      }
    }

    it('names host and path only for a non-2xx reply', async () => {
      assertRedacted(
        await failureMessage(new Response('gone', { status: 410 }), signedUrl)
      );
    });

    it('names host and path only when content-length exceeds maxBytes', async () => {
      const message = await failureMessage(
        new Response(Buffer.from('0123456789'), {
          status: 200,
          headers: { 'content-type': 'image/png', 'content-length': '10' },
        }),
        signedUrl,
        5
      );
      assert.match(message, /exceeds maxBytes limit/);
      assertRedacted(message);
    });

    it('names host and path only when a streamed body exceeds maxBytes', async () => {
      const body = new ReadableStream<Uint8Array>({
        pull(controller) {
          controller.enqueue(new Uint8Array(10));
          controller.close();
        },
      });
      const message = await failureMessage(
        new Response(body, {
          status: 200,
          headers: { 'content-type': 'image/png' },
        }),
        signedUrl,
        5
      );
      assert.match(message, /exceeds maxBytes limit/);
      assertRedacted(message);
    });

    it('names host and path only when response.body is null', async () => {
      const res = new Response(Buffer.from('0123456789'), {
        status: 200,
        headers: { 'content-type': 'image/png' },
      });
      Object.defineProperty(res, 'body', { value: null });
      const message = await failureMessage(res, signedUrl, 5);
      assert.match(message, /exceeds maxBytes limit/);
      assertRedacted(message);
    });
  });
});
