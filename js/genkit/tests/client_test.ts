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
import {
  GenkitError,
  runFlow,
  streamFlow,
  type StatusName,
} from '../src/client/index.js';
import { GenkitError as GenkitErrorFromGenkit } from '../src/index.js';

/** A Response streaming `body`, one network chunk per string. */
function streamResponse(body: string | string[]): Response {
  const encoder = new TextEncoder();
  const parts = typeof body === 'string' ? [body] : body;
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const part of parts) controller.enqueue(encoder.encode(part));
        controller.close();
      },
    }),
    { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
  );
}

function jsonResponse(obj: unknown, status = 200): Response {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/** Asserts `promise` rejects with a GenkitError with the given fields. */
async function assertGenkitError(
  promise: Promise<unknown>,
  expected: {
    status: StatusName;
    message: string;
    detail?: string;
    httpStatus?: number;
  }
): Promise<GenkitError> {
  let caught: unknown;
  try {
    await promise;
  } catch (e) {
    caught = e;
  }
  assert.ok(caught instanceof GenkitError, `not a GenkitError: ${caught}`);
  assert.equal(caught.status, expected.status);
  assert.equal(caught.originalMessage, expected.message);
  assert.equal(caught.message, `${expected.status}: ${expected.message}`);
  if ('detail' in expected) assert.equal(caught.detail, expected.detail);
  if ('httpStatus' in expected) {
    assert.equal(caught.responseMetadata?.httpStatus, expected.httpStatus);
  }
  return caught;
}

/**
 * Drains `stream`, settling once it ends. Started before awaiting `output`
 * so the stream's rejection is observed as it happens.
 */
function drain(stream: AsyncIterable<unknown>): Promise<void> {
  const drained = (async () => {
    for await (const _ of stream) {
      // discard
    }
  })();
  drained.catch(() => {});
  return drained;
}

describe('client errors', () => {
  let originalFetch: typeof globalThis.fetch;
  let respond: () => Response;

  beforeEach(() => {
    originalFetch = globalThis.fetch;
    globalThis.fetch = async () => respond();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  describe('runFlow', () => {
    it('throws the status and message of a non-200 Genkit error', async () => {
      // FAILED_PRECONDITION is sent as 400, like INVALID_ARGUMENT: the status
      // must come from the body.
      const body = JSON.stringify({
        status: 'FAILED_PRECONDITION',
        message: 'Not ready yet',
        details: { reason: 'x' },
      });
      respond = () => new Response(body, { status: 400 });
      await assertGenkitError(runFlow({ url: '/flow', input: 1 }), {
        status: 'FAILED_PRECONDITION',
        message: 'Not ready yet',
        detail: body,
        httpStatus: 400,
      });
    });

    it('reads wrapped error bodies on non-200', async () => {
      respond = () =>
        jsonResponse(
          { error: { status: 'UNAUTHENTICATED', message: 'bad token' } },
          401
        );
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'UNAUTHENTICATED',
        message: 'bad token',
      });
      respond = () => jsonResponse({ error: 'rate limited' }, 429);
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'RESOURCE_EXHAUSTED',
        message: 'rate limited',
      });
    });

    it('falls back to the HTTP status for an unknown status name', async () => {
      respond = () =>
        jsonResponse({ status: 'INVALID ARGUMENT', message: 'no body' }, 400);
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'INVALID_ARGUMENT',
        message: 'no body',
      });
    });

    it('maps a non-JSON body from its HTTP status and keeps it in detail', async () => {
      respond = () => new Response('Unauthorized', { status: 401 });
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'UNAUTHENTICATED',
        message: 'Unauthorized',
        detail: 'Unauthorized',
        httpStatus: 401,
      });

      const page = '<html><body>Bad gateway</body></html>';
      respond = () => new Response(page, { status: 502 });
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'UNAVAILABLE',
        message: 'Server returned HTTP 502.',
        detail: page,
        httpStatus: 502,
      });
    });

    it('throws a 200 {error} body', async () => {
      respond = () =>
        jsonResponse({
          error: { status: 'NOT_FOUND', message: 'no such thing' },
        });
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'NOT_FOUND',
        message: 'no such thing',
      });
      respond = () => jsonResponse({ error: 'it broke' });
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'UNKNOWN',
        message: 'it broke',
      });
    });

    it('returns a result that has an error field', async () => {
      respond = () => jsonResponse({ result: { error: 'just data' } });
      assert.deepEqual(await runFlow({ url: '/flow' }), {
        error: 'just data',
      });
    });

    it('throws the same class genkit exports', async () => {
      respond = () => jsonResponse({ status: 'INTERNAL', message: 'x' }, 500);
      await assert.rejects(
        runFlow({ url: '/flow' }),
        (e) => e instanceof GenkitErrorFromGenkit
      );
    });

    it('rejects a top-level array as an unknown response format', async () => {
      respond = () => jsonResponse([]);
      await assertGenkitError(runFlow({ url: '/flow' }), {
        status: 'UNKNOWN',
        message: 'Unknown response format.',
        detail: '[]',
      });
    });
  });

  describe('streamFlow', () => {
    async function collect(body: string | string[]) {
      respond = () => streamResponse(body);
      const res = streamFlow({ url: '/flow' });
      const chunks: unknown[] = [];
      const done = (async () => {
        for await (const c of res.stream) chunks.push(c);
      })();
      // Marks `done` handled while the test awaits `output` first.
      done.catch(() => {});
      return { chunks, output: res.output, done };
    }

    const errorForms: Array<[string, string]> = [
      [
        'data: {"error": {...}}',
        'data: {"error":{"status":"FAILED_PRECONDITION","message":"nope"}}\n\n',
      ],
      [
        'legacy error: {"error": {...}}',
        'error: {"error":{"status":"FAILED_PRECONDITION","message":"nope"}}\n\n',
      ],
      [
        'legacy unwrapped error: {status, message}',
        'error: {"status":"FAILED_PRECONDITION","message":"nope"}\n\n',
      ],
    ];
    for (const [name, frame] of errorForms) {
      it(`throws a ${name} frame`, async () => {
        const { chunks, output, done } = await collect(
          `data: {"message":"partial"}\n\n${frame}`
        );
        const err = await assertGenkitError(output, {
          status: 'FAILED_PRECONDITION',
          message: 'nope',
        });
        await assert.rejects(done, (e) => e === err);
        assert.deepEqual(chunks, ['partial']);
      });
    }

    it('uses a generic message for an error frame without status or message', async () => {
      const { output, done } = await collect('error: {"oops":true}\n\n');
      await assertGenkitError(output, {
        status: 'UNKNOWN',
        message: 'Unknown streaming error.',
        detail: '{"oops":true}',
      });
      await assert.rejects(done);
    });

    it('treats an error field inside chunks and results as data', async () => {
      const { chunks, output, done } = await collect(
        'data: {"message":{"error":"in chunk"}}\n\n' +
          'data: {"result":{"error":{"status":"INTERNAL","message":"x"}}}\n\n'
      );
      assert.deepEqual(await output, {
        error: { status: 'INTERNAL', message: 'x' },
      });
      await done;
      assert.deepEqual(chunks, [{ error: 'in chunk' }]);
    });

    it('parses frames by field name', async () => {
      // No space after the colon, a comment line, and a multi-line data
      // field are all valid SSE.
      const { chunks, output, done } = await collect(
        ': keep-alive\n\n' +
          'data:{"message":1}\n\n' +
          'event: x\ndata: {"message":\ndata: 2}\n\n' +
          'data: {"result":"ok"}\n\n'
      );
      assert.equal(await output, 'ok');
      await done;
      assert.deepEqual(chunks, [1, 2]);
    });

    it('splits CRLF-delimited frames, also across chunk boundaries', async () => {
      const { chunks, output, done } = await collect([
        'data: {"message":1}\r\n\r\ndata: {"mess',
        'age":2}\r\n',
        '\r',
        '\ndata: {"result":"ok"}\r\n\r\n',
      ]);
      assert.equal(await output, 'ok');
      await done;
      assert.deepEqual(chunks, [1, 2]);
    });

    it('fails a stream that ends without a result', async () => {
      const { output, done } = await collect('data: {"message":1}\n\n');
      await assertGenkitError(output, {
        status: 'UNAVAILABLE',
        message: 'Stream ended without a result.',
      });
      await assert.rejects(done);
    });

    it('throws the status of a non-200 response', async () => {
      respond = () =>
        jsonResponse({ status: 'UNAUTHENTICATED', message: 'bad token' }, 401);
      const res = streamFlow({ url: '/flow' });
      const drained = drain(res.stream);
      await assertGenkitError(res.output, {
        status: 'UNAUTHENTICATED',
        message: 'bad token',
        httpStatus: 401,
      });
      await assert.rejects(drained);
    });

    it('reads an SSE-framed error body on non-200', async () => {
      // `@genkit-ai/next` answers a failed context provider this way.
      const body =
        'error: {"status":"FAILED_PRECONDITION","message":"no session"}\n\nEND';
      respond = () => new Response(body, { status: 400 });
      const res = streamFlow({ url: '/flow' });
      const drained = drain(res.stream);
      await assertGenkitError(res.output, {
        status: 'FAILED_PRECONDITION',
        message: 'no session',
        detail: body,
        httpStatus: 400,
      });
      await assert.rejects(drained);
    });

    it('throws NOT_FOUND when resubscribing to a missing stream (204)', async () => {
      respond = () => new Response(null, { status: 204 });
      const res = streamFlow({ url: '/flow', streamId: 'gone' });
      const drained = drain(res.stream);
      await assertGenkitError(res.output, {
        status: 'NOT_FOUND',
        message: 'Stream not found.',
      });
      await assert.rejects(drained);
    });
  });
});
