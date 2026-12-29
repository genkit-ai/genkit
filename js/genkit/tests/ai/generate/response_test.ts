/**
 * Copyright 2024 Google LLC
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
import { describe, it } from 'node:test';
import {
  GenerateResponse,
  GenerationAbortedError,
  GenerationBlockedError,
  GenerationResponseError,
} from '../../../src/ai/generate.js';
import { setResponseError } from '../../../src/ai/generate/errors.js';
import { Message } from '../../../src/ai/message.js';
import type {
  GenerateRequest,
  GenerateResponseData,
} from '../../../src/ai/model.js';
import { GenkitError, z } from '../../../src/core/index.js';
import { toJsonSchema } from '../../../src/core/schema.js';

describe('GenerateResponse', () => {
  describe('#toJSON()', () => {
    const testCases = [
      {
        should: 'serialize correctly when raw is undefined',
        responseData: {
          message: {
            role: 'model',
            content: [{ text: '{"name": "Bob"}' }],
          },
          finishReason: 'stop',
          finishMessage: '',
          usage: {},
          // No 'raw' property
        },
        expectedOutput: {
          message: { content: [{ text: '{"name": "Bob"}' }], role: 'model' },
          finishReason: 'stop',
          usage: {},
        },
      },
      {
        should: 'keep the raw provider response',
        responseData: {
          message: { role: 'model', content: [{ text: 'hi' }] },
          finishReason: 'stop',
          usage: {},
          raw: { id: 'resp-1', candidates: [{ index: 0 }] },
        },
        expectedOutput: {
          message: { content: [{ text: 'hi' }], role: 'model' },
          finishReason: 'stop',
          usage: {},
          raw: { id: 'resp-1', candidates: [{ index: 0 }] },
        },
      },
      {
        should: 'keep the response metadata',
        responseData: {
          message: { role: 'model', content: [{ text: 'hi' }] },
          finishReason: 'stop',
          usage: {},
          metadata: { myMiddlewareStats: { calls: 2 } },
        },
        expectedOutput: {
          message: { content: [{ text: 'hi' }], role: 'model' },
          finishReason: 'stop',
          usage: {},
          metadata: { myMiddlewareStats: { calls: 2 } },
        },
      },
    ];

    for (const test of testCases) {
      it(test.should, () => {
        const response = new GenerateResponse(
          test.responseData as GenerateResponseData
        );
        assert.deepStrictEqual(response.toJSON(), test.expectedOutput);
      });
    }
  });

  describe('#output()', () => {
    const testCases = [
      {
        should: 'return structured data from the data part',
        responseData: {
          message: new Message({
            role: 'model',
            content: [{ data: { name: 'Alice', age: 30 } }],
          }),
          finishReason: 'stop',
          finishMessage: '',
          usage: {},
        },
        expectedOutput: { name: 'Alice', age: 30 },
      },
      {
        should: 'parse JSON from text when the data part is absent',
        responseData: {
          message: new Message({
            role: 'model',
            content: [{ text: '{"name": "Bob"}' }],
          }),
          finishReason: 'stop',
          finishMessage: '',
          usage: {},
        },
        expectedOutput: { name: 'Bob' },
      },
      ...[0, false, ''].map((value) => ({
        should: `return a falsy data part (${JSON.stringify(value)})`,
        responseData: {
          message: new Message({ role: 'model', content: [{ data: value }] }),
          finishReason: 'stop',
          finishMessage: '',
          usage: {},
        },
        expectedOutput: value,
      })),
    ];

    for (const test of testCases) {
      it(test.should, () => {
        const response = new GenerateResponse(
          test.responseData as GenerateResponseData
        );
        assert.deepStrictEqual(response.output, test.expectedOutput);
      });
    }

    it('returns null when error is set', () => {
      const response = new GenerateResponse({
        message: { role: 'model', content: [{ text: '{"name": 42}' }] },
        finishReason: 'stop',
        error: { status: 'INVALID_ARGUMENT', message: 'schema mismatch' },
      });
      assert.strictEqual(response.output, null);
      assert.strictEqual(response.text, '{"name": 42}');
    });

    it('returns null when finishReason is blocked or failed', () => {
      const blocked = new GenerateResponse({
        message: { role: 'model', content: [{ text: '{"name": "Bob"}' }] },
        finishReason: 'blocked',
      });
      assert.strictEqual(blocked.output, null);

      const failed = new GenerateResponse({
        message: { role: 'model', content: [{ text: '{"name": "Bob"}' }] },
        finishReason: 'failed',
      });
      assert.strictEqual(failed.output, null);
    });
  });

  describe('#throwIfError()', () => {
    it('returns this when there is no error', () => {
      const response = new GenerateResponse({
        message: { role: 'model', content: [{ text: 'ok' }] },
        finishReason: 'stop',
      });
      assert.strictEqual(response.throwIfError(), response);
    });

    it('throws GenerationResponseError with status and details', () => {
      const response = new GenerateResponse({
        finishReason: 'failed',
        finishMessage: 'model melted',
        error: {
          status: 'UNAVAILABLE',
          message: 'model melted',
          details: { provider: 'x' },
        },
      });
      assert.throws(
        () => response.throwIfError(),
        (err: unknown) => {
          assert.ok(err instanceof GenerationResponseError);
          assert.ok(!(err instanceof GenerationAbortedError));
          assert.ok(!(err instanceof GenerationBlockedError));
          assert.strictEqual(err.status, 'UNAVAILABLE');
          assert.strictEqual(err.originalMessage, 'model melted');
          assert.strictEqual(err.detail.response, response);
          assert.strictEqual(err.detail.provider, 'x');
          return true;
        }
      );
    });

    it('throws GenerationBlockedError when blocked', () => {
      const response = new GenerateResponse({
        finishReason: 'blocked',
        finishMessage: 'safety',
        error: { status: 'FAILED_PRECONDITION', message: 'blocked: safety' },
      });
      assert.throws(
        () => response.throwIfError(),
        (err: unknown) =>
          err instanceof GenerationBlockedError &&
          err.status === 'FAILED_PRECONDITION' &&
          err.detail.response === response
      );
    });

    it('throws GenerationAbortedError when aborted', () => {
      const response = new GenerateResponse({
        finishReason: 'aborted',
        finishMessage: 'stopped',
        error: { status: 'CANCELLED', message: 'stopped' },
      });
      assert.throws(
        () => response.throwIfError(),
        (err: unknown) =>
          err instanceof GenerationAbortedError &&
          err.status === 'CANCELLED' &&
          err.detail.response === response
      );
    });

    it('throws the same instance exposed on error', () => {
      const response = new GenerateResponse({
        finishReason: 'failed',
        error: { status: 'UNAVAILABLE', message: 'model melted' },
      });
      const err = response.error;
      assert.ok(err instanceof GenerationResponseError);
      assert.strictEqual(response.error, err);
      assert.throws(
        () => response.throwIfError(),
        (thrown: unknown) => thrown === err
      );
    });

    it('accepts assigning a GenerationResponseError or clearing error', () => {
      const response = new GenerateResponse({ finishReason: 'failed' });
      const custom = new GenerationBlockedError(
        response,
        'policy violation',
        'PERMISSION_DENIED',
        { rule: 'r1' }
      );
      response.error = custom;
      assert.strictEqual(response.error, custom);
      assert.strictEqual(response.output, null);
      assert.deepStrictEqual(response.toJSON().error, {
        status: 'PERMISSION_DENIED',
        message: 'policy violation',
        details: { rule: 'r1' },
      });

      response.error = undefined;
      assert.strictEqual(response.error, undefined);
      assert.strictEqual('error' in response.toJSON(), false);
    });

    it('strips request and response payloads when assigning a GenerationResponseError', () => {
      const response = new GenerateResponse({ finishReason: 'aborted' });
      response.error = new GenerationAbortedError(
        response,
        'max turns',
        'ABORTED',
        {
          request: { messages: [{ role: 'user', content: [{ text: 'hi' }] }] },
          turns: 5,
        }
      );
      assert.deepStrictEqual(response.toJSON().error, {
        status: 'ABORTED',
        message: 'max turns',
        details: { turns: 5 },
      });

      const empty = new GenerationResponseError(response, 'bare', 'INTERNAL');
      (empty as { detail?: unknown }).detail = undefined;
      response.error = empty;
      assert.deepStrictEqual(response.toJSON().error, {
        status: 'INTERNAL',
        message: 'bare',
      });
    });

    it('clears the recorded cause when overwriting or clearing error', () => {
      const response = new GenerateResponse({ finishReason: 'failed' });
      const original = new GenkitError({
        status: 'UNAVAILABLE',
        message: 'upstream secret',
        publicMessage: 'try again',
        source: 'provider',
        detail: { internal: true },
      });
      setResponseError(response, original);
      assert.strictEqual(response.error?.cause, original);

      response.error = { status: 'NOT_FOUND', message: 'missing' };
      const replaced = response.error;
      assert.ok(replaced);
      assert.strictEqual(replaced.cause, undefined);
      assert.strictEqual(replaced.publicMessage, undefined);
      assert.strictEqual(replaced.source, undefined);
      assert.strictEqual(replaced.detail.internal, undefined);
    });

    it('falls back to INTERNAL for unrecognized error statuses and preserves non-object details', () => {
      const response = new GenerateResponse({
        finishReason: 'failed',
        error: {
          status: 'NOT_A_STATUS',
          message: 'weird',
          details: ['a', 'b'],
        },
      });
      assert.throws(
        () => response.throwIfError(),
        (err: unknown) =>
          err instanceof GenerationResponseError &&
          err.status === 'INTERNAL' &&
          err.originalMessage === 'weird' &&
          Array.isArray(err.detail.details) &&
          err.detail.details[0] === 'a'
      );
    });
  });

  describe('#assertValidSchema() with a falsy scalar', () => {
    it('accepts 0 for a number schema', () => {
      const response = new GenerateResponse({
        message: { role: 'model', content: [{ data: 0 }] },
        finishReason: 'stop',
      });
      response.assertValidSchema({
        messages: [],
        output: { schema: toJsonSchema({ schema: z.number() }) },
      } as GenerateRequest);
    });

    it('accepts false for a boolean schema', () => {
      const response = new GenerateResponse({
        message: { role: 'model', content: [{ data: false }] },
        finishReason: 'stop',
      });
      assert.strictEqual(response.data, false);
      response.assertValidSchema({
        messages: [],
        output: { schema: toJsonSchema({ schema: z.boolean() }) },
      } as GenerateRequest);
    });
  });

  describe('#assertValid()', () => {
    it('throws GenerationBlockedError if finishReason is blocked', () => {
      const response = new GenerateResponse({
        finishReason: 'blocked',
        finishMessage: 'Content was blocked',
      });

      assert.throws(
        () => {
          response.assertValid();
        },
        (err: unknown) => {
          return err instanceof GenerationBlockedError;
        }
      );
    });

    it('throws GenerationResponseError if no message is generated', () => {
      const response = new GenerateResponse({
        finishReason: 'length',
        finishMessage: 'Reached max tokens',
      });

      assert.throws(
        () => {
          response.assertValid();
        },
        (err: unknown) => {
          return err instanceof GenerationResponseError;
        }
      );
    });

    it('throws error if output does not conform to schema', () => {
      const schema = z.object({
        name: z.string(),
        age: z.number(),
      });

      const response = new GenerateResponse({
        message: {
          role: 'model',
          content: [{ text: '{"name": "John", "age": "30"}' }],
        },
        finishReason: 'stop',
      });

      const request: GenerateRequest = {
        messages: [],
        output: {
          schema: toJsonSchema({ schema }),
        },
      };

      assert.throws(
        () => {
          response.assertValidSchema(request);
        },
        (err: unknown) => {
          return (
            err instanceof Error && err.message.includes('Expected "number"')
          );
        }
      );
    });

    it('does not throw if output conforms to schema', () => {
      const schema = z.object({
        name: z.string(),
        age: z.number(),
      });

      const response = new GenerateResponse({
        message: {
          role: 'model',
          content: [{ text: '{"name": "John", "age": 30}' }],
        },
        finishReason: 'stop',
      });

      const request: GenerateRequest = {
        messages: [],
        output: {
          schema: toJsonSchema({ schema }),
        },
      };

      assert.doesNotThrow(() => {
        response.assertValidSchema(request);
      });
    });

    it('still fails validation for invalid JSON on a nullable schema when error is set', () => {
      const schema = z.object({ a: z.number() }).nullable();
      const request: GenerateRequest = {
        messages: [],
        output: { schema: toJsonSchema({ schema }) },
      };
      const response = new GenerateResponse(
        {
          message: {
            role: 'model',
            content: [{ text: '{"a": "not a number"}' }],
          },
          finishReason: 'stop',
          error: { status: 'INVALID_ARGUMENT', message: 'schema mismatch' },
        },
        { request }
      );

      assert.strictEqual(response.output, null);
      assert.throws(() => response.assertValidSchema());
      assert.strictEqual(response.isValid(), false);
    });

    it('keeps a valid JSON reply valid when a model wrote error on it', () => {
      const schema = z.object({ a: z.number() });
      const request: GenerateRequest = {
        messages: [],
        output: { schema: toJsonSchema({ schema }) },
      };
      const response = new GenerateResponse(
        {
          message: {
            role: 'model',
            content: [{ text: '{"a": 1}' }],
          },
          finishReason: 'stop',
          error: { status: 'RATE_LIMITED', message: 'slow down' },
        },
        { request }
      );

      assert.strictEqual(response.output, null);
      assert.doesNotThrow(() => response.assertValidSchema());
      assert.strictEqual(response.isValid(), true);
    });
  });

  describe('#toolRequests()', () => {
    it('returns empty array if no tools requests found', () => {
      const response = new GenerateResponse({
        message: new Message({
          role: 'model',
          content: [{ text: '{"abc":"123"}' }],
        }),
        finishReason: 'stop',
      });
      assert.deepStrictEqual(response.toolRequests, []);
    });
    it('returns tool call if present', () => {
      const toolCall = {
        toolRequest: {
          name: 'foo',
          ref: 'abc',
          input: 'banana',
        },
      };
      const response = new GenerateResponse({
        message: new Message({
          role: 'model',
          content: [toolCall],
        }),
        finishReason: 'stop',
      });
      assert.deepStrictEqual(response.toolRequests, [toolCall]);
    });
    it('returns all tool calls', () => {
      const toolCall1 = {
        toolRequest: {
          name: 'foo',
          ref: 'abc',
          input: 'banana',
        },
      };
      const toolCall2 = {
        toolRequest: {
          name: 'bar',
          ref: 'bcd',
          input: 'apple',
        },
      };
      const response = new GenerateResponse({
        message: new Message({
          role: 'model',
          content: [toolCall1, toolCall2],
        }),
        finishReason: 'stop',
      });
      assert.deepStrictEqual(response.toolRequests, [toolCall1, toolCall2]);
    });
  });

  it('returns metadata for output conformance', () => {
    const request: GenerateRequest = {
      messages: [],
      output: {
        constrained: true,
        format: 'json',
        contentType: 'application/json',
        schema: toJsonSchema({
          schema: z.object({
            name: z.string(),
            age: z.number(),
          }),
        }),
      },
    };

    const response = new GenerateResponse(
      {
        message: {
          role: 'model',
          content: [{ text: '{"name": "John", "age": "30"}' }],
        },
        finishReason: 'stop',
      },
      {
        request,
      }
    );

    assert.deepEqual(response.message?.metadata, {
      generate: {
        output: { contentType: 'application/json', format: 'json' },
      },
    });
  });
});

describe('GenerateResponse partials', () => {
  const request: GenerateRequest = {
    messages: [
      { role: 'user', content: [{ text: 'hi' }] },
      { role: 'model', content: [{ toolRequest: { name: 't', input: {} } }] },
      { role: 'tool', content: [{ toolResponse: { name: 't', output: 1 } }] },
    ],
  };

  it('returns the request messages as history when there is no message', () => {
    const response = new GenerateResponse(
      { finishReason: 'failed', finishMessage: 'model melted' },
      { request }
    );
    assert.deepStrictEqual(response.messages, request.messages);
    assert.notStrictEqual(response.messages, request.messages);
  });

  it('still requires a request to build history', () => {
    const response = new GenerateResponse({ finishReason: 'failed' });
    assert.throws(() => response.messages, /without request reference/);
  });

  it('round-trips the classified error through toJSON', () => {
    const error = { status: 'UNAVAILABLE', message: 'model melted' };
    const response = new GenerateResponse({
      finishReason: 'failed',
      finishMessage: 'model melted',
      error,
    });
    assert.ok(response.error instanceof GenerationResponseError);
    assert.strictEqual(response.error.status, 'UNAVAILABLE');
    assert.strictEqual(response.error.originalMessage, 'model melted');
    assert.strictEqual(response.error.message, 'UNAVAILABLE: model melted');
    assert.deepStrictEqual(response.toJSON().error, error);
    assert.strictEqual(
      'error' in new GenerateResponse({ finishReason: 'stop' }).toJSON(),
      false
    );
  });

  it('leaves the response unchanged after assertValid rejects it', () => {
    // The loop stamps `error` on a response it rejects; the validator itself
    // only reports, so a caller asking about a response does not change it.
    const blocked = new GenerateResponse({
      finishReason: 'blocked',
      finishMessage: 'unsafe',
    });
    assert.throws(() => blocked.assertValid(), GenerationBlockedError);
    assert.strictEqual(blocked.error, undefined);

    const empty = new GenerateResponse({ finishReason: 'length' });
    assert.throws(() => empty.assertValid(), GenerationResponseError);
    assert.strictEqual(empty.error, undefined);
  });

  it('leaves the response unchanged after isValid', () => {
    const blocked = new GenerateResponse({ finishReason: 'blocked' });
    assert.strictEqual(blocked.isValid(), false);
    assert.strictEqual(blocked.error, undefined);
    assert.strictEqual('error' in blocked.toJSON(), false);
  });
});

describe('GenerationResponseError', () => {
  const partial = new GenerateResponse(
    {
      finishReason: 'failed',
      finishMessage: 'model melted',
      error: { status: 'UNAVAILABLE', message: 'model melted' },
    },
    {
      request: { messages: [{ role: 'user', content: [{ text: 'secret' }] }] },
    }
  );

  it('keeps the response in-process and off the wire', () => {
    const err = new GenerationResponseError(
      partial,
      'model melted',
      'UNAVAILABLE',
      { attempt: 2 }
    );
    assert.strictEqual(err.detail.response, partial);
    assert.strictEqual(err.detail.attempt, 2);
    assert.deepStrictEqual(err.toJSON(), {
      status: 'UNAVAILABLE',
      message: 'model melted',
      details: {
        attempt: 2,
        finishReason: 'failed',
        finishMessage: 'model melted',
      },
    });
    assert.strictEqual(JSON.stringify(err).includes('secret'), false);
  });

  it('wraps a cause losslessly', () => {
    const cause = new GenkitError({
      status: 'UNAVAILABLE',
      message: 'model melted',
      detail: { provider: 'x' },
      source: 'provider',
      responseMetadata: { retryAfterMs: 5 },
    });
    const err = new GenerationResponseError(
      partial,
      'model melted',
      'UNAVAILABLE',
      undefined,
      { cause }
    );
    assert.strictEqual(err.cause, cause);
    assert.strictEqual(err.detail.provider, 'x');
    assert.strictEqual(err.source, 'provider');
    assert.strictEqual(err.responseMetadata?.retryAfterMs, 5);
    assert.strictEqual(err.message, 'provider: UNAVAILABLE: model melted');
  });

  it('sends the public message when the cause text is not for a client', () => {
    const err = new GenerationResponseError(
      partial,
      'db password rejected',
      'INTERNAL',
      undefined,
      {
        cause: new Error('db password rejected'),
        publicMessage: 'generation failed',
      }
    );
    assert.strictEqual(err.toJSON().message, 'generation failed');
    assert.strictEqual(err.originalMessage, 'db password rejected');
  });

  it('is the base of GenerationAbortedError and GenerationBlockedError', () => {
    assert.ok(
      new GenerationAbortedError(partial, 'stopped', 'CANCELLED') instanceof
        GenerationResponseError
    );
    assert.ok(
      new GenerationBlockedError(partial, 'blocked') instanceof
        GenerationResponseError
    );
  });
});
