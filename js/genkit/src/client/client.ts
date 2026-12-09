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

import { Channel, createTask } from '../core/async.js';
import { GenkitError } from '../core/error.js';
import { errorFromBody } from './errors.js';

// SSE events end with a blank line; servers and proxies may use LF or CRLF.
const __flowStreamDelimiter = /\r?\n\r?\n/;

/**
 * Invoke and stream response from a deployed flow.
 *
 * For example:
 *
 * ```js
 * import { streamFlow } from 'genkit/beta/client';
 *
 * const response = streamFlow({
 *   url: 'https://my-flow-deployed-url',
 *   input: 'foo',
 * });
 * for await (const chunk of response.stream) {
 *   console.log(chunk);
 * }
 * console.log(await response.output);
 * ```
 *
 * A failure rejects `output` (and `stream`) with a {@link GenkitError}
 * carrying the server's `status` and message. The raw error body is kept in
 * `detail`.
 */
export function streamFlow<O = any, S = any, Init = any>({
  url,
  input,
  init,
  streamId,
  headers,
  abortSignal,
}: {
  /** URL of the deployed flow. */
  url: string;
  /** Flow input. */
  input?: any;
  /** Initialization data for the action. */
  init?: Init;
  /** Stream ID to connect to. */
  streamId?: string;
  /** A map of HTTP headers to be added to the HTTP call. */
  headers?: Record<string, string>;
  /** Abort signal to abort the request. */
  abortSignal?: AbortSignal;
}): {
  readonly output: Promise<O>;
  readonly stream: AsyncIterable<S>;
  readonly streamId: Promise<string | null>;
} {
  const channel = new Channel<S>();
  const streamIdTask = createTask<string | null>();

  const operationPromise = __flowRunEnvelope<O, S>({
    url,
    input,
    init,
    sendChunk: (c) => channel.send(c),
    headers: streamId
      ? { ...headers, 'x-genkit-stream-id': streamId }
      : headers,
    abortSignal,
    responseCallback: (response) => {
      streamIdTask.resolve(response.headers.get('x-genkit-stream-id'));
    },
  });
  operationPromise.then(
    () => channel.close(),
    (err) => {
      streamIdTask.resolve(null);
      channel.error(err);
    }
  );

  return {
    output: operationPromise,
    stream: channel,
    streamId: streamIdTask.promise,
  };
}

// `O` and `S` are what the caller says the flow returns and streams; the wire
// is untyped, so frames are cast to them unchecked.
async function __flowRunEnvelope<O, S>({
  url,
  input,
  init,
  sendChunk,
  headers,
  abortSignal,
  responseCallback,
}: {
  url: string;
  input: any;
  init?: any;
  sendChunk: (chunk: S) => void;
  headers?: Record<string, string>;
  abortSignal?: AbortSignal;
  responseCallback?: (response: Response) => void;
}): Promise<O> {
  const response = await fetch(url, {
    method: 'POST',
    body: JSON.stringify({
      data: input,
      ...(init !== undefined && { init }),
    }),
    headers: {
      Accept: 'text/event-stream',
      'Content-Type': 'application/json',
      ...headers,
    },
    signal: abortSignal,
  });
  if (responseCallback) {
    responseCallback(response);
  }
  if (response.status === 204) {
    throw new GenkitError({
      status: 'NOT_FOUND',
      message: 'Stream not found.',
      responseMetadata: { httpStatus: 204 },
    });
  }
  if (response.status !== 200) {
    throw await streamHttpError(response);
  }
  if (!response.body) {
    throw new GenkitError({
      status: 'UNKNOWN',
      message: 'Response body is empty.',
    });
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();

  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
    let match: RegExpExecArray | null;
    while ((match = __flowStreamDelimiter.exec(buffer)) !== null) {
      const frame = readFrame(buffer.substring(0, match.index));
      buffer = buffer.substring(match.index + match[0].length);
      if (frame.kind === 'chunk') {
        sendChunk(frame.value as S);
      } else if (frame.kind === 'result') {
        return frame.value as O;
      }
    }
    if (done) break;
  }
  throw new GenkitError({
    status: 'UNAVAILABLE',
    message: 'Stream ended without a result.',
    detail: buffer || undefined,
  });
}

/**
 * Splits a server-sent event into its field values by name (`data`,
 * `error`, ...). Repeated fields are joined with newlines, per the SSE spec.
 */
function parseSseFields(frame: string): Map<string, string> {
  const fields = new Map<string, string>();
  for (const rawLine of frame.split('\n')) {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
    // Blank lines and `:` comments (keep-alives) carry no fields.
    if (!line || line.startsWith(':')) continue;
    const colon = line.indexOf(':');
    const name = colon === -1 ? line : line.substring(0, colon);
    let value = colon === -1 ? '' : line.substring(colon + 1);
    if (value.startsWith(' ')) value = value.substring(1);
    const previous = fields.get(name);
    fields.set(name, previous === undefined ? value : `${previous}\n${value}`);
  }
  return fields;
}

type StreamFrame =
  | { kind: 'chunk'; value: unknown }
  | { kind: 'result'; value: unknown }
  | { kind: 'skip' };

/**
 * Reads one stream frame, throwing the {@link GenkitError} an error frame
 * carries. Errors come as `data: {"error": {...}}`; the legacy `error:`
 * field (wrapped `{"error": {...}}`, or a bare `{status, message}`) is
 * accepted too. Only the payload's top-level key decides what a frame is, so
 * an `error` field inside a chunk or result stays data.
 */
function readFrame(frame: string): StreamFrame {
  const fields = parseSseFields(frame);
  const error = fields.get('error');
  if (error !== undefined) {
    throw errorFromBody(error, { fallbackMessage: 'Unknown streaming error.' });
  }
  const data = fields.get('data');
  if (data === undefined) return { kind: 'skip' };
  let payload: unknown;
  try {
    payload = JSON.parse(data);
  } catch {
    payload = undefined;
  }
  if (typeof payload === 'object' && payload !== null) {
    if ('message' in payload) return { kind: 'chunk', value: payload.message };
    if ('result' in payload) return { kind: 'result', value: payload.result };
    if ('error' in payload) {
      throw errorFromBody(data, {
        fallbackMessage: 'Unknown streaming error.',
      });
    }
  }
  throw new GenkitError({
    status: 'UNKNOWN',
    message: 'Unknown stream frame format.',
    detail: data,
  });
}

/** The {@link GenkitError} for a non-200 response. */
async function httpError(response: Response): Promise<GenkitError> {
  return errorFromBody(await response.text(), {
    httpStatus: response.status,
    fallbackMessage: `Server returned HTTP ${response.status}.`,
  });
}

/**
 * Like {@link httpError}, but also reads an SSE-framed body
 * (`error: {...}\n\nEND`), which some servers (ex. `@genkit-ai/next` when
 * the context provider fails) send with a non-200 status on streaming calls.
 * The whole raw body stays in `detail`.
 */
async function streamHttpError(response: Response): Promise<GenkitError> {
  const body = await response.text();
  const match = __flowStreamDelimiter.exec(body);
  const sseError = match
    ? parseSseFields(body.substring(0, match.index)).get('error')
    : undefined;
  return errorFromBody(sseError ?? body, {
    httpStatus: response.status,
    fallbackMessage: `Server returned HTTP ${response.status}.`,
    detail: body,
  });
}

/**
 * Invoke a deployed flow over HTTP(s).
 *
 * For example:
 *
 * ```js
 * import { runFlow } from 'genkit/beta/client';
 *
 * const response = await runFlow({
 *   url: 'https://my-flow-deployed-url',
 *   input: 'foo',
 * });
 * console.log(await response);
 * ```
 *
 * A failure throws a {@link GenkitError} carrying the server's `status` and
 * message; the HTTP status code only decides `status` when the response body
 * is not a Genkit error. The raw body is kept in `detail`, and the HTTP
 * status code in `responseMetadata.httpStatus`.
 */
export async function runFlow<O = any, Init = any>({
  url,
  input,
  init,
  headers,
  abortSignal,
}: {
  /** URL of the deployed flow. */
  url: string;
  /** Flow input. */
  input?: any;
  /** Initialization data for the action. */
  init?: Init;
  /** A map of HTTP headers to be added to the HTTP call. */
  headers?: Record<string, string>;
  /** Abort signal to abort the request. */
  abortSignal?: AbortSignal;
}): Promise<O> {
  const response = await fetch(url, {
    method: 'POST',
    body: JSON.stringify({
      data: input,
      ...(init !== undefined && { init }),
    }),
    headers: {
      'Content-Type': 'application/json',
      ...headers,
    },
    signal: abortSignal,
  });
  if (response.status !== 200) {
    throw await httpError(response);
  }
  const body = await response.text();
  let wrapped: unknown;
  try {
    wrapped = JSON.parse(body);
  } catch {
    wrapped = undefined;
  }
  if (
    typeof wrapped !== 'object' ||
    wrapped === null ||
    Array.isArray(wrapped)
  ) {
    throw new GenkitError({
      status: 'UNKNOWN',
      message: 'Unknown response format.',
      detail: body,
    });
  }
  if ('error' in wrapped) {
    throw errorFromBody(body, {
      httpStatus: response.status,
      fallbackMessage: 'Unknown server error.',
    });
  }
  // The result is whatever the flow returned; its shape is the caller's `O`.
  return ('result' in wrapped ? wrapped.result : undefined) as O;
}
