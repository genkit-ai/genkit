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

import type { ServerResponse } from 'node:http';

/**
 * Writes a Fetch API `Response` to a Node response. Body chunks are written
 * as they arrive (no buffering), so server-sent events reach the client
 * live. If the client disconnects, the body is cancelled, which aborts a
 * streaming action.
 *
 * Resolves once the response is fully written or the client is gone. A
 * failing body stream destroys the socket (headers are already out, so
 * there's no way to report an error).
 */
export async function sendWebResponse(
  res: ServerResponse,
  response: Response
): Promise<void> {
  // The client may have left while the handler was still working. 'close'
  // has already fired then, so nothing below would ever cancel the body.
  if (res.closed || res.destroyed) {
    await response.body?.cancel().catch(() => {});
    return;
  }
  res.statusCode = response.status;
  if (response.statusText) res.statusMessage = response.statusText;
  writeHeaders(res, response.headers);

  if (!response.body) {
    res.end();
    return;
  }
  // Throws for a body that's already locked or read. Done before headers go
  // out, so the caller can still answer with a 500.
  const reader = response.body.getReader();
  // Send headers now: SSE clients read them (e.g. x-genkit-stream-id) before
  // the first frame, which may be a while.
  res.flushHeaders();

  let fullyRead = false;
  // Unblocks a pending read when the client disconnects mid-stream.
  const onClose = () => {
    if (!res.writableFinished) reader.cancel().catch(() => {});
  };
  res.on('close', onClose);
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        fullyRead = true;
        break;
      }
      // Back-pressure: wait until the socket drains or goes away.
      if (!res.write(value) && !(await waitForDrain(res))) return;
    }
    res.end();
  } catch (e) {
    // Reads reject after a cancel on close; only a real failure is an error.
    if (!res.destroyed) res.destroy(e instanceof Error ? e : undefined);
  } finally {
    res.off('close', onClose);
    // Any early exit stops the producer (a streaming action, a durable
    // stream subscriber). A no-op if the body already errored.
    if (!fullyRead) reader.cancel().catch(() => {});
  }
}

function writeHeaders(res: ServerResponse, headers: Headers): void {
  headers.forEach((value, key) => {
    // forEach joins repeated Set-Cookie values with commas, which breaks
    // cookies (their Expires attribute contains a comma).
    if (key === 'set-cookie') return;
    res.setHeader(key, value);
  });
  const cookies = headers.getSetCookie();
  if (cookies.length) res.setHeader('set-cookie', cookies);
}

/**
 * Resolves `true` once `res` drains, or `false` if it closes first. Each
 * call removes the listener that lost, so long streams don't pile them up.
 */
function waitForDrain(res: ServerResponse): Promise<boolean> {
  if (res.closed || res.destroyed) return Promise.resolve(false);
  return new Promise((resolve) => {
    const onDrain = () => {
      res.off('close', onClose);
      resolve(true);
    };
    const onClose = () => {
      res.off('drain', onDrain);
      resolve(false);
    };
    res.once('drain', onDrain);
    res.once('close', onClose);
  });
}
