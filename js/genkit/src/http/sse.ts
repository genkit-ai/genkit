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

import { getErrorMessage, type HttpErrorWireFormat } from '../core/error.js';
import { logger } from '../core/logging.js';

/** The frames of the Genkit streaming protocol, each sent as `data: <json>`. */
export type SseFrame =
  { message: unknown } | { result: unknown } | { error: HttpErrorWireFormat };

const encoder = new TextEncoder();

/**
 * A server-sent events body that enqueues each frame as it is sent, so
 * nothing is buffered on the server. Sends after `close()` or after the
 * client cancelled the body are dropped.
 */
export class SseStream {
  readonly body: ReadableStream<Uint8Array>;
  // Assigned by `start`, which the ReadableStream constructor calls
  // synchronously.
  private controller!: ReadableStreamDefaultController<Uint8Array>;
  private finished = false;

  /** @param onCancel runs when the consumer cancels the body (client gone). */
  constructor(onCancel?: () => void) {
    this.body = new ReadableStream<Uint8Array>({
      start: (controller) => {
        this.controller = controller;
      },
      cancel: () => {
        this.finished = true;
        onCancel?.();
      },
    });
  }

  /**
   * Throws if the frame is not JSON-serializable (e.g. a BigInt), before
   * anything is enqueued.
   */
  send(frame: SseFrame): void {
    if (this.finished) return;
    // `JSON.stringify` drops `undefined` values, and `{}` is not a valid
    // frame. A void result or undefined chunk goes out as `null` instead.
    const wire: SseFrame =
      'result' in frame
        ? { result: frame.result ?? null }
        : 'message' in frame
          ? { message: frame.message ?? null }
          : frame;
    this.controller.enqueue(
      encoder.encode(`data: ${JSON.stringify(wire)}\n\n`)
    );
  }

  /**
   * Sends the final frame and closes. If that frame can't be serialized, an
   * INTERNAL error frame is sent in its place, so the response always ends
   * with a frame the client understands.
   */
  end(frame: SseFrame): void {
    try {
      this.send(frame);
    } catch (e) {
      logger.error(
        `Failed to serialize the final stream frame: ${getErrorMessage(e)}`
      );
      this.send({
        error: {
          status: 'INTERNAL',
          message: 'Failed to serialize the stream result.',
        },
      });
    } finally {
      this.close();
    }
  }

  close(): void {
    if (this.finished) return;
    this.finished = true;
    this.controller.close();
  }
}

/** Headers every streaming response carries. */
export const SSE_HEADERS: Readonly<Record<string, string>> = {
  'Content-Type': 'text/event-stream',
  // Also keeps proxies and compression middleware from buffering the stream.
  'Cache-Control': 'no-cache',
};
