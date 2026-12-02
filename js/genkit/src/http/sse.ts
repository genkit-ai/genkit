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

import type { HttpErrorWireFormat } from '../core/error.js';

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

  send(frame: SseFrame): void {
    if (this.finished) return;
    this.controller.enqueue(
      encoder.encode(`data: ${JSON.stringify(frame)}\n\n`)
    );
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
