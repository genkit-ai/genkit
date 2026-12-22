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

import { EventEmitter } from 'events';
import type { Response } from 'express';
import { beforeEach, describe, expect, it } from 'vitest';
import { BroadcastManager, type SpanEvent } from '../src/broadcast-manager.js';

/**
 * Creates a mock Response object for testing.
 */
function createMockResponse(): Response & {
  writtenData: string[];
  ended: boolean;
  emit: (event: string) => boolean;
} {
  const emitter = new EventEmitter();
  const mock = {
    writtenData: [] as string[],
    ended: false,
    write(data: string) {
      if (mock.ended) {
        throw new Error('Cannot write to ended response');
      }
      mock.writtenData.push(data);
      return true;
    },
    end() {
      mock.ended = true;
    },
    on(event: string, handler: (...args: any[]) => void) {
      emitter.on(event, handler);
      return mock;
    },
    emit(event: string) {
      return emitter.emit(event);
    },
  };
  return mock as any;
}

function createSpanEvent(
  traceId: string,
  type: 'span_start' | 'span_end' = 'span_start'
): SpanEvent {
  return {
    type,
    traceId,
    span: {
      traceId,
      spanId: 'test-span',
      displayName: 'Test Span',
      startTime: 1000,
      endTime: type === 'span_end' ? 2000 : 0,
      instrumentationLibrary: { name: 'genkit' },
      spanKind: 'INTERNAL',
      attributes: {},
      status: { code: 0 },
    },
  };
}

describe('BroadcastManager', () => {
  let manager: BroadcastManager;

  beforeEach(() => {
    manager = new BroadcastManager();
  });

  it('subscribes connections and broadcasts events to them', () => {
    const response1 = createMockResponse();
    const response2 = createMockResponse();

    manager.subscribe('trace-1', response1);
    manager.subscribe('trace-1', response2);

    const event = createSpanEvent('trace-1');
    manager.broadcast('trace-1', event);

    const expectedData = `data: ${JSON.stringify(event)}\n\n`;
    expect(response1.writtenData[0]).toBe(expectedData);
    expect(response2.writtenData[0]).toBe(expectedData);
  });

  it('auto-unsubscribes when connection closes', () => {
    const response = createMockResponse();
    manager.subscribe('trace-1', response);

    expect(manager.getConnectionCount('trace-1')).toBe(1);

    response.emit('close');

    expect(manager.getConnectionCount('trace-1')).toBe(0);
  });

  it('close() ends all connections for a traceId', () => {
    const response1 = createMockResponse();
    const response2 = createMockResponse();

    manager.subscribe('trace-1', response1);
    manager.subscribe('trace-1', response2);

    manager.close('trace-1');

    expect(response1.ended).toBe(true);
    expect(response2.ended).toBe(true);
    expect(manager.hasConnections('trace-1')).toBe(false);
  });

  it('buffers broadcasts until flush() and then switches to direct live writes', () => {
    const response = createMockResponse();
    manager.subscribe('trace-1', response, { buffered: true });

    const bufferedStart = createSpanEvent('trace-1', 'span_start');
    const bufferedEnd = createSpanEvent('trace-1', 'span_end');
    manager.broadcast('trace-1', bufferedStart);
    manager.broadcast('trace-1', bufferedEnd);

    expect(response.writtenData).toEqual([]);

    response.write('data: {"snapshot":true}\n\n');
    manager.flush('trace-1', response);

    const liveEvent = createSpanEvent('trace-1', 'span_end');
    manager.broadcast('trace-1', liveEvent);

    expect(response.writtenData).toEqual([
      'data: {"snapshot":true}\n\n',
      `data: ${JSON.stringify(bufferedStart)}\n\n`,
      `data: ${JSON.stringify(bufferedEnd)}\n\n`,
      `data: ${JSON.stringify(liveEvent)}\n\n`,
    ]);
  });

  it('drops buffered events and does not write when connection closes before flush()', () => {
    const response = createMockResponse();
    manager.subscribe('trace-1', response, { buffered: true });
    manager.broadcast('trace-1', createSpanEvent('trace-1', 'span_end'));

    response.end();
    response.emit('close');
    manager.flush('trace-1', response);

    expect(manager.getConnectionCount('trace-1')).toBe(0);
    expect(response.writtenData).toEqual([]);
  });
});
