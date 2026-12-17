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

import { describe, expect, it, vi } from 'vitest';
import {
  REFLECTION_AUTH_ERROR_CODE,
  REFLECTION_SECRET_ENV,
} from '../../src/manager/reflection-auth.js';
import { RuntimeEvent, type RuntimeInfo } from '../../src/manager/types.js';
import { rawDataToString, setupRuntimeV2 } from '../fixtures/runtime-v2.js';

describe('RuntimeManagerV2', () => {
  it('accepts connections and handles registration', async () => {
    const { manager, register } = await setupRuntimeV2();
    let addedRuntime: RuntimeInfo | undefined;
    manager.onRuntimeEvent((event, info) => {
      if (event === RuntimeEvent.ADD) {
        addedRuntime = info;
      }
    });

    await register({
      id: 'test-runtime-1',
      pid: 1234,
      name: 'Test Runtime',
      genkitVersion: '0.0.1',
      reflectionApiSpecVersion: 1,
    });

    expect(addedRuntime).toMatchObject({
      id: 'test-runtime-1',
      pid: 1234,
    });
    expect(manager.listRuntimes()).toHaveLength(1);
  });

  it('allows unsubscribing from runtime events', async () => {
    const { manager, register } = await setupRuntimeV2();
    const listener = vi.fn();
    const unsubscribe = manager.onRuntimeEvent(listener);

    const { ws } = await register({ id: 'test-runtime-unsubscribe' });
    expect(listener).toHaveBeenCalled();

    unsubscribe();
    listener.mockClear();

    const removed = new Promise<void>((resolve) => {
      manager.onRuntimeEvent((event) => {
        if (event === RuntimeEvent.REMOVE) resolve();
      });
    });
    ws.close();
    await removed;

    expect(listener).not.toHaveBeenCalled();
  });

  it('sends requests and handles responses', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-2' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'runAction') {
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            result: {
              result: 'Hello World',
              telemetry: { traceId: '1234' },
            },
            id: message.id,
          })
        );
      }
    });

    const response = await manager.runAction({
      key: 'testAction',
      input: {},
    });

    expect(response).toMatchObject({
      result: 'Hello World',
      telemetry: { traceId: '1234' },
    });
  });

  it('handles listValues', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-values' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'listValues') {
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            result: {
              values: { 'my-prompt': { template: 'foo' } },
            },
            id: message.id,
          })
        );
      }
    });

    const values = await manager.listValues({ type: 'prompt' });

    expect(values['my-prompt']).toEqual({ template: 'foo' });
  });

  it('handles streaming', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-3' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'runAction' && message.params.stream) {
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            method: 'streamChunk',
            params: { requestId: message.id, chunk: { content: 'Hello' } },
          })
        );
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            method: 'streamChunk',
            params: { requestId: message.id, chunk: { content: ' World' } },
          })
        );
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            result: { result: 'Hello World', telemetry: {} },
            id: message.id,
          })
        );
      }
    });

    const chunks: any[] = [];
    const response = await manager.runAction(
      { key: 'testAction', input: {} },
      (chunk) => chunks.push(chunk)
    );

    expect(chunks).toEqual([{ content: 'Hello' }, { content: ' World' }]);
    expect(response).toMatchObject({
      result: 'Hello World',
      telemetry: {},
    });
  });

  it('handles streaming errors and massages the error object', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-error' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'runAction' && message.params.stream) {
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            method: 'streamChunk',
            params: { requestId: message.id, chunk: { content: 'Hello' } },
          })
        );
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            error: {
              code: -32000,
              message: 'Test Error',
              data: {
                code: 13,
                message: 'Test Error',
                details: {
                  stack: 'Error stack...',
                  traceId: 'trace-123',
                },
              },
            },
            id: message.id,
          })
        );
      }
    });

    const chunks: any[] = [];
    const err = await manager
      .runAction({ key: 'testAction', input: {} }, (chunk) =>
        chunks.push(chunk)
      )
      .then(
        () => {
          throw new Error('Should have thrown');
        },
        (e: any) => e
      );

    expect(chunks).toEqual([{ content: 'Hello' }]);
    expect(err).toMatchObject({
      message: 'Test Error',
      data: {
        stack: 'Error stack...',
        data: {
          genkitErrorMessage: 'Test Error',
          genkitErrorDetails: {
            stack: 'Error stack...',
            traceId: 'trace-123',
          },
        },
      },
    });
  });

  it('sends cancelAction request', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-cancel' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'cancelAction') {
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            result: { message: 'Action cancelled' },
            id: message.id,
          })
        );
      }
    });

    const response = await manager.cancelAction({ traceId: '1234' });

    expect(response.message).toBe('Action cancelled');
  });

  it('handles listActions with null action metadata', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-list-actions' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'listActions') {
        // Some runtimes (e.g. Go) send actions with an explicit null metadata.
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            result: {
              actions: {
                '/util/generate': {
                  key: '/util/generate',
                  name: 'generate',
                  metadata: null,
                },
              },
            },
            id: message.id,
          })
        );
      }
    });

    const actions = await manager.listActions();

    expect(actions['/util/generate']).toMatchObject({ name: 'generate' });
  });

  it('rejects the request (not hang) when a response fails validation', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-bad-response' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'listActions') {
        // Missing the required `actions` field, so schema parsing will throw.
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            result: { notActions: {} },
            id: message.id,
          })
        );
      }
    });

    await expect(manager.listActions()).rejects.toThrow();
  });

  it('handles runActionState for early trace info', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws } = await register({ id: 'test-runtime-trace' });

    ws.on('message', (data) => {
      const message = JSON.parse(rawDataToString(data));
      if (message.method === 'runAction') {
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            method: 'runActionState',
            params: {
              requestId: message.id,
              state: { traceId: 'early-trace-id' },
            },
          })
        );
        ws.send(
          JSON.stringify({
            jsonrpc: '2.0',
            result: {
              result: 'Hello World',
              telemetry: { traceId: 'early-trace-id' },
            },
            id: message.id,
          })
        );
      }
    });

    let capturedTraceId: string | undefined;
    const response = await manager.runAction(
      { key: 'testAction', input: {} },
      undefined,
      (traceId) => {
        capturedTraceId = traceId;
      }
    );

    expect(capturedTraceId).toBe('early-trace-id');
    expect(response.result).toBe('Hello World');
  });
});

describe('RuntimeManagerV2 reflection auth', () => {
  const SECRET = 'test-secret';

  it('binds loopback by default', async () => {
    const { manager } = await setupRuntimeV2();
    expect(manager.boundHost).toBe('127.0.0.1');
  });

  it('binds the configured reflectionV2Host', async () => {
    const { manager, register } = await setupRuntimeV2({
      reflectionV2Host: '0.0.0.0',
      reflectionSecret: SECRET,
    });
    expect(manager.boundHost).toBe('0.0.0.0');
    // Reachable on loopback, and the runtime is advertised there.
    await register({ id: 'rt-any', pid: 1, secret: SECRET });
    expect(manager.listRuntimes()[0].reflectionServerUrl).toBe(
      `ws://127.0.0.1:${manager.port}`
    );
  });

  it('accepts a register carrying the right secret', async () => {
    const { manager, register } = await setupRuntimeV2({
      reflectionSecret: SECRET,
    });
    const { message } = await register({
      id: 'rt-ok',
      pid: 1,
      secret: SECRET,
    });
    expect(message?.result).toBeDefined();
    expect(manager.listRuntimes().map((r) => r.id)).toEqual(['rt-ok']);
  });

  it('rejects a register with no secret and does not add the runtime', async () => {
    const { manager, register } = await setupRuntimeV2({
      reflectionSecret: SECRET,
    });
    const { message, closeCode } = await register({
      id: 'rt-missing',
      pid: 2,
    });
    expect(message?.error?.code).toBe(REFLECTION_AUTH_ERROR_CODE);
    expect(message?.error?.message).toContain('--experimental-auth');
    expect(message?.error?.message).toContain(REFLECTION_SECRET_ENV);
    expect(closeCode).toBe(1008);
    expect(manager.listRuntimes()).toHaveLength(0);
  });

  it('rejects a register with a wrong secret', async () => {
    const { manager, register } = await setupRuntimeV2({
      reflectionSecret: SECRET,
    });
    const { message, closeCode } = await register({
      id: 'rt-wrong',
      pid: 3,
      secret: 'nope',
    });
    expect(message?.error?.code).toBe(REFLECTION_AUTH_ERROR_CODE);
    expect(closeCode).toBe(1008);
    expect(manager.listRuntimes()).toHaveLength(0);
  });

  it('accepts a register without a secret when the manager has none', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { message } = await register({ id: 'rt-unsecured', pid: 4 });
    expect(message?.result).toBeDefined();
    expect(manager.listRuntimes().map((r) => r.id)).toEqual(['rt-unsecured']);
  });

  it('ignores a register pipelined behind a rejected one', async () => {
    const { manager, openSocket } = await setupRuntimeV2({
      reflectionSecret: SECRET,
    });
    const ws = await openSocket();

    const { messages, closeCode } = await new Promise<{
      messages: any[];
      closeCode: number;
    }>((resolve) => {
      const messages: any[] = [];
      const registerMsg = (id: string, secret: string) =>
        JSON.stringify({
          jsonrpc: '2.0',
          method: 'register',
          params: { id: 'rt-pipelined', pid: 5, secret },
          id,
        });
      ws.on('message', (data) =>
        messages.push(JSON.parse(rawDataToString(data)))
      );
      ws.once('close', (code) => resolve({ messages, closeCode: code }));
      // Both frames go out before the server can close the socket.
      ws.send(registerMsg('1', 'nope'));
      ws.send(registerMsg('2', SECRET));
    });

    expect(messages).toHaveLength(1);
    expect(messages[0]).toMatchObject({
      id: '1',
      error: { code: REFLECTION_AUTH_ERROR_CODE },
    });
    expect(closeCode).toBe(1008);
    expect(manager.listRuntimes()).toHaveLength(0);
  });

  it('closes a connection whose first message is not register', async () => {
    const { manager, openSocket } = await setupRuntimeV2({
      reflectionSecret: SECRET,
    });
    const ws = await openSocket();

    const closeCode = await new Promise<number>((resolve) => {
      ws.once('close', (code) => resolve(code));
      ws.send(
        JSON.stringify({
          jsonrpc: '2.0',
          method: 'streamChunk',
          params: { requestId: '1', chunk: 'x' },
        })
      );
    });

    expect(closeCode).toBe(1008);
    expect(manager.listRuntimes()).toHaveLength(0);
  });
});

describe('RuntimeManagerV2 register reply', () => {
  const TELEMETRY_URL = 'http://localhost:4033';

  it('hands telemetryServerUrl to the runtime by default', async () => {
    const { register } = await setupRuntimeV2({
      telemetryServerUrl: TELEMETRY_URL,
    });

    const { message } = await register({ id: 'test-runtime-telemetry' });

    expect(message?.result?.telemetryServerUrl).toBe(TELEMETRY_URL);
  });

  it('withholds telemetryServerUrl when suppressRuntimeTelemetry is set, but keeps it for UI reads', async () => {
    const { manager, register } = await setupRuntimeV2({
      telemetryServerUrl: TELEMETRY_URL,
      suppressRuntimeTelemetry: true,
    });

    const { message } = await register({ id: 'test-runtime-telemetry' });

    expect(message?.result).toBeDefined();
    expect(message?.result?.telemetryServerUrl).toBeUndefined();
    // The manager still knows the URL so the Dev UI can read traces/logs.
    expect(manager.telemetryServerUrl).toBe(TELEMETRY_URL);
  });
});

describe('RuntimeManagerV2 origin and duplicate-registration hardening', () => {
  it.each(['http://evil.test', 'null'])(
    'closes WebSocket connection with 1008 for non-loopback Origin %j',
    async (origin) => {
      const { manager, openSocket } = await setupRuntimeV2();
      const ws = await openSocket({ origin });

      const closeCode = await new Promise<number>((resolve, reject) => {
        ws.once('error', reject);
        ws.once('close', (code) => resolve(code));
      });

      expect(closeCode).toBe(1008);
      expect(manager.listRuntimes()).toHaveLength(0);
    }
  );

  it('allows WebSocket registration from a loopback Origin', async () => {
    const { manager, register } = await setupRuntimeV2();

    const { message } = await register(
      { id: 'loopback-origin-runtime', pid: 1234 },
      { origin: 'http://localhost:4000' }
    );

    expect(message?.error).toBeUndefined();
    expect(manager.listRuntimes().map((r) => r.id)).toEqual([
      'loopback-origin-runtime',
    ]);
  });

  it('rejects duplicate runtime ID registration while an active socket is open', async () => {
    const { manager, register } = await setupRuntimeV2();
    await register({ id: 'shared-id', pid: 1111 });

    const { message, closeCode } = await register({
      id: 'shared-id',
      pid: 6666,
    });

    expect({ errorCode: message?.error?.code, closeCode }).toEqual({
      errorCode: -32002,
      closeCode: 1008,
    });
    expect(manager.listRuntimes()).toMatchObject([
      { id: 'shared-id', pid: 1111 },
    ]);
  });

  it('allows re-registering the same runtime ID after the previous socket closes', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws: first } = await register({
      id: 'reconnecting-id',
      pid: 1111,
    });

    await new Promise<void>((resolve) => {
      const unsubscribe = manager.onRuntimeEvent((event) => {
        if (event === RuntimeEvent.REMOVE) {
          unsubscribe();
          resolve();
        }
      });
      first.close();
    });

    const { message } = await register({
      id: 'reconnecting-id',
      pid: 2222,
    });

    expect(message?.error).toBeUndefined();
    expect(manager.listRuntimes()).toMatchObject([
      { id: 'reconnecting-id', pid: 2222 },
    ]);
  });

  it('allows the same open socket to re-register its own runtime ID', async () => {
    const { manager, register } = await setupRuntimeV2();
    const { ws, message: first } = await register({
      id: 'same-socket-id',
      pid: 1111,
      name: 'Initial',
    });

    const second = await new Promise<any>((resolve, reject) => {
      ws.once('error', reject);
      ws.once('message', (data) => resolve(JSON.parse(rawDataToString(data))));
      ws.send(
        JSON.stringify({
          jsonrpc: '2.0',
          method: 'register',
          params: { id: 'same-socket-id', pid: 1111, name: 'Updated' },
          id: '2',
        })
      );
    });

    expect(first?.error).toBeUndefined();
    expect(second.error).toBeUndefined();
    expect(manager.listRuntimes()).toMatchObject([
      { id: 'same-socket-id', pid: 1111, name: 'Updated' },
    ]);
  });

  it('closes duplicate register notification without id using 1008 and no error frame', async () => {
    const { manager, openSocket, register } = await setupRuntimeV2();
    await register({ id: 'notif-shared-id', pid: 1111 });

    const second = await openSocket();
    const result = await new Promise<{
      receivedMessage: boolean;
      closeCode: number;
    }>((resolve, reject) => {
      let receivedMessage = false;
      second.on('error', reject);
      second.on('message', () => {
        receivedMessage = true;
      });
      second.once('close', (closeCode) =>
        resolve({ receivedMessage, closeCode })
      );
      second.send(
        JSON.stringify({
          jsonrpc: '2.0',
          method: 'register',
          params: { id: 'notif-shared-id', pid: 6666 },
        })
      );
    });

    expect(result).toEqual({ receivedMessage: false, closeCode: 1008 });
    expect(manager.listRuntimes()).toMatchObject([
      { id: 'notif-shared-id', pid: 1111 },
    ]);
  });
});
