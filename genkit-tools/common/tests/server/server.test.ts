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

import getPort from 'get-port';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
  type MockInstance,
} from 'vitest';
import type { BaseRuntimeManager } from '../../src/manager/manager.js';
import { startServer } from '../../src/server/server.js';
import * as analytics from '../../src/utils/analytics.js';
import * as uiAssets from '../../src/utils/ui-assets.js';
import * as serverUtils from '../../src/utils/utils.js';
import {
  createMockRuntimeManager,
  setupToolsServer,
} from '../fixtures/tools-server.js';

describe('Tools Server', () => {
  it('responds 200 on health check', async () => {
    const tools = await setupToolsServer();

    const health = await tools.get('/api/__health');

    expect(health.status).toBe(200);
  });

  describe('startServer', () => {
    beforeEach(() => {
      vi.spyOn(uiAssets, 'downloadAndExtractUiAssets').mockResolvedValue(
        undefined
      );
      vi.spyOn(serverUtils, 'writeToolsInfoFile').mockResolvedValue(undefined);
    });

    afterEach(() => {
      vi.restoreAllMocks();
    });

    async function waitForHealth(targetPort: number): Promise<Response> {
      let lastError: unknown;
      for (let i = 0; i < 40; i++) {
        try {
          return await fetch(`http://127.0.0.1:${targetPort}/api/__health`);
        } catch (err) {
          lastError = err;
          await new Promise((r) => setTimeout(r, 25));
        }
      }
      throw lastError;
    }

    async function startTestServer() {
      const port = await getPort();
      const mockManager = createMockRuntimeManager();
      const handle = startServer(
        mockManager as unknown as BaseRuntimeManager,
        port
      );
      onTestFinished(() => handle.close());
      return { port, mockManager, handle };
    }

    it('closes cleanly and idempotently via returned handle', async () => {
      const { port, handle } = await startTestServer();
      const health = await waitForHealth(port);
      expect(health.status).toBe(200);

      await handle.close();
      await handle.close();
      await expect(handle.closed).resolves.toBeUndefined();
      await expect(
        fetch(`http://127.0.0.1:${port}/api/__health`)
      ).rejects.toThrow();
    });

    it('closes cleanly when close() is called before listening completes', async () => {
      const { handle } = await startTestServer();
      await handle.close();
      await expect(handle.closed).resolves.toBeUndefined();
    });

    it('settles closed and close() when binding fails with EADDRINUSE', async () => {
      const { port, mockManager } = await startTestServer();
      const health = await waitForHealth(port);
      expect(health.status).toBe(200);

      const conflictingHandle = startServer(
        mockManager as unknown as BaseRuntimeManager,
        port
      );
      onTestFinished(() => conflictingHandle.close());
      await expect(conflictingHandle.closed).resolves.toBeUndefined();
      await expect(conflictingHandle.close()).resolves.toBeUndefined();
    });

    it('closes active bidi input streams when close() is called', async () => {
      const { port, mockManager, handle } = await startTestServer();
      const health = await waitForHealth(port);
      expect(health.status).toBe(200);

      let streamStarted!: () => void;
      const started = new Promise<void>((resolve) => {
        streamStarted = resolve;
      });
      let streamDone!: () => void;
      const consumed = new Promise<void>((resolve) => {
        streamDone = resolve;
      });

      mockManager.runAction.mockImplementation(
        async (
          _input: any,
          _cb: any,
          onTraceId: (traceId: string) => void,
          stream: AsyncIterable<any>
        ) => {
          onTraceId('bidi-close-trace');
          streamStarted();
          for await (const _chunk of stream) {
            // drain until closed by server shutdown
          }
          streamDone();
          return { result: 'closed' };
        }
      );

      const responsePromise = fetch(
        `http://127.0.0.1:${port}/api/streamAction?bidi=true`,
        {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ key: 'bidi' }),
        }
      ).catch(() => undefined);

      await started;
      await handle.close();

      await expect(consumed).resolves.toBeUndefined();
      await expect(handle.closed).resolves.toBeUndefined();
      await responsePromise;
    });
  });

  it('handles runAction', async () => {
    const tools = await setupToolsServer();
    tools.manager.runAction.mockResolvedValue({ result: 'bar' });

    const response = await tools.post('/api/runAction', {
      key: 'foo',
      input: 'bar',
    });

    expect(response.status).toBe(200);
    expect(response.json()).toEqual({ result: 'bar' });
    expect(tools.manager.runAction).toHaveBeenCalledWith(
      expect.objectContaining({ key: 'foo' }),
      undefined,
      expect.any(Function)
    );
  });

  it('handles bidi streaming', async () => {
    const tools = await setupToolsServer();
    let inputStream: AsyncIterable<any> | undefined;
    let finishAction: (() => void) | undefined;

    tools.manager.runAction.mockImplementation(
      async (_input: any, _cb: any, _trace: any, stream: any) => {
        inputStream = stream;
        await new Promise<void>((resolve) => {
          finishAction = resolve;
        });
        return { result: 'done' };
      }
    );

    const responsePromise = tools.post('/api/streamAction?bidi=true', {
      key: 'bidi',
    });

    // Wait for runAction to be called
    while (!inputStream) {
      await new Promise((r) => setTimeout(r, 10));
    }

    const traceId = 'test-trace-id';
    // Get the callbacks from the mock call args
    const [_inputArg, cb, onTraceIdCallback] =
      tools.manager.runAction.mock.calls[0];
    onTraceIdCallback(traceId);

    // Collect input chunks in background
    const chunks: any[] = [];
    const collectPromise = (async () => {
      for await (const chunk of inputStream) {
        chunks.push(chunk);
      }
    })();

    const sendRes = await tools.post('/api/sendBidiInput', {
      traceId,
      chunk: 'input1',
    });
    expect(sendRes.status).toBe(200);

    const endRes = await tools.post('/api/endBidiInput', { traceId });
    expect(endRes.status).toBe(200);

    await collectPromise;
    expect(chunks).toEqual(['input1']);

    // Emit output chunk and finish action
    if (cb) cb({ result: 'chunk1' });
    finishAction!();

    const response = await responsePromise;
    expect(response.status).toBe(200);
    expect(response.text).toContain('chunk1');
    expect(response.text).toContain('done');
  });

  describe('analytics events', () => {
    let recordSpy: MockInstance<typeof analytics.recordRequestEvent>;

    beforeEach(() => {
      recordSpy = vi
        .spyOn(analytics, 'recordRequestEvent')
        .mockImplementation(() => {});
      vi.spyOn(analytics, 'record').mockImplementation(async () => {});
    });

    afterEach(() => {
      vi.restoreAllMocks();
    });

    it.each([
      { name: 'valid string key', key: '/flow/foo', expectedAction: 'flow' },
      { name: 'non-string key', key: 123, expectedAction: 'unknown' },
      {
        name: '/util/generate preserves full path',
        key: '/util/generate',
        expectedAction: '/util/generate',
      },
      {
        name: 'other /util actions split to type',
        key: '/util/other',
        expectedAction: 'util',
      },
    ])(
      'records analytics event for runAction ($name)',
      async ({ key, expectedAction }) => {
        const tools = await setupToolsServer();
        tools.manager.runAction.mockResolvedValue({ result: 'bar' });

        await tools.post('/api/runAction', { key, input: 'bar' });

        expect(recordSpy).toHaveBeenCalledWith(
          expect.objectContaining({
            name: 'tools_request',
            parameters: expect.objectContaining({
              route: 'runAction',
              action: expectedAction,
              status: 'success',
            }),
          })
        );
      }
    );

    it('records analytics event for streamTrace', async () => {
      const tools = await setupToolsServer();
      tools.manager.streamTrace.mockImplementation(
        async (_opts: any, cb: any) => {
          cb({ traceId: 'test-trace' });
        }
      );

      await tools.post('/api/streamTrace', { traceId: 'test-trace' });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'streamTrace',
            status: 'success',
          }),
        })
      );
    });

    it('records failure analytics event for sendBidiInput when stream is not found', async () => {
      const tools = await setupToolsServer();

      await tools.post('/api/sendBidiInput', {
        traceId: 'non-existent',
        chunk: 'test',
      });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'sendBidiInput',
            status: 'failure',
          }),
        })
      );
    });

    it('records failure analytics event for endBidiInput when stream is not found', async () => {
      const tools = await setupToolsServer();

      await tools.post('/api/endBidiInput', { traceId: 'non-existent' });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'endBidiInput',
            status: 'failure',
          }),
        })
      );
    });

    it('records failure analytics event for runAction when action fails', async () => {
      const tools = await setupToolsServer();
      tools.manager.runAction.mockRejectedValue({
        data: { message: 'Action failed' },
      });

      await tools.post('/api/runAction', { key: '/flow/foo', input: 'bar' });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'runAction',
            action: 'flow',
            status: 'failure',
          }),
        })
      );
    });

    it('records success analytics event for streamAction', async () => {
      const tools = await setupToolsServer();
      tools.manager.runAction.mockImplementation(
        async (_input: any, cb: any) => {
          if (cb) cb({ result: 'chunk' });
          return { result: 'done' };
        }
      );

      await tools.post('/api/streamAction', { key: '/flow/foo', input: 'bar' });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'streamAction',
            action: 'flow',
            status: 'success',
          }),
        })
      );
    });

    it('records failure analytics event for streamAction on error', async () => {
      const tools = await setupToolsServer();
      tools.manager.runAction.mockRejectedValue({
        data: { message: 'Stream error' },
      });

      await tools.post('/api/streamAction', { key: '/flow/foo', input: 'bar' });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'streamAction',
            action: 'flow',
            status: 'failure',
          }),
        })
      );
    });

    it('records success analytics event for sendBidiInput when stream exists', async () => {
      const tools = await setupToolsServer();
      let inputStream: AsyncIterable<any> | undefined;
      let finishAction: (() => void) | undefined;

      tools.manager.runAction.mockImplementation(
        async (_input: any, _cb: any, onTraceId: any, stream: any) => {
          inputStream = stream;
          if (onTraceId) onTraceId('bidi-send-trace-id');
          await new Promise<void>((resolve) => {
            finishAction = resolve;
          });
          return { result: 'done' };
        }
      );

      const streamActionPromise = tools.post('/api/streamAction?bidi=true', {
        key: '/flow/bidiFlow',
      });

      while (!inputStream) {
        await new Promise((r) => setTimeout(r, 10));
      }

      await tools.post('/api/sendBidiInput', {
        traceId: 'bidi-send-trace-id',
        chunk: 'hello',
      });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'sendBidiInput',
            status: 'success',
          }),
        })
      );

      await tools.post('/api/endBidiInput', { traceId: 'bidi-send-trace-id' });
      finishAction?.();
      await streamActionPromise;
    });

    it('records success analytics event for endBidiInput when stream exists', async () => {
      const tools = await setupToolsServer();
      let inputStream: AsyncIterable<any> | undefined;
      let finishAction: (() => void) | undefined;

      tools.manager.runAction.mockImplementation(
        async (_input: any, _cb: any, onTraceId: any, stream: any) => {
          inputStream = stream;
          if (onTraceId) onTraceId('bidi-end-trace-id');
          await new Promise<void>((resolve) => {
            finishAction = resolve;
          });
          return { result: 'done' };
        }
      );

      const streamActionPromise = tools.post('/api/streamAction?bidi=true', {
        key: '/flow/bidiFlow',
      });

      while (!inputStream) {
        await new Promise((r) => setTimeout(r, 10));
      }

      await tools.post('/api/endBidiInput', { traceId: 'bidi-end-trace-id' });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'endBidiInput',
            status: 'success',
          }),
        })
      );

      finishAction?.();
      await streamActionPromise;
    });

    it('records failure analytics event for streamTrace when traceId is missing', async () => {
      const tools = await setupToolsServer();

      await tools.post('/api/streamTrace', {});

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'streamTrace',
            status: 'failure',
          }),
        })
      );
    });

    it('records failure analytics event for streamTrace when stream throws', async () => {
      const tools = await setupToolsServer();
      tools.manager.streamTrace.mockRejectedValue({
        data: { message: 'Trace not found' },
      });

      await tools.post('/api/streamTrace', { traceId: 'bad-trace' });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'streamTrace',
            status: 'failure',
          }),
        })
      );
    });

    it('records analytics event for sendPageView', async () => {
      const tools = await setupToolsServer();
      const recordDirectSpy = vi.spyOn(analytics, 'record');

      await tools.get(
        `/api/sendPageView?input=${encodeURIComponent(
          JSON.stringify({ pageTitle: 'test-page' })
        )}`
      );

      expect(recordDirectSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'page_view',
          parameters: { page_title: 'test-page' },
        })
      );
    });

    it('records analytics event for sendSelectContent', async () => {
      const tools = await setupToolsServer();
      const recordDirectSpy = vi.spyOn(analytics, 'record');

      await tools.get(
        `/api/sendSelectContent?input=${encodeURIComponent(
          JSON.stringify({
            contentType: 'button',
            contentId: 'run',
            pageTitle: 'test-page',
          })
        )}`
      );

      expect(recordDirectSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'select_content',
          parameters: {
            content_type: 'button',
            content_id: 'run',
            page_title: 'test-page',
          },
        })
      );
    });
  });
});
