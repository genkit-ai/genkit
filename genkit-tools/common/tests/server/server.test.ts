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

import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type MockInstance,
} from 'vitest';
import * as analytics from '../../src/utils/analytics.js';
import { setupToolsServer } from '../fixtures/tools-server.js';

describe('Tools Server', () => {
  it('responds 200 on health check', async () => {
    const tools = await setupToolsServer();

    const health = await tools.get('/api/__health');

    expect(health.status).toBe(200);
  });

  it('invokes onQuit on /api/__quitquitquit', async () => {
    const tools = await setupToolsServer();

    const quit = await tools.post('/api/__quitquitquit');

    expect(quit.status).toBe(200);
    expect(tools.onQuit).toHaveBeenCalledOnce();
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

  describe('browser-to-loopback hardening', () => {
    const setupWithProcessManager = (host?: string) =>
      setupToolsServer({
        host,
        manager: {
          processManager: {
            restart: vi.fn().mockResolvedValue(undefined),
            kill: vi.fn().mockResolvedValue(undefined),
            status: vi.fn().mockReturnValue({ status: 'running' }),
          },
        },
      });

    it('rejects /api/runAction with a foreign Host header', async () => {
      const tools = await setupToolsServer();
      tools.manager.runAction.mockResolvedValue({ result: 'bar' });

      const res = await tools.post(
        '/api/runAction',
        { key: '/flow/foo', input: 'bar' },
        { headers: { Host: 'attacker.evil.com' } }
      );

      expect(res.status).toBe(403);
      expect(tools.manager.runAction).not.toHaveBeenCalled();
    });

    it.each([
      {
        name: 'cross-site restartAppProcess',
        route: 'restartAppProcess',
        headers: { 'Sec-Fetch-Site': 'cross-site' },
      },
      {
        name: 'same-site restartAppProcess',
        route: 'restartAppProcess',
        headers: { 'Sec-Fetch-Site': 'same-site' },
      },
      {
        name: 'cross-site killAppProcess',
        route: 'killAppProcess',
        headers: { 'Sec-Fetch-Site': 'cross-site' },
      },
      {
        name: 'foreign Host on killAppProcess',
        route: 'killAppProcess',
        headers: { Host: 'attacker.evil.com' },
      },
    ])('rejects $name with 403', async ({ route, headers }) => {
      const tools = await setupWithProcessManager();

      const res = await tools.get(`/api/${route}`, { headers });

      expect(res.status).toBe(403);
      expect(tools.manager.processManager!.restart).not.toHaveBeenCalled();
      expect(tools.manager.processManager!.kill).not.toHaveBeenCalled();
    });

    it.each([
      {
        name: 'same-origin browser',
        headers: { 'Sec-Fetch-Site': 'same-origin' },
      },
      { name: 'non-browser client', headers: {} },
    ])('allows restartAppProcess for $name', async ({ headers }) => {
      const tools = await setupWithProcessManager();

      const res = await tools.get('/api/restartAppProcess', { headers });

      expect(res.status).toBe(200);
      expect(tools.manager.processManager!.restart).toHaveBeenCalledTimes(1);
    });

    it.each(['cross-site', 'same-site'])(
      'rejects POST /api/__quitquitquit with Sec-Fetch-Site: %s',
      async (secFetchSite) => {
        const tools = await setupToolsServer();

        const res = await tools.post('/api/__quitquitquit', undefined, {
          headers: { 'Sec-Fetch-Site': secFetchSite },
        });

        expect(res.status).toBe(403);
        expect(tools.onQuit).not.toHaveBeenCalled();
      }
    );

    it('skips Host check on non-loopback bind', async () => {
      const tools = await setupToolsServer({ host: '0.0.0.0' });

      const res = await tools.get('/api/__health', {
        headers: { Host: 'remote.dev.example' },
      });

      expect(res.status).toBe(200);
    });

    it.each([
      {
        name: 'cross-site Sec-Fetch-Site',
        headers: { 'Sec-Fetch-Site': 'cross-site' },
      },
      {
        name: 'foreign Origin without Sec-Fetch-Site',
        headers: {
          Host: 'remote.dev.example:4000',
          Origin: 'https://evil.example.com',
        },
      },
    ])(
      'rejects killAppProcess on non-loopback bind with $name',
      async ({ headers }) => {
        const tools = await setupWithProcessManager('0.0.0.0');

        const res = await tools.get('/api/killAppProcess', { headers });

        expect(res.status).toBe(403);
        expect(tools.manager.processManager!.kill).not.toHaveBeenCalled();
      }
    );

    it('rejects foreign Origin on POST /api/__quitquitquit on non-loopback bind', async () => {
      const tools = await setupToolsServer({ host: '0.0.0.0' });

      const res = await tools.post('/api/__quitquitquit', undefined, {
        headers: {
          Host: 'remote.dev.example:4000',
          Origin: 'https://evil.example.com',
        },
      });

      expect(res.status).toBe(403);
      expect(tools.onQuit).not.toHaveBeenCalled();
    });
  });
});
