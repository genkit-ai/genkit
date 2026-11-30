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

import axios from 'axios';
import getPort from 'get-port';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type MockInstance,
} from 'vitest';
import type { BaseRuntimeManager } from '../../src/manager/manager.js';
import { startServer } from '../../src/server/server.js';
import * as analytics from '../../src/utils/analytics.js';

describe('Tools Server', () => {
  let port: number;
  let serverPromise: Promise<void>;
  let mockManager: any;

  beforeEach(async () => {
    port = await getPort();
    mockManager = {
      projectRoot: './',
      disableRealtimeTelemetry: false,
      runAction: vi.fn(),
      streamTrace: vi.fn(),
      listActions: vi.fn(),
      listTraces: vi.fn(),
      getTrace: vi.fn(),
      getMostRecentRuntime: vi.fn(),
      listRuntimes: vi.fn(),
      onRuntimeEvent: vi.fn(),
      cancelAction: vi.fn(),
    };
    serverPromise = startServer(mockManager as BaseRuntimeManager, port);
  });

  /** Shuts a server down through its quit endpoint and waits for it to close. */
  async function stopServer(baseUrl: string, running: Promise<void>) {
    const exitSpy = vi
      .spyOn(process, 'exit')
      .mockImplementation((_code?: any) => {
        return undefined as never;
      });
    try {
      await axios.post(`${baseUrl}/api/__quitquitquit`);
    } catch {
      // Ignore
    }
    await running;
    exitSpy.mockRestore();
  }

  afterEach(async () => {
    await stopServer(`http://localhost:${port}`, serverPromise);
  });

  it('should handle runAction', async () => {
    mockManager.runAction.mockResolvedValue({ result: 'bar' });

    let response;
    try {
      response = await axios.post(`http://localhost:${port}/api/runAction`, {
        key: 'foo',
        input: 'bar',
      });
    } catch (e: any) {
      throw new Error(`runAction failed: ${e.message}`, { cause: e });
    }

    expect(response.data.result).toBe('bar');
    expect(mockManager.runAction).toHaveBeenCalledWith(
      expect.objectContaining({ key: 'foo' }),
      undefined,
      expect.any(Function)
    );
  });

  it('should handle bidi streaming', async () => {
    let inputStream: AsyncIterable<any> | undefined;
    let finishAction: (() => void) | undefined;

    mockManager.runAction.mockImplementation(
      async (input: any, cb: any, trace: any, stream: any) => {
        inputStream = stream;
        await new Promise<void>((resolve) => {
          finishAction = resolve;
        });
        return { result: 'done' };
      }
    );

    const responsePromise = axios
      .post(
        `http://localhost:${port}/api/streamAction?bidi=true`,
        { key: 'bidi' },
        { responseType: 'stream' }
      )
      .catch((e) => {
        throw new Error(`Stream action failed: ${e.message}`);
      });

    // Wait for runAction to be called
    while (!inputStream) {
      await new Promise((r) => setTimeout(r, 10));
    }

    const traceId = 'test-trace-id';
    // Get the onTraceId callback from the mock call args
    const [_inputArg, cb, onTraceIdCallback] =
      mockManager.runAction.mock.calls[0];
    onTraceIdCallback(traceId);

    // Collect input chunks in background
    const chunks: any[] = [];
    const collectPromise = (async () => {
      for await (const chunk of inputStream!) {
        chunks.push(chunk);
      }
    })();

    // Now send input
    try {
      await axios.post(`http://localhost:${port}/api/sendBidiInput`, {
        traceId,
        chunk: 'input1',
      });

      await axios.post(`http://localhost:${port}/api/endBidiInput`, {
        traceId,
      });
    } catch (e: any) {
      throw new Error(`send/end input failed: ${e.message}`, { cause: e });
    }

    await collectPromise;
    expect(chunks).toEqual(['input1']);

    // Emit output chunk
    if (cb) cb({ result: 'chunk1' });

    // Finish action
    finishAction!();

    const response = await responsePromise;
    const stream = response.data;
    const outputChunks: string[] = [];
    for await (const chunk of stream) {
      outputChunks.push(chunk.toString());
    }
    const output = outputChunks.join('');
    expect(output).toContain('chunk1');
    expect(output).toContain('done');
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

    it('should record analytics event for runAction with valid string key', async () => {
      mockManager.runAction.mockResolvedValue({ result: 'bar' });

      await axios.post(`http://localhost:${port}/api/runAction`, {
        key: '/flow/foo',
        input: 'bar',
      });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'runAction',
            action: 'flow',
            status: 'success',
          }),
        })
      );
    });

    it('should record analytics event for runAction with non-string key as unknown action', async () => {
      mockManager.runAction.mockResolvedValue({ result: 'bar' });

      await axios.post(`http://localhost:${port}/api/runAction`, {
        key: 123,
        input: 'bar',
      });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'runAction',
            action: 'unknown',
            status: 'success',
          }),
        })
      );
    });

    it('should record analytics event with full path specifically for /util/generate while splitting other util actions', async () => {
      mockManager.runAction.mockResolvedValue({ result: 'bar' });

      await axios.post(`http://localhost:${port}/api/runAction`, {
        key: '/util/generate',
        input: 'bar',
      });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'runAction',
            action: '/util/generate',
            status: 'success',
          }),
        })
      );

      await axios.post(`http://localhost:${port}/api/runAction`, {
        key: '/util/other',
        input: 'bar',
      });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'runAction',
            action: 'util',
            status: 'success',
          }),
        })
      );
    });

    it('should record analytics event for streamTrace', async () => {
      mockManager.streamTrace.mockImplementation(
        async (_opts: any, cb: any) => {
          cb({ traceId: 'test-trace' });
        }
      );
      await axios.post(`http://localhost:${port}/api/streamTrace`, {
        traceId: 'test-trace',
      });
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

    it('should record failure analytics event for sendBidiInput when stream is not found', async () => {
      await axios.post(
        `http://localhost:${port}/api/sendBidiInput`,
        {
          traceId: 'non-existent',
          chunk: 'test',
        },
        { validateStatus: () => true }
      );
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

    it('should record failure analytics event for endBidiInput when stream is not found', async () => {
      await axios.post(
        `http://localhost:${port}/api/endBidiInput`,
        {
          traceId: 'non-existent',
        },
        { validateStatus: () => true }
      );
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

    it('should record failure analytics event for runAction when action fails', async () => {
      mockManager.runAction.mockRejectedValue({
        data: { message: 'Action failed' },
      });

      await axios.post(
        `http://localhost:${port}/api/runAction`,
        { key: '/flow/foo', input: 'bar' },
        { validateStatus: () => true }
      );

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

    it('should record success analytics event for streamAction', async () => {
      mockManager.runAction.mockImplementation(async (_input: any, cb: any) => {
        if (cb) cb({ result: 'chunk' });
        return { result: 'done' };
      });

      await axios.post(
        `http://localhost:${port}/api/streamAction`,
        { key: '/flow/foo', input: 'bar' },
        { responseType: 'stream' }
      );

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

    it('should record failure analytics event for streamAction on error', async () => {
      mockManager.runAction.mockRejectedValue({
        data: { message: 'Stream error' },
      });

      await axios.post(
        `http://localhost:${port}/api/streamAction`,
        { key: '/flow/foo', input: 'bar' },
        { validateStatus: () => true }
      );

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

    it('should record success analytics event for sendBidiInput when stream exists', async () => {
      let inputStream: AsyncIterable<any> | undefined;
      let finishAction: (() => void) | undefined;

      mockManager.runAction.mockImplementation(
        async (_input: any, _cb: any, onTraceId: any, stream: any) => {
          inputStream = stream;
          if (onTraceId) onTraceId('bidi-send-trace-id');
          await new Promise<void>((resolve) => {
            finishAction = resolve;
          });
          return { result: 'done' };
        }
      );

      const streamActionPromise = axios.post(
        `http://localhost:${port}/api/streamAction?bidi=true`,
        { key: '/flow/bidiFlow' },
        { responseType: 'stream' }
      );

      while (!inputStream) {
        await new Promise((r) => setTimeout(r, 10));
      }

      await axios.post(`http://localhost:${port}/api/sendBidiInput`, {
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

      await axios
        .post(`http://localhost:${port}/api/endBidiInput`, {
          traceId: 'bidi-send-trace-id',
        })
        .catch(() => {});
      if (finishAction) finishAction();
      await streamActionPromise.catch(() => {});
    });

    it('should record success analytics event for endBidiInput when stream exists', async () => {
      let inputStream: AsyncIterable<any> | undefined;
      let finishAction: (() => void) | undefined;

      mockManager.runAction.mockImplementation(
        async (_input: any, _cb: any, onTraceId: any, stream: any) => {
          inputStream = stream;
          if (onTraceId) onTraceId('bidi-end-trace-id');
          await new Promise<void>((resolve) => {
            finishAction = resolve;
          });
          return { result: 'done' };
        }
      );

      const streamActionPromise = axios.post(
        `http://localhost:${port}/api/streamAction?bidi=true`,
        { key: '/flow/bidiFlow' },
        { responseType: 'stream' }
      );

      while (!inputStream) {
        await new Promise((r) => setTimeout(r, 10));
      }

      await axios.post(`http://localhost:${port}/api/endBidiInput`, {
        traceId: 'bidi-end-trace-id',
      });

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'endBidiInput',
            status: 'success',
          }),
        })
      );

      if (finishAction) finishAction();
      await streamActionPromise.catch(() => {});
    });

    it('should record failure analytics event for streamTrace when traceId is missing or stream throws', async () => {
      await axios.post(
        `http://localhost:${port}/api/streamTrace`,
        {},
        { validateStatus: () => true }
      );

      expect(recordSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          name: 'tools_request',
          parameters: expect.objectContaining({
            route: 'streamTrace',
            status: 'failure',
          }),
        })
      );

      mockManager.streamTrace.mockRejectedValue({
        data: { message: 'Trace not found' },
      });
      await axios.post(
        `http://localhost:${port}/api/streamTrace`,
        { traceId: 'bad-trace' },
        { validateStatus: () => true }
      );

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

    it('should record analytics event for sendPageView', async () => {
      const recordDirectSpy = vi.spyOn(analytics, 'record');

      await axios.get(
        `http://localhost:${port}/api/sendPageView?input=${encodeURIComponent(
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

    it('should record analytics event for sendSelectContent', async () => {
      const recordDirectSpy = vi.spyOn(analytics, 'record');

      await axios.get(
        `http://localhost:${port}/api/sendSelectContent?input=${encodeURIComponent(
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

  describe('state-changing procedures', () => {
    beforeEach(() => {
      mockManager.processManager = {
        restart: vi.fn(async () => {}),
        kill: vi.fn(async () => {}),
      };
    });

    it('should honor a same-origin restart from the Dev UI', async () => {
      const response = await axios.get(
        `http://localhost:${port}/api/restartAppProcess`,
        { headers: { 'sec-fetch-site': 'same-origin' } }
      );

      expect(response.status).toBe(200);
      expect(mockManager.processManager.restart).toHaveBeenCalledTimes(1);
    });

    it('should honor a non-browser restart with no fetch metadata', async () => {
      const response = await axios.get(
        `http://127.0.0.1:${port}/api/restartAppProcess`
      );

      expect(response.status).toBe(200);
      expect(mockManager.processManager.restart).toHaveBeenCalledTimes(1);
    });

    it.each([
      {
        name: 'a cross-site restart',
        procedure: 'restartAppProcess',
        site: 'cross-site',
      },
      {
        name: 'a cross-site kill',
        procedure: 'killAppProcess',
        site: 'cross-site',
      },
      {
        name: 'a same-site kill',
        procedure: 'killAppProcess',
        site: 'same-site',
      },
      {
        name: 'a rebinding kill that carries a foreign Host',
        procedure: 'killAppProcess',
        site: 'same-origin',
        host: 'evil.test',
      },
    ])('should refuse $name', async ({ procedure, site, host }) => {
      await expect(
        axios.get(`http://127.0.0.1:${port}/api/${procedure}`, {
          headers: {
            'sec-fetch-site': site,
            ...(host && { Host: `${host}:${port}` }),
          },
        })
      ).rejects.toMatchObject({ response: { status: 403 } });

      expect(mockManager.processManager.restart).not.toHaveBeenCalled();
      expect(mockManager.processManager.kill).not.toHaveBeenCalled();
    });

    describe('when the server is bound to a non-loopback host', () => {
      let exposedPort: number;
      let exposedServer: Promise<void>;

      beforeEach(async () => {
        exposedPort = await getPort();
        exposedServer = startServer(
          mockManager as BaseRuntimeManager,
          exposedPort,
          '0.0.0.0'
        );
      });

      afterEach(async () => {
        await stopServer(`http://127.0.0.1:${exposedPort}`, exposedServer);
      });

      it('should honor a kill that carries a non-loopback Host', async () => {
        const response = await axios.get(
          `http://127.0.0.1:${exposedPort}/api/killAppProcess`,
          {
            headers: {
              Host: `devbox.example:${exposedPort}`,
              'sec-fetch-site': 'same-origin',
            },
          }
        );

        expect(response.status).toBe(200);
        expect(mockManager.processManager.kill).toHaveBeenCalledTimes(1);
      });

      it('should still refuse a cross-site kill', async () => {
        await expect(
          axios.get(`http://127.0.0.1:${exposedPort}/api/killAppProcess`, {
            headers: { 'sec-fetch-site': 'cross-site' },
          })
        ).rejects.toMatchObject({ response: { status: 403 } });

        expect(mockManager.processManager.kill).not.toHaveBeenCalled();
      });
    });
  });
});
