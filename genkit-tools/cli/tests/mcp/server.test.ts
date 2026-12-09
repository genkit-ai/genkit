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

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { mockConnect, mockKill, mockInnerServer } = vi.hoisted(() => ({
  mockConnect: vi.fn<() => Promise<void>>().mockResolvedValue(undefined),
  mockKill: vi.fn<() => Promise<void>>().mockResolvedValue(undefined),
  mockInnerServer: {
    onclose: undefined as (() => void) | undefined,
  },
}));

vi.mock('@modelcontextprotocol/sdk/server/mcp.js', () => ({
  McpServer: vi.fn(function () {
    return {
      server: mockInnerServer,
      connect: mockConnect,
    };
  }),
}));

vi.mock('@modelcontextprotocol/sdk/server/stdio.js', () => ({
  StdioServerTransport: vi.fn(function () {
    return {};
  }),
}));

vi.mock('../../src/mcp/docs.js', () => ({
  defineDocsTool: vi.fn().mockResolvedValue(undefined),
}));

vi.mock('../../src/mcp/flows.js', () => ({
  defineFlowTools: vi.fn(),
}));

vi.mock('../../src/mcp/runtime.js', () => ({
  defineRuntimeTools: vi.fn(),
}));

vi.mock('../../src/mcp/trace.js', () => ({
  defineTraceTools: vi.fn(),
}));

vi.mock('../../src/mcp/utils.js', () => ({
  McpRuntimeManager: vi.fn(function () {
    return { kill: mockKill };
  }),
}));

import { startMcpServer } from '../../src/mcp/server.js';

describe('startMcpServer', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockInnerServer.onclose = undefined;
    vi.spyOn(process.stderr, 'write').mockImplementation(() => true);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('kills the manager and resolves without calling process.exit on transport close', async () => {
    const exitSpy = vi
      .spyOn(process, 'exit')
      .mockImplementation((() => undefined) as unknown as typeof process.exit);

    const serverPromise = startMcpServer({
      projectRoot: '/mock/root',
      explicitProjectRoot: false,
    });

    await vi.waitFor(() => {
      expect(mockInnerServer.onclose).toBeTypeOf('function');
    });

    mockInnerServer.onclose?.();
    await expect(serverPromise).resolves.toBeUndefined();

    expect(mockKill).toHaveBeenCalledOnce();
    expect(exitSpy).not.toHaveBeenCalled();
  });

  it('runs cleanup only once if close fires more than once', async () => {
    const serverPromise = startMcpServer({
      projectRoot: '/mock/root',
      explicitProjectRoot: false,
    });

    await vi.waitFor(() => {
      expect(mockInnerServer.onclose).toBeTypeOf('function');
    });

    mockInnerServer.onclose?.();
    mockInnerServer.onclose?.();
    await serverPromise;

    expect(mockKill).toHaveBeenCalledOnce();
  });
});
