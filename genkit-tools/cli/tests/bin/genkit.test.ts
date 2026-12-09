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

const { mockStartCLI, mockHandleCliError, mockFlushStdio } = vi.hoisted(() => ({
  mockStartCLI: vi.fn<() => Promise<void>>(),
  mockHandleCliError: vi.fn<(err: unknown) => void>(),
  mockFlushStdio: vi.fn<() => Promise<void>>(),
}));

vi.mock('../../src/cli.js', () => ({
  startCLI: mockStartCLI,
}));

vi.mock('../../src/utils/errors.js', () => ({
  handleCliError: mockHandleCliError,
}));

vi.mock('../../src/utils/output.js', () => ({
  flushStdio: mockFlushStdio,
}));

describe('bin/genkit entrypoint', () => {
  let exitSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    vi.resetModules();
    vi.clearAllMocks();
    exitSpy = vi
      .spyOn(process, 'exit')
      .mockImplementation((() => undefined) as unknown as typeof process.exit);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('flushes stdio before exiting on successful startCLI completion', async () => {
    const events: string[] = [];
    mockStartCLI.mockImplementation(async () => {
      events.push('startCLI');
    });
    mockFlushStdio.mockImplementation(async () => {
      events.push('flushStdio');
    });
    exitSpy.mockImplementation(() => {
      events.push('exit');
      return undefined as never;
    });

    await import('../../src/bin/genkit.js');
    await vi.waitFor(() => {
      expect(exitSpy).toHaveBeenCalledOnce();
    });

    expect(mockHandleCliError).not.toHaveBeenCalled();
    expect(events).toEqual(['startCLI', 'flushStdio', 'exit']);
  });

  it('handles errors and flushes stdio before exiting when startCLI rejects', async () => {
    const events: string[] = [];
    const boom = new Error('boom');
    mockStartCLI.mockImplementation(async () => {
      events.push('startCLI');
      throw boom;
    });
    mockHandleCliError.mockImplementation(() => {
      events.push('handleCliError');
    });
    mockFlushStdio.mockImplementation(async () => {
      events.push('flushStdio');
    });
    exitSpy.mockImplementation(() => {
      events.push('exit');
      return undefined as never;
    });

    await import('../../src/bin/genkit.js');
    await vi.waitFor(() => {
      expect(exitSpy).toHaveBeenCalledOnce();
    });

    expect(mockHandleCliError).toHaveBeenCalledExactlyOnceWith(boom);
    expect(events).toEqual([
      'startCLI',
      'handleCliError',
      'flushStdio',
      'exit',
    ]);
  });
});
