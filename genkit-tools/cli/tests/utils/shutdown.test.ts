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
import * as output from '../../src/utils/output.js';
import { registerShutdownHandlers } from '../../src/utils/shutdown.js';
import {
  SHUTDOWN_SIGNALS,
  mockProcessExit,
  trackSignalListeners,
} from '../fixtures/shutdown.js';

describe('registerShutdownHandlers', () => {
  let listeners: ReturnType<typeof trackSignalListeners>;

  beforeEach(() => {
    listeners = trackSignalListeners();
    vi.spyOn(output, 'flushStdio').mockResolvedValue(undefined);
  });

  afterEach(() => {
    listeners.restore();
    vi.restoreAllMocks();
  });

  it.each(SHUTDOWN_SIGNALS)(
    'runs cleanup once, flushes stdio, and exits 0 on %s',
    async (signal) => {
      const { exitPromise } = mockProcessExit();
      const onCleanup = vi.fn().mockResolvedValue(undefined);
      const shutdown = registerShutdownHandlers(onCleanup);

      listeners.emit(signal);
      listeners.emit(signal);

      expect(await exitPromise).toBe(0);
      expect(shutdown.isShuttingDown()).toBe(true);
      expect(onCleanup).toHaveBeenCalledTimes(1);
      expect(output.flushStdio).toHaveBeenCalledTimes(1);
    }
  );

  it('unregisters listeners and runs cleanup once on finish()', async () => {
    const onCleanup = vi.fn().mockResolvedValue(undefined);
    const shutdown = registerShutdownHandlers(onCleanup);

    await shutdown.finish();
    await shutdown.finish();

    expect(onCleanup).toHaveBeenCalledTimes(1);
    for (const sig of SHUTDOWN_SIGNALS) {
      expect(process.listeners(sig)).toHaveLength(
        listeners.before.get(sig)!.size
      );
    }
  });

  it('swallows cleanup errors and unregisters listeners in finish()', async () => {
    const onCleanup = vi.fn().mockRejectedValue(new Error('cleanup failed'));
    const shutdown = registerShutdownHandlers(onCleanup);

    await expect(shutdown.finish()).resolves.toBeUndefined();
    expect(onCleanup).toHaveBeenCalledTimes(1);
    for (const sig of SHUTDOWN_SIGNALS) {
      expect(process.listeners(sig)).toHaveLength(
        listeners.before.get(sig)!.size
      );
    }
  });

  it('catches onCleanup rejection during signal handling, flushes stdio, and exits 0', async () => {
    const { exitPromise } = mockProcessExit();
    const onCleanup = vi.fn().mockRejectedValue(new Error('stop failed'));
    registerShutdownHandlers(onCleanup);

    listeners.emit('SIGTERM');

    expect(await exitPromise).toBe(0);
    expect(onCleanup).toHaveBeenCalledTimes(1);
    expect(output.flushStdio).toHaveBeenCalledTimes(1);
  });
});
