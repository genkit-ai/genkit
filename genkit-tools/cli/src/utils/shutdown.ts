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

import { logger } from '@genkit-ai/tools-common/utils';
import { flushStdio } from './output.js';

export interface ShutdownController {
  /** Whether a termination signal or explicit shutdown has started. */
  isShuttingDown: () => boolean;
  /**
   * Unregisters signal listeners and awaits the single idempotent cleanup,
   * logging any cleanup errors instead of masking an earlier failure.
   */
  finish: () => Promise<void>;
}

const SHUTDOWN_SIGNALS: readonly NodeJS.Signals[] = [
  'SIGINT',
  'SIGTERM',
  'SIGHUP',
];

/**
 * Registers `SIGINT`, `SIGTERM`, and `SIGHUP` handlers that idempotently run
 * `onCleanup`, flush stdio, and exit with code 0.
 *
 * Uses `process.on` (not `process.once`) so `signal-exit` in transitive
 * dependencies sees an active listener and does not synchronously re-kill the
 * process before async cleanup completes. Callers must await `finish()` in a
 * `finally` block to unregister the listeners and guarantee cleanup.
 */
export function registerShutdownHandlers(
  onCleanup: () => Promise<void>
): ShutdownController {
  let shuttingDown = false;
  let cleanupPromise: Promise<void> | undefined;

  const cleanup = (): Promise<void> => {
    shuttingDown = true;
    if (!cleanupPromise) {
      cleanupPromise = Promise.resolve().then(onCleanup);
    }
    return cleanupPromise;
  };

  const onSignal = (signal: NodeJS.Signals) => {
    if (shuttingDown) return;
    logger.debug(`Received ${signal}, shutting down...`);
    void (async () => {
      try {
        await cleanup();
      } catch (err) {
        logger.debug(`Error during shutdown: ${String(err)}`);
      } finally {
        await flushStdio();
        process.exit(0);
      }
    })();
  };

  for (const signal of SHUTDOWN_SIGNALS) {
    process.on(signal, onSignal);
  }

  return {
    isShuttingDown: () => shuttingDown,
    finish: async () => {
      try {
        await cleanup();
      } catch (err) {
        logger.debug(`Error during cleanup: ${String(err)}`);
      } finally {
        for (const signal of SHUTDOWN_SIGNALS) {
          process.off(signal, onSignal);
        }
      }
    },
  };
}
