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

import { startServer } from '@genkit-ai/tools-common/server';
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import fs from 'fs';
import { startManager } from '../utils/manager-utils.js';

function redirectStdoutToFile(logFile: string) {
  const myLogFileStream = fs.createWriteStream(logFile);

  const originalStdout = process.stdout.write.bind(process.stdout);
  const writeStdout: typeof process.stdout.write = (
    chunk: string | Uint8Array,
    encodingOrCb?: BufferEncoding | ((err?: Error | null) => void),
    cb?: (err?: Error | null) => void
  ): boolean => {
    if (typeof encodingOrCb === 'function') {
      myLogFileStream.write(chunk);
      return originalStdout(chunk, encodingOrCb);
    }
    if (encodingOrCb !== undefined) {
      myLogFileStream.write(chunk, encodingOrCb);
      return originalStdout(chunk, encodingOrCb, cb);
    }
    myLogFileStream.write(chunk);
    return cb ? originalStdout(chunk, cb) : originalStdout(chunk);
  };

  process.stdout.write = writeStdout;
  process.stderr.write = process.stdout.write;
}

export const SERVER_HARNESS_COMMAND = '__server-harness' as const;

export const serverHarness = new Command('__server-harness')
  .argument('<port>', 'Port to serve on')
  .argument('<logFile>', 'Log file path')
  .action(async (port: string, logFile: string) => {
    redirectStdoutToFile(logFile);

    process.on('error', (error): void => {
      logger.error(`Error in tools process: ${error}`);
    });
    process.on('uncaughtException', (err, somethingelse) => {
      logger.error(`Uncaught error in tools process: ${err} ${somethingelse}`);
    });
    process.on('unhandledRejection', (reason, _p) => {
      logger.error(`Unhandled rejection in tools process: ${String(reason)}`);
    });

    const portNum = Number.parseInt(port) || 4100;
    const manager = await startManager({
      projectRoot: await findProjectRoot(),
      manageHealth: true,
    });
    await startServer(manager, portNum);
  });
