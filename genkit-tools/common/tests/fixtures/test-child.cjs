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

'use strict';

const { spawn } = require('child_process');
const fs = require('fs');

const args = process.argv.slice(2);
const getArg = (prefix) => {
  const match = args.find((a) => a.startsWith(prefix));
  return match ? match.slice(prefix.length) : undefined;
};

const readyFile = getArg('--ready-file=');
const exitOnSigterm = getArg('--exit-on-sigterm=');

if (args.includes('--ignore-sigterm')) {
  process.on('SIGTERM', () => {});
} else if (exitOnSigterm !== undefined) {
  process.on('SIGTERM', () => process.exit(Number(exitOnSigterm)));
}

const payload = { childPid: process.pid };

if (args.includes('--spawn-grandchild')) {
  const grandchild = spawn(
    process.execPath,
    ['-e', 'setTimeout(() => {}, 60000)'],
    { stdio: 'ignore' }
  );
  payload.grandchildPid = grandchild.pid;
} else if (args.includes('--orphan-pipe')) {
  const grandchild = spawn(
    process.execPath,
    ['-e', 'setTimeout(() => {}, 60000)'],
    { stdio: 'inherit', detached: true }
  );
  grandchild.unref();
  payload.grandchildPid = grandchild.pid;
}

if (readyFile) {
  const tmpFile = `${readyFile}.tmp`;
  fs.writeFileSync(tmpFile, JSON.stringify(payload));
  fs.renameSync(tmpFile, readyFile);
}

if (args.includes('--orphan-pipe')) {
  console.error('CHILD_CRASH_WITH_ORPHAN');
  process.exitCode = 1;
} else {
  setTimeout(() => {}, 60000);
}
