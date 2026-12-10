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

// Runs depcruise with the given arguments and fails if it cruised nothing.
//
// dependency-cruiser only parses .ts files when it can load a TypeScript
// version it supports (it resolves `typescript` from its own install, so it
// does not see this package's version). Otherwise it skips them and reports
// "no dependency violations found (0 modules ...)" with exit code 0, which
// would turn this lint into a silent no-op.

import { spawnSync } from 'node:child_process';

// Default `err` output. The module count is read from its summary line
// ("... (189 modules, 801 dependencies cruised)" or "... 189 modules, 801
// dependencies cruised."), so a change in that wording also fails loudly
// rather than passing.
const run = spawnSync('depcruise', process.argv.slice(2), {
  encoding: 'utf8',
  stdio: ['inherit', 'pipe', 'inherit'],
  // pnpm installs .cmd shims on Windows, which need a shell to run.
  shell: process.platform === 'win32',
});
if (run.error) throw run.error;
process.stdout.write(run.stdout);
// A non-zero exit (violations, bad config or flags) already explains itself.
if (run.status !== 0) {
  process.exit(run.status ?? 1);
}

const cruised = /\b(\d+) modules, \d+ dependencies cruised/.exec(run.stdout);
if (!cruised || Number(cruised[1]) === 0) {
  console.error(
    'depcruise cruised no modules. Check `depcruise --info`: it most likely ' +
      'cannot load a supported TypeScript version.'
  );
  process.exit(1);
}
process.exit(0);
