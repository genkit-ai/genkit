#!/usr/bin/env node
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

/** Shim wrapper for genkit CLI */

import { startCLI } from '../cli.js';
import { handleCliError } from '../utils/errors.js';
import { flushStdio } from '../utils/output.js';

void (async () => {
  try {
    await startCLI();
  } catch (err) {
    handleCliError(err);
  } finally {
    await flushStdio();
  }
  process.exit();
})();
