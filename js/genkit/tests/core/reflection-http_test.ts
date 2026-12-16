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

import * as assert from 'assert';
import { describe, it } from 'node:test';
import { parseByteLimit } from '../../src/core/reflection-http.js';

describe('parseByteLimit', () => {
  it('parses sizes with units', () => {
    assert.strictEqual(parseByteLimit('30mb'), 30 * 1024 * 1024);
    assert.strictEqual(parseByteLimit('512KB'), 512 * 1024);
    assert.strictEqual(parseByteLimit('1.5kb'), 1536);
    assert.strictEqual(parseByteLimit(' 1 gb '), 1024 ** 3);
    assert.strictEqual(parseByteLimit('100b'), 100);
  });

  it('treats a bare number as bytes', () => {
    assert.strictEqual(parseByteLimit('2048'), 2048);
    assert.strictEqual(parseByteLimit(2048), 2048);
    assert.strictEqual(parseByteLimit(0), 0);
  });

  it('rejects what it cannot read rather than falling back', () => {
    for (const bad of ['', 'lots', '10tb', '-1', 'mb', '1e3'] as const) {
      assert.throws(() => parseByteLimit(bad), /Invalid body size limit/, bad);
    }
    assert.throws(() => parseByteLimit(-1), /Invalid body size limit/);
    assert.throws(() => parseByteLimit(Number.NaN), /Invalid body size limit/);
  });
});
