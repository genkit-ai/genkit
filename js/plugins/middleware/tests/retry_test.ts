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
import { GenkitError, genkit } from 'genkit';
import { retry as coreRetry } from 'genkit/middleware';
import { describe, it } from 'node:test';
import { retry } from '../src/retry.js';

describe('retry re-export', () => {
  it('re-exports retry from genkit/middleware', async () => {
    assert.strictEqual(retry, coreRetry);

    let attempts = 0;
    const ai = genkit({});
    const pm = ai.defineModel({ name: 'reexportRetryModel' }, async () => {
      attempts++;
      if (attempts === 1) {
        throw new GenkitError({ status: 'UNAVAILABLE', message: 'retry me' });
      }
      return { message: { role: 'model', content: [{ text: 'ok' }] } };
    });

    const result = await ai.generate({
      model: pm,
      prompt: 'hello',
      use: [retry({ maxRetries: 2, initialDelayMs: 1, noJitter: true })],
    });
    assert.strictEqual(attempts, 2);
    assert.strictEqual(result.text, 'ok');
  });
});
