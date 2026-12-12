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
import { toJsonSchema } from 'genkit/schema';
import { describe, it } from 'node:test';
import {
  HarmProbability,
  isObject,
  openEnum,
  type SafetyRating,
} from '../../src/common/types.js';

describe('isObject', () => {
  it('accepts plain objects', () => {
    assert.strictEqual(isObject({}), true);
    assert.strictEqual(isObject({ a: 1 }), true);
  });

  it('rejects arrays', () => {
    // Arrays aren't records: config like `googleSearch: [...]` must fail
    // with a clear error instead of being read as an object.
    assert.strictEqual(isObject([]), false);
    assert.strictEqual(isObject([{ a: 1 }]), false);
  });

  it('rejects null and non-objects', () => {
    assert.strictEqual(isObject(null), false);
    assert.strictEqual(isObject(undefined), false);
    assert.strictEqual(isObject('text'), false);
    assert.strictEqual(isObject(1), false);
    assert.strictEqual(isObject(true), false);
  });
});

describe('openEnum', () => {
  const schema = openEnum(['LOW', 'HIGH']);

  it('accepts the listed values', () => {
    assert.strictEqual(schema.safeParse('LOW').success, true);
    assert.strictEqual(schema.safeParse('HIGH').success, true);
  });

  it('accepts other strings unchanged (values added to the API later)', () => {
    const result = schema.safeParse('XHIGH');
    assert.strictEqual(result.success, true);
    assert.strictEqual(result.data, 'XHIGH');
  });

  it('rejects non-strings', () => {
    assert.strictEqual(schema.safeParse(1).success, false);
    assert.strictEqual(schema.safeParse(null).success, false);
    assert.strictEqual(schema.safeParse({}).success, false);
  });

  it('describes itself as a string in JSON schema', () => {
    // Used for config validation and Dev UI forms: the open branch must be
    // { type: 'string' }, not {} (which accepts any type).
    assert.deepStrictEqual(toJsonSchema({ schema }), {
      $schema: 'http://json-schema.org/draft-07/schema#',
      anyOf: [{ type: 'string', enum: ['LOW', 'HIGH'] }, { type: 'string' }],
    });
  });
});

describe('SafetyRating', () => {
  // Mostly a type check: ratings from message.metadata can be compared with
  // string literals or the enum, and values added to the API later fit.
  it('accepts string values, enum values and later values', () => {
    const ratings: SafetyRating[] = [
      { category: 'HARM_CATEGORY_HARASSMENT', probability: 'HIGH' },
      { probability: HarmProbability.LOW, severity: 'HARM_SEVERITY_LOW' },
      { category: 'HARM_CATEGORY_JAILBREAK', probability: 'VERY_HIGH' },
    ];
    assert.deepStrictEqual(
      ratings.map(
        (r) => r.probability === 'HIGH' || r.probability === HarmProbability.LOW
      ),
      [true, true, false]
    );
  });
});
