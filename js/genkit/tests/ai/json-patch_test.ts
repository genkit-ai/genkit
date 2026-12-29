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

import assert from 'node:assert';
import { describe, it } from 'node:test';
import { applyPatch, diff, type JsonPatch } from '../../src/ai/json-patch.js';

/** Asserts that applying `diff(a, b)` to `a` yields `b`. */
function assertRoundTrip(a: unknown, b: unknown) {
  const patch = diff(a, b);
  assert.deepStrictEqual(applyPatch(a, patch), b);
}

describe('json-patch', () => {
  describe('diff', () => {
    it('returns an empty patch for equal values', () => {
      assert.deepStrictEqual(diff({ a: 1 }, { a: 1 }), []);
      assert.deepStrictEqual(diff([1, 2], [1, 2]), []);
      assert.deepStrictEqual(diff('x', 'x'), []);
    });

    it('replaces a changed primitive member', () => {
      assert.deepStrictEqual(diff({ a: 1 }, { a: 2 }), [
        { op: 'replace', path: '/a', value: 2 },
      ]);
    });

    it('adds a new member', () => {
      assert.deepStrictEqual(diff({ a: 1 }, { a: 1, b: 2 }), [
        { op: 'add', path: '/b', value: 2 },
      ]);
    });

    it('removes a deleted member', () => {
      assert.deepStrictEqual(diff({ a: 1, b: 2 }, { a: 1 }), [
        { op: 'remove', path: '/b' },
      ]);
    });

    it('treats an undefined-valued member as absent (no op)', () => {
      // JSON.stringify drops undefined members, so { a: 1, b: undefined } and
      // { a: 1 } are equivalent - the diff must be empty in both directions.
      assert.deepStrictEqual(diff({ a: 1 }, { a: 1, b: undefined }), []);
      assert.deepStrictEqual(diff({ a: 1, b: undefined }, { a: 1 }), []);
      assert.deepStrictEqual(
        diff({ a: 1, b: undefined }, { a: 1, b: undefined }),
        []
      );
    });

    it('does not emit valueless ops for nested undefined members', () => {
      // Regression: a reconstructed parent ({}) vs a live object carrying an
      // explicit `metadata: undefined` must not emit a bogus `add` with no
      // value.
      assert.deepStrictEqual(
        diff(
          { messages: [{ role: 'user' }] },
          {
            messages: [{ role: 'user', metadata: undefined }],
          }
        ),
        []
      );
    });

    it('emits a remove when a member becomes undefined', () => {
      assert.deepStrictEqual(diff({ a: 1, b: 2 }, { a: 1, b: undefined }), [
        { op: 'remove', path: '/b' },
      ]);
    });

    it('emits an add when a member changes from undefined to a value', () => {
      assert.deepStrictEqual(diff({ a: 1, b: undefined }, { a: 1, b: 2 }), [
        { op: 'add', path: '/b', value: 2 },
      ]);
    });

    it('diffs nested objects', () => {
      assert.deepStrictEqual(
        diff({ a: { b: { c: 1 } } }, { a: { b: { c: 2 } } }),
        [{ op: 'replace', path: '/a/b/c', value: 2 }]
      );
    });

    it('appends array items using the "-" token', () => {
      assert.deepStrictEqual(diff({ items: [1] }, { items: [1, 2, 3] }), [
        { op: 'add', path: '/items/-', value: 2 },
        { op: 'add', path: '/items/-', value: 3 },
      ]);
    });

    it('removes trailing array items from the tail', () => {
      assert.deepStrictEqual(diff({ items: [1, 2, 3] }, { items: [1] }), [
        { op: 'remove', path: '/items/2' },
        { op: 'remove', path: '/items/1' },
      ]);
    });

    it('emits a whole-document replace when the root type changes', () => {
      assert.deepStrictEqual(diff({ a: 1 }, [1, 2]), [
        { op: 'replace', path: '', value: [1, 2] },
      ]);
      assert.deepStrictEqual(diff('hello', 42), [
        { op: 'replace', path: '', value: 42 },
      ]);
    });

    it('escapes JSON Pointer tokens (~ and /)', () => {
      assert.deepStrictEqual(diff({}, { 'a/b': 1, 'c~d': 2 }), [
        { op: 'add', path: '/a~1b', value: 1 },
        { op: 'add', path: '/c~0d', value: 2 },
      ]);
    });

    it('round-trips a variety of mutations', () => {
      assertRoundTrip(
        { status: 'a', items: [1, 2], nested: { x: 1 } },
        { status: 'b', items: [1, 2, 3], nested: { x: 1, y: 2 } }
      );
      assertRoundTrip({ a: 1, b: 2 }, { b: 2 });
      assertRoundTrip(undefined, { a: 1 });
      assertRoundTrip({ a: 1 }, undefined);
    });
  });

  describe('applyPatch', () => {
    it('does not mutate the input document', () => {
      const doc = { a: 1 };
      applyPatch(doc, [{ op: 'replace', path: '/a', value: 2 }]);
      assert.deepStrictEqual(doc, { a: 1 });
    });

    it('applies a whole-document replace at the root', () => {
      assert.deepStrictEqual(
        applyPatch({ a: 1 }, [
          { op: 'replace', path: '', value: { b: 2 } },
        ] as JsonPatch),
        { b: 2 }
      );
    });

    it('initializes a missing parent when adding (lenient)', () => {
      assert.deepStrictEqual(
        applyPatch(undefined, [{ op: 'add', path: '/status', value: 'x' }]),
        { status: 'x' }
      );
      assert.deepStrictEqual(
        applyPatch({}, [{ op: 'replace', path: '/a/b', value: 1 }]),
        { a: { b: 1 } }
      );
    });

    it('treats removing a missing member as a no-op', () => {
      assert.deepStrictEqual(
        applyPatch({ a: 1 }, [{ op: 'remove', path: '/missing' }]),
        { a: 1 }
      );
    });

    it('honors test operations', () => {
      assert.deepStrictEqual(
        applyPatch({ a: 1 }, [{ op: 'test', path: '/a', value: 1 }]),
        { a: 1 }
      );
      assert.throws(() =>
        applyPatch({ a: 1 }, [{ op: 'test', path: '/a', value: 2 }])
      );
    });

    it('supports move and copy', () => {
      assert.deepStrictEqual(
        applyPatch({ a: 1 }, [{ op: 'move', from: '/a', path: '/b' }]),
        { b: 1 }
      );
      assert.deepStrictEqual(
        applyPatch({ a: 1 }, [{ op: 'copy', from: '/a', path: '/b' }]),
        { a: 1, b: 1 }
      );
    });

    it('appends to arrays via the "-" token', () => {
      assert.deepStrictEqual(
        applyPatch({ items: [1] }, [{ op: 'add', path: '/items/-', value: 2 }]),
        { items: [1, 2] }
      );
    });
  });

  // Keys that collide with `Object.prototype` members (or look like prototype
  // plumbing) are ordinary data, e.g. F1 state like { constructor: 'Ferrari' }.
  describe('keys shadowing Object.prototype members', () => {
    const keys = [
      'constructor',
      'prototype',
      'toString',
      'valueOf',
      'hasOwnProperty',
    ];

    for (const key of keys) {
      it(`diffs "${key}" as an add / replace / remove`, () => {
        assert.deepStrictEqual(diff({}, { [key]: 'a' }), [
          { op: 'add', path: `/${key}`, value: 'a' },
        ]);
        assert.deepStrictEqual(diff({ [key]: 'a' }, { [key]: 'b' }), [
          { op: 'replace', path: `/${key}`, value: 'b' },
        ]);
        assert.deepStrictEqual(diff({ [key]: 'a' }, {}), [
          { op: 'remove', path: `/${key}` },
        ]);
      });

      it(`round-trips "${key}" through diff and applyPatch`, () => {
        assertRoundTrip({ team: 'x' }, { team: 'x', [key]: 'a' });
        assertRoundTrip({ team: 'x', [key]: 'a' }, { team: 'x', [key]: 'b' });
        assertRoundTrip({ team: 'x', [key]: 'a' }, { team: 'y' });
        assertRoundTrip({ [key]: { nested: 1 } }, { [key]: { nested: 2 } });
      });

      it(`applies add / replace / remove / move / copy / test on "${key}"`, () => {
        let doc: Record<string, unknown> = applyPatch({}, [
          { op: 'add', path: `/${key}`, value: 'a' },
        ]);
        assert.deepStrictEqual(doc, { [key]: 'a' });
        assert.ok(Object.hasOwn(doc, key));

        doc = applyPatch(doc, [
          { op: 'test', path: `/${key}`, value: 'a' },
          { op: 'replace', path: `/${key}`, value: 'b' },
          { op: 'copy', from: `/${key}`, path: '/copied' },
        ]);
        assert.deepStrictEqual(doc, { [key]: 'b', copied: 'b' });

        doc = applyPatch(doc, [
          { op: 'move', from: `/${key}`, path: '/moved' },
        ]);
        assert.deepStrictEqual(doc, { copied: 'b', moved: 'b' });

        doc = applyPatch(doc, [
          { op: 'move', from: '/moved', path: `/${key}` },
          { op: 'remove', path: `/${key}` },
        ]);
        assert.deepStrictEqual(doc, { copied: 'b' });
      });

      it(`reads an inherited "${key}" as missing`, () => {
        // An absent key must not resolve to the Object.prototype member.
        const copied: { a: number; b?: unknown } = applyPatch({ a: 1 }, [
          { op: 'copy', from: `/${key}`, path: '/b' },
        ]);
        assert.strictEqual(copied.b, undefined);
        // A valueless `test` only passes when the member is absent.
        assert.deepStrictEqual(
          applyPatch({ a: 1 }, [{ op: 'test', path: `/${key}` }]),
          { a: 1 }
        );
      });
    }

    it('treats an own key and an inherited member as different', () => {
      // `{}.constructor` is `Object`, which must not count as a present member.
      assert.deepStrictEqual(diff({ constructor: 1 }, {}), [
        { op: 'remove', path: '/constructor' },
      ]);
      assert.deepStrictEqual(diff({}, {}), []);
      assert.deepStrictEqual(diff({ a: { toString: 1 } }, { a: {} }), [
        { op: 'remove', path: '/a/toString' },
      ]);
    });

    it('streams the custom state sequence from a server', () => {
      // First patch of a turn is a whole-document replace, then diffs.
      const states: Record<string, string>[] = [
        { team: 'x', constructor: 'Ferrari' },
        { team: 'x', constructor: 'McLaren' },
        { team: 'y' },
      ];
      let client: unknown = applyPatch(undefined, [
        { op: 'replace', path: '', value: states[0] },
      ]);
      for (let i = 1; i < states.length; i++) {
        client = applyPatch(client, diff(states[i - 1], states[i]));
        assert.deepStrictEqual(client, states[i]);
      }
      assert.deepStrictEqual(client, { team: 'y' });
    });

    it('does not read members of primitive values', () => {
      // Object.hasOwn('abc', 'length') and Object.hasOwn('abc', '0') are true,
      // so own-member reads alone would not stop a pointer at a string.
      const doc = { s: 'abc', n: 5 };
      const result = applyPatch(doc, [
        { op: 'copy', from: '/s/length', path: '/length' },
        { op: 'copy', from: '/s/0', path: '/first' },
        { op: 'move', from: '/s/1', path: '/second' },
        { op: 'copy', from: '/n/toFixed', path: '/toFixed' },
        { op: 'test', path: '/s/length' },
        { op: 'remove', path: '/s/0' },
      ]);
      assert.deepStrictEqual(result, {
        s: 'abc',
        n: 5,
        length: undefined,
        first: undefined,
        second: undefined,
        toFixed: undefined,
      });
      assert.throws(
        () => applyPatch(doc, [{ op: 'test', path: '/s/length', value: 3 }]),
        /'test' failed/
      );
    });
  });

  describe('prototype pollution', () => {
    /** Snapshot of the shared prototypes, to prove a patch left them alone. */
    const snapshot = () => ({
      objectProtoKeys: Object.getOwnPropertyNames(Object.prototype).sort(),
      objectKeys: Object.getOwnPropertyNames(Object).sort(),
      toString: Object.prototype.toString,
      constructor: Object.prototype.constructor,
    });

    it('rejects "__proto__" in an add/replace path', () => {
      assert.throws(
        () => applyPatch({}, [{ op: 'add', path: '/__proto__/x', value: 1 }]),
        /forbidden token/
      );
      // Object.prototype was not polluted.
      assert.strictEqual(({} as any).x, undefined);
    });

    it('rejects "__proto__" as a leaf token', () => {
      assert.throws(
        () => applyPatch({}, [{ op: 'add', path: '/__proto__', value: 1 }]),
        /forbidden token/
      );
    });

    it(`rejects "__proto__" in a move 'from' pointer`, () => {
      assert.throws(
        () =>
          applyPatch({ a: 1 }, [
            { op: 'move', from: '/__proto__', path: '/b' },
          ]),
        /forbidden token/
      );
    });

    it('writes /constructor/prototype/* as plain own members', () => {
      const before = snapshot();
      const result = applyPatch({}, [
        { op: 'add', path: '/constructor/prototype/polluted', value: 'yes' },
      ]);
      assert.deepStrictEqual(result, {
        constructor: { prototype: { polluted: 'yes' } },
      });
      assert.strictEqual(({} as any).polluted, undefined);
      assert.strictEqual((Object as any).polluted, undefined);
      assert.deepStrictEqual(snapshot(), before);
    });

    it('does not walk into Object.prototype on remove', () => {
      const before = snapshot();
      assert.deepStrictEqual(
        applyPatch({ a: 1 }, [
          { op: 'remove', path: '/constructor/prototype/toString' },
          { op: 'remove', path: '/constructor' },
          { op: 'remove', path: '/toString' },
        ]),
        { a: 1 }
      );
      assert.deepStrictEqual(snapshot(), before);
      assert.strictEqual(String({}), '[object Object]');
    });

    it('does not walk into Object.prototype on replace / move / copy', () => {
      const before = snapshot();
      const result = applyPatch({ a: 1 }, [
        { op: 'copy', from: '/a', path: '/constructor/name' },
        { op: 'replace', path: '/valueOf/call', value: 'x' },
        { op: 'move', from: '/hasOwnProperty/call', path: '/b' },
        { op: 'copy', from: '/toString/call', path: '/c' },
      ]);
      assert.deepStrictEqual(result, {
        a: 1,
        constructor: { name: 1 },
        valueOf: { call: 'x' },
        b: undefined,
        c: undefined,
      });
      assert.deepStrictEqual(snapshot(), before);
      assert.strictEqual(Object.name, 'Object');
      assert.strictEqual(typeof Object.prototype.valueOf.call, 'function');
    });

    it('writes members without consulting the prototype chain', () => {
      // Stand-ins for a hardened runtime (frozen intrinsics) and for an
      // already-polluted prototype: an inherited read-only member and an
      // inherited setter. Neither may intercept or block the write.
      let setterCalls = 0;
      Object.defineProperty(Object.prototype, 'genkitReadOnly', {
        value: 'inherited',
        writable: false,
        configurable: true,
      });
      Object.defineProperty(Object.prototype, 'genkitSetter', {
        set() {
          setterCalls++;
        },
        configurable: true,
      });
      try {
        const result = applyPatch({}, [
          { op: 'add', path: '/genkitReadOnly', value: 1 },
          { op: 'add', path: '/genkitSetter', value: 2 },
        ]);
        // A fresh document, so creating the intermediate containers also has
        // to get past the inherited members.
        const nested = applyPatch({}, [
          { op: 'add', path: '/genkitReadOnly/nested', value: 3 },
          { op: 'add', path: '/genkitSetter/nested', value: 4 },
        ]);
        assert.strictEqual(setterCalls, 0);
        assert.deepStrictEqual(Object.getOwnPropertyDescriptors(result), {
          genkitReadOnly: {
            value: 1,
            writable: true,
            enumerable: true,
            configurable: true,
          },
          genkitSetter: {
            value: 2,
            writable: true,
            enumerable: true,
            configurable: true,
          },
        });
        assert.deepStrictEqual(nested, {
          genkitReadOnly: { nested: 3 },
          genkitSetter: { nested: 4 },
        });
      } finally {
        Reflect.deleteProperty(Object.prototype, 'genkitReadOnly');
        Reflect.deleteProperty(Object.prototype, 'genkitSetter');
      }
    });

    it('does not pollute Object.prototype via a /__proto__/polluted patch', () => {
      assert.throws(
        () =>
          applyPatch({}, [
            { op: 'add', path: '/__proto__/polluted', value: 'yes' },
          ]),
        /forbidden token/
      );
      assert.strictEqual(({} as any).polluted, undefined);
    });
  });
});
