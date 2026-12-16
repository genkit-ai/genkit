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

import { describe, expect, it } from 'vitest';
import {
  compactViewJson,
  filterActions,
  findActionByKey,
  normalizeActionKey,
  omitMetadataKeys,
  parseActionKey,
  resolveActionCandidateKeys,
  resolveActionKey,
  summarizeOversizedSchema,
  toActionDetail,
  toActionSummary,
} from '../../src/utils/actions.js';
import { makeAction, makeLargeSchema } from '../fixtures/actions.js';

describe('actions', () => {
  describe('parseActionKey', () => {
    it.each([
      {
        name: 'simple flow key',
        key: '/flow/myFlow',
        expected: { type: 'flow', name: 'myFlow' },
      },
      {
        name: 'namespaced model key',
        key: '/model/googleai/gemini-4-hydrogen',
        expected: { type: 'model', name: 'googleai/gemini-4-hydrogen' },
      },
      {
        name: 'key without leading slash',
        key: 'bareName',
        expected: { type: '', name: 'bareName' },
      },
    ])('parses $name', ({ key, expected }) => {
      expect(parseActionKey(key)).toEqual(expected);
    });
  });

  describe('normalizeActionKey', () => {
    it.each([
      ['/flow/myFlow', '/flow/myFlow'],
      ['flow/myFlow', '/flow/myFlow'],
    ])('normalizes %s to %s', (input, expected) => {
      expect(normalizeActionKey(input)).toBe(expected);
    });
  });

  describe('resolveActionCandidateKeys', () => {
    it.each([
      {
        name: 'bare model name expands to model and background-model',
        input: 'googleai/gemini-4-hydrogen',
        type: 'model',
        expected: [
          '/model/googleai/gemini-4-hydrogen',
          '/background-model/googleai/gemini-4-hydrogen',
        ],
      },
      {
        name: 'already-prefixed background-model key stays exact',
        input: '/background-model/googleai/veo-2.0',
        type: 'model',
        expected: ['/background-model/googleai/veo-2.0'],
      },
      {
        name: 'prefixed model key without leading slash stays exact',
        input: 'model/googleai/gemini-4-hydrogen',
        type: 'model',
        expected: ['/model/googleai/gemini-4-hydrogen'],
      },
      {
        name: 'bare tool name expands through tool aliases',
        input: 'getWeather',
        type: 'tool',
        expected: ['/tool/getWeather', '/tool.v2/getWeather'],
      },
      {
        name: 'unaliased action type returns a single candidate key',
        input: 'myFlow',
        type: 'flow',
        expected: ['/flow/myFlow'],
      },
    ])('resolves $name', ({ input, type, expected }) => {
      expect(resolveActionCandidateKeys(input, type)).toEqual(expected);
    });
  });

  describe('resolveActionKey', () => {
    it.each([
      {
        name: 'bare flow name',
        input: 'myFlow',
        type: 'flow',
        expected: '/flow/myFlow',
      },
      {
        name: 'already prefixed flow key',
        input: '/flow/myFlow',
        type: 'flow',
        expected: '/flow/myFlow',
      },
      {
        name: 'leading slash without type prefix',
        input: '/myFlow',
        type: 'flow',
        expected: '/flow/myFlow',
      },
      {
        name: 'prefixed key without leading slash',
        input: 'model/googleai/gemini-4-hydrogen',
        type: 'model',
        expected: '/model/googleai/gemini-4-hydrogen',
      },
      {
        name: 'namespaced model name',
        input: 'googleai/gemini-4-hydrogen',
        type: 'model',
        expected: '/model/googleai/gemini-4-hydrogen',
      },
      {
        name: 'already-prefixed background-model variant key under model',
        input: '/background-model/googleai/veo-2.0',
        type: 'model',
        expected: '/background-model/googleai/veo-2.0',
      },
      {
        name: 'already-prefixed tool.v2 variant key under tool',
        input: 'tool.v2/getWeather',
        type: 'tool',
        expected: '/tool.v2/getWeather',
      },
      {
        name: 'already-prefixed executable-prompt variant key under prompt',
        input: '/executable-prompt/greet',
        type: 'prompt',
        expected: '/executable-prompt/greet',
      },
    ])('resolves $name', ({ input, type, expected }) => {
      expect(resolveActionKey(input, type)).toBe(expected);
    });
  });

  describe('filterActions', () => {
    const actions = {
      '/tool/zeta': makeAction({ key: '/tool/zeta', name: 'zeta' }),
      '/flow/alpha': makeAction({ key: '/flow/alpha', name: 'alpha' }),
      '/tool/beta': makeAction({ key: '/tool/beta', name: 'beta' }),
    };

    it('returns all actions sorted by key when no type filter is given', () => {
      expect(filterActions(actions).map((a) => a.key)).toEqual([
        '/flow/alpha',
        '/tool/beta',
        '/tool/zeta',
      ]);
    });

    it('filters actions by type and preserves sorted order', () => {
      expect(
        filterActions(actions, { type: 'tool' }).map((a) => a.key)
      ).toEqual(['/tool/beta', '/tool/zeta']);
    });

    const mixedActions = {
      '/tool/sharedTool': makeAction({
        key: '/tool/sharedTool',
        name: 'sharedTool',
      }),
      '/tool.v2/sharedTool': makeAction({
        key: '/tool.v2/sharedTool',
        name: 'sharedTool',
      }),
      '/tool/legacyOnly': makeAction({
        key: '/tool/legacyOnly',
        name: 'legacyOnly',
      }),
      '/prompt/greet': makeAction({ key: '/prompt/greet', name: 'greet' }),
      '/executable-prompt/greet': makeAction({
        key: '/executable-prompt/greet',
        name: 'greet',
      }),
      '/model/googleai/gemini-4-hydrogen': makeAction({
        key: '/model/googleai/gemini-4-hydrogen',
        name: 'googleai/gemini-4-hydrogen',
      }),
      '/background-model/googleai/veo-2.0': makeAction({
        key: '/background-model/googleai/veo-2.0',
        name: 'googleai/veo-2.0',
      }),
    };

    it('deduplicates versioned tool and prompt pairs in unfiltered results', () => {
      expect(filterActions(mixedActions).map((a) => a.key)).toEqual([
        '/background-model/googleai/veo-2.0',
        '/executable-prompt/greet',
        '/model/googleai/gemini-4-hydrogen',
        '/tool.v2/sharedTool',
        '/tool/legacyOnly',
      ]);
    });

    it.each([
      {
        name: 'canonical tool type includes tool.v2 and deduplicates legacy pairs',
        type: 'tool',
        expected: ['/tool.v2/sharedTool', '/tool/legacyOnly'],
      },
      {
        name: 'canonical prompt type includes executable-prompt and deduplicates legacy pairs',
        type: 'prompt',
        expected: ['/executable-prompt/greet'],
      },
      {
        name: 'canonical model type includes background-model',
        type: 'model',
        expected: [
          '/background-model/googleai/veo-2.0',
          '/model/googleai/gemini-4-hydrogen',
        ],
      },
      {
        name: 'explicit tool.v2 variant filters strictly',
        type: 'tool.v2',
        expected: ['/tool.v2/sharedTool'],
      },
      {
        name: 'explicit background-model variant filters strictly',
        type: 'background-model',
        expected: ['/background-model/googleai/veo-2.0'],
      },
    ])('$name', ({ type, expected }) => {
      expect(filterActions(mixedActions, { type }).map((a) => a.key)).toEqual(
        expected
      );
    });
  });

  describe('findActionByKey', () => {
    const actions = {
      '/flow/myFlow': makeAction({ key: '/flow/myFlow', name: 'myFlow' }),
    };

    it('finds an action with or without a leading slash', () => {
      expect(findActionByKey(actions, '/flow/myFlow')?.key).toBe(
        '/flow/myFlow'
      );
      expect(findActionByKey(actions, 'flow/myFlow')?.key).toBe('/flow/myFlow');
    });

    it('returns undefined when the action does not exist or matches Object.prototype', () => {
      expect(findActionByKey(actions, '/flow/missing')).toBeUndefined();
      expect(findActionByKey(actions, 'toString')).toBeUndefined();
    });

    it('matches unnormalized candidate keys in the actions map', () => {
      const unnormalized = {
        'flow/legacy': makeAction({ key: 'flow/legacy', name: 'legacy' }),
      };
      expect(findActionByKey(unnormalized, '/flow/legacy')?.name).toBe(
        'legacy'
      );
    });
  });

  describe('toActionSummary', () => {
    it('omits nullish optional fields', () => {
      const action = makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
        description: null,
      });

      expect(toActionSummary(action)).toEqual({
        key: '/tool/getWeather',
        type: 'tool',
        name: 'getWeather',
      });
    });
  });

  describe('toActionDetail', () => {
    it('omits nullish optional fields and empty metadata', () => {
      const action = makeAction({
        key: '/tool/getWeather',
        name: 'getWeather',
        description: null,
        inputSchema: null,
        outputSchema: undefined,
        metadata: {},
      });

      expect(toActionDetail(action)).toEqual({
        key: '/tool/getWeather',
        type: 'tool',
        name: 'getWeather',
      });
    });

    it('includes schemas and metadata when present', () => {
      const action = makeAction({
        key: '/flow/summarize',
        name: 'summarize',
        description: 'Summarizes text',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'object' },
        metadata: { flow: { name: 'summarize' } },
      });

      expect(toActionDetail(action)).toEqual({
        key: '/flow/summarize',
        type: 'flow',
        name: 'summarize',
        description: 'Summarizes text',
        inputSchema: { type: 'string' },
        outputSchema: { type: 'object' },
        metadata: { flow: { name: 'summarize' } },
      });
    });
  });

  describe('omitMetadataKeys', () => {
    it.each([
      {
        name: 'returns undefined when metadata is undefined',
        metadata: undefined,
        expected: undefined,
      },
      {
        name: 'returns undefined when all keys are stripped',
        metadata: { model: { label: 'Gemini' } },
        expected: undefined,
      },
      {
        name: 'preserves remaining keys after stripping specified ones',
        metadata: { model: { label: 'Gemini' }, custom: 'value' },
        expected: { custom: 'value' },
      },
    ])('$name', ({ metadata, expected }) => {
      expect(omitMetadataKeys(metadata, ['model'])).toEqual(expected);
    });
  });

  describe('summarizeOversizedSchema', () => {
    it('returns undefined when serialized JSON is within maxBytes', () => {
      expect(
        summarizeOversizedSchema({ type: 'string' }, 'inputSchema', 1024)
      ).toBeUndefined();
    });

    it('summarizes oversized object schemas with top-level property names and overflow count', () => {
      const schema = {
        type: 'object',
        properties: {
          a: { type: 'string' },
          b: { type: 'string' },
          c: { type: 'string' },
          d: { type: 'string' },
          e: { type: 'string' },
          f: { type: 'string' },
          g: { type: 'string' },
        },
      };

      const summary = summarizeOversizedSchema(schema, 'inputSchema', 50);
      expect(summary).toMatch(
        /^<omitted: \d+ B — properties: a, b, c, d, e, f, \.\.\. \(\+1 more\); use --full or --json --fields inputSchema>$/
      );
    });

    it('falls back to top-level object keys when properties is absent', () => {
      const metadata = {
        model: { label: 'Gemini', details: 'x'.repeat(200) },
      };

      const summary = summarizeOversizedSchema(metadata, 'metadata', 50);
      expect(summary).toMatch(
        /^<omitted: \d+ B — keys: model; use --full or --json --fields metadata>$/
      );
    });
  });

  describe('compactViewJson', () => {
    const smallSchema = { type: 'string' };
    const largeSchema = makeLargeSchema(200, 'body');

    it('omits oversized schema fields while preserving small ones and records omittedFields', () => {
      expect(
        compactViewJson(
          {
            key: '/model/demo',
            inputSchema: smallSchema,
            outputSchema: largeSchema,
          },
          ['inputSchema', 'outputSchema'],
          { maxBytes: 100 }
        )
      ).toEqual({
        key: '/model/demo',
        inputSchema: smallSchema,
        omittedFields: ['outputSchema'],
      });
    });

    it('does not add omittedFields when all schemas fit within maxBytes', () => {
      expect(
        compactViewJson(
          {
            key: '/model/demo',
            inputSchema: smallSchema,
          },
          ['inputSchema'],
          { maxBytes: 100 }
        )
      ).toEqual({
        key: '/model/demo',
        inputSchema: smallSchema,
      });
    });

    it('keeps all oversized schema fields when full is true', () => {
      const payload = {
        key: '/model/demo',
        inputSchema: largeSchema,
        outputSchema: largeSchema,
      };

      expect(
        compactViewJson(payload, ['inputSchema', 'outputSchema'], {
          full: true,
          maxBytes: 100,
        })
      ).toEqual(payload);
    });

    it('keeps oversized schema fields explicitly requested via fields', () => {
      const payload = {
        key: '/model/demo',
        inputSchema: largeSchema,
        outputSchema: largeSchema,
      };

      expect(
        compactViewJson(payload, ['inputSchema', 'outputSchema'], {
          fields: ['inputSchema'],
          maxBytes: 100,
        })
      ).toEqual({
        key: '/model/demo',
        inputSchema: largeSchema,
      });
    });
  });
});
