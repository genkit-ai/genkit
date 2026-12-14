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

import * as assert from 'assert';
import { describe, it } from 'node:test';
import { GenerateResponseChunk } from '../../../src/ai/generate.js';

describe('GenerateResponseChunk', () => {
  describe('text accumulation', () => {
    const testChunk = new GenerateResponseChunk(
      { index: 0, role: 'model', content: [{ text: 'new' }] },
      {
        index: 0,
        role: 'model',
        previousChunks: [
          { index: 0, role: 'model', content: [{ text: 'old1' }] },
          { index: 0, role: 'model', content: [{ text: 'old2' }] },
        ],
      }
    );

    it('#previousText should concatenate the text of previous parts', () => {
      assert.strictEqual(testChunk.previousText, 'old1old2');
    });

    it('#accumulatedText should concatenate previous with current text', () => {
      assert.strictEqual(testChunk.accumulatedText, 'old1old2new');
    });
  });

  describe('falsy data parts', () => {
    it('returns 0 from #data and #output', () => {
      const chunk = new GenerateResponseChunk(
        { index: 0, role: 'model', content: [{ data: 0 }] },
        { index: 0, role: 'model', previousChunks: [] }
      );
      assert.strictEqual(chunk.data, 0);
      assert.strictEqual(chunk.output, 0);
    });

    it('skips a null data part', () => {
      const chunk = new GenerateResponseChunk(
        {
          index: 0,
          role: 'model',
          content: [{ data: null }, { text: '{"a": 1}' }],
        },
        { index: 0, role: 'model', previousChunks: [] }
      );
      assert.strictEqual(chunk.data, null);
      assert.deepStrictEqual(chunk.output, { a: 1 });
    });

    it('falls back to a data part when the parser finds nothing', () => {
      const chunk = new GenerateResponseChunk(
        { index: 0, role: 'model', content: [{ data: 0 }] },
        { index: 0, role: 'model', previousChunks: [], parser: () => null }
      );
      assert.strictEqual(chunk.output, 0);
    });

    it('does not parse text JSON when the parser finds nothing', () => {
      // A format that waits for a delimiter returns null until it arrives.
      const chunk = new GenerateResponseChunk(
        { index: 0, role: 'model', content: [{ text: '[step 1]' }] },
        {
          index: 0,
          role: 'model',
          previousChunks: [{ content: [{ text: '{"a": 1} ' }] }],
          parser: () => null,
        }
      );
      assert.strictEqual(chunk.output, null);
    });

    it('does not need previous chunks when the parser finds nothing', () => {
      const chunk = new GenerateResponseChunk(
        { index: 0, role: 'model', content: [{ text: 'partial' }] },
        { index: 0, role: 'model', parser: () => null }
      );
      assert.strictEqual(chunk.output, null);
    });

    it('returns null from #data when there is no data part', () => {
      const chunk = new GenerateResponseChunk(
        { index: 0, role: 'model', content: [{ text: 'hi' }] },
        { index: 0, role: 'model', previousChunks: [] }
      );
      assert.strictEqual(chunk.data, null);
    });
  });
});
