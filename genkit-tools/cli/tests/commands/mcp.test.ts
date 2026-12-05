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

import { afterEach, describe, expect, it } from 'vitest';
import { mcp } from '../../src/commands/mcp.js';

describe('mcp', () => {
  afterEach(() => {
    mcp.setOptionValueWithSource('explicitProjectRoot', false, 'default');
  });

  it('hides the legacy --explicitProjectRoot alias from help output', () => {
    const canonical = mcp.options.find(
      (o) => o.long === '--explicit-project-root'
    );
    const alias = mcp.options.find((o) => o.long === '--explicitProjectRoot');

    expect({
      canonicalHidden: canonical?.hidden,
      aliasHidden: alias?.hidden,
    }).toEqual({
      canonicalHidden: false,
      aliasHidden: true,
    });
  });

  it('parses --explicitProjectRoot into the explicitProjectRoot option', () => {
    mcp.parseOptions(['--explicitProjectRoot']);

    expect(mcp.opts().explicitProjectRoot).toBe(true);
  });
});
