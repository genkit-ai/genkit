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

import { describe, expect, it, vi } from 'vitest';
import { mcp } from '../../src/commands/mcp.js';

vi.mock('../../src/mcp/server.js', () => ({
  startMcpServer: vi.fn(),
}));

describe('mcp', () => {
  it('keeps --explicitProjectRoot as a hidden alias for --explicit-project-root', () => {
    const canonical = mcp.options.find(
      (o) => o.long === '--explicit-project-root'
    );
    const alias = mcp.options.find((o) => o.long === '--explicitProjectRoot');
    expect(canonical?.hidden).toBe(false);
    expect(alias?.hidden).toBe(true);
    expect(alias?.attributeName()).toBe(canonical?.attributeName());

    expect(mcp.opts().explicitProjectRoot).toBe(false);
    mcp.parseOptions(['--explicitProjectRoot']);
    expect(mcp.opts().explicitProjectRoot).toBe(true);
    mcp.setOptionValueWithSource('explicitProjectRoot', false, 'default');
  });
});
