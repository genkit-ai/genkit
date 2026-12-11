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

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { docsView } from '../../../src/commands/docs/view.js';
import * as docsUtils from '../../../src/utils/docs.js';
import * as outputUtils from '../../../src/utils/output.js';
import { SAMPLE_DOCS } from '../../fixtures/docs.js';

describe('docs view command', () => {
  let stdoutLines: string[];
  let stderrLines: string[];

  beforeEach(() => {
    stdoutLines = [];
    stderrLines = [];
    vi.spyOn(docsUtils, 'loadDocs').mockResolvedValue(SAMPLE_DOCS);
    vi.spyOn(outputUtils, 'writeStdout').mockImplementation((text = '') => {
      stdoutLines.push(text);
    });
    vi.spyOn(outputUtils, 'writeStderr').mockImplementation((text = '') => {
      stderrLines.push(text);
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('writes document title and body to stdout and nothing to stderr', async () => {
    await docsView.parseAsync(['node', 'view', 'python/flows.md']);

    const output = stdoutLines.join('\n');
    expect(output).toContain(SAMPLE_DOCS['python/flows.md'].title);
    expect(output).toContain(SAMPLE_DOCS['python/flows.md'].text);
    expect(stderrLines).toEqual([]);
  });
});
