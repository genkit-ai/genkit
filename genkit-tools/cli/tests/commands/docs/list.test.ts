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
import { docsList } from '../../../src/commands/docs/list.js';
import * as docsUtils from '../../../src/utils/docs.js';
import * as outputUtils from '../../../src/utils/output.js';
import { SAMPLE_DOCS } from '../../fixtures/docs.js';

describe('docs list command', () => {
  let stdoutLines: string[];
  let stderrLines: string[];

  beforeEach(() => {
    stdoutLines = [];
    stderrLines = [];
    docsList.setOptionValue('json', undefined);
    docsList.setOptionValue('fields', undefined);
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

  it('auto-detects project language when [language] is omitted', async () => {
    vi.spyOn(docsUtils, 'detectProjectLanguage').mockReturnValue('python');

    await docsList.parseAsync(['node', 'list']);
    const output = stdoutLines.join('\n');
    expect(docsUtils.detectProjectLanguage).toHaveBeenCalled();
    expect(output).toContain('Path: python/flows.md');
    expect(stderrLines).toEqual([
      'Genkit Documentation Index (python):\n',
      "Use 'genkit docs view <path>' to read a document.",
    ]);
  });

  it('respects an explicit [language] argument over the detected project language', async () => {
    vi.spyOn(docsUtils, 'detectProjectLanguage').mockReturnValue('go');

    await docsList.parseAsync(['node', 'list', 'dart']);
    const output = stdoutLines.join('\n');
    expect(output).toContain('Path: dart/flows.md');
    expect(stderrLines).toEqual([
      'Genkit Documentation Index (dart):\n',
      "Use 'genkit docs view <path>' to read a document.",
    ]);
  });

  it('outputs full JSON doc entries when --json is specified without --fields', async () => {
    await docsList.parseAsync(['node', 'list', '--json', 'python']);

    expect(JSON.parse(stdoutLines.join('\n'))).toEqual([
      {
        path: 'python/flows.md',
        title: 'Defining Flows (Python)',
        description: 'Define flows in Python with @ai.flow.',
        lang: 'python',
      },
    ]);
    expect(stderrLines).toEqual([]);
  });

  it('outputs structured JSON with optional field selection to stdout', async () => {
    await docsList.parseAsync([
      'node',
      'list',
      '--json',
      'python',
      '--fields',
      'path,title',
    ]);

    expect(JSON.parse(stdoutLines.join('\n'))).toEqual([
      { path: 'python/flows.md', title: 'Defining Flows (Python)' },
    ]);
    expect(stderrLines).toEqual([]);
  });

  it('outputs an empty JSON array when no docs match under --json', async () => {
    await docsList.parseAsync(['node', 'list', '--json', 'rust']);

    expect(stdoutLines).toEqual(['[]']);
    expect(stderrLines).toEqual([]);
  });

  it('rejects invalid --fields with the valid field schema', async () => {
    const cmd = docsList
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    await expect(
      cmd.parseAsync(['node', 'list', '--json', '--fields', 'invalid'])
    ).rejects.toThrow(/Unknown JSON field: invalid/);
  });
});
