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

import { logger } from '@genkit-ai/tools-common/utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { docsSearch } from '../../../src/commands/docs/search.js';
import * as docsUtils from '../../../src/utils/docs.js';
import * as outputUtils from '../../../src/utils/output.js';
import { SAMPLE_DOCS } from '../../fixtures/docs.js';

describe('docs search command', () => {
  let stdoutLines: string[];
  let stderrLines: string[];

  beforeEach(() => {
    stdoutLines = [];
    stderrLines = [];
    docsSearch.setOptionValue('json', undefined);
    docsSearch.setOptionValue('fields', undefined);
    vi.spyOn(docsUtils, 'loadDocs').mockResolvedValue(SAMPLE_DOCS);
    vi.spyOn(outputUtils, 'writeStdout').mockImplementation((text = '') => {
      stdoutLines.push(text);
    });
    docsSearch
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    vi.spyOn(outputUtils, 'writeStderr').mockImplementation((text = '') => {
      stderrLines.push(text);
    });
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('auto-detects project language when [language] is omitted', async () => {
    vi.spyOn(docsUtils, 'resolveDocLanguage').mockReturnValue({
      ok: true,
      language: 'go',
    });

    await docsSearch.parseAsync(['node', 'search', 'Flows']);
    const output = stdoutLines.join('\n');
    expect(docsUtils.resolveDocLanguage).toHaveBeenCalledWith(
      undefined,
      expect.any(String)
    );
    expect(output).toContain('Path: go/flows.md');
    expect(stderrLines).toEqual([
      expect.stringContaining('matching documents for "Flows":'),
    ]);
  });

  it('respects an explicit [language] argument over the detected project language', async () => {
    await docsSearch.parseAsync(['node', 'search', 'Flows', 'python']);
    const output = stdoutLines.join('\n');
    expect(output).toContain('Path: python/flows.md');
  });

  it('logs an error and exits non-zero when language cannot be detected', async () => {
    vi.spyOn(docsUtils, 'resolveDocLanguage').mockReturnValue({
      ok: false,
      error:
        'Could not detect project language. Specify a language (js, go, python, dart).',
    });
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await docsSearch.parseAsync(['node', 'search', 'Flows']);

    expect(errorSpy).toHaveBeenCalledWith(
      'Could not detect project language. Specify a language (js, go, python, dart).'
    );
    expect(process.exitCode).toBe(1);
    expect(docsUtils.loadDocs).not.toHaveBeenCalled();
  });

  it('logs an error and exits non-zero when an unsupported language is specified', async () => {
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await docsSearch.parseAsync(['node', 'search', 'Flows', 'java']);

    expect(errorSpy).toHaveBeenCalledWith(
      "Docs are not available for 'java'. Supported languages: js, go, python, dart."
    );
    expect(process.exitCode).toBe(1);
    expect(docsUtils.loadDocs).not.toHaveBeenCalled();
  });

  it('outputs full JSON search results when --json is specified without --fields', async () => {
    await docsSearch.parseAsync([
      'node',
      'search',
      '--json',
      'Flows',
      'python',
    ]);

    expect(JSON.parse(stdoutLines.join('\n'))).toEqual([
      {
        path: 'python/flows.md',
        title: 'Defining Flows (Python)',
        description: 'Define flows in Python with @ai.flow.',
        lang: 'python',
        score: expect.any(Number),
      },
    ]);
    expect(stderrLines).toEqual([]);
  });

  it('outputs search results as JSON with optional field selection to stdout', async () => {
    await docsSearch.parseAsync([
      'node',
      'search',
      '--json',
      'Flows',
      'python',
      '--fields',
      'path,title,score',
    ]);

    expect(JSON.parse(stdoutLines.join('\n'))).toEqual([
      {
        path: 'python/flows.md',
        title: 'Defining Flows (Python)',
        score: expect.any(Number),
      },
    ]);
    expect(stderrLines).toEqual([]);
  });

  it('outputs an empty JSON array when no search results match under --json', async () => {
    await docsSearch.parseAsync([
      'node',
      'search',
      '--json',
      'nonexistentterm',
      'python',
    ]);

    expect(stdoutLines).toEqual(['[]']);
    expect(stderrLines).toEqual([]);
  });

  it('rejects invalid --fields with the valid field schema', async () => {
    await expect(
      docsSearch.parseAsync([
        'node',
        'search',
        'Flows',
        '--json',
        '--fields',
        'bad',
      ])
    ).rejects.toThrow(/Unknown JSON field: bad/);
  });
});
