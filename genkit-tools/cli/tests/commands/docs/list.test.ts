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
import { formatTable } from '../../../src/utils/output-format.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';
import { SAMPLE_DOCS } from '../../fixtures/docs.js';

describe('docs list command', () => {
  beforeEach(() => {
    vi.spyOn(docsUtils, 'loadDocs').mockResolvedValue(SAMPLE_DOCS);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('auto-detects project language when [language] is omitted', async () => {
    const cli = setupCliCommand(docsList);
    vi.spyOn(docsUtils, 'resolveDocLanguage').mockReturnValue({
      ok: true,
      language: 'python',
    });

    await cli.run();

    expect(docsUtils.resolveDocLanguage).toHaveBeenCalledWith(
      undefined,
      MOCK_PROJECT_ROOT
    );
    expect(cli.stdout).toEqual([
      formatTable(
        ['PATH', 'TITLE', 'DESCRIPTION'],
        [
          [
            'python/flows.md',
            'Defining Flows (Python)',
            'Define flows in Python with @ai.flow.',
          ],
        ]
      ),
    ]);
    expect(cli.stderr).toEqual([
      '\nTip: Use "genkit docs view <path>" to read a document.',
    ]);
  });

  it('uses an explicit [language] argument', async () => {
    const cli = setupCliCommand(docsList);

    await cli.run(['dart']);

    expect(cli.stdout).toEqual([
      formatTable(
        ['PATH', 'TITLE', 'DESCRIPTION'],
        [
          [
            'dart/flows.md',
            'Defining Flows (Dart)',
            'Define flows in Dart with ai.defineFlow.',
          ],
        ]
      ),
    ]);
    expect(cli.stderr).toEqual([
      '\nTip: Use "genkit docs view <path>" to read a document.',
    ]);
  });

  it('logs an error and exits non-zero when language resolution fails', async () => {
    const cli = setupCliCommand(docsList);

    await cli.run(['java']);

    expect(cli.errors).toEqual([
      "Docs are not available for 'java'. Supported languages: js, go, python, dart.",
    ]);
    expect(cli.exitCode).toBe(1);
    expect(docsUtils.loadDocs).not.toHaveBeenCalled();
  });

  it('outputs full JSON doc entries when --json is specified without --fields', async () => {
    const cli = setupCliCommand(docsList);

    await cli.run(['--json', 'python']);

    expect(cli.json()).toEqual([
      {
        path: 'python/flows.md',
        title: 'Defining Flows (Python)',
        description: 'Define flows in Python with @ai.flow.',
        lang: 'python',
      },
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('outputs structured JSON with optional field selection to stdout', async () => {
    const cli = setupCliCommand(docsList);

    await cli.run(['--json', 'python', '--fields', 'path,title']);

    expect(cli.json()).toEqual([
      { path: 'python/flows.md', title: 'Defining Flows (Python)' },
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('outputs an empty JSON array when no docs match under --json', async () => {
    const cli = setupCliCommand(docsList);
    vi.spyOn(docsUtils, 'loadDocs').mockResolvedValue({});

    await cli.run(['--json', 'python']);

    expect(cli.json()).toEqual([]);
    expect(cli.stderr).toHaveLength(0);
  });
});
