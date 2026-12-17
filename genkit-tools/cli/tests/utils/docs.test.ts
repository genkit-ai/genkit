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

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Doc } from '../../src/utils/docs.js';
import {
  detectProjectLanguage,
  resolveDocLanguage,
  searchDocs,
} from '../../src/utils/docs.js';

describe('docs utils', () => {
  describe('searchDocs', () => {
    const sampleDocs: Record<string, Doc> = {
      'js/app-frameworks/angular.md': {
        title: 'Angular',
        description: 'Add Genkit to an Angular app with SSR server routes.',
        text: '# Angular guide',
        lang: 'js',
        headers: 'Setup\nServer Routes',
      },
      'go/app-frameworks/angular.md': {
        title: 'Angular',
        description: 'Connect an Angular UI to your Genkit Go backend.',
        text: '# Go Angular guide',
        lang: 'go',
        headers: 'Setup\nGo Backend',
      },
      'js/flows.md': {
        title: 'Defining Flows',
        description: 'Learn how to define and run Genkit workflow functions.',
        text: '# Flows',
        lang: 'js',
        headers: 'Basic Flows\nStreaming\nSSR',
      },
      'js/minimal.md': {
        title: 'Minimal Doc',
        text: '# Minimal',
        lang: 'js',
        headers: '',
      },
    };

    it('filters search results to the requested language', () => {
      const jsResults = searchDocs(sampleDocs, 'angular', 'js');
      expect(jsResults).toHaveLength(1);
      expect(jsResults[0].file).toBe('js/app-frameworks/angular.md');

      const goResults = searchDocs(sampleDocs, 'angular', 'go');
      expect(goResults).toHaveLength(1);
      expect(goResults[0].file).toBe('go/app-frameworks/angular.md');
    });

    it('ranks title and description matches higher than header-only matches', () => {
      const results = searchDocs(sampleDocs, 'SSR', 'js');
      expect(results.map((r) => r.file)).toEqual([
        'js/app-frameworks/angular.md',
        'js/flows.md',
      ]);
      expect(results[0].score).toBeGreaterThan(results[1].score);
    });

    it('ignores stop words and two-character terms', () => {
      expect(searchDocs(sampleDocs, 'and the for to js', 'js')).toEqual([]);
    });

    it('handles documents with missing optional description', () => {
      const results = searchDocs(sampleDocs, 'minimal', 'js');
      expect(results).toHaveLength(1);
      expect(results[0].file).toBe('js/minimal.md');
    });
  });

  describe('detectProjectLanguage', () => {
    let tmpDir: string;

    beforeEach(() => {
      tmpDir = fs.realpathSync(
        fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-docs-lang-'))
      );
    });

    afterEach(() => {
      vi.restoreAllMocks();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    });

    it.each([
      { file: 'go.mod', expected: 'go' },
      { file: 'main.go', expected: 'go' },
      { file: 'pyproject.toml', expected: 'python' },
      { file: 'requirements.txt', expected: 'python' },
      { file: 'pubspec.yaml', expected: 'dart' },
      { file: 'package.json', expected: 'js' },
    ])(
      'detects "$expected" when "$file" is present in projectRoot',
      ({ file, expected }) => {
        const dir = path.join(tmpDir, `proj-${file}`);
        fs.mkdirSync(dir, { recursive: true });
        fs.writeFileSync(path.join(dir, file), '');

        expect(detectProjectLanguage(dir)).toBe(expected);
      }
    );

    it('returns undefined when no marker files exist', () => {
      const emptyDir = path.join(tmpDir, 'empty');
      fs.mkdirSync(emptyDir, { recursive: true });

      expect(detectProjectLanguage(emptyDir)).toBeUndefined();
    });

    it('returns undefined when projectRoot does not exist', () => {
      expect(
        detectProjectLanguage(path.join(tmpDir, 'does-not-exist'))
      ).toBeUndefined();
    });

    it.each(['pom.xml', 'build.gradle', 'build.gradle.kts'])(
      'returns undefined for unsupported Java marker "%s"',
      (file) => {
        const javaDir = path.join(tmpDir, `java-${file}`);
        fs.mkdirSync(javaDir, { recursive: true });
        fs.writeFileSync(path.join(javaDir, file), '');

        expect(detectProjectLanguage(javaDir)).toBeUndefined();
      }
    );

    it('uses process.cwd() when projectRoot is omitted', () => {
      const pyDir = path.join(tmpDir, 'cwd-py');
      fs.mkdirSync(pyDir, { recursive: true });
      fs.writeFileSync(path.join(pyDir, 'pyproject.toml'), '[project]');

      vi.spyOn(process, 'cwd').mockReturnValue(pyDir);
      expect(detectProjectLanguage()).toBe('python');
    });
  });

  describe('resolveDocLanguage', () => {
    let tmpDir: string;

    beforeEach(() => {
      tmpDir = fs.realpathSync(
        fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-docs-resolve-'))
      );
    });

    afterEach(() => {
      vi.restoreAllMocks();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    });

    it('returns the explicit supported language (normalized to lowercase)', () => {
      expect(resolveDocLanguage('Python', tmpDir)).toEqual({
        ok: true,
        language: 'python',
      });
    });

    it.each([
      ['javascript', 'js'],
      ['typescript', 'js'],
      ['TS', 'js'],
      ['node', 'js'],
      ['nodejs', 'js'],
      ['golang', 'go'],
      ['py', 'python'],
      [' py ', 'python'],
    ])('normalizes alias "%s" to "%s"', (alias, expected) => {
      expect(resolveDocLanguage(alias, tmpDir)).toEqual({
        ok: true,
        language: expected,
      });
    });

    it.each(['java', ''])(
      'returns an unsupported-language error for explicit "%s"',
      (lang) => {
        expect(resolveDocLanguage(lang, tmpDir)).toEqual({
          ok: false,
          error: `Docs are not available for '${lang}'. Supported languages: js, go, python, dart.`,
        });
      }
    );

    it.each([
      ['go.mod', 'go'],
      ['package.json', 'js'],
    ])(
      'auto-detects "%s" marker as "%s" when language is omitted',
      (marker, expected) => {
        fs.writeFileSync(path.join(tmpDir, marker), '');

        expect(resolveDocLanguage(undefined, tmpDir)).toEqual({
          ok: true,
          language: expected,
        });
      }
    );

    it('returns an unsupported-language error when an unsupported project runtime is detected', () => {
      fs.writeFileSync(path.join(tmpDir, 'pom.xml'), '<project/>');

      expect(resolveDocLanguage(undefined, tmpDir)).toEqual({
        ok: false,
        error:
          "Detected project language 'java', but docs are not available for it. Specify a language (js, go, python, dart).",
      });
    });

    it('returns an undetected-language error when no project markers exist', () => {
      expect(resolveDocLanguage(undefined, tmpDir)).toEqual({
        ok: false,
        error:
          'Could not detect project language. Specify a language (js, go, python, dart).',
      });
    });

    it('uses a custom specifyHint when provided', () => {
      expect(
        resolveDocLanguage(undefined, tmpDir, {
          specifyHint: "Pass the 'language' parameter (js, go, python, dart).",
        })
      ).toEqual({
        ok: false,
        error:
          "Could not detect project language. Pass the 'language' parameter (js, go, python, dart).",
      });
    });
  });
});
