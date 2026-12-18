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

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  detectRuntime,
  detectRuntimeSync,
  findProjectRoot,
  projectNameFromGenkitFilePath,
} from '../../src/utils/index.js';
import {
  formatByteSize,
  formatDuration,
  isRecord,
  parseAndSanitizeJson,
  sanitizeBase64DataUrls,
} from '../../src/utils/utils.js';

describe('utils', () => {
  describe('findProjectRoot', () => {
    let tmpDir: string;

    beforeEach(() => {
      // realpathSync resolves symlinks (for example /var -> /private/var on
      // macOS) so the temp paths match what process.cwd() reports.
      tmpDir = fs.realpathSync(
        fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-find-root-'))
      );
    });

    afterEach(() => {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    });

    const projectMarkers = [
      'package.json',
      'go.mod',
      'pyproject.toml',
      'requirements.txt',
      'pom.xml',
      'build.gradle',
      'build.gradle.kts',
      'pubspec.yaml',
    ];

    it.each(projectMarkers)(
      'returns the directory containing %s when called from a nested subdirectory',
      async (markerFile) => {
        const projectDir = path.join(tmpDir, `project-${markerFile}`);
        const nestedDir = path.join(projectDir, 'src', 'nested');
        fs.mkdirSync(nestedDir, { recursive: true });
        fs.writeFileSync(path.join(projectDir, markerFile), '');

        const cwdSpy = vi.spyOn(process, 'cwd').mockReturnValue(nestedDir);

        try {
          expect(await findProjectRoot()).toEqual(projectDir);
        } finally {
          cwdSpy.mockRestore();
        }
      }
    );

    it('returns the nearest project root when a Dart project is nested under a package.json', async () => {
      // Mirrors a Dart project living inside a JS workspace or monorepo. The
      // CLI should stop at the Dart project rather than climbing to the
      // workspace package.json above it.
      const workspaceDir = path.join(tmpDir, 'workspace');
      const dartDir = path.join(workspaceDir, 'dart-app');
      fs.mkdirSync(dartDir, { recursive: true });
      fs.writeFileSync(path.join(workspaceDir, 'package.json'), '{}');
      fs.writeFileSync(path.join(dartDir, 'pubspec.yaml'), 'name: dart_app');

      const cwdSpy = vi.spyOn(process, 'cwd').mockReturnValue(dartDir);

      try {
        expect(await findProjectRoot()).toEqual(dartDir);
      } finally {
        cwdSpy.mockRestore();
      }
    });
  });

  describe('detectRuntime / detectRuntimeSync', () => {
    let tmpDir: string;

    beforeEach(() => {
      tmpDir = fs.realpathSync(
        fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-detect-runtime-'))
      );
    });

    afterEach(() => {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    });

    const runtimeMarkerCases: { file: string; expected: string }[] = [
      { file: 'pom.xml', expected: 'java' },
      { file: 'build.gradle', expected: 'java' },
      { file: 'build.gradle.kts', expected: 'java' },
      { file: 'go.mod', expected: 'go' },
      { file: 'main.go', expected: 'go' },
      { file: 'pyproject.toml', expected: 'python' },
      { file: 'requirements.txt', expected: 'python' },
      { file: 'pubspec.yaml', expected: 'dart' },
      { file: 'package.json', expected: 'nodejs' },
    ];

    it.each(runtimeMarkerCases)(
      'detects "$expected" for marker file "$file"',
      async ({ file, expected }) => {
        const appDir = path.join(tmpDir, `app-${file}`);
        fs.mkdirSync(appDir, { recursive: true });
        fs.writeFileSync(path.join(appDir, file), '');

        expect(await detectRuntime(appDir)).toBe(expected);
        expect(detectRuntimeSync(appDir)).toBe(expected);
      }
    );

    it('returns undefined when no marker files exist in the directory', async () => {
      const emptyDir = path.join(tmpDir, 'empty-app');
      fs.mkdirSync(emptyDir, { recursive: true });

      expect(await detectRuntime(emptyDir)).toBeUndefined();
      expect(detectRuntimeSync(emptyDir)).toBeUndefined();
    });

    it('returns undefined when a marker is a directory rather than a file', async () => {
      const dirMarkerApp = path.join(tmpDir, 'dir-marker-app');
      fs.mkdirSync(path.join(dirMarkerApp, 'go.mod'), { recursive: true });

      expect(await detectRuntime(dirMarkerApp)).toBeUndefined();
      expect(detectRuntimeSync(dirMarkerApp)).toBeUndefined();
    });
  });

  describe('projectNameFromGenkitFilePath', () => {
    it('returns unknown for empty string', () => {
      expect(projectNameFromGenkitFilePath('')).toBe('unknown');
    });

    it('returns unknown for an invalid path', () => {
      expect(projectNameFromGenkitFilePath('/path/to/nowhere')).toBe('unknown');
    });

    it('returns project name from a typical runtime file path', () => {
      expect(
        projectNameFromGenkitFilePath(
          '/path/to/test-project/.genkit/runtimes/123.json'
        )
      ).toBe('test-project');
    });

    it('returns project name from any path that contains a .genkit dir', () => {
      expect(
        projectNameFromGenkitFilePath(
          '/path/to/test-project/.genkit/unexpected/but/valid/location'
        )
      ).toBe('test-project');
    });
  });

  describe('formatDuration', () => {
    it('formats duration correctly', () => {
      expect(formatDuration(1000, 2500)).toBe('1500ms');
      expect(formatDuration(1000, 1000.5)).toBe('0.50ms');
      expect(formatDuration(1000, 500)).toBe('0.00ms'); // Math.max(0, ...)
    });

    it('returns empty string if start or end time is undefined', () => {
      expect(formatDuration(1000, undefined)).toBe('');
      expect(formatDuration(undefined, 2500)).toBe('');
      expect(formatDuration(undefined, undefined)).toBe('');
    });
  });

  describe('formatByteSize', () => {
    it.each([
      [0, '0 B'],
      [1023, '1023 B'],
      [1024, '1.0 KB'],
      [1536, '1.5 KB'],
      [1024 * 1024, '1.0 MB'],
      [2.5 * 1024 * 1024, '2.5 MB'],
    ])('formats %i bytes as %s', (bytes, expected) => {
      expect(formatByteSize(bytes)).toBe(expected);
    });
  });

  describe('sanitizeBase64DataUrls', () => {
    it('sanitizes base64 data URLs with compact omitted markers', () => {
      const b64 =
        'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=';
      let omitted = 0;
      const sanitized = sanitizeBase64DataUrls(b64, false, {
        onOmitted: () => {
          omitted += 1;
        },
      });
      expect(sanitized).toMatch(/data:image\/png;base64,<omitted: \d+ B>/);
      expect(omitted).toBe(1);
    });

    it('keeps media and does not invoke onOmitted if keepBase64 is true', () => {
      const b64 =
        'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=';
      let omitted = 0;
      expect(
        sanitizeBase64DataUrls(b64, true, {
          onOmitted: () => {
            omitted += 1;
          },
        })
      ).toBe(b64);
      expect(omitted).toBe(0);
    });

    it('invokes onOmitted for generic long base64-like strings', () => {
      const genericB64 = 'A'.repeat(100);
      let omitted = 0;
      const sanitized = sanitizeBase64DataUrls(genericB64, false, {
        onOmitted: () => {
          omitted += 1;
        },
      });
      expect(sanitized).toBe(`${'A'.repeat(15)}... <omitted: 75 B>`);
      expect(omitted).toBe(1);
    });

    it('supports custom skipKey predicate overriding default identifier skipping', () => {
      const longValue = 'A'.repeat(100);
      const sanitized = sanitizeBase64DataUrls(
        { sessionId: longValue, keepMe: longValue },
        false,
        { skipKey: (key) => key === 'keepMe' }
      );
      expect(sanitized).toEqual({
        sessionId: `${'A'.repeat(15)}... <omitted: 75 B>`,
        keepMe: longValue,
      });
    });

    it('sanitizes deeply nested objects while preserving identifier keys verbatim', () => {
      const longId = 'A'.repeat(100);
      const obj = {
        id: longId,
        sessionId: longId,
        rootTrajectoryId: longId,
        trajectory_id: longId,
        a: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=',
        rawPayload: longId,
        b: [
          {
            c: 'data:text/plain;base64,SGVsbG8gV29ybGQ=',
          },
        ],
      };
      const sanitized = sanitizeBase64DataUrls(obj) as typeof obj;
      expect(sanitized).toEqual({
        id: longId,
        sessionId: longId,
        rootTrajectoryId: longId,
        trajectory_id: longId,
        a: expect.stringMatching(/^data:image\/png;base64,<omitted: \d+ B>$/),
        rawPayload: `${'A'.repeat(15)}... <omitted: 75 B>`,
        b: [
          {
            c: expect.stringMatching(
              /^data:text\/plain;base64,<omitted: \d+ B>$/
            ),
          },
        ],
      });
    });
  });

  describe('parseAndSanitizeJson', () => {
    it('parses and sanitizes JSON strings while forwarding sanitize options', () => {
      const longValue = 'A'.repeat(100);
      const json = JSON.stringify({
        a: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=',
        customKeep: longValue,
      });
      let omitted = 0;
      const parsed = parseAndSanitizeJson(json, false, {
        skipKey: (key) => key === 'customKeep',
        onOmitted: () => {
          omitted += 1;
        },
      });
      expect(parsed).toEqual({
        a: expect.stringMatching(/^data:image\/png;base64,<omitted: \d+ B>$/),
        customKeep: longValue,
      });
      expect(omitted).toBe(1);
    });

    it('returns original string if not valid JSON', () => {
      const str = 'not valid json';
      expect(parseAndSanitizeJson(str)).toBe(str);
    });
  });

  describe('isRecord', () => {
    it.each([
      [{ a: 1 }, true],
      [{}, true],
      [new Error('boom'), true],
      [null, false],
      [undefined, false],
      [[], false],
      ['str', false],
      [42, false],
    ])('returns %j -> %s', (value, expected) => {
      expect(isRecord(value)).toBe(expected);
    });
  });
});
