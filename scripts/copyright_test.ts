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

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it, type TestContext } from 'node:test';
import { FORMAT_TYPES, updateContent } from './copyright';

const CHECKER_PATH = join(__dirname, 'copyright.ts');
const TSX_CLI_PATH = require.resolve('tsx/cli');
const JS_FORMAT = FORMAT_TYPES[0];
const EXISTING_LICENSE = '/**\n * Copyright 2024 Google LLC\n */\n\n';
const SAMPLE_BODY = 'console.log("fixture");\n';

const EXPECTED_JS_HEADER = `/**
 * Copyright ${new Date().getFullYear()} Google LLC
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
 */`;

function run(command: string, args: string[], cwd: string) {
  const result = spawnSync(command, args, {
    cwd,
    encoding: 'utf8',
    timeout: 30_000,
  });
  assert.ifError(result.error);
  assert.equal(result.signal, null, result.stderr);
  return result;
}

function runCopyright(args: string[], cwd: string) {
  return run(process.execPath, [TSX_CLI_PATH, CHECKER_PATH, ...args], cwd);
}

function createTempDir(t: TestContext, options?: { git?: boolean }) {
  const dir = mkdtempSync(join(tmpdir(), 'genkit-copyright-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  if (options?.git) {
    const git = run('git', ['init', '--quiet'], dir);
    assert.equal(git.status, 0, git.stderr);
  }
  return dir;
}

function parseMissingFiles(stderr: string): string[] {
  const match = stderr.match(/Copyright header missing in ([^\r\n]+)/);
  assert.ok(match, `expected missing-header message in stderr: ${stderr}`);
  return match[1].split(', ').sort();
}

describe('FORMAT_TYPES', () => {
  const matched = [
    'a.js',
    'a.mjs',
    'a.cjs',
    'a.ts',
    'a.mts',
    'a.cts',
    'a.jsx',
    'a.tsx',
    'a.css',
    'a.scss',
    'a.html',
    'a.go',
  ];

  const ignored = [
    'a.json',
    'a.md',
    'a.xjs',
    'a.xts',
    'a.mjs.bak',
    'a.yaml',
    'a.py',
  ];

  for (const filename of matched) {
    it(`matches ${filename}`, () => {
      assert.ok(FORMAT_TYPES.some(({ regex }) => regex.test(filename)));
    });
  }

  for (const filename of ignored) {
    it(`ignores ${filename}`, () => {
      assert.equal(
        FORMAT_TYPES.some(({ regex }) => regex.test(filename)),
        false
      );
    });
  }
});

describe('updateContent', () => {
  const newlineCases = [
    { name: 'LF', newline: '\n' },
    { name: 'CRLF', newline: '\r\n' },
    { name: 'CR', newline: '\r' },
    { name: 'line separator', newline: '\u2028' },
    { name: 'paragraph separator', newline: '\u2029' },
  ];

  for (const { name, newline } of newlineCases) {
    it(`preserves a leading hashbang terminated by ${name}`, () => {
      const source = `#!/usr/bin/env node${newline}${SAMPLE_BODY}`;

      const updated = updateContent(source, JS_FORMAT);

      assert.equal(
        updated,
        `#!/usr/bin/env node${newline}${EXPECTED_JS_HEADER}\n\n${SAMPLE_BODY}`
      );
    });
  }

  it('terminates a leading hashbang that has no trailing newline', () => {
    const updated = updateContent('#!/usr/bin/env node', JS_FORMAT);

    assert.equal(updated, `#!/usr/bin/env node\n${EXPECTED_JS_HEADER}\n\n`);
  });

  it('does not treat a non-leading hashbang as a hashbang', () => {
    const source = 'console.log("#! is ordinary text");\n';

    const updated = updateContent(source, JS_FORMAT);

    assert.equal(updated, `${EXPECTED_JS_HEADER}\n\n${source}`);
  });

  it('prepends the license header to empty source', () => {
    const updated = updateContent('', JS_FORMAT);

    assert.equal(updated, `${EXPECTED_JS_HEADER}\n\n`);
  });
});

describe('CLI integration', () => {
  it('reports missing headers for explicit targets without requiring a git repo', (t) => {
    const dir = createTempDir(t);
    const targets = ['selected.js', 'selected.mjs', 'selected.cjs'];
    for (const filename of targets) {
      writeFileSync(join(dir, filename), SAMPLE_BODY);
    }
    writeFileSync(join(dir, 'unrelated.js'), SAMPLE_BODY);

    const result = runCopyright([...targets, '--check'], dir);

    assert.equal(result.status, 1);
    assert.deepEqual(parseMissingFiles(result.stderr), targets.sort());
  });

  it('updates only explicit targets and preserves executable hashbangs', (t) => {
    const dir = createTempDir(t);
    const targets = ['selected.js', 'selected.mjs', 'selected.cjs'];
    const source = `#!/usr/bin/env node\n${SAMPLE_BODY}`;
    for (const filename of targets) {
      writeFileSync(join(dir, filename), source);
    }
    writeFileSync(join(dir, 'unrelated.js'), SAMPLE_BODY);

    const update = runCopyright(targets, dir);

    assert.equal(update.status, 0, update.stderr);
    assert.equal(readFileSync(join(dir, 'unrelated.js'), 'utf8'), SAMPLE_BODY);
    for (const filename of targets) {
      assert.equal(
        readFileSync(join(dir, filename), 'utf8'),
        `#!/usr/bin/env node\n${EXPECTED_JS_HEADER}\n\n${SAMPLE_BODY}`
      );
      const executed = run(process.execPath, [filename], dir);
      assert.equal(executed.status, 0, executed.stderr);
      assert.equal(executed.stdout.trim(), 'fixture', executed.stderr);
    }
  });

  it('discovers missing module files in a git repo while skipping licensed and ignored files', (t) => {
    const dir = createTempDir(t, { git: true });
    const missing = ['a.mjs', 'b.cjs', 'c.mts', 'd.cts'];
    for (const filename of missing) {
      writeFileSync(join(dir, filename), SAMPLE_BODY);
    }
    writeFileSync(
      join(dir, 'licensed.mjs'),
      `#!/usr/bin/env node\r\n${EXISTING_LICENSE}${SAMPLE_BODY}`
    );
    writeFileSync(join(dir, 'ignored.json'), '{"ok": true}\n');

    const result = runCopyright(['--check'], dir);

    assert.equal(result.status, 1);
    assert.deepEqual(parseMissingFiles(result.stderr), missing);
  });

  it('updates discovered files idempotently without modifying licensed or ignored files', (t) => {
    const dir = createTempDir(t, { git: true });
    const missing = ['a.mjs', 'b.cjs', 'c.mts', 'd.cts'];
    for (const filename of missing) {
      writeFileSync(join(dir, filename), SAMPLE_BODY);
    }
    const licensed = `#!/usr/bin/env node\r\n${EXISTING_LICENSE}${SAMPLE_BODY}`;
    writeFileSync(join(dir, 'licensed.mjs'), licensed);
    writeFileSync(join(dir, 'ignored.json'), '{"ok": true}\n');

    assert.equal(runCopyright([], dir).status, 0);
    const snapshot = missing.map((f) => readFileSync(join(dir, f), 'utf8'));

    assert.equal(runCopyright([], dir).status, 0);
    assert.equal(runCopyright(['--check'], dir).status, 0);
    assert.deepEqual(
      {
        files: missing.map((f) => readFileSync(join(dir, f), 'utf8')),
        licensed: readFileSync(join(dir, 'licensed.mjs'), 'utf8'),
        ignored: readFileSync(join(dir, 'ignored.json'), 'utf8'),
      },
      { files: snapshot, licensed, ignored: '{"ok": true}\n' }
    );
  });
});
