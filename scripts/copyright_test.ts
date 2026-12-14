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
import { describe, test } from 'node:test';
import { FORMAT_TYPES, updateContent } from './copyright';

const checker = join(__dirname, 'copyright.ts');
const runner = require.resolve('tsx/cli');
const jsFormat = FORMAT_TYPES[0];
const existingLicense = '/**\n * Copyright 2024 Google LLC\n */\n\n';
const body = 'console.log("fixture");\n';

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
    test(`matches ${filename}`, () => {
      assert.ok(
        FORMAT_TYPES.some(({ regex }) => regex.test(filename)),
        `expected ${filename} to match`
      );
    });
  }

  for (const filename of ignored) {
    test(`ignores ${filename}`, () => {
      assert.equal(
        FORMAT_TYPES.some(({ regex }) => regex.test(filename)),
        false,
        `expected ${filename} to be ignored`
      );
    });
  }
});

describe('updateContent', () => {
  const cases = [
    ...[
      ['LF', '\n'],
      ['CRLF', '\r\n'],
      ['CR', '\r'],
      ['line separator', '\u2028'],
      ['paragraph separator', '\u2029'],
    ].map(([name, newline]) => ({
      name: `preserves hashbang with ${name}`,
      prefix: `#!/usr/bin/env node${newline}`,
      source: `#!/usr/bin/env node${newline}${body}`,
      remainder: body,
    })),
    {
      name: 'preserves hashbang without a final newline',
      prefix: '#!/usr/bin/env node\n',
      source: '#!/usr/bin/env node',
      remainder: '',
    },
    {
      name: 'does not treat non-leading hashbang as a hashbang',
      prefix: '',
      source: 'console.log("#! is ordinary text");\n',
      remainder: 'console.log("#! is ordinary text");\n',
    },
    {
      name: 'handles empty source',
      prefix: '',
      source: '',
      remainder: '',
    },
  ];

  for (const fixture of cases) {
    test(fixture.name, () => {
      const updated = updateContent(fixture.source, jsFormat);
      assert.ok(updated.startsWith(fixture.prefix + '/**\n'));
      assert.equal(updated.match(/Copyright \d{4} Google LLC/g)?.length, 1);
      const headerEnd = updated.indexOf(' */\n\n');
      assert.notEqual(headerEnd, -1);
      assert.equal(
        updated.slice(headerEnd + ' */\n\n'.length),
        fixture.remainder
      );
    });
  }
});

describe('CLI integration', () => {
  test('explicit target mode updates module files, preserves hashbang, and leaves other files untouched', (t) => {
    // No Git repository: explicit paths must not fall back to file discovery.
    const directory = mkdtempSync(join(tmpdir(), 'genkit-copyright-'));
    t.after(() => rmSync(directory, { recursive: true, force: true }));

    const targets = ['selected.js', 'selected.mjs', 'selected.cjs'];
    const source = `#!/usr/bin/env node\n${body}`;
    const unrelated = join(directory, 'unrelated.js');

    for (const filename of targets) {
      writeFileSync(join(directory, filename), source);
    }
    writeFileSync(unrelated, body);

    const before = run(
      process.execPath,
      [runner, checker, ...targets, '--check'],
      directory
    );
    assert.equal(before.status, 1, before.stderr);
    for (const filename of targets) {
      assert.match(before.stderr, new RegExp(filename.replace('.', '\\.')));
    }

    const update = run(
      process.execPath,
      [runner, checker, ...targets],
      directory
    );
    assert.equal(update.status, 0, update.stderr);

    for (const filename of targets) {
      const updated = readFileSync(join(directory, filename), 'utf8');
      assert.ok(updated.startsWith('#!/usr/bin/env node\n/**\n'));
      const executed = run(process.execPath, [filename], directory);
      assert.equal(executed.status, 0, executed.stderr);
      assert.equal(executed.stdout.trim(), 'fixture');
    }

    const after = run(
      process.execPath,
      [runner, checker, '--check', ...targets],
      directory
    );
    assert.equal(after.status, 0, after.stderr);
    assert.equal(readFileSync(unrelated, 'utf8'), body);
  });

  test('git discovery updates missing module files, skips already-licensed and ignored files, and is idempotent', (t) => {
    const directory = mkdtempSync(join(tmpdir(), 'genkit-copyright-'));
    t.after(() => rmSync(directory, { recursive: true, force: true }));

    const git = run('git', ['init', '--quiet'], directory);
    assert.equal(git.status, 0, git.stderr);

    const missingFiles = ['a.mjs', 'b.cjs', 'c.mts', 'd.cts'];
    for (const filename of missingFiles) {
      writeFileSync(
        join(directory, filename),
        filename.endsWith('js') ? `#!/usr/bin/env node\n${body}` : body
      );
    }

    const licensedContent = `#!/usr/bin/env node\r\n${existingLicense}${body}`;
    writeFileSync(join(directory, 'licensed.mjs'), licensedContent);
    writeFileSync(join(directory, 'ignored.json'), '{"ok": true}\n');

    const before = run(
      process.execPath,
      [runner, checker, '--check'],
      directory
    );
    assert.equal(before.status, 1, before.stderr);
    for (const filename of missingFiles) {
      assert.match(before.stderr, new RegExp(filename.replace('.', '\\.')));
    }
    assert.doesNotMatch(before.stderr, /licensed\.mjs|ignored\.json/);

    const update = run(process.execPath, [runner, checker], directory);
    assert.equal(update.status, 0, update.stderr);

    const after = run(
      process.execPath,
      [runner, checker, '--check'],
      directory
    );
    assert.equal(after.status, 0, after.stderr);

    assert.equal(
      readFileSync(join(directory, 'licensed.mjs'), 'utf8'),
      licensedContent
    );
    assert.equal(
      readFileSync(join(directory, 'ignored.json'), 'utf8'),
      '{"ok": true}\n'
    );

    const snapshot = missingFiles.map((f) =>
      readFileSync(join(directory, f), 'utf8')
    );
    const secondUpdate = run(process.execPath, [runner, checker], directory);
    assert.equal(secondUpdate.status, 0, secondUpdate.stderr);
    assert.deepEqual(
      missingFiles.map((f) => readFileSync(join(directory, f), 'utf8')),
      snapshot
    );
  });
});
