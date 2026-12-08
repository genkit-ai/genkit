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

/**
 * Enforces the internal layering that used to be guaranteed by the
 * `@genkit-ai/core` / `@genkit-ai/ai` package boundaries:
 *
 *   src/core    -> nothing else in src
 *   src/ai      -> src/core
 *   src/client  -> browser-safe modules only (see BROWSER_ALLOWED)
 *   src/*.ts    -> anything (public entry points)
 *
 * Imports are extracted with a regex rather than the TS compiler to keep this
 * dependency-free; `import type` / `export type` statements are ignored since
 * they are erased at runtime.
 */

import * as assert from 'assert';
import { existsSync, readdirSync, readFileSync, statSync } from 'fs';
import { describe, it } from 'node:test';
import { dirname, join, relative, resolve } from 'path';

const srcDir = resolve(import.meta.dirname, '../src');

function listTs(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) return listTs(p);
    return p.endsWith('.ts') && !p.endsWith('.d.ts') ? [p] : [];
  });
}

// `[^;]*?` keeps a `from` clause from matching across statements (e.g. an
// `export function` followed later by an unrelated `from '...'`).
const importRe =
  /(?:^|\n)\s*(import|export)\s+(type\s+)?(?:[^;]*?\s+from\s+)?['"]([^'"]+)['"]/g;
const dynamicImportRe = /\bimport\(\s*['"]([^'"]+)['"]\s*\)/g;

interface Import {
  specifier: string;
  /** Repo-relative (to src) target path for relative imports. */
  target?: string;
  typeOnly: boolean;
}

function importsOf(file: string): Import[] {
  // Drop comments so JSDoc examples (`import { x } from 'genkit'`) don't count.
  const src = readFileSync(file, 'utf8')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/^\s*\/\/.*$/gm, '');
  const out: Import[] = [];
  const add = (specifier: string, typeOnly: boolean) => {
    let target: string | undefined;
    if (specifier.startsWith('.')) {
      const abs = resolve(dirname(file), specifier).replace(/\.js$/, '.ts');
      target = relative(srcDir, existsSync(abs) ? abs : join(abs, 'index.ts'));
    }
    out.push({ specifier, target, typeOnly });
  };
  for (const m of src.matchAll(importRe)) add(m[3], !!m[2]);
  for (const m of src.matchAll(dynamicImportRe)) add(m[1], false);
  return out;
}

const files = listTs(srcDir).map((f) => relative(srcDir, f));
const graph = new Map(files.map((f) => [f, importsOf(join(srcDir, f))]));

function violations(
  fromPrefix: string,
  isForbidden: (target: string) => boolean
): string[] {
  return files
    .filter((f) => f.startsWith(fromPrefix))
    .flatMap((f) =>
      graph
        .get(f)!
        .filter((i) => i.target && isForbidden(i.target))
        .map((i) => `${f} -> ${i.specifier}`)
    );
}

const isTopLevel = (t: string) => !t.includes('/');

describe('source layering', () => {
  it('src/core does not import from ai, client or entry points', () => {
    assert.deepStrictEqual(
      violations(
        'core/',
        (t) => t.startsWith('ai/') || t.startsWith('client/') || isTopLevel(t)
      ),
      []
    );
  });

  it('src/ai does not import from client or entry points', () => {
    assert.deepStrictEqual(
      violations('ai/', (t) => t.startsWith('client/') || isTopLevel(t)),
      []
    );
  });

  it('genkit/beta/client only pulls in browser-safe modules at runtime', () => {
    // `genkit/beta/client` is bundled into browser apps. Everything reachable
    // from it through runtime (non-type) imports must be listed here; adding to
    // this list means checking the module has no Node-only dependencies.
    const BROWSER_ALLOWED = [
      /^client\//,
      /^core\/async\.ts$/,
      /^ai\/agent-core\.ts$/,
      /^ai\/json-patch\.ts$/,
    ];
    const seen = new Set<string>();
    const bad: string[] = [];
    const visit = (file: string) => {
      if (seen.has(file)) return;
      seen.add(file);
      for (const i of graph.get(file) ?? []) {
        if (i.typeOnly) continue;
        if (!i.target) {
          bad.push(`${file} -> ${i.specifier} (external)`);
          continue;
        }
        if (!BROWSER_ALLOWED.some((re) => re.test(i.target!))) {
          bad.push(`${file} -> ${i.specifier}`);
          continue;
        }
        visit(i.target);
      }
    };
    visit('client/index.ts');
    assert.deepStrictEqual(bad, []);
  });
});
