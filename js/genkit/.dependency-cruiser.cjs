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

// Import-boundary lint for the genkit package (`pnpm lint:deps`, also part of
// `pnpm test`). It keeps the old @genkit-ai/core -> @genkit-ai/ai -> genkit
// layering intact now that they live in one package.
//
// Pre-existing runtime cycles are baselined in
// .dependency-cruiser-known-violations.json so only new ones fail. After
// breaking a cycle, shrink the baseline with `pnpm lint:deps:baseline`.
//
// Note: dependency-cruiser parses with the `typescript` package and doesn't
// support TS 7 yet, so it picks up the TS 5.x from js/package.json.

// Files that `genkit/beta/client` may load at runtime. Everything here must
// stay browser-safe (no Node builtins, no npm deps, no registry/tracing).
const BROWSER_SAFE =
  '^src/client/|^src/core/(async|error|statusNames)[.]ts$|^src/ai/(agent-core|json-patch)[.]ts$';

/** @type {import('dependency-cruiser').IConfiguration} */
module.exports = {
  forbidden: [
    {
      name: 'core-not-to-ai',
      comment:
        'src/core is the low-level runtime and must not depend on src/ai.',
      severity: 'error',
      from: { path: '^src/core/' },
      to: { path: '^src/ai/' },
    },
    {
      name: 'internals-not-to-client',
      comment:
        'src/client is the browser-facing layer; nothing below it may depend on it.',
      severity: 'error',
      from: { path: '^src/(core|ai)/' },
      to: { path: '^src/client/' },
    },
    {
      name: 'internals-not-to-barrels',
      comment:
        'Top-level src/*.ts files are public entry points. Internals import each other directly.',
      severity: 'error',
      from: { path: '^src/(core|ai|client|http)/' },
      to: { path: '^src/[^/]+[.]ts$' },
    },
    {
      name: 'http-web-standard',
      comment:
        'genkit/http runs on any Fetch API runtime (Workers, Deno, Bun, edge), ' +
        'so it must not import Node builtins. Node-only code goes in src/http/node/.',
      severity: 'error',
      from: { path: '^src/http([.]ts$|/)', pathNot: '^src/http/node/' },
      to: { dependencyTypes: ['core'] },
    },
    {
      name: 'http-stable-no-agents',
      comment:
        'genkit/http and genkit/http/node are stable; agents and ' +
        'genkit/beta/http are beta. Only src/http/beta/ may reference agent ' +
        'code or other beta HTTP modules, even type-only.',
      severity: 'error',
      from: {
        path: '^src/http([.]ts$|-node[.]ts$|/)',
        pathNot: '^src/http/beta/',
      },
      to: { path: '^src/(ai/agent|http/beta/)' },
    },
    {
      name: 'internals-not-to-http',
      comment:
        'src/http serves actions over HTTP; the runtime must not depend on it.',
      severity: 'error',
      from: { path: '^src/(core|ai|client)/' },
      to: { path: '^src/http/' },
    },
    {
      name: 'client-browser-safe',
      comment:
        'genkit/beta/client must not pull in Node-only or heavy runtime code. ' +
        'Type-only imports are fine (erased at compile time). If you need more, ' +
        'make the target browser-safe and add it to BROWSER_SAFE.',
      severity: 'error',
      from: { path: BROWSER_SAFE },
      to: { pathNot: BROWSER_SAFE, dependencyTypesNot: ['type-only'] },
    },
    {
      name: 'core-tests-only-core',
      comment: 'tests/core exercises src/core in isolation.',
      severity: 'error',
      from: { path: '^tests/core/' },
      to: { path: '^src/(ai|client)/|^src/[^/]+[.]ts$' },
    },
    {
      name: 'src-not-to-tests',
      severity: 'error',
      from: { path: '^src/' },
      to: { path: '^tests/' },
    },
    {
      name: 'not-to-lib',
      comment: 'Import sources, not build output.',
      severity: 'error',
      from: {},
      to: { path: '^lib/' },
    },
    {
      name: 'no-circular',
      severity: 'error',
      from: { path: '^src/' },
      to: {
        circular: true,
        viaOnly: { dependencyTypesNot: ['type-only'] },
      },
    },
    {
      name: 'not-to-unresolvable',
      severity: 'error',
      from: {},
      to: { couldNotResolve: true },
    },
    {
      name: 'no-non-package-json',
      comment: 'Every npm package src/ imports must be listed in package.json.',
      severity: 'error',
      from: { path: '^src/' },
      to: { dependencyTypes: ['npm-no-pkg', 'npm-unknown'] },
    },
    {
      name: 'not-to-dev-dep',
      comment:
        'src/ is published; runtime imports of devDependencies break for users.',
      severity: 'error',
      from: { path: '^src/' },
      to: {
        dependencyTypes: ['npm-dev'],
        dependencyTypesNot: ['type-only', 'npm-peer'],
      },
    },
    {
      name: 'no-orphans',
      severity: 'warn',
      from: {
        orphan: true,
        pathNot: ['[.]d[.]ts$', '^src/[^/]+[.]ts$', '^tests/'],
      },
      to: {},
    },
  ],
  options: {
    doNotFollow: { path: 'node_modules' },
    tsPreCompilationDeps: true,
    tsConfig: { fileName: 'tsconfig.test.json' },
    enhancedResolveOptions: {
      exportsFields: ['exports'],
      conditionNames: ['import', 'require', 'node', 'default', 'types'],
      mainFields: ['module', 'main', 'types', 'typings'],
    },
  },
};
