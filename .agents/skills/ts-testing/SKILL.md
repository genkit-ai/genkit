---
name: ts-testing
description: Guide for writing and reviewing TypeScript tests (*.test.ts and *_test.ts) across js/, genkit-tools/, and scripts/. Use when creating, modifying, fixing, or reviewing tests in any TypeScript workspace.
---

# TypeScript Testing Guide

## 1. Test Structure & Philosophy

- **One behavior per test**: Keep each `it(...)` block focused on a single behavior following `arrange -> act -> assert` with a clear, behavior-driven description. Split tests that assert multiple independent functions or behaviors.
- **Keep `arrange` blocks minimal**: Only specify input fields relevant to the behavior under test and rely on builder defaults for the rest.
- **Test edge cases at the right layer**: When a thin wrapper or CLI delegates to an already-tested unit, verify wiring with a concise integration test and test edge cases directly against the underlying unit.
- **Prefer single structured assertions**: Use one structured equality assertion on deterministic outputs (`toEqual` / `toMatchObject` in Vitest; `assert.deepEqual` / `assert.equal` via `node:assert/strict`) instead of scattering field-by-field checks on the same object, and avoid asserting incidental ordering (e.g. `Object.keys(...)` insertion order) when order isn't part of the contract. Similarly, avoid scattering multiple substring checks on the same formatted string or CLI output — prefer exact equality on deterministic output, a small extractor (e.g. `extractHeadings`) with deep equality, or parameterized cases.
- **Watch assertion sprawl**: If a single `it(...)` accumulates more than ~3–4 assertions, pause and check whether it should be a single structured assertion, parameterized, or split into focused tests.
- **Parameterized variations**: Parameterize (`it.each` in Vitest; `for (const ... of ...) { it(...) }` in `node:test`) when verifying the same behavior across multiple input variations and a table meaningfully reduces duplication:
  - Prefer **separate `it(...)` blocks** when cases exercise distinct behaviors or branches, need different setup or assertions, or are simple enough that parameterization adds more indirection than clarity.
  - Prefer **named-object rows** over positional tuples whenever rows have 3+ fields or complex objects; simple 2-element `[input, expected]` scalar tuples are fine for concise mappings.
- **Test our logic, not library internals**: Do not write unit tests that merely verify third-party library or Zod schema validation behavior. Focus on our domain logic, transformations, edge-case fallbacks, and error handling.

## 2. Workspace Runners & File Layout

> [!IMPORTANT]
> Always check the target package's `package.json` `test` script (and `vitest.config.*`, if present) first and match its existing runner (`vitest` vs `node:test`) and filename glob (`*.test.ts` vs `*_test.ts`) — mismatched filenames are silently skipped by the runner.

| Area            | Runner                                                                         | File Layout                                                     | Shared Fixtures                                                                 | Command                  |
| :-------------- | :----------------------------------------------------------------------------- | :-------------------------------------------------------------- | :------------------------------------------------------------------------------ | :----------------------- |
| `genkit-tools/` | Vitest                                                                         | `tests/<subpath>/<name>.test.ts` (kebab-case, mirroring `src/`) | `tests/fixtures/<domain>.ts` (nested under `tests/fixtures/<domain>/` if large) | `pnpm test:genkit-tools` |
| `js/`           | `node:test` (`tsx --test`); Vitest in `compat-oai`, `firebase`, `google-cloud` | `tests/**/*_test.ts` (including Vitest plugins)                 | `tests/fixtures/` or local helpers                                              | `pnpm test:js`           |
| `scripts/`      | `node:test` (`tsx --test`)                                                     | Co-located `scripts/*_test.ts`                                  | Local helpers                                                                   | `pnpm test:scripts`      |

- **Keep fixtures separate from test suites**: Put reusable builders (with sensible defaults + partial overrides), test helpers, and large fixture constants in dedicated fixture modules rather than embedding verbose inline objects in test files. In `genkit-tools/`, place them in `tests/fixtures/<domain>.ts` (nesting under `tests/fixtures/<domain>/` only if a single domain grows large); in `js/` and `scripts/`, follow the fixture layout in the table above.
