---
name: genkit-tools-testing
description: Guide for writing and reviewing Vitest unit tests (*.test.ts) in genkit-tools/. Use when creating, modifying, fixing, or reviewing tests under genkit-tools/.
---

# Genkit Tools Testing Guide

## 1. Test Structure & Philosophy

- **One behavior per test**: Keep each `it(...)` block focused on a single behavior following `arrange -> act -> assert` with a clear, behavior-driven description using direct present-tense verbs rather than `'should ...'`. Split tests that assert multiple independent functions or behaviors.
- **Keep `arrange` blocks minimal**: Only specify input fields relevant to the behavior under test and rely on builder defaults for the rest.
- **Test edge cases at the right layer**: When a thin wrapper delegates to an already-tested unit, verify wiring with a concise integration test and test edge cases directly against the underlying unit.
- **Prefer single structured assertions**: Use one `toMatchObject` / `toEqual` assertion on structured outputs instead of scattering field-by-field `expect(...)` calls on the same object, and avoid asserting incidental ordering (e.g. `Object.keys(...)` insertion order) when order isn't part of the contract. Similarly, avoid scattering multiple `toContain` / `not.toContain` assertions on the same formatted string or CLI output — prefer an exact `toBe` on deterministic output, a small extractor (e.g. `extractHeadings`) with `toEqual`, or `it.each`.
- **Watch assertion sprawl**: If a single `it(...)` accumulates more than ~3–4 `expect(...)` calls, pause and check whether it should be a single `toEqual`/`toBe`, parameterized with `it.each`, or split into focused tests.
- **Parameterized variations (`it.each`)**: Use `it.each` when verifying the same behavior across multiple input variations and a table meaningfully reduces duplication:
  - Prefer **separate `it(...)` blocks** when cases exercise distinct behaviors or branches, need different setup or assertions, or are simple enough that `it.each` adds more indirection than clarity.
  - Prefer **named-object rows** (`it.each([{ name: '...', ..., expected: ... }])` with `$name` in the test title) over positional tuples whenever rows have 3+ fields or complex objects; simple 2-element `[input, expected]` scalar tuples are fine for concise mappings.
- **Test our logic, not library internals**: Do not write unit tests that merely verify third-party library or Zod schema validation behavior. Focus on our domain logic, transformations, edge-case fallbacks, and error handling.

## 2. File Layout & Shared Fixtures

- **Mirror `src/` in `tests/`**: Place tests in `tests/<subpath>/<name>.test.ts` (kebab-case) mirroring `src/<subpath>/<name>.ts`.
- **Keep fixtures separate from test suites**: Put reusable builders (with sensible defaults + partial overrides), test helpers, and large fixture constants in `tests/fixtures/<domain>.ts` (nesting under `tests/fixtures/<domain>/` only if a single domain grows large) rather than embedding verbose inline objects in `*.test.ts`.
