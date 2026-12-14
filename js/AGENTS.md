# Genkit JS - Developer Guide

This document defines module, documentation, and testing conventions for contributors and AI coding agents working under `js/`.

## 1. Imports & Documentation

- **Relative imports**: Use explicit `.js` extensions on all relative file imports in source files (e.g., `from './foo.js'`).
- **JSDocs & examples**: Document exported SDK members with JSDoc comments (`CONTRIBUTING.md`). In JSDoc `@example` blocks, READMEs, and samples, use `@genkit-ai/google-genai` (e.g., `googleAI.model('gemini-flash-latest')` or current models in `js/plugins/google-genai/src/googleai/gemini.ts`) rather than the legacy `@genkit-ai/googleai` package or deprecated model IDs.

## 2. Testing & Verification

- **Unit tests (`tests/**/*_test.ts`)**: Whenever creating, modifying, fixing, or reviewing unit tests in `js/`, read and follow the `ts-testing` skill (`../.agents/skills/ts-testing/SKILL.md`) first. Check the package's `package.json` `test` script (and `vitest.config.*`, if present) to match its runner (`node:test` vs Vitest) and filename pattern.
- **Verification**: Run `pnpm build:js` and `pnpm test:js` from the repo root (or `pnpm build` and `pnpm test` in a package directory; rebuild via `pnpm build:js` when editing `genkit`).
