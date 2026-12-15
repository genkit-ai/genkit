# Genkit Monorepo Guide

`js/`, `genkit-tools/`, and `go/` are separate workspaces with independent lockfiles and builds. Read the area guide before planning, editing, or reviewing changes:

- `js/` (JS SDK & plugins): `js/AGENTS.md`
- `genkit-tools/` (CLI, MCP, telemetry server, shared schemas): `genkit-tools/AGENTS.md`
- `go/` (Go SDK & plugins): `go/AGENTS.md`

## Repo-Wide Checks

- Run `pnpm format` from the repo root to apply Prettier formatting and add missing `Copyright <year> Google LLC` Apache-2.0 headers (`pnpm format:check` to verify; `go fmt -C go ./...` for Go).
- Run `pnpm test:scripts` from the repo root to test root tooling scripts under `scripts/`.
- When creating, modifying, fixing, or reviewing TypeScript tests across `js/`, `genkit-tools/`, or `scripts/`, read and follow `.agents/skills/ts-testing/SKILL.md`.
- Use Conventional Commit and PR headers (`<= 120` chars, non-empty scope per `commitlint.config.js`) with scopes prefixed by the workspace directory, e.g. `fix(js/genkit): ...`, `fix(genkit-tools/cli): ...`, or `feat(go/ai): ...`.
- When changing workspace layout, build/test commands, or repo-wide conventions, update the relevant `AGENTS.md` in the same PR.

## pnpm Workspaces & Catalogs

- **Edit shared versions in `pnpm-workspace.yaml`**: In workspaces with a `catalog:` (`genkit-tools/`, `js/`), bump shared dependencies under `catalog:` in `<workspace>/pnpm-workspace.yaml` and run `pnpm install` rather than replacing `"catalog:"` in individual `package.json` files.
- **Do not use `"catalog:"` in `samples/`**: Sample `package.json` files must keep explicit semver ranges so users can copy-paste a sample and run `npm i` standalone.
- **Avoid `pnpm update --no-save` under `catalogMode: prefer`**: It can write extra `catalogs:` entries to `pnpm-lock.yaml` without updating `pnpm-workspace.yaml`, causing CI to fail with `ERR_PNPM_LOCKFILE_CONFIG_MISMATCH`.
- **Verify frozen lockfile**: After any dependency edit, run `pnpm install` to update the lockfile. To verify the lockfile is correct and up-to-date (including after rebase conflict resolution), run `pnpm install --frozen-lockfile` in that workspace before pushing, and keep `minimumReleaseAge` intact.
