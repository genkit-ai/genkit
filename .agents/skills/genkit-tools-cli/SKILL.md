---
name: genkit-tools-cli
description: Guide for writing and reviewing CLI commands and MCP server tools in genkit-tools/cli. Use when creating, modifying, or reviewing commands in cli/src/commands/ or MCP tools in cli/src/mcp/.
---

# Genkit Tools CLI & MCP Guide

## 1. CLI Commands (`cli/src/commands/`)

- **Naming & layout**: Use unified `<noun> <verb>` grammar (e.g. `flow run`, `trace list`, `trace view`, `log list`, `docs view`). Organize multi-verb nouns in `cli/src/commands/<noun>/` (`index.ts` for the noun command plus `<verb>.ts` per subcommand) and single-entry commands directly under `cli/src/commands/` (`start.ts`, `config.ts`, `mcp.ts`). Use camelCase for code arguments and `<argName>` in help text.
- **Runtime lifecycle**: Use `runWithManager(projectRoot, async (manager) => ...)` from `../utils/manager-utils.js` (with `findProjectRoot()` from `@genkit-ai/tools-common/utils`) for commands that interact with a project runtime (see `cli/src/commands/flow/run.ts`).
- **Parsing `-- <command...>`**: Read `cmd.args` from the Commander action callback parameter (`action(async (..., cmd: Command) => ...)`) rather than referencing module-level `Command` constants.
- **Output channels**: Use `writeStdout` (primary command payload; no ANSI color on machine-readable output) and `writeStderr` (human-facing hints, labels, empty states) from `../utils/output.js`, and `logger.*` from `@genkit-ai/tools-common/utils` strictly for diagnostic/server logs. Gate interactive prompts on `isInteractive()` and TTY-only notices on `isStderrTTY()`.
- **Flags & help**: Support `--json` for machine-readable output (emitting canonical JSON, e.g. arrays `[...]` for `list` commands), `--output` and `--stream` where appropriate, `.optionsGroup('Experimental Flags')` for experimental options, and `formatHelpSection('EXAMPLES', [...])` via `.addHelpText('after', ...)`.
- **Registration**: Register new top-level commands in `coreCommands`, `additionalCommands`, or `hiddenCommands` in `cli/src/cli.ts`.

## 2. MCP Tools (`cli/src/mcp/`)

- **Naming**: Use `verb_noun` in snake_case (e.g. `list_flows`, `run_flow`, `get_trace`).
- **Static vs. runtime tools**:
  - **Static tools** (e.g. `defineDocsTool(server, projectRoot?)` in `cli/src/mcp/docs.ts`): Require no running Genkit runtime.
  - **Runtime tools** (`defineFlowTools`, `defineTraceTools`, `defineRuntimeTools` taking `(server, options: McpToolOptions)`): Interact with a project runtime via `options.manager.getManager(rootOrError)`.
- **Schema & project root**: Always wrap tool inputs with `getCommonSchema(options.explicitProjectRoot, { ... })` and resolve the root with `resolveProjectRoot(options.explicitProjectRoot, opts, options.projectRoot)` before accessing `options.manager` (see `cli/src/mcp/flows.ts`).
- **Analytics & errors**: Record invocations with `record(new McpRunToolEvent('<tool_name>'))`. Catch errors and return `` `{ isError: true, content: [{ type: 'text', text: `Error: ${formatMcpError(e)}` }] }` `` instead of throwing.
- **Registration**: Wire new tool groups into `startMcpServer()` (and update server `instructions` if user-facing) in `cli/src/mcp/server.ts`.
