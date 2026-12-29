---
name: genkit-tools-cli
description: Guide for writing and reviewing CLI commands and MCP server tools in genkit-tools/cli. Use when creating, modifying, or reviewing commands in cli/src/commands/ or MCP tools in cli/src/mcp/.
---

# Genkit Tools CLI & MCP Guide

## 1. CLI Commands (`cli/src/commands/`)

- **Naming & layout**: Use unified `<noun> <verb>` grammar (e.g. `flow run`, `trace list`, `trace view`, `log list`, `docs view`); prefer `view` over `get`/`read` for inspecting resources. Organize noun groups in `cli/src/commands/<noun>/` (`index.ts` for the noun command plus `<verb>.ts` per subcommand), keeping standalone commands (`start.ts`, `mcp.ts`) or tiny groups (`config.ts`) in a single file. Use camelCase for code arguments and `<argName>` in help text.
- **Runtime lifecycle**: Validate inputs and files before starting a runtime, then use `runWithManager(projectRoot, async (manager) => ...)` from `cli/src/utils/manager-utils.ts` (with `findProjectRoot()` from `@genkit-ai/tools-common/utils`) for commands that interact with a project runtime. Keep pure domain helpers in Commander-free `cli/src/utils/` modules (e.g. `actions.ts`, `docs.ts`, `trace-formatter.ts`, `manager-utils.ts`), separate from CLI/Commander wrappers (`action-cli.ts`, `help.ts`, `output-format.ts`). For action-backed `list`/`view`/`run` commands, reuse `cli/src/utils/actions.ts` (`filterActions`, `findActionByKey`, `resolveActionKey`, `toActionSummary`, `toActionDetail`, `compactViewJson`) and `cli/src/utils/action-cli.ts` (`addRuntimeCommandOptions`, `addActionRunOptions`, `addActionViewOptions`, `executeActionRun`, `formatActionDetail`).
- **Parsing `-- <command...>`**: Use `addRuntimeCommandOptions(cmd)` and `parseRuntimeCommandArgs(cmd)` from `cli/src/utils/action-cli.ts` (reading `cmd.args` from the Commander action callback parameter rather than referencing module-level `Command` constants).
- **Output channels**: Use `writeStdout` (primary command payload; no ANSI color on machine-readable output) and `writeStderr` (human-facing hints, labels, empty states) from `cli/src/utils/output.ts`, and `logger.*` from `@genkit-ai/tools-common/utils` strictly for diagnostic/server logs. Gate interactive prompts on `isInteractive()` and TTY-only notices on `isStderrTTY()`.
- **Output formats by verb**:
  - `list` / `search` (collections): 1-row-per-item table via `formatTable` (primary ID/key in column 1) by default for scannability and Unix piping; JSON array `[...]` (`[]` when empty) with `--json`.
  - `view` (single resource): Non-tabular `Key: Value` detail (`formatActionDetail`, execution tree, or raw Markdown for prose like `docs view`) by default; JSON object `{ ... }` with `--json` for all structured resources.
  - `run` (single execution): Raw result on `stdout` + minimal `Result:` / `Trace ID:` chrome on `stderr` (or streamed chunks with `--stream`) by default; `{ result, traceId }` JSON object with `--json` (zero `stderr` chrome).
- **Flags**: Support `--json` and `--fields <fields>` via `addJsonOutputOption` / `writeJsonOutput` from `cli/src/utils/output-format.ts` for machine-readable output (with field selection requiring `--json` and self-documenting invalid-field schema errors), `--output` and `--stream` where appropriate, and `.optionsGroup('Experimental Flags')` for experimental options. Omit redundant `, false` defaults on boolean `.option()` calls, and check `!== undefined` rather than truthiness on string options when empty strings matter.
- **Help & descriptions**: Capitalize command and option descriptions, add `formatHelpSection('EXAMPLES', [...])` via `.addHelpText('after', ...)`, and omit redundant `.usage('<subcommand> [flags]')` on noun commands (normalized automatically by `GenkitHelp`). `addJsonOutputOption` automatically appends the `JSON FIELDS` help section when fields are declared.
- **Registration**: Attach new verbs to their noun command in `cli/src/commands/<noun>/index.ts`. Only register new top-level commands in `cli/src/cli.ts` — use `coreCommands` for primary app dev/execution workflows (e.g. `start`, `flow`, `action`, `agent`, `model`), `observabilityCommands` for telemetry and observability inspection workflows (e.g. `log`, `trace`, `trajectory`), and `additionalCommands` for supporting utilities (e.g. `config`, `docs`, `mcp`).

## 2. MCP Tools (`cli/src/mcp/`)

- **Naming**: Use `verb_noun` in snake_case (e.g. `list_flows`, `run_flow`, `get_trace`).
- **Static vs. runtime tools**:
  - **Static tools** (e.g. `defineDocsTool(server, projectRoot?)` in `cli/src/mcp/docs.ts`): Require no running Genkit runtime.
  - **Runtime tools** (`defineFlowTools`, `defineTraceTools`, `defineRuntimeTools` taking `(server, options: McpToolOptions)`): Interact with a project runtime via `options.manager.getManager(rootOrError)`.
- **Schema & project root**: Always wrap tool inputs with `getCommonSchema(options.explicitProjectRoot, { ... })` and resolve the root with `resolveProjectRoot(options.explicitProjectRoot, opts, options.projectRoot)` before accessing `options.manager` (see `cli/src/mcp/flows.ts`).
- **Analytics & errors**: Record invocations with `record(new McpRunToolEvent('<tool_name>'))`. Catch errors and return `` `{ isError: true, content: [{ type: 'text', text: `Error: ${formatMcpError(e)}` }] }` `` instead of throwing.
- **Registration**: Wire new tool groups into `startMcpServer()` (and update server `instructions` if user-facing) in `cli/src/mcp/server.ts`.
