# Genkit CLI

The package contains the CLI for Genkit, an open source framework with rich local tooling to help app developers build, test, deploy, and monitor AI-powered features for their apps with confidence. Genkit is built by Firebase, Google's app development platform that is trusted by millions of businesses around the world.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

Review the [documentation](https://genkit.dev/docs/get-started) for details and samples.

To install the CLI:

```bash
npm install -g genkit-cli
```

Available commands (run `genkit <command> --help` for the options of each command):

### Core Commands

- `start [flags] [-- <command...>]`

  start your app in Genkit dev mode with the Developer UI (use `--flutter` for Flutter apps)

- `action list [flags] [-- <command...>]`, `action view [flags] <key> [-- <command...>]`, `action run [flags] <key> [data] [-- <command...>]`

  list, inspect, and run any registered Genkit action

- `agent list [flags] [-- <command...>]`, `agent view [flags] <name> [-- <command...>]`, `agent run [flags] <name> [data] [-- <command...>]`

  list, inspect, and run registered Genkit agents (supports `--prompt`, `--session-id`, `--snapshot-id`, and `--state`)

- `flow list [flags] [-- <command...>]`, `flow view [flags] <name> [-- <command...>]`, `flow run [flags] <flowName> [data] [-- <command...>]`

  list, inspect, and run Genkit flows

- `model list [flags] [-- <command...>]`, `model view [flags] <name> [-- <command...>]`

  list and inspect registered Genkit models

### Observability Commands

- `log list [flags]`

  inspect runtime logs in reverse chronological order

- `trace list [flags]`, `trace view [flags] <traceId>`

  list and inspect recorded traces

- `trajectory view [flags] [traceId]`, `trajectory export [flags] [traceId]`

  inspect and export agent trajectories (supports `--session [sessionId]` and ATIF v1.8 export)

### Additional Commands

- `config get <tag>`, `config set <tag> <value>`

  get or set CLI configuration values

- `docs list [language]`, `docs search <query> [language]`, `docs view <filePath>`

  list, search, and read Genkit documentation

- `mcp [flags]`

  run the Genkit MCP stdio server
