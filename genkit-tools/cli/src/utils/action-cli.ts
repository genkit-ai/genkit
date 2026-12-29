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

import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import * as clc from 'colorette';
import { Option, type Command } from 'commander';
import { writeFile } from 'fs/promises';
import {
  ACTION_RUN_JSON_FIELDS,
  summarizeOversizedSchema,
  type ActionDetail,
} from './actions.js';
import { RUNTIME_HELP_SECTION } from './help.js';
import {
  EXPERIMENTAL_AUTH_OPTION_HELP,
  runWithManager,
} from './manager-utils.js';
import { parseJson } from './option-parsers.js';
import {
  addJsonOutputOption,
  writeJsonOutput,
  type JsonOutputOptions,
} from './output-format.js';
import { writeStderr, writeStdout } from './output.js';

/** Shared options for commands that can spawn an ephemeral runtime via `-- <command...>`. */
export interface RuntimeCommandOptions {
  /** --experimental-auth. */
  experimentalAuth?: boolean;
}

/** Shared options for `action view`, `flow view`, `model view`, and `agent view`. */
export interface ActionViewOptions
  extends JsonOutputOptions, RuntimeCommandOptions {
  /** Show full output without omitting large fields. */
  full?: boolean;
}

/** Shared options for `action run` and `flow run`. */
export interface ActionRunOptions
  extends JsonOutputOptions, RuntimeCommandOptions {
  output?: string;
  stream?: boolean;
  context?: Record<string, unknown>;
}

/** Extra formatted section appended to human-readable action detail output. */
export interface ActionDetailSection {
  label: string;
  value: string;
  /** If true, prints the label on its own line followed by the value on subsequent lines. */
  multiline?: boolean;
}

/** Options controlling how {@link formatActionDetail} renders schema blocks. */
export interface FormatActionDetailOptions {
  /** Render oversized schema/metadata blocks in full instead of 1-line summaries. */
  full?: boolean;
  /** Byte threshold above which schema/metadata blocks are summarized when `full` is not set. */
  maxSchemaBytes?: number;
}

/**
 * Formats a schema or metadata field as an {@link ActionDetailSection},
 * summarizing it on a single line when it exceeds the inline byte cap and
 * `full` is not set.
 */
export function formatSchemaSection(
  label: string,
  jsonField: string,
  value: unknown,
  options?: FormatActionDetailOptions
): ActionDetailSection {
  if (!options?.full) {
    const summary = summarizeOversizedSchema(
      value,
      jsonField,
      options?.maxSchemaBytes
    );
    if (summary) {
      return { label, value: summary };
    }
  }
  return {
    label,
    value: JSON.stringify(value, undefined, 2),
    multiline: true,
  };
}

/**
 * Formats an action detail record into human-readable sections.
 */
export function formatActionDetail(
  detail: ActionDetail,
  extraSections: readonly ActionDetailSection[] = [],
  options?: FormatActionDetailOptions
): string {
  const lines: string[] = [
    `${clc.bold('Key:')}         ${detail.key}`,
    `${clc.bold('Type:')}        ${detail.type || 'unknown'}`,
    `${clc.bold('Name:')}        ${detail.name}`,
  ];

  if (detail.description) {
    lines.push(`${clc.bold('Description:')} ${detail.description}`);
  }

  const pushSection = (section: ActionDetailSection) => {
    if (section.multiline) {
      lines.push('', `${clc.bold(`${section.label}:`)}`, section.value);
    } else {
      const pad = Math.max(1, 13 - (section.label.length + 1));
      lines.push(
        `${clc.bold(`${section.label}:`)}${' '.repeat(pad)}${section.value}`
      );
    }
  };

  for (const section of extraSections) {
    pushSection(section);
  }

  if (detail.inputSchema) {
    pushSection(
      formatSchemaSection(
        'Input Schema',
        'inputSchema',
        detail.inputSchema,
        options
      )
    );
  }

  if (detail.outputSchema) {
    pushSection(
      formatSchemaSection(
        'Output Schema',
        'outputSchema',
        detail.outputSchema,
        options
      )
    );
  }

  if (detail.metadata && Object.keys(detail.metadata).length > 0) {
    pushSection(
      formatSchemaSection('Metadata', 'metadata', detail.metadata, options)
    );
  }

  return lines.join('\n');
}

/**
 * Extracts trailing `-- <command...>` runtime arguments from Commander's
 * `cmd.args` using `argv` (defaults to `process.argv`).
 *
 * Commander strips the `--` separator from `cmd.args`; locating `--` in `argv`
 * distinguishes positional arguments belonging to the CLI command from the
 * ephemeral runtime command. A trailing `--` with no following arguments is
 * ignored (`runtimeCommand: undefined`).
 */
export function parseRuntimeCommandArgs(
  cmd: Command,
  argv: readonly string[] = process.argv
): { commandArgs: string[]; runtimeCommand?: string[] } {
  const dashDashIndex = argv.indexOf('--');
  if (dashDashIndex !== -1) {
    const numArgsAfterDashDash = argv.length - dashDashIndex - 1;
    if (numArgsAfterDashDash > 0) {
      return {
        runtimeCommand: cmd.args.slice(-numArgsAfterDashDash),
        commandArgs: cmd.args.slice(0, cmd.args.length - numArgsAfterDashDash),
      };
    }
  }
  return { commandArgs: [...cmd.args] };
}

/**
 * Attaches ephemeral runtime spawning support (`allowExcessArguments(true)`,
 * `--experimental-auth`, the `RUNTIME` help section, and a `preAction` guard
 * ensuring required positional arguments precede `-- <command...>`) to a
 * runtime-backed command (`list`, `view`, or `run`).
 */
export function addRuntimeCommandOptions(cmd: Command): Command {
  return cmd
    .allowExcessArguments(true)
    .addOption(
      new Option(
        '--experimental-auth',
        EXPERIMENTAL_AUTH_OPTION_HELP
      ).helpGroup('Experimental Flags')
    )
    .addHelpText('after', RUNTIME_HELP_SECTION)
    .hook('preAction', (thisCommand) => {
      const { commandArgs, runtimeCommand } =
        parseRuntimeCommandArgs(thisCommand);
      const requiredArgs = thisCommand.registeredArguments.filter(
        (arg) => arg.required
      );
      if (runtimeCommand && commandArgs.length < requiredArgs.length) {
        thisCommand.error(
          `error: missing required argument '${requiredArgs[commandArgs.length].name()}'`
        );
      }
    });
}

/**
 * Attaches the shared `view` subcommand options (`--full`, `--json`,
 * `--fields`, `--experimental-auth`, and `-- <command...>` runtime support).
 */
export function addActionViewOptions(
  cmd: Command,
  jsonFields: readonly string[]
): Command {
  return addRuntimeCommandOptions(
    addJsonOutputOption(
      cmd.option('--full', 'Show full output without omitting large fields'),
      jsonFields
    )
  );
}

/**
 * Attaches the shared execution options (`--stream`, `--context`, `--output`,
 * `--json`, `--fields`, `--experimental-auth`) to a `run` subcommand.
 */
export function addActionRunOptions(
  cmd: Command,
  targetLabel: string
): Command {
  return addRuntimeCommandOptions(
    addJsonOutputOption(
      cmd
        .option('-s, --stream', 'Stream output chunks as JSON')
        .option(
          '-c, --context <JSON>',
          'JSON object passed to context',
          parseJson
        )
        .option(
          '--output <filename>',
          `Name of the output file to write the ${targetLabel} result`
        ),
      ACTION_RUN_JSON_FIELDS
    )
  );
}

/** Optional overrides for {@link executeActionRun} (e.g. session init for agents). */
export interface ExecuteActionRunExtras {
  /** Initialization parameters passed to `manager.runAction({ init })`. */
  init?: Record<string, unknown>;
  /** Pre-built input payload used instead of parsing `[data]` JSON. */
  inputOverride?: unknown;
  /**
   * Optional custom renderer for human-readable (non-`--json`) results.
   * Return `true` if handled, or `false` to fall back to the default output.
   */
  renderHumanResult?: (result: unknown, traceId: string | undefined) => boolean;
  /**
   * Optional hook invoked with the action result in both `--json` and
   * human-readable modes (e.g. to set `process.exitCode` on failed turns).
   */
  onResult?: (result: unknown) => void;
}

/**
 * Executes a registered Genkit action using the shared Reflection API runner.
 * Used by `action run`, `agent run`, and `flow run`.
 */
export async function executeActionRun(
  actionKey: string,
  data: string | undefined,
  options: ActionRunOptions,
  cmd: Command,
  extras?: ExecuteActionRunExtras
): Promise<void> {
  const { commandArgs, runtimeCommand } = parseRuntimeCommandArgs(cmd);
  if (runtimeCommand && commandArgs.length === 0) {
    logger.error('Missing required action/flow argument before `--`.');
    process.exitCode = 1;
    return;
  }
  const actualData: string | undefined = runtimeCommand
    ? commandArgs.length > 1
      ? commandArgs[1]
      : undefined
    : data;

  if (options.stream && options.json) {
    logger.error('--stream is not supported with --json.');
    process.exitCode = 1;
    return;
  }

  let parsedInput: unknown;
  if (extras?.inputOverride !== undefined) {
    parsedInput = extras.inputOverride;
  } else if (actualData !== undefined) {
    try {
      parsedInput = parseJson(actualData);
    } catch (e: unknown) {
      logger.error(
        `Invalid JSON in [data]: ${e instanceof Error ? e.message : String(e)}`
      );
      process.exitCode = 1;
      return;
    }
  }

  const projectRoot = await findProjectRoot();

  const runAction = async (manager: BaseRuntimeManager) => {
    let traceId: string | undefined;
    const response = await manager.runAction(
      {
        key: actionKey,
        input: parsedInput,
        ...(extras?.init ? { init: extras.init } : {}),
        context: options.context,
      },
      options.stream
        ? (chunk) => writeStdout(JSON.stringify(chunk, undefined, '  '))
        : undefined,
      (tid) => {
        traceId = tid;
      }
    );

    const result = response.result;
    const resolvedTraceId = traceId ?? response.telemetry?.traceId;

    extras?.onResult?.(result);

    if (options.json) {
      writeJsonOutput(
        {
          result,
          traceId: resolvedTraceId,
        },
        options
      );
    } else if (!extras?.renderHumanResult?.(result, resolvedTraceId)) {
      writeStderr(clc.green('Result:'));
      const resultOutput =
        typeof result === 'string'
          ? result
          : JSON.stringify(result, undefined, '  ');
      writeStdout(resultOutput);
      if (resolvedTraceId) {
        writeStderr(`${clc.cyan('Trace ID:')} ${resolvedTraceId}`);
      }
    }

    if (options.output && result !== undefined) {
      await writeFile(options.output, JSON.stringify(result, undefined, ' '));
    }
  };

  await runWithManager(projectRoot, runAction, {
    runtimeCommand,
    waitForActionKeys: [actionKey],
    auth: options.experimentalAuth,
  });
}
