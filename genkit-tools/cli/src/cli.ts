/**
 * Copyright 2024 Google LLC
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

import { ToolPluginSubCommandsSchema } from '@genkit-ai/tools-common/plugin';
import {
  LOG_LEVELS,
  RunCommandEvent,
  detectRuntime,
  findProjectRoot,
  logger,
  notifyAnalyticsIfFirstRun,
  record,
  resolveInitialLogLevel,
  type LogLevel,
} from '@genkit-ai/tools-common/utils';
import type { Command } from 'commander';
import { Option, program } from 'commander';
import { action } from './commands/action/index.js';
import { agent } from './commands/agent/index.js';
import { config } from './commands/config.js';
import { devTestModel } from './commands/dev-test-model.js';
import { docs } from './commands/docs/index.js';
import { flow } from './commands/flow/index.js';
import { log } from './commands/log/index.js';
import { mcp } from './commands/mcp.js';
import { model } from './commands/model/index.js';
import { getPluginCommands, getPluginSubCommand } from './commands/plugins.js';
import { start } from './commands/start.js';
import { trace } from './commands/trace/index.js';
import { applyHelpConfig, formatHelpSection } from './utils/help.js';
import { warnIfLegacyGenkitContext } from './utils/legacy-context-warning.js';
import { parseCliLogLevel } from './utils/option-parsers.js';
import { isInteractive, isStderrTTY } from './utils/output.js';
import { detectCLIRuntime } from './utils/runtime-detector.js';
import { showUpdateNotification } from './utils/updates.js';
import { version } from './utils/version.js';

/**
 * Core user-facing commands displayed under CORE COMMANDS in root help.
 */
const coreCommands: Command[] = [start, action, agent, flow, model, trace, log];

/**
 * Additional user-facing commands displayed under ADDITIONAL COMMANDS in root help.
 */
const additionalCommands: Command[] = [config, docs, mcp];

/**
 * Internal/hidden built-in commands that remain invocable but omitted from root help.
 */
const hiddenCommands: Command[] = [devTestModel];

const knownCommandNames = new Set(
  [...coreCommands, ...additionalCommands, ...hiddenCommands].map((c) =>
    c.name()
  )
);

/**
 * Migration hints for 1.x colon-delimited commands retired in 2.0.
 */
const RENAMED_COMMANDS: Record<string, string> = {
  'start:flutter': 'genkit start --flutter',
  'flow:run': 'genkit flow run',
  'trace:list': 'genkit trace list',
  'trace:get': 'genkit trace view',
  'log:list': 'genkit log list',
  'docs:list': 'genkit docs list',
  'docs:read': 'genkit docs view',
  'docs:search': 'genkit docs search',
};

/**
 * Guidance for 1.x commands removed without a direct replacement in 2.0.
 */
const REMOVED_COMMANDS: Record<string, string> = {
  'flow:batch-run':
    "Run 'genkit flow run <flowName> [data]' in a loop instead.",
  'flow:batchRun': "Run 'genkit flow run <flowName> [data]' in a loop instead.",
};

function getCommandPath(cmd: Command): string[] {
  const path: string[] = [];
  let current: Command | null = cmd;
  while (current && current.parent) {
    path.unshift(current.name());
    current = current.parent;
  }
  return path;
}

interface RootCliOptions {
  nonInteractive?: boolean;
  updateNotification?: boolean;
  logLevel?: LogLevel;
}

/** Main entry point for CLI. */
export async function startCLI(): Promise<void> {
  program
    .name('genkit')
    .description(
      'Build, test, and inspect Genkit AI applications from the command line.'
    )
    .usage('<command> [flags]')
    .version(version, '-V, --version', 'Show CLI version')
    .option('--no-update-notification', 'Do not show update notification')
    .option(
      '--non-interactive',
      'Run in non-interactive mode. All interactions will use the default choice.'
    )
    .addOption(
      new Option(
        '--log-level <level>',
        `Set log level for CLI and internal servers (${LOG_LEVELS.join(', ')}) (env: GENKIT_LOG_LEVEL)`
      ).argParser(parseCliLogLevel)
    )
    .hook('preAction', async (_command, actionCommand) => {
      // For now only record known command names, to avoid tools plugins causing
      // arbitrary text to get recorded. Once we launch tools plugins, we'll have
      // to give this more thought.
      const commandPath = getCommandPath(actionCommand);
      const topLevelCommand = commandPath[0];
      const commandName =
        topLevelCommand && knownCommandNames.has(topLevelCommand)
          ? commandPath.join(' ')
          : 'unknown';

      const opts = program.opts<RootCliOptions>();
      if (
        isStderrTTY() &&
        !opts.nonInteractive &&
        opts.updateNotification !== false &&
        topLevelCommand !== 'mcp'
      ) {
        try {
          await showUpdateNotification();
        } catch (e) {
          logger.debug('Failed to show update notification', e);
          // Silently ignore errors - update notifications shouldn't break the CLI
        }
      }

      const { isCompiledBinary } = detectCLIRuntime();
      const projectRoot = await findProjectRoot();
      const projectRuntime = await detectRuntime(projectRoot);

      if (
        isInteractive() &&
        topLevelCommand !== 'config' &&
        topLevelCommand !== 'mcp'
      ) {
        await notifyAnalyticsIfFirstRun(projectRuntime);
      }

      if (
        isStderrTTY() &&
        !opts.nonInteractive &&
        topLevelCommand !== 'mcp' &&
        topLevelCommand !== 'config'
      ) {
        try {
          await warnIfLegacyGenkitContext(projectRoot);
        } catch (e) {
          logger.debug('Failed to check for legacy GENKIT.md context', e);
        }
      }
      await record(
        new RunCommandEvent(
          commandName,
          isCompiledBinary ? 'binary' : 'node',
          projectRuntime
        )
      );
    });

  program.parseOptions(process.argv.slice(2));
  logger.level =
    program.opts<RootCliOptions>().logLevel ?? resolveInitialLogLevel();

  program.commandsGroup('Core Commands');
  for (const command of coreCommands) {
    program.addCommand(command);
  }

  program.commandsGroup('Additional Commands');
  for (const command of additionalCommands) {
    program.addCommand(command);
  }

  for (const command of hiddenCommands) {
    program.addCommand(command, { hidden: true });
  }

  program.commandsGroup('Plugin Commands');
  for (const command of await getPluginCommands()) {
    program.addCommand(command);
  }

  for (const cmd of ToolPluginSubCommandsSchema.keyof().options) {
    const command = await getPluginSubCommand(cmd);
    if (command) {
      program.addCommand(command);
    }
  }

  applyHelpConfig(program, {
    renamedCommands: RENAMED_COMMANDS,
    removedCommands: REMOVED_COMMANDS,
  });
  program.addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit start -- npm run dev',
      `$ genkit flow run myFlow '{"topic": "pizza"}' -- npm run dev`,
      '$ genkit trace list --limit 10',
      '$ genkit docs search "streaming flows"',
    ])
  );
  program.addHelpText(
    'after',
    formatHelpSection('JSON OUTPUT', [
      'Data commands support `--json` (full JSON on stdout) and `--fields <a,b>`',
      'to project specific fields. Run `genkit <cmd> --help` to see JSON FIELDS.',
    ])
  );
  program.addHelpText(
    'after',
    formatHelpSection('LEARN MORE', [
      'Use `genkit <command> --help` for more information about a command.',
      'Read the docs at https://genkit.dev/docs/devtools/',
    ])
  );

  await program.parseAsync();
}
