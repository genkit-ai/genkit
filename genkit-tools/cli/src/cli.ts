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
import { config } from './commands/config.js';
import { devTestModel } from './commands/dev-test-model.js';
import { docsList, docsRead, docsSearch } from './commands/docs.js';
import { flowBatchRun } from './commands/flow-batch-run.js';
import { flowRun } from './commands/flow-run.js';
import { logList } from './commands/log-list.js';
import { mcp } from './commands/mcp.js';
import { getPluginCommands, getPluginSubCommand } from './commands/plugins.js';
import { startFlutter } from './commands/start-flutter.js';
import { start } from './commands/start.js';
import { traceGet } from './commands/trace-get.js';
import { traceList } from './commands/trace-list.js';
import { applyHelpConfig, formatHelpSection } from './utils/help.js';
import { warnIfLegacyGenkitContext } from './utils/legacy-context-warning.js';
import { parseCliLogLevel } from './utils/option-parsers.js';
import { isInteractive, isStderrTTY } from './utils/output.js';
import { detectCLIRuntime } from './utils/runtime-detector.js';
import { showUpdateNotification } from './utils/updates.js';
import { version } from './utils/version.js';

/**
 * All commands need to be directly registered in this list.
 *
 * To add a new command to the CLI, create a file under src/commands that
 * exports a Command constant, then add it to the list below
 */
const commands: Command[] = [
  flowRun,
  flowBatchRun,
  config,
  start,
  startFlutter,
  devTestModel,
  mcp,
  docsList,
  docsRead,
  docsSearch,
  logList,
  traceGet,
  traceList,
];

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
      // to give this more thought
      const commandNames = commands.map((c) => c.name());
      let commandName: string;
      if (commandNames.includes(actionCommand.name())) {
        commandName = actionCommand.name();
      } else if (
        actionCommand.parent &&
        commandNames.includes(actionCommand.parent.name())
      ) {
        commandName = actionCommand.parent.name();
      } else {
        commandName = 'unknown';
      }

      const opts = program.opts<{
        nonInteractive?: boolean;
        updateNotification?: boolean;
      }>();
      if (
        isStderrTTY() &&
        !opts.nonInteractive &&
        opts.updateNotification !== false &&
        commandName !== 'mcp'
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
        commandName !== 'config' &&
        commandName !== 'mcp'
      ) {
        await notifyAnalyticsIfFirstRun(projectRuntime);
      }

      if (
        isStderrTTY() &&
        !process.argv.includes('--non-interactive') &&
        commandName !== 'mcp' &&
        commandName !== 'config'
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
    program.opts<{ logLevel?: LogLevel }>().logLevel ??
    resolveInitialLogLevel();

  for (const command of commands) {
    program.addCommand(command);
  }
  for (const command of await getPluginCommands()) program.addCommand(command);

  for (const cmd of ToolPluginSubCommandsSchema.keyof().options) {
    const command = await getPluginSubCommand(cmd);
    if (command) {
      program.addCommand(command);
    }
  }

  applyHelpConfig(program);
  program.addHelpText(
    'after',
    formatHelpSection('LEARN MORE', [
      'Use `genkit <command> --help` for more information about a command.',
      'Read the docs at https://genkit.dev/docs/devtools/',
    ])
  );
  // Handle unknown commands.
  program.on('command:*', (operands) => {
    logger.error(`unknown command '${operands[0]}'`);
    // outputHelp() writes to stderr with stderr color/width detection and
    // includes addHelpText sections without exiting (help() would exit 0).
    program.outputHelp({ error: true });
    process.exit(1);
  });

  await program.parseAsync();
}
