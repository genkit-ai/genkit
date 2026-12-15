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

import { createColors } from 'colorette';
import { Help, Option, type Command } from 'commander';
import { stripVTControlCharacters } from 'node:util';

const { bold } = createColors({ useColor: true });

/**
 * Custom Commander help renderer that enforces consistent section ordering,
 * bold uppercase section headings (when color is enabled), alphabetical
 * subcommand sorting within groups, clean subcommand names, and inherited
 * global flags on subcommands.
 */
export class GenkitHelp extends Help {
  override sortSubcommands = true;
  override showGlobalOptions = true;

  override styleTitle(str: string): string {
    return bold(str.replace(/:$/, '').toUpperCase());
  }

  override commandUsage(cmd: Command): string {
    return super
      .commandUsage(cmd)
      .replace(/\[options\] \[command\]$/, '<subcommand> [flags]')
      .replace(/\[options\]/g, '[flags]');
  }

  override optionDescription(option: Option): string {
    if (
      option.isBoolean() &&
      option.defaultValue === false &&
      !option.defaultValueDescription
    ) {
      const withoutDefault = Object.create(option, {
        defaultValue: { value: undefined },
      }) as Option;
      return super.optionDescription(withoutDefault);
    }
    return super.optionDescription(option);
  }
  override subcommandTerm(cmd: Command): string {
    return cmd.name();
  }

  override visibleCommands(cmd: Command): Command[] {
    return super
      .visibleCommands(cmd)
      .filter((sub) => cmd.commands.includes(sub));
  }

  override visibleGlobalOptions(cmd: Command): Option[] {
    return super
      .visibleGlobalOptions(cmd)
      .filter((option) => option.long !== '--version');
  }

  override formatHelp(cmd: Command, helper: Help): string {
    const termWidth = helper.padWidth(cmd, helper);
    const helpWidth = helper.helpWidth ?? 80;

    const callFormatItem = (term: string, description: string): string =>
      helper.formatItem(term, termWidth, description, helper);

    const output: string[] = [];

    // Description
    const commandDescription = helper.commandDescription(cmd);
    if (commandDescription.length > 0) {
      output.push(
        helper.boxWrap(
          helper.styleCommandDescription(commandDescription),
          helpWidth
        ),
        ''
      );
    }

    // Usage
    output.push(
      helper.styleTitle('USAGE'),
      `  ${helper.styleUsage(helper.commandUsage(cmd))}`,
      ''
    );

    // Commands
    const commandGroups = this.groupItems(
      [...cmd.commands],
      helper.visibleCommands(cmd),
      (sub) => sub.helpGroup() || 'COMMANDS'
    );
    commandGroups.forEach((commands, group) => {
      const commandList = commands.map((sub) =>
        callFormatItem(
          helper.styleSubcommandTerm(helper.subcommandTerm(sub)),
          helper.styleSubcommandDescription(helper.subcommandDescription(sub))
        )
      );
      output.push(...this.formatItemList(group, commandList, helper));
    });

    // Arguments
    const argumentList = helper
      .visibleArguments(cmd)
      .map((argument) =>
        callFormatItem(
          helper.styleArgumentTerm(helper.argumentTerm(argument)),
          helper.styleArgumentDescription(helper.argumentDescription(argument))
        )
      );
    output.push(...this.formatItemList('ARGUMENTS', argumentList, helper));

    // Flags
    const optionGroups = this.groupItems(
      [...cmd.options],
      helper.visibleOptions(cmd),
      (option) => option.helpGroupHeading ?? 'FLAGS'
    );
    optionGroups.forEach((options, group) => {
      const optionList = options.map((option) =>
        callFormatItem(
          helper.styleOptionTerm(helper.optionTerm(option)),
          helper.styleOptionDescription(helper.optionDescription(option))
        )
      );
      output.push(...this.formatItemList(group, optionList, helper));
    });

    // Global Flags
    if (helper.showGlobalOptions) {
      const globalOptionList = helper
        .visibleGlobalOptions(cmd)
        .map((option) =>
          callFormatItem(
            helper.styleOptionTerm(helper.optionTerm(option)),
            helper.styleOptionDescription(helper.optionDescription(option))
          )
        );
      output.push(
        ...this.formatItemList('GLOBAL FLAGS', globalOptionList, helper)
      );
    }

    return output.join('\n');
  }
}

/**
 * Formats an additional help section matching the bold uppercase heading and
 * 2-space body indentation of {@link GenkitHelp}. Commander automatically
 * strips ANSI color codes when the target stream has color disabled.
 */
export function formatHelpSection(heading: string, lines: string[]): string {
  const title = bold(heading.replace(/:$/, '').toUpperCase());
  const body = lines.map((line) => `  ${line}`).join('\n');
  return `\n${title}\n${body}`;
}

/**
 * Computes restricted Damerau-Levenshtein (Optimal String Alignment) distance
 * so single-character typos and adjacent transpositions (e.g. `veiw` -> `view`)
 * count as a single edit.
 */
function editDistance(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () =>
    Array<number>(n + 1).fill(0)
  );
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(
        dp[i - 1][j] + 1,
        dp[i][j - 1] + 1,
        dp[i - 1][j - 1] + cost
      );
      // Adjacent character transposition (e.g. "veiw" -> "view").
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        dp[i][j] = Math.min(dp[i][j], dp[i - 2][j - 2] + 1);
      }
    }
  }
  return dp[m][n];
}

/**
 * Returns the closest matching command names for an unknown input.
 *
 * Needed because registering a custom `command:*` listener bypasses Commander's
 * internal `suggestSimilar` helper. Accepts 2+ character prefix matches or
 * edits within 40% of the longer string's length (capped at 3), returning only
 * the lowest-distance ties.
 */
function suggestCommands(word: string, candidates: string[]): string[] {
  if (!word || candidates.length === 0) return [];
  const lower = word.toLowerCase();
  let bestDist = Infinity;
  let matches: string[] = [];

  for (const candidate of candidates) {
    const candidateLower = candidate.toLowerCase();
    const isPrefix = lower.length >= 2 && candidateLower.startsWith(lower);
    const dist =
      candidateLower === lower
        ? 0
        : isPrefix
          ? 1
          : editDistance(lower, candidateLower);
    const maxLen = Math.max(lower.length, candidateLower.length);
    const threshold = Math.min(3, Math.max(1, Math.floor(maxLen * 0.4)));
    if (!isPrefix && dist > threshold) continue;

    if (dist < bestDist) {
      bestDist = dist;
      matches = [candidate];
    } else if (dist === bestDist) {
      matches.push(candidate);
    }
  }
  return matches.sort();
}

function getFullCommandName(cmd: Command): string {
  const names: string[] = [];
  let current: Command | null = cmd;
  while (current) {
    names.unshift(current.name());
    current = current.parent;
  }
  return names.join(' ');
}

/**
 * Formats a scoped unknown-command error message listing typo suggestions (when
 * applicable), the command's USAGE, and available subcommands (matching the
 * styling and color config of {@link GenkitHelp}).
 */
export function formatUnknownCommand(
  cmd: Command,
  unknownArg: string,
  renamedCommands?: Record<string, string>,
  removedCommands?: Record<string, string>
): string {
  const helper = cmd.createHelp();
  const outputConfig = cmd.configureOutput();
  helper.prepareContext({
    error: true,
    outputHasColors: outputConfig.getErrHasColors?.(),
    helpWidth: outputConfig.getErrHelpWidth?.(),
  });

  const cmdPath = getFullCommandName(cmd);
  const availableNames = helper
    .visibleCommands(cmd)
    .map((sub) => helper.subcommandTerm(sub));

  const lines = [`unknown command '${unknownArg}' for '${cmdPath}'`];
  const renamedTarget =
    renamedCommands && Object.hasOwn(renamedCommands, unknownArg)
      ? renamedCommands[unknownArg]
      : undefined;
  const removedHint =
    removedCommands && Object.hasOwn(removedCommands, unknownArg)
      ? removedCommands[unknownArg]
      : undefined;
  if (renamedTarget) {
    lines.push(
      '',
      `'${unknownArg}' has been renamed. Use '${renamedTarget}' instead.`
    );
  } else if (removedHint) {
    lines.push('', `'${unknownArg}' has been removed. ${removedHint}`);
  } else {
    const suggestions = suggestCommands(unknownArg, availableNames);
    if (suggestions.length > 0) {
      lines.push(
        '',
        'Did you mean this?',
        ...suggestions.map((name) => `  ${name}`)
      );
    }
  }
  lines.push('', helper.styleTitle('USAGE'), `  ${helper.commandUsage(cmd)}`);
  if (availableNames.length > 0) {
    lines.push(
      '',
      helper.styleTitle('AVAILABLE COMMANDS'),
      ...availableNames.map((name) => `  ${name}`)
    );
  }
  const result = `${lines.join('\n')}\n`;
  if (outputConfig.getErrHasColors?.()) {
    return result;
  }
  return outputConfig.stripColor
    ? outputConfig.stripColor(result)
    : stripVTControlCharacters(result);
}

const configuredUnknownCommandHandlers = new WeakSet<Command>();

export interface HelpConfigOptions {
  /** Map of retired command names to their replacement usage hints (applied to `cmd` only). */
  renamedCommands?: Record<string, string>;
  /** Map of removed command names to migration guidance messages (applied to `cmd` only). */
  removedCommands?: Record<string, string>;
}

/**
 * Recursively attaches {@link GenkitHelp} and scoped unknown-command handling
 * to a command and all of its registered subcommands (including nested
 * subcommands and plugin commands).
 */
export function applyHelpConfig(
  cmd: Command,
  options?: HelpConfigOptions
): void {
  cmd.addHelpOption(
    new Option('-h, --help', 'Show help for command').helpGroup('FLAGS')
  );
  cmd.createHelp = () => Object.assign(new GenkitHelp(), cmd.configureHelp());
  if (cmd.commands.length > 0 && !configuredUnknownCommandHandlers.has(cmd)) {
    configuredUnknownCommandHandlers.add(cmd);
    const renamedCommands = options?.renamedCommands;
    const removedCommands = options?.removedCommands;
    cmd.on('command:*', (operands: string[]) => {
      const outputConfig = cmd.configureOutput();
      const writeErr =
        outputConfig.writeErr ??
        ((str: string) => {
          process.stderr.write(str);
        });
      writeErr(
        formatUnknownCommand(cmd, operands[0], renamedCommands, removedCommands)
      );
      process.exit(1);
    });
  }
  for (const sub of cmd.commands) {
    applyHelpConfig(sub);
  }
}

/** Shared help section explaining `-- <command...>` for runtime-backed commands. */
export const RUNTIME_HELP_SECTION = formatHelpSection('RUNTIME', [
  'Attaches to a running `genkit start` session by default. Pass `-- <command...>`',
  'to launch your app runtime for a single invocation instead (e.g.',
  '`-- npx tsx src/index.ts`, `-- go run .`, or `-- uv run main.py`).',
]);
