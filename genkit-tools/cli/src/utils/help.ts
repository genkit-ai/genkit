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
import { Help, Option, type AddHelpTextContext, type Command } from 'commander';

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

  private outputHasColors = false;

  override prepareContext(contextOptions: {
    error?: boolean;
    helpWidth?: number;
    outputHasColors?: boolean;
  }): void {
    super.prepareContext(contextOptions);
    this.outputHasColors = Boolean(contextOptions.outputHasColors);
  }

  override styleTitle(str: string): string {
    const heading = str.replace(/:$/, '').toUpperCase();
    return this.outputHasColors ? bold(heading) : heading;
  }

  override commandUsage(cmd: Command): string {
    return super.commandUsage(cmd).replace(/\[options\]/g, '[flags]');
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
 * Returns an `addHelpText` callback that formats an additional help section
 * matching the bold uppercase heading and 2-space body indentation of
 * {@link GenkitHelp}, gating ANSI styling on the command's color support.
 */
export function formatHelpSection(
  heading: string,
  lines: string[]
): (context: AddHelpTextContext) => string {
  const normalizedHeading = heading.replace(/:$/, '').toUpperCase();
  const body = lines.map((line) => `  ${line}`).join('\n');
  return ({ command, error }) => {
    const outputConfig = command.configureOutput();
    const hasColors = Boolean(
      error
        ? outputConfig.getErrHasColors?.()
        : outputConfig.getOutHasColors?.()
    );
    const title = hasColors ? bold(normalizedHeading) : normalizedHeading;
    return `\n${title}\n${body}`;
  };
}

/**
 * Recursively attaches {@link GenkitHelp} to a command and all of its
 * registered subcommands (including nested subcommands and plugin commands).
 */
export function applyHelpConfig(cmd: Command): void {
  cmd.addHelpOption(
    new Option('-h, --help', 'Show help for command').helpGroup('FLAGS')
  );
  cmd.createHelp = () => Object.assign(new GenkitHelp(), cmd.configureHelp());
  for (const sub of cmd.commands) {
    applyHelpConfig(sub);
  }
}
