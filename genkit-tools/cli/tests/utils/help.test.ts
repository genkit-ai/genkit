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

import { Command, Option } from 'commander';
import { stripVTControlCharacters } from 'node:util';
import { describe, expect, it, vi } from 'vitest';
import {
  GenkitHelp,
  applyHelpConfig,
  formatHelpSection,
  formatUnknownCommand,
} from '../../src/utils/help.js';

function createConfiguredProgram(options?: { hasColors?: boolean }): Command {
  const hasColors = options?.hasColors ?? false;
  return new Command('genkit')
    .description('Build, test, and inspect Genkit AI applications.')
    .usage('<command> [flags]')
    .option('--non-interactive', 'Run in non-interactive mode')
    .option('--log-level <level>', 'Set log level')
    .configureOutput({
      getOutHasColors: () => hasColors,
      getErrHasColors: () => hasColors,
      getOutHelpWidth: () => 100,
      getErrHelpWidth: () => 100,
    });
}

function extractHeadings(output: string): string[] {
  return output.split('\n').filter((line) => /^[A-Z][A-Z ]+$/.test(line));
}

describe('GenkitHelp', () => {
  it('renders sections in Description, USAGE, COMMANDS, ARGUMENTS, FLAGS, GLOBAL FLAGS order', () => {
    const root = createConfiguredProgram();
    const sub = root
      .command('trace')
      .description('Inspect recorded traces.')
      .argument('<id>', 'Trace identifier')
      .option('-f, --format <fmt>', 'Output format');
    sub.command('list').description('List traces');
    applyHelpConfig(root);

    const output = sub.helpInformation();

    expect(output.split('\n')[0]).toBe('Inspect recorded traces.');
    expect(extractHeadings(output)).toEqual([
      'USAGE',
      'COMMANDS',
      'ARGUMENTS',
      'FLAGS',
      'GLOBAL FLAGS',
    ]);
  });

  it('sorts subcommands alphabetically within each command group while preserving group order', () => {
    const root = createConfiguredProgram();
    root
      .command('trace')
      .description('Inspect traces')
      .helpGroup('CORE COMMANDS');
    root
      .command('action')
      .description('Run actions')
      .helpGroup('CORE COMMANDS');
    root.command('flow').description('Run flows').helpGroup('CORE COMMANDS');
    root.command('mcp').description('Run MCP').helpGroup('ADDITIONAL COMMANDS');
    root
      .command('config')
      .description('Configure CLI')
      .helpGroup('ADDITIONAL COMMANDS');
    root
      .command('docs')
      .description('Read docs')
      .helpGroup('ADDITIONAL COMMANDS');
    applyHelpConfig(root);

    const output = root.helpInformation();
    const commandsBlock = output.slice(
      output.indexOf('CORE COMMANDS\n'),
      output.indexOf('\nFLAGS\n')
    );
    const orderedEntries = commandsBlock
      .split('\n')
      .filter((line) => line.length > 0)
      .map((line) =>
        line.startsWith('  ') ? line.trim().split(/\s+/)[0] : line
      );

    expect(orderedEntries).toEqual([
      'CORE COMMANDS',
      'action',
      'flow',
      'trace',
      'ADDITIONAL COMMANDS',
      'config',
      'docs',
      'mcp',
    ]);
  });

  it('strips [options], <args...>, and |<alias> from subcommand table terms', () => {
    const root = createConfiguredProgram();
    root
      .command('flow:batch-run')
      .alias('flow:batchRun')
      .description('Batch run a flow')
      .argument('<flowName>', 'Flow name')
      .option('--output <file>', 'Output file');
    applyHelpConfig(root);

    const commandsLine = root
      .helpInformation()
      .split('\n')
      .find((line) => line.includes('flow:batch-run'));

    expect(commandsLine).toMatch(/^ {2}flow:batch-run {2,}Batch run a flow$/);
  });

  it('omits GLOBAL FLAGS on the root command while keeping --version in FLAGS', () => {
    const root = createConfiguredProgram().version('1.2.3');
    applyHelpConfig(root);

    const rootHelp = root.helpInformation();

    expect(extractHeadings(rootHelp)).toEqual(['USAGE', 'FLAGS']);
    expect(rootHelp).toContain('-V, --version');
  });

  it('shows GLOBAL FLAGS on subcommands while excluding --version', () => {
    const root = createConfiguredProgram().version('1.2.3');
    const child = root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const globalSection = child
      .helpInformation()
      .split('GLOBAL FLAGS\n')[1]
      .trim();

    expect(globalSection).toContain('--non-interactive');
    expect(globalSection).toContain('--log-level <level>');
    expect(globalSection).not.toContain('--version');
  });

  it('recursively attaches GenkitHelp to nested subcommands and preserves configureHelp overrides', () => {
    const root = createConfiguredProgram();
    const nested = root
      .command('trace')
      .command('list')
      .description('List traces')
      .configureHelp({ helpWidth: 120 });

    applyHelpConfig(root);

    const nestedHelper = nested.createHelp();
    expect(nestedHelper).toBeInstanceOf(GenkitHelp);
    expect(nestedHelper.helpWidth).toBe(120);
    expect(extractHeadings(nested.helpInformation())).toEqual([
      'USAGE',
      'FLAGS',
      'GLOBAL FLAGS',
    ]);
  });

  it('renders plain uppercase headings with no ANSI codes when color is disabled', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const output = root.helpInformation();

    expect(stripVTControlCharacters(output)).toBe(output);
    expect(extractHeadings(output)).toEqual(['USAGE', 'COMMANDS', 'FLAGS']);
  });

  it('renders bold uppercase headings when outputHasColors is true', () => {
    const root = createConfiguredProgram({ hasColors: true });
    root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const boldHeadings = root
      .helpInformation()
      .split('\n')
      .filter((line) => line.startsWith('\x1b[1m'));

    expect(boldHeadings).toEqual([
      '\x1b[1mUSAGE\x1b[22m',
      '\x1b[1mCOMMANDS\x1b[22m',
      '\x1b[1mFLAGS\x1b[22m',
    ]);
  });

  it('strips trailing colons and uppercases custom option group headings', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.addOption(
      new Option('--experimental-auth', 'Enable auth').helpGroup(
        'Experimental Flags:'
      )
    );
    applyHelpConfig(root);

    expect(extractHeadings(root.helpInformation())).toContain(
      'EXPERIMENTAL FLAGS'
    );
  });

  it('replaces [options] with [flags] in subcommand USAGE lines', () => {
    const root = createConfiguredProgram();
    const trace = root.command('trace').description('Inspect traces');
    const view = trace
      .command('view')
      .description('View a trace')
      .argument('<traceId>', 'Trace ID')
      .option('--json', 'Output JSON');
    applyHelpConfig(root);

    expect(view.helpInformation()).toContain(
      'USAGE\n  genkit trace view [flags] <traceId>'
    );
    expect(trace.helpInformation()).toContain(
      'USAGE\n  genkit trace <subcommand> [flags]'
    );
  });

  function formatOptionDescription(option: Option): string {
    const root = createConfiguredProgram();
    const sub = root.command('list').addOption(option);
    applyHelpConfig(root);
    return sub.createHelp().optionDescription(option);
  }

  it('suppresses (default: false) on boolean flags', () => {
    const option = new Option('--json', 'Output as JSON').default(false);
    expect(formatOptionDescription(option)).toBe('Output as JSON');
  });

  it('keeps (default: true) on boolean flags', () => {
    const option = new Option('--enabled', 'Enabled by default').default(true);
    expect(formatOptionDescription(option)).toBe(
      'Enabled by default (default: true)'
    );
  });

  it('keeps string defaults', () => {
    const option = new Option('--limit <n>', 'Max items').default('15');
    expect(formatOptionDescription(option)).toBe('Max items (default: "15")');
  });

  it('preserves env metadata when (default: false) is suppressed', () => {
    const option = new Option('--verbose', 'Verbose output')
      .default(false)
      .env('VERBOSE');
    expect(formatOptionDescription(option)).toBe(
      'Verbose output (env: VERBOSE)'
    );
  });

  it('keeps explicit custom default descriptions on false defaults', () => {
    const option = new Option('--custom', 'Custom default desc').default(
      false,
      'off'
    );
    expect(formatOptionDescription(option)).toBe(
      'Custom default desc (default: off)'
    );
  });

  it('renders capitalized Show help for command in FLAGS even after optionsGroup', () => {
    const root = createConfiguredProgram();
    const sub = root
      .command('start')
      .option('--port <port>', 'Port')
      .optionsGroup('Experimental Flags')
      .option('--experimental-auth', 'Enable auth');
    applyHelpConfig(root);

    const output = sub.helpInformation();
    const flagsSection = output.slice(
      output.indexOf('FLAGS\n'),
      output.indexOf('\nEXPERIMENTAL FLAGS\n')
    );

    expect(flagsSection).toMatch(/-h, --help\s+Show help for command/);
  });

  it('hides the implicit help subcommand from command tables', () => {
    const root = createConfiguredProgram();
    const trace = root.command('trace').description('Inspect traces');
    trace.command('list').description('List traces');
    applyHelpConfig(root);

    const rootHelp = root.helpInformation();
    const traceHelp = trace.helpInformation();

    expect(rootHelp).not.toMatch(/^ {2}help\b/m);
    expect(traceHelp).not.toMatch(/^ {2}help\b/m);
  });
});

describe('formatHelpSection', () => {
  it('formats a bold uppercase heading with trailing colon stripped and 2-space indented lines', () => {
    const section = formatHelpSection('Learn More:', [
      'Use `genkit <command> --help` for more information.',
      'Read the docs at https://genkit.dev/docs/devtools/',
    ]);

    expect(section).toBe(
      '\n\x1b[1mLEARN MORE\x1b[22m\n' +
        '  Use `genkit <command> --help` for more information.\n' +
        '  Read the docs at https://genkit.dev/docs/devtools/'
    );
  });
});

describe('formatUnknownCommand', () => {
  it('formats scoped USAGE and AVAILABLE COMMANDS for a subcommand without flags or examples', () => {
    const root = createConfiguredProgram({ hasColors: false });
    const trace = root
      .command('trace')
      .description('Inspect traces')
      .usage('<subcommand> [flags]');
    trace.command('view').description('View a trace');
    trace.command('list').description('List traces');
    trace.addCommand(new Command('secret').description('Hidden'), {
      hidden: true,
    });
    applyHelpConfig(root);

    const output = formatUnknownCommand(trace, 'bogus');

    expect(output).toBe(
      "unknown command 'bogus' for 'genkit trace'\n" +
        '\n' +
        'USAGE\n' +
        '  genkit trace <subcommand> [flags]\n' +
        '\n' +
        'AVAILABLE COMMANDS\n' +
        '  list\n' +
        '  view\n'
    );
  });

  it('bolds headings when stderr color is enabled', () => {
    const root = createConfiguredProgram({ hasColors: true });
    root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const boldHeadings = formatUnknownCommand(root, 'bogus')
      .split('\n')
      .filter((line) => line.startsWith('\x1b[1m'));

    expect(boldHeadings).toEqual([
      '\x1b[1mUSAGE\x1b[22m',
      '\x1b[1mAVAILABLE COMMANDS\x1b[22m',
    ]);
  });

  it.each([
    { name: 'prefix typo', input: 'lis', expected: 'list' },
    { name: 'transposition typo', input: 'veiw', expected: 'view' },
  ])('suggests closest visible command on $name', ({ input, expected }) => {
    const root = createConfiguredProgram({ hasColors: false });
    const trace = root.command('trace').description('Inspect traces');
    trace.command('list').description('List traces');
    trace.command('view').description('View a trace');
    applyHelpConfig(root);

    const output = formatUnknownCommand(trace, input);

    expect(output).toContain(`Did you mean this?\n  ${expected}`);
  });

  it('renders multiple tied suggestions in alphabetical order', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.command('docs:read').description('Read a doc');
    root.command('docs:list').description('List docs');
    root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    expect(formatUnknownCommand(root, 'doc')).toContain(
      'Did you mean this?\n  docs:list\n  docs:read\n'
    );
  });

  it('prefers an exact case-insensitive match over longer prefix matches', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.command('start').description('Start dev mode');
    root.command('start:flutter').description('Start Flutter dev mode');
    applyHelpConfig(root);

    const output = formatUnknownCommand(root, 'START');

    expect(output).toContain('Did you mean this?\n  start\n\nUSAGE');
  });

  it('omits suggestions when no visible command is close', () => {
    const root = createConfiguredProgram({ hasColors: false });
    const trace = root.command('trace').description('Inspect traces');
    trace.command('list').description('List traces');
    applyHelpConfig(root);

    expect(formatUnknownCommand(trace, 'zzzzz')).not.toContain(
      'Did you mean this?'
    );
  });

  it('prints a migration hint when an unknown command is in renamedCommands', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.command('flow').description('Run flows');
    applyHelpConfig(root);

    const output = formatUnknownCommand(root, 'flow:run', {
      'flow:run': 'genkit flow run',
    });

    expect(output).toContain(
      "'flow:run' has been renamed. Use 'genkit flow run' instead."
    );
    expect(output).not.toContain('Did you mean this?');
  });

  it('prints a removal hint when an unknown command is in removedCommands', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.command('flow').description('Run flows');
    applyHelpConfig(root);

    const output = formatUnknownCommand(
      root,
      'flow:batchRun',
      {},
      {
        'flow:batchRun':
          'Run `genkit flow run <flowName> [data]` in a loop instead.',
      }
    );

    expect(output).toContain(
      "'flow:batchRun' has been removed. Run `genkit flow run <flowName> [data]` in a loop instead."
    );
    expect(output).not.toContain('Did you mean this?');
  });
});

describe('applyHelpConfig', () => {
  it('deduplicates command:* listeners and routes unknown-command output through configureOutput.writeErr', () => {
    const writeErr = vi.fn();
    const exitSpy = vi
      .spyOn(process, 'exit')
      .mockImplementation(() => undefined as never);
    try {
      const root = createConfiguredProgram({ hasColors: false });
      root.configureOutput({ writeErr });
      root.command('start').description('Start dev mode');

      applyHelpConfig(root);
      applyHelpConfig(root);
      root.parse(['node', 'genkit', 'bogus']);

      expect(writeErr).toHaveBeenCalledExactlyOnceWith(
        formatUnknownCommand(root, 'bogus')
      );
      expect(exitSpy).toHaveBeenCalledExactlyOnceWith(1);
    } finally {
      exitSpy.mockRestore();
    }
  });
});
