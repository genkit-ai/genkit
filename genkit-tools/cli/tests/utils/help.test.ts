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
import { describe, expect, it } from 'vitest';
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
    root.helpCommand(false);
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

  it('keeps command aliases functional after stripping them from help tables', async () => {
    const root = createConfiguredProgram();
    let invokedWith: string | undefined;
    root
      .command('flow:batch-run')
      .alias('flow:batchRun')
      .argument('<flowName>', 'Flow name')
      .action((flowName: string) => {
        invokedWith = flowName;
      });
    applyHelpConfig(root);

    await root.parseAsync(['flow:batchRun', 'myFlow'], { from: 'user' });

    expect(invokedWith).toBe('myFlow');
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
  });

  it('suppresses (default: false) on boolean flags while keeping other defaults and env metadata', () => {
    const root = createConfiguredProgram();
    const sub = root
      .command('list')
      .option('--json', 'Output as JSON', false)
      .option('--enabled', 'Enabled by default', true)
      .option('--limit <n>', 'Max items', '15')
      .addOption(
        new Option('--verbose', 'Verbose output').default(false).env('VERBOSE')
      )
      .addOption(
        new Option('--custom', 'Custom default desc').default(false, 'off')
      );
    applyHelpConfig(root);

    const output = sub.helpInformation();

    expect(output).toMatch(/--json\s+Output as JSON\n/);
    expect(output).toContain('Enabled by default (default: true)');
    expect(output).toContain('Max items (default: "15")');
    expect(output).toContain('Verbose output (env: VERBOSE)');
    expect(output).not.toContain('(default: false)');
    expect(output).toContain('Custom default desc (default: off)');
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

    expect(flagsSection).toContain('-h, --help');
    expect(flagsSection).toContain('Show help for command');
  });
});

describe('formatHelpSection', () => {
  it('formats heading and 2-space indented lines when color is disabled', () => {
    const root = createConfiguredProgram({ hasColors: false });
    const render = formatHelpSection('Learn More:', [
      'Use `genkit <command> --help` for more information.',
      'Read the docs at https://genkit.dev/docs/devtools/',
    ]);

    expect(render({ command: root, error: false })).toBe(
      '\nLEARN MORE\n' +
        '  Use `genkit <command> --help` for more information.\n' +
        '  Read the docs at https://genkit.dev/docs/devtools/'
    );
  });

  it.each([
    {
      name: 'stdout with color enabled',
      outHasColors: true,
      errHasColors: false,
      error: false,
      expected: '\n\x1b[1mLEARN MORE\x1b[22m\n  Read the docs.',
    },
    {
      name: 'stderr with color disabled',
      outHasColors: true,
      errHasColors: false,
      error: true,
      expected: '\nLEARN MORE\n  Read the docs.',
    },
    {
      name: 'stdout with color disabled',
      outHasColors: false,
      errHasColors: true,
      error: false,
      expected: '\nLEARN MORE\n  Read the docs.',
    },
    {
      name: 'stderr with color enabled',
      outHasColors: false,
      errHasColors: true,
      error: true,
      expected: '\n\x1b[1mLEARN MORE\x1b[22m\n  Read the docs.',
    },
  ])(
    'gates bold heading on output color config for $name',
    ({ outHasColors, errHasColors, error, expected }) => {
      const root = createConfiguredProgram().configureOutput({
        getOutHasColors: () => outHasColors,
        getErrHasColors: () => errHasColors,
      });
      const render = formatHelpSection('Learn More:', ['Read the docs.']);

      expect(render({ command: root, error })).toBe(expected);
    }
  );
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

    expect(output).toContain("unknown command 'bogus' for 'genkit trace'");
    expect(output).toContain('USAGE\n  genkit trace <subcommand> [flags]');
    expect(output).toContain('AVAILABLE COMMANDS\n  help\n  list\n  view');
    expect(output).not.toContain('secret');
    expect(output).not.toContain('FLAGS');
  });

  it('bolds headings when stderr color is enabled', () => {
    const root = createConfiguredProgram({ hasColors: true });
    root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const output = formatUnknownCommand(root, 'bogus');

    expect(output).toContain('\x1b[1mUSAGE\x1b[22m');
    expect(output).toContain('\x1b[1mAVAILABLE COMMANDS\x1b[22m');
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

  it('omits suggestions when no visible command is close', () => {
    const root = createConfiguredProgram({ hasColors: false });
    const trace = root.command('trace').description('Inspect traces');
    trace.command('list').description('List traces');
    applyHelpConfig(root);

    expect(formatUnknownCommand(trace, 'zzzzz')).not.toContain(
      'Did you mean this?'
    );
  });
});
