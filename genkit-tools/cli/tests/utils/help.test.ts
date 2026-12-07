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
} from '../../src/utils/help.js';

function createConfiguredProgram(options?: { hasColors?: boolean }): Command {
  const hasColors = options?.hasColors ?? false;
  const root = new Command('genkit')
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
  return root;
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

    const descIdx = output.indexOf('Inspect recorded traces.');
    const usageIdx = output.indexOf('USAGE\n');
    const commandsIdx = output.indexOf('COMMANDS\n');
    const argsIdx = output.indexOf('ARGUMENTS\n');
    const flagsIdx = output.indexOf('FLAGS\n');
    const globalFlagsIdx = output.indexOf('GLOBAL FLAGS\n');

    expect(descIdx).toBe(0);
    expect(usageIdx).toBeGreaterThan(descIdx);
    expect(commandsIdx).toBeGreaterThan(usageIdx);
    expect(argsIdx).toBeGreaterThan(commandsIdx);
    expect(flagsIdx).toBeGreaterThan(argsIdx);
    expect(globalFlagsIdx).toBeGreaterThan(flagsIdx);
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

    const coreIdx = output.indexOf('CORE COMMANDS\n');
    const additionalIdx = output.indexOf('ADDITIONAL COMMANDS\n');
    expect(coreIdx).toBeGreaterThan(-1);
    expect(additionalIdx).toBeGreaterThan(coreIdx);

    const coreSection = output.slice(coreIdx, additionalIdx);
    const actionIdx = coreSection.indexOf('  action');
    const flowIdx = coreSection.indexOf('  flow');
    const traceIdx = coreSection.indexOf('  trace');
    expect(actionIdx).toBeGreaterThan(-1);
    expect(flowIdx).toBeGreaterThan(actionIdx);
    expect(traceIdx).toBeGreaterThan(flowIdx);

    const additionalSection = output.slice(additionalIdx);
    const configIdx = additionalSection.indexOf('  config');
    const docsIdx = additionalSection.indexOf('  docs');
    const mcpIdx = additionalSection.indexOf('  mcp');
    expect(configIdx).toBeGreaterThan(-1);
    expect(docsIdx).toBeGreaterThan(configIdx);
    expect(mcpIdx).toBeGreaterThan(docsIdx);
  });

  it('strips [options], <args...>, and |<alias> from subcommand terms while keeping aliases functional', async () => {
    const root = createConfiguredProgram();
    let invokedWith: string | undefined;
    root
      .command('flow:batch-run')
      .alias('flow:batchRun')
      .description('Batch run a flow')
      .argument('<flowName>', 'Flow name')
      .option('--output <file>', 'Output file')
      .action((flowName: string) => {
        invokedWith = flowName;
      });
    applyHelpConfig(root);

    const output = root.helpInformation();
    const commandsLine = output
      .split('\n')
      .find((line) => line.includes('flow:batch-run'));

    expect(commandsLine).toBeDefined();
    expect(commandsLine).not.toContain('|flow:batchRun');
    expect(commandsLine).not.toContain('[options]');
    expect(commandsLine).not.toContain('<flowName>');

    await root.parseAsync(['flow:batchRun', 'myFlow'], { from: 'user' });
    expect(invokedWith).toBe('myFlow');
  });

  it('shows GLOBAL FLAGS on subcommands (excluding --version) and omits them on root', () => {
    const root = createConfiguredProgram().version('1.2.3');
    const child = root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const rootHelp = root.helpInformation();
    const childHelp = child.helpInformation();

    expect(rootHelp).toContain('-V, --version');
    expect(rootHelp).not.toContain('GLOBAL FLAGS');
    expect(childHelp).toContain('GLOBAL FLAGS');
    expect(childHelp).toContain('--non-interactive');
    expect(childHelp).toContain('--log-level <level>');
    expect(childHelp).not.toContain('--version');
  });

  it('recursively attaches GenkitHelp to nested subcommands and preserves configureHelp overrides', () => {
    const root = createConfiguredProgram();
    const parent = root.command('trace').description('Trace commands');
    const nested = parent
      .command('list')
      .description('List traces')
      .configureHelp({ helpWidth: 120 });

    applyHelpConfig(root);

    const nestedHelper = nested.createHelp();
    expect(nestedHelper).toBeInstanceOf(GenkitHelp);
    expect(nestedHelper.helpWidth).toBe(120);
    expect(nested.helpInformation()).toContain('USAGE\n  genkit trace list');
    expect(nested.helpInformation()).toContain('GLOBAL FLAGS');
  });

  it('renders plain uppercase headings with no ANSI codes when color is disabled', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const output = root.helpInformation();

    expect(output).toContain('USAGE\n');
    expect(output).toContain('COMMANDS\n');
    expect(output).toContain('FLAGS\n');
    expect(stripVTControlCharacters(output)).toBe(output);
  });

  it('renders bold uppercase headings when outputHasColors is true', () => {
    const root = createConfiguredProgram({ hasColors: true });
    root.command('start').description('Start dev mode');
    applyHelpConfig(root);

    const output = root.helpInformation();

    expect(output).toContain('\x1b[1mUSAGE\x1b[22m');
    expect(output).toContain('\x1b[1mCOMMANDS\x1b[22m');
    expect(output).toContain('\x1b[1mFLAGS\x1b[22m');
  });

  it('strips trailing colons and uppercases custom option group headings', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.addOption(
      new Option('--experimental-auth', 'Enable auth').helpGroup(
        'Experimental Flags:'
      )
    );
    applyHelpConfig(root);

    const output = root.helpInformation();

    expect(output).toContain('EXPERIMENTAL FLAGS\n');
    expect(output).not.toContain('Experimental Flags:');
  });
});

describe('formatHelpSection', () => {
  it('renders plain uppercase headings when color is disabled', () => {
    const root = createConfiguredProgram({ hasColors: false });
    const render = formatHelpSection('Learn More:', [
      'Use `genkit <command> --help` for more information.',
      'Read the docs at https://genkit.dev/docs/devtools/',
    ]);

    const output = render({ command: root, error: false });

    expect(output).toBe(
      '\nLEARN MORE\n' +
        '  Use `genkit <command> --help` for more information.\n' +
        '  Read the docs at https://genkit.dev/docs/devtools/'
    );
    expect(stripVTControlCharacters(output)).toBe(output);
  });

  it('renders bold uppercase headings when color is enabled for stdout or stderr', () => {
    const root = createConfiguredProgram({ hasColors: false });
    root.configureOutput({
      getOutHasColors: () => true,
      getErrHasColors: () => false,
    });
    const render = formatHelpSection('Learn More:', ['Read the docs.']);

    expect(render({ command: root, error: false })).toBe(
      '\n\x1b[1mLEARN MORE\x1b[22m\n  Read the docs.'
    );
    expect(render({ command: root, error: true })).toBe(
      '\nLEARN MORE\n  Read the docs.'
    );

    root.configureOutput({
      getOutHasColors: () => false,
      getErrHasColors: () => true,
    });

    expect(render({ command: root, error: false })).toBe(
      '\nLEARN MORE\n  Read the docs.'
    );
    expect(render({ command: root, error: true })).toBe(
      '\n\x1b[1mLEARN MORE\x1b[22m\n  Read the docs.'
    );
  });
});
