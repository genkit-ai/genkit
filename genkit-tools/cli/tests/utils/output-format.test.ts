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

import { Command } from 'commander';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  addJsonOutputOption,
  formatFieldSchema,
  formatJsonOutput,
  formatTable,
  parseJsonFields,
  projectFields,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../src/utils/output-format.js';
import * as output from '../../src/utils/output.js';

describe('output-format', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe('parseJsonFields', () => {
    const validFields = ['traceId', 'displayName', 'status'] as const;

    it('parses a comma-separated list of valid fields, trimming whitespace and deduplicating', () => {
      expect(
        parseJsonFields(' traceId , status , traceId ', validFields)
      ).toEqual(['traceId', 'status']);
    });

    it('throws with the valid field schema when an unknown field is requested', () => {
      expect(() => parseJsonFields('traceId,bogus', validFields)).toThrow(
        /Unknown JSON field: bogus\.\n\nSpecify one or more comma-separated fields for `--fields`:\n {2}traceId\n {2}displayName\n {2}status/
      );
    });

    it('lists multiple unknown fields in the error message', () => {
      expect(() => parseJsonFields('foo,bar', validFields)).toThrow(
        /Unknown JSON fields: foo, bar\./
      );
    });

    it.each(['', '   ', ', ,'])(
      'rejects empty field list "%s" with the valid field schema',
      (raw) => {
        expect(() => parseJsonFields(raw, validFields)).toThrow(
          /No JSON fields specified\.\n\nSpecify one or more comma-separated fields for `--fields`:/
        );
      }
    );
  });

  describe('formatFieldSchema', () => {
    it('formats each valid field on its own indented line', () => {
      expect(formatFieldSchema(['id', 'name'])).toBe(
        'Specify one or more comma-separated fields for `--fields`:\n  id\n  name'
      );
    });

    it('handles an empty field list', () => {
      expect(formatFieldSchema([])).toBe(
        'No JSON fields are available for this command.'
      );
    });
  });

  describe('projectFields', () => {
    it('projects only requested fields from an object', () => {
      const record = {
        traceId: 't-1',
        displayName: 'myFlow',
        status: 'success',
      };
      expect(projectFields(record, ['traceId', 'status'])).toEqual({
        traceId: 't-1',
        status: 'success',
      });
    });

    it('projects requested fields from every object in an array', () => {
      const records = [
        { id: 1, name: 'a', extra: true },
        { id: 2, name: 'b', extra: false },
      ];
      expect(projectFields(records, ['id', 'name'])).toEqual([
        { id: 1, name: 'a' },
        { id: 2, name: 'b' },
      ]);
    });

    it('omits absent optional fields and ignores inherited prototype properties', () => {
      const record = { id: '1' };
      expect(projectFields(record, ['id', 'missing', 'toString'])).toEqual({
        id: '1',
      });
    });

    it('projects fields from null-prototype objects', () => {
      const record = Object.assign(
        Object.create(null) as Record<string, unknown>,
        {
          id: '1',
          extra: true,
        }
      );
      expect(projectFields(record, ['id'])).toEqual({ id: '1' });
    });

    it('returns data unchanged when the field list is empty', () => {
      const record = { id: '1', name: 'a' };
      expect(projectFields(record, [])).toBe(record);
    });

    it.each([
      { name: 'primitive string', value: 'raw', fields: ['id'] },
      { name: 'null', value: null, fields: ['id'] },
      {
        name: 'Date instance',
        value: new Date('2026-01-01T00:00:00.000Z'),
        fields: ['id'],
      },
      { name: 'nested array', value: [[1, 2]], fields: ['0'] },
    ])('returns non-plain value ($name) unchanged', ({ value, fields }) => {
      expect(projectFields(value, fields)).toEqual(value);
    });
  });

  describe('formatJsonOutput', () => {
    it('pretty-prints full data when no fields are specified', () => {
      const data = { traceId: 't-1', status: 'success' };
      expect(formatJsonOutput(data)).toBe(JSON.stringify(data, undefined, 2));
    });

    it('applies field projection when fields are provided', () => {
      const data = [
        { id: 1, name: 'alpha', hidden: true },
        { id: 2, name: 'beta', hidden: false },
      ];

      const result = formatJsonOutput(data, { fields: ['name'] });

      expect(JSON.parse(result)).toEqual([{ name: 'alpha' }, { name: 'beta' }]);
    });

    it('falls back to "null" when data serializes to undefined', () => {
      expect(formatJsonOutput(undefined)).toBe('null');
    });
  });

  describe('writeJsonOutput', () => {
    it('writes projected JSON strictly to stdout and nothing to stderr', () => {
      const stdoutSpy = vi
        .spyOn(output, 'writeStdout')
        .mockImplementation(() => {});
      const stderrSpy = vi
        .spyOn(output, 'writeStderr')
        .mockImplementation(() => {});

      writeJsonOutput({ id: '1', secret: 'x' }, { fields: ['id'] });

      expect(stdoutSpy).toHaveBeenCalledExactlyOnceWith(
        JSON.stringify({ id: '1' }, undefined, 2)
      );
      expect(stderrSpy).not.toHaveBeenCalled();
    });
  });

  describe('addJsonOutputOption', () => {
    const createTestCommand = () => {
      let receivedArg: string | undefined;
      let receivedOpts: JsonOutputOptions | undefined;
      const errLines: string[] = [];
      const cmd = new Command('sample')
        .argument('[target]')
        .exitOverride()
        .configureOutput({
          writeOut: () => {},
          writeErr: (str) => errLines.push(str),
        });
      addJsonOutputOption(cmd, ['id', 'name']);
      cmd.action((target: string | undefined, opts: JsonOutputOptions) => {
        receivedArg = target;
        receivedOpts = opts;
      });
      return {
        cmd,
        getArg: () => receivedArg,
        getOpts: () => receivedOpts,
        errLines,
      };
    };

    it('leaves json and fields undefined when omitted', async () => {
      const { cmd, getOpts } = createTestCommand();
      await cmd.parseAsync(['node', 'sample']);
      expect(getOpts()).toEqual({});
    });

    it('does not consume positional arguments placed after boolean --json', async () => {
      const { cmd, getArg, getOpts } = createTestCommand();
      await cmd.parseAsync(['node', 'sample', '--json', 'myTarget']);
      expect({ arg: getArg(), opts: getOpts() }).toEqual({
        arg: 'myTarget',
        opts: { json: true },
      });
    });

    it('parses comma-separated --fields when combined with --json', async () => {
      const { cmd, getArg, getOpts } = createTestCommand();
      await cmd.parseAsync([
        'node',
        'sample',
        '--json',
        '--fields',
        'id,name',
        'myTarget',
      ]);
      expect({ arg: getArg(), opts: getOpts() }).toEqual({
        arg: 'myTarget',
        opts: { json: true, fields: ['id', 'name'] },
      });
    });

    it('rejects --fields without --json before running the action', async () => {
      const { cmd, getOpts, errLines } = createTestCommand();
      await expect(
        cmd.parseAsync(['node', 'sample', '--fields', 'id'])
      ).rejects.toThrow(/cannot use `--fields` without `--json`/);
      expect(getOpts()).toBeUndefined();
      expect(errLines.join('')).toContain(
        'error: cannot use `--fields` without `--json`.'
      );
    });

    it('rejects unknown fields, writes valid field schema to stderr, and does not run action', async () => {
      const { cmd, getOpts, errLines } = createTestCommand();
      await expect(
        cmd.parseAsync(['node', 'sample', '--json', '--fields', 'unknownField'])
      ).rejects.toThrow(/Unknown JSON field: unknownField/);
      expect(getOpts()).toBeUndefined();
      expect(errLines.join('')).toContain('  id\n  name');
    });

    it('renders a JSON FIELDS section in help output when fields are provided', () => {
      const outLines: string[] = [];
      const cmd = new Command('sample').configureOutput({
        writeOut: (str) => outLines.push(str),
        writeErr: () => {},
      });
      addJsonOutputOption(cmd, ['id', 'name']);

      cmd.outputHelp();
      const helpOutput = outLines.join('');
      expect(helpOutput).toContain('--json');
      expect(helpOutput).toContain('--fields <fields>');
      expect(helpOutput).toContain('JSON FIELDS');
      expect(helpOutput).toContain('  id, name');
    });

    it('omits --fields and JSON FIELDS help section when fields list is empty', () => {
      const outLines: string[] = [];
      const cmd = new Command('sample').configureOutput({
        writeOut: (str) => outLines.push(str),
        writeErr: () => {},
      });
      addJsonOutputOption(cmd, []);

      cmd.outputHelp();
      const helpOutput = outLines.join('');
      expect(helpOutput).toContain('--json');
      expect(helpOutput).not.toContain('--fields');
      expect(helpOutput).not.toContain('JSON FIELDS');
    });

    it('still parses boolean --json when fields list is empty', async () => {
      let receivedOpts: JsonOutputOptions | undefined;
      const cmd = new Command('sample').exitOverride().configureOutput({
        writeOut: () => {},
        writeErr: () => {},
      });
      addJsonOutputOption(cmd, []);
      cmd.action((opts: JsonOutputOptions) => {
        receivedOpts = opts;
      });

      await cmd.parseAsync(['node', 'sample', '--json']);
      expect(receivedOpts).toEqual({ json: true });
    });

    it('pins --json and --fields to FLAGS even after optionsGroup("Experimental Flags")', () => {
      const cmd = new Command('sample')
        .optionsGroup('Experimental Flags')
        .option('--experimental-foo', 'Experimental option');
      addJsonOutputOption(cmd, ['id', 'name']);

      expect(
        Object.fromEntries(cmd.options.map((o) => [o.long, o.helpGroupHeading]))
      ).toEqual({
        '--experimental-foo': 'Experimental Flags',
        '--json': 'FLAGS',
        '--fields': 'FLAGS',
      });
    });
  });

  describe('formatTable', () => {
    it('aligns columns with a header in TTY mode and collapses embedded newlines and tabs', () => {
      const table = formatTable(
        ['KEY', 'TYPE', 'DESCRIPTION'],
        [
          ['/flow/a', 'flow', 'First\nsecond\tline'],
          ['/model/googleai/gemini', 'model', ''],
        ],
        { tty: true }
      );
      const lines = table.split('\n');
      expect(lines).toHaveLength(3);
      expect(lines[1]).toBe('/flow/a                 flow   First second line');
      expect(lines[2]).toBe('/model/googleai/gemini  model');
    });

    it('truncates the trailing column in TTY mode to fit maxWidth', () => {
      const table = formatTable(
        ['PATH', 'TITLE', 'DESCRIPTION'],
        [
          [
            'js/flows.md',
            'Flows',
            'A very long description that should be truncated to fit the terminal width',
          ],
        ],
        { tty: true, maxWidth: 40 }
      );
      const lines = table.split('\n');
      expect(lines[1]).toBe('js/flows.md  Flows  A very long descr...');
      expect(lines[1].length).toBeLessThanOrEqual(40);
    });

    it('shrinks intermediate columns while preserving column 0 on very narrow TTYs', () => {
      const table = formatTable(
        ['PATH', 'TITLE', 'DESCRIPTION'],
        [
          [
            'js/flows.md',
            'Very Long Documentation Title Here',
            'Long description text here',
          ],
        ],
        { tty: true, maxWidth: 36 }
      );
      const lines = table.split('\n');
      expect(lines[1]).toBe('js/flows.md  Very Lo...  Long des...');
      expect(lines[1].length).toBeLessThanOrEqual(36);
    });

    it('outputs headerless, untruncated tab-separated rows when piped', () => {
      const longDesc = 'A'.repeat(200);
      const table = formatTable(
        ['KEY', 'TYPE', 'DESCRIPTION'],
        [
          ['/flow/a', 'flow', `First\nsecond\t${longDesc}`],
          ['/model/googleai/gemini', 'model', ''],
        ],
        { tty: false, maxWidth: 40 }
      );
      expect(table).toBe(
        [
          `/flow/a\tflow\tFirst second ${longDesc}`,
          '/model/googleai/gemini\tmodel\t',
        ].join('\n')
      );
    });

    it('returns an empty string for empty rows when piped', () => {
      expect(formatTable(['KEY', 'TYPE'], [], { tty: false })).toBe('');
    });
  });
});
