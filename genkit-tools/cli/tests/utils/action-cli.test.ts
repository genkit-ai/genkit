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
import { Command } from 'commander';
import { writeFile } from 'fs/promises';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  addActionRunOptions,
  addRuntimeCommandOptions,
  executeActionRun,
  formatActionDetail,
  parseRuntimeCommandArgs,
} from '../../src/utils/action-cli.js';
import { runWithManager } from '../../src/utils/manager-utils.js';
import * as output from '../../src/utils/output.js';
import { makeLargeSchema } from '../fixtures/actions.js';

vi.mock('@genkit-ai/tools-common/utils', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('@genkit-ai/tools-common/utils')>();
  return {
    ...actual,
    findProjectRoot: vi.fn(),
    logger: {
      debug: vi.fn(),
      info: vi.fn(),
      warn: vi.fn(),
      error: vi.fn(),
    },
  };
});
vi.mock('fs/promises', () => ({
  writeFile: vi.fn(),
}));
vi.mock('../../src/utils/manager-utils.js');

describe('action-cli', () => {
  describe('formatActionDetail', () => {
    it('renders core fields, extra sections, schemas, and metadata', () => {
      const output = formatActionDetail(
        {
          key: '/flow/greet',
          type: 'flow',
          name: 'greet',
          description: 'Greets a user',
          inputSchema: { type: 'string' },
          outputSchema: { type: 'string' },
          metadata: { custom: true },
        },
        [{ label: 'Capabilities', value: 'multiturn, tools' }]
      );

      expect(output).toBe(
        [
          `${clc.bold('Key:')}         /flow/greet`,
          `${clc.bold('Type:')}        flow`,
          `${clc.bold('Name:')}        greet`,
          `${clc.bold('Description:')} Greets a user`,
          `${clc.bold('Capabilities:')} multiturn, tools`,
          '',
          clc.bold('Input Schema:'),
          JSON.stringify({ type: 'string' }, undefined, 2),
          '',
          clc.bold('Output Schema:'),
          JSON.stringify({ type: 'string' }, undefined, 2),
          '',
          clc.bold('Metadata:'),
          JSON.stringify({ custom: true }, undefined, 2),
        ].join('\n')
      );
    });

    it('renders multiline extra sections with the label on its own line', () => {
      const output = formatActionDetail(
        {
          key: '/prompt/greet',
          type: 'prompt',
          name: 'greet',
        },
        [{ label: 'Template', value: 'Hello {{name}}', multiline: true }]
      );

      expect(output).toBe(
        [
          `${clc.bold('Key:')}         /prompt/greet`,
          `${clc.bold('Type:')}        prompt`,
          `${clc.bold('Name:')}        greet`,
          '',
          clc.bold('Template:'),
          'Hello {{name}}',
        ].join('\n')
      );
    });

    it('falls back to unknown type and omits absent optional fields and empty metadata', () => {
      const output = formatActionDetail({
        key: 'bareAction',
        type: '',
        name: 'bareAction',
        metadata: {},
      });

      expect(output).toBe(
        [
          `${clc.bold('Key:')}         bareAction`,
          `${clc.bold('Type:')}        unknown`,
          `${clc.bold('Name:')}        bareAction`,
        ].join('\n')
      );
    });

    it('summarizes oversized schemas by default', () => {
      const detail = {
        key: '/model/demo',
        type: 'model',
        name: 'demo',
        inputSchema: makeLargeSchema(200),
      };

      const compact = formatActionDetail(detail, [], { maxSchemaBytes: 100 });
      expect(compact).toMatch(
        /<omitted: \d+ B — properties: messages; use --full or --json --fields inputSchema>/
      );
      expect(compact).not.toContain('x'.repeat(50));
    });

    it('prints oversized schemas in full when full=true', () => {
      const detail = {
        key: '/model/demo',
        type: 'model',
        name: 'demo',
        inputSchema: makeLargeSchema(200),
      };

      const full = formatActionDetail(detail, [], {
        full: true,
        maxSchemaBytes: 100,
      });
      expect(full).toContain('x'.repeat(50));
      expect(full).not.toContain('<omitted:');
    });
  });

  describe('parseRuntimeCommandArgs', () => {
    it.each([
      {
        name: 'no -- separator',
        cmdArgs: ['/flow/myFlow'],
        argv: ['node', 'genkit', 'action', 'view', '/flow/myFlow'],
        expected: { commandArgs: ['/flow/myFlow'] },
      },
      {
        name: 'trailing -- with no runtime command',
        cmdArgs: ['/flow/myFlow'],
        argv: ['node', 'genkit', 'action', 'view', '/flow/myFlow', '--'],
        expected: { commandArgs: ['/flow/myFlow'] },
      },
      {
        name: '-- followed by runtime command on a no-arg list command',
        cmdArgs: ['npm', 'start'],
        argv: ['node', 'genkit', 'action', 'list', '--', 'npm', 'start'],
        expected: { commandArgs: [], runtimeCommand: ['npm', 'start'] },
      },
      {
        name: 'positional arg plus -- runtime command',
        cmdArgs: ['/flow/myFlow', 'uv', 'run', 'main.py'],
        argv: [
          'node',
          'genkit',
          'action',
          'view',
          '/flow/myFlow',
          '--',
          'uv',
          'run',
          'main.py',
        ],
        expected: {
          commandArgs: ['/flow/myFlow'],
          runtimeCommand: ['uv', 'run', 'main.py'],
        },
      },
    ])('handles $name', ({ cmdArgs, argv, expected }) => {
      const cmd = new Command();
      cmd.args = cmdArgs;
      expect(parseRuntimeCommandArgs(cmd, argv)).toEqual(expected);
    });
  });

  describe('addRuntimeCommandOptions', () => {
    let origArgv: string[];

    beforeEach(() => {
      origArgv = process.argv;
    });

    afterEach(() => {
      process.argv = origArgv;
    });

    it('rejects missing required positional arguments before "-- <command>"', async () => {
      const actionSpy = vi.fn();
      const cmd = addRuntimeCommandOptions(
        new Command('view').argument('<key>', 'Action key')
      )
        .exitOverride()
        .configureOutput({ writeOut: () => {}, writeErr: () => {} })
        .action(actionSpy);

      process.argv = ['node', 'genkit', 'action', 'view', '--', './start.sh'];

      await expect(
        cmd.parseAsync(['node', 'view', '--', './start.sh'])
      ).rejects.toThrow(/missing required argument 'key'/);
      expect(actionSpy).not.toHaveBeenCalled();
    });

    it('allows "-- <command>" when all required positional arguments are present', async () => {
      const actionSpy = vi.fn();
      const cmd = addRuntimeCommandOptions(
        new Command('view').argument('<key>', 'Action key')
      )
        .exitOverride()
        .configureOutput({ writeOut: () => {}, writeErr: () => {} })
        .action(actionSpy);

      process.argv = [
        'node',
        'genkit',
        'action',
        'view',
        '/flow/myFlow',
        '--',
        'npm',
        'start',
      ];

      await cmd.parseAsync([
        'node',
        'view',
        '/flow/myFlow',
        '--',
        'npm',
        'start',
      ]);
      expect(actionSpy).toHaveBeenCalledTimes(1);
    });
  });

  describe('addActionRunOptions', () => {
    it('rejects invalid --context JSON before running the action', async () => {
      const actionSpy = vi.fn();
      const cmd = addActionRunOptions(
        new Command('run').argument('<flowName>', 'Flow name'),
        'flow'
      )
        .exitOverride()
        .configureOutput({ writeOut: () => {}, writeErr: () => {} })
        .action(actionSpy);

      await expect(
        cmd.parseAsync(['node', 'run', 'myFlow', '-c', '{not-json}'])
      ).rejects.toThrow(
        /option '-c, --context <JSON>' argument '\{not-json\}' is invalid/
      );
      expect(actionSpy).not.toHaveBeenCalled();
    });
  });

  describe('executeActionRun', () => {
    let mockRunAction: ReturnType<typeof vi.fn>;
    let origArgv: string[];

    beforeEach(() => {
      vi.clearAllMocks();
      origArgv = process.argv;
      process.argv = ['node', 'genkit', 'action', 'run', '/flow/greet'];
      process.exitCode = undefined;

      mockRunAction = vi.fn().mockResolvedValue({ result: 'hello' });
      vi.mocked(findProjectRoot).mockResolvedValue('/mock/project/root');
      vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
        await action({
          runAction: mockRunAction,
        } as unknown as BaseRuntimeManager);
      });
      vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
      vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
    });

    afterEach(() => {
      process.argv = origArgv;
      process.exitCode = undefined;
      vi.restoreAllMocks();
    });

    it('passes both positional [data] and -- <command...> runtime command', async () => {
      process.argv = [
        'node',
        'genkit',
        'action',
        'run',
        '/flow/greet',
        '{"name":"Ada"}',
        '--',
        'npm',
        'start',
      ];
      const cmd = new Command();
      cmd.args = ['/flow/greet', '{"name":"Ada"}', 'npm', 'start'];

      await executeActionRun('/flow/greet', '{"name":"Ada"}', {}, cmd);

      expect(mockRunAction).toHaveBeenCalledWith(
        {
          key: '/flow/greet',
          input: { name: 'Ada' },
          context: undefined,
        },
        undefined,
        expect.any(Function)
      );
      expect(runWithManager).toHaveBeenCalledWith(
        '/mock/project/root',
        expect.any(Function),
        {
          runtimeCommand: ['npm', 'start'],
          waitForActionKeys: ['/flow/greet'],
          auth: undefined,
        }
      );
    });

    it('omits input when -- <command...> is passed without positional [data]', async () => {
      process.argv = [
        'node',
        'genkit',
        'action',
        'run',
        '/flow/greet',
        '--',
        'npm',
        'start',
      ];
      const cmd = new Command();
      cmd.args = ['/flow/greet', 'npm', 'start'];

      await executeActionRun('/flow/greet', 'npm', {}, cmd);

      expect(mockRunAction).toHaveBeenCalledWith(
        {
          key: '/flow/greet',
          input: undefined,
          context: undefined,
        },
        undefined,
        expect.any(Function)
      );
      expect(runWithManager).toHaveBeenCalledWith(
        '/mock/project/root',
        expect.any(Function),
        {
          runtimeCommand: ['npm', 'start'],
          waitForActionKeys: ['/flow/greet'],
          auth: undefined,
        }
      );
    });

    it('forwards --context to manager.runAction', async () => {
      const cmd = new Command();
      cmd.args = ['/flow/greet'];

      await executeActionRun(
        '/flow/greet',
        undefined,
        { context: { auth: { uid: 'user-1' } } },
        cmd
      );

      expect(mockRunAction).toHaveBeenCalledWith(
        {
          key: '/flow/greet',
          input: undefined,
          context: { auth: { uid: 'user-1' } },
        },
        undefined,
        expect.any(Function)
      );
    });

    it('writes --output file when result is defined', async () => {
      mockRunAction.mockResolvedValue({ result: { greeting: 'hello' } });
      const cmd = new Command();
      cmd.args = ['/flow/greet'];

      await executeActionRun(
        '/flow/greet',
        undefined,
        { output: 'out.json' },
        cmd
      );

      expect(writeFile).toHaveBeenCalledExactlyOnceWith(
        'out.json',
        JSON.stringify({ greeting: 'hello' }, undefined, ' ')
      );
    });

    it('skips --output file when result is undefined', async () => {
      mockRunAction.mockResolvedValue({ result: undefined });
      const cmd = new Command();
      cmd.args = ['/flow/greet'];

      await executeActionRun(
        '/flow/greet',
        undefined,
        { output: 'out.json' },
        cmd
      );

      expect(writeFile).not.toHaveBeenCalled();
    });

    it('prints Trace ID from response.telemetry.traceId in human-readable output when onTraceId is not invoked', async () => {
      mockRunAction.mockResolvedValue({
        result: 'hello',
        telemetry: { traceId: 'trace-from-response' },
      });
      const cmd = new Command();
      cmd.args = ['/flow/greet'];

      await executeActionRun('/flow/greet', undefined, {}, cmd);

      expect(output.writeStderr).toHaveBeenCalledWith(
        `${clc.cyan('Trace ID:')} trace-from-response`
      );
    });

    it('rejects -- <command...> when the required action/flow argument is missing before --', async () => {
      process.argv = ['node', 'genkit', 'flow', 'run', '--', 'npm', 'start'];
      const cmd = new Command();
      cmd.args = ['npm', 'start'];

      await executeActionRun('/flow/npm', 'start', {}, cmd);

      expect(logger.error).toHaveBeenCalledWith(
        'Missing required action/flow argument before `--`.'
      );
      expect(process.exitCode).toBe(1);
      expect(runWithManager).not.toHaveBeenCalled();
    });

    it('rejects --stream combined with --json before starting manager', async () => {
      const cmd = new Command();
      cmd.args = ['/flow/greet'];

      await executeActionRun(
        '/flow/greet',
        undefined,
        { stream: true, json: true },
        cmd
      );

      expect(logger.error).toHaveBeenCalledWith(
        '--stream is not supported with --json.'
      );
      expect(process.exitCode).toBe(1);
      expect(runWithManager).not.toHaveBeenCalled();
    });

    it.each([
      { name: 'malformed JSON', data: '{bad json' },
      { name: 'empty string', data: '' },
    ])(
      'rejects invalid [data] ($name) before starting manager',
      async ({ data }) => {
        const cmd = new Command();
        cmd.args = ['/flow/greet', data];

        await executeActionRun('/flow/greet', data, {}, cmd);

        expect(logger.error).toHaveBeenCalledWith(
          expect.stringContaining('Invalid JSON in [data]:')
        );
        expect(process.exitCode).toBe(1);
        expect(runWithManager).not.toHaveBeenCalled();
      }
    );

    it('forwards extras.init and prefers extras.inputOverride over raw [data]', async () => {
      const cmd = new Command();
      cmd.args = ['/agent/supportAgent', '{ignored-raw-data'];

      await executeActionRun(
        '/agent/supportAgent',
        '{ignored-raw-data',
        {},
        cmd,
        {
          init: { sessionId: 'sess_1' },
          inputOverride: {
            message: { role: 'user', content: [{ text: 'Hello' }] },
          },
        }
      );

      expect(mockRunAction).toHaveBeenCalledWith(
        {
          key: '/agent/supportAgent',
          input: { message: { role: 'user', content: [{ text: 'Hello' }] } },
          init: { sessionId: 'sess_1' },
          context: undefined,
        },
        undefined,
        expect.any(Function)
      );
    });
  });
});
