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

import { GenkitToolsError } from '@genkit-ai/tools-common/manager';
import { logger, type LogLevel } from '@genkit-ai/tools-common/utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  CLI_ERROR_EXIT_CODE,
  CliError,
  UNEXPECTED_ERROR_EXIT_CODE,
  handleCliError,
} from '../../src/utils/errors.js';

describe('CliError', () => {
  it('defaults exitCode to 1 and sets name to CliError', () => {
    const err = new CliError('Invalid input');

    expect(err).toBeInstanceOf(Error);
    expect(err.name).toBe('CliError');
    expect(err.message).toBe('Invalid input');
    expect(err.exitCode).toBe(CLI_ERROR_EXIT_CODE);
    expect(err.code).toBeUndefined();
  });

  it('preserves custom exitCode, code, and cause options', () => {
    const cause = new Error('root cause');
    const err = new CliError('Unknown command', {
      exitCode: 64,
      code: 'UNKNOWN_COMMAND',
      cause,
    });

    expect(err.exitCode).toBe(64);
    expect(err.code).toBe('UNKNOWN_COMMAND');
    expect(err.cause).toBe(cause);
  });
});

describe('handleCliError', () => {
  let origLevel: LogLevel;
  let stderrChunks: string[];
  let stdoutSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    origLevel = logger.level;
    logger.level = 'info';
    process.exitCode = undefined;
    stderrChunks = [];
    vi.spyOn(process.stderr, 'write').mockImplementation((chunk) => {
      stderrChunks.push(String(chunk));
      return true;
    });
    stdoutSpy = vi
      .spyOn(process.stdout, 'write')
      .mockImplementation(() => true);
  });

  afterEach(() => {
    logger.level = origLevel;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('logs CliError message to stderr and sets its exitCode without writing to stdout', () => {
    handleCliError(new CliError('unknown command foo', { exitCode: 1 }));

    expect(process.exitCode).toBe(1);
    expect(stderrChunks.join('')).toContain('unknown command foo');
    expect(stdoutSpy).not.toHaveBeenCalled();
  });

  it('honors custom exitCode on CliError', () => {
    handleCliError(new CliError('bad usage', { exitCode: 3 }));

    expect(process.exitCode).toBe(3);
  });

  it('formats GenkitToolsError with Status code, message, and traceId', () => {
    const toolsErr = new GenkitToolsError('Flow failed');
    toolsErr.data = {
      code: 13,
      message: 'Internal flow error',
      details: { traceId: 'trace-abc' },
    } as unknown as GenkitToolsError['data'];

    handleCliError(toolsErr);

    const output = stderrChunks.join('');
    expect(process.exitCode).toBe(CLI_ERROR_EXIT_CODE);
    expect(output).toContain('Command exited with an Error:');
    expect(output).toContain('\tCode: 13');
    expect(output).toContain('\tMessage: Internal flow error');
    expect(output).toContain('\tTrace ID: trace-abc');
    expect(stdoutSpy).not.toHaveBeenCalled();
  });

  it('extracts traceId from nested GenkitErrorSchema data on GenkitToolsError', () => {
    const toolsErr = new GenkitToolsError('Reflection failed');
    toolsErr.data = {
      message: 'Action crashed',
      data: {
        genkitErrorDetails: { traceId: 'nested-trace-123' },
      },
    };

    handleCliError(toolsErr);

    const output = stderrChunks.join('');
    expect(process.exitCode).toBe(CLI_ERROR_EXIT_CODE);
    expect(output).toContain('\tMessage: Action crashed');
    expect(output).toContain('\tTrace ID: nested-trace-123');
  });

  it('formats GenkitToolsError with primitive data payload', () => {
    const toolsErr = new GenkitToolsError('Wrapper error');
    toolsErr.data =
      'plain failure detail' as unknown as GenkitToolsError['data'];

    handleCliError(toolsErr);

    expect(process.exitCode).toBe(CLI_ERROR_EXIT_CODE);
    expect(stderrChunks.join('')).toContain('\tMessage: plain failure detail');
  });

  it('sets exitCode to 2 for unexpected Error and hides stack trace at info level', () => {
    const bug = new TypeError('Cannot read properties of undefined');
    bug.stack =
      'TypeError: Cannot read properties of undefined\n    at secretFrame:42:1';

    handleCliError(bug);

    const output = stderrChunks.join('');
    expect(process.exitCode).toBe(UNEXPECTED_ERROR_EXIT_CODE);
    expect(output).toContain('Cannot read properties of undefined');
    expect(output).not.toContain('secretFrame:42:1');
    expect(stdoutSpy).not.toHaveBeenCalled();
  });

  it('includes stack trace for unexpected Error when logger.level is debug', () => {
    logger.level = 'debug';
    const bug = new Error('Boom');
    bug.stack = 'Error: Boom\n    at debugFrame:99:1';

    handleCliError(bug);

    const output = stderrChunks.join('');
    expect(process.exitCode).toBe(UNEXPECTED_ERROR_EXIT_CODE);
    expect(output).toContain('Boom');
    expect(output).toContain('debugFrame:99:1');
    expect(stdoutSpy).not.toHaveBeenCalled();
  });

  it('handles non-Error thrown values with exitCode 2', () => {
    handleCliError('raw string failure');

    expect(process.exitCode).toBe(UNEXPECTED_ERROR_EXIT_CODE);
    expect(stderrChunks.join('')).toContain('raw string failure');
    expect(stdoutSpy).not.toHaveBeenCalled();
  });
});
