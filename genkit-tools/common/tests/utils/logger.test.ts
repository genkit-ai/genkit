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

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { stripVTControlCharacters } from 'util';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  debugToFile,
  logger,
  parseLogLevel,
  resolveInitialLogLevel,
} from '../../src/utils/logger.js';

describe('logger', () => {
  const origLevel = logger.level;

  afterEach(() => {
    logger.level = origLevel;
    vi.restoreAllMocks();
  });

  it.each([
    {
      level: 'debug' as const,
      message: 'debug msg',
      expected: 'Debug: debug msg\n',
    },
    {
      level: 'info' as const,
      message: 'info msg',
      expected: 'Info: info msg\n',
    },
    {
      level: 'warn' as const,
      message: 'warn msg',
      expected: 'Warn: warn msg\n',
    },
    {
      level: 'error' as const,
      message: 'error msg',
      expected: 'Error: error msg\n',
    },
  ])(
    'routes $level logs with consistent prefix to process.stderr',
    ({ level, message, expected }) => {
      logger.level = 'debug';
      const stdoutSpy = vi
        .spyOn(process.stdout, 'write')
        .mockImplementation(() => true);
      const stderrSpy = vi
        .spyOn(process.stderr, 'write')
        .mockImplementation(() => true);

      logger[level](message);

      expect(stdoutSpy).not.toHaveBeenCalled();
      expect(stderrSpy).toHaveBeenCalledOnce();
      const written = String(stderrSpy.mock.calls[0][0]);
      expect(stripVTControlCharacters(written)).toBe(expected);
    }
  );

  it('filters out messages below the configured logger.level', () => {
    logger.level = 'warn';
    const stderrSpy = vi
      .spyOn(process.stderr, 'write')
      .mockImplementation(() => true);

    logger.debug('hidden debug');
    logger.info('hidden info');
    logger.warn('visible warn');
    logger.error('visible error');

    const written = stderrSpy.mock.calls.map(([chunk]) =>
      stripVTControlCharacters(String(chunk))
    );
    expect(written).toEqual(['Warn: visible warn\n', 'Error: visible error\n']);
  });

  it('formats multiple arguments using util.format', () => {
    logger.level = 'debug';
    const stderrSpy = vi
      .spyOn(process.stderr, 'write')
      .mockImplementation(() => true);

    logger.error('Failed to connect:', new Error('ECONNREFUSED'));

    expect(stderrSpy).toHaveBeenCalledOnce();
    const written = stripVTControlCharacters(
      String(stderrSpy.mock.calls[0][0])
    );
    expect(written).toContain('Error: Failed to connect: Error: ECONNREFUSED');
  });

  it('writes JSONL records and enables debug level when debugToFile is called', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-logger-'));
    const stderrSpy = vi
      .spyOn(process.stderr, 'write')
      .mockImplementation(() => true);

    try {
      debugToFile(tmpDir);
      expect(logger.level).toBe('debug');

      logger.debug('trace details');
      logger.warn('something looks off');

      const logPath = path.join(tmpDir, 'genkit-debug.log');
      const lines = fs
        .readFileSync(logPath, 'utf8')
        .trim()
        .split('\n')
        .map((line) => JSON.parse(line));

      expect(lines).toEqual([
        {
          level: 'debug',
          message: 'trace details',
          timestamp: expect.any(String),
        },
        {
          level: 'warn',
          message: 'something looks off',
          timestamp: expect.any(String),
        },
      ]);
      expect(stderrSpy).toHaveBeenCalledTimes(2);
    } finally {
      debugToFile(null);
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it.each([
    ['debug', 'debug'],
    ['INFO', 'info'],
    [' Warn ', 'warn'],
    ['error', 'error'],
    ['verbose', undefined],
    ['toString', undefined],
    ['constructor', undefined],
    ['', undefined],
    [undefined, undefined],
  ])('parseLogLevel(%s) returns %s', (input, expected) => {
    expect(parseLogLevel(input)).toBe(expected);
  });

  it.each([
    {
      name: 'uses GENKIT_LOG_LEVEL when valid',
      env: { GENKIT_LOG_LEVEL: 'warn' },
      expected: 'warn',
    },
    {
      name: 'prefers GENKIT_LOG_LEVEL over DEBUG',
      env: { GENKIT_LOG_LEVEL: 'error', DEBUG: '1' },
      expected: 'error',
    },
    {
      name: 'falls back to debug when DEBUG is set and GENKIT_LOG_LEVEL is unset',
      env: { DEBUG: '1' },
      expected: 'debug',
    },
    {
      name: 'falls back to info when GENKIT_LOG_LEVEL is invalid and DEBUG is unset',
      env: { GENKIT_LOG_LEVEL: 'invalid' },
      expected: 'info',
    },
    {
      name: 'falls back to debug when GENKIT_LOG_LEVEL is invalid and DEBUG is set',
      env: { GENKIT_LOG_LEVEL: 'invalid', DEBUG: '1' },
      expected: 'debug',
    },
    {
      name: 'defaults to info when neither env var is set',
      env: {},
      defaultLevel: undefined,
      expected: 'info',
    },
    {
      name: 'uses custom defaultLevel when neither env var is set',
      env: {},
      defaultLevel: 'warn' as const,
      expected: 'warn',
    },
    {
      name: 'uses custom defaultLevel when GENKIT_LOG_LEVEL is invalid and DEBUG is unset',
      env: { GENKIT_LOG_LEVEL: 'invalid' },
      defaultLevel: 'warn' as const,
      expected: 'warn',
    },
    {
      name: 'prefers GENKIT_LOG_LEVEL over custom defaultLevel',
      env: { GENKIT_LOG_LEVEL: 'info' },
      defaultLevel: 'warn' as const,
      expected: 'info',
    },
    {
      name: 'prefers DEBUG over custom defaultLevel',
      env: { DEBUG: '1' },
      defaultLevel: 'warn' as const,
      expected: 'debug',
    },
  ])('resolveInitialLogLevel $name', ({ env, defaultLevel, expected }) => {
    expect(resolveInitialLogLevel(env, defaultLevel)).toBe(expected);
  });
});
