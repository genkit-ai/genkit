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

import * as assert from 'assert';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { pathToFileURL } from 'node:url';
import { runInNewContext } from 'node:vm';
import { ModuleKind, transpileModule } from 'typescript';
import { logger } from '../src/logging.js';

// node:test launches each file in its own process, with its path in argv[1].
const testRequire = createRequire(resolve(process.argv[1]));
const loggingSourcePath = testRequire.resolve('../src/logging.ts');
const tsxLoader = pathToFileURL(testRequire.resolve('tsx')).href;

describe('logger initialization without a Node process global', () => {
  for (const processValue of [undefined, {}]) {
    it(`defaults to info when process is ${String(processValue)}`, () => {
      // Evaluate the actual module with real dependencies and an isolated
      // global scope. This checks initialization, not an entire edge runtime.
      const compiled = transpileModule(
        readFileSync(loggingSourcePath, 'utf8'),
        {
          compilerOptions: { module: ModuleKind.CommonJS },
          fileName: loggingSourcePath,
        }
      ).outputText;
      const loaded = { exports: {} as { logger: typeof logger } };
      const evaluate = runInNewContext(
        `(function(exports, require, module, __filename, __dirname) { ${compiled}\n})`,
        { console, global: {}, process: processValue }
      );
      evaluate(
        loaded.exports,
        createRequire(loggingSourcePath),
        loaded,
        loggingSourcePath,
        dirname(loggingSourcePath)
      );
      assert.strictEqual(loaded.exports.logger.defaultLogger.level, 'info');
    });
  }
});

describe('initial log level', () => {
  // A fresh process exercises module initialization without reusing the global
  // logger or module cache from another test.
  function logInFreshProcess(value?: string, setup = '') {
    const env = { ...process.env };
    delete env.GENKIT_LOG_LEVEL;
    if (value !== undefined) env.GENKIT_LOG_LEVEL = value;
    const result = spawnSync(
      process.execPath,
      [
        '--import',
        tsxLoader,
        '--eval',
        `
          const { logger } = require(${JSON.stringify(loggingSourcePath)});
          ${setup}
          logger.debug('debug message');
          logger.info('info message');
          logger.warn('warn message');
          logger.error('error message');
        `,
      ],
      { env, encoding: 'utf8', timeout: 15000 }
    );
    assert.ifError(result.error);
    assert.strictEqual(result.status, 0, result.stderr);
    return { stdout: result.stdout, stderr: result.stderr };
  }

  for (const [value, stdout, stderr] of [
    ['debug', 'debug message\ninfo message\n', 'warn message\nerror message\n'],
    ['info', 'info message\n', 'warn message\nerror message\n'],
    ['warn', '', 'warn message\nerror message\n'],
    ['error', '', 'error message\n'],
    ['WaRn', '', 'warn message\nerror message\n'],
    [undefined, 'info message\n', 'warn message\nerror message\n'],
    ['', 'info message\n', 'warn message\nerror message\n'],
  ]) {
    it(`uses the expected threshold for GENKIT_LOG_LEVEL=${String(value)}`, () => {
      assert.deepStrictEqual(logInFreshProcess(value), { stdout, stderr });
    });
  }

  it('warns on an invalid value and falls back to info', () => {
    const { stdout, stderr } = logInFreshProcess('verbose');
    assert.strictEqual(stdout, 'info message\n');
    assert.match(stderr, /ignoring invalid GENKIT_LOG_LEVEL.*verbose/i);
    assert.ok(stderr.endsWith('warn message\nerror message\n'));
  });

  it('lets setLogLevel override the environment in both directions', () => {
    assert.deepStrictEqual(
      logInFreshProcess('error', "logger.setLogLevel('debug');"),
      {
        stdout: 'debug message\ninfo message\n',
        stderr: 'warn message\nerror message\n',
      }
    );
    assert.deepStrictEqual(
      logInFreshProcess('debug', "logger.setLogLevel('error');"),
      { stdout: '', stderr: 'error message\n' }
    );
  });

  it('preserves the level and implementation of a custom logger', () => {
    assert.deepStrictEqual(
      logInFreshProcess(
        'error',
        `logger.init({
          level: 'debug',
          debug: (msg) => console.log('custom ' + msg),
          info: (msg) => console.log('custom ' + msg),
          warn: (msg) => console.log('custom ' + msg),
          error: (msg) => console.log('custom ' + msg),
        });`
      ),
      {
        stdout:
          'custom debug message\ncustom info message\ncustom warn message\ncustom error message\n',
        stderr: '',
      }
    );
  });
});

describe('logging consolidated api', () => {
  let loggedArgs: any[][] = [];
  let originalLogger: any;

  beforeEach(() => {
    loggedArgs = [];
    originalLogger = logger.defaultLogger;

    // Mock the underlying logger
    logger.init({
      level: 'info',
      info(...args: any[]) {
        loggedArgs.push(['info', ...args]);
      },
      debug(...args: any[]) {
        loggedArgs.push(['debug', ...args]);
      },
      warn(...args: any[]) {
        loggedArgs.push(['warn', ...args]);
      },
      error(...args: any[]) {
        loggedArgs.push(['error', ...args]);
      },
    });
  });

  afterEach(() => {
    logger.init(originalLogger);
  });

  it('should support message only', () => {
    logger.info('Database connection established');
    assert.strictEqual(loggedArgs.length, 1);
    assert.deepStrictEqual(loggedArgs[0], [
      'info',
      'Database connection established',
    ]);
  });

  it('should support bare object without message property', () => {
    logger.info({ foo: 'bar' });
    assert.strictEqual(loggedArgs.length, 1);
    assert.deepStrictEqual(loggedArgs[0], ['info', { foo: 'bar' }]);
  });

  it('should support message + metadata', () => {
    logger.info('User completed checkout', {
      userId: 'usr_98234',
      cartTotal: 129.99,
    });
    assert.strictEqual(loggedArgs.length, 1);
    assert.deepStrictEqual(loggedArgs[0], [
      'info',
      'User completed checkout',
      { userId: 'usr_98234', cartTotal: 129.99 },
    ]);
  });

  it('should support message + error', () => {
    const error = new Error('fail');
    logger.info('External service call failed', error);
    assert.strictEqual(loggedArgs.length, 1);
    assert.strictEqual(loggedArgs[0][0], 'info');
    assert.strictEqual(loggedArgs[0][1], 'External service call failed');
    const metadata = loggedArgs[0][2];
    assert.strictEqual(metadata['exception.type'], 'Error');
    assert.strictEqual(metadata['exception.message'], 'fail');
    assert.ok(metadata['exception.stacktrace']);
  });

  it('should support message + metadata + error', () => {
    const error = new Error('fail');
    logger.info(
      'Failed to update inventory',
      { sku: 'SKU-492', qty: 10 },
      error
    );
    assert.strictEqual(loggedArgs.length, 1);
    assert.strictEqual(loggedArgs[0][0], 'info');
    assert.strictEqual(loggedArgs[0][1], 'Failed to update inventory');
    const metadata = loggedArgs[0][2];
    assert.strictEqual(metadata.sku, 'SKU-492');
    assert.strictEqual(metadata.qty, 10);
    assert.strictEqual(metadata['exception.type'], 'Error');
    assert.strictEqual(metadata['exception.message'], 'fail');
    assert.ok(metadata['exception.stacktrace']);
  });

  it('should support single log payload object', () => {
    const error = new Error('sync fail');
    logger.info({
      message: 'Cache synchronization complete',
      metadata: { keysSynchronized: 450, elapsedMs: 120 },
      error: error,
    });
    assert.strictEqual(loggedArgs.length, 1);
    assert.strictEqual(loggedArgs[0][0], 'info');
    assert.strictEqual(loggedArgs[0][1], 'Cache synchronization complete');
    const metadata = loggedArgs[0][2];
    assert.strictEqual(metadata.keysSynchronized, 450);
    assert.strictEqual(metadata.elapsedMs, 120);
    assert.strictEqual(metadata['exception.type'], 'Error');
    assert.strictEqual(metadata['exception.message'], 'sync fail');
    assert.ok(metadata['exception.stacktrace']);
  });

  it('should support structured message string with metadata', () => {
    logger.info('Attempting retry 1 of 3 in 1000ms', {
      attempt: 1,
      maxRetries: 3,
      delayMs: 1000,
    });
    assert.strictEqual(loggedArgs.length, 1);
    assert.deepStrictEqual(loggedArgs[0], [
      'info',
      'Attempting retry 1 of 3 in 1000ms',
      { attempt: 1, maxRetries: 3, delayMs: 1000 },
    ]);
  });

  it('should support warn with message + metadata + error', () => {
    const error = new Error('fail');
    logger.warn('Failed structured', { sku: 'SKU-492' }, error);
    assert.strictEqual(loggedArgs.length, 1);
    assert.strictEqual(loggedArgs[0][0], 'warn');
    assert.strictEqual(loggedArgs[0][1], 'Failed structured');
    const metadata = loggedArgs[0][2];
    assert.strictEqual(metadata.sku, 'SKU-492');
    assert.strictEqual(metadata['exception.type'], 'Error');
    assert.strictEqual(metadata['exception.message'], 'fail');
    assert.ok(metadata['exception.stacktrace']);
  });

  it('should support passing error object directly as message', () => {
    const error = new Error('direct fail');
    logger.warn(error);
    assert.strictEqual(loggedArgs.length, 1);
    assert.strictEqual(loggedArgs[0][0], 'warn');
    assert.strictEqual(loggedArgs[0][1], 'direct fail');
    const metadata = loggedArgs[0][2];
    assert.strictEqual(metadata['exception.type'], 'Error');
    assert.strictEqual(metadata['exception.message'], 'direct fail');
    assert.ok(metadata['exception.stacktrace']);
  });

  it('should support deprecated logStructured* shims', () => {
    logger.logStructured('Structured log', { key: 'val' });
    assert.strictEqual(loggedArgs.length, 1);
    assert.strictEqual(loggedArgs[0][0], 'info');
    assert.strictEqual(loggedArgs[0][1], 'Structured log');
    assert.deepStrictEqual(loggedArgs[0][2], { key: 'val' });

    logger.logStructuredError('Error log', { key: 'val' });
    assert.strictEqual(loggedArgs.length, 2);
    assert.strictEqual(loggedArgs[1][0], 'error');
    assert.strictEqual(loggedArgs[1][1], 'Error log');
    assert.deepStrictEqual(loggedArgs[1][2], { key: 'val' });
  });
});
