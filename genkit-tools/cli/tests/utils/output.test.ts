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

import { spawn } from 'node:child_process';
import * as path from 'node:path';
import { Writable } from 'node:stream';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  flushStream,
  getStdoutColumns,
  isInteractive,
  isStderrTTY,
  isStdoutTTY,
  writeStderr,
  writeStdout,
} from '../../src/utils/output.js';

describe('writeStdout', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('writes text with a trailing newline to process.stdout', () => {
    const writeSpy = vi
      .spyOn(process.stdout, 'write')
      .mockImplementation(() => true);

    writeStdout('hello world');

    expect(writeSpy).toHaveBeenCalledWith('hello world\n');
  });

  it('writes a blank line when called with no arguments', () => {
    const writeSpy = vi
      .spyOn(process.stdout, 'write')
      .mockImplementation(() => true);

    writeStdout();

    expect(writeSpy).toHaveBeenCalledWith('\n');
  });
});

describe('writeStderr', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('writes text with a trailing newline to process.stderr', () => {
    const writeSpy = vi
      .spyOn(process.stderr, 'write')
      .mockImplementation(() => true);

    writeStderr('status message');

    expect(writeSpy).toHaveBeenCalledWith('status message\n');
  });

  it('writes a blank line when called with no arguments', () => {
    const writeSpy = vi
      .spyOn(process.stderr, 'write')
      .mockImplementation(() => true);

    writeStderr();

    expect(writeSpy).toHaveBeenCalledWith('\n');
  });
});

describe('TTY and interactivity helpers', () => {
  const origStdinTTY = process.stdin.isTTY;
  const origStdoutTTY = process.stdout.isTTY;
  const origStdoutColumns = process.stdout.columns;
  const origStderrTTY = process.stderr.isTTY;
  const origArgv = process.argv;

  afterEach(() => {
    Object.defineProperty(process.stdin, 'isTTY', {
      value: origStdinTTY,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(process.stdout, 'isTTY', {
      value: origStdoutTTY,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(process.stdout, 'columns', {
      value: origStdoutColumns,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(process.stderr, 'isTTY', {
      value: origStderrTTY,
      configurable: true,
      writable: true,
    });
    process.argv = origArgv;
  });

  it.each([
    [true, true],
    [false, false],
    [undefined, false],
  ])('isStdoutTTY maps process.stdout.isTTY=%s to %s', (tty, expected) => {
    Object.defineProperty(process.stdout, 'isTTY', {
      value: tty,
      configurable: true,
      writable: true,
    });

    expect(isStdoutTTY()).toBe(expected);
  });

  it.each([
    [120, 120],
    [0, undefined],
    [-1, undefined],
    [undefined, undefined],
  ])(
    'getStdoutColumns maps process.stdout.columns=%s to %s',
    (columns, expected) => {
      Object.defineProperty(process.stdout, 'columns', {
        value: columns,
        configurable: true,
        writable: true,
      });

      expect(getStdoutColumns()).toBe(expected);
    }
  );

  it.each([
    [true, true],
    [false, false],
    [undefined, false],
  ])('isStderrTTY maps process.stderr.isTTY=%s to %s', (tty, expected) => {
    Object.defineProperty(process.stderr, 'isTTY', {
      value: tty,
      configurable: true,
      writable: true,
    });

    expect(isStderrTTY()).toBe(expected);
  });

  it.each([
    {
      name: 'both stdin and stderr are TTY without --non-interactive',
      stdinTTY: true,
      stderrTTY: true,
      argv: ['node', 'genkit', 'flow', 'run'],
      expected: true,
    },
    {
      name: 'stdin is not a TTY',
      stdinTTY: undefined,
      stderrTTY: true,
      argv: ['node', 'genkit', 'flow', 'run'],
      expected: false,
    },
    {
      name: 'stderr is not a TTY',
      stdinTTY: true,
      stderrTTY: undefined,
      argv: ['node', 'genkit', 'flow', 'run'],
      expected: false,
    },
    {
      name: '--non-interactive is set',
      stdinTTY: true,
      stderrTTY: true,
      argv: ['node', 'genkit', '--non-interactive', 'flow', 'run'],
      expected: false,
    },
  ])(
    'isInteractive returns $expected when $name',
    ({ stdinTTY, stderrTTY, argv, expected }) => {
      Object.defineProperty(process.stdin, 'isTTY', {
        value: stdinTTY,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(process.stderr, 'isTTY', {
        value: stderrTTY,
        configurable: true,
        writable: true,
      });
      process.argv = argv;

      expect(isInteractive()).toBe(expected);
    }
  );
});

describe('flushStream', () => {
  const createNoopWritable = () =>
    new Writable({
      write(_chunk, _enc, cb) {
        cb();
      },
    });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('resolves immediately when stream is undefined', async () => {
    await expect(flushStream(undefined)).resolves.toBeUndefined();
  });

  it('resolves immediately without writing when stream is destroyed', async () => {
    const stream = createNoopWritable();
    stream.destroy();
    const writeSpy = vi.spyOn(stream, 'write');

    await flushStream(stream);

    expect(writeSpy).not.toHaveBeenCalled();
  });

  it('resolves immediately without writing when stream is ended', async () => {
    const stream = createNoopWritable();
    stream.end();
    const writeSpy = vi.spyOn(stream, 'write');

    await flushStream(stream);

    expect(writeSpy).not.toHaveBeenCalled();
  });

  it('waits for queued writes to finish before resolving', async () => {
    let finishWrite: (() => void) | undefined;
    const stream = new Writable({
      write(chunk: Buffer, _enc, cb) {
        if (chunk.length > 0) {
          finishWrite = cb;
        } else {
          cb();
        }
      },
    });

    stream.write('pending payload');
    let resolved = false;
    const promise = flushStream(stream).then(() => {
      resolved = true;
    });

    await Promise.resolve();
    expect(resolved).toBe(false);

    finishWrite?.();
    await promise;
    expect(resolved).toBe(true);
  });

  it('resolves cleanly when the stream emits an error (e.g. EPIPE)', async () => {
    const stream = new Writable({
      write() {
        // Hold the write open until error is emitted.
      },
    });
    stream.write('pending payload');

    const promise = flushStream(stream);
    stream.emit('error', Object.assign(new Error('EPIPE'), { code: 'EPIPE' }));

    await expect(promise).resolves.toBeUndefined();
  });

  it('absorbs Node nextTick error event after a queued write fails with EPIPE', async () => {
    const epipe = Object.assign(new Error('EPIPE'), { code: 'EPIPE' });
    let failWrite: ((err: Error) => void) | undefined;
    const stream = new Writable({
      write(_chunk, _enc, cb) {
        failWrite = cb;
      },
    });

    stream.write('pending payload');
    const promise = flushStream(stream);
    // Node invokes the queued write('', done) callback with epipe synchronously
    // and schedules stream.emit('error', epipe) on process.nextTick.
    failWrite?.(epipe);

    await expect(promise).resolves.toBeUndefined();
    // Yield a tick to verify the scheduled nextTick 'error' event does not crash.
    await new Promise((r) => setImmediate(r));
  });

  it('resolves cleanly when write throws synchronously', async () => {
    const stream = createNoopWritable();
    vi.spyOn(stream, 'write').mockImplementation(() => {
      throw new Error('stream closed');
    });

    await expect(flushStream(stream)).resolves.toBeUndefined();
  });
});

describe('flushStdio', () => {
  it('flushes > 64 KB piped stdout completely before process.exit()', async () => {
    const cliRoot = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)),
      '../..'
    );
    const outputModuleUrl = pathToFileURL(
      path.join(cliRoot, 'src/utils/output.ts')
    ).href;
    const payloadLength = 256 * 1024;
    const script = [
      `import { writeStdout, flushStdio } from ${JSON.stringify(outputModuleUrl)};`,
      `const payload = JSON.stringify({ data: 'x'.repeat(${payloadLength}) });`,
      'writeStdout(payload);',
      'await flushStdio();',
      'process.exit(0);',
    ].join('\n');

    const child = spawn(
      process.execPath,
      ['--input-type=module', '-e', script],
      {
        stdio: ['ignore', 'pipe', 'inherit'],
      }
    );
    const exitCodePromise = new Promise<number | null>((resolve) => {
      child.on('close', resolve);
    });

    // Delay draining stdout so the child fills the 64 KB OS pipe buffer and
    // must wait for backpressure to drain before process.exit(0).
    await new Promise((r) => setTimeout(r, 50));

    const chunks: Buffer[] = [];
    child.stdout.on('data', (chunk: Buffer) => chunks.push(chunk));
    const exitCode = await exitCodePromise;

    expect(exitCode).toBe(0);
    const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
      data: string;
    };
    expect(parsed.data).toHaveLength(payloadLength);
  });
});
