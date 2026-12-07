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
import { EventEmitter } from 'node:events';
import * as path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  flushStream,
  isInteractive,
  isStderrTTY,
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
  const origStderrTTY = process.stderr.isTTY;
  const origArgv = process.argv;

  afterEach(() => {
    Object.defineProperty(process.stdin, 'isTTY', {
      value: origStdinTTY,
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
      argv: ['node', 'genkit', 'flow:run'],
      expected: true,
    },
    {
      name: 'stdin is not a TTY',
      stdinTTY: undefined,
      stderrTTY: true,
      argv: ['node', 'genkit', 'flow:run'],
      expected: false,
    },
    {
      name: 'stderr is not a TTY',
      stdinTTY: true,
      stderrTTY: undefined,
      argv: ['node', 'genkit', 'flow:run'],
      expected: false,
    },
    {
      name: '--non-interactive is set',
      stdinTTY: true,
      stderrTTY: true,
      argv: ['node', 'genkit', '--non-interactive', 'flow:run'],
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
  it('resolves immediately when stream is undefined, destroyed, or ended', async () => {
    const writeSpy = vi.fn();
    const destroyed = Object.assign(new EventEmitter(), {
      destroyed: true,
      write: writeSpy,
    });
    const ended = Object.assign(new EventEmitter(), {
      writableEnded: true,
      write: writeSpy,
    });

    await flushStream(undefined);
    await flushStream(destroyed);
    await flushStream(ended);

    expect(writeSpy).not.toHaveBeenCalled();
  });

  it('waits for queued writes to invoke the flush callback', async () => {
    let flushCallback: (() => void) | undefined;
    const stream = Object.assign(new EventEmitter(), {
      write: (_chunk: string, cb?: () => void) => {
        flushCallback = cb;
        return false;
      },
    });

    let resolved = false;
    const promise = flushStream(stream).then(() => {
      resolved = true;
    });

    await Promise.resolve();
    expect(resolved).toBe(false);

    flushCallback?.();
    await promise;
    expect(resolved).toBe(true);
  });

  it('resolves cleanly when the stream emits an error (e.g. EPIPE)', async () => {
    const stream = Object.assign(new EventEmitter(), {
      write: () => false,
    });

    const promise = flushStream(stream);
    stream.emit('error', Object.assign(new Error('EPIPE'), { code: 'EPIPE' }));

    await expect(promise).resolves.toBeUndefined();
  });

  it('absorbs a subsequent error event after write invokes callback with EPIPE', async () => {
    const epipe = Object.assign(new Error('EPIPE'), { code: 'EPIPE' });
    const stream = Object.assign(new EventEmitter(), {
      write: (_chunk: string, cb?: (err?: Error | null) => void) => {
        cb?.(epipe);
        return false;
      },
    });

    await expect(flushStream(stream)).resolves.toBeUndefined();
    expect(() => stream.emit('error', epipe)).not.toThrow();
  });

  it('resolves cleanly when write throws synchronously', async () => {
    const stream = Object.assign(new EventEmitter(), {
      write: () => {
        throw new Error('stream closed');
      },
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
