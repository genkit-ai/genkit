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

import { stripVTControlCharacters } from 'node:util';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const {
  mockLogger,
  mockNotifyAnalyticsIfFirstRun,
  mockRecord,
  mockFindProjectRoot,
  mockDetectRuntime,
  mockShowUpdateNotification,
  mockStartMcpServer,
  mockWarnIfLegacyGenkitContext,
  mockLoadDocs,
  mockGetDevEnvVars,
  mockStartDevProcessManager,
} = vi.hoisted(() => ({
  mockLogger: {
    level: 'info',
    debug: vi.fn(),
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  },
  mockNotifyAnalyticsIfFirstRun: vi.fn(() => Promise.resolve()),
  mockRecord: vi.fn(() => Promise.resolve()),
  mockFindProjectRoot: vi.fn(() => Promise.resolve('/mock/root')),
  mockDetectRuntime: vi.fn(() => Promise.resolve('nodejs')),
  mockShowUpdateNotification: vi.fn(() => Promise.resolve()),
  mockStartMcpServer: vi.fn(() => Promise.resolve()),
  mockWarnIfLegacyGenkitContext: vi.fn(() => Promise.resolve()),
  mockLoadDocs: vi.fn(() => Promise.resolve({})),
  mockGetDevEnvVars: vi.fn(() =>
    Promise.resolve({
      envVars: { GENKIT_ENV: 'dev' },
      telemetryServerUrl: 'http://127.0.0.1:4033',
    })
  ),
  mockStartDevProcessManager: vi.fn(() =>
    Promise.resolve({
      manager: {},
      processPromise: Promise.resolve(),
    })
  ),
}));

vi.mock('@genkit-ai/tools-common/utils', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('@genkit-ai/tools-common/utils')>();
  return {
    ...actual,
    notifyAnalyticsIfFirstRun: mockNotifyAnalyticsIfFirstRun,
    record: mockRecord,
    findProjectRoot: mockFindProjectRoot,
    detectRuntime: mockDetectRuntime,
    logger: mockLogger,
  };
});

vi.mock('../src/utils/updates.js', () => ({
  showUpdateNotification: mockShowUpdateNotification,
}));

vi.mock('../src/mcp/server.js', () => ({
  startMcpServer: mockStartMcpServer,
}));

vi.mock('../src/utils/legacy-context-warning.js', () => ({
  warnIfLegacyGenkitContext: mockWarnIfLegacyGenkitContext,
}));

vi.mock('../src/utils/docs.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/utils/docs.js')>();
  return {
    ...actual,
    loadDocs: mockLoadDocs,
  };
});

vi.mock('../src/utils/manager-utils.js', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('../src/utils/manager-utils.js')>();
  return {
    ...actual,
    getDevEnvVars: mockGetDevEnvVars,
    startDevProcessManager: mockStartDevProcessManager,
  };
});

async function runAndCaptureStderr(run: () => Promise<void>, argv: string[]) {
  let stderr = '';
  vi.spyOn(process.stderr, 'write').mockImplementation((chunk) => {
    stderr += String(chunk);
    return true;
  });
  const exitSpy = vi.spyOn(process, 'exit').mockImplementation(() => {
    throw new Error('process.exit');
  });
  process.argv = argv;

  await expect(run()).rejects.toThrow('process.exit');
  return { stderr, exitSpy };
}

describe('startCLI', () => {
  const originalArgv = process.argv;
  const origLogLevelEnv = process.env.GENKIT_LOG_LEVEL;
  const origDebugEnv = process.env.DEBUG;
  const origStdinTTY = process.stdin.isTTY;
  const origStderrTTY = process.stderr.isTTY;
  let startCLI: typeof import('../src/cli.js').startCLI;

  beforeEach(async () => {
    vi.resetModules();
    vi.clearAllMocks();
    mockLogger.level = 'info';
    delete process.env.GENKIT_LOG_LEVEL;
    delete process.env.DEBUG;
    Object.defineProperty(process.stdin, 'isTTY', {
      value: true,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(process.stderr, 'isTTY', {
      value: true,
      configurable: true,
      writable: true,
    });
    vi.spyOn(process.stderr, 'write').mockImplementation(() => true);
    vi.spyOn(process.stdout, 'write').mockImplementation(() => true);
    const actualCommander =
      await vi.importActual<typeof import('commander')>('commander');
    vi.doMock('commander', () => ({
      ...actualCommander,
      program: new actualCommander.Command(),
    }));
    ({ startCLI } = await import('../src/cli.js'));
  });

  afterEach(() => {
    process.argv = originalArgv;
    if (origLogLevelEnv === undefined) {
      delete process.env.GENKIT_LOG_LEVEL;
    } else {
      process.env.GENKIT_LOG_LEVEL = origLogLevelEnv;
    }
    if (origDebugEnv === undefined) {
      delete process.env.DEBUG;
    } else {
      process.env.DEBUG = origDebugEnv;
    }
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
    vi.restoreAllMocks();
  });

  it('skips first-run analytics prompt and update notification for mcp command', async () => {
    process.argv = ['node', 'genkit', 'mcp'];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).not.toHaveBeenCalled();
    expect(mockShowUpdateNotification).not.toHaveBeenCalled();
    expect(mockStartMcpServer).toHaveBeenCalled();
  });

  it('skips update notification when global options precede mcp command', async () => {
    process.argv = ['node', 'genkit', '--non-interactive', 'mcp'];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).not.toHaveBeenCalled();
    expect(mockShowUpdateNotification).not.toHaveBeenCalled();
    expect(mockStartMcpServer).toHaveBeenCalled();
  });

  it('runs first-run analytics prompt and update notification for standard commands', async () => {
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).toHaveBeenCalledOnce();
    expect(mockShowUpdateNotification).toHaveBeenCalledOnce();
    expect(mockLoadDocs).toHaveBeenCalledOnce();
    expect(mockRecord).toHaveBeenCalledWith(
      expect.objectContaining({
        stickyParameters: expect.objectContaining({ command: 'docs list' }),
      })
    );
  });

  it('passes the detected projectRuntime to notifyAnalyticsIfFirstRun', async () => {
    mockDetectRuntime.mockResolvedValueOnce('go');
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).toHaveBeenCalledExactlyOnceWith('go');
  });

  it('skips first-run analytics prompt and legacy context warning for config subcommands', async () => {
    process.argv = ['node', 'genkit', 'config', 'get', 'analyticsOptOut'];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).not.toHaveBeenCalled();
    expect(mockWarnIfLegacyGenkitContext).not.toHaveBeenCalled();
    expect(mockRecord).toHaveBeenCalledWith(
      expect.objectContaining({
        stickyParameters: expect.objectContaining({ command: 'config get' }),
      })
    );
  });

  it('skips first-run analytics prompt and update notification when --non-interactive is set', async () => {
    process.argv = [
      'node',
      'genkit',
      '--non-interactive',
      'docs',
      'list',
      'js',
    ];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).not.toHaveBeenCalled();
    expect(mockShowUpdateNotification).not.toHaveBeenCalled();
    expect(mockLoadDocs).toHaveBeenCalledOnce();
  });

  it('skips first-run analytics prompt when stdin is not a TTY', async () => {
    Object.defineProperty(process.stdin, 'isTTY', {
      value: undefined,
      configurable: true,
      writable: true,
    });
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).not.toHaveBeenCalled();
    expect(mockShowUpdateNotification).toHaveBeenCalledOnce();
    expect(mockWarnIfLegacyGenkitContext).toHaveBeenCalledOnce();
  });

  it('skips first-run analytics prompt, legacy context warning, and update notification when stderr is not a TTY', async () => {
    Object.defineProperty(process.stderr, 'isTTY', {
      value: undefined,
      configurable: true,
      writable: true,
    });
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockNotifyAnalyticsIfFirstRun).not.toHaveBeenCalled();
    expect(mockShowUpdateNotification).not.toHaveBeenCalled();
    expect(mockWarnIfLegacyGenkitContext).not.toHaveBeenCalled();
  });

  it('sets logger.level from --log-level flag on non-start commands', async () => {
    process.argv = [
      'node',
      'genkit',
      '--log-level',
      'info',
      'docs',
      'list',
      'js',
    ];

    await startCLI();

    expect(mockLogger.level).toBe('info');
  });

  it('sets logger.level from --log-level flag on start command', async () => {
    process.argv = [
      'node',
      'genkit',
      '--log-level',
      'warn',
      'start',
      '--noui',
      '--',
      'node',
      'app.js',
    ];

    await startCLI();

    expect(mockLogger.level).toBe('warn');
  });

  it('sets logger.level from GENKIT_LOG_LEVEL environment variable', async () => {
    process.env.GENKIT_LOG_LEVEL = 'INFO';
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockLogger.level).toBe('info');
  });

  it('prefers --log-level flag over GENKIT_LOG_LEVEL environment variable', async () => {
    process.env.GENKIT_LOG_LEVEL = 'debug';
    process.argv = [
      'node',
      'genkit',
      '--log-level',
      'error',
      'docs',
      'list',
      'js',
    ];

    await startCLI();

    expect(mockLogger.level).toBe('error');
  });

  it('applies --log-level before startup update notifications run', async () => {
    let levelDuringStartup: string | undefined;
    mockShowUpdateNotification.mockImplementationOnce(async () => {
      levelDuringStartup = mockLogger.level;
    });
    process.argv = [
      'node',
      'genkit',
      '--log-level',
      'error',
      'docs',
      'list',
      'js',
    ];

    await startCLI();

    expect(levelDuringStartup).toBe('error');
  });

  it('defaults logger.level to warn for non-start commands when neither --log-level nor env vars are set', async () => {
    mockLogger.level = 'info';
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockLogger.level).toBe('warn');
  });

  it('defaults logger.level to info for start command when neither --log-level nor env vars are set', async () => {
    mockLogger.level = 'warn';
    process.argv = [
      'node',
      'genkit',
      'start',
      '--noui',
      '--',
      'node',
      'app.js',
    ];

    await startCLI();

    expect(mockLogger.level).toBe('info');
  });

  it('falls back to DEBUG when GENKIT_LOG_LEVEL is empty', async () => {
    process.env.GENKIT_LOG_LEVEL = '';
    process.env.DEBUG = '1';
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockLogger.level).toBe('debug');
  });

  it('falls back to command default when GENKIT_LOG_LEVEL is unrecognized', async () => {
    process.env.GENKIT_LOG_LEVEL = 'WARN+1';
    process.argv = ['node', 'genkit', 'docs', 'list', 'js'];

    await startCLI();

    expect(mockLogger.level).toBe('warn');
  });

  it.each([
    { name: '--help', argv: ['node', 'genkit', '--help'] },
    { name: '-h', argv: ['node', 'genkit', '-h'] },
    { name: 'help', argv: ['node', 'genkit', 'help'] },
    { name: '--version', argv: ['node', 'genkit', '--version'] },
    { name: '-V', argv: ['node', 'genkit', '-V'] },
    { name: 'unknown command', argv: ['node', 'genkit', 'unknown-cmd'] },
  ])('skips update notification on $name', async ({ argv }) => {
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(() => {
      throw new Error('process.exit');
    });
    process.argv = argv;

    await expect(startCLI()).rejects.toThrow('process.exit');

    expect(exitSpy).toHaveBeenCalled();
    expect(mockShowUpdateNotification).not.toHaveBeenCalled();
  });

  it('skips update notification when --no-update-notification is set', async () => {
    process.argv = [
      'node',
      'genkit',
      '--no-update-notification',
      'docs',
      'list',
      'js',
    ];

    await startCLI();

    expect(mockShowUpdateNotification).not.toHaveBeenCalled();
    expect(mockLoadDocs).toHaveBeenCalledOnce();
  });

  it('exits 1 with scoped unknown-command output on unknown root commands', async () => {
    const { stderr, exitSpy } = await runAndCaptureStderr(startCLI, [
      'node',
      'genkit',
      'unknown-cmd',
    ]);

    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(stderr).toContain("unknown command 'unknown-cmd' for 'genkit'");
  });

  it('exits 1 with scoped unknown-command output on unknown subcommands', async () => {
    const { stderr, exitSpy } = await runAndCaptureStderr(startCLI, [
      'node',
      'genkit',
      'config',
      'bogus',
    ]);

    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(stderr).toContain("unknown command 'bogus' for 'genkit config'");
  });

  it('prints a migration hint on stderr for retired 1.x colon commands', async () => {
    const { stderr, exitSpy } = await runAndCaptureStderr(startCLI, [
      'node',
      'genkit',
      'trace:get',
      'abc',
    ]);

    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(stderr).toContain(
      "'trace:get' has been renamed. Use 'genkit trace view' instead."
    );
  });

  it('prints a removal hint on stderr for removed 1.x batch commands', async () => {
    const { stderr, exitSpy } = await runAndCaptureStderr(startCLI, [
      'node',
      'genkit',
      'flow:batchRun',
      'myFlow',
    ]);

    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(stderr).toContain(
      "'flow:batchRun' has been removed. Run 'genkit flow run <flowName> [data]' in a loop instead."
    );
  });

  it('renders grouped help with CORE COMMANDS, OBSERVABILITY COMMANDS, ADDITIONAL COMMANDS, EXAMPLES, JSON OUTPUT, and LEARN MORE on --help', async () => {
    let stdout = '';
    vi.spyOn(process.stdout, 'write').mockImplementation((chunk) => {
      stdout += String(chunk);
      return true;
    });
    vi.spyOn(process, 'exit').mockImplementation(() => {
      throw new Error('process.exit');
    });
    process.argv = ['node', 'genkit', '--help'];

    await expect(startCLI()).rejects.toThrow('process.exit');

    const lines = stripVTControlCharacters(stdout).split('\n');
    const extractSectionLines = (heading: string): string[] => {
      const startIdx = lines.indexOf(heading);
      if (startIdx === -1) return [];
      const endIdx = lines.indexOf('', startIdx + 1);
      return lines.slice(startIdx + 1, endIdx === -1 ? undefined : endIdx);
    };
    const extractCommands = (heading: string): string[] =>
      extractSectionLines(heading)
        .map((line) => /^ {2}(\S+)/.exec(line)?.[1])
        .filter((name): name is string => name !== undefined);
    const examples = extractSectionLines('EXAMPLES').map((line) => line.trim());
    expect({
      tagline: lines[0],
      headings: lines.filter((line) => /^[A-Z][A-Z ]+$/.test(line)),
      coreCommands: extractCommands('CORE COMMANDS'),
      observabilityCommands: extractCommands('OBSERVABILITY COMMANDS'),
      additionalCommands: extractCommands('ADDITIONAL COMMANDS'),
      examples,
      hasDocsLink: stdout.includes('https://genkit.dev/docs/devtools/'),
      showsHidden: stdout.includes('dev:test-model'),
      showsImplicitHelp: /^ {2}help\b/m.test(stdout),
    }).toEqual({
      tagline:
        'Build, test, and inspect Genkit AI applications from the command line.',
      headings: [
        'USAGE',
        'CORE COMMANDS',
        'OBSERVABILITY COMMANDS',
        'ADDITIONAL COMMANDS',
        'FLAGS',
        'EXAMPLES',
        'JSON OUTPUT',
        'LEARN MORE',
      ],
      coreCommands: ['action', 'agent', 'flow', 'model', 'start'],
      observabilityCommands: ['log', 'trace', 'trajectory'],
      additionalCommands: ['config', 'docs', 'mcp'],
      examples: [
        '$ genkit start -- npm run dev',
        `$ genkit flow run myFlow '{"topic": "pizza"}' -- npm run dev`,
        '$ genkit trace list --limit 10',
        '$ genkit docs search "streaming flows"',
      ],
      hasDocsLink: true,
      showsHidden: false,
      showsImplicitHelp: false,
    });
  });

  it('keeps dev:test-model invocable as a hidden command', async () => {
    let stdout = '';
    vi.spyOn(process.stdout, 'write').mockImplementation((chunk) => {
      stdout += String(chunk);
      return true;
    });
    vi.spyOn(process, 'exit').mockImplementation(() => {
      throw new Error('process.exit');
    });
    process.argv = ['node', 'genkit', 'dev:test-model', '--help'];

    await expect(startCLI()).rejects.toThrow('process.exit');

    expect(stdout).toContain('genkit dev:test-model [flags]');
  });
});
