/**
 * Copyright 2024 Google LLC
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

import * as clc from 'colorette';
import * as fs from 'fs';
import * as path from 'path';
import { format, stripVTControlCharacters } from 'util';

export const LOG_LEVELS = ['debug', 'info', 'warn', 'error'] as const;

export type LogLevel = (typeof LOG_LEVELS)[number];

const LEVEL_PRIORITY: Record<LogLevel, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
};

export function parseLogLevel(value?: string): LogLevel | undefined {
  const normalized = value?.trim().toLowerCase();
  if (normalized && (LOG_LEVELS as readonly string[]).includes(normalized)) {
    return normalized as LogLevel;
  }
  return undefined;
}

export function resolveInitialLogLevel(
  env: NodeJS.ProcessEnv = process.env,
  defaultLevel: LogLevel = 'info'
): LogLevel {
  return (
    parseLogLevel(env.GENKIT_LOG_LEVEL) ?? (env.DEBUG ? 'debug' : defaultLevel)
  );
}

let debugFilePath: string | undefined;

export function debugToFile(dirPath?: string | null) {
  if (dirPath === null) {
    debugFilePath = undefined;
    return;
  }
  debugFilePath = dirPath
    ? path.join(dirPath, 'genkit-debug.log')
    : 'genkit-debug.log';
  logger.level = 'debug';
}

function shouldLog(currentLevel: string, targetLevel: LogLevel): boolean {
  const parsed = parseLogLevel(currentLevel) ?? 'info';
  return LEVEL_PRIORITY[parsed] <= LEVEL_PRIORITY[targetLevel];
}

function formatArgs(args: unknown[]): string {
  if (args.length === 1 && typeof args[0] === 'string') {
    return args[0];
  }
  return format(...args);
}

function formatLine(level: LogLevel, message: string): string {
  let label = level.charAt(0).toUpperCase() + level.slice(1);
  if (level === 'error') {
    label = clc.red(label);
  } else if (level === 'warn') {
    label = clc.yellow(label);
  }

  return `${clc.bold(label)}: ${message}`;
}

function emit(level: LogLevel, args: unknown[]): void {
  if (!shouldLog(logger.level, level)) {
    return;
  }

  const message = formatArgs(args);
  process.stderr.write(`${formatLine(level, message)}\n`);

  if (debugFilePath) {
    try {
      const record = JSON.stringify({
        level,
        message: stripVTControlCharacters(message),
        timestamp: new Date().toISOString(),
      });
      fs.appendFileSync(debugFilePath, `${record}\n`);
    } catch {
      // Ignore file-sink errors so logging never crashes the CLI.
    }
  }
}

export interface Logger {
  level: LogLevel;
  debug(...args: unknown[]): void;
  info(...args: unknown[]): void;
  warn(...args: unknown[]): void;
  error(...args: unknown[]): void;
}

export const logger: Logger = {
  level: resolveInitialLogLevel(),
  debug(...args: unknown[]) {
    emit('debug', args);
  },
  info(...args: unknown[]) {
    emit('info', args);
  },
  warn(...args: unknown[]) {
    emit('warn', args);
  },
  error(...args: unknown[]) {
    emit('error', args);
  },
};
