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

import * as fsSync from 'fs';
import * as fs from 'fs/promises';
import * as path from 'path';
import type { Runtime } from '../manager/types.js';
import { isConnectionRefusedError } from './errors.js';
import { logger } from './logger.js';

export interface DevToolsInfo {
  /** URL of the dev tools server. */
  url: string;
  /** Timestamp of when the dev tools server was started. */
  timestamp: string;
}

/**
 * Finds the project root by walking up the directory tree looking for a file
 * that marks the root of a supported runtime's project (for example
 * `package.json` for JS or `pubspec.yaml` for Dart).
 */
export async function findProjectRoot(): Promise<string> {
  const projectMarkers = [
    'package.json',
    'go.mod',
    'pyproject.toml',
    'requirements.txt',
    'pom.xml',
    'build.gradle',
    'build.gradle.kts',
    'pubspec.yaml',
  ];

  let currentDir = process.cwd();
  while (currentDir !== path.parse(currentDir).root) {
    const results = await Promise.all(
      projectMarkers.map((file) => markerExists(path.join(currentDir, file)))
    );
    if (results.some((found) => found)) {
      return currentDir;
    }
    currentDir = path.dirname(currentDir);
  }
  return process.cwd();
}

/**
 * Checks whether a marker file exists. Returns `true` if it exists, `false`
 * if it definitively does not (ENOENT/ENOTDIR). Transient filesystem errors
 * (for example EMFILE/ENFILE under heavy parallel load on CI) are retried a
 * few times so we don't mistakenly conclude that a marker is missing and walk
 * past the real project root.
 */
async function markerExists(filePath: string): Promise<boolean> {
  for (let attempt = 0; ; attempt++) {
    try {
      await fs.access(filePath);
      return true;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      // Definitive "not here" answers — no point retrying.
      if (code === 'ENOENT' || code === 'ENOTDIR' || code === 'EACCES') {
        return false;
      }
      // Transient error (e.g. EMFILE/ENFILE/EAGAIN): retry a few times before
      // giving up and treating the marker as absent.
      if (attempt >= 5) {
        return false;
      }
      await new Promise((resolve) => setTimeout(resolve, 20 * (attempt + 1)));
    }
  }
}

/**
 * Finds the Genkit hidden directory containing runtime state files.
 */
export async function findRuntimesDir(projectRoot: string): Promise<string> {
  return path.join(projectRoot, '.genkit', 'runtimes');
}

/**
 * Finds the Genkit hidden directory containing server (UI server, telemetry server, etc) state files.
 */
export async function findServersDir(projectRoot: string): Promise<string> {
  return path.join(projectRoot, '.genkit', 'servers');
}

/**
 * Extract project name (i.e. basename of the project root folder) from the
 * path to a runtime file.
 *
 * e.g.) /path/to/<basename>/.genkit/runtimes/123.json returns <basename>.
 *
 * @param filePath path to a runtime file
 * @returns project name
 */
export function projectNameFromGenkitFilePath(filePath: string): string {
  const parts = filePath.split(path.sep);
  const basePath = parts
    .slice(
      0,
      Math.max(
        parts.findIndex((value) => value === '.genkit'),
        0
      )
    )
    .join('/');
  return basePath === '' ? 'unknown' : path.basename(basePath);
}

/**
 * Maps a filename to a Genkit SDK runtime if it is a recognized marker file.
 */
function matchRuntimeMarker(file: string, isFile: boolean): Runtime {
  if (!isFile) return undefined;
  if (path.extname(file) === '.go' || file === 'go.mod') {
    return 'go';
  }
  if (file === 'pyproject.toml' || file === 'requirements.txt') {
    return 'python';
  }
  if (file === 'pubspec.yaml') {
    return 'dart';
  }
  if (
    file === 'pom.xml' ||
    file === 'build.gradle' ||
    file === 'build.gradle.kts'
  ) {
    return 'java';
  }
  return undefined;
}

/**
 * Detects what runtime is used in the current directory.
 * @returns Runtime of the project directory.
 */
export async function detectRuntime(directory: string): Promise<Runtime> {
  try {
    const entries = await fs.readdir(directory, { withFileTypes: true });
    for (const entry of entries) {
      const runtime = matchRuntimeMarker(entry.name, entry.isFile());
      if (runtime) return runtime;
    }
    await fs.access(path.join(directory, 'package.json'));
    return 'nodejs';
  } catch {
    return undefined;
  }
}

/**
 * Synchronously detects what runtime is used in the current directory.
 * @returns Runtime of the project directory.
 */
export function detectRuntimeSync(directory: string): Runtime {
  try {
    const entries = fsSync.readdirSync(directory, { withFileTypes: true });
    for (const entry of entries) {
      const runtime = matchRuntimeMarker(entry.name, entry.isFile());
      if (runtime) return runtime;
    }
    fsSync.accessSync(path.join(directory, 'package.json'));
    return 'nodejs';
  } catch {
    return undefined;
  }
}

/**
 * Checks the health of a server with a /api/__health endpoint.
 */
export async function checkServerHealth(
  url: string,
  id?: string
): Promise<boolean> {
  try {
    const response = await fetch(`${url}/api/__health${id ? `?id=${id}` : ''}`);
    return response.status === 200;
  } catch (error) {
    if (isConnectionRefusedError(error)) {
      return false;
    }
  }
  return true;
}

export async function retriable<T>(
  fn: () => Promise<T>,
  opts: { maxRetries?: number; delayMs?: number }
): Promise<T> {
  const maxRetries = opts.maxRetries ?? 3;
  const delayMs = opts.delayMs ?? 0;

  let attempt = 0;
  while (true) {
    try {
      return await fn();
    } catch (e) {
      if (attempt >= maxRetries - 1) {
        throw e;
      }
      if (delayMs > 0) {
        await new Promise((r) => setTimeout(r, delayMs));
      }
    }
    attempt++;
  }
}

/**
 * Type guard that checks whether a value is a non-null, non-array object record.
 */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Checks if the provided data is a valid dev tools server state file.
 */
export function isValidDevToolsInfo(data: unknown): data is DevToolsInfo {
  return (
    isRecord(data) &&
    typeof data.url === 'string' &&
    typeof data.timestamp === 'string'
  );
}

/**
 * Writes the toolsInfo file to the project root
 */
export async function writeToolsInfoFile(url: string, projectRoot: string) {
  const serversDir = await findServersDir(projectRoot);
  const toolsJsonPath = path.join(serversDir, `tools-${process.pid}.json`);
  try {
    const serverInfo: DevToolsInfo = {
      url,
      timestamp: new Date().toISOString(),
    };
    await fs.mkdir(serversDir, { recursive: true });
    await fs.writeFile(toolsJsonPath, JSON.stringify(serverInfo, null, 2));
    logger.debug(`Tools Info file written: ${toolsJsonPath}`);
  } catch (error) {
    logger.error('Error writing tools config', error);
  }
}

/**
 * Removes the toolsInfo file.
 */
export async function removeToolsInfoFile(
  fileName: string,
  projectRoot: string
) {
  try {
    const serversDir = await findServersDir(projectRoot);
    const filePath = path.join(serversDir, fileName);
    await fs.unlink(filePath);
    logger.debug(`Removed unhealthy toolsInfo file ${fileName} from manager.`);
  } catch (error) {
    logger.debug(`Failed to delete toolsInfo file: ${String(error)}`);
  }
}

/**
 * Writes the telemetry server info file to the project root.
 *
 * Mirrors {@link writeToolsInfoFile} but uses a `telemetry-` filename prefix
 * so a running telemetry server (started by `genkit start` or any telemetry
 * producer) can be discovered and reused by telemetry-consumer commands
 * (e.g. `genkit trace list`, `genkit log list`) instead of starting a second
 * server against the same `.genkit/` directory.
 */
export async function writeTelemetryServerInfoFile(
  url: string,
  projectRoot: string
) {
  const serversDir = await findServersDir(projectRoot);
  const telemetryJsonPath = path.join(
    serversDir,
    `telemetry-${process.pid}.json`
  );
  try {
    const serverInfo: DevToolsInfo = {
      url,
      timestamp: new Date().toISOString(),
    };
    await fs.mkdir(serversDir, { recursive: true });
    await fs.writeFile(telemetryJsonPath, JSON.stringify(serverInfo, null, 2));
    logger.debug(`Telemetry Info file written: ${telemetryJsonPath}`);
  } catch (error) {
    logger.error('Error writing telemetry server config', error);
  }
}

/**
 * Removes a telemetry server info file.
 *
 * Mirrors {@link removeToolsInfoFile} but is scoped to `telemetry-*.json`
 * discovery files.
 */
export async function removeTelemetryServerInfoFile(
  fileName: string,
  projectRoot: string
) {
  try {
    const serversDir = await findServersDir(projectRoot);
    const filePath = path.join(serversDir, fileName);
    await fs.unlink(filePath);
    logger.debug(
      `Removed unhealthy telemetry server info file ${fileName} from manager.`
    );
  } catch (error) {
    logger.debug(
      `Failed to delete telemetry server info file: ${String(error)}`
    );
  }
}

/**
 * Scans `.genkit/servers/` for any `telemetry-*.json` discovery files for the
 * given project root, health-checks each via `/api/__health`, removes stale
 * files, and returns the URL of the first healthy one. Returns `undefined`
 * when no healthy telemetry server is currently advertised.
 *
 * This is the discovery half of the "reuse a running telemetry server"
 * behavior: producers write a `telemetry-<pid>.json` when they start, and
 * consumers scan this directory before allocating a fresh port.
 */
export async function findRunningTelemetryServer(
  projectRoot: string
): Promise<string | undefined> {
  let serversDir: string;
  try {
    serversDir = await findServersDir(projectRoot);
  } catch {
    return undefined;
  }
  let entries: string[];
  try {
    entries = await fs.readdir(serversDir);
  } catch {
    // Directory may not exist yet (no telemetry server has ever started in
    // this project). Treat as "nothing to discover".
    return undefined;
  }
  for (const fileName of entries) {
    if (!fileName.startsWith('telemetry-') || !fileName.endsWith('.json')) {
      continue;
    }
    const filePath = path.join(serversDir, fileName);
    try {
      const raw = await fs.readFile(filePath, 'utf-8');
      const parsed: unknown = JSON.parse(raw);
      if (!isValidDevToolsInfo(parsed)) {
        continue;
      }
      if (await checkServerHealth(parsed.url)) {
        return parsed.url;
      }
      logger.debug('Found an unhealthy telemetry server info file', fileName);
      await removeTelemetryServerInfoFile(fileName, projectRoot);
    } catch {
      // Skip unreadable / malformed files; let the next caller retry.
      continue;
    }
  }
  return undefined;
}

/** Formats a byte count into a compact human-readable size (e.g. `72 B`, `13.4 KB`, `2.5 MB`). */
export function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${bytes} B`;
}

const IDENTIFIER_KEY_PATTERN = /^(?:id|.*(?:Id|_id))$/;

function isIdentifierKey(key: string): boolean {
  return IDENTIFIER_KEY_PATTERN.test(key);
}

/** Options for {@link sanitizeBase64DataUrls}. */
export interface SanitizeBase64Options {
  /** Called whenever a base64 data URL or base64-like string is replaced with an `<omitted: ...>` marker. */
  onOmitted?: () => void;
  /**
   * Optional predicate for object keys whose string values should be preserved
   * verbatim. Defaults to skipping `id`, `*Id`, and `*_id` keys so long
   * base64-shaped identifiers are not rewritten into placeholders.
   */
  skipKey?: (key: string) => boolean;
}

/**
 * Sanitizes base64 data URLs (e.g. `data:image/png;base64,...`) in strings or nested objects
 * by replacing inline data with compact `<omitted: ...>` markers, unless `keepBase64` is true.
 */
export function sanitizeBase64DataUrls(
  val: unknown,
  keepBase64: boolean = false,
  options?: SanitizeBase64Options
): unknown {
  if (typeof val === 'string') {
    if (!keepBase64) {
      const result = val.replace(
        /data:([a-zA-Z0-9-]+\/[a-zA-Z0-9-+.]+);base64,([A-Za-z0-9+/=]+)/g,
        (_match, mime, b64) => {
          const approxBytes = Math.round((b64.length * 3) / 4);
          options?.onOmitted?.();
          return `data:${mime};base64,<omitted: ${formatByteSize(approxBytes)}>`;
        }
      );

      // Heuristic for generic base64 data.
      if (result.length > 80 && /^[A-Za-z0-9+/=]+$/.test(result)) {
        const approxBytes = Math.round((result.length * 3) / 4);
        options?.onOmitted?.();
        return `${result.substring(0, 15)}... <omitted: ${formatByteSize(approxBytes)}>`;
      }
      return result;
    }
    return val;
  }
  if (Array.isArray(val)) {
    return val.map((item) => sanitizeBase64DataUrls(item, keepBase64, options));
  }
  if (val && typeof val === 'object') {
    const shouldSkipKey = options?.skipKey ?? isIdentifierKey;
    const res: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(val)) {
      res[k] =
        typeof v === 'string' && shouldSkipKey(k)
          ? v
          : sanitizeBase64DataUrls(v, keepBase64, options);
    }
    return res;
  }
  return val;
}

/**
 * Safely parses stringified JSON payloads if valid JSON, then sanitizes base64 data URLs.
 */
export function parseAndSanitizeJson(
  val: unknown,
  keepBase64: boolean = false,
  options?: SanitizeBase64Options
): unknown {
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (
      (trimmed.startsWith('{') && trimmed.endsWith('}')) ||
      (trimmed.startsWith('[') && trimmed.endsWith(']'))
    ) {
      try {
        const parsed = JSON.parse(trimmed);
        return sanitizeBase64DataUrls(parsed, keepBase64, options);
      } catch {
        // Not valid JSON
      }
    }
  }
  return sanitizeBase64DataUrls(val, keepBase64, options);
}

/** Formats a start and end timestamp into a human-readable duration string (e.g. "12ms" or "0.50ms"). */
export function formatDuration(startTime?: number, endTime?: number): string {
  if (startTime !== undefined && endTime !== undefined) {
    const ms = Math.max(0, endTime - startTime);
    return `${ms < 1 ? ms.toFixed(2) : Math.round(ms)}ms`;
  }
  return '';
}
