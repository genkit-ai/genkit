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

import {
  ANALYTICS_OPT_OUT_CONFIG_TAG,
  getUserSettings,
  logger,
  record,
  setUserSettings,
} from '@genkit-ai/tools-common/utils';
import { stripVTControlCharacters } from 'util';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { config } from '../../src/commands/config.js';
import * as output from '../../src/utils/output.js';

vi.mock('@genkit-ai/tools-common/utils', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('@genkit-ai/tools-common/utils')>();
  return {
    ...actual,
    getUserSettings: vi.fn(),
    setUserSettings: vi.fn(),
    record: vi.fn(() => Promise.resolve()),
  };
});

describe('config command', () => {
  let stdoutLines: string[];
  let stderrLines: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    stdoutLines = [];
    stderrLines = [];
    vi.spyOn(output, 'writeStdout').mockImplementation((text = '') => {
      stdoutLines.push(text);
    });
    vi.spyOn(output, 'writeStderr').mockImplementation((text = '') => {
      stderrLines.push(text);
    });
    vi.spyOn(logger, 'error').mockImplementation((() => {}) as any);
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  describe('config get', () => {
    it('writes a defined config value to stdout and nothing to stderr', async () => {
      vi.mocked(getUserSettings).mockReturnValue({
        [ANALYTICS_OPT_OUT_CONFIG_TAG]: true,
      });

      await config.parseAsync([
        'node',
        'config',
        'get',
        ANALYTICS_OPT_OUT_CONFIG_TAG,
      ]);

      expect(stdoutLines).toEqual(['true']);
      expect(stderrLines).toEqual([]);
      expect(process.exitCode).toBeUndefined();
    });

    it('writes (unset) to stderr and nothing to stdout when value is undefined', async () => {
      vi.mocked(getUserSettings).mockReturnValue({});

      await config.parseAsync([
        'node',
        'config',
        'get',
        ANALYTICS_OPT_OUT_CONFIG_TAG,
      ]);

      expect(stdoutLines).toEqual([]);
      expect(stderrLines.map(stripVTControlCharacters)).toEqual(['(unset)']);
      expect(process.exitCode).toBeUndefined();
    });

    it('logs an error and sets exitCode=1 for an unknown config tag', async () => {
      await config.parseAsync(['node', 'config', 'get', 'unknownTag']);

      expect(logger.error).toHaveBeenCalledWith(
        expect.stringContaining('Unknown config tag')
      );
      expect(stdoutLines).toEqual([]);
      expect(stderrLines).toEqual([]);
      expect(process.exitCode).toBe(1);
    });
  });

  describe('config set', () => {
    it('persists the parsed value and writes confirmation to stderr only', async () => {
      vi.mocked(getUserSettings).mockReturnValue({});

      await config.parseAsync([
        'node',
        'config',
        'set',
        ANALYTICS_OPT_OUT_CONFIG_TAG,
        'true',
      ]);

      expect(record).toHaveBeenCalledOnce();
      expect(setUserSettings).toHaveBeenCalledExactlyOnceWith({
        [ANALYTICS_OPT_OUT_CONFIG_TAG]: true,
      });
      expect(stdoutLines).toEqual([]);
      expect(stderrLines.map(stripVTControlCharacters)).toEqual([
        `Set "${ANALYTICS_OPT_OUT_CONFIG_TAG}" to "true".`,
      ]);
      expect(process.exitCode).toBeUndefined();
    });

    it('logs an error and sets exitCode=1 for an invalid value type', async () => {
      await config.parseAsync([
        'node',
        'config',
        'set',
        ANALYTICS_OPT_OUT_CONFIG_TAG,
        'not-a-bool',
      ]);

      expect(logger.error).toHaveBeenCalledWith(
        expect.stringContaining('Invalid type for')
      );
      expect(setUserSettings).not.toHaveBeenCalled();
      expect(stdoutLines).toEqual([]);
      expect(stderrLines).toEqual([]);
      expect(process.exitCode).toBe(1);
    });
  });
});
