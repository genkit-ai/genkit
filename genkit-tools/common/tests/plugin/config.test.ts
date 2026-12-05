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

import { afterEach, describe, expect, it, vi } from 'vitest';
import { parseToolsConfig } from '../../src/plugin/config.js';
import { logger } from '../../src/utils/logger.js';

describe('parseToolsConfig', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('returns parsed config without warnings when no legacy evaluators field is present', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});

    const parsed = parseToolsConfig({
      builder: { cmd: 'npm run build' },
    });

    expect(parsed).toEqual({
      builder: { cmd: 'npm run build' },
    });
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('strips legacy evaluators field with a targeted warning while preserving valid config', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});

    const parsed = parseToolsConfig({
      evaluators: [{ actionRef: '/flow/foo', extractors: { input: 'step' } }],
      builder: { cmd: 'npm run build' },
    });

    expect(parsed).toEqual({
      builder: { cmd: 'npm run build' },
    });
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(warnSpy.mock.calls[0][0]).toContain(
      "The 'evaluators' field in genkit-tools.conf.js is no longer supported"
    );
  });

  it('returns null and warns on other unknown keys', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});

    const parsed = parseToolsConfig({
      unknownKey: true,
    });

    expect(parsed).toBeNull();
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(warnSpy.mock.calls[0][0]).toContain('Malformed tools schema');
  });
});
