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

import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { toolsPackage } from '../../src/utils/package.js';

describe('configstore', () => {
  const originalXdgConfigHome = process.env.XDG_CONFIG_HOME;

  beforeEach(() => {
    vi.resetModules();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    if (originalXdgConfigHome === undefined) {
      delete process.env.XDG_CONFIG_HOME;
    } else {
      process.env.XDG_CONFIG_HOME = originalXdgConfigHome;
    }
  });

  it('uses XDG_CONFIG_HOME when set', async () => {
    const customConfigHome = path.join(os.tmpdir(), 'genkit-xdg-config-test');
    process.env.XDG_CONFIG_HOME = customConfigHome;

    const { configstore } = await import('../../src/utils/configstore.js');

    expect(configstore.path).toBe(
      path.join(customConfigHome, 'configstore', `${toolsPackage.name}.json`)
    );
  });

  it('falls back to ~/.config/configstore/<package>.json when XDG_CONFIG_HOME is unset', async () => {
    delete process.env.XDG_CONFIG_HOME;

    const { configstore } = await import('../../src/utils/configstore.js');

    expect(configstore.path).toBe(
      path.join(
        os.homedir(),
        '.config',
        'configstore',
        `${toolsPackage.name}.json`
      )
    );
  });
});
