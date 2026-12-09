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

import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type Mock,
} from 'vitest';
import { modelView } from '../../../src/commands/model/view.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';
import { makeAction } from '../../fixtures/actions.js';

vi.mock('@genkit-ai/tools-common/utils', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('@genkit-ai/tools-common/utils')>();
  return {
    ...actual,
    findProjectRoot: vi.fn(),
    logger: {
      debug: vi.fn(),
      info: vi.fn(),
      warn: vi.fn(),
      error: vi.fn(),
    },
  };
});
vi.mock('../../../src/utils/manager-utils.js');

describe('model view command', () => {
  let mockManager: { listActions: ReturnType<typeof vi.fn> };

  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    modelView.setOptionValue('json', undefined);
    modelView.setOptionValue('fields', undefined);

    mockManager = { listActions: vi.fn() };
    (findProjectRoot as Mock<any>).mockResolvedValue('/mock/project/root');
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action(mockManager as any);
    });
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('displays model metadata, capabilities, versions, and config schema', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-2.5-flash': makeAction({
        key: '/model/googleai/gemini-2.5-flash',
        name: 'googleai/gemini-2.5-flash',
        metadata: {
          model: {
            label: 'Gemini 2.5 Flash',
            stage: 'stable',
            versions: ['gemini-2.5-flash-001'],
            supports: { multiturn: true, tools: true },
            customOptions: {
              type: 'object',
              properties: { temperature: { type: 'number' } },
            },
          },
        },
      }),
    });

    await modelView.parseAsync(['node', 'view', 'googleai/gemini-2.5-flash']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(rendered).toContain('/model/googleai/gemini-2.5-flash');
    expect(rendered).toContain('Gemini 2.5 Flash');
    expect(rendered).toContain('stable');
    expect(rendered).toContain('gemini-2.5-flash-001');
    expect(rendered).toContain('multiturn, tools');
    expect(rendered).toContain('Config Schema:');
    expect(rendered).toContain('temperature');
  });

  it('supports --json with --fields projection', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-2.5-flash': makeAction({
        key: '/model/googleai/gemini-2.5-flash',
        name: 'googleai/gemini-2.5-flash',
        metadata: {
          model: {
            supports: { multiturn: true },
            customOptions: { type: 'object' },
          },
        },
      }),
    });

    await modelView.parseAsync([
      'node',
      'view',
      'googleai/gemini-2.5-flash',
      '--json',
      '--fields',
      'name,supports,configSchema',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          name: 'googleai/gemini-2.5-flash',
          supports: { multiturn: true },
          configSchema: { type: 'object' },
        },
        undefined,
        2
      )
    );
  });

  it('logs an error and sets exitCode=1 when model is not found', async () => {
    mockManager.listActions.mockResolvedValue({});

    await modelView.parseAsync(['node', 'view', 'googleai/missing']);

    expect(logger.error).toHaveBeenCalledWith(
      "Model 'googleai/missing' not found."
    );
    expect(process.exitCode).toBe(1);
    expect(output.writeStdout).not.toHaveBeenCalled();
  });
});
