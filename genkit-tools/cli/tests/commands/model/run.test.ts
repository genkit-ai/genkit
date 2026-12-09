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

import { findProjectRoot } from '@genkit-ai/tools-common/utils';
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
  type Mock,
} from 'vitest';
import { modelRun } from '../../../src/commands/model/run.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';

vi.mock('@genkit-ai/tools-common/utils', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('@genkit-ai/tools-common/utils')>();
  return {
    ...actual,
    findProjectRoot: vi.fn(),
  };
});
vi.mock('../../../src/utils/manager-utils.js');

describe('model run command', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.exitCode = undefined;
    (findProjectRoot as Mock<any>).mockResolvedValue('/mock/project/root');
    modelRun.args = [];
    modelRun.setOptionValue('stream', false);
    modelRun.setOptionValue('batch', undefined);
    modelRun.setOptionValue('label', undefined);
    modelRun.setOptionValue('output', undefined);
    modelRun.setOptionValue('context', undefined);
    modelRun.setOptionValue('json', undefined);
    modelRun.setOptionValue('fields', undefined);
    modelRun.setOptionValue('experimentalAuth', undefined);
  });

  afterEach(() => {
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('resolves model name to /model/<name> and runs via shared runner', async () => {
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
    const runAction = vi.fn().mockResolvedValue({
      result: { message: { role: 'model', content: [{ text: 'Hi!' }] } },
      telemetry: { traceId: 'trace-model-1' },
    });
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action({ runAction } as any);
    });

    await modelRun.parseAsync([
      'node',
      'run',
      'googleai/gemini-2.5-flash',
      '{"messages":[{"role":"user","content":[{"text":"Hello"}]}]}',
      '--json',
      '--fields',
      'result,traceId',
    ]);

    expect(runAction).toHaveBeenCalledWith(
      {
        key: '/model/googleai/gemini-2.5-flash',
        input: {
          messages: [{ role: 'user', content: [{ text: 'Hello' }] }],
        },
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      expect.objectContaining({
        waitForActionKeys: ['/model/googleai/gemini-2.5-flash'],
      })
    );
    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          result: { message: { role: 'model', content: [{ text: 'Hi!' }] } },
          traceId: 'trace-model-1',
        },
        undefined,
        2
      )
    );
  });
});
