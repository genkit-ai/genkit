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

import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { modelView } from '../../../src/commands/model/view.js';
import { formatActionDetail } from '../../../src/utils/action-cli.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';
import { makeLargeSchema, makeModelAction } from '../../fixtures/actions.js';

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
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'model', 'view'];
    process.exitCode = undefined;
    modelView
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    modelView.args = [];
    modelView.setOptionValue('json', undefined);
    modelView.setOptionValue('fields', undefined);
    modelView.setOptionValue('full', undefined);
    modelView.setOptionValue('experimentalAuth', undefined);

    mockManager = { listActions: vi.fn() };
    vi.mocked(findProjectRoot).mockResolvedValue('/mock/project/root');
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action(mockManager as unknown as BaseRuntimeManager);
    });
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
  });

  afterEach(() => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('displays model metadata, capabilities, versions, and config schema', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          label: 'Gemini 4 Hydrogen',
          stage: 'stable',
          versions: ['gemini-4-hydrogen-001'],
          supports: { multiturn: true, tools: true },
          customOptions: {
            type: 'object',
            properties: { temperature: { type: 'number' } },
          },
        }
      ),
    });

    await modelView.parseAsync(['node', 'view', 'googleai/gemini-4-hydrogen']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      formatActionDetail(
        {
          key: '/model/googleai/gemini-4-hydrogen',
          type: 'model',
          name: 'googleai/gemini-4-hydrogen',
        },
        [
          { label: 'Label', value: 'Gemini 4 Hydrogen' },
          { label: 'Stage', value: 'stable' },
          { label: 'Versions', value: 'gemini-4-hydrogen-001' },
          { label: 'Capabilities', value: 'multiturn,tools' },
          {
            label: 'Config Schema',
            value: JSON.stringify(
              {
                type: 'object',
                properties: { temperature: { type: 'number' } },
              },
              undefined,
              2
            ),
            multiline: true,
          },
        ]
      )
    );
  });

  it('omits Label when identical to Description and omits generic input/output schemas in text mode', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': {
        ...makeModelAction('googleai/gemini-4-hydrogen', {
          label: 'Gemini 4 Hydrogen',
          supports: { multiturn: true },
        }),
        description: 'Gemini 4 Hydrogen',
        inputSchema: { type: 'object', properties: { messages: {} } },
        outputSchema: { type: 'object', properties: { candidates: {} } },
      },
    });

    await modelView.parseAsync(['node', 'view', 'googleai/gemini-4-hydrogen']);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      formatActionDetail(
        {
          key: '/model/googleai/gemini-4-hydrogen',
          type: 'model',
          name: 'googleai/gemini-4-hydrogen',
          description: 'Gemini 4 Hydrogen',
        },
        [{ label: 'Capabilities', value: 'multiturn' }]
      )
    );
  });

  it('preserves non-model metadata keys under Metadata while omitting duplicated model block', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        { label: 'Gemini 4 Hydrogen' },
        { metadata: { custom: 'value' } }
      ),
    });

    await modelView.parseAsync(['node', 'view', 'googleai/gemini-4-hydrogen']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(rendered).toContain('Metadata:');
    expect(rendered).toContain('"custom": "value"');
    expect(rendered).not.toContain('"model":');
  });

  it('supports --json with --fields projection', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          supports: { multiturn: true },
          customOptions: { type: 'object' },
        }
      ),
    });

    await modelView.parseAsync([
      'node',
      'view',
      'googleai/gemini-4-hydrogen',
      '--json',
      '--fields',
      'name,supports,configSchema',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          name: 'googleai/gemini-4-hydrogen',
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

  it('resolves background models by short name', async () => {
    mockManager.listActions.mockResolvedValue({
      '/background-model/googleai/veo-2.0': makeModelAction(
        'googleai/veo-2.0',
        {
          label: 'Veo 2.0',
          supports: { longRunning: true, media: true },
        },
        { background: true }
      ),
    });

    await modelView.parseAsync([
      'node',
      'view',
      'googleai/veo-2.0',
      '--json',
      '--fields',
      'key,type,name',
    ]);
    expect(output.writeStdout).toHaveBeenCalledWith(
      JSON.stringify(
        {
          key: '/background-model/googleai/veo-2.0',
          type: 'background-model',
          name: 'googleai/veo-2.0',
        },
        undefined,
        2
      )
    );
  });

  it('resolves background models by explicit /background-model/ key', async () => {
    mockManager.listActions.mockResolvedValue({
      '/background-model/googleai/veo-2.0': makeModelAction(
        'googleai/veo-2.0',
        {
          label: 'Veo 2.0',
          supports: { longRunning: true, media: true },
        },
        { background: true }
      ),
    });

    await modelView.parseAsync([
      'node',
      'view',
      '/background-model/googleai/veo-2.0',
    ]);
    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0] ?? '';
    expect(rendered).toContain('/background-model/googleai/veo-2.0');
    expect(rendered).toContain('background-model');
    expect(rendered).toContain('Veo 2.0');
  });

  it('forwards -- <command...> with waitForAnyActionKey to runWithManager', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen'
      ),
    });
    const args = ['googleai/gemini-4-hydrogen', '--', 'uv', 'run', 'main.py'];
    process.argv = ['node', 'genkit', 'model', 'view', ...args];
    await modelView.parseAsync(['node', 'view', ...args]);
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      {
        runtimeCommand: ['uv', 'run', 'main.py'],
        waitForAnyActionKey: [
          '/model/googleai/gemini-4-hydrogen',
          '/background-model/googleai/gemini-4-hydrogen',
        ],
        auth: undefined,
        telemetry: false,
      }
    );
  });

  it('deduplicates metadata.model and omits oversized schemas in default --json output', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': {
        ...makeModelAction(
          'googleai/gemini-4-hydrogen',
          {
            label: 'Gemini 4 Hydrogen',
            supports: { multiturn: true },
            customOptions: { type: 'object' },
          },
          { metadata: { custom: 'value' } }
        ),
        inputSchema: makeLargeSchema(),
      },
    });

    await modelView.parseAsync([
      'node',
      'view',
      'googleai/gemini-4-hydrogen',
      '--json',
    ]);

    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          key: '/model/googleai/gemini-4-hydrogen',
          type: 'model',
          name: 'googleai/gemini-4-hydrogen',
          metadata: { custom: 'value' },
          label: 'Gemini 4 Hydrogen',
          supports: { multiturn: true },
          configSchema: { type: 'object' },
          omittedFields: ['inputSchema'],
        },
        undefined,
        2
      )
    );
  });

  it('summarizes oversized configSchema in default plain-text output', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          customOptions: makeLargeSchema(5000, 'temperature'),
        }
      ),
    });

    await modelView.parseAsync(['node', 'view', 'googleai/gemini-4-hydrogen']);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0];
    expect(rendered).toMatch(
      /<omitted: .+ — properties: temperature; use --full or --json --fields configSchema>/
    );
    expect(rendered).not.toContain('x'.repeat(50));
  });

  it('prints oversized configSchema in full in plain-text output when --full is passed', async () => {
    mockManager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          customOptions: makeLargeSchema(5000, 'temperature'),
        }
      ),
    });

    await modelView.parseAsync([
      'node',
      'view',
      'googleai/gemini-4-hydrogen',
      '--full',
    ]);

    const rendered = vi.mocked(output.writeStdout).mock.calls[0]?.[0];
    expect(rendered).toContain('x'.repeat(50));
    expect(rendered).not.toContain('<omitted:');
  });
});
