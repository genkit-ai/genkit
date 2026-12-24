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

import { describe, expect, it } from 'vitest';
import { modelView } from '../../../src/commands/model/view.js';
import { formatActionDetail } from '../../../src/utils/action-cli.js';
import { makeLargeSchema, makeModelAction } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('model view command', () => {
  it('displays model metadata, capabilities, versions, and config schema', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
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

    await cli.run(['googleai/gemini-4-hydrogen']);

    expect(cli.stdout).toEqual([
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
      ),
    ]);
  });

  it('omits Label when identical to Description and omits generic input/output schemas in text mode', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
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

    await cli.run(['googleai/gemini-4-hydrogen']);

    expect(cli.stdout).toEqual([
      formatActionDetail(
        {
          key: '/model/googleai/gemini-4-hydrogen',
          type: 'model',
          name: 'googleai/gemini-4-hydrogen',
          description: 'Gemini 4 Hydrogen',
        },
        [{ label: 'Capabilities', value: 'multiturn' }]
      ),
    ]);
  });

  it('preserves non-model metadata keys under Metadata while omitting duplicated model block', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        { label: 'Gemini 4 Hydrogen' },
        { metadata: { custom: 'value' } }
      ),
    });

    await cli.run(['googleai/gemini-4-hydrogen']);

    expect(cli.stdout).toEqual([
      formatActionDetail(
        {
          key: '/model/googleai/gemini-4-hydrogen',
          type: 'model',
          name: 'googleai/gemini-4-hydrogen',
          metadata: { custom: 'value' },
        },
        [{ label: 'Label', value: 'Gemini 4 Hydrogen' }]
      ),
    ]);
  });

  it('supports --json with --fields projection', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          supports: { multiturn: true },
          customOptions: { type: 'object' },
        }
      ),
    });

    await cli.run([
      'googleai/gemini-4-hydrogen',
      '--json',
      '--fields',
      'name,supports,configSchema',
    ]);

    expect(cli.json()).toEqual({
      name: 'googleai/gemini-4-hydrogen',
      supports: { multiturn: true },
      configSchema: { type: 'object' },
    });
  });

  it('logs an error and sets exitCode=1 when model is not found', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['googleai/missing']);

    expect(cli.errors).toEqual(["Model 'googleai/missing' not found."]);
    expect(cli.exitCode).toBe(1);
    expect(cli.stdout).toHaveLength(0);
  });

  it('resolves background models by short name', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
      '/background-model/googleai/veo-2.0': makeModelAction(
        'googleai/veo-2.0',
        {
          label: 'Veo 2.0',
          supports: { longRunning: true, media: true },
        },
        { background: true }
      ),
    });

    await cli.run(['googleai/veo-2.0', '--json', '--fields', 'key,type,name']);

    expect(cli.json()).toEqual({
      key: '/background-model/googleai/veo-2.0',
      type: 'background-model',
      name: 'googleai/veo-2.0',
    });
  });

  it('resolves background models by explicit /background-model/ key', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
      '/background-model/googleai/veo-2.0': makeModelAction(
        'googleai/veo-2.0',
        {
          label: 'Veo 2.0',
          supports: { longRunning: true, media: true },
        },
        { background: true }
      ),
    });

    await cli.run(['/background-model/googleai/veo-2.0']);

    expect(cli.stdout).toEqual([
      formatActionDetail(
        {
          key: '/background-model/googleai/veo-2.0',
          type: 'background-model',
          name: 'googleai/veo-2.0',
        },
        [
          { label: 'Label', value: 'Veo 2.0' },
          { label: 'Capabilities', value: 'longRunning,media' },
        ]
      ),
    ]);
  });

  it('forwards -- <command...> with waitForAnyActionKey to runWithManager', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen'
      ),
    });

    await cli.run(['googleai/gemini-4-hydrogen', '--', 'uv', 'run', 'main.py']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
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
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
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

    await cli.run(['googleai/gemini-4-hydrogen', '--json']);

    expect(cli.json()).toEqual({
      key: '/model/googleai/gemini-4-hydrogen',
      type: 'model',
      name: 'googleai/gemini-4-hydrogen',
      metadata: { custom: 'value' },
      label: 'Gemini 4 Hydrogen',
      supports: { multiturn: true },
      configSchema: { type: 'object' },
      omittedFields: ['inputSchema'],
    });
  });

  it('summarizes oversized configSchema in default plain-text output', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          customOptions: makeLargeSchema(5000, 'temperature'),
        }
      ),
    });

    await cli.run(['googleai/gemini-4-hydrogen']);

    expect(cli.stdoutText).toMatch(
      /<omitted: .+ — properties: temperature; use --full or --json --fields configSchema>/
    );
    expect(cli.stdoutText).not.toContain('x'.repeat(50));
  });

  it('prints oversized configSchema in full when --full is passed', async () => {
    const cli = setupCliCommand(modelView);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          customOptions: makeLargeSchema(5000, 'temperature'),
        }
      ),
    });

    await cli.run(['googleai/gemini-4-hydrogen', '--full']);

    expect(cli.stdoutText).toContain('x'.repeat(50));
    expect(cli.stdoutText).not.toContain('<omitted:');
  });
});
