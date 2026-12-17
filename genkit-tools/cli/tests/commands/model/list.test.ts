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
import { modelList } from '../../../src/commands/model/list.js';
import { formatTable } from '../../../src/utils/output-format.js';
import { makeAction, makeModelAction } from '../../fixtures/actions.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('model list command', () => {
  it('lists registered models and background models with their capabilities in a table', async () => {
    const cli = setupCliCommand(modelList);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          label: 'Gemini 4 Hydrogen',
          stage: 'featured',
          supports: { multiturn: true, tools: true, media: true },
        }
      ),
      '/background-model/googleai/veo-2.0': makeModelAction(
        'googleai/veo-2.0',
        {
          label: 'Veo 2.0',
          supports: { longRunning: true, media: true },
        },
        { background: true }
      ),
      '/flow/myFlow': makeAction({ key: '/flow/myFlow', name: 'myFlow' }),
    });

    await cli.run();

    expect(cli.stdout).toEqual([
      formatTable(
        ['NAME', 'STAGE', 'CAPABILITIES'],
        [
          ['googleai/gemini-4-hydrogen', 'featured', 'multiturn,tools,media'],
          ['googleai/veo-2.0', '-', 'longRunning,media'],
        ]
      ),
    ]);
    expect(cli.stderr).toEqual([
      expect.stringContaining('genkit model view <name>'),
    ]);
  });

  it('supports --json with --fields projection', async () => {
    const cli = setupCliCommand(modelList);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          label: 'Gemini 4 Hydrogen',
          supports: { multiturn: true },
        }
      ),
    });

    await cli.run(['--json', '--fields', 'name,label,supports']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        [
          {
            name: 'googleai/gemini-4-hydrogen',
            label: 'Gemini 4 Hydrogen',
            supports: { multiturn: true },
          },
        ],
        undefined,
        2
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('outputs full model summaries and omits absent optional fields when --json is set', async () => {
    const cli = setupCliCommand(modelList);
    cli.manager.listActions.mockResolvedValue({
      '/model/googleai/gemini-4-hydrogen': makeModelAction(
        'googleai/gemini-4-hydrogen',
        {
          label: 'Gemini 4 Hydrogen',
          stage: 'stable',
          supports: { multiturn: true },
          versions: ['gemini-4-hydrogen-001'],
        }
      ),
      '/background-model/googleai/veo-2.0': makeModelAction(
        'googleai/veo-2.0',
        undefined,
        { background: true }
      ),
    });

    await cli.run(['--json']);

    expect(cli.stdout).toEqual([
      JSON.stringify(
        [
          {
            key: '/model/googleai/gemini-4-hydrogen',
            type: 'model',
            name: 'googleai/gemini-4-hydrogen',
            label: 'Gemini 4 Hydrogen',
            stage: 'stable',
            supports: { multiturn: true },
            versions: ['gemini-4-hydrogen-001'],
          },
          {
            key: '/background-model/googleai/veo-2.0',
            type: 'background-model',
            name: 'googleai/veo-2.0',
          },
        ],
        undefined,
        2
      ),
    ]);
    expect(cli.stderr).toHaveLength(0);
  });

  it('writes an empty-state message to stderr when no models exist', async () => {
    const cli = setupCliCommand(modelList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run();

    expect(cli.stderr).toEqual(['No models found.']);
    expect(cli.stdout).toHaveLength(0);
  });

  it('writes an empty JSON array when --json is set and no models exist', async () => {
    const cli = setupCliCommand(modelList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['--json']);

    expect(cli.stdout).toEqual(['[]']);
    expect(cli.stderr).toHaveLength(0);
  });

  it('forwards -- <command...> to runWithManager', async () => {
    const cli = setupCliCommand(modelList);
    cli.manager.listActions.mockResolvedValue({});

    await cli.run(['--json', '--', 'npm', 'start']);

    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      { runtimeCommand: ['npm', 'start'], auth: undefined, telemetry: false }
    );
  });
});
