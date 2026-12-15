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
import { agentRun } from '../../../src/commands/agent/run.js';
import { runWithManager } from '../../../src/utils/manager-utils.js';
import * as output from '../../../src/utils/output.js';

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

describe('agent run command', () => {
  let mockManager: { runAction: ReturnType<typeof vi.fn> };
  let origArgv: string[];

  beforeEach(() => {
    vi.clearAllMocks();
    origArgv = process.argv;
    process.argv = ['node', 'genkit', 'agent', 'run'];
    process.exitCode = undefined;
    agentRun
      .exitOverride()
      .configureOutput({ writeOut: () => {}, writeErr: () => {} });
    agentRun.args = [];
    agentRun.setOptionValue('prompt', undefined);
    agentRun.setOptionValue('sessionId', undefined);
    agentRun.setOptionValue('snapshotId', undefined);
    agentRun.setOptionValue('state', undefined);
    agentRun.setOptionValue('stream', false);
    agentRun.setOptionValue('output', undefined);
    agentRun.setOptionValue('context', undefined);
    agentRun.setOptionValue('json', undefined);
    agentRun.setOptionValue('fields', undefined);
    agentRun.setOptionValue('experimentalAuth', undefined);

    mockManager = { runAction: vi.fn() };
    vi.mocked(findProjectRoot).mockResolvedValue('/mock/project/root');
    vi.mocked(runWithManager).mockImplementation(async (_root, action) => {
      await action(mockManager as unknown as BaseRuntimeManager);
    });
    vi.spyOn(output, 'writeStdout').mockImplementation(() => {});
    vi.spyOn(output, 'writeStderr').mockImplementation(() => {});
  });

  afterEach(() => {
    process.argv = origArgv;
    process.exitCode = undefined;
    vi.restoreAllMocks();
  });

  it('builds an AgentInput user message from --prompt and passes session init', async () => {
    mockManager.runAction.mockResolvedValue({
      result: {
        sessionId: 'sess_1',
        result: { message: { role: 'model', content: [{ text: 'Done' }] } },
      },
      telemetry: { traceId: 'trace-agent-1' },
    });

    await agentRun.parseAsync([
      'node',
      'run',
      'supportAgent',
      '--prompt',
      'Check my order',
      '--session-id',
      'sess_1',
      '--snapshot-id',
      'snap_0',
      '--json',
      '--fields',
      'result,traceId',
    ]);

    expect(mockManager.runAction).toHaveBeenCalledWith(
      {
        key: '/agent/supportAgent',
        input: {
          message: { role: 'user', content: [{ text: 'Check my order' }] },
        },
        init: { sessionId: 'sess_1', snapshotId: 'snap_0' },
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      expect.objectContaining({
        waitForActionKeys: ['/agent/supportAgent'],
      })
    );
    expect(output.writeStdout).toHaveBeenCalledExactlyOnceWith(
      JSON.stringify(
        {
          result: {
            sessionId: 'sess_1',
            result: {
              message: { role: 'model', content: [{ text: 'Done' }] },
            },
          },
          traceId: 'trace-agent-1',
        },
        undefined,
        2
      )
    );
  });

  it('accepts raw JSON AgentInput payloads without --prompt', async () => {
    mockManager.runAction.mockResolvedValue({
      result: { finishReason: 'stop' },
      telemetry: { traceId: 'trace-agent-2' },
    });

    await agentRun.parseAsync([
      'node',
      'run',
      'supportAgent',
      '{"message":{"role":"user","content":[{"text":"Hi"}]}}',
    ]);

    expect(mockManager.runAction).toHaveBeenCalledWith(
      {
        key: '/agent/supportAgent',
        input: { message: { role: 'user', content: [{ text: 'Hi' }] } },
        init: {},
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
  });

  it('rejects specifying both [data] and --prompt before starting manager', async () => {
    await agentRun.parseAsync([
      'node',
      'run',
      'supportAgent',
      '{"message":{"role":"user","content":[{"text":"Hi"}]}}',
      '--prompt',
      'Hello',
    ]);

    expect(logger.error).toHaveBeenCalledWith(
      'Cannot specify both [data] and --prompt <text>.'
    );
    expect(process.exitCode).toBe(1);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('allows --prompt with -- <command...> without treating runtime command as [data]', async () => {
    mockManager.runAction.mockResolvedValue({ result: { ok: true } });
    const args = ['supportAgent', '--prompt', 'Hello', '--', 'npm', 'start'];
    process.argv = ['node', 'genkit', 'agent', 'run', ...args];

    await agentRun.parseAsync(['node', 'run', ...args]);

    expect(mockManager.runAction).toHaveBeenCalledWith(
      {
        key: '/agent/supportAgent',
        input: { message: { role: 'user', content: [{ text: 'Hello' }] } },
        init: {},
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
    expect(runWithManager).toHaveBeenCalledWith(
      '/mock/project/root',
      expect.any(Function),
      expect.objectContaining({
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/agent/supportAgent'],
      })
    );
  });

  it('rejects specifying both [data] and --prompt before -- <command...>', async () => {
    const args = [
      'supportAgent',
      '{"a":1}',
      '--prompt',
      'Hello',
      '--',
      'npm',
      'start',
    ];
    process.argv = ['node', 'genkit', 'agent', 'run', ...args];

    await agentRun.parseAsync(['node', 'run', ...args]);

    expect(logger.error).toHaveBeenCalledWith(
      'Cannot specify both [data] and --prompt <text>.'
    );
    expect(process.exitCode).toBe(1);
    expect(runWithManager).not.toHaveBeenCalled();
  });

  it('forwards parsed --state JSON in init for client-managed agents', async () => {
    mockManager.runAction.mockResolvedValue({
      result: { finishReason: 'stop' },
    });
    const stateJson = JSON.stringify({
      messages: [{ role: 'user', content: [{ text: 'First turn' }] }],
      data: { units: 'metric' },
    });

    await agentRun.parseAsync([
      'node',
      'run',
      'weatherAgentStateless',
      '--prompt',
      'Follow up',
      '--state',
      stateJson,
    ]);

    expect(mockManager.runAction).toHaveBeenCalledWith(
      {
        key: '/agent/weatherAgentStateless',
        input: {
          message: { role: 'user', content: [{ text: 'Follow up' }] },
        },
        init: {
          state: {
            messages: [{ role: 'user', content: [{ text: 'First turn' }] }],
            data: { units: 'metric' },
          },
        },
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
  });

  it('defaults input to an empty object when neither --prompt nor [data] is given', async () => {
    mockManager.runAction.mockResolvedValue({
      result: { finishReason: 'stop' },
    });

    await agentRun.parseAsync([
      'node',
      'run',
      'supportAgent',
      '--session-id',
      'sess_1',
    ]);

    expect(mockManager.runAction).toHaveBeenCalledWith(
      {
        key: '/agent/supportAgent',
        input: {},
        init: { sessionId: 'sess_1' },
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
  });
});
