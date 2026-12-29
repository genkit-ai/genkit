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

import * as clc from 'colorette';
import { describe, expect, it } from 'vitest';
import { agentRun } from '../../../src/commands/agent/run.js';
import {
  MOCK_PROJECT_ROOT,
  setupCliCommand,
} from '../../fixtures/cli-command.js';

describe('agent run command', () => {
  it('builds an AgentInput user message from --prompt and passes session init', async () => {
    const cli = setupCliCommand(agentRun);
    cli.manager.runAction.mockResolvedValue({
      result: {
        sessionId: 'sess_1',
        result: { message: { role: 'model', content: [{ text: 'Done' }] } },
      },
      telemetry: { traceId: 'trace-agent-1' },
    });

    await cli.run([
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

    expect(cli.manager.runAction).toHaveBeenCalledWith(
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
    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      expect.objectContaining({
        waitForActionKeys: ['/agent/supportAgent'],
      })
    );
    expect(cli.json()).toEqual({
      result: {
        sessionId: 'sess_1',
        result: {
          message: { role: 'model', content: [{ text: 'Done' }] },
        },
      },
      traceId: 'trace-agent-1',
    });
  });

  it('accepts raw JSON AgentInput payloads without --prompt', async () => {
    const cli = setupCliCommand(agentRun);
    cli.manager.runAction.mockResolvedValue({
      result: { finishReason: 'stop' },
      telemetry: { traceId: 'trace-agent-2' },
    });

    await cli.run([
      'supportAgent',
      '{"message":{"role":"user","content":[{"text":"Hi"}]}}',
    ]);

    expect(cli.manager.runAction).toHaveBeenCalledWith(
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
    const cli = setupCliCommand(agentRun);
    await cli.run([
      'supportAgent',
      '{"message":{"role":"user","content":[{"text":"Hi"}]}}',
      '--prompt',
      'Hello',
    ]);

    expect(cli.errors).toEqual([
      'Cannot specify both [data] and --prompt <text>.',
    ]);
    expect(cli.exitCode).toBe(1);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('allows --prompt with -- <command...> without treating runtime command as [data]', async () => {
    const cli = setupCliCommand(agentRun);
    cli.manager.runAction.mockResolvedValue({ result: { ok: true } });

    await cli.run(['supportAgent', '--prompt', 'Hello', '--', 'npm', 'start']);

    expect(cli.manager.runAction).toHaveBeenCalledWith(
      {
        key: '/agent/supportAgent',
        input: { message: { role: 'user', content: [{ text: 'Hello' }] } },
        init: {},
        context: undefined,
      },
      undefined,
      expect.any(Function)
    );
    expect(cli.runWithManager).toHaveBeenCalledWith(
      MOCK_PROJECT_ROOT,
      expect.any(Function),
      expect.objectContaining({
        runtimeCommand: ['npm', 'start'],
        waitForActionKeys: ['/agent/supportAgent'],
      })
    );
  });

  it('rejects specifying both [data] and --prompt before -- <command...>', async () => {
    const cli = setupCliCommand(agentRun);
    await cli.run([
      'supportAgent',
      '{"a":1}',
      '--prompt',
      'Hello',
      '--',
      'npm',
      'start',
    ]);

    expect(cli.errors).toEqual([
      'Cannot specify both [data] and --prompt <text>.',
    ]);
    expect(cli.exitCode).toBe(1);
    expect(cli.runWithManager).not.toHaveBeenCalled();
  });

  it('forwards parsed --state JSON in init for client-managed agents', async () => {
    const cli = setupCliCommand(agentRun);
    cli.manager.runAction.mockResolvedValue({
      result: { finishReason: 'stop' },
    });
    const stateJson = JSON.stringify({
      messages: [{ role: 'user', content: [{ text: 'First turn' }] }],
      data: { units: 'metric' },
    });

    await cli.run([
      'weatherAgentStateless',
      '--prompt',
      'Follow up',
      '--state',
      stateJson,
    ]);

    expect(cli.manager.runAction).toHaveBeenCalledWith(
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
    const cli = setupCliCommand(agentRun);
    cli.manager.runAction.mockResolvedValue({
      result: { finishReason: 'stop' },
    });

    await cli.run(['supportAgent', '--session-id', 'sess_1']);

    expect(cli.manager.runAction).toHaveBeenCalledWith(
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

  it('formats AgentOutput cleanly in default human-readable mode', async () => {
    const cli = setupCliCommand(agentRun);
    cli.manager.runAction.mockResolvedValue({
      result: {
        sessionId: 'sess_1',
        snapshotId: 'snap_1',
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [
            { reasoning: 'hidden reasoning' },
            { text: 'Hello from agent!' },
          ],
        },
        state: {
          messages: [
            { role: 'user', content: [{ text: 'Hi' }] },
            { role: 'model', content: [{ text: 'Hello from agent!' }] },
          ],
        },
      },
      telemetry: { traceId: 'trace-human-1' },
    });

    await cli.run(['supportAgent', '--prompt', 'Hi']);

    expect(cli.stdout).toEqual(['Hello from agent!']);
    expect(cli.stderr).toEqual([
      '',
      'Client state omitted (2 messages); pass --json or --output <file> to capture it for follow-up turns.',
      `${clc.cyan('Session ID:')} sess_1`,
      `${clc.cyan('Snapshot ID:')} snap_1`,
      `${clc.cyan('Finish Reason:')} stop`,
      `${clc.cyan('Trace ID:')} trace-human-1`,
    ]);
    expect(cli.exitCode).toBeUndefined();
  });

  it('prints raw AgentOutput JSON in text mode when --full is specified', async () => {
    const cli = setupCliCommand(agentRun);
    const rawOutput = {
      sessionId: 'sess_1',
      finishReason: 'stop',
      message: {
        role: 'model',
        content: [{ reasoning: 'kept' }, { text: 'Hello!' }],
      },
    };
    cli.manager.runAction.mockResolvedValue({
      result: rawOutput,
      telemetry: { traceId: 'trace-full-1' },
    });

    await cli.run(['supportAgent', '--prompt', 'Hi', '--full']);

    expect(cli.stdout).toEqual([JSON.stringify(rawOutput, undefined, '  ')]);
    expect(cli.stderr).toEqual([
      clc.green('Result:'),
      `${clc.cyan('Trace ID:')} trace-full-1`,
    ]);
  });

  it.each([
    { name: 'default text mode', extraArgs: [] },
    { name: '--full mode', extraArgs: ['--full'] },
    { name: '--json mode', extraArgs: ['--json'] },
  ])(
    'sets exitCode 1 when finishReason is failed in $name',
    async ({ extraArgs }) => {
      const cli = setupCliCommand(agentRun);
      cli.manager.runAction.mockResolvedValue({
        result: {
          sessionId: 'sess_fail',
          finishReason: 'failed',
          error: { status: 'INTERNAL', message: 'Model failed' },
        },
        telemetry: { traceId: 'trace-fail' },
      });

      await cli.run(['supportAgent', '--prompt', 'Hi', ...extraArgs]);

      expect(cli.exitCode).toBe(1);
    }
  );
});
