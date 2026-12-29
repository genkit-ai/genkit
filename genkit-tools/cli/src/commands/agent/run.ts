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

import { logger } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import {
  addActionRunOptions,
  executeActionRun,
  parseRuntimeCommandArgs,
  type ActionRunOptions,
} from '../../utils/action-cli.js';
import {
  ACTION_RUN_JSON_FIELDS,
  resolveActionKey,
} from '../../utils/actions.js';
import {
  formatAgentOutput,
  isAgentOutput,
  isFailedAgentOutput,
} from '../../utils/agent-output.js';
import { formatHelpSection } from '../../utils/help.js';
import { parseJson } from '../../utils/option-parsers.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

export const AGENT_RUN_JSON_FIELDS = ACTION_RUN_JSON_FIELDS;

export interface AgentRunOptions extends ActionRunOptions {
  prompt?: string;
  sessionId?: string;
  snapshotId?: string;
  state?: unknown;
  full?: boolean;
}

/** Command to run a registered Genkit agent with a prompt or JSON AgentInput payload. */
export const agentRun = addActionRunOptions(
  new Command('run')
    .usage('[flags] <name> [data] [-- <command...>]')
    .description('Run a registered agent with a prompt or JSON input')
    .argument('<name>', 'Name of the agent to run')
    .argument('[data]', 'JSON AgentInput payload to send to the agent')
    .option(
      '-p, --prompt <text>',
      'User prompt text (shorthand for an AgentInput user message)'
    )
    .option(
      '--session-id <sessionId>',
      'Session ID to start or resume (server-managed agents)'
    )
    .option(
      '--snapshot-id <snapshotId>',
      'Snapshot ID to resume from (server-managed agents)'
    )
    .option(
      '--state <JSON>',
      'JSON SessionState payload to resume from (client-managed agents)',
      parseJson
    )
    .option('--full', 'Show full output without omitting large fields'),
  'agent'
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      `$ genkit agent run supportAgent --prompt "What is my order status?"`,
      `$ genkit agent run supportAgent -p "Follow up" --session-id sess_123`,
      `$ genkit agent run supportAgent '{"message":{"role":"user","content":[{"text":"Hello"}]}}' --json --fields result,traceId`,
      `$ genkit agent run supportAgent --prompt "Hello" -- npm start`,
    ])
  )
  .action(
    async (
      name: string,
      data: string | undefined,
      options: AgentRunOptions,
      cmd: Command
    ) => {
      const { commandArgs, runtimeCommand } = parseRuntimeCommandArgs(cmd);
      const actualData: string | undefined = runtimeCommand
        ? commandArgs.length > 1
          ? commandArgs[1]
          : undefined
        : data;

      if (options.prompt !== undefined && actualData !== undefined) {
        logger.error('Cannot specify both [data] and --prompt <text>.');
        process.exitCode = 1;
        return;
      }

      const init: Record<string, unknown> = {};
      if (options.sessionId !== undefined) {
        init['sessionId'] = options.sessionId;
      }
      if (options.snapshotId !== undefined) {
        init['snapshotId'] = options.snapshotId;
      }
      if (options.state !== undefined) {
        init['state'] = options.state;
      }

      const inputOverride =
        options.prompt !== undefined
          ? {
              message: {
                role: 'user',
                content: [{ text: options.prompt }],
              },
            }
          : actualData === undefined
            ? {}
            : undefined;

      await executeActionRun(
        resolveActionKey(name, 'agent'),
        data,
        options,
        cmd,
        {
          init,
          inputOverride,
          onResult: (result) => {
            if (isFailedAgentOutput(result)) {
              process.exitCode = 1;
            }
          },
          renderHumanResult: options.full
            ? undefined
            : (result, traceId) => {
                if (!isAgentOutput(result)) {
                  return false;
                }
                const formatted = formatAgentOutput(result, traceId);
                if (formatted.stdout !== undefined) {
                  writeStdout(formatted.stdout);
                  if (formatted.stderr.length > 0) {
                    writeStderr('');
                  }
                }
                for (const line of formatted.stderr) {
                  writeStderr(line);
                }
                return true;
              },
        }
      );
    }
  );
