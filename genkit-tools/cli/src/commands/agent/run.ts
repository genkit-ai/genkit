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
  ACTION_RUN_JSON_FIELDS,
  addActionRunOptions,
  executeActionRun,
  resolveActionKey,
  type ActionRunOptions,
} from '../../utils/action-utils.js';
import { formatHelpSection } from '../../utils/help.js';

export const AGENT_RUN_JSON_FIELDS = ACTION_RUN_JSON_FIELDS;

export interface AgentRunOptions extends ActionRunOptions {
  prompt?: string;
  sessionId?: string;
  snapshotId?: string;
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
    ),
  'agent'
)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      `$ genkit agent run supportAgent --prompt "What is my order status?"`,
      `$ genkit agent run supportAgent -p "Follow up" --session-id sess_123`,
      `$ genkit agent run supportAgent '{"message":{"role":"user","content":[{"text":"Hello"}]}}' --json --fields result,traceId`,
    ])
  )
  .action(
    async (
      name: string,
      data: string | undefined,
      options: AgentRunOptions,
      cmd: Command
    ) => {
      // Determine whether [data] was actually provided (not part of `-- <command...>`).
      const dashDashIndex = process.argv.indexOf('--');
      let actualData: string | undefined = data;
      if (dashDashIndex !== -1) {
        const numArgsAfterDashDash = process.argv.length - dashDashIndex - 1;
        if (numArgsAfterDashDash > 0) {
          const commandArgs = cmd.args.slice(
            0,
            cmd.args.length - numArgsAfterDashDash
          );
          actualData = commandArgs.length > 1 ? commandArgs[1] : undefined;
        }
      }

      if (options.prompt !== undefined && actualData !== undefined) {
        logger.error('Cannot specify both [data] and --prompt <text>.');
        process.exitCode = 1;
        return;
      }

      const init: Record<string, unknown> = {};
      if (options.sessionId) {
        init['sessionId'] = options.sessionId;
      }
      if (options.snapshotId) {
        init['snapshotId'] = options.snapshotId;
      }

      const inputOverride =
        options.prompt !== undefined
          ? {
              message: {
                role: 'user',
                content: [{ text: options.prompt }],
              },
            }
          : undefined;

      await executeActionRun(
        resolveActionKey(name, 'agent'),
        data,
        options,
        cmd,
        {
          init: Object.keys(init).length > 0 ? init : undefined,
          inputOverride,
        }
      );
    }
  );
