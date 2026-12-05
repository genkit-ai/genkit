/**
 * Copyright 2024 Google LLC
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
import * as clc from 'colorette';
import { Command, Option } from 'commander';
import { writeFile } from 'fs/promises';
import {
  EXPERIMENTAL_AUTH_OPTION_HELP,
  runWithManager,
} from '../utils/manager-utils.js';
import { parseJson } from '../utils/option-parsers.js';
import { writeStderr, writeStdout } from '../utils/output.js';

interface FlowRunOptions {
  /** --experimental-auth. */
  experimentalAuth?: boolean;
  output?: string;
  stream?: boolean;
  context?: Record<string, unknown>;
}

/** Command to run a flow. */
export const flowRun = new Command('flow:run')
  .allowExcessArguments(true)
  .usage('[options] <flowName> [data] [-- <command...>]')
  .description('run a flow using provided data as input')
  .argument('<flowName>', 'name of the flow to run')
  .argument('[data]', 'JSON data to use to start the flow')
  // Deprecated no-op option kept for backward compatibility; flows always run to completion.
  .addOption(
    new Option(
      '-w, --wait',
      'Wait for the flow to complete (deprecated: flows always run to completion)'
    )
      .default(false)
      .hideHelp()
  )
  .option('-s, --stream', 'Stream output', false)
  .option('-c, --context <JSON>', 'JSON object passed to context', parseJson)
  .option(
    '--output <filename>',
    'name of the output file to write the flow result'
  )
  .option('--experimental-auth', EXPERIMENTAL_AUTH_OPTION_HELP)
  .action(async (flowName: string, data: string, options: FlowRunOptions) => {
    const dashDashIndex = process.argv.indexOf('--');
    let runtimeCommand: string[] | undefined;
    let actualData: string | undefined = data;

    // Commander removes the '--' separator from flowRun.args.
    // We find '--' in process.argv to determine which arguments belong to the runtime command
    // and which belong to the command itself (like the optional [data] argument).
    if (dashDashIndex !== -1) {
      const numArgsAfterDashDash = process.argv.length - dashDashIndex - 1;
      runtimeCommand = flowRun.args.slice(-numArgsAfterDashDash);
      const commandArgs = flowRun.args.slice(
        0,
        flowRun.args.length - numArgsAfterDashDash
      );
      if (commandArgs.length > 1) {
        actualData = commandArgs[1];
      } else {
        actualData = undefined;
      }
    }

    let parsedInput: unknown;
    if (actualData) {
      try {
        parsedInput = parseJson(actualData);
      } catch (e: unknown) {
        logger.error(
          `Invalid JSON in [data]: ${e instanceof Error ? e.message : String(e)}`
        );
        process.exitCode = 1;
        return;
      }
    }

    const projectRoot = await findProjectRoot();

    const runAction = async (manager: BaseRuntimeManager) => {
      let traceId: string | undefined;
      const response = await manager.runAction(
        {
          key: `/flow/${flowName}`,
          input: parsedInput,
          context: options.context,
        },
        options.stream
          ? (chunk) => writeStdout(JSON.stringify(chunk, undefined, '  '))
          : undefined,
        (tid) => {
          traceId = tid;
        }
      );

      const result = response.result;

      writeStderr(clc.green('Result:'));
      const resultOutput =
        typeof result === 'string'
          ? result
          : JSON.stringify(result, undefined, '  ');
      writeStdout(resultOutput);
      if (traceId) {
        writeStderr(`${clc.cyan('Trace ID:')} ${traceId}`);
      }

      if (options.output && result !== undefined) {
        await writeFile(options.output, JSON.stringify(result, undefined, ' '));
      }
    };

    await runWithManager(projectRoot, runAction, {
      runtimeCommand,
      waitForActionKeys: [`/flow/${flowName}`],
      auth: options.experimentalAuth,
    });
  });
