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
import { Command } from 'commander';
import { writeFile } from 'fs/promises';
import { RUNTIME_HELP_SECTION, formatHelpSection } from '../../utils/help.js';
import {
  EXPERIMENTAL_AUTH_OPTION_HELP,
  runWithManager,
} from '../../utils/manager-utils.js';
import { parseJson } from '../../utils/option-parsers.js';
import {
  addJsonOutputOption,
  writeJsonOutput,
  type JsonOutputOptions,
} from '../../utils/output-format.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

export const FLOW_RUN_JSON_FIELDS = ['result', 'traceId'] as const;

interface FlowRunOptions extends JsonOutputOptions {
  /** --experimental-auth. */
  experimentalAuth?: boolean;
  output?: string;
  stream?: boolean;
  context?: Record<string, unknown>;
}

/** Command to run a flow with provided input data. */
export const flowRun = addJsonOutputOption(
  new Command('run')
    .allowExcessArguments(true)
    .usage('[flags] <flowName> [data] [-- <command...>]')
    .description('Run a flow using provided data')
    .argument('<flowName>', 'Name of the flow to run')
    .argument('[data]', 'JSON data to use to start the flow')
    .option('-s, --stream', 'Stream output')
    .option('-c, --context <JSON>', 'JSON object passed to context', parseJson)
    .option(
      '--output <filename>',
      'Name of the output file to write the flow result'
    ),
  FLOW_RUN_JSON_FIELDS
)
  .optionsGroup('Experimental Flags')
  .option('--experimental-auth', EXPERIMENTAL_AUTH_OPTION_HELP)
  .addHelpText('after', RUNTIME_HELP_SECTION)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      `$ genkit flow run myFlow '{"topic": "pizza"}'`,
      `$ genkit flow run myFlow '{"topic": "pizza"}' --json --fields result,traceId`,
      `$ genkit flow run myFlow --stream '{"topic": "pizza"}'`,
      `$ genkit flow run myFlow '{"topic": "pizza"}' -- npm start`,
    ])
  )
  .action(
    async (
      flowName: string,
      data: string | undefined,
      options: FlowRunOptions,
      cmd: Command
    ) => {
      const dashDashIndex = process.argv.indexOf('--');
      let runtimeCommand: string[] | undefined;
      let actualData: string | undefined = data;

      // Commander removes the '--' separator from cmd.args.
      // We find '--' in process.argv to determine which arguments belong to the runtime command
      // and which belong to the command itself (like the optional [data] argument).
      if (dashDashIndex !== -1) {
        const numArgsAfterDashDash = process.argv.length - dashDashIndex - 1;
        if (numArgsAfterDashDash > 0) {
          runtimeCommand = cmd.args.slice(-numArgsAfterDashDash);
          const commandArgs = cmd.args.slice(
            0,
            cmd.args.length - numArgsAfterDashDash
          );
          if (commandArgs.length === 0) {
            cmd.error("error: missing required argument 'flowName'");
          }
          actualData = commandArgs.length > 1 ? commandArgs[1] : undefined;
        }
      }

      if (options.stream && options.json) {
        logger.error('--stream is not supported with --json.');
        process.exitCode = 1;
        return;
      }

      let parsedInput: unknown;
      if (actualData !== undefined) {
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

        if (options.json) {
          writeJsonOutput(
            {
              result,
              traceId: traceId ?? response.telemetry?.traceId,
            },
            options
          );
        } else {
          writeStderr(clc.green('Result:'));
          const resultOutput =
            typeof result === 'string'
              ? result
              : JSON.stringify(result, undefined, '  ');
          writeStdout(resultOutput);
          if (traceId) {
            writeStderr(`${clc.cyan('Trace ID:')} ${traceId}`);
          }
        }

        if (options.output && result !== undefined) {
          await writeFile(
            options.output,
            JSON.stringify(result, undefined, ' ')
          );
        }
      };

      await runWithManager(projectRoot, runAction, {
        runtimeCommand,
        waitForActionKeys: [`/flow/${flowName}`],
        auth: options.experimentalAuth,
      });
    }
  );
