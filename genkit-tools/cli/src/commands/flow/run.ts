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
import {
  findProjectRoot,
  isRecord,
  logger,
} from '@genkit-ai/tools-common/utils';
import * as clc from 'colorette';
import { Command } from 'commander';
import { readFile, writeFile } from 'fs/promises';
import { formatHelpSection } from '../../utils/help.js';
import {
  EXPERIMENTAL_AUTH_OPTION_HELP,
  runWithManager,
} from '../../utils/manager-utils.js';
import { parseJson } from '../../utils/option-parsers.js';
import { writeStderr, writeStdout } from '../../utils/output.js';

interface FlowRunOptions {
  /** --experimental-auth. */
  experimentalAuth?: boolean;
  output?: string;
  stream?: boolean;
  batch?: string;
  label?: string;
  context?: Record<string, unknown>;
}

/** Command to run a flow with single or batch input. */
export const flowRun = new Command('run')
  .allowExcessArguments(true)
  .usage('[flags] <flowName> [data] [-- <command...>]')
  .description('Run a flow using provided data or a batch input file')
  .argument('<flowName>', 'Name of the flow to run')
  .argument('[data]', 'JSON data to use to start the flow')
  .option('-s, --stream', 'Stream output')
  .option('-c, --context <JSON>', 'JSON object passed to context', parseJson)
  .option(
    '--batch <file>',
    'JSON file containing an array of inputs to batch run'
  )
  .option('--label <label>', 'Label flow runs in this batch (requires --batch)')
  .option(
    '--output <filename>',
    'Name of the output file to write the flow result'
  )
  .optionsGroup('Experimental Flags')
  .option('--experimental-auth', EXPERIMENTAL_AUTH_OPTION_HELP)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      `$ genkit flow run myFlow '{"topic": "pizza"}'`,
      `$ genkit flow run myFlow --stream '{"topic": "pizza"}'`,
      '$ genkit flow run myFlow --batch inputs.json --output results.json',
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
          actualData = commandArgs.length > 1 ? commandArgs[1] : undefined;
        }
      }

      if (options.batch && actualData !== undefined) {
        logger.error('Cannot specify both [data] and --batch <file>.');
        process.exitCode = 1;
        return;
      }

      if (options.batch && options.stream) {
        logger.error('--stream is not supported with --batch.');
        process.exitCode = 1;
        return;
      }

      if (options.label && !options.batch) {
        logger.error('--label can only be used with --batch.');
        process.exitCode = 1;
        return;
      }

      if (options.batch) {
        let inputs: unknown[];
        try {
          const parsed: unknown = JSON.parse(
            await readFile(options.batch, 'utf8')
          );
          if (!Array.isArray(parsed) || parsed.length === 0) {
            throw new Error('batch input data must be a non-empty array');
          }
          inputs = parsed;
          const first = parsed[0];
          if (isRecord(first) && Object.hasOwn(first, 'input')) {
            // If object has "input" field, use that instead.
            inputs = parsed.map((d) => (isRecord(d) ? d.input : undefined));
          }
        } catch (e: unknown) {
          logger.error(
            `Error reading batch file '${options.batch}': ${e instanceof Error ? e.message : String(e)}`
          );
          process.exitCode = 1;
          return;
        }

        const projectRoot = await findProjectRoot();

        const runBatchAction = async (manager: BaseRuntimeManager) => {
          try {
            const outputValues: { input: unknown; output: unknown }[] = [];
            for (const inputItem of inputs) {
              logger.debug(`Running '/flow/${flowName}'...`);
              const response = await manager.runAction({
                key: `/flow/${flowName}`,
                input: inputItem,
                context: options.context,
                telemetryLabels: options.label
                  ? { batchRun: options.label }
                  : undefined,
              });

              writeStderr(clc.green('Result:'));
              const resultOutput =
                typeof response.result === 'string'
                  ? response.result
                  : JSON.stringify(response.result, undefined, '  ');
              writeStdout(resultOutput);
              if (response.telemetry?.traceId) {
                writeStderr(
                  `${clc.cyan('Trace ID:')} ${response.telemetry.traceId}`
                );
              }

              outputValues.push({
                input: inputItem,
                output: response.result,
              });
            }

            if (options.output) {
              await writeFile(
                options.output,
                JSON.stringify(outputValues, undefined, ' ')
              );
            }
          } catch (e: unknown) {
            logger.error(
              `Error running flow: ${e instanceof Error ? e.message : String(e)}`
            );
            process.exitCode = 1;
          }
        };

        await runWithManager(projectRoot, runBatchAction, {
          runtimeCommand,
          waitForActionKeys: [`/flow/${flowName}`],
          auth: options.experimentalAuth,
        });
        return;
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
        try {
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
            await writeFile(
              options.output,
              JSON.stringify(result, undefined, ' ')
            );
          }
        } catch (e: unknown) {
          logger.error(
            `Error running flow: ${e instanceof Error ? e.message : String(e)}`
          );
          process.exitCode = 1;
        }
      };

      await runWithManager(projectRoot, runAction, {
        runtimeCommand,
        waitForActionKeys: [`/flow/${flowName}`],
        auth: options.experimentalAuth,
      });
    }
  );
