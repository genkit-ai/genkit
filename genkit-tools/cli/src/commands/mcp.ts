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

import { debugToFile, findProjectRoot } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import { startMcpServer } from '../mcp/server.js';
import { formatHelpSection } from '../utils/help.js';
import { EXPERIMENTAL_AUTH_OPTION_HELP } from '../utils/manager-utils.js';
import { parseNonNegativeInt } from '../utils/option-parsers.js';

interface McpOptions {
  /** --experimental-auth. */
  experimentalAuth?: boolean;
  projectRoot?: string;
  debug?: boolean | string;
  explicitProjectRoot?: boolean;
  timeout?: number;
}

/** Command to run MCP server. */
export const mcp = new Command('mcp')
  .description('Run the Genkit MCP stdio server')
  .option('--project-root <projectRoot>', 'Project root')
  .option('-d, --debug [path]', 'Debug to file')
  .option(
    '--timeout <timeout>',
    'Timeout for runtime to start (ms). Default 30000.',
    parseNonNegativeInt
  )
  .option(
    '--explicit-project-root',
    'Require runtime-dependent tools to specify projectRoot explicitly'
  )
  .optionsGroup('Experimental Flags')
  .option('--experimental-auth', EXPERIMENTAL_AUTH_OPTION_HELP)
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit mcp',
      '$ genkit mcp --project-root ./my-app',
    ])
  )
  .action(async (options: McpOptions) => {
    if (options.debug) {
      debugToFile(
        typeof options.debug === 'string' ? options.debug : undefined
      );
    }
    await startMcpServer({
      projectRoot: options.projectRoot ?? (await findProjectRoot()),
      explicitProjectRoot: options.explicitProjectRoot ?? false,
      timeout: options.timeout,
      auth: options.experimentalAuth,
    });
  });
