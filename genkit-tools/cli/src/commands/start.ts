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

import {
  REFLECTION_SECRET_ENV,
  type BaseRuntimeManager,
} from '@genkit-ai/tools-common/manager';
import {
  startServer,
  type ToolsServerHandle,
} from '@genkit-ai/tools-common/server';
import { findProjectRoot, logger } from '@genkit-ai/tools-common/utils';
import { Command } from 'commander';
import fs from 'fs';
import getPort, { portNumbers } from 'get-port';
import open from 'open';
import { formatHelpSection } from '../utils/help.js';
import {
  EXPERIMENTAL_AUTH_OPTION_HELP,
  REFLECTION_V2_HOST_OPTION_HELP,
  getDevEnvVars,
  startDevProcessManager,
  startManager,
} from '../utils/manager-utils.js';
import { parsePort } from '../utils/option-parsers.js';
import { writeStderr } from '../utils/output.js';
import { registerShutdownHandlers } from '../utils/shutdown.js';

interface RunOptions {
  /** --flutter. */
  flutter?: boolean;
  /** --experimental-auth. */
  experimentalAuth?: boolean;
  /** --reflection-v2-host. */
  reflectionV2Host?: string;
  noui?: boolean;
  port?: number;
  host?: string;
  open?: boolean;
  disableRealtimeTelemetry?: boolean;
  corsOrigin?: string;
  experimentalReflectionV2?: boolean;
  writeEnvFile?: string;
  experimentalUseOtel?: boolean;
}

/** Command to run code in dev mode and/or the Dev UI. */
export const start = new Command('start')
  .allowExcessArguments(true)
  .usage('[flags] [-- <command...>]')
  .description('Start your app in dev mode with the Developer UI')
  .option(
    '--flutter',
    'Run a Flutter app in Genkit dev mode (args after `--` are passed to `flutter run`, e.g. `-- -d chrome`)'
  )
  .option('-p, --port <port>', 'Port for the Dev UI', parsePort)
  .option(
    '--host <host>',
    'Host/interface to bind the Dev UI to (defaults to 127.0.0.1). ' +
      'Use 0.0.0.0 to expose to the network, e.g. for container or remote dev.'
  )
  .option('-o, --open', 'Open the browser on UI startup')
  .option('-n, --noui', 'Do not start the Dev UI')
  .option('--cors-origin <origin>', 'Allowed origin for CORS requests')
  .option(
    '--disable-realtime-telemetry',
    'Disable real-time telemetry streaming'
  )
  .option(
    '--write-env-file <file>',
    'Write dev environment variables in .env format to the provided file'
  )
  .optionsGroup('Experimental Flags')
  .option(
    '--experimental-reflection-v2',
    'Start the experimental WebSocket reflection server'
  )
  .option('--reflection-v2-host <host>', REFLECTION_V2_HOST_OPTION_HELP)
  .option('--experimental-auth', EXPERIMENTAL_AUTH_OPTION_HELP)
  .option(
    '--experimental-use-otel',
    "Point the app's own OpenTelemetry SDK at the dev telemetry server " +
      '(via OTLP env vars) instead of enabling native direct telemetry; ' +
      'renders only OTel-instrumented spans in the Dev UI'
  )
  .addHelpText(
    'after',
    formatHelpSection('RUNTIME', [
      'Pass `-- <command...>` to launch your app runtime automatically alongside',
      'the Developer UI (e.g. `-- npx tsx src/index.ts`, `-- go run .`, or',
      '`-- uv run main.py`). Omit `--` to start only the Dev UI and attach an',
      'app runtime separately.',
    ])
  )
  .addHelpText(
    'after',
    formatHelpSection('EXAMPLES', [
      '$ genkit start -- npm run dev',
      '$ genkit start -o -- go run .',
      '$ genkit start --flutter',
    ])
  )
  .action(async (options: RunOptions, cmd: Command) => {
    const projectRoot = await findProjectRoot();
    if (projectRoot.includes('/.Trash/')) {
      logger.warn(
        'It appears your current project root is in the trash folder. ' +
          'Please make sure that you current working directory is correct.'
      );
    }

    const experimentalReflectionV2 =
      options.flutter || options.experimentalReflectionV2;

    if (options.reflectionV2Host && !experimentalReflectionV2) {
      logger.warn(
        '--reflection-v2-host has no effect without --experimental-reflection-v2.'
      );
    }

    // Env vars we compute (the reflection secret, OTLP endpoints) only reach a
    // runtime we spawn or one started from --write-env-file.
    const canHandOffEnv =
      !!options.flutter || cmd.args.length > 0 || !!options.writeEnvFile;

    // A generated secret is only useful if it can be handed to a runtime.
    // Otherwise v2 would require a token nobody has. An operator-set
    // GENKIT_REFLECTION_SECRET_TOKEN still applies either way.
    if (options.experimentalAuth && !canHandOffEnv) {
      logger.warn(
        '--experimental-auth has no effect without a command to run or --write-env-file. ' +
          `To share a secret with a runtime you start yourself, set ${REFLECTION_SECRET_ENV}.`
      );
    }
    const auth = !!options.experimentalAuth && canHandOffEnv;

    const devEnv = await getDevEnvVars(projectRoot, {
      disableRealtimeTelemetry: options.disableRealtimeTelemetry,
      corsOrigin: options.corsOrigin,
      experimentalReflectionV2,
      reflectionV2Host: options.reflectionV2Host,
      auth,
      experimentalUseOtel: options.experimentalUseOtel,
    });
    const { envVars, telemetryServerUrl, reflectionV2Port } = devEnv;

    if (options.experimentalUseOtel) {
      // Without an app-side OTel SDK the trace list just stays empty with no
      // error anywhere, so call it out up front.
      if (canHandOffEnv) {
        logger.warn(
          'Native Genkit Dev UI tracing is off (--experimental-use-otel). Traces ' +
            'show up only if your app starts an OpenTelemetry SDK that reads the ' +
            'OTEL_EXPORTER_OTLP_* env vars.'
        );
      } else {
        // Nothing carries the OTLP endpoints to an app started elsewhere, so
        // spell out what it needs. Warn rather than fail: the user may well
        // set these by hand.
        const otelExports = Object.entries(envVars)
          .filter(
            ([k]) => k.startsWith('OTEL_') || k === 'GENKIT_TELEMETRY_SERVER'
          )
          .map(([k, v]) => `  export ${k}=${v}`)
          .join('\n');
        logger.warn(
          'Native Genkit Dev UI tracing is off (--experimental-use-otel), and ' +
            'without a command to run or --write-env-file the CLI cannot hand ' +
            "the OTLP endpoints to your app. Set these in the app's environment " +
            `and start an OpenTelemetry SDK that reads them:\n${otelExports}`
        );
      }
    }

    if (options.writeEnvFile) {
      const content = Object.entries(envVars)
        .map(([k, v]) => `${k}=${v}`)
        .join('\n');
      // 0600: the file may carry the reflection secret. `mode` only applies on
      // creation, so chmod too in case the file already existed.
      fs.writeFileSync(options.writeEnvFile, content, { mode: 0o600 });
      fs.chmodSync(options.writeEnvFile, 0o600);
      writeStderr(`Wrote environment variables to ${options.writeEnvFile}`);
    }

    const uiPort = !options.noui
      ? (options.port ?? (await getPort({ port: portNumbers(4000, 4099) })))
      : undefined;

    // Always start the manager.
    let manager: BaseRuntimeManager;
    let processPromise: Promise<void> | undefined;
    const runtimeSpec: [string, string[]] | undefined = options.flutter
      ? [
          'flutter',
          [
            'run',
            ...Object.entries(envVars).map(
              ([key, value]) => `--dart-define=${key}=${value}`
            ),
            ...cmd.args,
          ],
        ]
      : cmd.args.length > 0
        ? [cmd.args[0], cmd.args.slice(1)]
        : undefined;

    if (runtimeSpec) {
      const [runtimeCmd, runtimeArgs] = runtimeSpec;
      const result = await startDevProcessManager(
        projectRoot,
        runtimeCmd,
        runtimeArgs,
        {
          disableRealtimeTelemetry: options.disableRealtimeTelemetry,
          corsOrigin: options.corsOrigin,
          experimentalReflectionV2,
          experimentalUseOtel: options.experimentalUseOtel,
          envVars,
          telemetryServerUrl,
          reflectionV2Port,
          reflectionV2Host: options.reflectionV2Host,
          auth,
        }
      );
      manager = result.manager;
      processPromise = result.processPromise;
    } else {
      manager = await startManager({
        projectRoot,
        manageHealth: true,
        corsOrigin: options.corsOrigin,
        experimentalReflectionV2,
        reflectionV2Port,
        reflectionV2Host: options.reflectionV2Host,
        telemetryServerUrl,
        // Reuse the secret getDevEnvVars resolved for this run (env-provided,
        // or generated for --write-env-file).
        reflectionSecret: envVars[REFLECTION_SECRET_ENV],
        experimentalUseOtel: options.experimentalUseOtel,
      });
      processPromise = new Promise(() => {});
    }
    let uiServer: ToolsServerHandle | undefined;
    const shutdown = registerShutdownHandlers(async () => {
      try {
        if (uiServer) {
          await uiServer.close();
        }
      } finally {
        await manager.stop();
      }
    });

    try {
      if (uiPort !== undefined) {
        uiServer = startServer(manager, uiPort, options.host);
        if (options.open) {
          const openHost =
            options.host && options.host !== '0.0.0.0' && options.host !== '::'
              ? options.host
              : 'localhost';
          const formattedHost =
            openHost.includes(':') && !openHost.startsWith('[')
              ? `[${openHost}]`
              : openHost;
          void Promise.resolve(open(`http://${formattedHost}:${uiPort}`)).catch(
            () => {}
          );
        }
      }
      await processPromise;
    } catch (err) {
      if (!shutdown.isShuttingDown()) {
        throw err;
      }
    } finally {
      await shutdown.finish();
    }
  });
