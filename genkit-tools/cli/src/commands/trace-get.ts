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

import type { AtifMediaFile, TraceData } from '@genkit-ai/tools-common';
import type { BaseRuntimeManager } from '@genkit-ai/tools-common/manager';
import {
  extractSessionIdFromTrace,
  extractTrajectoryFromTrace,
  extractTrajectoryFromTraces,
  findProjectRoot,
  logger,
  toAtifTrajectory,
} from '@genkit-ai/tools-common/utils';
import { yellow } from 'colorette';
import { Command, Option } from 'commander';
import * as fs from 'fs/promises';
import * as path from 'path';
import { runWithManager } from '../utils/manager-utils.js';
import { writeStderr, writeStdout } from '../utils/output.js';
import { cleanTraceJson, formatTraceTree } from '../utils/trace-formatter.js';

const SESSION_TRACE_PAGE_LIMIT = 100;

/**
 * Options for the `trace:get` CLI command.
 */
export interface TraceGetOptions {
  /** Output format: 'tree' (default for raw traces), 'json' (default with --trajectory), or 'atif' (with --trajectory). */
  format?: 'tree' | 'json' | 'atif';
  /** If true, preserves raw base64 data instead of sanitizing them with placeholders. */
  keepBase64?: boolean;
  /** If true, extracts and outputs an agent trajectory instead of raw trace data. */
  trajectory?: boolean;
  /** If true (with --trajectory), merges all traces sharing the trace's session ID. */
  session?: boolean;
  /** Optional file path to write output instead of stdout. */
  output?: string;
}

async function loadSessionTraces(
  manager: BaseRuntimeManager,
  initialTrace: TraceData
): Promise<TraceData[]> {
  const sessionId = extractSessionIdFromTrace(initialTrace);
  if (!sessionId) {
    writeStderr(
      `Warning: Trace '${initialTrace.traceId}' has no sessionId; exporting single trace.`
    );
    return [initialTrace];
  }

  const traceIds = new Set<string>([initialTrace.traceId]);
  const seenTokens = new Set<string>();
  let continuationToken: string | undefined;

  do {
    const page = await manager.listTraces({
      limit: SESSION_TRACE_PAGE_LIMIT,
      continuationToken,
      filter: {
        eq: { sessionId: [sessionId] },
        neq: { 'genkitx:ignore-trace': ['true'] },
      },
    });
    if (!page) {
      break;
    }
    for (const trace of page.traces ?? []) {
      if (trace.traceId) {
        traceIds.add(trace.traceId);
      }
    }
    const nextToken = page.continuationToken;
    if (!nextToken || seenTokens.has(nextToken)) {
      break;
    }
    seenTokens.add(nextToken);
    continuationToken = nextToken;
  } while (continuationToken);

  const siblingIds = Array.from(traceIds).filter(
    (id) => id !== initialTrace.traceId
  );
  const siblingTraces = await Promise.all(
    siblingIds.map((id) =>
      manager.getTrace({ traceId: id }).catch((err) => {
        writeStderr(`Warning: Failed to load sibling trace '${id}': ${err}`);
        return undefined;
      })
    )
  );

  return [
    initialTrace,
    ...siblingTraces.filter((trace): trace is TraceData => Boolean(trace)),
  ];
}

async function writeTextOutput(
  content: string,
  outputPath?: string
): Promise<void> {
  if (!outputPath) {
    writeStdout(content);
    return;
  }
  const resolved = path.resolve(outputPath);
  await fs.mkdir(path.dirname(resolved), { recursive: true });
  await fs.writeFile(resolved, content, 'utf-8');
  writeStderr(`Wrote output to ${outputPath}`);
}

async function writeAtifOutput(
  trajectoryJson: string,
  mediaFiles: AtifMediaFile[],
  outputPath?: string
): Promise<void> {
  if (!outputPath) {
    writeStdout(trajectoryJson);
    return;
  }
  const resolvedOutput = path.resolve(outputPath);
  const outputDir = path.dirname(resolvedOutput);
  await fs.mkdir(outputDir, { recursive: true });

  // Write sidecar media files before the main JSON so a media write failure
  // never leaves an incomplete ATIF export on disk.
  for (const file of mediaFiles) {
    const mediaTarget = path.resolve(outputDir, file.path);
    const relative = path.relative(outputDir, mediaTarget);
    if (relative.startsWith('..') || path.isAbsolute(relative)) {
      throw new Error(`Invalid ATIF media file path: '${file.path}'`);
    }
    await fs.mkdir(path.dirname(mediaTarget), { recursive: true });
    await fs.writeFile(mediaTarget, file.data);
  }

  await fs.writeFile(resolvedOutput, trajectoryJson, 'utf-8');

  const mediaNote =
    mediaFiles.length > 0
      ? ` (with ${mediaFiles.length} media file${mediaFiles.length === 1 ? '' : 's'})`
      : '';
  writeStderr(`Wrote ATIF trajectory to ${outputPath}${mediaNote}`);
}

/** Command to get a trace or extract its agent trajectory. */
export const traceGet = new Command('trace:get')
  .description('get a trace by id')
  .argument('<traceId>', 'id of the trace to get')
  .addOption(
    new Option(
      '-f, --format <format>',
      'output format (default: "tree", or "json" with --trajectory)'
    ).choices(['tree', 'json', 'atif'])
  )
  .option('--keep-base64', 'do not strip base64 data URLs in output', false)
  .option(
    '--trajectory',
    'extract and output an agent trajectory instead of raw trace data',
    false
  )
  .option(
    '--session',
    'merge all traces sharing the trace session ID (requires --trajectory)',
    false
  )
  .option('-o, --output <path>', 'write output to a file instead of stdout')
  .action(async (traceId: string, options: TraceGetOptions) => {
    if (options.session && !options.trajectory) {
      logger.error('The --session flag can only be used with --trajectory.');
      process.exitCode = 1;
      return;
    }

    if (!options.trajectory && options.format === 'atif') {
      logger.error("Format 'atif' requires --trajectory.");
      process.exitCode = 1;
      return;
    }

    const format = options.format ?? (options.trajectory ? 'json' : 'tree');
    if (options.trajectory && format === 'tree') {
      logger.error(
        "Format 'tree' is not supported with --trajectory. Use '--format json' or '--format atif'."
      );
      process.exitCode = 1;
      return;
    }

    const projectRoot = await findProjectRoot();

    const runAction = async (manager: BaseRuntimeManager) => {
      try {
        const response = await manager.getTrace({ traceId });
        if (!response) {
          logger.error(`Trace with ID '${traceId}' not found.`);
          process.exitCode = 1;
          return;
        }

        if (options.trajectory) {
          const traces = options.session
            ? await loadSessionTraces(manager, response)
            : [response];
          const bundle =
            traces.length > 1
              ? extractTrajectoryFromTraces(traces)
              : extractTrajectoryFromTrace(traces[0]);
          if (format === 'atif') {
            const agentVersion =
              manager.getMostRecentRuntime?.()?.genkitVersion;
            const { trajectory, mediaFiles } = toAtifTrajectory(bundle, {
              agentVersion,
              externalizeMedia: Boolean(options.output),
            });
            await writeAtifOutput(
              JSON.stringify(trajectory, undefined, 2),
              mediaFiles,
              options.output
            );
          } else {
            await writeTextOutput(
              JSON.stringify(bundle, undefined, 2),
              options.output
            );
          }
          return;
        }

        const keepBase64 = !!options.keepBase64;
        const processedTrace = cleanTraceJson(response, keepBase64);

        if (format === 'json') {
          await writeTextOutput(
            JSON.stringify(processedTrace, undefined, 2),
            options.output
          );
        } else {
          if (!options.output) {
            writeStderr(
              yellow(
                'Hint: pass `--format json` flag to get trace data in JSON format\n'
              )
            );
          }
          await writeTextOutput(
            formatTraceTree(processedTrace),
            options.output
          );
        }
      } catch (e) {
        logger.error(`Error retrieving trace: ${String(e)}`);
        process.exitCode = 1;
      }
    };

    await runWithManager(projectRoot, runAction);
  });
