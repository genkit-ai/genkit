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

import type { Trajectory, TrajectoryBundle } from '@genkit-ai/tools-common';
import { sanitizeBase64DataUrls } from '@genkit-ai/tools-common/utils';
import type { Command } from 'commander';
import type { TrajectoryTarget } from '../../utils/trajectory.js';

/** Mixin interface for command option objects using {@link addTrajectoryTargetOptions}. */
export interface TrajectoryTargetOptions {
  /**
   * When `true` (with `<traceId>`), merges all traces sharing the trace's session ID.
   * When a string, loads and merges all traces for that session ID directly.
   */
  session?: boolean | string;
}

/**
 * Validates and resolves the positional `[traceId]` argument and `--session`
 * flag into a normalized {@link TrajectoryTarget}.
 */
export function resolveTrajectoryTarget(
  traceId: string | undefined,
  session: boolean | string | undefined
): { target: TrajectoryTarget } | { error: string } {
  const trimmedTraceId = traceId?.trim();

  if (typeof session === 'string') {
    const explicitSessionId = session.trim();
    if (!explicitSessionId) {
      return { error: 'The --session flag requires a non-empty session ID.' };
    }
    if (trimmedTraceId) {
      return {
        error:
          "Cannot specify both <traceId> and a session ID with --session. Pass either '<traceId> --session' or '--session <sessionId>'.",
      };
    }
    return { target: { kind: 'session', sessionId: explicitSessionId } };
  }

  if (session === true) {
    if (!trimmedTraceId) {
      return {
        error:
          'The --session flag requires either a <traceId> argument or a <sessionId> value.',
      };
    }
    return {
      target: { kind: 'trace', traceId: trimmedTraceId, expandSession: true },
    };
  }

  if (!trimmedTraceId) {
    return { error: 'Provide a <traceId> or --session <sessionId>.' };
  }

  return {
    target: { kind: 'trace', traceId: trimmedTraceId, expandSession: false },
  };
}

/**
 * Resolves a validated `[traceId]` and `--session` option into a
 * {@link TrajectoryTarget}. Intended to be called inside `.action()` on
 * commands configured with {@link addTrajectoryTargetOptions}.
 */
export function getTrajectoryTarget(
  traceId: string | undefined,
  options: TrajectoryTargetOptions
): TrajectoryTarget {
  const resolved = resolveTrajectoryTarget(traceId, options.session);
  if ('error' in resolved) {
    throw new Error(resolved.error);
  }
  return resolved.target;
}

/**
 * Attaches the positional `[traceId]` argument and `--session [sessionId]`
 * option to a Commander command and validates their combinations in a
 * `preAction` hook via `thisCommand.error(...)`.
 */
export function addTrajectoryTargetOptions(cmd: Command): Command {
  return cmd
    .argument('[traceId]', 'ID of the trace to extract a trajectory from')
    .option(
      '--session [sessionId]',
      'Merge all traces in a session (pass a session ID directly, or combine with <traceId>)'
    )
    .hook('preAction', (thisCommand) => {
      const traceId = thisCommand.processedArgs[0] as string | undefined;
      const opts = thisCommand.opts<TrajectoryTargetOptions>();
      const resolved = resolveTrajectoryTarget(traceId, opts.session);
      if ('error' in resolved) {
        thisCommand.error(`error: ${resolved.error}`);
      }
    });
}

/**
 * Sanitizes inline base64 payloads inside a {@link TrajectoryBundle} while
 * preserving identifier fields (`rootTrajectoryId`, `sessionId`,
 * `trajectoryId`, `parentTrajectoryId`, `stepId`, `traceId`, `spanId`,
 * `actionId`, `subtrajectoryId`) verbatim so long base64-shaped IDs are not
 * rewritten into placeholders or broken against `trajectories` keys.
 */
export function sanitizeTrajectoryBundle(
  bundle: TrajectoryBundle
): TrajectoryBundle {
  const trajectories: TrajectoryBundle['trajectories'] = {};
  for (const [id, trajectory] of Object.entries(bundle.trajectories)) {
    const sanitized = sanitizeBase64DataUrls(trajectory, false) as Trajectory;
    trajectories[id] = {
      ...sanitized,
      trajectoryId: trajectory.trajectoryId,
      ...(trajectory.parentTrajectoryId !== undefined
        ? { parentTrajectoryId: trajectory.parentTrajectoryId }
        : {}),
      steps: trajectory.steps.map((step, stepIndex) => {
        const sanitizedStep = sanitized.steps[stepIndex];
        return {
          ...sanitizedStep,
          stepId: step.stepId,
          ...(step.traceId !== undefined ? { traceId: step.traceId } : {}),
          ...(step.spanId !== undefined ? { spanId: step.spanId } : {}),
          actions: step.actions.map((action, actionIndex) => {
            const sanitizedAction = sanitizedStep.actions[actionIndex];
            return {
              ...sanitizedAction,
              actionId: action.actionId,
              ...(action.spanId !== undefined ? { spanId: action.spanId } : {}),
              ...(action.subtrajectoryId !== undefined
                ? { subtrajectoryId: action.subtrajectoryId }
                : {}),
            };
          }),
        };
      }),
    };
  }
  return {
    rootTrajectoryId: bundle.rootTrajectoryId,
    ...(bundle.sessionId !== undefined ? { sessionId: bundle.sessionId } : {}),
    trajectories,
  };
}
