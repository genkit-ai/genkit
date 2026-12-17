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

import { createHash } from 'crypto';
import {
  ATIF_SCHEMA_VERSION,
  AtifAudioMediaTypeSchema,
  AtifImageMediaTypeSchema,
  type AtifAgent,
  type AtifAudioMediaType,
  type AtifContentPart,
  type AtifFinalMetrics,
  type AtifImageMediaType,
  type AtifMediaFile,
  type AtifMetrics,
  type AtifObservationResult,
  type AtifStep,
  type AtifSubagentTrajectoryRef,
  type AtifToolCall,
  type AtifTrajectory,
  type GenerationUsage,
  type MediaPart,
  type Part,
  type ToolDefinition,
  type Trajectory,
  type TrajectoryAction,
  type TrajectoryBundle,
  type TrajectoryStep,
} from '../../types/index.js';
import { version as toolsCommonVersion } from '../version.js';

const DEFAULT_AGENT_NAME = 'genkit-agent';
const MAX_RFC3339_TIMESTAMP_MS = Date.UTC(9999, 11, 31, 23, 59, 59, 999);

type ClassifiedMedia =
  | { kind: 'image'; mediaType: AtifImageMediaType; ext: string }
  | { kind: 'audio'; mediaType: AtifAudioMediaType; ext: string };

const IMAGE_EXTENSIONS: Readonly<Record<AtifImageMediaType, string>> = {
  'image/jpeg': 'jpg',
  'image/png': 'png',
  'image/gif': 'gif',
  'image/webp': 'webp',
};

const AUDIO_EXTENSIONS: Readonly<Record<AtifAudioMediaType, string>> = {
  'audio/wav': 'wav',
  'audio/mpeg': 'mp3',
  'audio/mp4': 'm4a',
  'audio/aac': 'aac',
  'audio/ogg': 'ogg',
  'audio/flac': 'flac',
  'audio/webm': 'webm',
  'audio/aiff': 'aiff',
};

const EXTENSION_TO_MIME: ReadonlyMap<string, string> = new Map([
  ['jpg', 'image/jpeg'],
  ['jpeg', 'image/jpeg'],
  ['png', 'image/png'],
  ['gif', 'image/gif'],
  ['webp', 'image/webp'],
  ['wav', 'audio/wav'],
  ['mp3', 'audio/mpeg'],
  ['m4a', 'audio/mp4'],
  ['aac', 'audio/aac'],
  ['ogg', 'audio/ogg'],
  ['flac', 'audio/flac'],
  ['webm', 'audio/webm'],
  ['aiff', 'audio/aiff'],
  ['aif', 'audio/aiff'],
]);

const IMAGE_MIME_ALIASES: ReadonlyMap<string, AtifImageMediaType> = new Map([
  ['image/jpg', 'image/jpeg'],
]);

const AUDIO_MIME_ALIASES: ReadonlyMap<string, AtifAudioMediaType> = new Map([
  ['audio/mp3', 'audio/mpeg'],
  ['audio/mpga', 'audio/mpeg'],
  ['audio/x-mpeg', 'audio/mpeg'],
  ['audio/x-wav', 'audio/wav'],
  ['audio/wave', 'audio/wav'],
  ['audio/vnd.wave', 'audio/wav'],
  ['audio/x-m4a', 'audio/mp4'],
  ['audio/m4a', 'audio/mp4'],
  ['audio/x-aac', 'audio/aac'],
  ['audio/x-flac', 'audio/flac'],
  ['audio/x-aiff', 'audio/aiff'],
]);

function classifyMediaType(rawMime?: string): ClassifiedMedia | undefined {
  if (typeof rawMime !== 'string' || !rawMime) return undefined;
  const baseMime = rawMime.split(';')[0].trim().toLowerCase();
  const normalizedImage = IMAGE_MIME_ALIASES.get(baseMime) ?? baseMime;
  const imgParsed = AtifImageMediaTypeSchema.safeParse(normalizedImage);
  if (imgParsed.success) {
    return {
      kind: 'image',
      mediaType: imgParsed.data,
      ext: IMAGE_EXTENSIONS[imgParsed.data],
    };
  }
  const normalizedAudio = AUDIO_MIME_ALIASES.get(baseMime) ?? baseMime;
  const audioParsed = AtifAudioMediaTypeSchema.safeParse(normalizedAudio);
  if (audioParsed.success) {
    return {
      kind: 'audio',
      mediaType: audioParsed.data,
      ext: AUDIO_EXTENSIONS[audioParsed.data],
    };
  }
  return undefined;
}

function inferMimeFromUrlExtension(url: string): string | undefined {
  let pathname = url.split(/[?#]/, 1)[0];
  try {
    pathname = new URL(url).pathname;
  } catch {
    // Relative path without a scheme; use the stripped path as-is.
  }
  const lastSlash = pathname.lastIndexOf('/');
  const lastSegment = lastSlash >= 0 ? pathname.slice(lastSlash + 1) : pathname;
  const lastDot = lastSegment.lastIndexOf('.');
  if (lastDot < 0) return undefined;
  const ext = lastSegment.slice(lastDot + 1).toLowerCase();
  return EXTENSION_TO_MIME.get(ext);
}

function isDataUri(url: string): boolean {
  return /^data:/i.test(url);
}

function decodeBase64DataUrl(url: string): Uint8Array | undefined {
  if (!isDataUri(url)) return undefined;
  const commaIdx = url.indexOf(',');
  if (commaIdx < 0) return undefined;

  const header = url.slice(5, commaIdx);
  const payload = url.slice(commaIdx + 1);
  const isBase64 = header
    .split(';')
    .some((t) => t.trim().toLowerCase() === 'base64');
  if (!isBase64) return undefined;

  const cleaned = payload.replace(/\s+/g, '');
  if (
    cleaned.length === 0 ||
    cleaned.length % 4 === 1 ||
    !/^[A-Za-z0-9+/]+={0,2}$/.test(cleaned) ||
    (cleaned.endsWith('=') && cleaned.length % 4 !== 0)
  ) {
    return undefined;
  }
  const buf = Buffer.from(cleaned, 'base64');
  return buf.length > 0 ? new Uint8Array(buf) : undefined;
}

function extractDataUrlMime(url: string): string | undefined {
  if (!isDataUri(url)) return undefined;
  const commaIdx = url.indexOf(',');
  if (commaIdx < 0) return undefined;
  const firstToken = url.slice(5, commaIdx).split(';', 1)[0].trim();
  return firstToken.includes('/') ? firstToken : undefined;
}

/**
 * Collects and deduplicates externalized inline `data:` media files across a
 * trajectory and its embedded subagents.
 */
export class AtifMediaCollector {
  private readonly filesByPath = new Map<string, AtifMediaFile>();

  /**
   * Converts a Genkit `MediaPart` into an ATIF `image` or `audio` content part.
   * Returns `undefined` when the media type is unsupported by ATIF v1.8 or a
   * `data:` URL cannot be decoded when externalization is enabled.
   */
  convertMediaPart(
    part: MediaPart,
    externalizeMedia: boolean
  ): AtifContentPart | undefined {
    if (typeof part?.media?.url !== 'string') {
      return undefined;
    }
    const url = part.media.url.trim();
    if (!url) {
      return undefined;
    }
    const trimmedContentType =
      typeof part.media.contentType === 'string'
        ? part.media.contentType.trim()
        : '';
    const isDataUrl = isDataUri(url);
    const rawMime =
      trimmedContentType ||
      (isDataUrl ? extractDataUrlMime(url) : inferMimeFromUrlExtension(url));
    const classified = classifyMediaType(rawMime);
    if (!classified) return undefined;

    let resolvedPath = url;
    if (isDataUrl && externalizeMedia) {
      const data = decodeBase64DataUrl(url);
      if (!data) return undefined;
      const digest = createHash('sha256').update(data).digest('hex');
      const dir = classified.kind === 'image' ? 'images' : 'audio';
      resolvedPath = `${dir}/${digest}.${classified.ext}`;
      if (!this.filesByPath.has(resolvedPath)) {
        this.filesByPath.set(resolvedPath, {
          path: resolvedPath,
          mediaType: classified.mediaType,
          data,
        });
      }
    }

    if (classified.kind === 'image') {
      return {
        type: 'image',
        source: {
          media_type: classified.mediaType,
          path: resolvedPath,
        },
      };
    }
    return {
      type: 'audio',
      source: {
        media_type: classified.mediaType,
        path: resolvedPath,
      },
    };
  }

  /** Returns all deduplicated media files collected so far. */
  getFiles(): AtifMediaFile[] {
    return Array.from(this.filesByPath.values());
  }
}

/** Options for {@link toAtifTrajectory}. */
export interface ToAtifTrajectoryOptions {
  /**
   * Override for `agent.version` (for example, the runtime's `genkitVersion`).
   * Falls back to `trajectory.metadata.agentVersion`, then `@genkit-ai/tools-common`'s version.
   */
  agentVersion?: string;
  /**
   * When `true` (default), inline `data:` image and audio URLs are extracted
   * into deduplicated relative files (`images/<sha256>.<ext>`, `audio/<sha256>.<ext>`)
   * returned alongside the ATIF document in `mediaFiles`.
   */
  externalizeMedia?: boolean;
}

/** Output returned by {@link toAtifTrajectory}. */
export interface AtifExportResult {
  /** Exported ATIF v1.8 root trajectory (including embedded subagents). */
  trajectory: AtifTrajectory;
  /** Deduplicated media files extracted from inline `data:` URLs. */
  mediaFiles: AtifMediaFile[];
}

interface ExportContext {
  bundle: TrajectoryBundle;
  agentVersionOverride?: string;
  externalizeMedia: boolean;
  mediaCollector: AtifMediaCollector;
  visiting: Set<string>;
}

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return typeof val === 'object' && val !== null && !Array.isArray(val);
}

function stripUndefined(
  obj: Record<string, unknown>
): Record<string, unknown> | undefined {
  const entries = Object.entries(obj).filter(([, v]) => v !== undefined);
  return entries.length > 0 ? Object.fromEntries(entries) : undefined;
}

function toIsoTimestamp(ms?: number): string | undefined {
  if (
    typeof ms !== 'number' ||
    !Number.isFinite(ms) ||
    ms <= 0 ||
    ms > MAX_RFC3339_TIMESTAMP_MS
  ) {
    return undefined;
  }
  const date = new Date(ms);
  return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
}

function isInteger(val: unknown): val is number {
  return typeof val === 'number' && Number.isInteger(val);
}

interface ConvertedParts {
  message: string | AtifContentPart[];
  hasMedia: boolean;
  reasoning?: string;
  unsupportedParts?: Part[];
}

function convertParts(
  parts: Part[],
  mediaCollector: AtifMediaCollector,
  externalizeMedia: boolean,
  extractReasoning: boolean
): ConvertedParts {
  const contentParts: AtifContentPart[] = [];
  const reasoningParts: string[] = [];
  const unsupportedParts: Part[] = [];
  let hasMedia = false;

  for (const part of parts) {
    if (extractReasoning && part.reasoning !== undefined) {
      if (part.reasoning.trim().length > 0) {
        reasoningParts.push(part.reasoning);
      }
    } else if (part.text !== undefined) {
      contentParts.push({ type: 'text', text: part.text });
    } else if (part.media !== undefined) {
      const converted = mediaCollector.convertMediaPart(part, externalizeMedia);
      if (converted) {
        hasMedia = true;
        contentParts.push(converted);
      } else {
        unsupportedParts.push(part);
      }
    } else {
      unsupportedParts.push(part);
    }
  }

  const message: string | AtifContentPart[] = hasMedia
    ? contentParts
    : contentParts.map((p) => (p.type === 'text' ? p.text : '')).join('\n');

  return {
    message,
    hasMedia,
    ...(reasoningParts.length > 0
      ? { reasoning: reasoningParts.join('\n\n') }
      : {}),
    ...(unsupportedParts.length > 0 ? { unsupportedParts } : {}),
  };
}

function convertStepMetrics(usage?: GenerationUsage): AtifMetrics | undefined {
  if (!usage) return undefined;
  const metrics: AtifMetrics = {
    ...(isInteger(usage.inputTokens)
      ? { prompt_tokens: usage.inputTokens }
      : {}),
    ...(isInteger(usage.outputTokens)
      ? { completion_tokens: usage.outputTokens }
      : {}),
    ...(isInteger(usage.cachedContentTokens)
      ? { cached_tokens: usage.cachedContentTokens }
      : {}),
    ...(isInteger(usage.thoughtsTokens)
      ? { extra: { genkit: { thoughtsTokens: usage.thoughtsTokens } } }
      : {}),
  };
  return Object.keys(metrics).length > 0 ? metrics : undefined;
}

function convertFinalMetrics(
  usage: GenerationUsage | undefined,
  totalSteps: number
): AtifFinalMetrics {
  return {
    ...(usage && isInteger(usage.inputTokens)
      ? { total_prompt_tokens: usage.inputTokens }
      : {}),
    ...(usage && isInteger(usage.outputTokens)
      ? { total_completion_tokens: usage.outputTokens }
      : {}),
    ...(usage && isInteger(usage.cachedContentTokens)
      ? { total_cached_tokens: usage.cachedContentTokens }
      : {}),
    total_steps: totalSteps,
    ...(usage && isInteger(usage.thoughtsTokens)
      ? { extra: { genkit: { thoughtsTokens: usage.thoughtsTokens } } }
      : {}),
  };
}

function convertToolDefinitions(
  tools: ToolDefinition[]
): Record<string, unknown>[] | undefined {
  if (tools.length === 0) return undefined;
  return tools.map((tool) => ({
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      ...(tool.inputSchema ? { parameters: tool.inputSchema } : {}),
    },
  }));
}

function uniqueCallId(baseId: string, usedIds: Set<string>): string {
  const candidateBase = baseId || 'call';
  let candidate = candidateBase;
  let suffix = 2;
  while (usedIds.has(candidate)) {
    candidate = `${candidateBase}-${suffix++}`;
  }
  usedIds.add(candidate);
  return candidate;
}

function resolveAgentVersion(traj: Trajectory, override?: string): string {
  if (override) return override;
  const metaVersion = traj.metadata?.agentVersion;
  if (typeof metaVersion === 'string' && metaVersion.length > 0) {
    return metaVersion;
  }
  return toolsCommonVersion;
}

function convertAction(
  action: TrajectoryAction,
  usedCallIds: Set<string>,
  embeddedSubagents: Map<string, AtifTrajectory>,
  ctx: ExportContext
): {
  toolCall: AtifToolCall;
  observationResult?: AtifObservationResult;
} {
  const callId = uniqueCallId(action.actionId, usedCallIds);
  const args: Record<string, unknown> =
    action.input === undefined
      ? {}
      : isPlainObject(action.input)
        ? action.input
        : { value: action.input };

  let subagentRefs: AtifSubagentTrajectoryRef[] | undefined;
  if (action.type === 'subagent' && action.subtrajectoryId) {
    const subTraj = ctx.bundle.trajectories[action.subtrajectoryId];
    if (subTraj && !ctx.visiting.has(subTraj.trajectoryId)) {
      if (!embeddedSubagents.has(subTraj.trajectoryId)) {
        embeddedSubagents.set(
          subTraj.trajectoryId,
          convertTrajectory(subTraj, false, ctx)
        );
      }
      subagentRefs = [{ trajectory_id: subTraj.trajectoryId }];
    }
  }

  let resultContent: string | AtifContentPart[] | undefined;
  let unsupportedParts: Part[] | undefined;
  let multipartOutput: unknown;

  if (action.content && action.content.length > 0) {
    const converted = convertParts(
      action.content,
      ctx.mediaCollector,
      ctx.externalizeMedia,
      false
    );
    unsupportedParts = converted.unsupportedParts;
    if (
      converted.hasMedia ||
      (typeof converted.message === 'string' && converted.message.length > 0)
    ) {
      resultContent = converted.message;
      // Preserve structured `output` when `content` already occupies `result.content`.
      if (action.output !== undefined) {
        multipartOutput = action.output;
      }
    }
  }

  if (resultContent === undefined && action.output !== undefined) {
    resultContent =
      typeof action.output === 'string'
        ? action.output
        : JSON.stringify(action.output);
  } else if (resultContent === undefined && action.error) {
    resultContent = action.error.message;
  }

  const hasObservation =
    resultContent !== undefined ||
    subagentRefs !== undefined ||
    action.error !== undefined ||
    action.interrupt !== undefined ||
    action.resume !== undefined ||
    action.status !== 'in-progress';

  const actionGenkitExtra = stripUndefined({
    spanId: action.spanId,
    type: action.type !== 'tool' ? action.type : undefined,
    status: action.status,
    error: action.error,
    startTime: action.startTime,
    endTime: action.endTime,
    interrupt: action.interrupt,
    resume: action.resume,
    metadata: action.metadata,
    unsupportedParts,
    output: multipartOutput,
  });

  const toolCall: AtifToolCall = {
    tool_call_id: callId,
    function_name: action.name,
    arguments: args,
    ...(!hasObservation && actionGenkitExtra
      ? { extra: { genkit: actionGenkitExtra } }
      : {}),
  };

  if (!hasObservation) {
    return { toolCall };
  }

  const observationResult: AtifObservationResult = {
    source_call_id: callId,
    ...(resultContent !== undefined ? { content: resultContent } : {}),
    ...(subagentRefs ? { subagent_trajectory_ref: subagentRefs } : {}),
    ...(actionGenkitExtra ? { extra: { genkit: actionGenkitExtra } } : {}),
  };

  return { toolCall, observationResult };
}

function convertStep(
  step: TrajectoryStep,
  stepId: number,
  defaultModelName: string | undefined,
  embeddedSubagents: Map<string, AtifTrajectory>,
  ctx: ExportContext
): AtifStep {
  const isAgent = step.source === 'agent';
  const converted = convertParts(
    step.content,
    ctx.mediaCollector,
    ctx.externalizeMedia,
    isAgent
  );

  const toolCalls: AtifToolCall[] = [];
  const observationResults: AtifObservationResult[] = [];
  if (isAgent && step.actions.length > 0) {
    const usedCallIds = new Set<string>();
    for (const action of step.actions) {
      const { toolCall, observationResult } = convertAction(
        action,
        usedCallIds,
        embeddedSubagents,
        ctx
      );
      toolCalls.push(toolCall);
      if (observationResult) {
        observationResults.push(observationResult);
      }
    }
  }

  const metrics = isAgent ? convertStepMetrics(step.usage) : undefined;
  const timestamp = toIsoTimestamp(step.startTime);
  const latencyMs =
    step.startTime > 0 && step.endTime >= step.startTime
      ? step.endTime - step.startTime
      : undefined;

  const genkitExtra = stripUndefined({
    stepId: step.stepId,
    traceId: step.traceId,
    spanId: step.spanId,
    turnIndex: step.turnIndex,
    latencyMs,
    finishReason: step.finishReason,
    error: step.error,
    metadata: step.metadata,
    unsupportedParts: converted.unsupportedParts,
  });

  const stepExtra = stripUndefined({
    context_management: step.metadata?.compaction,
    genkit: genkitExtra,
  });

  return {
    step_id: stepId,
    ...(timestamp ? { timestamp } : {}),
    source: step.source,
    ...(isAgent && step.model && step.model !== defaultModelName
      ? { model_name: step.model }
      : {}),
    message: converted.message,
    ...(isAgent && converted.reasoning !== undefined
      ? { reasoning_content: converted.reasoning }
      : {}),
    ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
    ...(observationResults.length > 0
      ? { observation: { results: observationResults } }
      : {}),
    ...(metrics ? { metrics } : {}),
    ...(stepExtra ? { extra: stepExtra } : {}),
  };
}

function convertTrajectory(
  traj: Trajectory,
  isRoot: boolean,
  ctx: ExportContext
): AtifTrajectory {
  ctx.visiting.add(traj.trajectoryId);
  try {
    const defaultModelName = traj.steps.find(
      (s) => s.source === 'agent' && s.model
    )?.model;

    const toolDefinitions = convertToolDefinitions(traj.tools);
    const agent: AtifAgent = {
      name: traj.agentName || DEFAULT_AGENT_NAME,
      version: resolveAgentVersion(traj, ctx.agentVersionOverride),
      ...(defaultModelName ? { model_name: defaultModelName } : {}),
      ...(toolDefinitions ? { tool_definitions: toolDefinitions } : {}),
    };

    const embeddedSubagents = new Map<string, AtifTrajectory>();
    const atifSteps: AtifStep[] = [];

    if (traj.systemInstructions) {
      const sysTimestamp = toIsoTimestamp(traj.startTime);
      atifSteps.push({
        step_id: 1,
        ...(sysTimestamp ? { timestamp: sysTimestamp } : {}),
        source: 'system',
        message: traj.systemInstructions,
        extra: { genkit: { systemInstructions: true } },
      });
    }

    for (const step of traj.steps) {
      atifSteps.push(
        convertStep(
          step,
          atifSteps.length + 1,
          defaultModelName,
          embeddedSubagents,
          ctx
        )
      );
    }

    // ATIF requires at least one step.
    if (atifSteps.length === 0) {
      const fallbackTimestamp = toIsoTimestamp(traj.startTime);
      atifSteps.push({
        step_id: 1,
        ...(fallbackTimestamp ? { timestamp: fallbackTimestamp } : {}),
        source: 'agent',
        message: '',
        extra: { genkit: { placeholder: true } },
      });
    }

    const genkitExtra = stripUndefined({
      status: traj.status,
      finishReason: traj.finishReason,
      error: traj.error,
      metadata: traj.metadata,
    });

    const subagentList = Array.from(embeddedSubagents.values());

    return {
      schema_version: ATIF_SCHEMA_VERSION,
      ...(isRoot && ctx.bundle.sessionId
        ? { session_id: ctx.bundle.sessionId }
        : {}),
      trajectory_id: traj.trajectoryId,
      agent,
      steps: atifSteps,
      final_metrics: convertFinalMetrics(traj.usage, atifSteps.length),
      ...(genkitExtra ? { extra: { genkit: genkitExtra } } : {}),
      ...(subagentList.length > 0
        ? { subagent_trajectories: subagentList }
        : {}),
    };
  } finally {
    ctx.visiting.delete(traj.trajectoryId);
  }
}

/**
 * Converts a Genkit `TrajectoryBundle` into an ATIF v1.8 trajectory document
 * along with any deduplicated media files extracted from inline `data:` URLs.
 */
export function toAtifTrajectory(
  bundle: TrajectoryBundle,
  options?: ToAtifTrajectoryOptions
): AtifExportResult {
  const root = bundle.trajectories[bundle.rootTrajectoryId];
  if (!root) {
    throw new Error(
      `Root trajectory '${bundle.rootTrajectoryId}' not found in bundle.`
    );
  }

  const mediaCollector = new AtifMediaCollector();
  const trajectory = convertTrajectory(root, true, {
    bundle,
    agentVersionOverride: options?.agentVersion,
    externalizeMedia: options?.externalizeMedia ?? true,
    mediaCollector,
    visiting: new Set<string>(),
  });

  return {
    trajectory,
    mediaFiles: mediaCollector.getFiles(),
  };
}
