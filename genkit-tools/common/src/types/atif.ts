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

import { z } from 'zod';

/** Current ATIF (Agent Trajectory Interchange Format) specification version. */
export const ATIF_SCHEMA_VERSION = 'ATIF-v1.8' as const;

export const AtifImageMediaTypeSchema = z.enum([
  'image/jpeg',
  'image/png',
  'image/gif',
  'image/webp',
]);
export type AtifImageMediaType = z.infer<typeof AtifImageMediaTypeSchema>;

export const AtifAudioMediaTypeSchema = z.enum([
  'audio/wav',
  'audio/mpeg',
  'audio/mp4',
  'audio/aac',
  'audio/ogg',
  'audio/flac',
  'audio/webm',
  'audio/aiff',
]);
export type AtifAudioMediaType = z.infer<typeof AtifAudioMediaTypeSchema>;

export const AtifImageSourceSchema = z
  .object({
    media_type: AtifImageMediaTypeSchema,
    path: z.string(),
  })
  .strict();
export type AtifImageSource = z.infer<typeof AtifImageSourceSchema>;

export const AtifAudioSourceSchema = z
  .object({
    media_type: AtifAudioMediaTypeSchema,
    path: z.string(),
    duration_sec: z.number().nonnegative().nullish(),
  })
  .strict();
export type AtifAudioSource = z.infer<typeof AtifAudioSourceSchema>;

export const AtifContentPartSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('text'), text: z.string() }).strict(),
  z
    .object({ type: z.literal('image'), source: AtifImageSourceSchema })
    .strict(),
  z
    .object({ type: z.literal('audio'), source: AtifAudioSourceSchema })
    .strict(),
]);
export type AtifContentPart = z.infer<typeof AtifContentPartSchema>;

export const AtifToolCallSchema = z
  .object({
    tool_call_id: z.string(),
    function_name: z.string(),
    arguments: z.record(z.string(), z.unknown()),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();
export type AtifToolCall = z.infer<typeof AtifToolCallSchema>;

export const AtifSubagentTrajectoryRefSchema = z
  .object({
    trajectory_id: z.string().nullish(),
    session_id: z.string().nullish(),
    trajectory_path: z.string().nullish(),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();
export type AtifSubagentTrajectoryRef = z.infer<
  typeof AtifSubagentTrajectoryRefSchema
>;

export const AtifObservationResultSchema = z
  .object({
    source_call_id: z.string().nullish(),
    content: z.union([z.string(), z.array(AtifContentPartSchema)]).nullish(),
    subagent_trajectory_ref: z.array(AtifSubagentTrajectoryRefSchema).nullish(),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();
export type AtifObservationResult = z.infer<typeof AtifObservationResultSchema>;

export const AtifObservationSchema = z
  .object({
    results: z.array(AtifObservationResultSchema),
  })
  .strict();
export type AtifObservation = z.infer<typeof AtifObservationSchema>;

export const AtifMetricsSchema = z
  .object({
    prompt_tokens: z.number().int().nullish(),
    completion_tokens: z.number().int().nullish(),
    cached_tokens: z.number().int().nullish(),
    cost_usd: z.number().nullish(),
    prompt_token_ids: z.array(z.number().int()).nullish(),
    completion_token_ids: z.array(z.number().int()).nullish(),
    logprobs: z.array(z.number()).nullish(),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();
export type AtifMetrics = z.infer<typeof AtifMetricsSchema>;

export const AtifStepSchema = z
  .object({
    step_id: z.number().int().min(1),
    timestamp: z.string().datetime({ offset: true, local: true }).nullish(),
    source: z.enum(['system', 'user', 'agent']),
    model_name: z.string().nullish(),
    reasoning_effort: z.union([z.string(), z.number()]).nullish(),
    message: z.union([z.string(), z.array(AtifContentPartSchema)]),
    reasoning_content: z.string().nullish(),
    tool_calls: z.array(AtifToolCallSchema).nullish(),
    observation: AtifObservationSchema.nullish(),
    metrics: AtifMetricsSchema.nullish(),
    is_copied_context: z.boolean().nullish(),
    llm_call_count: z.number().int().min(0).nullish(),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();
export type AtifStep = z.infer<typeof AtifStepSchema>;

export const AtifAgentSchema = z
  .object({
    name: z.string(),
    version: z.string(),
    model_name: z.string().nullish(),
    tool_definitions: z.array(z.record(z.string(), z.unknown())).nullish(),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();
export type AtifAgent = z.infer<typeof AtifAgentSchema>;

export const AtifFinalMetricsSchema = z
  .object({
    total_prompt_tokens: z.number().int().nullish(),
    total_completion_tokens: z.number().int().nullish(),
    total_cached_tokens: z.number().int().nullish(),
    total_cost_usd: z.number().nullish(),
    total_steps: z.number().int().min(0).nullish(),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();
export type AtifFinalMetrics = z.infer<typeof AtifFinalMetricsSchema>;

const AtifTrajectoryBaseSchema = z
  .object({
    schema_version: z.literal(ATIF_SCHEMA_VERSION),
    session_id: z.string().nullish(),
    trajectory_id: z.string().nullish(),
    agent: AtifAgentSchema,
    steps: z.array(AtifStepSchema).min(1),
    notes: z.string().nullish(),
    final_metrics: AtifFinalMetricsSchema.nullish(),
    continued_trajectory_ref: z.string().nullish(),
    extra: z.record(z.string(), z.unknown()).nullish(),
  })
  .strict();

/** Complete ATIF v1.8 trajectory document. */
export type AtifTrajectory = z.infer<typeof AtifTrajectoryBaseSchema> & {
  subagent_trajectories?: AtifTrajectory[] | null;
};

export const AtifTrajectorySchema: z.ZodType<AtifTrajectory> =
  AtifTrajectoryBaseSchema.extend({
    subagent_trajectories: z
      .array(z.lazy(() => AtifTrajectorySchema))
      .nullish(),
  }).strict();

/**
 * A binary media asset referenced alongside an ATIF trajectory document.
 */
export interface AtifMediaFile {
  /** Relative path referenced in the ATIF document (e.g. `images/screenshot.png`). */
  path: string;
  /** Canonical ATIF MIME type (e.g. `image/png`, `audio/mpeg`). */
  mediaType: AtifImageMediaType | AtifAudioMediaType;
  /** Decoded binary bytes of the media file. */
  data: Uint8Array;
}
