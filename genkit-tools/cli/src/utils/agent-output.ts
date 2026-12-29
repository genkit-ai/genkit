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

import type { AgentOutput, Artifact, Part } from '@genkit-ai/tools-common';
import { formatByteSize, isRecord } from '@genkit-ai/tools-common/utils';
import * as clc from 'colorette';

const AGENT_OUTPUT_KEYS = [
  'sessionId',
  'snapshotId',
  'state',
  'message',
  'artifacts',
  'finishReason',
  'error',
  'usage',
] as const;

/** Human-readable output split across primary `stdout` payload and `stderr` metadata/summaries. */
export interface FormattedAgentOutput {
  /** Primary formatted assistant response content for `stdout`, omitted when empty. */
  stdout?: string;
  /** Footer lines (artifacts, client state notice, session/run metadata) for `stderr`. */
  stderr: string[];
}

/**
 * Returns `true` when `value` is a plain object containing at least one
 * recognized {@link AgentOutput} property.
 */
export function isAgentOutput(value: unknown): value is AgentOutput {
  return (
    isRecord(value) && AGENT_OUTPUT_KEYS.some((key) => value[key] !== undefined)
  );
}

/**
 * Returns `true` when `value` is an {@link AgentOutput} whose `finishReason`
 * is `'failed'`.
 */
export function isFailedAgentOutput(value: unknown): boolean {
  return isRecord(value) && value['finishReason'] === 'failed';
}

interface ParsedDataUri {
  contentType?: string;
  bytes: number;
}

function parseDataUri(url: string): ParsedDataUri | undefined {
  if (!url.startsWith('data:')) {
    return undefined;
  }
  const commaIndex = url.indexOf(',');
  if (commaIndex === -1) {
    return { bytes: 0 };
  }
  const header = url.slice('data:'.length, commaIndex);
  const payload = url.slice(commaIndex + 1);
  const isBase64 = header.endsWith(';base64');
  const rawType = isBase64
    ? header.slice(0, -';base64'.length)
    : header.split(';')[0];
  const contentType = rawType.trim() || undefined;
  const bytes = isBase64
    ? Buffer.byteLength(payload, 'base64')
    : Buffer.byteLength(payload, 'utf8');
  return { contentType, bytes };
}

function formatMediaPart(media: { contentType?: string; url: string }): string {
  const dataUri = parseDataUri(media.url);
  if (dataUri) {
    const contentType = media.contentType || dataUri.contentType || 'unknown';
    return `[media: ${contentType}, ${formatByteSize(dataUri.bytes)}]`;
  }
  if (media.contentType) {
    return `[media: ${media.contentType}, ${media.url}]`;
  }
  return `[media: ${media.url}]`;
}

function formatPart(part: unknown): string | undefined {
  if (!isRecord(part)) {
    return undefined;
  }

  // Omit thought/thinking custom parts (e.g. custom.thought) and reasoning parts by default.
  if (isRecord(part['custom']) && 'thought' in part['custom']) {
    return undefined;
  }

  if (typeof part['text'] === 'string') {
    return part['text'].length > 0 ? part['text'] : undefined;
  }

  if (typeof part['reasoning'] === 'string') {
    return undefined;
  }

  if (isRecord(part['media']) && typeof part['media']['url'] === 'string') {
    return formatMediaPart({
      contentType:
        typeof part['media']['contentType'] === 'string'
          ? part['media']['contentType']
          : undefined,
      url: part['media']['url'],
    });
  }

  if (
    isRecord(part['toolRequest']) &&
    typeof part['toolRequest']['name'] === 'string'
  ) {
    const input =
      part['toolRequest']['input'] !== undefined
        ? JSON.stringify(part['toolRequest']['input'])
        : '';
    return `[toolRequest: ${part['toolRequest']['name']}(${input})]`;
  }

  if (
    isRecord(part['toolResponse']) &&
    typeof part['toolResponse']['name'] === 'string'
  ) {
    const output =
      part['toolResponse']['output'] !== undefined
        ? JSON.stringify(part['toolResponse']['output'])
        : '';
    return `[toolResponse: ${part['toolResponse']['name']}(${output})]`;
  }

  if (
    isRecord(part['resource']) &&
    typeof part['resource']['uri'] === 'string'
  ) {
    return `[resource: ${part['resource']['uri']}]`;
  }

  if (part['data'] !== undefined) {
    return typeof part['data'] === 'string'
      ? part['data']
      : JSON.stringify(part['data'], undefined, 2);
  }

  if (isRecord(part['custom']) && Object.keys(part['custom']).length > 0) {
    return JSON.stringify(part['custom'], undefined, 2);
  }

  return undefined;
}

function measurePartBytes(part: Part): number {
  if (!isRecord(part)) {
    return 0;
  }
  if (typeof part['text'] === 'string') {
    return Buffer.byteLength(part['text'], 'utf8');
  }
  if (isRecord(part['media']) && typeof part['media']['url'] === 'string') {
    const dataUri = parseDataUri(part['media']['url']);
    return dataUri
      ? dataUri.bytes
      : Buffer.byteLength(part['media']['url'], 'utf8');
  }
  if (part['data'] !== undefined) {
    const serialized =
      typeof part['data'] === 'string'
        ? part['data']
        : (JSON.stringify(part['data']) ?? '');
    return Buffer.byteLength(serialized, 'utf8');
  }
  if (
    isRecord(part['resource']) &&
    typeof part['resource']['uri'] === 'string'
  ) {
    return Buffer.byteLength(part['resource']['uri'], 'utf8');
  }
  return Buffer.byteLength(JSON.stringify(part) ?? '', 'utf8');
}

function inferPartContentType(part: Part): string | undefined {
  if (!isRecord(part)) {
    return undefined;
  }
  if (isRecord(part['media']) && typeof part['media']['url'] === 'string') {
    if (
      typeof part['media']['contentType'] === 'string' &&
      part['media']['contentType']
    ) {
      return part['media']['contentType'];
    }
    return parseDataUri(part['media']['url'])?.contentType ?? 'media';
  }
  if (typeof part['text'] === 'string') {
    return 'text/plain';
  }
  if (part['data'] !== undefined) {
    return 'application/json';
  }
  if (
    isRecord(part['resource']) &&
    typeof part['resource']['uri'] === 'string'
  ) {
    return 'resource';
  }
  return undefined;
}

function formatArtifactLine(artifact: Artifact): string {
  const name =
    typeof artifact.name === 'string' && artifact.name.length > 0
      ? artifact.name
      : '(unnamed)';
  const parts = Array.isArray(artifact.parts) ? artifact.parts : [];
  const contentTypes = new Set<string>();
  let totalBytes = 0;

  for (const part of parts) {
    const contentType = inferPartContentType(part);
    if (contentType) {
      contentTypes.add(contentType);
    }
    totalBytes += measurePartBytes(part);
  }

  const typeLabel =
    contentTypes.size > 0 ? [...contentTypes].join(', ') : 'unknown';
  return `  - ${name} (${typeLabel}, ${formatByteSize(totalBytes)})`;
}

/**
 * Formats a Genkit {@link AgentOutput} into clean human-readable output for
 * `genkit agent run`, sending primary assistant content to `stdout` and
 * artifacts, client-state notices, and session/run metadata to `stderr`.
 */
export function formatAgentOutput(
  output: AgentOutput,
  traceId?: string
): FormattedAgentOutput {
  const renderedParts: string[] = [];
  if (isRecord(output.message) && Array.isArray(output.message.content)) {
    for (const part of output.message.content) {
      const formatted = formatPart(part);
      if (formatted !== undefined) {
        renderedParts.push(formatted);
      }
    }
  }

  const stderr: string[] = [];

  if (Array.isArray(output.artifacts) && output.artifacts.length > 0) {
    stderr.push(clc.cyan('Artifacts:'));
    for (const artifact of output.artifacts) {
      if (isRecord(artifact)) {
        stderr.push(formatArtifactLine(artifact));
      }
    }
  }

  if (isRecord(output.state)) {
    const messageCount = Array.isArray(output.state.messages)
      ? output.state.messages.length
      : 0;
    const messageLabel = messageCount === 1 ? 'message' : 'messages';
    stderr.push(
      `Client state omitted (${messageCount} ${messageLabel}); pass --json or --output <file> to capture it for follow-up turns.`
    );
  }

  if (typeof output.sessionId === 'string' && output.sessionId) {
    stderr.push(`${clc.cyan('Session ID:')} ${output.sessionId}`);
  }
  if (typeof output.snapshotId === 'string' && output.snapshotId) {
    stderr.push(`${clc.cyan('Snapshot ID:')} ${output.snapshotId}`);
  }

  let errorSummary: string | undefined;
  if (
    isRecord(output.error) &&
    typeof output.error.message === 'string' &&
    output.error.message
  ) {
    errorSummary =
      typeof output.error.status === 'string' && output.error.status
        ? `${output.error.status}: ${output.error.message}`
        : output.error.message;
  }

  if (typeof output.finishReason === 'string' && output.finishReason) {
    const finishDetail = errorSummary
      ? `${output.finishReason} (${errorSummary})`
      : output.finishReason;
    const formattedFinish =
      output.finishReason === 'failed' ? clc.red(finishDetail) : finishDetail;
    stderr.push(`${clc.cyan('Finish Reason:')} ${formattedFinish}`);
  } else if (errorSummary) {
    stderr.push(`${clc.red('Error:')} ${errorSummary}`);
  }

  if (traceId) {
    stderr.push(`${clc.cyan('Trace ID:')} ${traceId}`);
  }

  return {
    ...(renderedParts.length > 0 ? { stdout: renderedParts.join('\n') } : {}),
    stderr,
  };
}
