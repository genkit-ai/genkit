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

import type {
  MessageData,
  NestedSpanData,
  Part,
  ToolRequestPart,
  TrajectoryAction,
} from '../../types/index.js';
import {
  getSpanName,
  getSpanStatus,
  parseSpanJson,
  shortToolName,
} from '../trace.js';
import {
  normalizeParts,
  parseSpanObject,
  takeMatchingByRefOrName,
  type ParsedSpanInput,
  type ParsedSpanOutput,
} from './span-parser.js';

/** A user/caller decision resuming an interrupted tool request (`respond` or `restart`). */
export interface ResumeDecision {
  name: string;
  ref?: string;
  strategy: 'respond' | 'restart';
  payload?: unknown;
  output?: unknown;
  content?: Part[];
}

function toRespondDecision(part?: Part): ResumeDecision | undefined {
  const tr = part?.toolResponse;
  if (!tr || typeof tr.name !== 'string') {
    return undefined;
  }
  const content = Array.isArray(tr.content)
    ? normalizeParts(tr.content)
    : undefined;
  return {
    name: tr.name,
    ref: tr.ref,
    strategy: 'respond',
    payload: tr.output,
    output: tr.output,
    ...(content && content.length > 0 ? { content } : {}),
  };
}

function toRestartDecision(
  part?: Part,
  fallbackToInput = false
): ResumeDecision | undefined {
  const tr = part?.toolRequest;
  if (!tr || typeof tr.name !== 'string') {
    return undefined;
  }
  const resumedMeta = part.metadata?.['resumed'];
  if (!fallbackToInput && resumedMeta === undefined) {
    return undefined;
  }
  return {
    name: tr.name,
    ref: tr.ref,
    strategy: 'restart',
    payload: resumedMeta ?? tr.input,
  };
}

/** Extracts resume decisions from an `AgentInput` or `GenerateActionOptions` input object. */
export function extractResumeDecisionsFromInput(
  input?: ParsedSpanInput
): ResumeDecision[] {
  const resume = input && 'resume' in input ? input.resume : undefined;
  if (!resume || typeof resume !== 'object') {
    return [];
  }
  const decisions: ResumeDecision[] = [];
  if (Array.isArray(resume.respond)) {
    for (const part of resume.respond) {
      const dec = toRespondDecision(part);
      if (dec) {
        decisions.push(dec);
      }
    }
  }
  if (Array.isArray(resume.restart)) {
    for (const part of resume.restart) {
      const dec = toRestartDecision(part, true);
      if (dec) {
        decisions.push(dec);
      }
    }
  }
  return decisions;
}

function extractMessageResumeDecisions(
  messages?: Array<MessageData | null | undefined>
): {
  explicit: ResumeDecision[];
  resumedToolFallbacks: ResumeDecision[];
} {
  if (!Array.isArray(messages)) {
    return { explicit: [], resumedToolFallbacks: [] };
  }
  const explicit: ResumeDecision[] = [];
  const resumedToolFallbacks: ResumeDecision[] = [];
  for (const msg of messages) {
    if (!Array.isArray(msg?.content)) {
      continue;
    }
    const isResumedToolMsg =
      msg.role === 'tool' && Boolean(msg.metadata?.['resumed']);
    for (const part of msg.content as Array<Part | null | undefined>) {
      if (!part || part.metadata?.['source'] === 'pending') {
        continue;
      }
      if (msg.role === 'tool' && part.metadata?.['interruptResponse']) {
        const dec = toRespondDecision(part);
        if (dec) {
          explicit.push(dec);
        }
      } else if (isResumedToolMsg) {
        const dec = toRespondDecision(part);
        if (dec) {
          resumedToolFallbacks.push(dec);
        }
      } else if (msg.role === 'model') {
        const dec = toRestartDecision(part);
        if (dec) {
          explicit.push(dec);
        }
      }
    }
  }
  return { explicit, resumedToolFallbacks };
}

/** Collects deduplicated HITL resume decisions across parsed span inputs in a scope. */
export function collectScopeResumeDecisions(
  inputs: Array<ParsedSpanInput | null | undefined>
): ResumeDecision[] {
  const decisions: ResumeDecision[] = [];
  const seenKeys = new Set<string>();
  const fallbacks: ResumeDecision[] = [];

  const pushUnique = (dec: ResumeDecision) => {
    const key = `${dec.strategy}:${dec.ref || ''}:${shortToolName(dec.name)}:${JSON.stringify(dec.payload)}`;
    if (!seenKeys.has(key)) {
      seenKeys.add(key);
      decisions.push(dec);
    }
  };

  for (const input of inputs) {
    if (!input) {
      continue;
    }
    for (const dec of extractResumeDecisionsFromInput(input)) {
      pushUnique(dec);
    }
    const msgDecisions = extractMessageResumeDecisions(
      'messages' in input ? input.messages : undefined
    );
    for (const dec of msgDecisions.explicit) {
      pushUnique(dec);
    }
    fallbacks.push(...msgDecisions.resumedToolFallbacks);
  }

  for (const fb of fallbacks) {
    const fbName = shortToolName(fb.name);
    const alreadyCovered = decisions.some((d) =>
      fb.ref && d.ref ? d.ref === fb.ref : shortToolName(d.name) === fbName
    );
    if (!alreadyCovered) {
      pushUnique(fb);
    }
  }
  return decisions;
}

function findInAncestors<T>(
  span: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>,
  mapper: (out: ParsedSpanOutput) => T | undefined
): T | undefined {
  let curr = parentMap.get(span.spanId);
  const visited = new Set<string>();
  while (curr && !visited.has(curr.spanId)) {
    visited.add(curr.spanId);
    const out = parseSpanObject<ParsedSpanOutput>(
      curr.attributes['genkit:output']
    );
    if (out) {
      const match = mapper(out);
      if (match !== undefined) {
        return match;
      }
    }
    curr = parentMap.get(curr.spanId);
  }
  return undefined;
}

/** Checks whether an enclosing generate/turn span reported `finishReason === 'interrupted'`. */
export function isEnclosingTurnInterrupted(
  span: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>
): boolean {
  return (
    findInAncestors(span, parentMap, (out) =>
      out.finishReason !== undefined
        ? out.finishReason === 'interrupted'
        : undefined
    ) ?? false
  );
}

function findEnclosingInterruptMetadata(
  span: NestedSpanData,
  parentMap: ReadonlyMap<string, NestedSpanData>,
  toolName: string,
  ref?: string
): unknown {
  const result = findInAncestors<{ metadata: unknown }>(
    span,
    parentMap,
    (out) => {
      const msg = out.message ?? out.candidates?.[0]?.message;
      if (Array.isArray(msg?.content)) {
        const matchedPart = (
          msg.content as Array<Part | null | undefined>
        ).find(
          (p) =>
            p?.toolRequest?.name === toolName &&
            (ref === undefined || p.toolRequest.ref === ref) &&
            p.metadata?.['interrupt'] !== undefined
        );
        if (matchedPart) {
          return { metadata: matchedPart.metadata?.['interrupt'] };
        }
      }
      if (
        out.finishReason !== undefined &&
        out.finishReason !== 'interrupted'
      ) {
        return { metadata: undefined };
      }
      return undefined;
    }
  );
  return result?.metadata;
}

/**
 * Determines whether a tool request triggered a human-in-the-loop (HITL) interrupt
 * and resolves the interrupt metadata payload when present.
 */
export function resolveToolInterrupt(params: {
  reqPart: ToolRequestPart;
  modelSpan: NestedSpanData;
  parentMap: ReadonlyMap<string, NestedSpanData>;
  matchedToolSpan: NestedSpanData | undefined;
  toolSpanErrAttr: string | undefined;
  finishReason: string | undefined;
  actionOutput: unknown;
}): { isInterrupted: boolean; interrupt?: unknown } {
  const {
    reqPart,
    modelSpan,
    parentMap,
    matchedToolSpan,
    toolSpanErrAttr,
    finishReason,
    actionOutput,
  } = params;
  const req = reqPart.toolRequest;

  const partMeta =
    reqPart.metadata?.['interrupt'] ?? reqPart.metadata?.['resolvedInterrupt'];
  if (partMeta !== undefined) {
    return { isInterrupted: true, interrupt: partMeta };
  }

  const spanInterruptAttr = parseSpanJson(
    matchedToolSpan?.attributes['genkit:metadata:interrupt']
  );
  if (spanInterruptAttr !== undefined) {
    return { isInterrupted: true, interrupt: spanInterruptAttr };
  }

  if (toolSpanErrAttr?.includes('ToolInterruptError')) {
    return { isInterrupted: true, interrupt: true };
  }

  const enclosingMeta = findEnclosingInterruptMetadata(
    modelSpan,
    parentMap,
    req.name,
    req.ref
  );
  if (enclosingMeta !== undefined) {
    return { isInterrupted: true, interrupt: enclosingMeta };
  }

  const turnInterrupted =
    finishReason === 'interrupted' ||
    isEnclosingTurnInterrupted(modelSpan, parentMap);
  const inferred =
    turnInterrupted &&
    (actionOutput === undefined ||
      (matchedToolSpan !== undefined &&
        getSpanStatus(matchedToolSpan) === '✖'));
  return inferred
    ? { isInterrupted: true, interrupt: true }
    : { isInterrupted: false };
}

/** Claims the first unclaimed restarted tool span matching `reqShortName` (preferring spans at or after `afterTimestamp`). */
export function claimRestartedToolSpan(
  reqShortName: string,
  toolSpans: NestedSpanData[],
  claimedToolSpanIds: Set<string>,
  afterTimestamp?: number
): NestedSpanData | undefined {
  const candidates = toolSpans.filter(
    (ts) =>
      !claimedToolSpanIds.has(ts.spanId) &&
      ts.attributes['genkit:metadata:resumed'] !== undefined &&
      shortToolName(getSpanName(ts)) === reqShortName
  );
  const restartedSpan =
    (afterTimestamp !== undefined
      ? candidates.find((ts) => ts.startTime >= afterTimestamp)
      : undefined) ?? candidates.at(0);
  if (restartedSpan) {
    claimedToolSpanIds.add(restartedSpan.spanId);
  }
  return restartedSpan;
}

/** Pairs an interrupted action with an in-trace `ResumeDecision` (and restarted tool span if applicable). */
export function resolveInTraceInterruptResume(params: {
  reqRef: string | undefined;
  reqShortName: string;
  resumeDecisions: ResumeDecision[];
  toolSpans: NestedSpanData[];
  claimedToolSpanIds: Set<string>;
  actionOutput: unknown;
  actionContent: Part[] | undefined;
  afterTimestamp?: number;
}): {
  resumeInfo?: TrajectoryAction['resume'];
  resolvedOutput: unknown;
  resolvedContent?: Part[];
  restartedSpan?: NestedSpanData;
} {
  const {
    reqRef,
    reqShortName,
    resumeDecisions,
    toolSpans,
    claimedToolSpanIds,
    afterTimestamp,
  } = params;
  let resolvedOutput = params.actionOutput;
  let resolvedContent = params.actionContent;

  const decision = takeMatchingByRefOrName(
    resumeDecisions,
    reqRef,
    reqShortName,
    (d) => d.ref,
    (d) => d.name
  );
  if (!decision) {
    return { resolvedOutput, resolvedContent };
  }

  resolvedOutput ??= decision.output;
  resolvedContent ??= decision.content;
  const restartedSpan =
    decision.strategy === 'restart'
      ? claimRestartedToolSpan(
          reqShortName,
          toolSpans,
          claimedToolSpanIds,
          afterTimestamp
        )
      : undefined;

  return {
    resolvedOutput,
    ...(resolvedContent ? { resolvedContent } : {}),
    ...(restartedSpan ? { restartedSpan } : {}),
    resumeInfo: {
      strategy: decision.strategy,
      ...(decision.payload !== undefined ? { payload: decision.payload } : {}),
    },
  };
}
