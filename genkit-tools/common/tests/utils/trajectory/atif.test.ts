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

import { describe, expect, it } from 'vitest';
import {
  ATIF_SCHEMA_VERSION,
  AtifTrajectorySchema,
} from '../../../src/types/atif.js';
import {
  AtifMediaCollector,
  toAtifTrajectory,
} from '../../../src/utils/trajectory/atif.js';
import { version as toolsCommonVersion } from '../../../src/utils/version.js';
import {
  MOCK_MP3_BYTES,
  MOCK_MP3_DATA_URL,
  MOCK_MP3_SHA256,
  MOCK_PNG_BYTES,
  MOCK_PNG_DATA_URL,
  MOCK_PNG_SHA256,
  makeBundle,
  makeStep,
} from '../../fixtures/trajectory.js';

describe('AtifMediaCollector', () => {
  it('externalizes inline data URLs into SHA-256 paths and normalizes MIME aliases', () => {
    const collector = new AtifMediaCollector();

    const imgPart = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: 'image/png' } },
      true
    );
    const audioPart = collector.convertMediaPart(
      { media: { url: MOCK_MP3_DATA_URL, contentType: 'audio/mp3' } },
      true
    );

    expect({
      imgPart,
      audioPart,
      files: collector.getFiles(),
    }).toEqual({
      imgPart: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      audioPart: {
        type: 'audio',
        source: {
          media_type: 'audio/mpeg',
          path: `audio/${MOCK_MP3_SHA256}.mp3`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
        {
          path: `audio/${MOCK_MP3_SHA256}.mp3`,
          mediaType: 'audio/mpeg',
          data: new Uint8Array(MOCK_MP3_BYTES),
        },
      ],
    });
  });

  it('deduplicates identical inline media bytes across repeated conversions', () => {
    const collector = new AtifMediaCollector();

    const first = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: 'image/png' } },
      true
    );
    const second = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL } },
      true
    );

    expect({ first, second, files: collector.getFiles() }).toEqual({
      first: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      second: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('decodes unpadded base64 data URLs', () => {
    const collector = new AtifMediaCollector();
    const unpadded = MOCK_PNG_DATA_URL.replace(/=+$/, '');

    const part = collector.convertMediaPart({ media: { url: unpadded } }, true);

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('keeps data URLs inline when externalizeMedia is false', () => {
    const collector = new AtifMediaCollector();

    const part = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: 'image/png' } },
      false
    );

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: { media_type: 'image/png', path: MOCK_PNG_DATA_URL },
      },
      files: [],
    });
  });

  it('infers canonical MIME types from remote URL filename extensions', () => {
    const collector = new AtifMediaCollector();

    const part = collector.convertMediaPart(
      { media: { url: 'https://example.com/photo.jpg?sig=123' } },
      true
    );

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: {
          media_type: 'image/jpeg',
          path: 'https://example.com/photo.jpg?sig=123',
        },
      },
      files: [],
    });
  });

  it.each([
    {
      name: 'uppercase DATA: scheme with explicit contentType',
      media: {
        url: MOCK_PNG_DATA_URL.replace(/^data:/, 'DATA:'),
        contentType: 'image/png',
      },
    },
    {
      name: 'mixed-case Data: scheme without contentType',
      media: { url: MOCK_PNG_DATA_URL.replace(/^data:/, 'Data:') },
    },
  ])('externalizes $name', ({ media }) => {
    const collector = new AtifMediaCollector();

    const part = collector.convertMediaPart({ media }, true);

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('trims surrounding whitespace from data and remote media URLs', () => {
    const collector = new AtifMediaCollector();

    const dataPart = collector.convertMediaPart(
      { media: { url: `  ${MOCK_PNG_DATA_URL}  `, contentType: 'image/png' } },
      true
    );
    const remotePart = collector.convertMediaPart(
      { media: { url: '  https://example.com/photo.jpg?sig=123  ' } },
      true
    );

    expect({ dataPart, remotePart, files: collector.getFiles() }).toEqual({
      dataPart: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      remotePart: {
        type: 'image',
        source: {
          media_type: 'image/jpeg',
          path: 'https://example.com/photo.jpg?sig=123',
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('falls back to URL MIME inference when contentType is whitespace-only', () => {
    const collector = new AtifMediaCollector();

    const dataPart = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: '   ' } },
      true
    );
    const remotePart = collector.convertMediaPart(
      {
        media: {
          url: 'https://example.com/photo.jpg',
          contentType: '   ',
        },
      },
      true
    );

    expect({ dataPart, remotePart, files: collector.getFiles() }).toEqual({
      dataPart: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      remotePart: {
        type: 'image',
        source: {
          media_type: 'image/jpeg',
          path: 'https://example.com/photo.jpg',
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it.each([
    {
      name: 'unsupported video MIME type',
      media: { url: 'https://example.com/clip.mp4', contentType: 'video/mp4' },
    },
    {
      name: 'malformed base64 payload',
      media: { url: 'data:image/png;base64,!!!not-base64!!!' },
    },
    {
      name: 'malformed padded base64 length',
      media: { url: 'data:image/png;base64,AA=' },
    },
    {
      name: 'dot in domain name without filename extension',
      media: { url: 'https://v1.example.com/image' },
    },
    {
      name: 'dot in parent directory without filename extension',
      media: { url: 'https://example.com/v1.png/avatar' },
    },
    {
      name: 'prototype key as URL extension',
      media: { url: 'https://example.com/file.constructor' },
    },
    {
      name: 'prototype key as contentType',
      media: { url: 'https://example.com/x', contentType: 'constructor' },
    },
    {
      name: 'whitespace-only URL with valid contentType',
      media: { url: '   ', contentType: 'image/png' },
    },
    {
      name: 'non-base64 data URL payload',
      media: { url: 'data:image/png,%89PNG' },
    },
  ])('returns undefined for $name', ({ media }) => {
    const collector = new AtifMediaCollector();

    expect({
      part: collector.convertMediaPart({ media }, true),
      files: collector.getFiles(),
    }).toEqual({ part: undefined, files: [] });
  });
});

describe('toAtifTrajectory', () => {
  it('throws when root trajectory is missing from the bundle', () => {
    expect(() =>
      toAtifTrajectory({ rootTrajectoryId: 'missing', trajectories: {} })
    ).toThrow("Root trajectory 'missing' not found in bundle.");
  });

  it('exports basic user and agent steps with metrics and reasoning', () => {
    const bundle = makeBundle(
      'root-1',
      {
        agentName: 'weatherAgent',
        startTime: 1_700_000_000_000,
        endTime: 1_700_000_002_000,
        usage: {
          inputTokens: 100,
          outputTokens: 40,
          cachedContentTokens: 20,
          thoughtsTokens: 15,
        },
        steps: [
          makeStep({
            stepId: 's1',
            stepNumber: 1,
            source: 'user',
            startTime: 1_700_000_000_100,
            endTime: 1_700_000_000_100,
            content: [{ text: 'What is the weather?' }],
          }),
          makeStep({
            stepId: 's2',
            stepNumber: 2,
            traceId: 'trace-1',
            spanId: 'span-m1',
            turnIndex: 0,
            source: 'agent',
            model: 'googleai/gemini-flash-latest',
            startTime: 1_700_000_000_200,
            endTime: 1_700_000_001_500,
            finishReason: 'stop',
            content: [
              { reasoning: 'Need to answer clearly.' },
              { text: 'It is sunny.' },
            ],
            usage: {
              inputTokens: 100,
              outputTokens: 40,
              cachedContentTokens: 20,
              thoughtsTokens: 15,
            },
          }),
        ],
      },
      {},
      'sess-1'
    );

    const result = toAtifTrajectory(bundle);

    expect({
      trajectory: AtifTrajectorySchema.parse(result.trajectory),
      mediaFiles: result.mediaFiles,
    }).toMatchObject({
      mediaFiles: [],
      trajectory: {
        schema_version: ATIF_SCHEMA_VERSION,
        session_id: 'sess-1',
        trajectory_id: 'root-1',
        agent: {
          name: 'weatherAgent',
          version: toolsCommonVersion,
          model_name: 'googleai/gemini-flash-latest',
        },
        steps: [
          {
            step_id: 1,
            timestamp: new Date(1_700_000_000_100).toISOString(),
            source: 'user',
            message: 'What is the weather?',
          },
          {
            step_id: 2,
            timestamp: new Date(1_700_000_000_200).toISOString(),
            source: 'agent',
            message: 'It is sunny.',
            reasoning_content: 'Need to answer clearly.',
            metrics: {
              prompt_tokens: 100,
              completion_tokens: 40,
              cached_tokens: 20,
              extra: { genkit: { thoughtsTokens: 15 } },
            },
            extra: {
              genkit: {
                stepId: 's2',
                traceId: 'trace-1',
                spanId: 'span-m1',
                turnIndex: 0,
                latencyMs: 1300,
                finishReason: 'stop',
              },
            },
          },
        ],
        final_metrics: {
          total_prompt_tokens: 100,
          total_completion_tokens: 40,
          total_cached_tokens: 20,
          total_steps: 2,
          extra: { genkit: { thoughtsTokens: 15 } },
        },
      },
    });
  });

  it('omits reasoning_content for empty or whitespace-only reasoning carrier parts', () => {
    const bundle = makeBundle('root-empty-reasoning', {
      steps: [
        makeStep({
          stepId: 's1',
          stepNumber: 1,
          source: 'agent',
          content: [
            { reasoning: '', metadata: { thoughtSignature: 'sig-1' } },
            { reasoning: '  \n\t  ' },
            { text: 'It is sunny.' },
          ],
        }),
        makeStep({
          stepId: 's2',
          stepNumber: 2,
          source: 'agent',
          content: [
            { reasoning: '' },
            { reasoning: 'Actual thought' },
            { text: 'Done.' },
          ],
        }),
      ],
    });

    const parsed = AtifTrajectorySchema.parse(
      toAtifTrajectory(bundle).trajectory
    );

    expect(
      parsed.steps.map((step) => ({
        message: step.message,
        hasReasoning: 'reasoning_content' in step,
        reasoning: step.reasoning_content,
        unsupportedParts: (step.extra?.genkit as Record<string, unknown>)
          ?.unsupportedParts,
      }))
    ).toEqual([
      {
        message: 'It is sunny.',
        hasReasoning: false,
        reasoning: undefined,
        unsupportedParts: undefined,
      },
      {
        message: 'Done.',
        hasReasoning: true,
        reasoning: 'Actual thought',
        unsupportedParts: undefined,
      },
    ]);
  });

  it.each([
    {
      name: 'options.agentVersion override over metadata',
      metadata: { agentVersion: 'meta/2.0.0' },
      options: { agentVersion: 'nodejs/1.50.0' },
      expectedVersion: 'nodejs/1.50.0',
    },
    {
      name: 'trajectory metadata.agentVersion over package version',
      metadata: { agentVersion: 'meta/2.0.0' },
      options: undefined,
      expectedVersion: 'meta/2.0.0',
    },
    {
      name: 'package version fallback when unset',
      metadata: undefined,
      options: undefined,
      expectedVersion: toolsCommonVersion,
    },
  ])(
    'resolves agent.version using $name',
    ({ metadata, options, expectedVersion }) => {
      const bundle = makeBundle('r1', {
        ...(metadata ? { metadata } : {}),
        steps: [makeStep({ content: [{ text: 'ok' }] })],
      });

      const { trajectory } = toAtifTrajectory(bundle, options);

      expect(trajectory.agent).toEqual({
        name: 'genkit-agent',
        version: expectedVersion,
      });
    }
  );

  it('emits systemInstructions as step 1 followed by sequential step_ids', () => {
    const bundle = makeBundle('r1', {
      systemInstructions: 'Be concise.',
      steps: [
        makeStep({ stepId: 'u1', source: 'user', content: [{ text: 'Hi' }] }),
        makeStep({
          stepId: 'a1',
          source: 'agent',
          content: [{ text: 'Hello!' }],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(AtifTrajectorySchema.parse(trajectory).steps).toMatchObject([
      {
        step_id: 1,
        source: 'system',
        message: 'Be concise.',
        extra: { genkit: { systemInstructions: true } },
      },
      { step_id: 2, source: 'user', message: 'Hi' },
      { step_id: 3, source: 'agent', message: 'Hello!' },
    ]);
  });

  it('emits a placeholder step when trajectory has no steps or system instructions', () => {
    const bundle = makeBundle('empty-1', { steps: [] });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(AtifTrajectorySchema.parse(trajectory).steps).toMatchObject([
      {
        step_id: 1,
        source: 'agent',
        message: '',
        extra: { genkit: { placeholder: true } },
      },
    ]);
  });

  it('maps tool definitions to OpenAI function schema', () => {
    const bundle = makeBundle('r1', {
      tools: [
        {
          name: 'getWeather',
          description: 'Gets weather for a city',
          inputSchema: {
            type: 'object',
            properties: { city: { type: 'string' } },
          },
        },
      ],
      steps: [makeStep({ content: [{ text: 'Done' }] })],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(
      AtifTrajectorySchema.parse(trajectory).agent.tool_definitions
    ).toEqual([
      {
        type: 'function',
        function: {
          name: 'getWeather',
          description: 'Gets weather for a city',
          parameters: {
            type: 'object',
            properties: { city: { type: 'string' } },
          },
        },
      },
    ]);
  });

  it('splits actions into tool_calls and observation results preserving HITL interrupt and resume metadata', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 'call-1',
              spanId: 'tool-span-1',
              name: 'confirmPayment',
              type: 'tool',
              status: 'interrupted',
              input: { amount: 50 },
              output: { approved: true },
              interrupt: { reason: 'confirm' },
              resume: { strategy: 'respond', payload: { approved: true } },
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(AtifTrajectorySchema.parse(trajectory).steps[0]).toMatchObject({
      tool_calls: [
        {
          tool_call_id: 'call-1',
          function_name: 'confirmPayment',
          arguments: { amount: 50 },
        },
      ],
      observation: {
        results: [
          {
            source_call_id: 'call-1',
            content: '{"approved":true}',
            extra: {
              genkit: {
                spanId: 'tool-span-1',
                status: 'interrupted',
                interrupt: { reason: 'confirm' },
                resume: { strategy: 'respond', payload: { approved: true } },
              },
            },
          },
        ],
      },
    });
  });

  it('wraps non-object tool inputs in a value object for ATIF arguments', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 'call-1',
              name: 'echo',
              type: 'tool',
              status: 'success',
              input: 'raw-string-arg',
              output: 'echoed',
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(AtifTrajectorySchema.parse(trajectory).steps[0]).toMatchObject({
      tool_calls: [
        {
          tool_call_id: 'call-1',
          function_name: 'echo',
          arguments: { value: 'raw-string-arg' },
        },
      ],
      observation: {
        results: [{ source_call_id: 'call-1', content: 'echoed' }],
      },
    });
  });

  it('omits observation results for in-progress actions without output', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 'pending-1',
              name: 'slowTool',
              type: 'tool',
              status: 'in-progress',
              input: {},
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    const step = AtifTrajectorySchema.parse(trajectory).steps[0];
    expect(step).toMatchObject({
      tool_calls: [
        {
          tool_call_id: 'pending-1',
          extra: { genkit: { status: 'in-progress' } },
        },
      ],
    });
    expect(step.observation).toBeUndefined();
  });

  it('uses error message as observation content for errored actions without output', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 'err-1',
              name: 'badTool',
              type: 'tool',
              status: 'error',
              error: { message: 'Network timeout' },
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(AtifTrajectorySchema.parse(trajectory).steps[0].observation).toEqual(
      {
        results: [
          {
            source_call_id: 'err-1',
            content: 'Network timeout',
            extra: {
              genkit: {
                status: 'error',
                error: { message: 'Network timeout' },
              },
            },
          },
        ],
      }
    );
  });

  it('embeds delegated subagent trajectories recursively and links via subagent_trajectory_ref', () => {
    const bundle = makeBundle(
      'root-1',
      {
        agentName: 'coordinator',
        steps: [
          makeStep({
            source: 'agent',
            actions: [
              {
                actionId: 'del-1',
                name: 'delegate_to_researcher',
                type: 'subagent',
                status: 'success',
                input: { topic: 'ATIF' },
                output: 'Research summary',
                subtrajectoryId: 'sub-1',
              },
            ],
          }),
        ],
      },
      {
        'sub-1': {
          trajectoryId: 'sub-1',
          parentTrajectoryId: 'root-1',
          agentName: 'researcher',
          status: 'success',
          tools: [],
          startTime: 120,
          endTime: 180,
          steps: [
            makeStep({
              stepId: 'sub-s1',
              source: 'agent',
              content: [{ text: 'Research summary' }],
            }),
          ],
        },
      },
      'sess-multi'
    );

    const { trajectory } = toAtifTrajectory(bundle);

    const validated = AtifTrajectorySchema.parse(trajectory);
    expect(validated).toMatchObject({
      steps: [
        {
          observation: {
            results: [
              {
                source_call_id: 'del-1',
                content: 'Research summary',
                subagent_trajectory_ref: [{ trajectory_id: 'sub-1' }],
              },
            ],
          },
        },
      ],
      subagent_trajectories: [
        {
          schema_version: ATIF_SCHEMA_VERSION,
          trajectory_id: 'sub-1',
          agent: { name: 'researcher' },
          steps: [{ step_id: 1, source: 'agent', message: 'Research summary' }],
        },
      ],
    });
    expect(validated.subagent_trajectories?.[0].session_id).toBeUndefined();
  });

  it('sets per-step model_name only when different from agent.model_name', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          stepId: 's1',
          source: 'agent',
          model: 'googleai/gemini-flash-latest',
          content: [{ text: 'First' }],
        }),
        makeStep({
          stepId: 's2',
          source: 'agent',
          model: 'googleai/gemini-pro-latest',
          content: [{ text: 'Second' }],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    const validated = AtifTrajectorySchema.parse(trajectory);
    expect(validated).toMatchObject({
      agent: { model_name: 'googleai/gemini-flash-latest' },
      steps: [
        { step_id: 1 },
        { step_id: 2, model_name: 'googleai/gemini-pro-latest' },
      ],
    });
    expect(validated.steps[0].model_name).toBeUndefined();
  });

  it('maps compaction metadata onto step extra.context_management', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          stepId: 's1',
          source: 'system',
          content: [{ text: 'Compacted history' }],
          metadata: { compaction: { messagesCompacted: 10 } },
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(AtifTrajectorySchema.parse(trajectory).steps[0].extra).toMatchObject(
      {
        context_management: { messagesCompacted: 10 },
      }
    );
  });

  it('preserves non-ATIF parts in extra.genkit.unsupportedParts', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'user',
          content: [
            { text: 'Check attachment' },
            {
              media: {
                url: 'https://example.com/clip.mp4',
                contentType: 'video/mp4',
              },
            },
            { resource: { uri: 'file:///tmp/readme.md' } },
          ],
        }),
      ],
    });

    const result = toAtifTrajectory(bundle);

    expect({
      step: AtifTrajectorySchema.parse(result.trajectory).steps[0],
      mediaFiles: result.mediaFiles,
    }).toMatchObject({
      mediaFiles: [],
      step: {
        message: 'Check attachment',
        extra: {
          genkit: {
            unsupportedParts: [
              {
                media: {
                  url: 'https://example.com/clip.mp4',
                  contentType: 'video/mp4',
                },
              },
              { resource: { uri: 'file:///tmp/readme.md' } },
            ],
          },
        },
      },
    });
  });

  it('externalizes and deduplicates inline media across multipart tool responses and subagents', () => {
    const bundle = makeBundle(
      'root-1',
      {
        steps: [
          makeStep({
            source: 'agent',
            actions: [
              {
                actionId: 't1',
                name: 'screenshot',
                type: 'tool',
                status: 'success',
                content: [
                  { text: 'Captured' },
                  { media: { url: MOCK_PNG_DATA_URL } },
                ],
              },
              {
                actionId: 'd1',
                name: 'delegate_to_vision',
                type: 'subagent',
                status: 'success',
                subtrajectoryId: 'sub-1',
              },
            ],
          }),
        ],
      },
      {
        'sub-1': {
          trajectoryId: 'sub-1',
          parentTrajectoryId: 'root-1',
          status: 'success',
          tools: [],
          startTime: 110,
          endTime: 150,
          steps: [
            makeStep({
              source: 'user',
              content: [{ media: { url: MOCK_PNG_DATA_URL } }],
            }),
          ],
        },
      }
    );

    const result = toAtifTrajectory(bundle);
    const expectedPath = `images/${MOCK_PNG_SHA256}.png`;

    expect({
      trajectory: AtifTrajectorySchema.parse(result.trajectory),
      mediaFiles: result.mediaFiles,
    }).toMatchObject({
      trajectory: {
        steps: [
          {
            observation: {
              results: [
                {
                  content: [
                    { type: 'text', text: 'Captured' },
                    {
                      type: 'image',
                      source: { media_type: 'image/png', path: expectedPath },
                    },
                  ],
                },
                {
                  subagent_trajectory_ref: [{ trajectory_id: 'sub-1' }],
                },
              ],
            },
          },
        ],
        subagent_trajectories: [
          {
            steps: [
              {
                message: [
                  {
                    type: 'image',
                    source: { media_type: 'image/png', path: expectedPath },
                  },
                ],
              },
            ],
          },
        ],
      },
      mediaFiles: [
        {
          path: expectedPath,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('passes externalizeMedia: false through to keep inline data URLs in the document', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'user',
          content: [
            { media: { url: MOCK_PNG_DATA_URL, contentType: 'image/png' } },
          ],
        }),
      ],
    });

    const result = toAtifTrajectory(bundle, { externalizeMedia: false });

    expect({
      message: AtifTrajectorySchema.parse(result.trajectory).steps[0].message,
      mediaFiles: result.mediaFiles,
    }).toEqual({
      message: [
        {
          type: 'image',
          source: { media_type: 'image/png', path: MOCK_PNG_DATA_URL },
        },
      ],
      mediaFiles: [],
    });
  });

  it.each([
    { name: 'exceeds JS Date range', timestamp: 1e16 },
    { name: 'exceeds RFC 3339 4-digit year range', timestamp: 1.7e15 },
  ])('omits timestamp when a step timestamp $name', ({ timestamp }) => {
    const bundle = makeBundle('r1', {
      startTime: timestamp,
      endTime: timestamp,
      steps: [
        makeStep({
          startTime: timestamp,
          endTime: timestamp,
          content: [{ text: 'Out of range' }],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);
    const step = AtifTrajectorySchema.parse(trajectory).steps[0];

    expect(step).toMatchObject({ step_id: 1, message: 'Out of range' });
    expect(step.timestamp).toBeUndefined();
  });

  it('disambiguates colliding and empty actionIds within a step while keeping tool calls and observations paired', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 'dup',
              name: 'toolA',
              type: 'tool',
              status: 'success',
              output: 'a',
            },
            {
              actionId: 'dup',
              name: 'toolB',
              type: 'tool',
              status: 'success',
              output: 'b',
            },
            {
              actionId: 'dup',
              name: 'toolC',
              type: 'tool',
              status: 'success',
              output: 'c',
            },
            {
              actionId: '',
              name: 'toolD',
              type: 'tool',
              status: 'success',
              output: 'd',
            },
            {
              actionId: '',
              name: 'toolE',
              type: 'tool',
              status: 'success',
              output: 'e',
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(AtifTrajectorySchema.parse(trajectory).steps[0]).toMatchObject({
      tool_calls: [
        { tool_call_id: 'dup', function_name: 'toolA' },
        { tool_call_id: 'dup-2', function_name: 'toolB' },
        { tool_call_id: 'dup-3', function_name: 'toolC' },
        { tool_call_id: 'call', function_name: 'toolD' },
        { tool_call_id: 'call-2', function_name: 'toolE' },
      ],
      observation: {
        results: [
          { source_call_id: 'dup', content: 'a' },
          { source_call_id: 'dup-2', content: 'b' },
          { source_call_id: 'dup-3', content: 'c' },
          { source_call_id: 'call', content: 'd' },
          { source_call_id: 'call-2', content: 'e' },
        ],
      },
    });
  });

  it('preserves structured output in extra.genkit.output when action content populates observation content', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 't1',
              name: 'capture',
              type: 'tool',
              status: 'success',
              content: [
                { text: 'Preview' },
                { media: { url: MOCK_PNG_DATA_URL } },
              ],
              output: { status: 'ok', count: 2 },
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);
    const expectedPath = `images/${MOCK_PNG_SHA256}.png`;

    expect(
      AtifTrajectorySchema.parse(trajectory).steps[0].observation?.results[0]
    ).toMatchObject({
      source_call_id: 't1',
      content: [
        { type: 'text', text: 'Preview' },
        {
          type: 'image',
          source: { media_type: 'image/png', path: expectedPath },
        },
      ],
      extra: {
        genkit: {
          output: { status: 'ok', count: 2 },
        },
      },
    });
  });

  it('falls back to action output or error message when action content has only unsupported parts', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 't-output',
              name: 'fetchResource',
              type: 'tool',
              status: 'success',
              content: [{ resource: { uri: 'file:///tmp/a.txt' } }],
              output: { ok: true },
            },
            {
              actionId: 't-error',
              name: 'fetchVideo',
              type: 'tool',
              status: 'error',
              content: [
                {
                  media: {
                    url: 'https://example.com/clip.mp4',
                    contentType: 'video/mp4',
                  },
                },
              ],
              error: { message: 'Unsupported media failed' },
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);
    const results =
      AtifTrajectorySchema.parse(trajectory).steps[0].observation?.results;

    expect(results).toMatchObject([
      {
        source_call_id: 't-output',
        content: '{"ok":true}',
        extra: {
          genkit: {
            unsupportedParts: [{ resource: { uri: 'file:///tmp/a.txt' } }],
          },
        },
      },
      {
        source_call_id: 't-error',
        content: 'Unsupported media failed',
        extra: {
          genkit: {
            unsupportedParts: [
              {
                media: {
                  url: 'https://example.com/clip.mp4',
                  contentType: 'video/mp4',
                },
              },
            ],
          },
        },
      },
    ]);
    expect(
      (results?.[0].extra?.genkit as Record<string, unknown> | undefined)
        ?.output
    ).toBeUndefined();
  });

  it('preserves reasoning parts inside multipart tool action content in unsupportedParts', () => {
    const bundle = makeBundle('r1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 't1',
              name: 'analyze',
              type: 'tool',
              status: 'success',
              content: [{ text: 'Result' }, { reasoning: 'Tool thought' }],
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);

    expect(
      AtifTrajectorySchema.parse(trajectory).steps[0].observation?.results[0]
    ).toMatchObject({
      source_call_id: 't1',
      content: 'Result',
      extra: {
        genkit: {
          unsupportedParts: [{ reasoning: 'Tool thought' }],
        },
      },
    });
  });

  it('terminates cleanly on cyclic subagent references without emitting back-edge refs', () => {
    const bundle = makeBundle(
      'root-1',
      {
        steps: [
          makeStep({
            source: 'agent',
            actions: [
              {
                actionId: 'del-1',
                name: 'delegate_to_sub',
                type: 'subagent',
                status: 'success',
                subtrajectoryId: 'sub-1',
              },
            ],
          }),
        ],
      },
      {
        'sub-1': {
          trajectoryId: 'sub-1',
          parentTrajectoryId: 'root-1',
          status: 'success',
          tools: [],
          startTime: 110,
          endTime: 150,
          steps: [
            makeStep({
              source: 'agent',
              actions: [
                {
                  actionId: 'del-back',
                  name: 'delegate_to_root',
                  type: 'subagent',
                  status: 'success',
                  subtrajectoryId: 'root-1',
                },
              ],
            }),
          ],
        },
      }
    );

    const { trajectory } = toAtifTrajectory(bundle);
    const validated = AtifTrajectorySchema.parse(trajectory);
    const backResult =
      validated.subagent_trajectories?.[0].steps[0].observation?.results[0];

    expect(validated.subagent_trajectories).toMatchObject([
      { trajectory_id: 'sub-1' },
    ]);
    expect(backResult?.subagent_trajectory_ref).toBeUndefined();
  });

  it('deduplicates embedded subagent trajectories when multiple actions reference the same subtrajectoryId', () => {
    const bundle = makeBundle(
      'root-1',
      {
        steps: [
          makeStep({
            source: 'agent',
            actions: [
              {
                actionId: 'del-1',
                name: 'delegate_to_helper',
                type: 'subagent',
                status: 'success',
                subtrajectoryId: 'sub-1',
              },
              {
                actionId: 'del-2',
                name: 'delegate_to_helper',
                type: 'subagent',
                status: 'success',
                subtrajectoryId: 'sub-1',
              },
            ],
          }),
        ],
      },
      {
        'sub-1': {
          trajectoryId: 'sub-1',
          parentTrajectoryId: 'root-1',
          status: 'success',
          tools: [],
          startTime: 110,
          endTime: 150,
          steps: [makeStep({ content: [{ text: 'Done' }] })],
        },
      }
    );

    const { trajectory } = toAtifTrajectory(bundle);
    const validated = AtifTrajectorySchema.parse(trajectory);

    expect(validated).toMatchObject({
      steps: [
        {
          observation: {
            results: [
              {
                source_call_id: 'del-1',
                subagent_trajectory_ref: [{ trajectory_id: 'sub-1' }],
              },
              {
                source_call_id: 'del-2',
                subagent_trajectory_ref: [{ trajectory_id: 'sub-1' }],
              },
            ],
          },
        },
      ],
      subagent_trajectories: [{ trajectory_id: 'sub-1' }],
    });
    expect(validated.subagent_trajectories).toHaveLength(1);
  });

  it('omits subagent_trajectory_ref when a subtrajectoryId is missing from the bundle', () => {
    const bundle = makeBundle('root-1', {
      steps: [
        makeStep({
          source: 'agent',
          actions: [
            {
              actionId: 'del-missing',
              name: 'delegate_to_ghost',
              type: 'subagent',
              status: 'success',
              output: 'Fallback result',
              subtrajectoryId: 'missing-sub',
            },
          ],
        }),
      ],
    });

    const { trajectory } = toAtifTrajectory(bundle);
    const validated = AtifTrajectorySchema.parse(trajectory);

    expect(validated.steps[0].observation?.results[0]).toMatchObject({
      source_call_id: 'del-missing',
      content: 'Fallback result',
    });
    expect(
      validated.steps[0].observation?.results[0].subagent_trajectory_ref
    ).toBeUndefined();
    expect(validated.subagent_trajectories).toBeUndefined();
  });
});
