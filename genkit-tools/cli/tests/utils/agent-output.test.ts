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

import * as clc from 'colorette';
import { describe, expect, it } from 'vitest';
import {
  formatAgentOutput,
  isAgentOutput,
  isFailedAgentOutput,
} from '../../src/utils/agent-output.js';

describe('agent-output', () => {
  describe('isAgentOutput', () => {
    it.each([
      {
        name: 'message only',
        value: { message: { role: 'model', content: [] } },
        expected: true,
      },
      {
        name: 'finishReason only',
        value: { finishReason: 'stop' },
        expected: true,
      },
      {
        name: 'sessionId only',
        value: { sessionId: 'sess_1' },
        expected: true,
      },
      { name: 'empty object', value: {}, expected: false },
      { name: 'unrelated object', value: { ok: true }, expected: false },
      { name: 'primitive string', value: 'hello', expected: false },
      { name: 'null', value: null, expected: false },
    ])('returns $expected for $name', ({ value, expected }) => {
      expect(isAgentOutput(value)).toBe(expected);
    });
  });

  describe('isFailedAgentOutput', () => {
    it.each([
      {
        name: 'failed finishReason',
        value: { finishReason: 'failed' },
        expected: true,
      },
      {
        name: 'stop finishReason',
        value: { finishReason: 'stop' },
        expected: false,
      },
      {
        name: 'aborted finishReason',
        value: { finishReason: 'aborted' },
        expected: false,
      },
      {
        name: 'missing finishReason',
        value: { sessionId: 'sess_1' },
        expected: false,
      },
      { name: 'null', value: null, expected: false },
    ])('returns $expected for $name', ({ value, expected }) => {
      expect(isFailedAgentOutput(value)).toBe(expected);
    });
  });

  describe('formatAgentOutput', () => {
    it('renders text parts directly and omits reasoning, thoughtSignature, and custom.thought noise', () => {
      const formatted = formatAgentOutput(
        {
          sessionId: 'sess_1',
          snapshotId: 'snap_1',
          finishReason: 'stop',
          message: {
            role: 'model',
            content: [
              { reasoning: 'Let me think step by step...' },
              { custom: { thought: 'Internal thought blob' } },
              { text: '', metadata: { thoughtSignature: 'sig_base64_blob' } },
              {
                text: 'Your order #42 is out for delivery.',
                metadata: { thoughtSignature: 'sig_base64_blob_2' },
              },
            ],
          },
        },
        'trace-123'
      );

      expect(formatted).toEqual({
        stdout: 'Your order #42 is out for delivery.',
        stderr: [
          `${clc.cyan('Session ID:')} sess_1`,
          `${clc.cyan('Snapshot ID:')} snap_1`,
          `${clc.cyan('Finish Reason:')} stop`,
          `${clc.cyan('Trace ID:')} trace-123`,
        ],
      });
    });

    it('summarizes media parts without dumping inline data URI base64 payloads', () => {
      const rawBytes = Buffer.alloc(2048, 0x61);
      const base64 = rawBytes.toString('base64');

      const formatted = formatAgentOutput({
        message: {
          role: 'model',
          content: [
            { text: 'Here are the images:' },
            {
              media: {
                contentType: 'image/png',
                url: `data:image/png;base64,${base64}`,
              },
            },
            {
              media: {
                url: 'data:text/plain,hello',
              },
            },
            {
              media: {
                contentType: 'image/jpeg',
                url: 'https://example.com/photo.jpg',
              },
            },
            {
              media: {
                url: 'https://example.com/file',
              },
            },
          ],
        },
      });

      expect(formatted.stdout).toBe(
        [
          'Here are the images:',
          '[media: image/png, 2.0 KB]',
          '[media: text/plain, 5 B]',
          '[media: image/jpeg, https://example.com/photo.jpg]',
          '[media: https://example.com/file]',
        ].join('\n')
      );
    });

    it('renders toolRequest parts concisely and pretty-prints data parts', () => {
      const formatted = formatAgentOutput({
        finishReason: 'interrupted',
        message: {
          role: 'model',
          content: [
            { text: 'Please confirm this action:' },
            {
              toolRequest: {
                name: 'issueRefund',
                input: { orderId: '42', amount: 19.99 },
              },
            },
            {
              toolRequest: {
                name: 'getStatus',
              },
            },
            {
              data: { summary: 'ok', count: 2 },
            },
          ],
        },
      });

      expect(formatted).toEqual({
        stdout: [
          'Please confirm this action:',
          '[toolRequest: issueRefund({"orderId":"42","amount":19.99})]',
          '[toolRequest: getStatus()]',
          JSON.stringify({ summary: 'ok', count: 2 }, undefined, 2),
        ].join('\n'),
        stderr: [`${clc.cyan('Finish Reason:')} interrupted`],
      });
    });

    it('summarizes artifacts on stderr as one line per artifact', () => {
      const pngBase64 = Buffer.alloc(1536, 0x00).toString('base64');
      const formatted = formatAgentOutput({
        message: {
          role: 'model',
          content: [{ text: 'Generated files.' }],
        },
        artifacts: [
          {
            name: 'diagram.png',
            parts: [
              {
                media: {
                  contentType: 'image/png',
                  url: `data:image/png;base64,${pngBase64}`,
                },
              },
            ],
          },
          {
            name: 'notes.txt',
            parts: [{ text: 'hello world' }],
          },
          {
            parts: [{ data: { a: 1 } }],
          },
        ],
      });

      expect(formatted).toEqual({
        stdout: 'Generated files.',
        stderr: [
          clc.cyan('Artifacts:'),
          '  - diagram.png (image/png, 1.5 KB)',
          '  - notes.txt (text/plain, 11 B)',
          '  - (unnamed) (application/json, 7 B)',
        ],
      });
    });

    it('omits client-managed state payload and prints a 1-line summary on stderr', () => {
      const formatted = formatAgentOutput({
        sessionId: 'sess_client',
        finishReason: 'stop',
        message: {
          role: 'model',
          content: [{ text: 'Hi there!' }],
        },
        state: {
          sessionId: 'sess_client',
          messages: [
            { role: 'user', content: [{ text: 'Hi' }] },
            { role: 'model', content: [{ text: 'Hi there!' }] },
          ],
        },
      });

      expect(formatted).toEqual({
        stdout: 'Hi there!',
        stderr: [
          'Client state omitted (2 messages); pass --json or --output <file> to capture it for follow-up turns.',
          `${clc.cyan('Session ID:')} sess_client`,
          `${clc.cyan('Finish Reason:')} stop`,
        ],
      });
    });

    it('uses singular message label when client state contains one message', () => {
      const formatted = formatAgentOutput({
        state: {
          messages: [{ role: 'user', content: [{ text: 'Only one' }] }],
        },
      });

      expect(formatted).toEqual({
        stderr: [
          'Client state omitted (1 message); pass --json or --output <file> to capture it for follow-up turns.',
        ],
      });
    });

    it('includes error status and message on failed and aborted turns without emitting empty stdout', () => {
      const failed = formatAgentOutput(
        {
          sessionId: 'sess_err',
          snapshotId: 'snap_prev',
          finishReason: 'failed',
          error: {
            status: 'INTERNAL',
            message: 'Upstream model timed out',
          },
        },
        'trace-err'
      );

      expect(failed).toEqual({
        stderr: [
          `${clc.cyan('Session ID:')} sess_err`,
          `${clc.cyan('Snapshot ID:')} snap_prev`,
          `${clc.cyan('Finish Reason:')} ${clc.red('failed (INTERNAL: Upstream model timed out)')}`,
          `${clc.cyan('Trace ID:')} trace-err`,
        ],
      });

      const aborted = formatAgentOutput({
        finishReason: 'aborted',
        error: { message: 'Reached maxTurns limit' },
      });

      expect(aborted).toEqual({
        stderr: [
          `${clc.cyan('Finish Reason:')} aborted (Reached maxTurns limit)`,
        ],
      });
    });
  });
});
