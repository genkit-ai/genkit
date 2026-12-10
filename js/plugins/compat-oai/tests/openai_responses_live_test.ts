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

import { genkit, z } from 'genkit';
import type { Fetch } from 'openai/core';
import 'openai/shims/web';
import { describe, expect, it } from 'vitest';
import { openAI } from '../src/openai/index.js';

// Runs against the real API only with OPENAI_API_KEY and OPENAI_LIVE_TESTS=1,
// so CI with a key present spends nothing.
const maybeDescribe =
  process.env.OPENAI_API_KEY && process.env.OPENAI_LIVE_TESTS === '1'
    ? describe
    : describe.skip;

const RESPONSES_ONLY = 'gpt-5.3-codex';
const TIMEOUT = 180_000;

/** Request URLs and bodies the OpenAI client sent. */
const sent: { url: string; body: Record<string, unknown> }[] = [];
const recordingFetch: Fetch = async (url, init) => {
  sent.push({ url: String(url), body: JSON.parse(String(init?.body ?? '{}')) });
  return fetch(url, init);
};

maybeDescribe('OpenAI Responses API (live)', () => {
  const ai = genkit({ plugins: [openAI({ fetch: recordingFetch })] });
  const config = { maxOutputTokens: 1024, reasoning: { effort: 'low' } };

  it(
    'serves a Responses-only model',
    async () => {
      const res = await ai.generate({
        model: openAI.model(RESPONSES_ONLY),
        prompt: 'What is the capital of France? One word.',
        config,
      });
      expect(res.finishReason).toBe('stop');
      expect(res.text).toMatch(/paris/i);
      expect(sent[sent.length - 1].url).toMatch(/\/v1\/responses$/);
    },
    TIMEOUT
  );

  it(
    'returns structured output with an object root',
    async () => {
      const { output } = await ai.generate({
        model: openAI.model(RESPONSES_ONLY),
        prompt: 'Name one primary colour.',
        output: { schema: z.object({ colour: z.string() }) },
        config,
      });
      expect(typeof output?.colour).toBe('string');
    },
    TIMEOUT
  );

  it(
    'returns structured output with a scalar root',
    async () => {
      const { output } = await ai.generate({
        model: openAI.model(RESPONSES_ONLY),
        prompt: 'What is 6 times 7?',
        output: { schema: z.number() },
        config,
      });
      expect(output).toBe(42);
    },
    TIMEOUT
  );
});
