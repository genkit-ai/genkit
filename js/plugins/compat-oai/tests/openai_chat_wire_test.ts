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
import EXPECTED from './openai_chat_wire_fixture.json';

// The Responses transport must not change the chat wire with no `transport` set.

const COMPLETION = {
  id: 'chatcmpl-1',
  object: 'chat.completion',
  created: 0,
  model: 'm',
  choices: [
    {
      index: 0,
      finish_reason: 'stop',
      message: { role: 'assistant', content: '{"answer":"ok"}' },
    },
  ],
};

async function chatBody(
  run: (ai: ReturnType<typeof genkit>) => Promise<unknown>
) {
  const bodies: unknown[] = [];
  const fetch: Fetch = async (url, init) => {
    bodies.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    return new Response(JSON.stringify(COMPLETION), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  const ai = genkit({ plugins: [openAI({ apiKey: 'key', fetch })] });
  ai.defineTool(
    {
      name: 'getWeather',
      description: 'Weather for a city',
      inputSchema: z.object({ city: z.string() }),
    },
    async () => 'sun'
  );
  await run(ai);
  return bodies;
}

const SCHEMA = z.object({ answer: z.string() });

const CASES: Record<
  string,
  (ai: ReturnType<typeof genkit>) => Promise<unknown>
> = {
  'gpt-5 with tools and config': (ai) =>
    ai.generate({
      model: openAI.model('gpt-5'),
      system: 'Be terse.',
      prompt: 'Weather in Paris?',
      tools: ['getWeather'],
      returnToolRequests: true,
      config: { temperature: 0, topP: 0.5, maxOutputTokens: 100, store: true },
    }),
  'gpt-4o with strict output': (ai) =>
    ai.generate({
      model: openAI.model('gpt-4o'),
      prompt: 'Answer.',
      output: { schema: SCHEMA },
      config: { strict: true },
    }),
  'o3 with tool history': (ai) =>
    ai.generate({
      model: openAI.model('o3'),
      messages: [
        { role: 'user', content: [{ text: 'Weather?' }] },
        {
          role: 'model',
          content: [
            { text: 'Checking.' },
            {
              toolRequest: {
                name: 'getWeather',
                ref: 'call_1',
                input: { city: 'Paris' },
              },
            },
          ],
        },
        {
          role: 'tool',
          content: [
            {
              toolResponse: {
                name: 'getWeather',
                ref: 'call_1',
                output: 'sun',
              },
            },
          ],
        },
      ],
      config: { reasoning_effort: 'low' },
    }),
  'uncatalogued id with output schema': (ai) =>
    ai.generate({
      model: 'openai/gpt-4.1-nano',
      prompt: 'Answer.',
      output: { schema: SCHEMA },
    }),
  'gpt-6-astra plain': (ai) =>
    ai.generate({
      model: openAI.model('gpt-6-astra'),
      prompt: 'Hi.',
    }),
  'dated snapshot with json output': (ai) =>
    ai.generate({
      model: 'openai/gpt-5-2025-08-07',
      prompt: 'Answer.',
      output: { schema: SCHEMA },
    }),
};

describe('OpenAI chat wire with no transport set', () => {
  it.each(Object.keys(CASES))('%s', async (name) => {
    expect(await chatBody(CASES[name])).toEqual(
      (EXPECTED as Record<string, unknown>)[name]
    );
  });
});
