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

import { genkit, z, type MessageData, type Part } from 'genkit';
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

  it(
    'streams a Responses-only model',
    async () => {
      const { stream, response } = ai.generateStream({
        model: openAI.model(RESPONSES_ONLY),
        prompt: 'Count from 1 to 5, comma separated.',
        config,
      });
      const chunks: string[] = [];
      for await (const chunk of stream) chunks.push(chunk.text);
      const res = await response;
      expect(chunks.filter(Boolean).length).toBeGreaterThan(1);
      expect(chunks.join('')).toBe(res.text);
      expect(sent[sent.length - 1].body.stream).toBe(true);
    },
    TIMEOUT
  );

  it(
    'sends required on the first turn of the tool loop and auto after',
    async () => {
      const getWeather = ai.defineTool(
        {
          name: 'getWeather',
          description: 'Returns the weather for a city.',
          inputSchema: z.object({ city: z.string() }),
        },
        async ({ city }) => `Sunny, 21C in ${city}`
      );
      const start = sent.length;
      await ai.generate({
        model: openAI.model(RESPONSES_ONLY),
        prompt: 'What is the weather in Paris? Use the tool.',
        tools: [getWeather],
        toolChoice: 'required',
        maxTurns: 5,
        config,
      });
      const turns = sent.slice(start).map((t) => t.body.tool_choice);
      expect(turns[0]).toBe('required');
      expect(turns.length).toBeGreaterThan(1);
      expect(turns.slice(1).every((c) => c === 'auto')).toBe(true);
    },
    TIMEOUT
  );

  /** The input items of the last request sent. */
  const lastInput = () =>
    sent[sent.length - 1].body.input as Record<string, unknown>[];
  const copy = (messages: MessageData[]): MessageData[] =>
    JSON.parse(JSON.stringify(messages));
  const envelope = (part: Part) =>
    (part.metadata?.openai as { item?: Record<string, unknown> } | undefined)
      ?.item;

  it(
    'keeps encrypted reasoning across a tool loop with store: false',
    async () => {
      const getWeather = ai.defineTool(
        {
          name: 'getCityWeather',
          description: 'Returns the weather for a city.',
          inputSchema: z.object({ city: z.string() }),
        },
        async ({ city }) => `Rainy, 12C in ${city}`
      );
      const res = await ai.generate({
        model: openAI.model(RESPONSES_ONLY),
        prompt: 'Use the tool to get the weather in Oslo, then answer.',
        tools: [getWeather],
        config: { ...config, reasoning: { effort: 'medium' } },
      });
      const modelTurn = res.messages.find((m) => m.role === 'model')!;
      const reasoning = modelTurn.content
        .map(envelope)
        .find((e) => e?.type === 'reasoning');
      expect(reasoning?.encrypted_content).toEqual(expect.any(String));
      expect(lastInput()).toContainEqual(
        expect.objectContaining({
          type: 'reasoning',
          id: reasoning?.id,
          encrypted_content: reasoning?.encrypted_content,
        })
      );
      expect(res.text).toMatch(/12/);
    },
    TIMEOUT
  );

  it(
    'replays a web search turn',
    async () => {
      const model = openAI.model(RESPONSES_ONLY, {
        ...config,
        tools: [{ type: 'web_search' }],
      });
      const first = await ai.generate({
        model,
        prompt: 'Search the web: what is the latest Node.js LTS major version?',
      });
      const parts = first.message!.content;
      expect(parts).toContainEqual(
        expect.objectContaining({
          custom: { openai: { type: 'web_search_call' } },
        })
      );
      const searchId = parts
        .map(envelope)
        .find((e) => e?.type === 'web_search_call')?.id;
      const second = await ai.generate({
        model,
        messages: copy(first.messages),
        prompt: 'In one sentence, what did you just look up?',
      });
      expect(lastInput()).toContainEqual(
        expect.objectContaining({ type: 'web_search_call', id: searchId })
      );
      expect(second.text.length).toBeGreaterThan(0);
    },
    TIMEOUT
  );

  it(
    'sends edited history text',
    async () => {
      const first = await ai.generate({
        model: openAI.model(RESPONSES_ONLY),
        prompt:
          'Choose a fruit as a code word. Reply only: The code word is <fruit>.',
        config,
      });
      const history = copy(first.messages);
      const modelTurn = history[history.length - 1];
      const textPart = modelTurn.content.find((p) => p.text !== undefined)!;
      textPart.text = 'The code word is ZEBRA.';
      const second = await ai.generate({
        model: openAI.model(RESPONSES_ONLY),
        messages: history,
        prompt: 'What is the code word? One word.',
        config,
      });
      const replayed = lastInput().find((i) => i.type === 'message');
      expect(replayed?.content).toEqual([
        expect.objectContaining({ text: 'The code word is ZEBRA.' }),
      ]);
      expect(second.text).toMatch(/zebra/i);
    },
    TIMEOUT
  );

  it(
    'replays a code_interpreter turn',
    async () => {
      const model = openAI.model(RESPONSES_ONLY, {
        ...config,
        tools: [{ type: 'code_interpreter', container: { type: 'auto' } }],
      });
      const first = await ai.generate({
        model,
        prompt: 'Use Python to compute 2**20 and tell me the result.',
      });
      expect(first.message!.content).toContainEqual(
        expect.objectContaining({
          custom: { openai: { type: 'code_interpreter_call' } },
        })
      );
      const second = await ai.generate({
        model,
        messages: copy(first.messages),
        prompt: 'Now halve that number. Just the number.',
      });
      expect(second.text).toMatch(/524288/);
    },
    TIMEOUT
  );
});

maybeDescribe('OpenAI Responses API for any model (live)', () => {
  const MINI = 'gpt-5.4-mini';
  const ai = genkit({ plugins: [openAI({ fetch: recordingFetch })] });
  const getWeather = ai.defineTool(
    {
      name: 'getWeather',
      description: 'Returns the weather for a city.',
      inputSchema: z.object({ city: z.string() }),
    },
    async ({ city }) => `Sunny, 21C in ${city}`
  );
  const last = () => sent[sent.length - 1];
  const copy = (messages: MessageData[]): MessageData[] =>
    JSON.parse(JSON.stringify(messages));
  const envelope = (part: Part) =>
    (part.metadata?.openai as { item?: Record<string, unknown> } | undefined)
      ?.item;

  it(
    'runs tools on gpt-6-astra over the Responses API only',
    async () => {
      const start = sent.length;
      await expect(
        ai.generate({
          model: openAI.model('gpt-6-astra'),
          prompt: 'What is the weather in Paris? Use the tool.',
          tools: [getWeather],
        })
      ).rejects.toThrow(
        expect.objectContaining({ status: 'INVALID_ARGUMENT' })
      );
      expect(sent.length).toBe(start);
      const res = await ai.generate({
        model: openAI.responsesModel('gpt-6-astra'),
        prompt: 'What is the weather in Paris? Use the tool.',
        tools: [getWeather],
      });
      expect(sent.slice(start).every((r) => r.url.endsWith('/responses'))).toBe(
        true
      );
      expect(res.text).toMatch(/21/);
    },
    TIMEOUT
  );

  it(
    'uses the plugin option, and request config over it',
    async () => {
      const responsesAi = genkit({
        plugins: [openAI({ fetch: recordingFetch, transport: 'responses' })],
      });
      await responsesAi.generate({
        model: openAI.model(MINI),
        prompt: 'Say hi.',
      });
      expect(last().url).toMatch(/\/v1\/responses$/);
      const res = await responsesAi.generate({
        model: openAI.model(MINI),
        prompt: 'Say hi.',
        config: { transport: 'chat_completions' },
      });
      expect(last().url).toMatch(/\/v1\/chat\/completions$/);
      expect(res.text.length).toBeGreaterThan(0);
    },
    TIMEOUT
  );

  it(
    'chains a tool loop with previousResponseId',
    async () => {
      const start = sent.length;
      const first = await ai.generate({
        model: openAI.responsesModel(MINI, { reasoningEffort: 'low' }),
        prompt: 'Remember the city Lisbon. Reply OK.',
        config: { store: true },
      });
      const firstId = (
        first.message?.metadata?.openai as { responseId?: string } | undefined
      )?.responseId;
      expect(firstId).toMatch(/^resp_/);
      const res = await ai.generate({
        model: openAI.responsesModel(MINI, {
          reasoningEffort: 'low',
          previousResponseId: firstId,
        }),
        messages: copy(first.messages),
        prompt: 'What is the weather in the city I named? Use the tool.',
        tools: [getWeather],
      });
      const chained = sent.slice(start + 1);
      expect(chained.length).toBeGreaterThan(1);
      expect(chained[0].body.previous_response_id).toBe(firstId);
      expect(chained[0].body.input).toEqual([
        expect.objectContaining({ role: 'user' }),
      ]);
      expect(chained[1].body.previous_response_id).not.toBe(firstId);
      expect(chained[1].body.input).toEqual([
        expect.objectContaining({ type: 'function_call_output' }),
      ]);
      expect(res.text).toMatch(/21/);
    },
    TIMEOUT
  );

  it(
    'replays reasoning summaries and phase',
    async () => {
      const model = openAI.responsesModel(MINI, {
        reasoningEffort: 'low',
        reasoningSummary: 'auto',
        maxOutputTokens: 1024,
      });
      const first = await ai.generate({
        model,
        prompt: 'Which is larger, 2^10 or 10^3? Answer briefly.',
      });
      const second = await ai.generate({
        model,
        messages: copy(first.messages),
        prompt: 'By how much? Just the number.',
      });
      const replayed = (last().body.input as Record<string, unknown>[]).filter(
        (i) => i.type === 'message' && i.role === 'assistant'
      );
      const phases = first.message?.content
        .map((p) => envelope(p)?.phase)
        .filter(Boolean);
      if (phases?.length) {
        expect(replayed[0]).toHaveProperty('phase', phases[0]);
      }
      expect(second.text).toMatch(/24/);
    },
    TIMEOUT
  );

  it.each([
    [undefined, false],
    [true, true],
  ])(
    'sends a store: false turn after an image made with store %s (image replayed: %s)',
    async (store, replayed) => {
      const model = openAI.responsesModel(MINI, {
        tools: [
          { type: 'image_generation', size: '1024x1024', quality: 'low' },
        ],
      });
      const first = await ai.generate({
        model,
        prompt: 'Generate a tiny image of a red circle on white.',
        config: { store },
      });
      expect(first.message?.content.some((p) => p.media)).toBe(true);
      const second = await ai.generate({
        model,
        messages: copy(first.messages),
        prompt: 'Did you just make an image? Yes or no.',
      });
      const images = (last().body.input as Record<string, unknown>[]).filter(
        (i) => i.type === 'image_generation_call'
      );
      expect(images.map((i) => typeof i.id === 'string')).toEqual(
        replayed ? [true] : []
      );
      expect(last().body.store).toBe(false);
      expect(second.text.length).toBeGreaterThan(0);
    },
    TIMEOUT
  );

  it(
    'leaves the chat path as it was',
    async () => {
      const res = await ai.generate({
        model: openAI.model(MINI),
        prompt: 'What is the capital of France? One word.',
      });
      expect(last().url).toMatch(/\/v1\/chat\/completions$/);
      expect(last().body).not.toHaveProperty('transport');
      expect(res.text).toMatch(/paris/i);
    },
    TIMEOUT
  );
});
