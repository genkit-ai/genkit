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

// Claude served from Google Cloud (Vertex AI) with Application Default
// Credentials: `gcloud auth application-default login`, and
// GOOGLE_CLOUD_PROJECT set (or pass projectId below).

import { anthropic, googleCloud } from '@genkit-ai/anthropic';
import { genkit, z } from 'genkit';

const ai = genkit({
  plugins: [anthropic({ backend: googleCloud() })],
});

ai.defineFlow('google-cloud-hello', async () => {
  const response = await ai.generate({
    model: anthropic.model('claude-sonnet-5'),
    prompt: 'You are a friendly Claude assistant. Greet the user briefly.',
  });
  return response.throwIfError().text;
});

ai.defineFlow('google-cloud-stream', async (_, { sendChunk }) => {
  const { stream, response } = ai.generateStream({
    model: anthropic.model('claude-haiku-4-5'),
    prompt: 'Compose a short limerick about using Genkit on Google Cloud.',
  });
  for await (const chunk of stream) {
    if (chunk.text) sendChunk(chunk.text);
  }
  return (await response).throwIfError().text;
});

// The same model by its dateless ID (as in the plugin's model list) and by
// Vertex AI's versioned ID; both are sent as written.
ai.defineFlow('google-cloud-dateless-id', async () => {
  const response = await ai.generate({
    model: anthropic.model('claude-haiku-4-5'),
    prompt: 'Say hello in one short sentence.',
  });
  return response.throwIfError().text;
});

ai.defineFlow('google-cloud-versioned-id', async () => {
  const response = await ai.generate({
    model: anthropic.model('claude-haiku-4-5@20251001'),
    prompt: 'Say hello in one short sentence.',
  });
  return response.throwIfError().text;
});

// One request sent to a regional endpoint instead of the plugin's location
// (needs Claude quota in us-east5).
ai.defineFlow('google-cloud-location-override', async () => {
  const response = await ai.generate({
    model: anthropic.model('claude-haiku-4-5'),
    prompt: 'Say hello in one short sentence.',
    config: { location: 'us-east5' },
  });
  return response.throwIfError().text;
});

const getWeather = ai.defineTool(
  {
    name: 'getWeather',
    description: 'Gets the current weather for a city.',
    inputSchema: z.object({ city: z.string() }),
    outputSchema: z.string(),
  },
  async ({ city }) => `It is 21°C and sunny in ${city}.`
);

// Beta API (on Google Cloud only the task budgets beta header is sent by
// default), a tool call and structured output in one request.
ai.defineFlow('google-cloud-beta-tool-structured', async () => {
  const response = await ai.generate({
    model: anthropic.model('claude-sonnet-5', { apiVersion: 'beta' }),
    prompt: 'What is the weather in Paris? Answer with the city and a summary.',
    tools: [getWeather],
    output: {
      schema: z.object({ city: z.string(), summary: z.string() }),
    },
  });
  return response.throwIfError().output;
});

// Effort works on Vertex AI without a beta header; task budgets need theirs,
// which the plugin sends by default on Google Cloud.
ai.defineFlow('google-cloud-beta-effort', async () => {
  const response = await ai.generate({
    model: anthropic.model('claude-opus-4-7', { apiVersion: 'beta' }),
    prompt: 'In one sentence, why is the sky blue?',
    config: {
      thinking: { adaptive: true },
      output_config: { effort: 'low' },
    },
  });
  return response.throwIfError().text;
});

ai.defineFlow('google-cloud-beta-task-budget', async () => {
  const response = await ai.generate({
    model: anthropic.model('claude-opus-4-7', { apiVersion: 'beta' }),
    prompt: 'In one sentence, why is the sky blue?',
    config: {
      thinking: { adaptive: true },
      output_config: {
        effort: 'low',
        task_budget: { type: 'tokens', total: 20000 },
      },
    },
  });
  return response.throwIfError().text;
});
