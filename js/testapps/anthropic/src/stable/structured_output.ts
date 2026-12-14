/**
 * Copyright 2025 Google LLC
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

import { anthropic } from '@genkit-ai/anthropic';
import { genkit, z } from 'genkit';

const ai = genkit({
  plugins: [anthropic({ apiKey: process.env.ANTHROPIC_API_KEY })],
});

const sonnet = anthropic.model('claude-sonnet-5-5');

const PersonSchema = z.object({
  name: z.string(),
  age: z.number(),
  city: z.string(),
});

ai.defineFlow('anthropic-stable-generate-person-json', async () => {
  const { output } = await ai.generate({
    model: sonnet,
    prompt:
      'Generate a fictional person with a random name, random age, and random city.',
    output: { schema: PersonSchema, format: 'json', constrained: true },
  });

  return output;
});

ai.defineFlow(
  'anthropic-stable-generate-person-json-stream',
  async (_, { sendChunk }) => {
    const { stream, response } = ai.generateStream({
      model: sonnet,
      prompt:
        'Generate a fictional person with a random name, random age, and random city.',
      output: { schema: PersonSchema, format: 'json', constrained: true },
    });

    for await (const chunk of stream) {
      if (chunk.text) {
        sendChunk(chunk.output);
      }
    }

    return (await response).output;
  }
);
