/**
 * Copyright 2024 Google LLC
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

// This sample is referenced by the genkit docs. Changes should be made to
// both.
import { googleGenAI } from '@genkit-ai/google-genai';
import { genkit, z } from 'genkit';
import { genkitRouter } from 'genkit/http';
import { serve } from 'genkit/http/node';

const ai = genkit({
  plugins: [googleGenAI({ enterprise: false, experimental_debugTraces: true })],
});

export const menuSuggestionFlow = ai.defineFlow(
  {
    name: 'menuSuggestionFlow',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (subject) => {
    const llmResponse = await ai.generate({
      prompt: `Suggest an item for the menu of a ${subject} themed restaurant`,
      model: googleGenAI.model('gemini-flash-latest'),
      config: {
        temperature: 1,
      },
    });

    return llmResponse.throwIfError().text;
  }
);

// Public so the sample can be called with curl; add a contextProvider (for
// example `apiKey()` from 'genkit/context') before deploying.
const api = genkitRouter().add(menuSuggestionFlow, { public: true });

// Listens on 0.0.0.0:$PORT, falling back to 3400.
serve(api).then((server) => console.log(`Listening on ${server.url}`));
