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

import { googleGenAI } from '@genkit-ai/google-genai';
import { UserFacingError, z } from 'genkit';
import { ai, menuStore } from './genkit.js';

export const menuQAFlow = ai.defineFlow(
  {
    name: 'menuQA',
    inputSchema: z
      .string()
      .describe('A question about the menu (run indexMenu first)')
      .default('What burgers are on the menu?'),
    outputSchema: z.string(),
  },
  async (input: string) => {
    // retrieve relevant documents
    const docs = await ai.run('retrieve', () =>
      menuStore.query(input, { k: 3 })
    );
    if (docs.length === 0) {
      throw new UserFacingError(
        'FAILED_PRECONDITION',
        'The menu index is empty: run the indexMenu flow first.'
      );
    }

    // generate a response
    const llmResponse = await ai.generate({
      model: googleGenAI.model('gemini-4-hydrogen'),
      prompt: `
    You are acting as a helpful AI assistant that can answer 
    questions about the food available on the menu at Genkit Grub Pub.
    
    Use only the context provided to answer the question.
    If you don't know, do not make up an answer.
    Do not add or change items on the menu.

    Context:
    ${docs.map((d) => d.text).join('\n\n')}

    Question: ${input}
    `,
    });

    const output = llmResponse.throwIfError().text;
    return output;
  }
);
