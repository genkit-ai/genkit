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
import { ai } from '../genkit.js';
import { MenuQuestionInputSchema } from '../types.js';
import { menuTool } from './tools.js';

// The prompt uses a tool which will load the menu data,
// if the user asks a reasonable question about the menu.

export const s02_dataMenuPrompt = ai.definePrompt({
  name: 's02_dataMenu',
  model: googleGenAI.model('gemini-flash-latest'),
  input: { schema: MenuQuestionInputSchema },
  output: { format: 'text' },
  tools: [menuTool],
  config: {
    temperature: 0.2,
  },
  messages: `
You are acting as a helpful AI assistant named Walt that can answer
questions about the food available on the menu at Walt's Burgers.

Answer this customer's question, in a concise and helpful manner,
as long as it is about food on the menu or something harmless like sports.

DO NOT INVENT ITEMS NOT ON THE MENU. USE THE TOOL.

Question:
{{question}} ?
`,
});
