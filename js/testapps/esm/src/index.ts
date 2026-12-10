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

import { openAICompatible } from '@genkit-ai/compat-oai';
import { deepSeek } from '@genkit-ai/compat-oai/deepseek';
import { mistral } from '@genkit-ai/compat-oai/mistral';
import { openAI } from '@genkit-ai/compat-oai/openai';
import { xAI } from '@genkit-ai/compat-oai/xai';
import { firebaseContext } from '@genkit-ai/firebase/context';
import { modelArmor } from '@genkit-ai/google-cloud';
import { googleAI, googleGenAI, vertexAI } from '@genkit-ai/google-genai';
import {
  createMcpServer,
  defineMcpClient,
  defineMcpHost,
} from '@genkit-ai/mcp';
import { vertexModelGarden } from '@genkit-ai/vertexai/modelgarden';
import { genkit } from 'genkit';
import { genkitRouter as betaGenkitRouter } from 'genkit/beta/http';
import { actionHandler, genkitRouter } from 'genkit/http';
import { serve, toNodeHandler } from 'genkit/http/node';
import { ollama } from 'genkitx-ollama';

firebaseContext();
modelArmor;
googleGenAI;
googleAI;
vertexAI;
vertexModelGarden;
ollama;
defineMcpClient;
createMcpServer;
defineMcpHost;
openAICompatible;
openAI;
xAI;
deepSeek;
mistral;

process.env.OPENAI_API_KEY = 'fake';
process.env.GEMINI_API_KEY = 'fake';

export const ai = genkit({
  plugins: [
    openAI({ apiKey: 'fake-oai-key' }),
    googleGenAI({ enterprise: false, apiKey: 'fake-goog-key' }),
  ],
});
const hello = ai.defineFlow('hello', () => 'hello');
actionHandler(hello, { public: true });
toNodeHandler(genkitRouter().add(hello, { public: true }));
toNodeHandler(betaGenkitRouter().add(hello, { public: true }));
serve;
