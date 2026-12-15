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

import { openAICompatible } from '@genkit-ai/compat-oai';
import { deepSeek } from '@genkit-ai/compat-oai/deepseek';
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
import { Session } from 'genkit/beta';
import { genkitRouter as betaGenkitRouter } from 'genkit/beta/http';
import { actionHandler, genkitRouter } from 'genkit/http';
import { serve, toNodeHandler } from 'genkit/http/node';
import {
  foldToolResponseContent,
  retry,
  simulateConstrainedGeneration,
} from 'genkit/middleware';
import { modelRef } from 'genkit/model';
import { embedder } from 'genkit/plugin';
import { ollama } from 'genkitx-ollama';

// This file compiles to CommonJS, so every import above becomes a require()
// of an ESM-only Genkit package (Node require(esm), >= 20.19 / 22.12).
if (typeof require !== 'function' || typeof module !== 'object') {
  throw new Error('expected to run as a CommonJS module');
}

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
Session;
modelRef;
retry;
foldToolResponseContent;
simulateConstrainedGeneration;
embedder;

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
