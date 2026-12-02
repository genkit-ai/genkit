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

import { googleAI, vertexAI } from '@genkit-ai/google-genai';
import {
  fallback,
  filesystem,
  retry,
  skills,
  toolApproval,
} from '@genkit-ai/middleware';
import { vertexModelGarden } from '@genkit-ai/vertexai/modelgarden';
import { genkit } from 'genkit';
import { logger } from 'genkit/logging';
import { ollama } from 'genkitx-ollama';
import {
  alwaysFail,
  delay,
  failFirstN,
  failTool,
  mockResponse,
  randomFail,
} from './main/middleware.js';

logger.setLogLevel('debug');

// a second instance, just for fun
export const ai2 = genkit({
  name: 'Instance Two',
  model: googleAI.model('gemini-flash-latest'),
  plugins: [googleAI()],
});

export const ai = genkit({
  model: googleAI.model('gemini-flash-latest'),
  // load at least one plugin representing each action type
  plugins: [
    // model providers
    googleAI(),
    ollama({
      models: [
        { name: 'llama2' },
        { name: 'llama3' },
        {
          name: 'gemma',
          type: 'generate',
        },
      ],
      serverAddress: 'http://127.0.0.1:11434', // default local address
    }),
    vertexAI({
      location: 'us-central1',
    }),
    vertexModelGarden({
      location: 'us-central1',
    }),

    //middleware
    fallback.plugin(),
    filesystem.plugin(),
    retry.plugin(),
    skills.plugin(),
    toolApproval.plugin(),

    // testing middleware
    alwaysFail.plugin(),
    delay.plugin(),
    failFirstN.plugin(),
    failTool.plugin(),
    mockResponse.plugin(),
    randomFail.plugin(),
  ],
});
