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
import * as clc from 'colorette';
import { genkit, type Genkit } from 'genkit';
import { testModels } from 'genkit/testing';
//import { ollama } from 'genkitx-ollama';
//import { openAI } from '@genkit-ai/compat-oai/openai';

// One Genkit instance per backend. googleGenAI names its models
// googlegenai/<model> on both backends, so the same model names run on each.
// TODO: add Vertex AI Model Garden models.
const backends: Record<string, { ai: Genkit; models: string[] }> = {
  'Gemini Developer API': {
    ai: genkit({
      plugins: [
        googleGenAI({ enterprise: false, experimental_debugTraces: true }),
        // Needs a local Ollama server (ollama serve; ollama pull gemma2);
        // then add 'ollama/gemma2' to the models below.
        //ollama({
        //  models: [{ name: 'gemma2', type: 'chat' }],
        //  serverAddress: 'http://127.0.0.1:11434', // default local address
        //}),
        //openAI(),
      ],
    }),
    models: [
      'googlegenai/gemini-4-carbon',
      'googlegenai/gemini-4-hydrogen',
      // 'openai/gpt-4o',
      // 'openai/gpt-4o-mini',
    ],
  },
  'Gemini platform API': {
    ai: genkit({
      plugins: [
        googleGenAI({ enterprise: true, experimental_debugTraces: true }),
      ],
    }),
    models: ['googlegenai/gemini-4-carbon', 'googlegenai/gemini-4-hydrogen'],
  },
};

async function main() {
  let failed = false;
  for (const [backend, { ai, models }] of Object.entries(backends)) {
    console.log(clc.bold(`\n=== ${backend}`));
    const report = await testModels(ai.registry, models);
    for (const test of report) {
      console.log(`${clc.bold('Test:')} ${test.description}`);
      for (const model of test.models) {
        if (model.passed) {
          console.log(
            `  - ${clc.bold(clc.green('PASSED'))}: ${clc.bold(model.name)}`
          );
        } else if (model.skipped) {
          console.log(
            `  - ${clc.bold(clc.yellow('SKIPPED'))}: ${clc.bold(model.name)}`
          );
        } else {
          failed = true;
          console.log(
            `  - ${clc.bold(clc.red('FAILED'))}: ${clc.bold(model.name)}`
          );
          if (model.error?.message) {
            console.log(prefixText(model.error?.message, '    '));
          }
          if (model.error?.stack) {
            console.log(prefixText(model.error?.stack, '    '));
          }
        }
      }
    }
  }
  if (failed) {
    process.exitCode = 1;
  }
}
main();

function prefixText(txt: string, prefix: string) {
  return txt
    .split('\n')
    .map((t) => prefix + t)
    .join('\n');
}
