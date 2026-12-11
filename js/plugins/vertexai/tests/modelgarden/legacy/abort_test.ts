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

import { anthropicModel } from '../../../src/modelgarden/legacy/anthropic.js';
import { mistralModel } from '../../../src/modelgarden/legacy/mistral.js';
import { modelGardenOpenaiCompatibleModel } from '../../../src/modelgarden/legacy/model_garden.js';
import { describeAbort, fakeAuthClient } from '../abort_suite.js';

describeAbort('Model Garden legacy abortSignal', {
  anthropic: () => anthropicModel('claude-sonnet-4', 'project', 'us-east5'),
  mistral: () => mistralModel('mistral-large', 'project', 'us-central1'),
  llama: () =>
    modelGardenOpenaiCompatibleModel(
      'llama-3.1',
      'project',
      'us-central1',
      fakeAuthClient,
      undefined
    ),
});
