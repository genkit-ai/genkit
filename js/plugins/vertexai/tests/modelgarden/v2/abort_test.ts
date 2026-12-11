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

import * as anthropic from '../../../src/modelgarden/v2/anthropic.js';
import * as llama from '../../../src/modelgarden/v2/llama.js';
import * as mistral from '../../../src/modelgarden/v2/mistral.js';
import { describeAbort, fakeAuthClient } from '../abort_suite.js';

const clientOptions = {
  location: 'us-east5',
  projectId: 'project',
  authClient: fakeAuthClient,
};

describeAbort('Model Garden v2 abortSignal', {
  anthropic: () => anthropic.defineModel('claude-sonnet-4-6', clientOptions),
  mistral: () => mistral.defineModel('mistral-medium-3', clientOptions),
  llama: () =>
    llama.defineModel('meta/llama-3.3-70b-instruct-maas', clientOptions),
});
