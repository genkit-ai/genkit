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

import { z } from 'genkit';

// Defaults let the flows run from the Dev UI with one click. persona is set
// here too: Genkit JS doesn't apply a .prompt file's `input.default` when
// the prompt is called from code, so hello.prompt's own default isn't used.
export const HelloSchema = z.object({
  name: z.string().default('Ada'),
  persona: z.string().default('Space Pirate'),
});

export const HelloFullNameSchema = z.object({
  firstName: z.string(),
  lastName: z.string(),
  persona: z.string(),
});

export const WeatherSchema = z.object({
  cities: z.array(z.string()).default(['Paris', 'Tokyo']),
});
