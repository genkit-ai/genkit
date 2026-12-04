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

// Type-level assertions for `genkit/http`. Never executed: type-checked by
// `tsconfig.test.json` (part of `pnpm check`), since the runtime test runner
// strips types without checking.

import { InMemoryStreamManager } from '../../src/beta.js';
import { apiKey, type ContextProvider } from '../../src/context.js';
import {
  actionHandler,
  type Access,
  type FetchHandler,
} from '../../src/http.js';
import { genkit, z } from '../../src/index.js';

const ai = genkit({});
const helloFlow = ai.defineFlow(
  { name: 'hello', inputSchema: z.object({ name: z.string() }) },
  async ({ name }) => `hello ${name}`
);
const bearerAuth: ContextProvider<{ auth: { userId: string } }> = () => ({
  auth: { userId: 'u' },
});

// Every handler states who may call it.
export function accessIsRequired() {
  // @ts-expect-error options are required.
  actionHandler(helloFlow);
  // @ts-expect-error one of contextProvider or public is required.
  actionHandler(helloFlow, {});
  // @ts-expect-error a stream manager is not an access choice.
  actionHandler(helloFlow, { streamManager: new InMemoryStreamManager() });
  // @ts-expect-error public must be `true`.
  actionHandler(helloFlow, { public: false });
  // @ts-expect-error contextProvider and public are exclusive.
  actionHandler(helloFlow, { contextProvider: bearerAuth, public: true });
}

export function validAccess(): FetchHandler[] {
  return [
    actionHandler(helloFlow, { public: true }),
    actionHandler(helloFlow, { contextProvider: bearerAuth }),
    actionHandler(helloFlow, { contextProvider: apiKey('secret') }),
    actionHandler(helloFlow, {
      contextProvider: bearerAuth,
      streamManager: new InMemoryStreamManager(),
    }),
  ];
}

// The provider sees the action's (unvalidated) input type.
export function providerInputIsTyped() {
  actionHandler(helloFlow, {
    contextProvider: ({ input }) => {
      const name: string = input.name;
      return { auth: { name } };
    },
  });
  const numberFlow = ai.defineFlow(
    { name: 'n', inputSchema: z.number() },
    async (n) => n
  );
  const wantsName: ContextProvider<{}, { name: string }> = () => ({});
  // @ts-expect-error provider expects a different input shape.
  actionHandler(numberFlow, { contextProvider: wantsName });
}

// `Access` is usable on its own, e.g. for wrapper helpers.
export const publicAccess: Access = { public: true };
