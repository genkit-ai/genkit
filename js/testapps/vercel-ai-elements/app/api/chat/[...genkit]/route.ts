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

import { bankingAgent, weatherAgent } from '@/lib/agents';
import { genkitRouter } from 'genkit/beta/http';

// One catch-all route serves both agents. `addAgent` mounts each agent's turn
// route plus the getSnapshot / waitForSnapshot / abort routes its session
// store supports, e.g. POST /api/chat/weather and /api/chat/weather/abort.
//
// The agents are public because this demo has no sign-in. In a real app, give
// the router a default `contextProvider` (or one per agent) so the companion
// routes, which expose session state, are protected along with the turn.
const api = genkitRouter({ basePath: '/api/chat' })
  .addAgent(weatherAgent, { path: '/weather', public: true })
  .addAgent(bankingAgent, { path: '/banking', public: true });

export const POST = api.fetch;

// Agent turns can run long (tool calls, interrupts, waitForSnapshot polls).
export const maxDuration = 300;
