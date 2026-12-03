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

import express from 'express';
import { genkitRouter } from 'genkit/beta/http';
import { toNodeHandler } from 'genkit/http/node';
import { existsSync } from 'node:fs';
import { join } from 'node:path';

import { branchingAgent, demonstrateBranching } from './branching-agent.js';
import { researchAgent, testResearchAgent } from './research-agent.js';
import {
  testWeatherAgentStateless,
  weatherAgentStateless,
} from './weather-agent-stateless.js';
import {
  testWeatherAgent,
  testWeatherAgentStream,
  weatherAgent,
} from './weather-agent.js';
import { testWorkspaceAgent, workspaceAgent } from './workspace-agent.js';

import {
  fileStoreAgent,
  pruningAgent,
  testFileStoreAgent,
  testFileStoreChainPruningAgent,
} from './file-store-agent.js';

import {
  authContextAgent,
  testAuthContextAgent,
} from './auth-context-agent.js';
import { backgroundAgent, testBackgroundAgent } from './background-agent.js';
import { bankingAgent, testBankingAgent } from './banking-agent.js';
import {
  codingAgent,
  listWorkspaceFiles,
  readWorkspaceFile,
  testCodingAgent,
} from './coding-agent.js';
import { commanderAgent, testCommanderAgent } from './commander-agent.js';
import {
  orchestratorAgent,
  testOrchestratorAgent,
  testOrchestratorAgentSimple,
} from './orchestrator-agent.js';
import { taskAgent, testTaskAgent } from './task-agent.js';
import {
  testTripPlannerAgent,
  tripPlannerAgent,
} from './trip-planner-agent.js';

// Force-reference all agents/flows so they register with Genkit.
// (Side-effect imports would also work, but explicit references
// make it clear which actions are available.)
void [
  researchAgent,
  testResearchAgent,
  weatherAgent,
  testWeatherAgent,
  testWeatherAgentStream,
  branchingAgent,
  demonstrateBranching,
  weatherAgentStateless,
  testWeatherAgentStateless,
  workspaceAgent,
  testWorkspaceAgent,
  fileStoreAgent,
  testFileStoreAgent,
  pruningAgent,
  testFileStoreChainPruningAgent,
  bankingAgent,
  testBankingAgent,
  backgroundAgent,
  testBackgroundAgent,
  taskAgent,
  testTaskAgent,
  orchestratorAgent,
  testOrchestratorAgent,
  testOrchestratorAgentSimple,
  commanderAgent,
  testCommanderAgent,
  tripPlannerAgent,
  testTripPlannerAgent,
  codingAgent,
  testCodingAgent,
  listWorkspaceFiles,
  readWorkspaceFile,
  authContextAgent,
  testAuthContextAgent,
];

export * from './background-agent.js';
export * from './banking-agent.js';
export * from './orchestrator-agent.js';

// ---------------------------------------------------------------------------
// HTTP API: every agent at /api/<name>, plus the companion routes its store
// supports (/getSnapshot, /waitForSnapshot, /abort), the layout remoteAgent
// expects.
// ---------------------------------------------------------------------------

// This is a local demo with no sign-in, so routes are public. A real app
// passes `contextProvider` (to genkitRouter() or per route) instead, and it
// then covers each agent's companion routes too.
const demo = { public: true } as const;

const api = genkitRouter({
  // The Vite dev server (and CodingAgent, which calls :8080 directly) runs
  // on another origin.
  cors: {
    allowedHeaders: [
      'content-type',
      'x-genkit-stream-id',
      // Sent by the custom transport sample (custom-transport-client.ts).
      'x-request-id',
    ],
  },
})
  .addAgent(researchAgent, demo)
  .addAgent(weatherAgent, demo)
  .addAgent(weatherAgentStateless, demo)
  .addAgent(bankingAgent, demo)
  .addAgent(workspaceAgent, demo)
  .addAgent(backgroundAgent, demo)
  .addAgent(branchingAgent, demo)
  .addAgent(taskAgent, demo)
  .addAgent(orchestratorAgent, demo)
  .addAgent(commanderAgent, demo)
  // definePromptAgent names the action after the prompt ('tripPlanner'), but
  // the web UI calls /api/tripPlannerAgent.
  .addAgent(tripPlannerAgent, { ...demo, path: '/tripPlannerAgent' })
  .addAgent(codingAgent, demo)
  // Workspace browser for the coding agent UI.
  .add(listWorkspaceFiles, { ...demo, path: '/workspace/files' })
  .add(readWorkspaceFile, { ...demo, path: '/workspace/file' });

const app = express();
// Express strips the mount path, so the router needs no basePath. Unknown
// /api/* paths fall through to the next handler.
app.use('/api', toNodeHandler(api));

// ---------------------------------------------------------------------------
// Static web UI: serve the compiled Vite app (web/dist) so the whole demo
// can run from a single server. Run "pnpm run build:web" to generate it.
// (For development with hot-reload, use the Vite dev server instead.)
// ---------------------------------------------------------------------------
const webDist = join(__dirname, '..', 'web', 'dist');
if (existsSync(webDist)) {
  app.use(express.static(webDist));
  // SPA fallback: send index.html for any non-API GET request so client-side
  // routing (react-router) works on page reload / deep links.
  app.get(/^\/(?!api\/).*/, (_req, res) => {
    res.sendFile(join(webDist, 'index.html'));
  });
}

const PORT = process.env.PORT ? parseInt(process.env.PORT) : 8080;
app.listen(PORT, () => {
  console.log(`\nServer running on http://localhost:${PORT}`);
  if (existsSync(webDist)) {
    console.log(`   Web UI: open http://localhost:${PORT}\n`);
  } else {
    console.log(
      `   Web UI not built. Run "pnpm run build:web" to serve it here,`
    );
    console.log(
      `   or "pnpm run web:dev" for the Vite dev server (http://localhost:5173).\n`
    );
  }
});
