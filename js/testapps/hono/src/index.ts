/**
 * Copyright 2025 Google LLC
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
import { serve } from '@hono/node-server';
import { UserFacingError, genkit, z } from 'genkit';
import type { ContextProvider } from 'genkit/context';
import { actionHandler, genkitRouter } from 'genkit/http';
import { Hono } from 'hono';

const ai = genkit({
  plugins: [googleGenAI({ enterprise: false, experimental_debugTraces: true })],
});

// Example: context provider for auth (require header: Authorization: Bearer open-sesame)
const authContextProvider: ContextProvider<{ userId: string }> = (req) => {
  const auth = req.headers['authorization'];
  if (auth !== 'Bearer open-sesame') {
    throw new UserFacingError(
      'PERMISSION_DENIED',
      'Invalid or missing Authorization header. Use: Bearer open-sesame'
    );
  }
  return { userId: 'authenticated-user' };
};

// Actions (flows) served over HTTP via genkit/http
const helloFlow = ai.defineFlow('hello', async (input: string) => {
  const { text, error } = await ai.generate({
    model: googleGenAI.model('gemini-flash-latest'),
    prompt: `Say hello to: ${input}`,
  });
  if (error) throw error;
  return text;
});

const greetingFlow = ai.defineFlow(
  {
    name: 'greeting',
    inputSchema: z.object({ name: z.string() }),
  },
  async (input) => {
    const { text, error } = await ai.generate({
      model: googleGenAI.model('gemini-flash-latest'),
      prompt: `Write a short greeting for someone named ${input.name}.`,
    });
    if (error) throw error;
    return text;
  }
);

const streamingFlow = ai.defineFlow(
  {
    name: 'streaming',
    inputSchema: z.object({ prompt: z.string() }),
  },
  async (input, { sendChunk }) => {
    const { stream, response } = ai.generateStream({
      model: googleGenAI.model('gemini-flash-latest'),
      prompt: input.prompt,
    });
    let full = '';
    for await (const chunk of stream) {
      full += chunk.text ?? '';
      sendChunk(chunk.text ?? '');
    }
    // A failed generation ends the stream early; the response says why.
    (await response).throwIfError();
    return full;
  }
);

// Example: action that uses context (auth), secured with a context provider
const secureGreetingFlow = ai.defineFlow(
  {
    name: 'secureGreeting',
    inputSchema: z.object({ name: z.string() }),
  },
  async (input, { context }) => {
    const { text, error } = await ai.generate({
      model: googleGenAI.model('gemini-flash-latest'),
      prompt: `Say a short greeting to ${input.name} (user ${context?.userId}).`,
    });
    if (error) throw error;
    return text?.trim() ?? '';
  }
);

// Fetch-native: the router takes a Web `Request` and returns a `Response`, so
// Hono passes `c.req.raw` straight through. The demo flows are public; every
// route must either be public or name a context provider.
const api = genkitRouter({ basePath: '/api' })
  .add(helloFlow, { public: true })
  .add(greetingFlow, { public: true })
  .add(streamingFlow, { public: true })
  .add(secureGreetingFlow, { contextProvider: authContextProvider });

// A model served as a single action. Model routes let any caller spend your
// quota, so this one requires auth too.
const flash = await googleGenAI({ enterprise: false }).model(
  'gemini-flash-latest'
);
const flashHandler = actionHandler(flash, {
  contextProvider: authContextProvider,
});

const app = new Hono();

app.get('/', (c) =>
  c.json({
    message: 'Genkit + Hono + genkit/http',
    actions: api.routes.map((r) => r.path),
    usage:
      'POST /api/<actionName> with body { "data": <input> }. secureGreeting and /models/gemini-flash require header: Authorization: Bearer open-sesame',
  })
);

app.post('/models/gemini-flash', (c) => flashHandler(c.req.raw));

app.all('/api/*', (c) => api.fetch(c.req.raw));

const port = Number(process.env.PORT) || 3780;
serve({ fetch: app.fetch, port }, (info) => {
  console.log(`Listening on http://localhost:${info.port}`);
  console.log(
    `Genkit actions: http://localhost:${info.port}/api/hello, /api/greeting, /api/streaming, /api/secureGreeting`
  );
});
