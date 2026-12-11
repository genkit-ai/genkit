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

import {
  FirestoreStreamManager,
  RtdbStreamManager,
} from '@genkit-ai/firebase/beta';
import { initializeApp } from 'firebase-admin/app';
import { getFirestore } from 'firebase-admin/firestore';
import { genkit, z } from 'genkit';
import { InMemoryStreamManager } from 'genkit/beta';
import { genkitRouter } from 'genkit/http';
import { serve } from 'genkit/http/node';

const ai = genkit({});

export const streamy = ai.defineFlow(
  {
    name: 'streamy',
    inputSchema: z.number(),
    outputSchema: z.string(),
    streamSchema: z.object({ count: z.number() }),
  },
  async (count, { sendChunk }) => {
    let i = 0;
    for (; i < count; i++) {
      await new Promise((r) => setTimeout(r, 1000));
      sendChunk({ count: i });
    }
    return `done: ${count}, streamed: ${i} times`;
  }
);

export const streamyThrowy = ai.defineFlow(
  {
    name: 'streamyThrowy',
    inputSchema: z.number(),
    outputSchema: z.string(),
    streamSchema: z.object({ count: z.number() }),
  },
  async (count, { sendChunk }) => {
    let i = 0;
    for (; i < count; i++) {
      if (i == 3) {
        throw new Error('whoops');
      }
      await new Promise((r) => setTimeout(r, 1000));
      sendChunk({ count: i });
    }
    return `done: ${count}, streamed: ${i} times`;
  }
);

const fApp = initializeApp();
export const rtdb = new RtdbStreamManager({
  firebaseApp: fApp,
  refPrefix: 'streamy',
});
export const firestore = new FirestoreStreamManager({
  firebaseApp: fApp,
  db: getFirestore(fApp),
  collection: 'streamy',
});

const inMemory = new InMemoryStreamManager();

// Each flow is served once per stream manager. The routes are public because
// this is a local demo; real apps should pass a contextProvider, since anyone
// holding a stream id can resubscribe to that stream.
const api = genkitRouter()
  .add(streamy, { public: true, streamManager: inMemory })
  .add(streamy, {
    path: '/streamyFirestore',
    public: true,
    streamManager: firestore,
  })
  .add(streamy, { path: '/streamyRtdb', public: true, streamManager: rtdb })
  .add(streamyThrowy, { public: true, streamManager: inMemory })
  .add(streamyThrowy, {
    path: '/streamyThrowyFirestore',
    public: true,
    streamManager: firestore,
  })
  .add(streamyThrowy, {
    path: '/streamyThrowyRtdb',
    public: true,
    streamManager: rtdb,
  });

serve(api, { port: 3500 }).then((server) => {
  console.log(`Listening on ${server.url}`);
});
