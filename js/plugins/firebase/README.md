# Firebase plugin for Genkit

The Firebase plugin integrates Genkit with Firebase and Google Cloud. It provides:

- **Auth Context (`@genkit-ai/firebase/context`)** - `firebaseContext()` context provider to verify Firebase Auth and App Check tokens on `genkit/http` routes.
- **Durable Streaming (`@genkit-ai/firebase/beta`)** - persist flow stream state in Firestore or the Realtime Database so streams can be resumed.
- **Session Store (`@genkit-ai/firebase/beta`)** - persist agent session snapshots in Firestore, sharded and scalable to arbitrarily long sessions.
- **Data Connect Tools (`@genkit-ai/firebase/beta/data-connect`)** - expose Firebase Data Connect queries and mutations as Genkit tools.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

See also the official docs for [deploying Genkit with Firebase](https://genkit.dev/docs/js/deployment/firebase/).

## Installing the plugin

```bash
npm i --save @genkit-ai/firebase
```

## Telemetry / Monitoring

This plugin no longer exports telemetry (`enableFirebaseTelemetry` was removed).
To send Genkit traces and metrics to Google Cloud (or any OpenTelemetry backend),
use [`@genkit-ai/otel`](https://www.npmjs.com/package/@genkit-ai/otel):

```ts
import { TraceExporter } from '@google-cloud/opentelemetry-cloud-trace-exporter';
import { GenAiInstrumentation } from '@genkit-ai/otel';
import { NodeSDK } from '@opentelemetry/sdk-node';
import { BatchSpanProcessor } from '@opentelemetry/sdk-trace';
import { configureInstrumentation } from 'genkit/tracing';

new NodeSDK({
  spanProcessors: [new BatchSpanProcessor({ exporter: new TraceExporter() })],
}).start();
configureInstrumentation(new GenAiInstrumentation());
```

## Durable Streaming (Beta)

This plugin provides two `StreamManager` implementations for durable streaming:

- `FirestoreStreamManager`: Persists stream state in Google Firestore.
- `RtdbStreamManager`: Persists stream state in the Firebase Realtime Database.

You can pass these to any `genkit/http` route (`actionHandler`, `genkitRouter().add`, or `addAgent` from `genkit/beta/http`) to make your flow streams durable: clients can reconnect to an in-flight stream with its stream id.

### Usage

To use a stream manager, import it from `@genkit-ai/firebase/beta` and set it as the route's `streamManager`:

```ts
import { firebaseContext } from '@genkit-ai/firebase/context';
import { FirestoreStreamManager } from '@genkit-ai/firebase/beta';
import { initializeApp } from 'firebase-admin/app';
import { getFirestore } from 'firebase-admin/firestore';
import { genkitRouter } from 'genkit/http';
import { serve } from 'genkit/http/node';

// ... define your flow: myFlow

const fApp = initializeApp();
const firestore = new FirestoreStreamManager({
  firebaseApp: fApp,
  db: getFirestore(fApp),
  collection: 'streams',
});

// Only signed-in Firebase users can start (or resubscribe to) a stream.
const auth = firebaseContext({ signedIn: true });

const api = genkitRouter({ contextProvider: auth }).add(myFlow, {
  path: '/myDurableFlow',
  streamManager: firestore,
});

await serve(api, { port: 8080 });
```

Similarly, for the Realtime Database:

```ts
import { RtdbStreamManager } from '@genkit-ai/firebase/beta';

const rtdb = new RtdbStreamManager({
  firebaseApp: fApp,
  refPrefix: 'streams',
});

api.add(myFlow, { path: '/myDurableRtdbFlow', streamManager: rtdb });
```

### Limitations

- **Firestore**: The entire stream history (chunks and final result) is stored in a single document. Firestore has a strict [1MB limitation on document size](https://firebase.google.com/docs/firestore/quotas). If your stream output exceeds this limit, the flow will fail.
- **Realtime Database**: While RTDB does not have the same 1MB limit, storing very large streams may impact performance or hit other quotas.

## Session Store (Beta)

`FirestoreSessionStore` is a Firestore-backed `SessionStore` for persisting agent session snapshots. It is a thin Firebase wrapper around the core implementation in [`@genkit-ai/google-cloud`](https://www.npmjs.com/package/@genkit-ai/google-cloud), adding a `firebaseApp` option for deriving the Firestore instance from a Firebase app. Unlike a naive single-document store, it persists each turn as an incremental JSON Patch diff anchored to periodic, sharded full-state checkpoints, so:

- No single document approaches Firestore's [1 MiB limit](https://firebase.google.com/docs/firestore/quotas) (state is sharded across documents).
- The number of documents read/written per turn is bounded by `checkpointInterval` rather than total session length, so it scales to arbitrarily long sessions (e.g. long-lived chatbots, coding agents).
- Reconstruction uses only document-ID lookups inside a read-only transaction, so it needs no secondary indexes and is strongly consistent.

### Usage

Import it from `@genkit-ai/firebase/beta` and pass it as the `store` when defining an agent:

```ts
import { genkit } from 'genkit/beta';
import { FirestoreSessionStore } from '@genkit-ai/firebase/beta';
import { initializeApp } from 'firebase-admin/app';

const fApp = initializeApp();

const ai = genkit({
  plugins: [
    // ...
  ],
});

const myAgent = ai.defineAgent({
  name: 'myAgent',
  model: 'googlegenai/gemini-flash-latest',
  system: 'You are a helpful assistant.',
  store: new FirestoreSessionStore({ firebaseApp: fApp }),
});
```

### Options

`FirestoreSessionStore` accepts the following options:

- `firebaseApp`: A Firebase app to derive the Firestore instance from.
- `db`: An explicit Firestore instance. Takes precedence over `firebaseApp`.
- `collection`: The collection where snapshot documents are stored. Defaults to `"genkit-sessions"`. Two companion collections are derived from it: `"<collection>-pointers"` (one pointer document per session) and `"<collection>-shards"` (the sharded checkpoint state).
- `checkpointInterval`: Number of turns between full-state checkpoints. Defaults to `25`. Lower it (e.g. `10`) for small-state, read-heavy sessions; raise it (e.g. `50`-`100`) for large per-turn state retained for a long time.
- `shardSize`: Maximum size in bytes of a single shard / diff document. Defaults to `512 KiB`. Any diff exceeding this is promoted to a sharded checkpoint so no document approaches the 1 MiB limit.

## Data Connect Tools (Beta)

`dataConnectTools` turns the queries and mutations of a Firebase Data Connect connector into Genkit tools. It is driven by the JSON file that the `llmTools` generator writes. Enable the generator in `connector.yaml`:

```yaml
connectorId: tools
generate:
  llmTools:
    outputFile: ../../tools.json
```

### Usage

```ts
import { googleGenAI } from '@genkit-ai/google-genai';
import { dataConnectTools } from '@genkit-ai/firebase/beta/data-connect';
import { initializeApp } from 'firebase/app';
import { genkit } from 'genkit';

const app = initializeApp({/* your Firebase client config */});

const ai = genkit({
  plugins: [
    googleGenAI(),
    dataConnectTools({
      name: 'myTools',
      configFile: 'tools.json',
      firebaseApp: app,
    }),
  ],
});

const { text } = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'List my open orders.',
  // Tools are named `<plugin name>/<operation name>`.
  tools: ['myTools/ListOrders'],
});
```

If the generated definitions are already in memory, pass them as `config` instead of `configFile`. One of the two is required.

The plugin uses the Firebase _client_ SDK, so it has no administrative access to Data Connect. Calls run as the user on `context`: use the `firebaseContext()` context provider, or put a `firebaseApp` on the context yourself.

### Options

- `name` (required): plugin name, used as the prefix of every tool.
- `configFile`: path to the file written by the `llmTools` generator.
- `config`: the same definitions as an object. Used instead of `configFile` when both are given.
- `firebaseApp`: a Firebase client config, `FirebaseApp` or `FirebaseServerApp`. A `firebaseApp` on the request context takes precedence over it. Falls back to the default app if omitted.
- `onError`: `'return'` (default) hands a failed operation's error to the model, `'throw'` stops execution. A function `(tool, error) => result` customises what the model sees.

## Migrating from 1.x to 2.x

- **Telemetry removed:** `enableFirebaseTelemetry()` was removed. Use [`@genkit-ai/otel`](https://www.npmjs.com/package/@genkit-ai/otel) with your OpenTelemetry SDK and exporter (see [Telemetry / Monitoring](#telemetry--monitoring) above).
- **Firestore retriever removed:** `defineFirestoreRetriever` was removed along with Genkit's retriever API. Query Firestore directly inside a flow or tool instead.
- **Subpath exports only:** The root `@genkit-ai/firebase` entry point has no exports. Import from `@genkit-ai/firebase/context`, `@genkit-ai/firebase/beta`, or `@genkit-ai/firebase/beta/data-connect`.
- Requires Genkit 2.x, Node.js 22.12+, and ESM.

---

The sources for this package are in the main [Genkit](https://github.com/genkit-ai/genkit) repo. Please file issues and pull requests against that repo.

Usage information and reference details can be found in [Genkit documentation](https://genkit.dev/).

License: Apache 2.0
