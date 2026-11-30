# Upstash Redis plugin for Genkit

This plugin provides a `StreamManager` for durable streaming (Beta) backed by [Upstash Redis](https://upstash.com/docs/redis/overall/getstarted), so clients can disconnect and reconnect to a flow stream without losing its state.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

## Installing the plugin

```bash
npm i --save genkitx-upstash
```

## Durable Streaming (Beta)

Provide an `UpstashStreamManager` to `expressHandler` or `appRoute` to make your flow streams durable:

```ts
import { expressHandler } from '@genkit-ai/express';
import { Redis } from '@upstash/redis';
import express from 'express';
import { UpstashStreamManager } from 'genkitx-upstash';

// ... define your flow: myFlow

const streamManager = new UpstashStreamManager({
  redis: Redis.fromEnv(),
  keyPrefix: 'streams:',
});

const app = express();
app.use(express.json());

app.post('/myDurableFlow', expressHandler(myFlow, { streamManager }));

app.listen(8080);
```

`redis` defaults to `Redis.fromEnv()`. Each stream is stored as a Redis stream under `keyPrefix + streamId` (`keyPrefix` defaults to `genkit-streams:`).

Stream keys expire `ttlSeconds` after their last event (defaults to 3600), so a client can reconnect to a finished stream until then. Stream ids may only contain letters, digits, `-` and `_`.
