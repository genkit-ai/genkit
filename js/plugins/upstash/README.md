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

Pass an `UpstashStreamManager` as the `streamManager` of any `genkit/http` route (`actionHandler`, `genkitRouter().add`, or `addAgent` from `genkit/beta/http`) to make your flow streams durable: clients can reconnect to an in-flight stream with its stream id.

```ts
import { Redis } from '@upstash/redis';
import { genkitRouter } from 'genkit/http';
import { serve } from 'genkit/http/node';
import { UpstashStreamManager } from 'genkitx-upstash';

// ... define your flow: myFlow

const streamManager = new UpstashStreamManager({
  redis: Redis.fromEnv(),
  keyPrefix: 'streams:',
});

const api = genkitRouter().add(myFlow, {
  path: '/myDurableFlow',
  streamManager,
});

await serve(api, { port: 8080 });
```

`redis` defaults to `Redis.fromEnv()`. Each stream is stored as a Redis stream under `keyPrefix + streamId` (`keyPrefix` defaults to `genkit-streams:`).

### Limitations

Streams are not expired automatically. Delete old stream keys yourself, for example with a scheduled job, if you don't need them after the flow finishes.
