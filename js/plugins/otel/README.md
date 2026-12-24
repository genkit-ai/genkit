# @genkit-ai/otel

OpenTelemetry GenAI semantic-conventions instrumentation for Genkit.

> **Building with a coding agent? Install the Genkit JS skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-js
> ```
>
> It teaches your agent the current Genkit JS APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

This plugin maps Genkit actions to the [OpenTelemetry GenAI semantic
conventions](https://github.com/open-telemetry/semantic-conventions-genai):

- Model actions become `chat <model>` client spans carrying `gen_ai.*`
  attributes (provider, model, request config, response finish reasons, token
  usage).
- Tool actions can optionally become `execute_tool <name>` spans.
- Every other Genkit action type becomes a generic span tagged with
  `genkit.action.type` so the trace tree stays connected.
- The two spec metrics `gen_ai.client.token.usage` and
  `gen_ai.client.operation.duration` are emitted per model call.

The application owns the OpenTelemetry SDK: configure your TracerProvider /
MeterProvider / LoggerProvider (e.g. via `@opentelemetry/sdk-node`) before
constructing Genkit. When no SDK is configured, `@opentelemetry/api` returns
non-recording spans / no-op instruments and the provider is inert.

## Installation

```bash
npm i @genkit-ai/otel @opentelemetry/sdk-node
```

## Usage

```ts
import { NodeSDK } from '@opentelemetry/sdk-node';
import { genkit } from 'genkit';
import { configureInstrumentation } from 'genkit/tracing';
import { googleGenAI } from '@genkit-ai/google-genai';
import { GenAiInstrumentation } from '@genkit-ai/otel';

// 1. The app owns the OTel SDK. With no arguments it configures exporters
//    from the standard OTEL_* env vars (endpoint, protocol), so it works
//    against a local collector and under `genkit start --experimental-use-otel`.
const sdk = new NodeSDK();
sdk.start();

// 2. Route Genkit telemetry through the GenAI provider. It composes with the
//    built-in dev instrumentation that feeds the Developer UI.
configureInstrumentation(new GenAiInstrumentation());

// 3. Use Genkit as usual.
const ai = genkit({ plugins: [googleGenAI()] });
const { text } = await ai.generate({
  model: googleGenAI.model('gemini-flash-latest'),
  prompt: 'Explain OpenTelemetry in one sentence.',
});
console.log(text);
```

## Compatibility

Genkit core has no OpenTelemetry dependency and records nothing outside the
Developer UI unless an instrumentation is configured, so
`configureInstrumentation(new GenAiInstrumentation())` is what turns
OpenTelemetry export on.

This replaces `enableFirebaseTelemetry()` (`@genkit-ai/firebase`) and
`enableGoogleCloudTelemetry()` (`@genkit-ai/google-cloud`), which were removed.
To keep exporting to Google Cloud, register a Cloud Trace exporter with the SDK:

```ts
import { TraceExporter } from '@google-cloud/opentelemetry-cloud-trace-exporter';
import { NodeSDK } from '@opentelemetry/sdk-node';
import { BatchSpanProcessor } from '@opentelemetry/sdk-trace';

new NodeSDK({
  spanProcessors: [new BatchSpanProcessor({ exporter: new TraceExporter() })],
}).start();
configureInstrumentation(new GenAiInstrumentation());
```

## Options

`new GenAiInstrumentation(options)` accepts:

| Option                    | Default          | Description                                                         |
| ------------------------- | ---------------- | ------------------------------------------------------------------- |
| `contentCapturingMode`    | env-gated        | Where spec-shaped message content is recorded (see below).          |
| `captureActionIO`         | `false`          | Record raw Genkit input/output as `genkit.input` / `genkit.output`. |
| `emitToolSpans`           | `false`          | Emit `execute_tool` spans for tool actions.                         |
| `emitMetrics`             | `true`           | Emit the GenAI client metrics.                                      |
| `scopeName`               | `'genkit-genai'` | Instrumentation scope for the tracer/meter/logger.                  |
| `tracer`/`meter`/`logger` | resolved         | Escape hatches to inject explicit instruments.                      |

### Content capture

`contentCapturingMode` mirrors the OTel GenAI `ContentCapturingMode` and takes
one of:

| Value            | Effect                                                                                                                                              |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `NO_CONTENT`     | Default. No message content is recorded.                                                                                                            |
| `SPAN_ONLY`      | Content on span attributes as JSON strings. Easy to eyeball in Jaeger, but subject to backend attribute/envelope size limits. Best for development. |
| `EVENT_ONLY`     | Content on a dedicated `gen_ai.client.inference.operation.details` log event in structured form. Preferred for production.                          |
| `SPAN_AND_EVENT` | Both of the above.                                                                                                                                  |

When `contentCapturingMode` is omitted, the env var
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is consulted (same enum
names); an explicit option overrides the env var. Content and raw IO may
contain PII, so both are opt-in.

Content covers model messages (`gen_ai.input.messages`,
`gen_ai.output.messages`, `gen_ai.system_instructions`) and, with
`emitToolSpans`, tool call arguments and results (`gen_ai.tool.call.arguments`,
`gen_ai.tool.call.result`). Inline `data:` media longer than 128 characters is
replaced with `<header>,<omitted N bytes>` to stay within attribute size limits.

> [!NOTE]
> `EVENT_ONLY` emits content on the OpenTelemetry **logs** signal (a
> `gen_ai.client.inference.operation.details` log record), not on the span.
> Trace-only backends like Jaeger cannot display it: the GenAI tab reads span
> attributes, and the "Trace Logs" tab reads span events, neither of which is
> the logs signal. Use `SPAN_ONLY` or `SPAN_AND_EVENT` to see content in
> Jaeger, or send logs to a logs-capable backend (e.g. Grafana Loki,
> Elasticsearch/OpenSearch) for `EVENT_ONLY`.

The sources of Genkit are available on
[GitHub](https://github.com/genkit-ai/genkit).
