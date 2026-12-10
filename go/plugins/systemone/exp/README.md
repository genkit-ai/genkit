# System One decision models for Genkit Go

Adds decision models to Genkit Go: models that speak System One, the protocol
TypeSafe AI introduced with jev and that Liquid AI's d1, Cloudflare's Clef,
Google's Gemini Decision 1, and the gateways serving them also speak. A decision model does not generate text.
It evaluates a state against typed questions and returns one typed answer per
question, with calibrated probabilities, in a few hundred milliseconds. That
makes it a fit for the decisions inside an application: routing,
classification, scoring, guardrails, and verification.

> Status: in preview. The package lives under `go/plugins/systemone/exp` and its
> APIs may change in any minor version release. Import it as `systemonex`.

One plugin type, `SystemOne`, serves any server that speaks the protocol.
Constructors set it up for the known ones, and any other server takes a few
fields; see [Servers](#servers).

## Design principle: the output type is the question set

A decision model is served as a model that speaks only constrained JSON, which
is the subset of the generate API it fits exactly. The questions are the fields of the output
type, declared with `Choice`, `Score`, and `Noul`. Each field's description is
the question's instructions, and each field's JSON is the wire answer, so a
decision is one typed generate call and the answer lands in typed fields.

The question types belong to the protocol, not to a server, so one decision
type serves every model that speaks it, and a fallback from one to another
needs no second type.

```go
import systemonex "github.com/genkit-ai/genkit-go/plugins/systemone/exp"

// The options of a choice belong to their type, with their criteria.
type Dept string

func (Dept) Criteria() map[Dept]string {
	return map[Dept]string{
		"billing":   "Payments, invoicing, refunds",
		"technical": "Bugs, outages, integrations",
		"other":     "None of the above",
	}
}

// The levels of a score belong to their rubric, lowest first.
type Anger int

func (Anger) Levels() []string { return []string{"Calm", "Concerned but civil", "Very angry"} }

// The decision: one question per field.
type Triage struct {
	Department  systemonex.Choice[Dept] `json:"department"  jsonschema_description:"Which team should handle this?"`
	IsUrgent    systemonex.Noul         `json:"is_urgent"   jsonschema_description:"Does the ticket explicitly communicate time pressure?"`
	Frustration systemonex.Score[Anger] `json:"frustration" jsonschema_description:"How frustrated is the customer?"`
}

g, err := genkit.Init(ctx, genkit.WithPlugins(systemonex.TypeSafe())) // TYPESAFE_API_KEY
if err != nil {
    log.Fatal(err)
}

out, resp, err := genkit.GenerateData[Triage](ctx, g,
	genkit.WithModelName("typesafe/jev-1.13.0"),
	genkit.WithPrompt(ticket))
if err != nil {
	return err
}
if out.Department.Confidence < 0.6 { // the caller owns thresholds
	return escalate(ticket)
}
switch out.Department.Choice { // typed
case "billing":
	// ...
}
```

That is the whole call: the model, the state, and the type. The questions ride
on the output schema, which the model reads back, so no output format needs
naming.

Everything else is the generate API as it already is: prompt files and the Dev
UI prompts page, model middleware such as fallback across servers, the trace
with the question set on the request and the distributions on the response, and
the token counters.

## Question types

| Field type       | Question                  | Answer fields                                   |
| ---------------- | ------------------------- | ----------------------------------------------- |
| `Choice[T]`      | pick one of `T.Criteria()` | `Choice`, `Probabilities` per option, `Confidence` |
| `Score[L]`       | rate on `L.Levels()`       | `Score` (expected level, fractional), `Probabilities`, `Confidence`, `Legend` |
| `Noul`           | is this true?              | `Probability`; near 0.5 means "could not tell"; `Confidence` where the server sends one, as the Gemini API does |
| `NoulOf[C]`      | is this true, where `C.Criteria()` says what yes and no mean | as `Noul`, which is `NoulOf` with no criteria |

A `Choice` also answers `Ranked()`, the options from most to least likely,
and `Margin()`, the probability gap between the top two, which is how
decisive the choice is. A `Score` answers `Level()`, the nearest whole level,
and `Label()`, that level's text from the rubric type, with or without a
legend on the answer.

The criteria of every question belong to a type, so a pair of yes and no
criteria is a type too, and it is reused wherever the question is asked:

```go
type Urgent struct{}

func (Urgent) Criteria() (yes, no string) {
	return "Names a deadline, or says now or today", "No time pressure is expressed"
}

IsUrgent systemonex.NoulOf[Urgent] `json:"is_urgent" jsonschema_description:"Does the ticket explicitly communicate time pressure?"`
```

Criteria and levels are strings, and the schema and the answers show those
strings. The wire format also takes a structured description, most often an
object with labeled parts. A type adds one with `Guidance()`, the optional
companion of its interface: `GuidedOption` keyed by option, `GuidedRubric`
by level index, and `GuidedYesNo` by side.

```go
func (Dept) Guidance() map[Dept]any {
	return map[Dept]any{
		"billing": map[string]any{
			"not_for":  "Where an order is, or when it arrives",
			"examples": []string{"I was charged twice for one order."},
		},
	}
}
```

An object with no `what` gets the string as its `what`, so guidance adds to
the description. Any other value goes out as it is. A score's legend keeps
the rubric's strings, and the guidance the API echoes back is on
`systemonex.ResponseInfo(resp).Answers`.

The built-in `enum` output format also works, with no decision type: the enum
values are the options of one choice question, the system message is the
question, and `resp.Text()` is the option.

```go
resp, err := genkit.Generate(ctx, g,
	genkit.WithModelName("typesafe/jev-1.13.0"),
	genkit.WithSystem("Which team should handle this ticket?"),
	genkit.WithOutputEnums(Billing, Technical, Sales),
	genkit.WithPrompt(ticket))
team := Dept(resp.Text())
```

What the enum format does not give is criteria per option or a probability per
option; a `Choice` field in a decision type gives both.

## Questions built at run time

A question whose options come from data, such as the tools on hand, a
tenant's categories, or the nodes of a taxonomy, has no type to declare it
with. `systemonex.Schema` builds the output schema from values instead, and the
answers come back as a map of `systemonex.Answer`:

```go
options := make([]systemonex.ChoiceOption, 0, len(tools))
for _, tool := range tools {
	options = append(options, systemonex.ChoiceOption{Name: tool.Name, Criteria: tool.Description})
}
answers, _, err := genkit.GenerateData[map[string]systemonex.Answer](ctx, g,
	genkit.WithModelName("typesafe/jev-1.13.0"),
	genkit.WithOutputSchema(systemonex.Schema(map[string]systemonex.Question{
		"tool": systemonex.ChoiceQuestion{Instructions: "Which tool serves the request?", Options: options},
		"personal": systemonex.NoulQuestion{
			Instructions: "Does the request involve the user's own data?",
			Yes:          "Names the user's files, mail, or calendar",
			No:           "Asks about the world at large",
		},
	})),
	genkit.WithPrompt(request))
if err != nil {
	return err
}
if a := answers["tool"]; a.Confidence >= 0.8 {
	return run(a.Choice)
}
```

`ChoiceQuestion`, `ScoreQuestion`, and `NoulQuestion` take what the question
types take from their type parameters: options with criteria and guidance,
levels with guidance by index, and yes and no criteria. A choice's options go
out in the order given, except to the Gemini API, whose SDK sends them in key
order. Instructions can be a string or any JSON value, such
as an object that describes the field of the state a question is about; a
system message goes beside structured instructions as the first element of an
array.

## State

The state is built from the user and model messages, with no instruction text
mixed in. A system message is never state: it goes in front of every
question's instructions, and for the enum format it is the question. That is
the place for shared context, such as what the state is and what its fields
mean. A description on the output schema itself, such as one a prompt file's
schema carries, follows the system message in every question's instructions.
To judge a transcript that has its own system prompt, leave that prompt out of
the messages.

- One message is sent as its value: the string of a text part, or the JSON of a
  data part. `genkit.WithPromptParts(genkit.NewDataPart(v))` sends any value as an
  object state, which the vendors recommend so that a question can name a field.
- Several messages are sent as an array of `{role, content}` records, roles
  included, so a question can refer to what the user said and what the model
  said.
- With documents attached, the state is `{messages, context}`, each document as
  its content, read as a message's is, or as `{content, metadata}` when it has
  metadata.

A prompt template renders text, so a template that renders JSON needs
`stateJSON: true` in its config to produce an object state.

Tools are rejected: the model never calls anything.

### Media

Media parts become the request's media, by kind: images go in `images`, audio
in `audio`, and video in `videos`, each in the order its parts appear, messages
first and documents after. The servers place them before the state, and the
text of the same messages stays the state; a message of media alone is a turn
with empty text. A request may carry media and no text, except to Ollama. Media
goes out as a base64 data URL, or as raw base64 to Ollama; a part given as a URL
is refused rather than fetched, so download it first, for example with the
`middleware.DownloadRequestMedia` middleware. Any other media type is refused. The
Gemini API is the exception on all three counts: it also reads PDFs, it takes
an HTTPS URL that it fetches itself, and it gets media as content blocks; see
[Gemini API](#gemini-api).

```go
damage, _, err := genkit.GenerateData[Damage](ctx, g,
	genkit.WithModelName("liquid/d1"),
	genkit.WithMessages(genkit.NewUserMessage(
		genkit.NewTextPart("Customer's note: arrived like this."),
		genkit.NewMediaPart("image/jpeg", photoDataURL))))
```

Media is an extension to the protocol, and a server that does not know a field
can drop it and answer as if nothing had been sent. A plugin therefore refuses
media before the request is sent, kind by kind, unless its `Images`, `Audio`, or
`Video` is `systemonex.MediaSupported`. `Ollama()` and `WorkersAI(accountID)`
set `Images`, `GoogleAI()` sets all three, and a server of your own that takes
images sets `Images`, such as Liquid's in [Any other server](#any-other-server). Then a model is sent that
kind, and the server refuses it for a model that cannot read it, so a new model
needs no setup. A model's `ModelSpec` overrides the plugin's setting, kind by
kind, either way: Clef-omni on Workers AI also reads audio and video. Its zero
value keeps the plugin's, so an entry that only sets a `Label` changes nothing
else. How much media a request takes, and how large, is the server's to say.

## Prompt files

The decision type is a registered schema, so a prompt file can name it:

```go
genkit.DefineSchemasFor(g, TicketInput{}, Triage{})
```

```yaml
---
model: typesafe/jev-1.13.0
input:
  schema: TicketInput
output:
  schema: Triage
---
{{ticket}}
```

## Servers

Models are named by the server they are reached through: the plugin's
`Provider`, then the ID the server uses, so a model a server adds later works
on the day it ships.

| Constructor    | Models                                  | Key                  | Notes                                         |
| -------------- | --------------------------------------- | -------------------- | --------------------------------------------- |
| `TypeSafe()`   | `typesafe/jev-1.13.0`                   | `TYPESAFE_API_KEY`   | `TYPESAFE_BASE_URL` is read too; lists models; text only |
| `OpenRouter()` | `openrouter-decisions/liquid/d1`, `openrouter-decisions/typesafe/jev-1.13`, `openrouter-decisions/~typesafe/jev-latest` | `OPENROUTER_API_KEY` | alpha Decisions API; lists OpenRouter's decision models; cost in `resp.Usage.Custom["cost"]`; text only |
| `Ollama()`     | `ollama-decisions/clef`                 | none                 | `http://localhost:11434` unless `BaseURL` is set; images as raw base64; a request needs text |
| `GoogleAI()`   | `googleai-decisions/gemini-decision-1`  | `GEMINI_API_KEY`, then `GOOGLE_API_KEY` | Gemini API's Decisions API; images, audio, video, and PDFs, inline or by HTTPS URL; `MediaResolution`; input tokens by modality in `resp.Usage.Custom` |
| `WorkersAI(accountID)` | `cloudflare-decisions/@cf/cloudflare/clef`, `cloudflare-decisions/@cf/cloudflare/clef-flash`, `cloudflare-decisions/@cf/cloudflare/clef-omni`, `cloudflare-decisions/typesafe/jev` | `CLOUDFLARE_API_TOKEN` | `CLOUDFLARE_ACCOUNT_ID` when `accountID` is empty; Clef models read images, Clef-omni audio and video too; a long state is truncated; no versions to pin |

A gateway serves several vendors' models under one key, so one plugin reaches
all of them. OpenRouter's is named `openrouter-decisions` because the plugin for
its chat models already has `openrouter`, and an app often uses both; Ollama's
is `ollama-decisions`, and the Gemini API's `googleai-decisions`, for the same
reason.

A constructor returns a `*SystemOne` set up for its server, and its fields can
still be changed before `genkit.Init`, such as to pass a key from a secret
manager rather than the environment.

### TypeSafe

TypeSafe's own API serves jev, by version and as `jev-latest`, which follows
each release. Pin a version in production.

```go
ts := systemonex.TypeSafe()
ts.APIKey = key // when not in TYPESAFE_API_KEY
g, err := genkit.Init(ctx, genkit.WithPlugins(ts))
if err != nil {
    log.Fatal(err)
}

out, resp, err := genkit.GenerateData[Triage](ctx, g,
	genkit.WithModelName("typesafe/jev-1.13.0"),
	genkit.WithPrompt(ticket))
```

### OpenRouter

Models go by OpenRouter's IDs, and each response reports what the request cost.
An alias that follows the latest release starts with a tilde, as
`~typesafe/jev-latest` does; `typesafe/jev-latest` is not an ID.

```go
g, err := genkit.Init(ctx, genkit.WithPlugins(systemonex.OpenRouter())) // OPENROUTER_API_KEY
if err != nil {
    log.Fatal(err)
}

out, resp, err := genkit.GenerateData[Triage](ctx, g,
	genkit.WithModelName("openrouter-decisions/liquid/d1"),
	genkit.WithPrompt(ticket))
if err != nil {
	return err
}
cost := resp.Usage.Custom["cost"] // in OpenRouter credits
```

The API is in alpha, and its models are text only here. It takes images inside
the state, and can route them to a provider that drops them and answers anyway,
so the plugin refuses media before the request is sent.

### Ollama

A local Ollama serves the decision models it has pulled, such as Clef, with no
key, and they read images. The Dev UI lists Clef, and `Models` adds the other
models pulled.

```go
ollama := systemonex.Ollama()
ollama.BaseURL = "http://gpu-box:11434" // when not on localhost
g, err := genkit.Init(ctx, genkit.WithPlugins(ollama))
if err != nil {
    log.Fatal(err)
}

damage, _, err := genkit.GenerateData[Damage](ctx, g,
	genkit.WithModelName("ollama-decisions/clef"),
	genkit.WithMessages(genkit.NewUserMessage(
		genkit.NewTextPart("Customer's note: arrived like this."), // Ollama needs text beside images
		genkit.NewMediaPart("image/jpeg", photoDataURL))))
```

### Gemini API

The Gemini API's Decisions API serves Gemini Decision 1, with the key the
`googlegenai` plugin reads. Its models read images, audio, video, and PDFs.
The plugin reaches it through the genai SDK's Decisions client, on `v1beta`,
the only version that serves it.

```go
g := genkit.Init(ctx, genkit.WithPlugins(systemonex.GoogleAI())) // GEMINI_API_KEY

out, resp, err := genkit.GenerateData[Triage](ctx, g,
	ai.WithModelName("googleai-decisions/gemini-decision-1"),
	ai.WithPrompt(ticket))
```

The API speaks its own wire, which the plugin translates, so the decision
types are the same as for every other server:

- The input is the media as content blocks, then the state as text. A state
  that is not a string goes as its JSON, as it does to the other servers.
- Media goes inline, or as an HTTPS URL that the API fetches, such as a Files
  API URI or a signed URL. A part given by URL needs its content type, and
  `gs://` URLs are refused.
- `Config.MediaResolution` sets how closely images and video are read: `low`,
  `medium`, `high`, or `ultra_high`, which is for images only and leaves video
  at the API's default. Any other server refuses it.
- Criteria and instructions are text only on this API, so guidance and
  structured instructions go to the model as their JSON text. A choice's
  options go in key order, since the SDK holds them in a map.
- Every answer has a confidence, a noul's too, which `Noul.Confidence` holds.
  The API sends more than the answer types declare, such as log likelihoods
  and, for a score, its variance; `systemonex.ResponseInfo(resp).Answers` has
  them.
- An input the API refuses as unsafe is a response with
  `ai.FinishReasonBlocked` and the API's message in `FinishMessage`, not an
  error.
- The usage has the input tokens per modality, as `inputTextTokens`,
  `inputImageTokens`, and the like in `resp.Usage.Custom`. Output tokens are
  always 0.
- The response names no model version, so `ResponseInfo(resp).Model` is the
  model the request named.

```go
invoice, _, err := genkit.GenerateData[Invoice](ctx, g,
	ai.WithModelName("googleai-decisions/gemini-decision-1"),
	ai.WithConfig(&systemonex.Config{MediaResolution: "low"}),
	ai.WithMessages(ai.NewUserMessage(
		ai.NewTextPart("An invoice from a supplier."),
		ai.NewMediaPart("application/pdf", pdfDataURL),
		ai.NewMediaPart("image/png", "https://example.com/stamp.png"))))
```

A request takes up to 1,000 questions and 262,144 tokens of input and
questions together, and a choice or a score up to 255 options or levels. The
API is in `v1beta`, and Vertex AI does not serve it yet. The SDK builds the
whole request and retries it on its own policy, so `Config.Extra` is refused,
and `Path`, `ModelsPath`, `Route`, and `Unwrap` do not apply. `BaseURL` can
point at a proxy that forwards the Gemini API; when it is empty,
`GOOGLE_GEMINI_BASE_URL` does, as it does for the `googlegenai` plugin.
`HTTPClient` and `Headers` reach the SDK's transport. With no `HTTPClient`, the
SDK's default client applies, with no timeout beyond the context's.

### Cloudflare Workers AI

Workers AI serves Cloudflare's Clef and Clef-flash, which read images,
Clef-omni, which reads images, audio, and video, and partners' models such as
jev, which reads text only. A model is named by its Workers AI ID, `@cf/`
included. The account ID is the argument, or `CLOUDFLARE_ACCOUNT_ID` when it is
empty.

```go
g, err := genkit.Init(ctx, genkit.WithPlugins(systemonex.WorkersAI(""))) // CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID
if err != nil {
    log.Fatal(err)
}

out, _, err := genkit.GenerateData[Triage](ctx, g,
	genkit.WithModelName("cloudflare-decisions/@cf/cloudflare/clef-flash"),
	genkit.WithPrompt(ticket))

// Clef-omni hears and sees: audio and video go beside the text.
check, _, err := genkit.GenerateData[FanCheck](ctx, g,
	genkit.WithModelName("cloudflare-decisions/@cf/cloudflare/clef-omni"),
	genkit.WithMessages(genkit.NewUserMessage(
		genkit.NewTextPart("Clip from the server room."),
		genkit.NewMediaPart("audio/wav", fanAudioDataURL),
		genkit.NewMediaPart("video/mp4", fanVideoDataURL))))
```

Clef-omni takes up to 4 images, 4 audio clips of up to 5 minutes, and 2 videos
of up to a minute, sampled at 2 frames a second; a video's soundtrack is heard
only when every video in the request has one. Clef-flash takes 24k tokens of
state, media, and questions together, and Clef and Clef-omni 64k.

The base URL has an `{account}` segment, which the account ID fills. A proxy's
`BaseURL` with no such segment needs no account ID:

```go
cf := systemonex.WorkersAI("")
cf.BaseURL = "https://ai-proxy.example.com/cloudflare" // takes /ai/run/<model>
```

Workers AI names one model per release, with no versions, so a threshold tuned
against a model can move when Cloudflare updates it.

### Several servers

Each server is its own plugin, so one app can use several, and the fallback
middleware moves a request to another server when one is down. Each model's
answers are calibrated on their own, so check which model answered before
applying a threshold tuned for one.

```go
cf, or := systemonex.WorkersAI(""), systemonex.OpenRouter()
g, err := genkit.Init(ctx, genkit.WithPlugins(cf, or))
if err != nil {
    log.Fatal(err)
}

out, resp, err := genkit.GenerateData[Triage](ctx, g,
	genkit.WithModelName("cloudflare-decisions/typesafe/jev"),
	genkit.WithUse(&middleware.Fallback{Models: []genkit.ModelRef{
		or.ModelRef("typesafe/jev-1.13", nil),
	}}),
	genkit.WithPrompt(ticket))
if err != nil {
	return err
}
threshold := thresholds[systemonex.ResponseInfo(resp).Model]
```

A fallback takes each model's own config, so give every reference the
`StateJSON` it needs, or send the state as a data part.

### Any other server

Any other server that speaks the protocol takes a few fields. `Provider` names
the plugin and prefixes its models, and must differ from every other plugin's
name; `BaseURL` is the root that `Path` (default `/v1/systemone`, or `/` for
`BaseURL` itself) and `ModelsPath` hang under; `APIKey` is optional for a server
that takes none.

```go
// Liquid AI's d1, from Liquid's own API.
liquid := &systemonex.SystemOne{
	Provider:   "liquid",
	BaseURL:    "https://api.liquid.ai/decisions",
	ModelsPath: "/v1/models",
	APIKey:     os.Getenv("LIQUID_API_KEY"),
	Images:     systemonex.MediaSupported, // d1 reads images
}

g, err := genkit.Init(ctx, genkit.WithPlugins(liquid)) // liquid/d1
if err != nil {
    log.Fatal(err)
}
```

A proxy that forwards the native protocol, such as LiteLLM, is reached the same
way. A server whose wire is not the native one takes two hooks over the native
body, so it needs no Genkit release:

```go
wrapped := &systemonex.SystemOne{
	Provider: "wrapped",
	BaseURL:  "https://decisions.example.com",
	Path:     "/run",
	// The request: the native body under input, the model in the path.
	Route: func(model string, body map[string]any) (string, any, error) {
		delete(body, "model")
		return "/" + model, map[string]any{"input": body}, nil
	},
	// The response: the native body out of the server's envelope.
	Unwrap: func(body []byte) ([]byte, error) {
		var envelope struct{ Result json.RawMessage }
		err := json.Unmarshal(body, &envelope)
		return envelope.Result, err
	},
}
```

### Every server

`Models` describes the models known ahead, keyed by the server's ID or by the
full model name; they are listed in the Dev UI with whatever the server's
listing adds, which is kept for five minutes. The fields are read once, when
Genkit initializes the plugin. `HTTPClient` and `Headers` are the escape hatches
to the transport, and `Config.Extra` merges fields into the request body that
the plugin does not model, such as a gateway's `session_id` or `trace`; it
cannot replace a field the request builds itself, and the Gemini API, reached
through its SDK, takes none.

Requests that fail to connect, time out, are rate limited, or hit a server
error are retried twice, with `Retry-After` honored. The Gemini API's SDK
retries on its own policy instead.

Pin a version in production where the server offers one. Confidence thresholds
tuned against one release do not carry over to the next, nor from one model to
another, and `systemonex.ResponseInfo(resp).Model` is the version that
answered, on every call. A gateway's cost is `resp.Usage.Custom["cost"]`. Where
a reference with a config is needed, such as a fallback list, the plugin's
`ModelRef("jev-1.13.0", &cfg)` builds one.

## Limits

- No per-item questions. Score a list of passages with one call per passage.
- No nested decision types: a question is a top-level field.
- The instructions of a field in a decision type are a string, since a
  field's description is a tag. Structured instructions need a runtime
  question.
- Each server sets its own limits on questions and tokens; jev takes up to 64k
  tokens of state and questions together, and up to 32k of state and its
  longest question.
- A server can cut a long state to fit its limit and answer from what is left,
  with no error. Check a long document against the model's limit, or split it.
- No streaming; the answer arrives whole.

## Tests

`go test ./plugins/systemone/...` runs against
a fake endpoint. With `OPENROUTER_API_KEY` set, `TestOpenRouterLive` runs the
decision, guidance, enum, history, runtime-question, document, listing, and
model-version paths against jev and d1 through OpenRouter. With
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` set, `TestWorkersAILive` runs
a decision on Clef-flash, images on Clef, Clef-flash, and Clef-omni, and audio
and video on Clef-omni. With `GEMINI_API_KEY` or `GOOGLE_API_KEY` set,
`TestGoogleAILive` runs the decision, guidance, enum, history, and
runtime-question paths, and images, audio, video, a PDF, and an image by URL,
against Gemini Decision 1.
