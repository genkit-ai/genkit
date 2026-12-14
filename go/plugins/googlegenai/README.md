# Google Generative AI Plugin

The Google AI plugin provides a unified interface to connect with Google's generative AI models through the **Gemini Developer API** or **Vertex AI** using API key authentication or Google Cloud credentials.

> **Building with a coding agent? Install the Genkit Go skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-go
> ```
>
> It teaches your agent the current Genkit Go APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

The plugin supports a wide range of capabilities:

- **Language Models**: Gemini models for text generation, reasoning, and multimodal tasks
- **Embedding Models**: Text and multimodal embeddings
- **Image Models**: Imagen for generation and Gemini for image analysis
- **Video Models**: Veo for video generation and Gemini for video understanding
- **Speech Models**: Polyglot text-to-speech generation

## Setup

### Installation

```bash
go get genkit.dev/genkit/plugins/googlegenai
```

### Configuration

One plugin, `GoogleGenAI`, connects to either the Gemini Developer API (default) or Vertex AI (`genai.BackendEnterprise`, `genai.BackendVertexAI`, or `GOOGLE_GENAI_USE_ENTERPRISE=true` / `GOOGLE_GENAI_USE_VERTEXAI=true`). Client configuration delegates directly to `google.golang.org/genai.NewClient` via `ClientConfig *genai.ClientConfig`. All actions are registered under the `googlegenai/<id>` prefix on both backends, so model and embedder names do not change when you switch backends.

**Using the Gemini Developer API (default):**

```go
import (
    "context"
    "log"

    "genkit.dev/genkit/v2"
    "genkit.dev/genkit/plugins/googlegenai"
)

func main() {
    ctx := context.Background()

    // Reads GOOGLE_API_KEY or GEMINI_API_KEY from the environment
    g, err := genkit.Init(ctx,
        genkit.WithPlugins(&googlegenai.GoogleGenAI{}),
    )
    if err != nil {
        log.Fatal(err)
    }
}
```

**Using Vertex AI (`genai.BackendEnterprise`):**

```go
import (
    "context"
    "log"

    "genkit.dev/genkit/v2"
    "genkit.dev/genkit/plugins/googlegenai"
    "google.golang.org/genai"
)

func main() {
    ctx := context.Background()

    g, err := genkit.Init(ctx,
        genkit.WithPlugins(&googlegenai.GoogleGenAI{
            ClientConfig: &genai.ClientConfig{
                Backend:  genai.BackendEnterprise,
                Project:  "your-project-id", // Optional: defaults to GOOGLE_CLOUD_PROJECT
                Location: "global",          // Optional: defaults to GOOGLE_CLOUD_LOCATION, GOOGLE_CLOUD_REGION, then "global"
            },
        }),
    )
    if err != nil {
        log.Fatal(err)
    }
}
```

You can also select Vertex AI without changing code by setting `GOOGLE_GENAI_USE_ENTERPRISE=true` (or `GOOGLE_GENAI_USE_VERTEXAI=true`) in the environment.

**Using Vertex AI Express Mode (API key, no Google Cloud project):**

```go
g, err := genkit.Init(ctx,
    genkit.WithPlugins(&googlegenai.GoogleGenAI{
        ClientConfig: &genai.ClientConfig{
            Backend: genai.BackendEnterprise,
            APIKey:  "your-express-mode-api-key", // Optional: defaults to GOOGLE_API_KEY
        },
    }),
)
if err != nil {
    log.Fatal(err)
}
```

Express Mode authenticates with an API key alone: no project, location, or
Application Default Credentials are involved, which makes it the fastest way
to try Vertex AI. Get a key from the
[Express Mode overview](https://cloud.google.com/vertex-ai/generative-ai/docs/start/express-mode/overview).

Authentication and environment precedence follow `genai.NewClient`, with two
extra startup guards:

- Setting `ClientConfig.Credentials` alongside `ClientConfig.HTTPClient` (or on
  the Gemini Developer API) fails `Init` with `INVALID_ARGUMENT`.
- Selecting Vertex AI when only `GEMINI_API_KEY` is set (and no project or
  `GOOGLE_API_KEY`) fails `Init` with `FAILED_PRECONDITION`, because Vertex AI
  does not accept Gemini Developer API keys.

### Authentication

**Gemini Developer API**: Requires a Gemini API Key, which you can get from [Google AI Studio](https://aistudio.google.com/apikey). Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the environment, or set `ClientConfig.APIKey`.

**Vertex AI (`genai.BackendEnterprise`)**: Requires Google Cloud credentials. Set `GOOGLE_APPLICATION_CREDENTIALS` to your service account key file path, use Application Default Credentials (e.g., `gcloud auth application-default login`), pass `ClientConfig.Credentials`, or use Express Mode with an API key.

### Network and transport options

Pass any `genai.ClientConfig` and `genai.HTTPOptions` fields directly through `ClientConfig` (including `BaseURL`, `APIVersion`, `Headers`, `Timeout`, `RetryOptions`, `HTTPClient`, and `Credentials`):

```go
g, err := genkit.Init(ctx,
    genkit.WithPlugins(&googlegenai.GoogleGenAI{
        ClientConfig: &genai.ClientConfig{
            HTTPClient: myClient,
            HTTPOptions: genai.HTTPOptions{
                APIVersion: "v1beta",
                BaseURL:    "https://my-gateway.example.com",
                Headers:    http.Header{"X-Team": {"platform"}},
                Timeout:    &timeout,
            },
        },
    }),
)
if err != nil {
    log.Fatal(err)
}
```

When you supply `ClientConfig.HTTPClient` on Vertex AI (outside Express Mode), that client must handle authentication itself; use `ClientConfig.Credentials` instead if you only need a different identity.

### Interactions API

Gemini models are served through the
[Interactions API](https://ai.google.dev/gemini-api/docs/interactions) on both
backends. The models the Interactions API does not serve (older models such as
`gemini-2.5-flash`, TTS models, Gemma models, tuned Vertex AI endpoints, and
Gemini image models on Vertex AI) are served through generateContent. You
configure every model with `genai.GenerateContentConfig` either way.

The Interactions API cannot express some `GenerateContentConfig` fields:
`TopK`, `CandidateCount` above 1, `PresencePenalty`, `FrequencyPenalty`,
`ResponseLogprobs`, `Logprobs`, `ThinkingConfig.ThinkingBudget`,
`MediaResolution`, and a few others. A request to an Interactions model that
sets one fails with `INVALID_ARGUMENT` and names the field.

To serve every model through generateContent, set `UseGenerateContent`. Do
this when `ClientConfig.HTTPOptions.BaseURL` points at a server that implements
only generateContent:

```go
g, err := genkit.Init(ctx,
    genkit.WithPlugins(&googlegenai.GoogleGenAI{
        ClientConfig: &genai.ClientConfig{
            HTTPOptions: genai.HTTPOptions{
                BaseURL: "https://my-gateway.example.com",
            },
        },
        UseGenerateContent: true,
    }),
)
```

Requests are stateless by default: Genkit sends the whole history each turn.
Set `Store` in the config to let the server keep the conversation. The
response message then carries the interaction ID in its `interactionId`
metadata, and the next request sends only the messages after that message:

```go
resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-3.8-flash"),
    genkit.WithConfig(&genai.GenerateContentConfig{Store: genai.Ptr(true)}),
    genkit.WithMessages(history...),
)
```

### Accessing the underlying client

The plugin's `Client` method returns the `*genai.Client` it uses, so you can
reach SDK features Genkit does not wrap (Files, Caches, Batches, Tunings)
without constructing and authenticating a second client:

```go
plugin := &googlegenai.GoogleGenAI{}
g, err := genkit.Init(ctx, genkit.WithPlugins(plugin))
if err != nil {
    log.Fatal(err)
}

client, err := plugin.Client()
if err != nil {
    log.Fatal(err)
}
file, err := client.Files.UploadFromPath(ctx, "photo.jpg", &genai.UploadFileConfig{
    MIMEType: "image/jpeg",
})
```

See `go/samples/basic-media` for a complete example.

## Language Models

You can create models that call the Google Generative AI API. The models support tool calls and some have multi-modal capabilities.

### Available Models

Genkit automatically discovers available models supported by the [Go GenAI SDK](https://github.com/google/go-genai). This ensures that recently released models are available immediately as they are added to the SDK, while deprecated models are automatically ignored and hidden from the list of actions.

Commonly used models include:

- **Gemini Series**: `gemini-flash-latest`, `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.8-flash`, `gemini-omni-1.2-flash`
- **Veo Series** (Vertex AI only): `veo-3.1-generate-001`

> **Note:** You can use any model ID supported by the underlying SDK. For a complete and up-to-date list of models and their specific capabilities, refer to the [Google Generative AI models documentation](https://ai.google.dev/gemini-api/docs/models). On Vertex AI, see the [Vertex AI model documentation](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models).

The `Models` field describes or corrects any model, most often one released
after the SDK version your build links:

```go
g, err := genkit.Init(ctx,
    genkit.WithPlugins(&googlegenai.GoogleGenAI{
        Models: map[string]genkit.ModelOptions{
            "gemini-4.0-flash": {Label: "Gemini 4.0 Flash"},
        },
    }),
)
if err != nil {
    log.Fatal(err)
}
```

### Basic Usage

```go
import (
    "context"
    "fmt"
    "log"

    "genkit.dev/genkit/v2"
)

func main() {
    // ... Init genkit with googlegenai plugin ...

    resp, err := g.Generate(ctx,
        genkit.WithModelName("googlegenai/gemini-flash-latest"),
        genkit.WithPrompt("Explain how neural networks learn in simple terms."),
    )
    if err != nil {
        log.Fatal(err)
    }

    fmt.Println(resp.Text())
}
```

`googlegenai.ModelRef` binds a typed config to a model ID (bare or
`"googlegenai/"`-prefixed) so `genkit.WithModel` carries both:

```go
import "google.golang.org/genai"

resp, err := g.Generate(ctx,
    genkit.WithModel(googlegenai.ModelRef("gemini-flash-latest", &genai.GenerateContentConfig{
        Temperature: genai.Ptr[float32](0.2),
    })),
    genkit.WithPrompt("Explain how neural networks learn in simple terms."),
)
```

### Structured Output

Gemini models support structured output generation, which guarantees that the model output will conform to a specified schema. Genkit Go provides type-safe generics to make this easy.

**Using `GenerateData` (Recommended):**

```go
type Character struct {
    Name string `json:"name"`
    Bio  string `json:"bio"`
    Age  int    `json:"age"`
}

// Automatically infers schema from the struct and unmarshals the result
char, resp, err := g.GenerateData[Character](ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithPrompt("Generate a profile for a fictional character"),
)
if err != nil {
    log.Fatal(err)
}

fmt.Printf("Name: %s, Age: %d\n", char.Name, char.Age)
```

**Using `Generate` (Standard):**

You can also use the standard `Generate` function and unmarshal manually:

```go
resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithPrompt("Generate a profile for a fictional character"),
    genkit.WithOutputType(Character{}),
)
if err != nil {
    log.Fatal(err)
}

char, err := resp.OutputAs[Character]()
if err != nil {
    log.Fatal(err)
}
```

#### Schema Limitations

The Gemini API relies on a specific subset of the OpenAPI 3.0 standard. When defining schemas (Go structs), keep the following limitations in mind:

- **Validation**: Keywords like `pattern`, `minLength`, `maxLength` are **not supported** by the API's constrained decoding.
- **Unions**: Complex unions are often problematic.
- **Recursion**: Recursive schemas are generally not supported.

### Thinking and Reasoning

Gemini 2.5 and newer models use an internal thinking process that improves reasoning for complex tasks.

**Thinking Level:**

```go
import "google.golang.org/genai"

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithPrompt("what is heavier, one kilo of steel or one kilo of feathers"),
    genkit.WithConfig(&genai.GenerateContentConfig{
        ThinkingConfig: &genai.ThinkingConfig{
            ThinkingLevel:   genai.ThinkingLevelLow, // How much the model thinks
            IncludeThoughts: true,                   // Include thought summaries
        },
    }),
)
```

`ThinkingBudget` (a token count) works only on models served through
generateContent, such as `gemini-2.5-flash`; see [Interactions API](#interactions-api).

### Context Caching

Gemini 2.5 and newer models cache repeated prompt prefixes on their own. It is
on by default on both the Gemini API and Vertex AI, there is no storage charge,
and a hit bills the repeated tokens at a fraction of the normal input price.
You do not call anything to get it.

What it asks of you is only that the repeated part stays at the front of the
prompt and stays identical between calls, and that the prompt is large enough
to qualify (roughly a thousand tokens and up, depending on the model). Genkit
sends messages in the order you build them, so putting the stable content in
the first message is enough.

Read the hit off the response:

```go
resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithMessages(genkit.NewUserTextMessage(largeStableContext)),
    genkit.WithPrompt("Task 1..."),
)
// Tokens billed at the cached rate.
fmt.Println(resp.Usage.CachedContentTokens)
```

See [Gemini API context caching][gemini-caching] and
[Vertex AI context caching][vertex-caching] for the current thresholds.

[gemini-caching]: https://ai.google.dev/gemini-api/docs/caching
[vertex-caching]: https://cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview

### Handling Errors and Blocked Content

API errors carry the status the service reported, so status-aware code
(retries, fallbacks) can classify them with `status`. Rate-limit errors
include the delay the service asked you to wait:

```go
resp, err := g.Generate(ctx, /* ... */)
if err != nil {
 if delay, ok := googlegenai.RetryDelay(err); ok {
  time.Sleep(delay) // or hand the delay to your retry policy
 }
 return err
}
```

Content blocked by safety filters is not an error. A blocked response comes
back with `FinishReason` set to `blocked`, an explanation in `FinishMessage`,
and no content. For models served through the Interactions API, `resp.Raw`
holds the raw `*interactions.Interaction`. For models served through
generateContent, safety ratings are promoted onto
`resp.Message.Metadata["safetyRatings"]` (`[]*genai.SafetyRating`), and the raw
candidates and prompt feedback remain available under `resp.Raw["candidates"]`
and `resp.Raw["promptFeedback"]`.

```go
if resp.FinishReason == genkit.FinishReasonBlocked {
 log.Printf("response blocked: %s", resp.FinishMessage)
}
```

### Safety Settings

You can configure safety settings to control content filtering:

```go
import "google.golang.org/genai"

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithPrompt("Your prompt here"),
    genkit.WithConfig(&genai.GenerateContentConfig{
        SafetySettings: []*genai.SafetySetting{
            {
                Category:  genai.HarmCategoryHateSpeech,
                Threshold: genai.HarmBlockThresholdBlockLowAndAbove,
            },
            {
                Category:  genai.HarmCategoryDangerousContent,
                Threshold: genai.HarmBlockThresholdBlockMediumAndAbove,
            },
        },
    }),
)
```

### Google Search Grounding

Enable Google Search to provide answers with current information and verifiable sources.

```go
import "google.golang.org/genai"

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithPrompt("What are the top tech news stories this week?"),
    genkit.WithConfig(&genai.GenerateContentConfig{
        Tools: []*genai.Tool{
            {
                GoogleSearch: &genai.GoogleSearch{},
            },
        },
    }),
)
```

Grounding sources, URL context results, citations, and safety ratings are
available on the response without unpacking `resp.Raw`, in different places
depending on the API:

- **Interactions API models:** citations (Google Search, Google Maps, URL
  context, file search) are attached to text parts in
  `part.Metadata["annotations"]` (`[]interactions.Annotation`).
- **generateContent models:** candidate metadata is promoted onto
  `resp.Message.Metadata` when non-empty:
  - `"grounding"`: `*genai.GroundingMetadata` (search queries, chunks, supports,
    Search entry point, Maps widget token)
  - `"urlContext"`: `*genai.URLContextMetadata` (retrieved URLs)
  - `"citations"`: `[]*genai.Citation` (recitation citations)
  - `"safetyRatings"`: `[]*genai.SafetyRating`

Note on offsets (observed live on both backends): `GroundingSupports[].Segment`
offsets are UTF-8 byte indices into all non-thought text parts joined, while
`citations` offsets are UTF-16 code-unit indices into all text parts joined
(thought summaries included).

### Google Maps Grounding

Enable Google Maps to provide location-aware responses.

```go
import (
    "google.golang.org/genai"
    "google.golang.org/genai/interactions/models/interactions"
)

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithPrompt("Find coffee shops near Times Square"),
    genkit.WithConfig(&genai.GenerateContentConfig{
        Tools: []*genai.Tool{
            {
                GoogleMaps: &genai.GoogleMaps{
                    EnableWidget: genai.Ptr(true),
                },
            },
        },
        ToolConfig: &genai.ToolConfig{
            RetrievalConfig: &genai.RetrievalConfig{
                LatLng: &genai.LatLng{
                    Latitude:  genai.Ptr(37.7749),
                    Longitude: genai.Ptr(-122.4194),
                },
            },
        },
    }),
)

// Access the Maps results (e.g., for the map widget). Models served through
// generateContent promote them onto resp.Message.Metadata["grounding"]
// (*genai.GroundingMetadata).
if in, ok := resp.Raw.(*interactions.Interaction); ok {
    for _, step := range in.Steps {
        if step.GoogleMapsResultStep == nil {
            continue
        }
        for _, r := range step.GoogleMapsResultStep.Result {
            if r.WidgetContextToken != nil {
                fmt.Printf("Map Widget Token: %s\n", *r.WidgetContextToken)
            }
        }
    }
}
```

### Code Execution

Enable the model to write and execute Python code for calculations and logic.

```go
import "google.golang.org/genai"

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithPrompt("Calculate the 20th Fibonacci number"),
    genkit.WithConfig(&genai.GenerateContentConfig{
        Tools: []*genai.Tool{
            {
                CodeExecution: &genai.ToolCodeExecution{},
            },
        },
    }),
)
```

### Generating Text and Images

Gemini image models (`gemini-*-image`, like `gemini-3.1-flash-image`) output
images natively alongside text. They default `ResponseModalities` to
`["TEXT", "IMAGE"]`; set it in the config to ask for something else.

```go
resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-3.1-flash-image"),
    genkit.WithPrompt("Create a picture of a futuristic city and describe it"),
)

for _, part := range resp.Message.Content {
    if part.IsMedia() {
        fmt.Printf("Generated image: %s\n", part.ContentType)
        // Access data via part.Text (data URI) or helper functions
    }
}
```

### Multimodal Input Capabilities

Genkit supports multimodal input (text, image, video, audio) via `genkit.Part`.

**Video/Image/Audio/PDF Input:**

```go
// Using a URL
videoPart := genkit.NewMediaPart("video/mp4", "https://example.com/video.mp4")

// Using inline data (base64)
imagePart := genkit.NewMediaPart("image/jpeg", "data:image/jpeg;base64,...")

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-flash-latest"),
    genkit.WithMessages(
        genkit.NewUserMessage(
            genkit.NewTextPart("Describe this content"),
            videoPart,
        ),
    ),
)
```

## Embedding Models

### Available Models

- `gemini-embedding-001` (both backends)
- `gemini-embedding-2` (both backends)
- `text-embedding-005` (Vertex AI only)
- `multimodalembedding` (Vertex AI only)

### Usage

```go
res, err := g.Embed(ctx,
    genkit.WithEmbedderName("googlegenai/gemini-embedding-001"),
    genkit.WithTextDocs("Machine learning models process data to make predictions."),
)
if err != nil {
    log.Fatal(err)
}

fmt.Printf("Embedding: %v\n", res.Embeddings[0].Embedding)
```

Requests with more inputs than the service accepts per call (100 on the
Gemini API, 250 on Vertex AI's prediction service including
`gemini-embedding-001`, 1 for the Vertex AI models served by the
one-content embedContent API) are split into sequential batches
automatically; the response carries one embedding per input, in input order.

## Image Models

Imagen is shut down on the Gemini API (August 17, 2026) and retired on Vertex
AI (June 30, 2026), so the plugin curates no Imagen model. Use a Gemini image
model such as `gemini-3.1-flash-image` instead; see
[Generating Text and Images](#generating-text-and-images) above. On Vertex AI
(Vertex AI), an Imagen model ID still resolves and takes
`genai.GenerateImagesConfig`.

## Video Models

Video generation through Veo models requires Vertex AI (`genai.BackendEnterprise`,
`genai.BackendVertexAI`, or `GOOGLE_GENAI_USE_ENTERPRISE=true`). Calling a Veo
model on the Gemini Developer API fails with `NOT_FOUND` before any request is
sent.

### Available Models

**Veo 3.1 Series** (Vertex AI only):

- `googlegenai/veo-3.1-generate-001`
- `googlegenai/veo-3.1-fast-generate-001`
- `googlegenai/veo-3.1-lite-generate-001`

### Usage

Veo operations are long-running and support multiple generation modes.

#### Output Format (Video URLs vs. Raw Bytes)

The generated video comes back either as a Cloud Storage URI (`gs://...`),
when `OutputGCSURI` is set in the config, or by default as **raw video bytes**.
The plugin encodes raw bytes as a **base64 data URI** in the media part.

Your application should be prepared to handle both formats. For example, to save the output directly to a file:

```go
for _, part := range op.Output.Message.Content {
    if part.IsMedia() {
        if strings.HasPrefix(part.Text, "data:video/mp4;base64,") {
            // Handle base64 encoded bytes (the default)
            data := strings.TrimPrefix(part.Text, "data:video/mp4;base64,")
            b, _ := base64.StdEncoding.DecodeString(data)
            os.WriteFile("video.mp4", b, 0644)
        } else {
            // Handle a Cloud Storage URI (set by OutputGCSURI)
            // You would typically use a Google Cloud Storage client here
            fmt.Printf("Video available at URI: %s\n", part.Text)
        }
    }
}
```

#### Safety Filtering (RAI)

Veo has strict safety policies. If a prompt triggers a safety filter, the operation will complete but return no video. In this case:

1. `FinishReason` will be `genkit.FinishReasonBlocked`.
2. The output message will contain a text part listing the specific reasons the content was filtered.
3. The original API response (including RAI counts) is available in the `Raw` field.

#### Text-to-Video

Generate a video from a text description.

```go
resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/veo-3.1-generate-001"),
    genkit.WithBackground(),
    genkit.WithMessages(genkit.NewUserTextMessage("A majestic dragon soaring over a mystical forest at dawn.")),
    genkit.WithConfig(&genai.GenerateVideosConfig{
        AspectRatio:     "16:9",
        DurationSeconds: genai.Ptr(int32(8)),
        Resolution:      "720p",
    }),
)
if err != nil {
    log.Fatal(err)
}

// Wait for completion (or poll manually with g.CheckOperation)
op, err := g.WaitOperation(ctx, resp.Operation, genkit.WithWaitTimeout(10*time.Minute))
```

#### Image-to-Video

Animate a static image using a text prompt.

```go
// Load image data (e.g., base64 encoded)
imagePart := genkit.NewMediaPart("image/jpeg", "data:image/jpeg;base64,...")

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/veo-3.1-generate-001"),
    genkit.WithBackground(),
    genkit.WithMessages(genkit.NewUserMessage(
        genkit.NewTextPart("The cat wakes up and starts accelerating the go-kart."),
        imagePart,
    )),
    genkit.WithConfig(&genai.GenerateVideosConfig{
        AspectRatio: "16:9",
    }),
)
```

#### Video-to-Video (Video Editing)

Edit or transform an existing video.

> **Note:** Video-to-video generation requires a **Veo video URL** (a URL generated by a previous Veo model operation). Arbitrary external video URLs or files are not currently supported for this mode.

```go
// Provide the URI of a Veo-generated video to edit
videoPart := genkit.NewMediaPart("video/mp4", "gs://my-bucket/previous-output.mp4")

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/veo-3.1-generate-001"),
    genkit.WithBackground(),
    genkit.WithMessages(genkit.NewUserMessage(
        genkit.NewTextPart("Change the video style to be a cartoon from 1950."),
        videoPart,
    )),
    genkit.WithConfig(&genai.GenerateVideosConfig{
        AspectRatio: "16:9",
    }),
)
```

## Speech Models

Use Gemini TTS models to generate speech. Dedicated TTS models include
`gemini-3.1-flash-tts-preview`.

Gemini TTS responses are returned as media parts. The media data may be raw PCM
audio, commonly `audio/L16;codec=pcm;rate=24000`, rather than a WAV or MP3 file.
Genkit preserves the provider MIME type and bytes as returned. If you need a
browser- or player-friendly file, decode the media data URI and wrap `audio/L16`
PCM bytes in a WAV container before playback. This is the same pattern used by
the JavaScript Gemini TTS samples, which convert the returned PCM bytes with a
`toWav` helper.

### Usage

```go
import "google.golang.org/genai"

resp, err := g.Generate(ctx,
    genkit.WithModelName("googlegenai/gemini-3.1-flash-tts-preview"),
    genkit.WithPrompt("Say that Genkit is an amazing AI framework"),
    genkit.WithConfig(&genai.GenerateContentConfig{
        // On the Gemini Developer API, SpeechConfig requires v1beta (the SDK defaults to v1).
        HTTPOptions: &genai.HTTPOptions{APIVersion: "v1beta"},
        SpeechConfig: &genai.SpeechConfig{
            VoiceConfig: &genai.VoiceConfig{
                PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{
                    VoiceName: "Algenib",
                },
            },
        },
    }),
)

// Audio-only TTS responses usually have no text output.
audio := resp.Media()
```

For conversational Gemini models that can produce multiple modalities, set
`ResponseModalities: []string{"AUDIO"}`. For dedicated `*-tts` models, configure
the voice with `SpeechConfig`; the model already produces audio.

The returned `audio` value may look like:

```text
data:audio/L16;codec=pcm;rate=24000;base64,...
```

To write a playable file, strip the `data:` prefix, decode the base64 payload,
and wrap the raw PCM bytes in a WAV container using the sample rate from the
media type, 24000 Hz above.
