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
go get github.com/genkit-ai/genkit-go/plugins/googlegenai
```

### Configuration

You can use either the Google AI (Gemini API) or Vertex AI backend.

**Using Google AI (Gemini API):**

```go
import (
    "context"
    "log"

    genkit "github.com/genkit-ai/genkit-go/v2"
    "github.com/genkit-ai/genkit-go/plugins/googlegenai"
)

func main() {
    ctx := context.Background()

    g, err := genkit.Init(ctx,
        genkit.WithPlugins(&googlegenai.GoogleAI{
            APIKey: "your-api-key", // Optional: defaults to GEMINI_API_KEY or GOOGLE_API_KEY env var
        }),
    )
    if err != nil {
        log.Fatal(err)
    }
}
```

**Using Vertex AI:**

```go
import (
    "context"
    "log"

    genkit "github.com/genkit-ai/genkit-go/v2"
    "github.com/genkit-ai/genkit-go/plugins/googlegenai"
)

func main() {
    ctx := context.Background()

    g, err := genkit.Init(ctx,
        genkit.WithPlugins(&googlegenai.VertexAI{
            ProjectID:  "your-project-id", // Optional: defaults to GOOGLE_CLOUD_PROJECT
            Location:   "us-central1",     // Optional: defaults to GOOGLE_CLOUD_LOCATION. Also accepts multi-region ("us", "eu") or "global".
            APIVersion: "v1",              // Optional: defaults to v1beta1. Can be overridden per-request via config.HTTPOptions.APIVersion.
        }),
    )
    if err != nil {
        log.Fatal(err)
    }
}
```

**Using Vertex AI Express Mode (API key, no Google Cloud project):**

```go
g, err := genkit.Init(ctx,
 genkit.WithPlugins(&googlegenai.VertexAI{
  APIKey: "your-express-mode-api-key", // Optional: defaults to VERTEX_API_KEY, GOOGLE_API_KEY, or GOOGLE_GENAI_API_KEY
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

The plugin picks a mode as follows. The precedence rule (explicit
configuration first, and a project or location outranking an ambient API
key) matches the underlying genai SDK; the environment variable names follow
the JS plugin:

1. An explicit `APIKey` selects Express Mode. It is mutually exclusive with
   `ProjectID`, `Location`, and `Credentials`.
2. An explicit `ProjectID`, `Location`, or `Credentials` selects credential
   authentication, and any API key in the environment is ignored.
3. Otherwise, if the environment names neither a project
   (`GOOGLE_CLOUD_PROJECT`) nor a location (`GOOGLE_CLOUD_LOCATION`,
   `GOOGLE_CLOUD_REGION`), an API key in `VERTEX_API_KEY`, `GOOGLE_API_KEY`,
   or `GOOGLE_GENAI_API_KEY` selects Express Mode.
4. A `BaseURL` with nothing else configured selects custom-endpoint mode:
   requests go to that endpoint as-is and the endpoint owns authentication,
   which suits API gateways and proxies.

`GEMINI_API_KEY` is deliberately not consulted for Vertex AI: it names a
Gemini Developer API key, which Vertex AI does not accept. A project or
location in the environment always outranks an ambient API key, so a key
exported for the Google AI plugin cannot move an existing Vertex AI
deployment onto a different authentication path.

### Authentication

**Google AI**: Requires a Gemini API Key, which you can get from [Google AI Studio](https://aistudio.google.com/apikey). Set the `GEMINI_API_KEY` environment variable or pass it to the plugin configuration.

**Vertex AI**: Requires Google Cloud credentials. Set the `GOOGLE_APPLICATION_CREDENTIALS` environment variable to your service account key file path, or use default credentials (e.g., `gcloud auth application-default login`). Alternatively use Express Mode (above), which needs only an API key, or supply custom credentials via the `Credentials` field.

### Network and transport options

Both plugins accept optional fields for nonstandard network setups:

```go
g, err := genkit.Init(ctx,
 genkit.WithPlugins(&googlegenai.GoogleAI{
  APIVersion: "v1alpha",                           // pin the API version ("v1", "v1beta", or "v1alpha"; default v1beta)
  BaseURL: "https://my-gateway.example.com",       // route through a proxy or API gateway
  Headers: http.Header{"X-Team": {"platform"}},    // extra headers on every request
  HTTPClient: myClient,                            // custom *http.Client, used verbatim
 }),
)
if err != nil {
    log.Fatal(err)
}
```

`VertexAI` additionally accepts `Credentials` (a `*auth.Credentials` from
`cloud.google.com/go/auth`) to override Application Default Credentials. When
you supply `HTTPClient` to `VertexAI`, that client must handle authentication
itself; use `Credentials` instead if you only need a different identity. Note
that Vertex AI names its API versions differently: `VertexAI.APIVersion` takes
`"v1"` or `"v1beta1"` (default `v1beta1`).

### Interactions API

Gemini models are served through the
[Interactions API](https://ai.google.dev/gemini-api/docs/interactions) on both
Google AI and Vertex AI. The models the Interactions API does not serve (older
models such as `gemini-2.5-flash`, TTS models, Gemma models, tuned Vertex AI
endpoints, and Gemini image models on Vertex AI) are served through
generateContent. You configure every model with `genai.GenerateContentConfig`
either way.

The Interactions API cannot express some `GenerateContentConfig` fields:
`TopK`, `CandidateCount` above 1, `PresencePenalty`, `FrequencyPenalty`,
`ResponseLogprobs`, `Logprobs`, `ThinkingConfig.ThinkingBudget`,
`MediaResolution`, and a few others. A request to an Interactions model that
sets one fails with `INVALID_ARGUMENT` and names the field.

To serve every model through generateContent, set `UseGenerateContent`. Do
this when `BaseURL` points at a server that implements only generateContent:

```go
g, err := genkit.Init(ctx,
    genkit.WithPlugins(&googlegenai.GoogleAI{
        BaseURL:            "https://my-gateway.example.com",
        UseGenerateContent: true,
    }),
)
```

Requests are stateless by default: Genkit sends the whole history each turn.
Set `Store` in the config to let the server keep the conversation. The
response message then carries the interaction ID in its `interactionId`
metadata, and the next request sends only the messages after that message:

```go
resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-3.8-flash"),
    genkit.WithConfig(&genai.GenerateContentConfig{Store: genai.Ptr(true)}),
    genkit.WithMessages(history...),
)
```

### Accessing the underlying client

The plugin's `Client` method returns the `*genai.Client` it uses, so you can
reach SDK features Genkit does not wrap (Files, Caches, Batches, Tunings)
without constructing and authenticating a second client:

```go
plugin := &googlegenai.GoogleAI{}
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

- **Gemini Series**: `gemini-flash-latest`, `gemini-3.7-flash`, `gemini-3.6-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`
- **Veo Series**: `veo-3.1-generate-preview`

> **Note:** You can use any model ID supported by the underlying SDK. For a complete and up-to-date list of models and their specific capabilities, refer to the [Google Generative AI models documentation](https://ai.google.dev/gemini-api/docs/models). On Vertex AI, see the [Vertex AI model documentation](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models).

The `Models` field on either backend describes or corrects any model, most
often one released after the SDK version your build links:

```go
g, err := genkit.Init(ctx,
    genkit.WithPlugins(&googlegenai.GoogleAI{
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

    genkit "github.com/genkit-ai/genkit-go/v2"
)

func main() {
    // ... Init genkit with googlegenai plugin ...

    resp, err := genkit.Generate(ctx, g,
        genkit.WithModelName("googleai/gemini-flash-latest"),
        genkit.WithPrompt("Explain how neural networks learn in simple terms."),
    )
    if err != nil {
        log.Fatal(err)
    }

    fmt.Println(resp.Text())
}
```

`googlegenai.ModelRef` binds a typed config to a model name so `genkit.WithModel`
carries both:

```go
import "google.golang.org/genai"

resp, err := genkit.Generate(ctx, g,
    genkit.WithModel(googlegenai.ModelRef("googleai/gemini-flash-latest", &genai.GenerateContentConfig{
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
char, resp, err := genkit.GenerateData[Character](ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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
resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
    genkit.WithPrompt("Generate a profile for a fictional character"),
    genkit.WithOutputType(Character{}),
)
if err != nil {
    log.Fatal(err)
}

var char Character
if err := resp.Output(&char); err != nil {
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

resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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
resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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
resp, err := genkit.Generate(ctx, g, /* ... */)
if err != nil {
 if delay, ok := googlegenai.RetryDelay(err); ok {
  time.Sleep(delay) // or hand the delay to your retry policy
 }
 return err
}
```

Content blocked by safety filters is not an error. A blocked response comes
back with `FinishReason` set to `blocked`, an explanation in `FinishMessage`,
and no content. For models served through the Interactions API, `resp.Custom`
holds the raw `*interactions.Interaction`. For models served through
generateContent, the raw safety ratings and prompt feedback are available under
`resp.Custom["candidates"]` and `resp.Custom["promptFeedback"]`.

```go
if resp.FinishReason == genkit.FinishReasonBlocked {
 log.Printf("response blocked: %s", resp.FinishMessage)
}
```

### Safety Settings

You can configure safety settings to control content filtering:

```go
import "google.golang.org/genai"

resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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

resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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

### Google Maps Grounding

Enable Google Maps to provide location-aware responses.

```go
import (
    "google.golang.org/genai"
    "google.golang.org/genai/interactions/models/interactions"
)

resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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
// generateContent carry them in resp.Custom["candidates"] instead.
if in, ok := resp.Custom.(*interactions.Interaction); ok {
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

resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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
resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-3.1-flash-image"),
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

resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-flash-latest"),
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

- `text-embedding-004`
- `gemini-embedding-001`
- `multimodalembedding`

### Usage

```go
res, err := genkit.Embed(ctx, g,
    genkit.WithEmbedderName("googleai/gemini-embedding-001"),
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
[Generating Text and Images](#generating-text-and-images) above. An Imagen
model ID still resolves and takes `genai.GenerateImagesConfig`, for a backend
that still serves one.

## Video Models

The Google AI plugin provides access to video generation capabilities through the Veo models.

### Available Models

**Veo 3.1 Series**:

- `veo-3.1-generate-preview`
- `veo-3.1-fast-generate-preview`

### Usage

Veo operations are long-running and support multiple generation modes.

#### Backend-Specific Considerations

The output format and behavior of Veo differ depending on whether you are using the **Google AI** or **Vertex AI** backend.

##### Model Names

Ensure you use the correct provider prefix:
- **Google AI**: `googleai/veo-3.1-generate-preview`
- **Vertex AI**: `vertexai/veo-3.1-generate-preview`

##### Output Format (Video URLs vs. Raw Bytes)

Depending on the backend and configuration, the generated video will be returned as either a remote URI or as raw bytes encoded in a base64 data URI.

- **Google AI**: Typically returns a public URI for the video. To download it via HTTP, you must append your API key to the URL: `https://.../video.mp4?key=YOUR_API_KEY`.
- **Vertex AI**: Can return a Cloud Storage URI (`gs://...`) if configured, but by default often returns **raw video bytes**. The Genkit plugin automatically encodes these raw bytes as a **base64 data URI** in the message's text field.

Your application should be prepared to handle both formats. For example, to save the output directly to a file:

```go
for _, part := range op.Output.Message.Content {
    if part.IsMedia() {
        if strings.HasPrefix(part.Text, "data:video/mp4;base64,") {
            // Handle base64 encoded bytes (Common for Vertex AI default)
            data := strings.TrimPrefix(part.Text, "data:video/mp4;base64,")
            b, _ := base64.StdEncoding.DecodeString(data)
            os.WriteFile("video.mp4", b, 0644)
        } else {
            // Handle remote URI (Common for Google AI or Vertex AI with GCS)
            // You would typically use an HTTP client or Google Cloud Storage client here
            fmt.Printf("Video available at URI: %s\n", part.Text)
        }
    }
}
```

##### Safety Filtering (RAI)

Veo has strict safety policies. If a prompt triggers a safety filter, the operation will complete but return no video. In this case:

1. `FinishReason` will be `genkit.FinishReasonBlocked`.
2. The output message will contain a text part listing the specific reasons the content was filtered.
3. The original API response (including RAI counts) is available in the `Raw` field.

#### Text-to-Video

Generate a video from a text description.

```go
op, err := genkit.GenerateOperation(ctx, g,
    genkit.WithModelName("googleai/veo-3.1-generate-preview"),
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

// Poll for completion
op, err = genkit.CheckModelOperation(ctx, g, op)
```

#### Image-to-Video

Animate a static image using a text prompt.

```go
// Load image data (e.g., base64 encoded)
imagePart := genkit.NewMediaPart("image/jpeg", "data:image/jpeg;base64,...")

op, err := genkit.GenerateOperation(ctx, g,
    genkit.WithModelName("googleai/veo-3.1-generate-preview"),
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
videoPart := genkit.NewMediaPart("video/mp4", "https://generativelanguage.googleapis.com/...")

op, err := genkit.GenerateOperation(ctx, g,
    genkit.WithModelName("googleai/veo-3.1-generate-preview"),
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

resp, err := genkit.Generate(ctx, g,
    genkit.WithModelName("googleai/gemini-3.1-flash-tts-preview"),
    genkit.WithPrompt("Say that Genkit is an amazing AI framework"),
    genkit.WithConfig(&genai.GenerateContentConfig{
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
