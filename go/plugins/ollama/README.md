# Ollama Plugin

The Ollama plugin provides a unified interface to connect with locally hosted (or remote) models through the [Ollama](https://ollama.com/) API.

> **Building with a coding agent? Install the Genkit Go skill first.**
>
> ```bash
> npx skills add genkit-ai/skills --skill developing-genkit-go
> ```
>
> It teaches your agent the current Genkit Go APIs and common gotchas.
> Source, manual install and skills for other languages:
> [genkit-ai/skills](https://github.com/genkit-ai/skills).

The plugin supports a wide range of capabilities, relying on the models you have pulled:

- **Language Models**: Chat and text generation models, including support for tools, vision (multimodal), and reasoning (thinking).
- **Embedding Models**: Text embeddings.

## Setup

### Installation

```bash
go get github.com/genkit-ai/genkit-go/plugins/ollama
```

### Configuration

You can configure the Ollama plugin with your server address. By default, Ollama runs on `http://localhost:11434`.

```go
import (
 "context"

 genkit "github.com/genkit-ai/genkit-go/v2"
 "github.com/genkit-ai/genkit-go/plugins/ollama"
)

func main() {
 ctx := context.Background()

 // Initialize the Ollama plugin
 o := &ollama.Ollama{
  ServerAddress: "http://localhost:11434", // Required
  Timeout:       60,                       // Optional: Response timeout in seconds (default: 30)
 }

 g, err := genkit.Init(ctx, genkit.WithPlugins(o))
 if err != nil {
     log.Fatal(err)
 }
}
```

A hosted Ollama server, such as `https://ollama.com`, authenticates with the
`OLLAMA_API_KEY` environment variable, which the plugin sends as a bearer token.
A proxy that needs other headers takes `Headers`, which go on every request. For
credentials that change per request, such as a short-lived token, supply an
`HTTPClient` whose transport adds them (for example `oauth2.NewClient`):

```go
o := &ollama.Ollama{
 ServerAddress: "https://ollama.example.com",
 Headers:       http.Header{"X-Api-Key": {apiKey}},
}
```

## Language Models

Because Ollama models are locally hosted and the available models depend on what the user has pulled (`ollama pull <model>`), the plugin doesn't pre-initialize any default models. You must define them explicitly.

### Defining a Model

To use an Ollama model, you must define it using `DefineModel` after initializing the plugin.

```go
// Define a chat model (e.g., tinyllama)
o.DefineModel(g, ollama.ModelDefinition{
 Name: "tinyllama",
 Type: "chat", // Use "chat" for interactive models, or "" for text-completion only
}, nil)

// You can now retrieve and use it
m := ollama.Model(g, "tinyllama")
```

### Basic Usage

```go
import (
 "context"
 "fmt"
 "log"

 genkit "github.com/genkit-ai/genkit-go/v2"
 "github.com/genkit-ai/genkit-go/plugins/ollama"
)

func main() {
 // ... Init genkit with ollama plugin and define "tinyllama" ...

 m := ollama.Model(g, "tinyllama")
 resp, err := genkit.Generate(ctx, g,
  genkit.WithModel(m),
  genkit.WithPrompt("Explain how neural networks learn in simple terms."),
 )
 if err != nil {
  log.Fatal(err)
 }

 fmt.Println(resp.Text())
}
```

### Configuration Options

You can pass advanced parameters to Ollama models using `ollama.GenerateContentConfig`.

:::note
The plugin provides an `ollama.Ptr` helper function to easily initialize optional numeric fields (like `Temperature` or `Seed`).
:::

```go
import "github.com/genkit-ai/genkit-go/plugins/ollama"

resp, err := genkit.Generate(ctx, g,
 genkit.WithModel(m),
 genkit.WithPrompt("Write a poem about the sea."),
 genkit.WithConfig(&ollama.GenerateContentConfig{
  Temperature: ollama.Ptr(0.8),
  TopK:        ollama.Ptr(40),
  TopP:        ollama.Ptr(0.9),
  NumPredict:  ollama.Ptr(100), // Max output tokens
  KeepAlive:   "5m",           // Keep model loaded in memory for 5 minutes
  Seed:        ollama.Ptr(42),
 }),
)
```

### Tool Calling

Ollama supports tool calling for specific models. Models like `llama3.1` or `mistral` are excellent for this.

```go
// Define a model that supports tools
o.DefineModel(g, ollama.ModelDefinition{
 Name: "llama3.1",
 Type: "chat",
}, nil)

m := ollama.Model(g, "llama3.1")

// Define a tool
weatherTool := genkit.DefineTool(g, "getWeather", "gets the weather",
 func(ctx context.Context, input *WeatherInput) (*WeatherOutput, error) {
  return &WeatherOutput{Temp: 72}, nil
 },
)

resp, err := genkit.Generate(ctx, g,
 genkit.WithModel(m),
 genkit.WithPrompt("What is the weather in New York?"),
 genkit.WithTools(weatherTool),
)
```

:::note
The Ollama plugin supports receiving text content alongside tool calls. If a model returns both a text response and a tool request, both will be preserved in the message content.
:::

Each tool response is sent as its own tool message. A tool message carries
only text, so a response's text content follows its output there, and the
inline images that tools return go in one user message after the tool
messages when the model reads images. Other media, and images for a model
that does not, become a text note in the tool message.

### Thinking and Reasoning

The plugin supports models with reasoning capabilities (like `deepseek-r1`).

```go
resp, err := genkit.Generate(ctx, g,
 genkit.WithModel(m),
 genkit.WithPrompt("What is heavier, one kilo of steel or one kilo of feathers?"),
 genkit.WithConfig(&ollama.GenerateContentConfig{
  Think: ollama.ThinkEnabled(true), // Enable thinking mode for supported models
 }),
)

// The model's reasoning process is returned as a specific part
fmt.Println("Reasoning:", resp.Reasoning())
fmt.Println("Final Answer:", resp.Text())
```

#### Note on Streaming Reasoning

For models that output reasoning using `<think>` tags within standard text (instead of Ollama's native `thinking` API field), the tags will be automatically parsed and mapped to Genkit's `ReasoningPart` in **non-streaming** mode.

In **streaming** mode, due to the nature of token-by-token chunks, these tags will be streamed as standard `TextPart` content. Models that natively support Ollama's `thinking` field will stream `ReasoningPart` chunks correctly in both modes.

### Multimodal Input Capabilities

The plugin supports multimodal models (like `llava`) for image analysis.

```go
// Define a multimodal model
o.DefineModel(g, ollama.ModelDefinition{
 Name: "llava",
 Type: "chat",
}, nil)

m := ollama.Model(g, "llava")

// Using inline data (base64)
imagePart := genkit.NewMediaPart("image/jpeg", "data:image/jpeg;base64,...")

resp, err := genkit.Generate(ctx, g,
 genkit.WithModel(m),
 genkit.WithMessages(
  genkit.NewUserMessage(
   genkit.NewTextPart("Describe this image"),
   imagePart,
  ),
 ),
)
```

## Embedding Models

You can define and use text embedding models hosted on Ollama (e.g., `nomic-embed-text`).
`dimensions` is required and should match the model's embedding size. The embedder is
retrieved by model name.

Note: Existing callers should replace server-address lookups with model-name lookups and pass dimensions to `DefineEmbedder`

### Defining an Embedder

```go
// Define an embedder model
o.DefineEmbedder(g, "nomic-embed-text", 768, nil)

embedder := ollama.Embedder(g, "nomic-embed-text")
```

### Usage

```go
res, err := genkit.Embed(ctx, g,
 genkit.WithEmbedder(embedder),
 genkit.WithTextDocs("Machine learning models process data to make predictions."),
)
if err != nil {
 log.Fatal(err)
}

fmt.Printf("Embedding length: %d\n", len(res.Embeddings[0].Embedding))
```
