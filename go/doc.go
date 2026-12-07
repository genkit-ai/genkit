// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

/*
Package genkit provides a framework for building AI-powered applications in Go.

Genkit is an open-source framework that helps you build, deploy, and monitor
production-ready AI features. It provides a unified interface for working with
large language models (LLMs), managing prompts, defining workflows, and integrating
with various AI service providers.

For comprehensive documentation, tutorials, and examples, visit https://genkit.dev

# Getting Started

Initialize Genkit with a plugin to connect to an AI provider:

	ctx := context.Background()
	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

Generate text with a simple prompt:

	text, err := genkit.GenerateText(ctx, g,
		genkit.WithModelName("googleai/gemini-flash-latest"),
		genkit.WithPrompt("Tell me a joke"),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(text)

# Models

Models represent AI language models that generate content. Use plugins to access
models from providers like Google AI, Vertex AI, Anthropic, or Ollama. Models are
referenced by name and can include provider-specific configuration:

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModelName("googleai/gemini-flash-latest"),
		genkit.WithPrompt("Explain quantum computing in simple terms"),
	)

You can set a default model during initialization:

	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}),
		genkit.WithDefaultModel("googleai/gemini-flash-latest"),
	)
	if err != nil {
		log.Fatal(err)
	}

# Flows

Flows are reusable, observable functions that orchestrate AI operations. They
provide automatic tracing, can be exposed as HTTP endpoints, and support both
streaming and non-streaming execution.

Define a simple flow:

	jokesFlow := genkit.DefineFlow(g, "jokesFlow",
		func(ctx context.Context, topic string) (string, error) {
			return genkit.GenerateText(ctx, g,
				genkit.WithPrompt("Share a joke about %s.", topic),
			)
		},
	)

	joke, err := jokesFlow.Run(ctx, "programming")

Define a streaming flow that sends chunks as they're generated:

	streamingFlow := genkit.DefineStreamingFlow(g, "streamingJokes",
		func(ctx context.Context, topic string, sendChunk genkit.ModelStreamCallback) (string, error) {
			resp, err := genkit.Generate(ctx, g,
				genkit.WithPrompt("Share a joke about %s.", topic),
				genkit.WithStreaming(sendChunk),
			)
			if err != nil {
				return "", err
			}
			return resp.Text(), nil
		},
	)

Use [Run] within flows to create traced sub-steps for observability:

	genkit.DefineFlow(g, "pipeline",
		func(ctx context.Context, input string) (string, error) {
			result, err := genkit.Run(ctx, "processStep", func(ctx context.Context) (string, error) {
				return process(input), nil
			})
			return result, err
		},
	)

# Prompts

Prompts can be defined programmatically or loaded from .prompt files (Dotprompt format).
They encapsulate model configuration, input schemas, and template logic for reuse.

Define a prompt in code:

	jokePrompt := genkit.DefinePrompt[JokeRequest](g, "joke",
		genkit.WithModelName("googleai/gemini-flash-latest"),
		genkit.WithPrompt("Share a joke about {{topic}}."),
	)

	for result, err := range jokePrompt.ExecuteStream(ctx, JokeRequest{Topic: "cats"}) {
		if err != nil {
			return err
		}
		if result.Done {
			fmt.Println(result.Output)
		}
	}

The type parameter is the prompt's input type, from which its input schema
comes. [DefinePrompt] produces text; for structured output, use
[DefineDataPrompt]:

	type RecipeRequest struct {
		Cuisine     string `json:"cuisine"`
		Dish        string `json:"dish"`
		ServingSize int    `json:"servingSize"`
	}

	type Recipe struct {
		Title        string   `json:"title"`
		Ingredients  []string `json:"ingredients"`
		Instructions []string `json:"instructions"`
	}

	recipePrompt := genkit.DefineDataPrompt[RecipeRequest, *Recipe](g, "recipe",
		genkit.WithSystem("You are an experienced chef."),
		genkit.WithPrompt("Create a {{cuisine}} {{dish}} recipe for {{servingSize}} people."),
	)

	for result, err := range recipePrompt.ExecuteStream(ctx, RecipeRequest{
		Cuisine: "Italian", Dish: "pasta", ServingSize: 4,
	}) {
		// result.Chunk is *Recipe, result.Output is final *Recipe
	}

When a template is not the right tool, any slot can be filled by a function of
the prompt's input. The function declares its own input type, and what it
returns is used as written, so text from a user or a database never has to be
escaped:

	supportPrompt := genkit.DefinePrompt[Ticket](g, "support",
		genkit.WithSystem("You are a support agent."),
		genkit.WithPromptPartsFn(func(ctx context.Context, t Ticket) ([]*genkit.Part, error) {
			parts := []*genkit.Part{genkit.NewTextPart(t.Question)}
			if t.Screenshot != "" {
				parts = append(parts, genkit.NewMediaPart("image/png", t.Screenshot))
			}
			return parts, nil
		}),
	)

[WithSystemFn], [WithPromptFn], [WithMessagesFn], and [WithDocsFn]
fill the other slots the same way.

A prompt that sets any of [WithMessages], [WithMessagesTemplate], or
[WithMessagesFn] owns the conversation handed to Execute, placing it with
{{history}} in the template or [HistoryFromContext] in the function. A prompt
that sets none of them has that conversation used directly, between the system
message and the user prompt.

Load prompts from .prompt files by specifying a prompt directory:

	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}),
		genkit.WithPromptDir("./prompts"),
	)
	if err != nil {
		log.Fatal(err)
	}

	// Look up a loaded prompt
	jokePrompt := genkit.LookupPrompt(g, "joke")

	// Or with type parameters for structured I/O
	recipePrompt := genkit.LookupDataPrompt[RecipeRequest, *Recipe](g, "recipe")

When using .prompt files with custom output schemas, register the schema first:

	genkit.DefineSchemasFor(g, Recipe{})

# Tools

Tools extend model capabilities by allowing them to call functions during generation.
Define tools that the model can invoke to perform actions or retrieve information:

	weatherTool := genkit.DefineTool(g, "getWeather",
		"Gets the current weather for a city",
		func(ctx context.Context, city string) (string, error) {
			// Fetch weather data...
			return "Sunny, 72°F", nil
		},
	)

	resp, err := genkit.Generate(ctx, g,
		genkit.WithPrompt("What's the weather in Paris?"),
		genkit.WithTools(weatherTool),
	)

# Structured Output

Generate structured data that conforms to Go types using [GenerateData] or
[GenerateDataStream]. Use jsonschema struct tags to provide descriptions and
constraints that help the model understand the expected output:

	type Joke struct {
		Joke     string `json:"joke" jsonschema_description:"The joke text"`
		Category string `json:"category" jsonschema_description:"The joke category"`
	}

	joke, resp, err := genkit.GenerateData[Joke](ctx, g,
		genkit.WithPrompt("Tell me a programming joke"),
	)

For streaming structured output:

	stream := genkit.GenerateDataStream[Recipe](ctx, g,
		genkit.WithPrompt("Create a pasta recipe"),
	)
	for result, err := range stream {
		if err != nil {
			return Recipe{}, err
		}
		if result.Done {
			return result.Output, nil
		}
		// result.Chunk contains partial Recipe as it streams
		fmt.Printf("Got %d ingredients so far\n", len(result.Chunk.Ingredients))
	}

# Streaming

Genkit supports streaming at multiple levels. Use [GenerateStream] for streaming
model responses:

	stream := genkit.GenerateStream(ctx, g,
		genkit.WithPrompt("Write a short story"),
	)
	for result, err := range stream {
		if err != nil {
			log.Fatal(err)
		}
		if result.Done {
			fmt.Println("\n--- Complete ---")
		} else {
			fmt.Print(result.Chunk.Text())
		}
	}

Use [DefineStreamingFlow] for flows that stream custom data types:

	genkit.DefineStreamingFlow(g, "countdown",
		func(ctx context.Context, count int, sendChunk func(context.Context, int) error) (string, error) {
			for i := count; i > 0; i-- {
				if err := sendChunk(ctx, i); err != nil {
					return "", err
				}
				time.Sleep(time.Second)
			}
			return "Liftoff!", nil
		},
	)

# Development Mode and Dev UI

Set GENKIT_ENV=dev to enable development features including the Reflection API
server that powers the Genkit Developer UI:

	$ export GENKIT_ENV=dev
	$ go run main.go

Then run the Dev UI to inspect flows, test prompts, and view traces:

	$ npx genkit start -- go run main.go

Call [Genkit.Close] (or [Genkit.Shutdown] with a custom context) to drain the
reflection server and delete its runtime discovery file cleanly on exit.

The Dev UI provides:
  - Interactive flow testing with input/output inspection
  - Prompt playground for iterating on prompts
  - Trace viewer for debugging and performance analysis
  - Action browser for exploring registered actions

# HTTP Server Integration

Expose flows as HTTP endpoints for production deployment using package
[github.com/genkit-ai/genkit-go/v2/genkithttp], whose handlers mount on any
router:

	mux := http.NewServeMux()
	for _, flow := range genkit.ListFlows(g) {
		mux.Handle("POST /"+flow.Name(), genkithttp.NewHandler(flow))
	}
	if err := http.ListenAndServe("127.0.0.1:8080", mux); err != nil {
		log.Fatal(err)
	}

Handlers support streaming responses via Server-Sent Events when the client
sends Accept: text/event-stream or ?stream=true. For durable streaming that
survives reconnects, use
[github.com/genkit-ai/genkit-go/v2/genkithttp/exp.WithStreamManager]:

	mux.Handle("POST /countdown", genkithttp.NewHandler(countdown,
		genkithttpx.WithStreamManager(genkitx.NewInMemoryStreamManager(
			genkitx.WithStreamTTL(10*time.Minute),
		)),
	))

# Plugins

Genkit's functionality is extended through plugins that provide models, tools,
embedders, and other capabilities. Common plugins include:

  - googlegenai: Google AI (Gemini models)
  - vertexai: Google Cloud Vertex AI
  - ollama: Local Ollama models

Initialize plugins during [Init]:

	g, err := genkit.Init(ctx,
		genkit.WithPlugins(
			&googlegenai.GoogleAI{},
			&vertexai.VertexAI{ProjectID: "my-project"},
		),
	)
	if err != nil {
		log.Fatal(err)
	}

# Messages and Parts

Build conversation messages using message helper functions. These
are used with [WithMessages] or when building custom conversation flows:

	// Create messages for a conversation
	messages := []*genkit.Message{
		genkit.NewSystemTextMessage("You are a helpful assistant."),
		genkit.NewUserTextMessage("Hello!"),
		genkit.NewModelTextMessage("Hi there! How can I help?"),
	}

	resp, err := genkit.Generate(ctx, g,
		genkit.WithMessages(messages...),
		genkit.WithPrompt("What can you do?"),
	)

For multi-modal content, combine text and media parts:

	userMsg := genkit.NewUserMessage(
		genkit.NewTextPart("What's in this image?"),
		genkit.NewMediaPart("image/png", base64ImageData),
	)

Available message constructors:

  - [NewUserTextMessage], [NewUserMessage]: User messages
  - [NewModelTextMessage], [NewModelMessage]: Model responses
  - [NewSystemTextMessage], [NewSystemMessage]: System instructions

Available part constructors:

  - [NewTextPart]: Text content
  - [NewMediaPart]: Images, audio, video (base64-encoded)
  - [NewDataPart]: Arbitrary structured data (a string, map, slice, or any JSON-serializable value)
  - [NewToolRequestPart], [NewToolResponsePart]: Tool interactions

# Generation Options

Generation functions ([Generate], [GenerateText], [GenerateData], [GenerateStream])
accept functional options to control behavior. The most common options:

Model and Configuration:

  - [WithModel]: Specify the model (accepts [ModelRef] or plugin model refs)
  - [WithModelName]: Specify model by name string (e.g., "googleai/gemini-flash-latest")
  - [WithConfig]: Set generation parameters (temperature, max tokens, etc.)

Prompting:

  - [WithPrompt]: Set the user prompt (supports format strings)
  - [WithPromptParts]: Set multi-part user content, such as text plus media
  - [WithSystem]: Set system instructions
  - [WithSystemParts]: Set multi-part system content
  - [WithMessages]: Provide conversation history, used verbatim

Tools and Output:

  - [WithTools]: Enable tools the model can call
  - [WithOutputType]: Request structured output matching a Go type
  - [WithOutputFormat]: Specify output format (json, text, etc.)

Streaming:

  - [WithStreaming]: Enable streaming with a callback function

Example combining multiple options:

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModelName("googleai/gemini-flash-latest"),
		genkit.WithSystem("You are a helpful coding assistant."),
		genkit.WithMessages(conversationHistory...),
		genkit.WithPrompt("Explain this code: %s", code),
		genkit.WithTools(searchTool, calculatorTool),
		// Config is provider-specific (e.g., genai.GenerateContentConfig for Google AI)
	)

# Unregistered Components

For advanced use cases, New* functions to create
components without registering them in Genkit. This is useful for plugins
or when you need to pass components directly:

  - [NewTool]: Create an unregistered tool
  - [NewModel]: Create an unregistered model
  - [NewEmbedder]: Create an unregistered embedder

Use the corresponding Define* functions in this package to create and register
components for use with Genkit's action system, tracing, and Dev UI.

# Additional Resources

  - Documentation: https://genkit.dev
  - Go Getting Started: https://genkit.dev/go/docs/get-started-go
  - Samples: https://github.com/genkit-ai/genkit/tree/main/go/samples
  - GitHub: https://github.com/genkit-ai/genkit
*/
package genkit
