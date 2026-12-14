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

Genkit provides a unified interface for working with large language models
(LLMs), managing prompts, defining observable workflows, registering tools and
resources, and integrating with AI service providers.

For tutorials and guides, visit https://genkit.dev.

# Getting Started

Initialize Genkit with a plugin and generate text:

	ctx := context.Background()
	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}),
		genkit.WithDefaultModelName("googleai/gemini-flash-latest"),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	text, err := g.GenerateText(ctx,
		genkit.WithPrompt("Tell me a joke"),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(text)

# Models

Models generate content and are provided by plugins such as Google AI, Vertex
AI, Anthropic, or Ollama. Reference a model by name with [WithModelName] or
with a typed ref via [WithModel]:

	resp, err := g.Generate(ctx,
		genkit.WithModelName("googleai/gemini-flash-latest"),
		genkit.WithPrompt("Explain quantum computing in simple terms"),
	)

Set a default model at initialization with [WithDefaultModel] or
[WithDefaultModelName] so callers can omit [WithModelName]. For custom models,
use [Genkit.DefineModel].

Long-running models (such as video generation) return an operation: start one
with [Genkit.GenerateOperation] (or [Genkit.Generate] with [WithBackground]),
poll it with [Genkit.CheckOperation], wait for it with [Genkit.WaitOperation],
or cancel it with [Genkit.CancelOperation]. Define custom background models with
[Genkit.DefineBackgroundModel].

# Structured Output

Generate typed Go values with [Genkit.GenerateData] or [Genkit.GenerateDataStream]. Add
json and jsonschema_description struct tags to guide the model:

	type Joke struct {
		Joke     string `json:"joke" jsonschema_description:"The joke text"`
		Category string `json:"category" jsonschema_description:"The joke category"`
	}

	joke, _, err := g.GenerateData[Joke](ctx,
		genkit.WithPrompt("Tell me a programming joke"),
	)

For streaming structured output:

	for result, err := range g.GenerateDataStream[Recipe](ctx,
		genkit.WithPrompt("Create a pasta recipe"),
	) {
		if err != nil {
			return Recipe{}, err
		}
		if result.Done {
			return result.Output, nil
		}
		fmt.Printf("Got %d ingredients so far\n", len(result.Chunk.Ingredients))
	}

# Streaming

Stream model responses with [Genkit.GenerateStream]:

	for result, err := range g.GenerateStream(ctx,
		genkit.WithPrompt("Write a short story"),
	) {
		if err != nil {
			log.Fatal(err)
		}
		if result.Done {
			fmt.Println("\n--- Complete ---")
		} else {
			fmt.Print(result.Chunk.Text())
		}
	}

# Flows

Flows are reusable, traced functions that orchestrate AI work. They can be
called from Go, tested in the Dev UI, and served over HTTP.

	jokesFlow := g.DefineFlow("jokesFlow",
		func(ctx context.Context, topic string) (string, error) {
			return g.GenerateText(ctx,
				genkit.WithPrompt("Share a joke about %s.", topic),
			)
		},
	)

	joke, err := jokesFlow.Run(ctx, "programming")

Use [Genkit.DefineStreamingFlow] to stream chunks while a flow runs, and [Run] inside
a flow to record traced sub-steps:

	streamingFlow := g.DefineStreamingFlow("streamingJokes",
		func(ctx context.Context, topic string, sendChunk genkit.ModelStreamCallback) (string, error) {
			resp, err := g.Generate(ctx,
				genkit.WithPrompt("Share a joke about %s.", topic),
				genkit.WithStreaming(sendChunk),
			)
			if err != nil {
				return "", err
			}
			return resp.Text(), nil
		},
	)

# Prompts

Prompts bundle a model, config, templates, schemas, and tools for reuse. Define
them in Go with [Genkit.DefinePrompt] (text) or [Genkit.DefineDataPrompt] (structured output),
where the type parameters drive the input and output schemas:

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

	recipePrompt := g.DefineDataPrompt[RecipeRequest, *Recipe]("recipe",
		genkit.WithSystem("You are an experienced chef."),
		genkit.WithPrompt("Create a {{cuisine}} {{dish}} recipe for {{servingSize}} people."),
	)

	recipe, _, err := recipePrompt.Execute(ctx, RecipeRequest{
		Cuisine: "Italian", Dish: "pasta", ServingSize: 4,
	})

When a template is not a good fit, fill any slot with a content function
([WithSystemFn], [WithPromptFn], [WithPromptPartsFn], [WithMessagesFn]).
Content functions receive typed input and their output is used
verbatim without escaping:

	supportPrompt := g.DefinePrompt[Ticket]("support",
		genkit.WithSystem("You are a support agent."),
		genkit.WithPromptPartsFn(func(ctx context.Context, t Ticket) ([]*genkit.Part, error) {
			parts := []*genkit.Part{genkit.NewTextPart(t.Question)}
			if t.Screenshot != "" {
				parts = append(parts, genkit.NewMediaPart("image/png", t.Screenshot))
			}
			return parts, nil
		}),
	)

A prompt that sets [WithMessages], [WithMessagesTemplate], or [WithMessagesFn]
owns the conversation passed to [Prompt.Execute], placing it with {{history}}
in the template or [HistoryFromContext] in the function. A prompt that sets
none of them splices that conversation between the system message and the user
prompt automatically.

Prompts can also be loaded from .prompt files (Dotprompt format) via
[WithPromptDir], [WithPromptFS], [Genkit.LoadPromptDir], or [Genkit.LoadPromptFromSource],
and retrieved with [Genkit.LookupPrompt] or [Genkit.LookupDataPrompt]. Register custom Go
schemas with [Genkit.RegisterSchemasFor], [Genkit.RegisterSchemaFor], or [Genkit.RegisterSchema] so .prompt files can
reference them by name; register reusable template helpers and partials with
[Genkit.RegisterHelper] and [Genkit.RegisterPartial].

# Tools

Tools let models call Go functions during generation. Define a tool with
[Genkit.DefineTool] and pass it to [Genkit.Generate] via [WithTools]:

	weatherTool := g.DefineTool("getWeather",
		"Gets the current weather for a city",
		func(ctx context.Context, city string) (string, error) {
			return "Sunny, 72°F", nil
		},
	)

	resp, err := g.Generate(ctx,
		genkit.WithPrompt("What's the weather in Paris?"),
		genkit.WithTools(weatherTool),
	)

Inside a tool function, package [genkit.dev/genkit/v2/tool]
provides runtime verbs (tool.AttachParts, tool.SendChunk, tool.Fail,
tool.Interrupt). To build a tool that pauses generation for human approval or
external input and resumes with typed data, use [Genkit.DefineResumableTool] and
[WithResume]. For dynamic groups of tools resolved per generation (such as MCP
server tools), use [Toolset] and [NewToolset].

# Resources

Resources provide URI-addressed content that messages can reference with
[NewResourcePart]. Define static resources with [Genkit.DefineResource] and RFC 6570
URI templates with [Genkit.DefineResourceTemplate], or pass per-call resources and
lazy [ResourceSet] providers with [WithResources].

# Embedders

Embedders convert documents into vector embeddings. Generate embeddings with
[Genkit.Embed] using a plugin embedder (via [WithEmbedder] or [WithEmbedderName]), or
register a custom embedder with [Genkit.DefineEmbedder].

# Middleware

Middleware wraps the generate loop, model calls, and tool executions via
[Hooks] and [WithUse] (or globally with [WithDefaultUse]). Use built-in
middleware from [genkit.dev/genkit/v2/middleware] (retry, fallback, tool
approval, skills), pass [Hooks] directly for stateless inline hooks, use
[MiddlewareFunc] for per-call state, or register reusable middleware with
[Genkit.RegisterMiddlewares] and [NewMiddlewareDesc].

# Messages and Parts

Build multi-turn or multi-modal conversations with message and part
constructors:

	messages := []*genkit.Message{
		genkit.NewSystemTextMessage("You are a helpful assistant."),
		genkit.NewUserTextMessage("Hello!"),
		genkit.NewModelTextMessage("Hi there! How can I help?"),
	}

	userMsg := genkit.NewUserMessage(
		genkit.NewTextPart("What's in this image?"),
		genkit.NewMediaPart("image/png", base64ImageData),
	)

Message constructors: [NewUserTextMessage], [NewUserMessage],
[NewModelTextMessage], [NewModelMessage], [NewSystemTextMessage],
[NewSystemMessage], [NewMessage], [NewTextMessage].

Part constructors: [NewTextPart], [NewMediaPart], [NewDataPart],
[NewResourcePart], [NewToolRequestPart], [NewToolResponsePart],
[NewReasoningPart], [NewCustomPart].

# Generation Options

Generation methods ([Genkit.Generate], [Genkit.GenerateText], [Genkit.GenerateData],
[Genkit.GenerateStream], [Genkit.GenerateDataStream], [Genkit.GenerateOperation]) accept functional
options:

  - Model & config: [WithModel], [WithModelName], [WithConfig]
  - Prompting: [WithPrompt], [WithPromptParts], [WithSystem], [WithSystemParts],
    [WithMessages], and their ...Fn variants
  - Tools & resources: [WithTools], [WithToolChoice], [WithMaxTurns],
    [WithMaxToolConcurrency], [WithReturnToolRequests], [WithFailOnToolError],
    [WithResources], [WithResume]
  - Output: [WithOutputType], [WithOutputSchema], [WithOutputSchemaName],
    [WithOutputFormat], [WithOutputEnums], [WithOutputInstructions]
  - Streaming & middleware: [WithStreaming], [WithUse], [WithStepName]

Options merge left to right:

  - Collection options accumulate in call order: [WithMessages], [WithTools]
    (deduplicated), [WithResources], and [WithUse] append.
  - Single-value options take the last value set: [WithConfig],
    [WithModel], [WithSystem], [WithPrompt], [WithMaxTurns],
    [WithMaxToolConcurrency], and the output-schema options
    overwrite earlier values. Options sharing a slot (for example [WithSystem],
    [WithSystemParts], [WithSystemFn], and [WithSystemPartsFn]) overwrite one
    another. Nil or empty string values (such as WithToolChoice("") or
    WithConfig(nil)) are no-ops.

The one refused combination is [WithMessagesTemplate] alongside [WithMessages]
or [WithMessagesFn] in [Genkit.DefinePrompt], which panics because the template owns
the whole conversation. Invalid option arguments (such as a type [WithInputType]
cannot convert to a schema) also panic at the call site.

# Errors

Failures are classified with sentinels in
[genkit.dev/genkit/v2/status] and generation sentinels in this
package, so callers branch with [errors.Is]:

	if errors.Is(err, genkit.ErrMaxTurnsExceeded) { ... } // specific
	if errors.Is(err, status.ErrAborted) { ... }          // broad

Return user-facing errors from a flow or tool with status.PublicErrorf only
when the message is safe to expose to clients; use status.Errorf for internal
errors:

	if err := validate(input); err != nil {
		return nil, status.PublicErrorf(status.ErrInvalidArgument, "invalid input")
	}
	return nil, status.Errorf(status.ErrInternal, "database failed: %w", err)

# Action Context

The action context carries named request values (such as caller identity) to
flows, tools, and Dotprompt templates ({{@name}}), via
[genkit.dev/genkit/v2/action]:

	ctx = action.WithContextValue(ctx, "auth", user)
	user, ok := action.ContextValueAs[User](ctx, "auth")

# HTTP Server Integration

Serve flows over HTTP using [genkit.dev/genkit/v2/genkithttp],
which returns standard [net/http.Handler] values:

	mux := http.NewServeMux()
	for _, flow := range g.ListFlows() {
		mux.Handle("POST /"+flow.Name(), genkithttp.NewHandler(flow))
	}
	log.Fatal(http.ListenAndServe("127.0.0.1:8080", mux))

Handlers stream via Server-Sent Events when the client sends
Accept: text/event-stream or ?stream=true. For durable streaming across
reconnects, use
[genkit.dev/genkit/v2/genkithttp/exp.WithStreamManager].

# Development Mode and Dev UI

Set GENKIT_ENV=dev to start the Reflection API server for the Genkit
Developer UI, which provides interactive flow testing, a prompt playground,
trace viewing, and action inspection:

	$ npx genkit start -- go run main.go

Call [Genkit.Close] (or [Genkit.Shutdown] with a custom context) to stop the
reflection server, remove its runtime discovery file, and shut down plugins
cleanly on exit.

# Plugins

Plugins connect Genkit to providers and external systems. Official plugin
modules include googlegenai (Google AI and Vertex AI), anthropic, ollama,
compat_oai (OpenAI-compatible APIs), and mcp:

	g, err := genkit.Init(ctx,
		genkit.WithPlugins(
			&googlegenai.GoogleAI{},
			&googlegenai.VertexAI{ProjectID: "my-project"},
		),
	)

# Writing a Plugin

Implement [Plugin] and return the plugin's actions from Init (types in
[genkit.dev/genkit/v2/action]):

	type MyPlugin struct {
		APIKey string
	}

	func (p *MyPlugin) Name() string { return "myplugin" }

	func (p *MyPlugin) Init(ctx context.Context) ([]action.Any, error) {
		if p.APIKey == "" {
			return nil, errors.New("myplugin: APIKey is required")
		}
		return []action.Any{
			genkit.NewModel(...),
			genkit.NewTool(...),
		}, nil
	}

Use the New* constructors to build unregistered components for a plugin to
return or a caller to pass directly ([NewModel], [NewBackgroundModel],
[NewEmbedder], [NewTool], [NewResumableTool], [NewResource], and
[action.New], [action.NewStreaming], [action.NewBackground] for custom
actions). Applications use the Define* methods on [Genkit] instead to create and
register components on a [Genkit] instance.

[ModelOptions] and [EmbedderOptions] are copied by constructors, so model
tables may share a [ModelSupports] value; [ModelOptions.Overlay] lets callers
override selected fields while keeping plugin defaults for zero-value fields.

A plugin that resolves actions on demand also implements [DynamicPlugin]:

	func (p *MyPlugin) ListActions(ctx context.Context) ([]action.Desc, error) {
		return []action.Desc{
			newModel("myplugin/model-a").Desc(),
		}, nil
	}

	func (p *MyPlugin) ResolveAction(atype action.Type, id string) action.Any {
		if atype != action.TypeModel {
			return nil
		}
		return newModel("myplugin/" + id)
	}

# Companion Packages

  - [genkit.dev/genkit/v2/action]: Low-level action primitives, descriptors, background operations, and key/context helpers (plus [genkit.dev/genkit/v2/action/exp] for experimental bidi actions)
  - [genkit.dev/genkit/v2/tool]: In-tool runtime verbs, error predicates, and tool hints
  - [genkit.dev/genkit/v2/status]: Canonical status codes and error classification
  - [genkit.dev/genkit/v2/middleware]: Reusable generation middleware
  - [genkit.dev/genkit/v2/genkithttp]: Standard net/http handlers for actions
  - [genkit.dev/genkit/v2/tracing]: Pluggable trace instrumentation (OpenTelemetry by default)
  - [genkit.dev/genkit/v2/logger]: Context-scoped structured logging correlated with traces
  - [genkit.dev/genkit/v2/schema]: JSON Schema inference and reference helpers
  - [genkit.dev/genkit/v2/exp]: Experimental APIs (agents, durable streaming; opt in with [WithExperimental])

# Additional Resources

  - Documentation: https://genkit.dev
  - Go Getting Started: https://genkit.dev/go/docs/get-started-go
  - Samples: https://github.com/genkit-ai/genkit/tree/main/go/samples
  - GitHub: https://github.com/genkit-ai/genkit
*/
package genkit
