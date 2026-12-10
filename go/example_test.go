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

package genkit_test

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	"github.com/genkit-ai/genkit-go/v2/tool"
)

// This example shows basic initialization and flow definition.
func Example() {
	ctx := context.Background()

	// Initialize Genkit (without plugins for this example)
	g := genkit.MustInit(ctx)

	// Define a simple flow
	greetFlow := genkit.DefineFlow(g, "greet",
		func(ctx context.Context, name string) (string, error) {
			return fmt.Sprintf("Hello, %s!", name), nil
		},
	)

	// Run the flow
	greeting, err := greetFlow.Run(ctx, "World")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(greeting)
	// Output: Hello, World!
}

// This example demonstrates defining a simple non-streaming flow.
func ExampleDefineFlow() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define a flow that processes input
	uppercaseFlow := genkit.DefineFlow(g, "uppercase",
		func(ctx context.Context, input string) (string, error) {
			return strings.ToUpper(input), nil
		},
	)

	// Run the flow
	result, err := uppercaseFlow.Run(ctx, "hello")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result)
	// Output: HELLO
}

// This example demonstrates defining a streaming flow that sends
// chunks to the caller as they are produced.
func ExampleDefineStreamingFlow() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define a streaming flow that counts down
	countdownFlow := genkit.DefineStreamingFlow(g, "countdown",
		func(ctx context.Context, start int, sendChunk func(context.Context, int) error) (string, error) {
			for i := start; i > 0; i-- {
				if err := sendChunk(ctx, i); err != nil {
					return "", err
				}
			}
			return "Liftoff!", nil
		},
	)

	// Stream results using the range-over-func iterator
	for val, err := range countdownFlow.Stream(ctx, 3) {
		if err != nil {
			log.Fatal(err)
		}
		if val.Done {
			fmt.Println("Final:", val.Output)
		} else {
			fmt.Println("Count:", val.Chunk)
		}
	}
	// Output:
	// Count: 3
	// Count: 2
	// Count: 1
	// Final: Liftoff!
}

// This example demonstrates using Run to create traced sub-steps
// within a flow for better observability.
func ExampleRun() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define a flow with traced sub-steps
	pipelineFlow := genkit.DefineFlow(g, "pipeline",
		func(ctx context.Context, input string) (string, error) {
			// Each Run call creates a traced step visible in the Dev UI
			upper, err := genkit.Run(ctx, "uppercase", func(ctx context.Context) (string, error) {
				return strings.ToUpper(input), nil
			})
			if err != nil {
				return "", err
			}

			result, err := genkit.Run(ctx, "addPrefix", func(ctx context.Context) (string, error) {
				return "Processed: " + upper, nil
			})
			return result, err
		},
	)

	result, err := pipelineFlow.Run(ctx, "hello")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result)
	// Output: Processed: HELLO
}

// This example demonstrates defining a tool that models can call
// during generation.
func ExampleDefineTool() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define a tool that adds two numbers
	_ = genkit.DefineTool(g, "add",
		"Adds two numbers together",
		func(ctx context.Context, input struct {
			A float64 `json:"a" jsonschema_description:"First number"`
			B float64 `json:"b" jsonschema_description:"Second number"`
		}) (float64, error) {
			return input.A + input.B, nil
		},
	)

	// The tool is now registered and can be used with genkit.WithTools()
	// when calling genkit.Generate()
	fmt.Println("Tool registered: add")
	// Output: Tool registered: add
}

// This example demonstrates defining a reusable prompt with a template.
func ExampleDefinePrompt() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	type Greeting struct {
		Name  string `json:"name"`
		Style string `json:"style"`
	}

	// Define a prompt with Handlebars template syntax. The type parameter is
	// the input type, from which the input schema comes.
	prompt := genkit.DefinePrompt[Greeting](g, "greeting",
		genkit.WithPrompt("Say hello to {{name}} in a {{style}} way."),
	)

	// Render the prompt (without executing - useful for inspection)
	rendered, err := prompt.Render(ctx, Greeting{Name: "Alice", Style: "friendly"})
	if err != nil {
		log.Fatal(err)
	}
	// The rendered prompt contains the messages that would be sent
	fmt.Println(rendered.Messages[0].Content[0].Text)
	// Output: Say hello to Alice in a friendly way.
}

// This example demonstrates registering Go types as named schemas.
func ExampleDefineSchemasFor() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define a struct type
	type Person struct {
		Name string `json:"name" jsonschema_description:"The person's name"`
		Age  int    `json:"age" jsonschema_description:"The person's age"`
	}

	// Register the schema - this makes it available for .prompt files
	// that reference it by name (e.g., "output: { schema: Person }")
	genkit.DefineSchemasFor(g, Person{})

	fmt.Println("Schema registered: Person")
	// Output: Schema registered: Person
}

// This example demonstrates creating an HTTP server that exposes
// all registered flows as endpoints.
func ExampleListFlows_httpServer() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define some flows
	genkit.DefineFlow(g, "echo", func(ctx context.Context, s string) (string, error) {
		return s, nil
	})

	genkit.DefineFlow(g, "reverse", func(ctx context.Context, s string) (string, error) {
		runes := []rune(s)
		for i, j := 0, len(runes)-1; i < j; i, j = i+1, j-1 {
			runes[i], runes[j] = runes[j], runes[i]
		}
		return string(runes), nil
	})

	// Create HTTP handlers for all flows
	mux := http.NewServeMux()
	for _, flow := range genkit.ListFlows(g) {
		mux.Handle("POST /"+flow.Name(), genkithttp.NewHandler(flow))
		fmt.Println("POST /" + flow.Name())
	}
	// Unordered output:
	// POST /echo
	// POST /reverse
}

// This example demonstrates using genkithttp.NewHandler to expose a single flow
// as an HTTP endpoint.
func Example_httpHandler() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define a flow
	greetFlow := genkit.DefineFlow(g, "greet",
		func(ctx context.Context, name string) (string, error) {
			return fmt.Sprintf("Hello, %s!", name), nil
		},
	)

	// Create an HTTP handler for the flow
	mux := http.NewServeMux()
	mux.Handle("POST /greet", genkithttp.NewHandler(greetFlow))

	// The handler accepts JSON: {"data": "World"}
	// and returns JSON: {"result": "Hello, World!"}
	fmt.Println("Handler registered at POST /greet")
	// Output: Handler registered at POST /greet
}

// This example demonstrates using type-safe data prompts with
// strongly-typed input and output.
func ExampleDefineDataPrompt() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	// Define input and output types
	type JokeRequest struct {
		Topic string `json:"topic"`
	}

	type Joke struct {
		Setup     string `json:"setup"`
		Punchline string `json:"punchline"`
	}

	// Define a type-safe prompt
	// Note: In production, you'd also set genkit.WithModel(...)
	_ = genkit.DefineDataPrompt[JokeRequest, *Joke](g, "joke",
		genkit.WithPrompt("Tell a joke about {{topic}}. Return JSON with setup and punchline."),
	)

	// The prompt can now be executed with:
	// for result, err := range jokePrompt.ExecuteStream(ctx, JokeRequest{Topic: "cats"}) {
	//     if result.Done {
	//         fmt.Println(result.Output.Setup)
	//         fmt.Println(result.Output.Punchline)
	//     }
	// }

	fmt.Println("DataPrompt registered: joke")
	// Output: DataPrompt registered: joke
}

// This example demonstrates looking up a prompt that was loaded
// from a .prompt file.
func ExampleLookupPrompt() {
	ctx := context.Background()

	// In production, you would initialize with a prompt directory:
	// g := genkit.MustInit(ctx, genkit.WithPromptDir("./prompts"))

	g := genkit.MustInit(ctx)

	// Define a prompt programmatically (simulating a loaded prompt)
	genkit.DefinePrompt[any](g, "greeting",
		genkit.WithPrompt("Hello {{name}}!"),
	)

	// Look up the prompt by name
	prompt := genkit.LookupPrompt(g, "greeting")
	if prompt == nil {
		log.Fatal("Prompt not found")
	}

	fmt.Println("Found prompt:", prompt.Name())
	// Output: Found prompt: greeting
}

// This example demonstrates creating different types of message parts.
func ExampleNewTextPart() {
	// Create a text part
	part := genkit.NewTextPart("Hello, world!")
	fmt.Println(part.Text)
	// Output: Hello, world!
}

// This example demonstrates creating a message with text content.
func ExampleNewUserTextMessage() {
	// Create a user message with text
	msg := genkit.NewUserTextMessage("What is the capital of France?")
	fmt.Println("Role:", msg.Role)
	fmt.Println("Text:", msg.Content[0].Text)
	// Output:
	// Role: user
	// Text: What is the capital of France?
}

// This example demonstrates creating system and model messages.
func ExampleNewSystemTextMessage() {
	// Create a system message
	sysMsg := genkit.NewSystemTextMessage("You are a helpful assistant.")
	fmt.Println("System role:", sysMsg.Role)

	// Create a model response message
	modelMsg := genkit.NewModelTextMessage("I'm here to help!")
	fmt.Println("Model role:", modelMsg.Role)
	// Output:
	// System role: system
	// Model role: model
}

// This example demonstrates creating a data part for structured content.
func ExampleNewDataPart() {
	// Create a data part with structured data
	part := genkit.NewDataPart(map[string]any{"name": "Alice", "age": 30})
	fmt.Println("Is data part:", part.IsData())
	fmt.Println("Data:", part.Data)
	// Output:
	// Is data part: true
	// Data: map[age:30 name:Alice]
}

// This example demonstrates accessing text from a Part.
func ExamplePart_Text() {
	// Create a part with text
	part := genkit.NewTextPart("Sample text content")

	// Access the text field directly
	fmt.Println(part.Text)
	// Output: Sample text content
}

// This example demonstrates the Document type used in RAG applications.
func ExampleDocument() {
	// Create a document with text content
	doc := &genkit.Document{
		Content: []*genkit.Part{
			genkit.NewTextPart("This is the document content."),
		},
		Metadata: map[string]any{
			"source": "knowledge-base",
			"page":   42,
		},
	}

	fmt.Println("Content:", doc.Content[0].Text)
	fmt.Println("Source:", doc.Metadata["source"])
	// Output:
	// Content: This is the document content.
	// Source: knowledge-base
}

// This example demonstrates creating an Embedding for vector search.
func ExampleEmbedding() {
	// Create an embedding (typically returned by an embedder)
	embedding := &genkit.Embedding{
		Embedding: []float32{0.1, 0.2, 0.3, 0.4, 0.5},
		Metadata: map[string]any{
			"source": "document-1",
		},
	}

	fmt.Printf("Embedding dimensions: %d\n", len(embedding.Embedding))
	fmt.Printf("First value: %.1f\n", embedding.Embedding[0])
	// Output:
	// Embedding dimensions: 5
	// First value: 0.1
}

// This example demonstrates creating a media part for images or other media.
func ExampleNewMediaPart() {
	// Create a media part with base64-encoded image data
	// In practice, you would encode actual image bytes
	imageData := "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ..."
	part := genkit.NewMediaPart("image/png", imageData)

	fmt.Println("Is media:", part.IsMedia())
	fmt.Println("Content type:", part.Media.ContentType)
	// Output:
	// Is media: true
	// Content type: image/png
}

// This example demonstrates creating a model reference with configuration.
func ExampleNewModelRef() {
	// Create a reference to a model with custom configuration
	// The config type depends on the model provider
	modelRef := genkit.NewModelRef("googleai/gemini-flash-latest", map[string]any{
		"temperature": 0.7,
	})

	fmt.Println("Model name:", modelRef.Name())
	// Output: Model name: googleai/gemini-flash-latest
}

// This example demonstrates building a multi-turn conversation.
func ExampleNewUserMessage() {
	// Build a conversation with multiple parts
	userMsg := genkit.NewUserMessage(
		genkit.NewTextPart("What's in this image?"),
		genkit.NewMediaPart("image/jpeg", "base64data..."),
	)

	fmt.Println("Role:", userMsg.Role)
	fmt.Println("Parts:", len(userMsg.Content))
	// Output:
	// Role: user
	// Parts: 2
}

// This example demonstrates defining a simple flow.
func ExampleNewFlow() {
	flow := genkit.NewFlow("uppercase",
		func(ctx context.Context, input string) (string, error) {
			return strings.ToUpper(input), nil
		},
	)

	result, err := flow.Run(context.Background(), "hello")
	if err != nil {
		fmt.Println("Error:", err)
		return
	}
	fmt.Println(result)
	// Output: HELLO
}

// This example demonstrates defining a streaming flow.
func ExampleNewStreamingFlow() {
	flow := genkit.NewStreamingFlow("countdown",
		func(ctx context.Context, start int, cb genkit.StreamCallback[int]) (string, error) {
			for i := start; i > 0; i-- {
				if cb != nil {
					if err := cb(ctx, i); err != nil {
						return "", err
					}
				}
			}
			return "Done!", nil
		},
	)

	for val, err := range flow.Stream(context.Background(), 3) {
		if err != nil {
			fmt.Println("Error:", err)
			return
		}
		if val.Done {
			fmt.Println("Result:", val.Output)
		} else {
			fmt.Println("Count:", val.Chunk)
		}
	}
	// Output:
	// Count: 3
	// Count: 2
	// Count: 1
	// Result: Done!
}

// This example initializes Genkit with a default model and closes it cleanly.
func ExampleInit() {
	ctx := context.Background()
	g, err := genkit.Init(ctx,
		genkit.WithDefaultModel("custom/echo"),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()

	genkit.DefineModel(g, "custom/echo", nil,
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage(req.Messages[len(req.Messages)-1].Text()),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	text, err := genkit.GenerateText(ctx, g, genkit.WithPrompt("Hello, Genkit!"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(text)
	// Output: Hello, Genkit!
}

// This example defines a custom model and calls it with Generate.
func ExampleDefineModel() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	echo := genkit.DefineModel(g, "custom/echo",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if len(req.Messages) == 0 {
				return nil, fmt.Errorf("no messages")
			}
			reply := "Echo: " + req.Messages[len(req.Messages)-1].Text()
			if cb != nil {
				if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(reply)}}); err != nil {
					return nil, err
				}
			}
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage(reply),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModel(echo),
		genkit.WithPrompt("ping"),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
	// Output: Echo: ping
}

// This example defines a background model, starts an operation with
// GenerateOperation, and checks it with CheckModelOperation.
func ExampleDefineBackgroundModel() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	genkit.DefineBackgroundModel(g, "custom/async", &genkit.BackgroundModelOptions{},
		func(ctx context.Context, req *genkit.ModelRequest, _ any) (*genkit.ModelOperation, error) {
			return &genkit.ModelOperation{ID: "job-1", Done: false}, nil
		},
		func(ctx context.Context, op *genkit.ModelOperation) (*genkit.ModelOperation, error) {
			return &genkit.ModelOperation{
				ID:     op.ID,
				Done:   true,
				Output: &genkit.ModelResponse{Message: genkit.NewModelTextMessage("completed")},
			}, nil
		},
	)

	op, err := genkit.GenerateOperation(ctx, g,
		genkit.WithModelName("custom/async"),
		genkit.WithPrompt("render clip"),
	)
	if err != nil {
		log.Fatal(err)
	}
	op, err = genkit.CheckModelOperation(ctx, g, op)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(op.Done, op.Output.Text())
	// Output: true completed
}

// This example generates a response from a model.
func ExampleGenerate() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	model := genkit.NewModel("mock/greeter", nil,
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("Hi there!"),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModel(model),
		genkit.WithPrompt("Say hello"),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
	// Output: Hi there!
}

// This example generates plain text directly with GenerateText.
func ExampleGenerateText() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	model := genkit.NewModel("mock/text", nil,
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("42"),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	text, err := genkit.GenerateText(ctx, g,
		genkit.WithModel(model),
		genkit.WithPrompt("What is the answer?"),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(text)
	// Output: 42
}

// This example generates structured output into a Go struct with GenerateData.
func ExampleGenerateData() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	type Book struct {
		Title  string `json:"title"`
		Author string `json:"author"`
	}

	model := genkit.NewModel("mock/json",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Output: []string{"json"}}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage(`{"title":"Dune","author":"Frank Herbert"}`),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	book, _, err := genkit.GenerateData[Book](ctx, g,
		genkit.WithModel(model),
		genkit.WithPrompt("Name a sci-fi classic."),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s by %s\n", book.Title, book.Author)
	// Output: Dune by Frank Herbert
}

// This example streams chunks from a model with GenerateStream.
func ExampleGenerateStream() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	model := genkit.NewModel("mock/stream", nil,
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			for _, word := range []string{"Hello, ", "world!"} {
				if cb != nil {
					if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(word)}}); err != nil {
						return nil, err
					}
				}
			}
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("Hello, world!"),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	for result, err := range genkit.GenerateStream(ctx, g,
		genkit.WithModel(model),
		genkit.WithPrompt("Greet the world."),
	) {
		if err != nil {
			log.Fatal(err)
		}
		if !result.Done {
			fmt.Print(result.Chunk.Text())
		}
	}
	fmt.Println()
	// Output: Hello, world!
}

// This example defines a resumable tool that pauses for confirmation and
// resumes with a typed answer via WithResume.
func ExampleDefineResumableTool() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	type TransferInput struct {
		Amount int `json:"amount"`
	}
	type Approval struct {
		Approved bool `json:"approved"`
	}

	transfer := genkit.DefineResumableTool(g, "transfer", "Transfers funds",
		func(ctx context.Context, in TransferInput, res *Approval) (string, error) {
			if res == nil {
				return "", tool.Interrupt(ctx, nil)
			}
			if !res.Approved {
				return "cancelled", nil
			}
			return fmt.Sprintf("transferred %d", in.Amount), nil
		},
	)

	// Mock model that requests the tool once, then echoes the tool result.
	model := genkit.NewModel("mock/transfer",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Tools: true, Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			last := req.Messages[len(req.Messages)-1]
			if last.Role == genkit.RoleTool {
				out := last.Content[0].ToolResponse.Output
				return &genkit.ModelResponse{
					Message:      genkit.NewModelTextMessage(fmt.Sprint(out)),
					FinishReason: genkit.FinishReasonStop,
				}, nil
			}
			return &genkit.ModelResponse{
				Message: genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{
					Name:  "transfer",
					Ref:   "call-1",
					Input: map[string]any{"amount": 200},
				})),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	resp, err := genkit.Generate(ctx, g,
		genkit.WithModel(model),
		genkit.WithPrompt("Transfer 200"),
		genkit.WithTools(transfer),
	)
	if err != nil {
		log.Fatal(err)
	}

	var resumeParts []*genkit.Part
	for _, p := range resp.Interrupts() {
		if call, ok := transfer.Interrupted(p); ok {
			resumeParts = append(resumeParts, call.Restart(Approval{Approved: true}))
		}
	}

	resp, err = genkit.Generate(ctx, g,
		genkit.WithModel(model),
		genkit.WithMessages(resp.History()...),
		genkit.WithTools(transfer),
		genkit.WithResume(resumeParts...),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
	// Output: transferred 200
}

// This example builds a dynamic Toolset resolved per generation.
func ExampleNewToolset() {
	ctx := context.Background()

	ping := genkit.NewTool("ping", "Returns pong",
		func(ctx context.Context, _ struct{}) (string, error) { return "pong", nil },
	)
	ts := genkit.NewToolset("utils", func(ctx context.Context) ([]genkit.AnyTool, error) {
		return []genkit.AnyTool{ping}, nil
	})

	tools, err := ts.Tools(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(ts.Name(), tools[0].Name())
	// Output: utils ping
}

// This example defines a custom embedder and calls it via Embed.
func ExampleDefineEmbedder() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	embedder := genkit.DefineEmbedder(g, "custom/len", nil,
		func(ctx context.Context, req *genkit.EmbedRequest, _ any) (*genkit.EmbedResponse, error) {
			out := make([]*genkit.Embedding, len(req.Input))
			for i, doc := range req.Input {
				var n int
				for _, p := range doc.Content {
					n += len(p.Text)
				}
				out[i] = &genkit.Embedding{Embedding: []float32{float32(n)}}
			}
			return &genkit.EmbedResponse{Embeddings: out}, nil
		},
	)

	resp, err := genkit.Embed(ctx, g,
		genkit.WithEmbedder(embedder),
		genkit.WithTextDocs("hello"),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Embeddings[0].Embedding)
	// Output: [5]
}

// This example defines a static resource and expands it in a prompt.
func ExampleDefineResource() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	genkit.DefineResource(g, "handbook", "docs://handbook",
		func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{
				Content: []*genkit.Part{genkit.NewTextPart("Be kind.")},
			}, nil
		},
		genkit.WithDescription("Company handbook"),
	)

	model := genkit.NewModel("mock/echo", nil,
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage(req.Messages[0].Text()),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		},
	)

	text, err := genkit.GenerateText(ctx, g,
		genkit.WithModel(model),
		genkit.WithPromptParts(
			genkit.NewTextPart("Rule: "),
			genkit.NewResourcePart("docs://handbook"),
		),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(text)
	// Output: Rule: Be kind.
}

// This example defines a URI template resource and extracts template variables.
func ExampleDefineResourceTemplate() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	res := genkit.DefineResourceTemplate(g, "user-profile", "user://profile/{id}",
		func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
			return &genkit.ResourceOutput{
				Content: []*genkit.Part{genkit.NewTextPart("User " + in.Variables["id"])},
			}, nil
		},
	)

	out, err := res.Execute(ctx, &genkit.ResourceInput{URI: "user://profile/42"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(out.Content[0].Text)
	// Output: User 42
}

// This example defines a raw JSON schema by name.
func ExampleDefineSchema() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	genkit.DefineSchema(g, "User", map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{"type": "string"},
		},
		"required": []string{"name"},
	})

	fmt.Println("Schema registered: User")
	// Output: Schema registered: User
}

// This example defines a named schema from a Go type parameter.
func ExampleDefineSchemaFor() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	type User struct {
		Name string `json:"name"`
	}

	genkit.DefineSchemaFor[User](g)
	fmt.Println("Schema registered: User")
	// Output: Schema registered: User
}

// This example registers a partial template and includes it in a prompt.
func ExampleDefinePartial() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	genkit.DefinePartial(g, "salutation", "Hello")

	p := genkit.DefinePrompt[struct {
		Name string `json:"name"`
	}](g, "greet", genkit.WithPrompt("{{>salutation}}, {{name}}!"))

	rendered, err := p.Render(ctx, struct {
		Name string `json:"name"`
	}{Name: "Alice"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(rendered.Messages[0].Text())
	// Output: Hello, Alice!
}

// This example registers a Handlebars helper and calls it from a prompt template.
func ExampleDefineHelper() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	genkit.DefineHelper(g, "shout", strings.ToUpper)

	p := genkit.DefinePrompt[struct {
		Word string `json:"word"`
	}](g, "shout", genkit.WithPrompt("{{shout word}}!"))

	rendered, err := p.Render(ctx, struct {
		Word string `json:"word"`
	}{Word: "hello"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(rendered.Messages[0].Text())
	// Output: HELLO!
}

// This example loads a prompt from raw Dotprompt source and renders it.
func ExampleLoadPromptFromSource() {
	ctx := context.Background()
	g := genkit.MustInit(ctx)

	source := `---
input:
  schema:
    name: string
---
Hello, {{name}}!`

	p, err := genkit.LoadPromptFromSource(g, source, "greeting", "demo")
	if err != nil {
		log.Fatal(err)
	}

	rendered, err := p.Render(ctx, map[string]any{"name": "World"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(p.Name(), "->", rendered.Messages[0].Text())
	// Output: demo/greeting -> Hello, World!
}
