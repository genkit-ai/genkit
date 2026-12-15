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

package genkit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"genkit.dev/genkit/v2/internal/tracingtest"
	"genkit.dev/genkit/v2/status"
	"github.com/goccy/go-yaml"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
)

type StructuredResponse struct {
	Subject  string
	Location string
}

var r = &Genkit{reg: newRegistry()}

func init() {
	// Set up default formats
	configureFormats(r)
	// Register the generate action that Generate() function expects
	defineGenerateAction(r)
}

// echoModel attributes
var (
	modelName = "echo"
	metadata  = ModelOptions{
		Label: modelName,
		Supports: &ModelSupports{
			Multiturn:   true,
			Tools:       true,
			SystemRole:  true,
			Media:       false,
			Constrained: ConstrainedSupportNone,
		},
		Versions: []string{"echo-001", "echo-002"},
		Stage:    ModelStageDeprecated,
	}

	echoModel = defineModel(r, "test/"+modelName, &metadata, func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
		if msc != nil {
			msc(ctx, &ModelResponseChunk{
				Content: []*Part{NewTextPart("stream!")},
			})
		}
		textResponse := ""
		for _, m := range gr.Messages {
			if m.Role == RoleUser {
				textResponse = m.Text()
			}
		}
		return &ModelResponse{
			Request: gr,
			Message: NewModelTextMessage(textResponse),
		}, nil
	})
)

// with tools
var gablorkenTool = defineTool(r, "gablorken", "use when need to calculate a gablorken",
	func(ctx context.Context, input struct {
		Value float64
		Over  float64
	},
	) (float64, error) {
		return math.Pow(input.Value, input.Over), nil
	},
)

func TestValidMessage(t *testing.T) {
	t.Parallel()

	t.Run("Valid message with text format", func(t *testing.T) {
		message := &Message{
			Content: []*Part{
				NewTextPart("Hello, World!"),
			},
		}
		outputSchema := &ModelOutputConfig{
			Format: OutputFormatText,
		}
		_, err := validTestMessage(message, outputSchema)
		if err != nil {
			t.Fatal(err)
		}
	})

	t.Run("Valid message with JSON format and matching schema", func(t *testing.T) {
		json := `{
			"name": "John",
			"age": 30,
			"address": {
				"street": "123 Main St",
				"city": "New York",
				"country": "USA"
			}
		}`
		message := &Message{
			Content: []*Part{
				NewTextPart(JSONMarkdown(json)),
			},
		}
		outputSchema := &ModelOutputConfig{
			Format: OutputFormatJSON,
			Schema: map[string]any{
				"type":     "object",
				"required": []string{"name", "age", "address"},
				"properties": map[string]any{
					"name": map[string]any{"type": "string"},
					"age":  map[string]any{"type": "integer"},
					"address": map[string]any{
						"type":     "object",
						"required": []string{"street", "city", "country"},
						"properties": map[string]any{
							"street":  map[string]any{"type": "string"},
							"city":    map[string]any{"type": "string"},
							"country": map[string]any{"type": "string"},
						},
					},
					"phone": map[string]any{"type": "string"},
				},
			},
		}
		out, err := validTestMessage(message, outputSchema)
		if err != nil {
			t.Fatal(err)
		}
		if name := out.(map[string]any)["name"]; name != "John" {
			t.Errorf("output name = %v, want %q", name, "John")
		}
	})

	t.Run("Invalid message with JSON format and non-matching schema", func(t *testing.T) {
		message := &Message{
			Content: []*Part{
				NewTextPart(JSONMarkdown(`{"name": "John", "age": "30"}`)),
			},
		}
		outputSchema := &ModelOutputConfig{
			Format: OutputFormatJSON,
			Schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"name": map[string]any{"type": "string"},
					"age":  map[string]any{"type": "integer"},
				},
			},
		}
		_, err := validTestMessage(message, outputSchema)
		errorContains(t, err, "data did not match expected schema")
	})

	t.Run("Empty message fails a schema", func(t *testing.T) {
		message := &Message{}
		outputSchema := &ModelOutputConfig{
			Format: OutputFormatJSON,
			Schema: map[string]any{"type": "object"},
		}
		if _, err := validTestMessage(message, outputSchema); err == nil {
			t.Error("got nil, want an error for a message with no output")
		}
	})

	t.Run("Candidate contains unexpected field", func(t *testing.T) {
		message := &Message{
			Content: []*Part{
				NewTextPart(JSONMarkdown(`{"name": "John", "height": 190}`)),
			},
		}
		outputSchema := &ModelOutputConfig{
			Format: OutputFormatJSON,
			Schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"name": map[string]any{"type": "string"},
					"age":  map[string]any{"type": "integer"},
				},
				"additionalProperties": false,
			},
		}
		_, err := validTestMessage(message, outputSchema)
		errorContains(t, err, "data did not match expected schema")
	})

	t.Run("Invalid expected schema", func(t *testing.T) {
		message := &Message{
			Content: []*Part{
				NewTextPart(JSONMarkdown(`{"name": "John", "age": 30}`)),
			},
		}
		outputSchema := &ModelOutputConfig{
			Format: OutputFormatJSON,
			Schema: map[string]any{
				"type": "invalid",
			},
		}
		_, err := validTestMessage(message, outputSchema)
		errorContains(t, err, "failed to validate data against expected schema")
	})
}

func TestGenerate(t *testing.T) {
	r := childRegistry(t)
	JSON := "{\"subject\": \"bananas\", \"location\": \"tropics\"}"
	JSONmd := "```json" + JSON + "```"

	bananaModel := defineModel(r, "test/banana", &metadata, func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
		if msc != nil {
			msc(ctx, &ModelResponseChunk{
				Content: []*Part{NewTextPart("stream!")},
			})
		}

		return &ModelResponse{
			Request: gr,
			Message: NewModelTextMessage(JSONmd),
		}, nil
	})

	t.Run("constructs request", func(t *testing.T) {
		wantText := JSONmd
		wantStreamText := "stream!"
		wantRequest := &ModelRequest{
			Messages: []*Message{
				{
					Role: RoleSystem,
					Content: []*Part{
						NewTextPart("You are a helpful assistant."),
						{
							ContentType: "plain/text",
							Text:        "ignored (conformance message)",
							Metadata:    map[string]any{"purpose": string("output")},
						},
					},
				},
				NewUserTextMessage("How many bananas are there?"),
				NewModelTextMessage("There are at least 10 bananas."),
				NewUserTextMessage("Where can they be found?"),
			},
			Config: &testGenConfig{Temperature: 1},
			Output: &ModelOutputConfig{
				Format:      OutputFormatJSON,
				ContentType: "application/json",
			},
			Tools: []*ToolDefinition{
				{
					Description: "use when need to calculate a gablorken",
					InputSchema: map[string]any{
						"additionalProperties": bool(false),
						"properties": map[string]any{
							"Over":  map[string]any{"type": string("number")},
							"Value": map[string]any{"type": string("number")},
						},
						"required": []any{string("Value"), string("Over")},
						"type":     string("object"),
					},
					Name:         "gablorken",
					OutputSchema: map[string]any{"type": string("number")},
					Metadata: map[string]any{
						"multipart":    false,
						"resumeSchema": map[string]any{"type": string("object")},
					},
				},
			},
			ToolChoice: ToolChoiceAuto,
		}

		streamText := ""
		res, err := r.Generate(context.Background(), WithModel(bananaModel),
			WithSystem("You are a helpful assistant."),
			WithMessages(
				NewUserTextMessage("How many bananas are there?"),
				NewModelTextMessage("There are at least 10 bananas."),
			),
			WithPrompt("Where can they be found?"),
			WithConfig(&testGenConfig{
				Temperature: 1,
			}),
			WithOutputType(struct {
				Subject  string `json:"subject"`
				Location string `json:"location"`
			}{}),
			WithTools(gablorkenTool),
			WithToolChoice(ToolChoiceAuto),
			WithStreaming(func(ctx context.Context, grc *ModelResponseChunk) error {
				streamText += grc.Text()
				return nil
			}),
		)
		if err != nil {
			t.Fatal(err)
		}

		gotText := res.Text()
		if diff := cmp.Diff(gotText, wantText); diff != "" {
			t.Errorf("Text() diff (+got -want):\n%s", diff)
		}
		if diff := cmp.Diff(streamText, wantStreamText); diff != "" {
			t.Errorf("Text() diff (+got -want):\n%s", diff)
		}
		if diff := cmp.Diff(wantRequest, res.Request, ignoreNoisyParts([]string{
			"{*genkit.ModelRequest}.Messages[0].Content[1].Text", "{*genkit.ModelRequest}.Messages[0].Content[1].Metadata",
		})); diff != "" {
			t.Errorf("Request diff (+got -want):\n%s", diff)
		}
	})

	t.Run("handles tool interrupts", func(t *testing.T) {
		interruptTool := defineTool(r, "interruptor", "always interrupts",
			func(ctx context.Context, input any) (any, error) {
				return nil, interruptErr(map[string]any{
					"reason": "test interrupt",
				})
			},
		)

		info := &ModelOptions{
			Supports: &ModelSupports{
				Multiturn: true,
				Tools:     true,
			},
		}
		interruptModel := defineModel(r, "test/interrupt", info,
			func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{
					Request: gr,
					Message: &Message{
						Role: RoleModel,
						Content: []*Part{
							NewToolRequestPart(&ToolRequest{
								Name:  "interruptor",
								Input: nil,
							}),
						},
					},
				}, nil
			})

		res, err := r.Generate(context.Background(), WithModel(interruptModel),
			WithPrompt("trigger interrupt"),
			WithTools(interruptTool),
		)
		if err != nil {
			t.Fatal(err)
		}
		if res.FinishReason != "interrupted" {
			t.Errorf("expected finish reason 'interrupted', got %q", res.FinishReason)
		}
		if res.FinishMessage != "One or more tool calls resulted in interrupts." {
			t.Errorf("unexpected finish message: %q", res.FinishMessage)
		}

		if len(res.Message.Content) != 1 {
			t.Fatalf("expected 1 content part, got %d", len(res.Message.Content))
		}

		if !res.Message.Content[0].IsInterrupt() {
			t.Fatal("expected an interrupted tool request")
		}

		interrupt, ok := res.Message.Content[0].Interrupt.Data.(map[string]any)
		if !ok {
			t.Fatalf("interrupt data = %T, want map[string]any", res.Message.Content[0].Interrupt.Data)
		}

		reason, ok := interrupt["reason"].(string)
		if !ok || reason != "test interrupt" {
			t.Errorf("expected interrupt reason 'test interrupt', got %v", reason)
		}
	})

	t.Run("handles multiple parallel tool calls", func(t *testing.T) {
		roundCount := 0
		info := &ModelOptions{
			Supports: &ModelSupports{
				Multiturn: true,
				Tools:     true,
			},
		}
		parallelModel := defineModel(r, "test/parallel", info,
			func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
				roundCount++
				if roundCount == 1 {
					return &ModelResponse{
						Request: gr,
						Message: &Message{
							Role: RoleModel,
							Content: []*Part{
								NewToolRequestPart(&ToolRequest{
									Name:  "gablorken",
									Input: map[string]any{"Value": 2, "Over": 3},
								}),
								NewToolRequestPart(&ToolRequest{
									Name:  "gablorken",
									Input: map[string]any{"Value": 3, "Over": 2},
								}),
							},
						},
					}, nil
				}
				var sum float64
				for _, msg := range gr.Messages {
					if msg.Role == RoleTool {
						for _, part := range msg.Content {
							if part.ToolResponse != nil {
								sum += part.ToolResponse.Output.(float64)
							}
						}
					}
				}
				return &ModelResponse{
					Request: gr,
					Message: &Message{
						Role: RoleModel,
						Content: []*Part{
							NewTextPart(fmt.Sprintf("Final result: %d", int(sum))),
						},
					},
				}, nil
			})

		res, err := r.Generate(context.Background(), WithModel(parallelModel),
			WithPrompt("trigger parallel tools"),
			WithTools(gablorkenTool),
		)
		if err != nil {
			t.Fatal(err)
		}

		finalPart := res.Message.Content[0]
		if finalPart.Text != "Final result: 17" {
			t.Errorf("expected final result text to be 'Final result: 17', got %q", finalPart.Text)
		}
	})

	t.Run("handles multiple rounds of tool calls", func(t *testing.T) {
		roundCount := 0
		info := &ModelOptions{
			Supports: &ModelSupports{
				Multiturn: true,
				Tools:     true,
			},
		}
		multiRoundModel := defineModel(r, "test/multiround", info,
			func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
				roundCount++
				if roundCount == 1 {
					return &ModelResponse{
						Request: gr,
						Message: &Message{
							Role: RoleModel,
							Content: []*Part{
								NewToolRequestPart(&ToolRequest{
									Name:  "gablorken",
									Input: map[string]any{"Value": 2, "Over": 3},
								}),
							},
						},
					}, nil
				}
				if roundCount == 2 {
					return &ModelResponse{
						Request: gr,
						Message: &Message{
							Role: RoleModel,
							Content: []*Part{
								NewToolRequestPart(&ToolRequest{
									Name:  "gablorken",
									Input: map[string]any{"Value": 3, "Over": 2},
								}),
							},
						},
					}, nil
				}
				return &ModelResponse{
					Request: gr,
					Message: &Message{
						Role: RoleModel,
						Content: []*Part{
							NewTextPart("Final result"),
						},
					},
				}, nil
			})

		res, err := r.Generate(context.Background(), WithModel(multiRoundModel),
			WithPrompt("trigger multiple rounds"),
			WithTools(gablorkenTool),
			WithMaxTurns(2),
		)
		if err != nil {
			t.Fatal(err)
		}

		if roundCount != 3 {
			t.Errorf("expected 3 rounds, got %d", roundCount)
		}

		if res.Text() != "Final result" {
			t.Errorf("expected final message 'Final result', got %q", res.Text())
		}
	})

	t.Run("exceeds maximum turns", func(t *testing.T) {
		info := &ModelOptions{
			Supports: &ModelSupports{
				Multiturn: true,
				Tools:     true,
			},
		}
		infiniteModel := defineModel(r, "test/infinite", info,
			func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{
					Request: gr,
					Message: &Message{
						Role: RoleModel,
						Content: []*Part{
							NewToolRequestPart(&ToolRequest{
								Name:  "gablorken",
								Input: map[string]any{"Value": 2, "Over": 2},
							}),
						},
					},
				}, nil
			})

		_, err := r.Generate(context.Background(), WithModel(infiniteModel),
			WithPrompt("trigger infinite loop"),
			WithTools(gablorkenTool),
			WithMaxTurns(2),
		)

		if err == nil {
			t.Fatal("expected error for exceeding maximum turns")
		}
		if !strings.Contains(err.Error(), "exceeded maximum tool call iterations (2)") {
			t.Errorf("unexpected error message: %v", err)
		}
	})

	t.Run("registers dynamic tools", func(t *testing.T) {
		// A root registry, not the enclosing child: Generate only quarantines
		// dynamic tools in a child of its own when the caller hands it a root,
		// which is the isolation this subtest asserts.
		r := newTestRegistry(t)

		// Create a tool that is NOT registered in the global registry
		dynamicTool := NewTool("dynamicTestTool", "a tool that is dynamically registered",
			func(ctx context.Context, input struct {
				Message string
			},
			) (string, error) {
				return "Dynamic: " + input.Message, nil
			},
		)

		// Verify the tool is not in the global registry
		if r.LookupTool("dynamicTestTool") != nil {
			t.Fatal("dynamicTestTool should not be registered in global registry")
		}

		// Create a model that will call the dynamic tool then provide a final response
		roundCount := 0
		info := &ModelOptions{
			Supports: &ModelSupports{
				Multiturn: true,
				Tools:     true,
			},
		}
		toolCallModel := defineModel(r, "test/toolcall", info,
			func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
				roundCount++
				if roundCount == 1 {
					// First response: call the dynamic tool
					return &ModelResponse{
						Request: gr,
						Message: &Message{
							Role: RoleModel,
							Content: []*Part{
								NewToolRequestPart(&ToolRequest{
									Name:  "dynamicTestTool",
									Input: map[string]any{"Message": "Hello from dynamic tool"},
								}),
							},
						},
					}, nil
				}
				// Second response: provide final answer based on tool response
				var toolResult string
				for _, msg := range gr.Messages {
					if msg.Role == RoleTool {
						for _, part := range msg.Content {
							if part.ToolResponse != nil {
								toolResult = part.ToolResponse.Output.(string)
							}
						}
					}
				}
				return &ModelResponse{
					Request: gr,
					Message: &Message{
						Role: RoleModel,
						Content: []*Part{
							NewTextPart(toolResult),
						},
					},
				}, nil
			})

		// Use Generate with the dynamic tool - this should trigger the dynamic registration
		res, err := r.Generate(context.Background(), WithModel(toolCallModel),
			WithPrompt("call the dynamic tool"),
			WithTools(dynamicTool),
		)
		if err != nil {
			t.Fatal(err)
		}

		// The tool should have been called and returned a response
		expectedText := "Dynamic: Hello from dynamic tool"
		if res.Text() != expectedText {
			t.Errorf("expected text %q, got %q", expectedText, res.Text())
		}

		// Verify two rounds were executed: tool call + final response
		if roundCount != 2 {
			t.Errorf("expected 2 rounds, got %d", roundCount)
		}

		// Verify the tool is still not in the global registry (it was registered in a child)
		if r.LookupTool("dynamicTestTool") != nil {
			t.Error("dynamicTestTool should not be registered in global registry after generation")
		}
	})

	t.Run("handles duplicate dynamic tools", func(t *testing.T) {
		// Create two tools with the same name
		dynamicTool1 := NewTool("duplicateTool", "first tool",
			func(ctx context.Context, input any) (string, error) {
				return "tool1", nil
			},
		)
		dynamicTool2 := NewTool("duplicateTool", "second tool",
			func(ctx context.Context, input any) (string, error) {
				return "tool2", nil
			},
		)

		// Using both tools should result in an error
		_, err := r.Generate(context.Background(), WithModel(echoModel),
			WithPrompt("test duplicate tools"),
			WithTools(dynamicTool1, dynamicTool2),
		)

		if err == nil {
			t.Fatal("expected error for duplicate tool names")
		}
		if !strings.Contains(err.Error(), "duplicate tool \"duplicateTool\"") {
			t.Errorf("unexpected error message: %v", err)
		}
	})
}

// Tool definitions reach the model in declaration order. Building them from a
// map shuffled the order per call, which defeats provider-side prompt caching.
func TestGenerateKeepsToolOrder(t *testing.T) {
	r := newTestRegistry(t)

	var got []string
	m := defineModel(r, "test/toolOrder", &metadata, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		got = got[:0]
		for _, td := range req.Tools {
			got = append(got, td.Name)
		}
		return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
	})

	noop := func(tc context.Context, in struct{}) (string, error) { return "", nil }
	names := []string{"kilo", "alpha", "juliet", "bravo", "india", "charlie", "hotel", "delta", "golf", "echo", "foxtrot"}
	var tools []ToolArg
	for _, n := range names {
		tools = append(tools, NewTool(n, n, noop))
	}
	mw := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
		return &Hooks{Tools: []AnyTool{NewTool("mw", "mw", noop)}}, nil
	})
	want := append(slices.Clone(names), "mw")

	for range 5 {
		if _, err := r.Generate(context.Background(), WithModel(m),
			WithPrompt("go"),
			WithTools(tools...),
			WithUse(mw),
		); err != nil {
			t.Fatal(err)
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("request tool order mismatch (-want +got):\n%s", diff)
		}
	}
}

func TestGenerateWithOutputSchemaName(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)

	// Define a model that supports constrained output
	model := defineModel(r, "test/constrained", &ModelOptions{
		Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		// Mock response
		return &ModelResponse{
			Message: NewModelTextMessage(`{"foo": "bar"}`),
			Request: req,
		}, nil
	})

	r.reg.registerSchema("FooSchema", map[string]any{
		"type": "object",
		"properties": map[string]any{
			"foo": map[string]any{"type": "string"},
		},
	})

	t.Run("Valid Schema", func(t *testing.T) {
		resp, err := r.Generate(context.Background(), WithModel(model),
			WithPrompt("test"),
			WithOutputSchemaName("FooSchema"),
		)
		if err != nil {
			t.Fatalf("Generate failed: %v", err)
		}

		if resp.Request.Output.Schema == nil {
			t.Fatal("Expected output schema to be set")
		}

		// Verify schema is resolved
		if props, ok := resp.Request.Output.Schema["properties"].(map[string]any); ok {
			if _, ok := props["foo"]; !ok {
				t.Error("Expected schema to have 'foo' property")
			}
		} else {
			t.Fatalf("Expected properties map in schema, got: %+v", resp.Request.Output.Schema)
		}
	})

	t.Run("Missing Schema", func(t *testing.T) {
		_, err := r.Generate(context.Background(), WithModel(model),
			WithPrompt("test"),
			WithOutputSchemaName("MissingSchema"),
		)
		if err == nil {
			t.Fatal("Expected error when executing generate with missing schema")
		}
		if !strings.Contains(err.Error(), "schema \"MissingSchema\" not found") {
			t.Errorf("Expected error 'schema \"MissingSchema\" not found', got: %v", err)
		}
	})
}

func TestModelVersion(t *testing.T) {
	t.Run("valid version", func(t *testing.T) {
		_, err := r.Generate(context.Background(), WithModel(echoModel),
			WithConfig(&testGenConfig{
				Temperature: 1,
				Version:     "echo-001",
			}),
			WithPrompt("tell a joke about batman"))
		if err != nil {
			t.Errorf("model version should be valid")
		}
	})
	t.Run("invalid version", func(t *testing.T) {
		_, err := r.Generate(context.Background(), WithModel(echoModel),
			WithConfig(&testGenConfig{
				Temperature: 1,
				Version:     "echo-im-not-a-version",
			}),
			WithPrompt("tell a joke about batman"))
		if err == nil {
			t.Errorf("model version should be invalid: %v", err)
		}
	})
}

func TestLookupModel(t *testing.T) {
	t.Run("should return model", func(t *testing.T) {
		if r.LookupModel("test/"+modelName) == nil {
			t.Errorf("LookupModel did not return model")
		}
	})
	t.Run("should return nil", func(t *testing.T) {
		if r.LookupModel("foo/bar") != nil {
			t.Errorf("LookupModel did not return nil")
		}
	})
}

func TestGenerateUnregisteredModel(t *testing.T) {
	t.Parallel()

	scripted := func(text string) *Model {
		return NewModel("test/scripted", nil, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage(text),
				Usage:   &GenerationUsage{InputTokens: 2, OutputTokens: 3},
			}, nil
		})
	}

	// A lookup that finds nothing returns a nil *Model, which WithModel holds
	// as a non-nil ModelArg. It must read as no model, not be called.
	t.Run("a model a lookup did not find is no model", func(t *testing.T) {
		r := newTestRegistry(t)
		_, err := r.Generate(testCtx, WithModel(r.LookupModel("test/missing")), WithPrompt("hi"))
		if !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("err = %v, want INVALID_ARGUMENT for a missing model", err)
		}
	})

	t.Run("runs through middleware and reports usage", func(t *testing.T) {
		r := newTestRegistry(t)
		wrapped := false
		mw := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
					wrapped = true
					return next(ctx, p)
				},
			}, nil
		})

		resp, err := r.Generate(testCtx, WithModel(scripted("scripted")), WithPrompt("hi"), WithUse(mw))
		if err != nil {
			t.Fatal(err)
		}
		if got := resp.Text(); got != "scripted" {
			t.Errorf("Text() = %q, want %q", got, "scripted")
		}
		if !wrapped {
			t.Error("WrapModel hook did not run")
		}
		if u := resp.TotalUsage; u == nil || u.InputTokens != 2 || u.OutputTokens != 3 {
			t.Errorf("TotalUsage = %+v, want InputTokens 2, OutputTokens 3", u)
		}
		if r.LookupModel("test/scripted") != nil {
			t.Error("Generate registered the model")
		}
	})

	t.Run("wins over a registered model of the same name", func(t *testing.T) {
		r := newTestRegistry(t)
		registerAction(r, scripted("registered"))

		resp, err := r.Generate(testCtx, WithModel(scripted("passed")), WithPrompt("hi"))
		if err != nil {
			t.Fatal(err)
		}
		if got := resp.Text(); got != "passed" {
			t.Errorf("Text() = %q, want %q", got, "passed")
		}
	})
}

func JSONMarkdown(text string) string {
	return "```json\n" + text + "\n```"
}

func errorContains(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil {
		t.Error("got nil, want error")
	} else if !strings.Contains(err.Error(), want) {
		t.Errorf("got error message %q, want it to contain %q", err, want)
	}
}

func validTestMessage(m *Message, output *ModelOutputConfig) (any, error) {
	resolvedFormat, err := resolveFormat(r, output.Schema, output.Format)
	if err != nil {
		return nil, err
	}

	handler, err := resolvedFormat.Handler(output.Schema)
	if err != nil {
		return nil, err
	}

	return handler.ParseMessage(m)
}

func TestResourceProcessing(t *testing.T) {
	r := &Genkit{reg: newRegistry()}

	defineResource(r, "test-file", "file:///test.txt",
		func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("FILE CONTENT")}}, nil
		},
		WithDescription("Test file resource"),
	)

	defineResource(r, "test-api", "api://data/123",
		func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("API DATA")}}, nil
		},
		WithDescription("Test API resource"),
	)

	// Test message with resources
	messages := []*Message{
		NewUserMessage(
			NewTextPart("Read this:"),
			NewResourcePart("file:///test.txt"),
			NewTextPart("And this:"),
			NewResourcePart("api://data/123"),
			NewTextPart("Done."),
		),
	}

	// Process resources
	processed, err := processResources(context.Background(), r, messages, nil)
	if err != nil {
		t.Fatalf("resource processing failed: %v", err)
	}

	// Verify content
	content := processed[0].Content
	expected := []string{"Read this:", "FILE CONTENT", "And this:", "API DATA", "Done."}

	if len(content) != len(expected) {
		t.Fatalf("expected %d parts, got %d", len(expected), len(content))
	}

	for i, want := range expected {
		if content[i].Text != want {
			t.Fatalf("part %d: got %q, want %q", i, content[i].Text, want)
		}
	}
}

func TestResourceProcessingError(t *testing.T) {
	r := &Genkit{reg: newRegistry()}

	// No resources registered
	messages := []*Message{
		NewUserMessage(NewResourcePart("missing://resource")),
	}

	_, err := processResources(context.Background(), r, messages, nil)
	if err == nil {
		t.Fatal("expected error when no resources available")
	}
	if !errors.Is(err, ErrResourceNotFound) {
		t.Fatalf("err = %v, want ErrResourceNotFound", err)
	}
}

func TestModelResponseOutput(t *testing.T) {
	t.Run("single JSON part (json format)", func(t *testing.T) {
		mr := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewJSONPart(`{"name":"Alice","age":30}`),
				},
			},
		}

		type person struct {
			Name string `json:"name"`
			Age  int    `json:"age"`
		}
		result, err := mr.OutputAs[person]()
		if err != nil {
			t.Fatalf("OutputAs() error = %v", err)
		}
		if result.Name != "Alice" || result.Age != 30 {
			t.Errorf("OutputAs() = %+v, want {Alice 30}", result)
		}
	})

	t.Run("JSON array without format handler", func(t *testing.T) {
		mr := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart(`[{"id":1},{"id":2},{"id":3}]`),
				},
			},
		}

		type item struct {
			ID int `json:"id"`
		}
		result, err := mr.OutputAs[[]item]()
		if err != nil {
			t.Fatalf("OutputAs() error = %v", err)
		}
		if len(result) != 3 {
			t.Fatalf("OutputAs() got %d items, want 3", len(result))
		}
		for i, item := range result {
			if item.ID != i+1 {
				t.Errorf("OutputAs()[%d].ID = %d, want %d", i, item.ID, i+1)
			}
		}
	})

	t.Run("plain JSON text without format handler", func(t *testing.T) {
		mr := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart(`{"value":42}`),
				},
			},
		}

		type val struct {
			Value int `json:"value"`
		}
		result, err := mr.OutputAs[val]()
		if err != nil {
			t.Fatalf("OutputAs() error = %v", err)
		}
		if result.Value != 42 {
			t.Errorf("OutputAs().Value = %d, want 42", result.Value)
		}
	})

	t.Run("no content error", func(t *testing.T) {
		mr := &ModelResponse{
			Message: &Message{
				Role:    RoleModel,
				Content: []*Part{},
			},
		}

		if _, err := mr.OutputAs[any](); err == nil {
			t.Error("OutputAs() expected error for empty content")
		}
	})

	t.Run("nil message error", func(t *testing.T) {
		mr := &ModelResponse{
			Message: nil,
		}

		if _, err := mr.OutputAs[any](); err == nil {
			t.Error("OutputAs() expected error for nil message")
		}
	})

	t.Run("no JSON found error", func(t *testing.T) {
		mr := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart("Just plain text with no JSON"),
				},
			},
		}

		if _, err := mr.OutputAs[any](); err == nil {
			t.Error("OutputAs() expected error when no JSON found")
		}
	})

	t.Run("format-aware: jsonl format with handler", func(t *testing.T) {
		schema := map[string]any{
			"type": "array",
			"items": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"line": map[string]any{"type": "integer"},
				},
			},
		}
		formatter := jsonlFormatter{}
		handler, err := formatter.Handler(schema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}
		streamingHandler := handler

		mr := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart("{\"line\":1}\n{\"line\":2}"),
				},
			},
			formatHandler: streamingHandler,
		}

		type lineItem struct {
			Line int `json:"line"`
		}
		result, err := mr.OutputAs[[]lineItem]()
		if err != nil {
			t.Fatalf("OutputAs() error = %v", err)
		}
		if len(result) != 2 || result[0].Line != 1 || result[1].Line != 2 {
			t.Errorf("OutputAs() = %+v, want [{1} {2}]", result)
		}
	})

	t.Run("format-aware: array format with handler", func(t *testing.T) {
		schema := map[string]any{
			"type": "array",
			"items": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"item": map[string]any{"type": "string"},
				},
			},
		}
		formatter := arrayFormatter{}
		handler, err := formatter.Handler(schema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}
		streamingHandler := handler

		mr := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart(`[{"item":"a"},{"item":"b"}]`),
				},
			},
			formatHandler: streamingHandler,
		}

		type elem struct {
			Item string `json:"item"`
		}
		result, err := mr.OutputAs[[]elem]()
		if err != nil {
			t.Fatalf("OutputAs() error = %v", err)
		}
		if len(result) != 2 || result[0].Item != "a" || result[1].Item != "b" {
			t.Errorf("OutputAs() = %+v, want [{a} {b}]", result)
		}
	})

	t.Run("format-aware: json format with handler", func(t *testing.T) {
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"key": map[string]any{"type": "string"},
			},
		}
		formatter := jsonFormatter{}
		handler, err := formatter.Handler(schema)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}
		streamingHandler := handler

		mr := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart(`{"key":"value"}`),
				},
			},
			formatHandler: streamingHandler,
		}

		type kv struct {
			Key string `json:"key"`
		}
		result, err := mr.OutputAs[kv]()
		if err != nil {
			t.Fatalf("OutputAs() error = %v", err)
		}
		if result.Key != "value" {
			t.Errorf("OutputAs().Key = %q, want %q", result.Key, "value")
		}
	})
}

func TestGenerateText(t *testing.T) {
	r := newTestRegistry(t)

	echoModel := defineModel(r, "test/echoTextModel", nil, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage("echo: " + req.Messages[0].Content[0].Text),
		}, nil
	})

	t.Run("returns text from model", func(t *testing.T) {
		text, err := r.GenerateText(context.Background(), WithModel(echoModel),
			WithPrompt("hello"),
		)
		if err != nil {
			t.Fatalf("GenerateText error: %v", err)
		}
		if text != "echo: hello" {
			t.Errorf("text = %q, want %q", text, "echo: hello")
		}
	})
}

func TestGenerateData(t *testing.T) {
	r := newTestRegistry(t)

	type TestOutput struct {
		Value int `json:"value"`
	}

	jsonModel := defineModel(r, "test/jsonDataModel", &ModelOptions{
		Supports: &ModelSupports{
			Constrained: ConstrainedSupportAll,
		},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage(`{"value": 42}`),
		}, nil
	})

	t.Run("returns typed data from model", func(t *testing.T) {
		output, _, err := r.GenerateData[TestOutput](context.Background(), WithModel(jsonModel),
			WithPrompt("get value"),
		)
		if err != nil {
			t.Fatalf("GenerateData error: %v", err)
		}
		if output.Value != 42 {
			t.Errorf("output.Value = %d, want 42", output.Value)
		}
	})

	t.Run("returns a scalar root", func(t *testing.T) {
		scalarModel := defineModel(r, "test/scalarDataModel", &ModelOptions{
			Supports: &ModelSupports{
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage(`42`),
			}, nil
		})

		output, _, err := r.GenerateData[int](context.Background(), WithModel(scalarModel),
			WithPrompt("get value"),
		)
		if err != nil {
			t.Fatalf("GenerateData error: %v", err)
		}
		if output != 42 {
			t.Errorf("output = %d, want 42", output)
		}
	})
}

// TestGenerateDataCallerSchemaOverride verifies that GenerateData injects the
// output type inferred from Out but still lets a caller-supplied
// WithOutputSchema win the schema slot, while typed extraction keeps working.
func TestGenerateDataCallerSchemaOverride(t *testing.T) {
	r := newTestRegistry(t)

	type TestOutput struct {
		Value int `json:"value"`
	}

	var capturedSchema map[string]any
	model := defineFakeModel(t, r, fakeModelConfig{
		name: "test/captureSchema",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if req.Output != nil {
				capturedSchema = req.Output.Schema
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage(`{"value": 42}`),
			}, nil
		},
	})

	// A distinctive schema the inferred one would never produce.
	customSchema := map[string]any{
		"type":  "object",
		"title": "CallerProvided",
		"properties": map[string]any{
			"value": map[string]any{"type": "integer"},
		},
	}

	output, _, err := r.GenerateData[TestOutput](context.Background(), WithModel(model),
		WithPrompt("get value"),
		WithOutputSchema(customSchema),
	)
	if err != nil {
		t.Fatalf("GenerateData error: %v", err)
	}

	// The caller's schema reaches the model, overriding the type-inferred one.
	if capturedSchema["title"] != "CallerProvided" {
		t.Errorf("request output schema = %v, want caller-provided schema (title CallerProvided)", capturedSchema)
	}
	// Typed extraction from Out still works.
	if output.Value != 42 {
		t.Errorf("output.Value = %d, want 42", output.Value)
	}
}

func TestModelResponseReasoning(t *testing.T) {
	t.Run("returns reasoning from response", func(t *testing.T) {
		resp := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewReasoningPart("thinking about this...", nil),
					NewTextPart("final answer"),
				},
			},
		}

		reasoning := resp.Reasoning()

		if reasoning != "thinking about this..." {
			t.Errorf("Reasoning() = %q, want %q", reasoning, "thinking about this...")
		}
	})

	t.Run("returns empty string when no reasoning", func(t *testing.T) {
		resp := &ModelResponse{
			Message: NewModelTextMessage("just text"),
		}

		reasoning := resp.Reasoning()

		if reasoning != "" {
			t.Errorf("Reasoning() = %q, want empty string", reasoning)
		}
	})
}

func TestModelResponseHistory(t *testing.T) {
	userMsg := NewUserTextMessage("question")
	modelMsg := NewModelTextMessage("answer")

	t.Run("combines request messages with the response message", func(t *testing.T) {
		resp := &ModelResponse{
			Request: &ModelRequest{Messages: []*Message{userMsg}},
			Message: modelMsg,
		}

		history := resp.History()

		if len(history) != 2 || history[0] != userMsg || history[1] != modelMsg {
			t.Errorf("History() = %v, want [userMsg modelMsg]", history)
		}
	})

	t.Run("returns nil for a nil response", func(t *testing.T) {
		var resp *ModelResponse

		if history := resp.History(); history != nil {
			t.Errorf("History() = %v, want nil", history)
		}
	})

	t.Run("returns the response message when request is nil", func(t *testing.T) {
		resp := &ModelResponse{Message: modelMsg}

		history := resp.History()

		if len(history) != 1 || history[0] != modelMsg {
			t.Errorf("History() = %v, want [modelMsg]", history)
		}
	})

	t.Run("returns request messages when response message is nil", func(t *testing.T) {
		resp := &ModelResponse{Request: &ModelRequest{Messages: []*Message{userMsg}}}

		history := resp.History()

		if len(history) != 1 || history[0] != userMsg {
			t.Errorf("History() = %v, want [userMsg]", history)
		}
	})

	t.Run("returns nil when request and response message are both nil", func(t *testing.T) {
		resp := &ModelResponse{}

		if history := resp.History(); history != nil {
			t.Errorf("History() = %v, want nil", history)
		}
	})

	// Request.Messages with spare capacity used to let History() append into the
	// caller's backing array, so the result aliased whatever else pointed at it.
	t.Run("does not write into spare capacity of request messages", func(t *testing.T) {
		backing := make([]*Message, 3, 8)
		backing[0], backing[1], backing[2] = userMsg, modelMsg, userMsg
		sentinel := NewUserTextMessage("caller owns this slot")
		extended := backing[:4]
		extended[3] = sentinel

		resp := &ModelResponse{
			Request: &ModelRequest{Messages: backing},
			Message: modelMsg,
		}

		resp.History()

		if extended[3] != sentinel {
			t.Errorf("History() overwrote the caller's backing array at index 3: got %v, want the sentinel", extended[3])
		}
	})

	t.Run("successive calls return independent slices", func(t *testing.T) {
		backing := make([]*Message, 3, 8)
		backing[0], backing[1], backing[2] = userMsg, modelMsg, userMsg
		resp := &ModelResponse{
			Request: &ModelRequest{Messages: backing},
			Message: modelMsg,
		}

		first := resp.History()
		replacement := NewModelTextMessage("second answer")
		resp.Message = replacement
		second := resp.History()

		if first[3] != modelMsg {
			t.Errorf("first History() result was mutated by the second call: got %v, want the original model message", first[3])
		}
		if second[3] != replacement {
			t.Errorf("second History() = %v at index 3, want the replacement message", second[3])
		}
	})
}

func TestModelResponseInterrupts(t *testing.T) {
	t.Run("returns interrupt tool requests", func(t *testing.T) {
		interruptPart := NewToolRequestPart(&ToolRequest{
			Name:  "confirmAction",
			Input: map[string]any{},
		})
		interruptPart.Interrupt = &ToolInterrupt{}

		resp := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart("Please confirm"),
					interruptPart,
				},
			},
		}

		interrupts := resp.Interrupts()

		if len(interrupts) != 1 {
			t.Fatalf("len(Interrupts()) = %d, want 1", len(interrupts))
		}
		if interrupts[0].ToolRequest.Name != "confirmAction" {
			t.Errorf("interrupt name = %q, want %q", interrupts[0].ToolRequest.Name, "confirmAction")
		}
	})

	t.Run("returns empty slice when no interrupts", func(t *testing.T) {
		resp := &ModelResponse{
			Message: NewModelTextMessage("no interrupts here"),
		}

		interrupts := resp.Interrupts()

		if len(interrupts) != 0 {
			t.Errorf("len(Interrupts()) = %d, want 0", len(interrupts))
		}
	})
}

func TestModelResponseMedia(t *testing.T) {
	t.Run("returns media URL from response", func(t *testing.T) {
		resp := &ModelResponse{
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewTextPart("Here's an image"),
					NewMediaPart("image/png", "data:image/png;base64,abc123"),
				},
			},
		}

		media := resp.Media()

		if media == "" {
			t.Error("Media() returned empty string")
		}
		if media != "data:image/png;base64,abc123" {
			t.Errorf("Media() = %q, want %q", media, "data:image/png;base64,abc123")
		}
	})

	t.Run("returns empty string when no media", func(t *testing.T) {
		resp := &ModelResponse{
			Message: NewModelTextMessage("just text"),
		}

		media := resp.Media()

		if media != "" {
			t.Errorf("Media() = %q, want empty string", media)
		}
	})
}

func TestModelResponseOutputTyped(t *testing.T) {
	type TestData struct {
		Name  string `json:"name"`
		Count int    `json:"count"`
	}

	t.Run("extracts typed output from response", func(t *testing.T) {
		resp := &ModelResponse{
			Message: NewModelTextMessage(`{"name": "test", "count": 5}`),
		}

		output, err := resp.OutputAs[TestData]()
		if err != nil {
			t.Fatalf("OutputAs() error = %v", err)
		}
		if want := (TestData{Name: "test", Count: 5}); output != want {
			t.Errorf("OutputAs() = %+v, want %+v", output, want)
		}
	})

	t.Run("returns the parse error", func(t *testing.T) {
		resp := &ModelResponse{Message: NewModelTextMessage("not json")}

		output, err := resp.OutputAs[TestData]()
		if err == nil {
			t.Fatalf("OutputAs() = %+v, want an error", output)
		}
	})

	t.Run("string output without format handler", func(t *testing.T) {
		resp := &ModelResponse{Message: NewModelTextMessage("plain text")}
		got, err := resp.OutputAs[string]()
		if err != nil {
			t.Fatalf("OutputAs[string]() error = %v", err)
		}
		if got != "plain text" {
			t.Errorf("OutputAs[string]() = %q, want %q", got, "plain text")
		}
	})

	t.Run("string output with textFormatter", func(t *testing.T) {
		h, err := (textFormatter{}).Handler(nil)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}
		resp := &ModelResponse{
			Message:       NewModelTextMessage("formatted text"),
			formatHandler: h,
		}
		got, err := resp.OutputAs[string]()
		if err != nil {
			t.Fatalf("OutputAs[string]() error = %v", err)
		}
		if got != "formatted text" {
			t.Errorf("OutputAs[string]() = %q, want %q", got, "formatted text")
		}
	})

	t.Run("string output with enumFormatter trims whitespace", func(t *testing.T) {
		h, err := (enumFormatter{}).Handler(map[string]any{"enum": []any{"RED", "BLUE"}})
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}
		resp := &ModelResponse{
			Message:       NewModelTextMessage("  RED \n"),
			formatHandler: h,
		}
		got, err := resp.OutputAs[string]()
		if err != nil {
			t.Fatalf("OutputAs[string]() error = %v", err)
		}
		if got != "RED" {
			t.Errorf("OutputAs[string]() = %q, want %q", got, "RED")
		}
	})

	t.Run("nil and empty responses fail consistently for string and struct", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			resp *ModelResponse
		}{
			{"nil response", nil},
			{"nil message", &ModelResponse{}},
			{"empty content", &ModelResponse{Message: &Message{}}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := tc.resp.OutputAs[string](); err == nil {
					t.Error("OutputAs[string]() = nil error, want error")
				}
				if _, err := tc.resp.OutputAs[TestData](); err == nil {
					t.Error("OutputAs[TestData]() = nil error, want error")
				}
			})
		}
	})
}

func TestModelResponseChunkOutput(t *testing.T) {
	type TestData struct {
		Name string `json:"name"`
	}

	t.Run("string output without format handler returns chunk text", func(t *testing.T) {
		chunk := &ModelResponseChunk{Content: []*Part{NewTextPart("hello")}}
		got, err := chunk.OutputAs[string]()
		if err != nil {
			t.Fatalf("OutputAs[string]() error = %v", err)
		}
		if got != "hello" {
			t.Errorf("OutputAs[string]() = %q, want %q", got, "hello")
		}
	})

	t.Run("non-string output without format handler returns error", func(t *testing.T) {
		chunk := &ModelResponseChunk{Content: []*Part{NewTextPart(`{"name":"a"}`)}}
		if _, err := chunk.OutputAs[TestData](); err == nil {
			t.Fatal("OutputAs[TestData]() = nil error, want error")
		}
	})

	t.Run("nil chunk returns error", func(t *testing.T) {
		var chunk *ModelResponseChunk
		if _, err := chunk.OutputAs[string](); err == nil {
			t.Fatal("OutputAs[string]() on nil chunk = nil error, want error")
		}
	})

	t.Run("string output with textFormatter accumulates chunks", func(t *testing.T) {
		h, err := (textFormatter{}).Handler(nil)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}
		c1 := &ModelResponseChunk{Content: []*Part{NewTextPart("hel")}, formatHandler: h}
		if got, err := c1.OutputAs[string](); err != nil || got != "hel" {
			t.Fatalf("chunk 1 Output[string]() = %q, %v; want %q, nil", got, err, "hel")
		}
		c2 := &ModelResponseChunk{Content: []*Part{NewTextPart("lo")}, formatHandler: h}
		if got, err := c2.OutputAs[string](); err != nil || got != "hello" {
			t.Fatalf("chunk 2 Output[string]() = %q, %v; want %q, nil", got, err, "hello")
		}
	})

	t.Run("struct output with jsonFormatter parses partial json", func(t *testing.T) {
		h, err := (jsonFormatter{}).Handler(nil)
		if err != nil {
			t.Fatalf("Handler() error = %v", err)
		}
		chunk := &ModelResponseChunk{
			Content:       []*Part{NewTextPart(`{"name":"genkit"}`)},
			formatHandler: h,
		}
		got, err := chunk.OutputAs[TestData]()
		if err != nil {
			t.Fatalf("OutputAs[TestData]() error = %v", err)
		}
		if want := (TestData{Name: "genkit"}); got != want {
			t.Errorf("OutputAs[TestData]() = %+v, want %+v", got, want)
		}
	})
}

func TestGenerateWithMarkdownJSON(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	// A model that returns JSON wrapped in markdown
	markdownModel := defineModel(r, "test/markdownJson", &ModelOptions{
		Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		jsonContent := "{\"name\": \"test\", \"value\": 123}"
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage("```json\n" + jsonContent + "\n```"),
		}, nil
	})

	// A model that returns JSON wrapped in markdown with loose formatting (spaces)
	looseMarkdownModel := defineModel(r, "test/looseMarkdownJson", &ModelOptions{
		Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		jsonContent := "{\"name\": \"test\", \"value\": 123}"
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage("Here is your JSON:\n ``` json \n" + jsonContent + "\n```"),
		}, nil
	})

	type OutputData struct {
		Name  string `json:"name"`
		Value int    `json:"value"`
	}

	t.Run("Standard Markdown JSON", func(t *testing.T) {
		resp, err := r.Generate(context.Background(), WithModel(markdownModel),
			WithPrompt("get data"),
			WithOutputType(OutputData{}),
		)
		if err != nil {
			t.Fatalf("Generate failed: %v", err)
		}

		out, err := resp.OutputAs[OutputData]()
		if err != nil {
			t.Fatalf("Output unmarshal failed: %v", err)
		}

		if out.Name != "test" || out.Value != 123 {
			t.Errorf("Unexpected output: %+v", out)
		}
	})

	t.Run("Loose Markdown JSON", func(t *testing.T) {
		resp, err := r.Generate(context.Background(), WithModel(looseMarkdownModel),
			WithPrompt("get data"),
			WithOutputType(OutputData{}),
		)
		if err != nil {
			t.Fatalf("Generate failed: %v", err)
		}

		out, err := resp.OutputAs[OutputData]()
		if err != nil {
			t.Fatalf("Output unmarshal failed: %v", err)
		}

		if out.Name != "test" || out.Value != 123 {
			t.Errorf("Unexpected output: %+v", out)
		}
	})
}

func TestMessageText(t *testing.T) {
	tests := []struct {
		name    string
		message *Message
		want    string
	}{
		{
			name:    "nil message",
			message: nil,
			want:    "",
		},
		{
			name:    "no content",
			message: &Message{Role: RoleModel},
			want:    "",
		},
		{
			name:    "lone text part",
			message: NewModelTextMessage("hello"),
			want:    "hello",
		},
		{
			// A model allowed to answer with an image often answers with only
			// an image. Its data is not the message's text.
			name:    "lone media part",
			message: NewMessage(RoleModel, nil, NewMediaPart("image/png", "iVBORw0KGgo=")),
			want:    "",
		},
		{
			// A data part carries a blob, which the plugins send as bytes.
			// Concatenating it would splice base64 into the message's prose.
			name:    "lone data part",
			message: NewMessage(RoleModel, nil, NewDataPart("data:application/octet-stream;base64,AAAA")),
			want:    "",
		},
		{
			name: "data part alongside text",
			message: NewMessage(RoleModel, nil,
				NewTextPart("here is the blob"),
				NewDataPart("data:application/octet-stream;base64,AAAA"),
			),
			want: "here is the blob",
		},
		{
			name:    "lone reasoning part",
			message: NewMessage(RoleModel, nil, NewReasoningPart("thinking", nil)),
			want:    "",
		},
		{
			name: "text alongside media",
			message: NewMessage(RoleModel, nil,
				NewTextPart("a drawing of a cat"),
				NewMediaPart("image/png", "iVBORw0KGgo="),
			),
			want: "a drawing of a cat",
		},
		{
			name: "text parts concatenate",
			message: NewMessage(RoleModel, nil,
				NewTextPart("one "),
				NewTextPart("two"),
			),
			want: "one two",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.message.Text(); got != tt.want {
				t.Errorf("Text() = %q, want %q", got, tt.want)
			}
			// ModelResponse.Text() reads through to the message, so the two
			// must not disagree.
			resp := &ModelResponse{Message: tt.message}
			if got := resp.Text(); got != tt.want {
				t.Errorf("ModelResponse.Text() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestMediaParts(t *testing.T) {
	t.Run("returns every media part with its content type", func(t *testing.T) {
		resp := &ModelResponse{
			Message: NewMessage(RoleModel, nil,
				NewTextPart("two drawings"),
				NewMediaPart("image/png", "first"),
				NewMediaPart("image/jpeg", "second"),
			),
		}

		parts := resp.MediaParts()

		if len(parts) != 2 {
			t.Fatalf("MediaParts() returned %d parts, want 2", len(parts))
		}
		for i, want := range []struct{ contentType, data string }{
			{"image/png", "first"},
			{"image/jpeg", "second"},
		} {
			if parts[i].ContentType != want.contentType || parts[i].Text != want.data {
				t.Errorf("part %d = (%q, %q), want (%q, %q)",
					i, parts[i].ContentType, parts[i].Text, want.contentType, want.data)
			}
		}
		// Media returns only the first, which is why MediaParts exists.
		if got := resp.Media(); got != "first" {
			t.Errorf("Media() = %q, want %q", got, "first")
		}
	})

	t.Run("returns nil when there is no media", func(t *testing.T) {
		resp := &ModelResponse{Message: NewModelTextMessage("just text")}

		if parts := resp.MediaParts(); parts != nil {
			t.Errorf("MediaParts() = %v, want nil", parts)
		}
	})

	t.Run("nil safe", func(t *testing.T) {
		var resp *ModelResponse
		if parts := resp.MediaParts(); parts != nil {
			t.Errorf("MediaParts() on nil response = %v, want nil", parts)
		}
		var msg *Message
		if parts := msg.MediaParts(); parts != nil {
			t.Errorf("MediaParts() on nil message = %v, want nil", parts)
		}
	})
}

// generateSpanMessageCounts returns, sorted, the number of messages each
// collected span named "generate" recorded as its input.
func generateSpanMessageCounts(t *testing.T, c *tracingtest.Recorder) []int {
	t.Helper()
	var counts []int
	for _, s := range c.ByName("generate") {
		input, ok := tracingtest.Attr(s, "genkit:input")
		if !ok {
			t.Errorf("generate span recorded no input")
			continue
		}
		var decoded struct {
			Messages []*Message `json:"messages"`
		}
		if err := json.Unmarshal([]byte(input), &decoded); err != nil {
			t.Errorf("generate span input is not a request: %v", err)
			continue
		}
		counts = append(counts, len(decoded.Messages))
	}
	slices.Sort(counts)
	return counts
}

// TestGenerateSpanRecordsAccumulatedMessages checks that every tool-loop turn
// opens a generate span recording the conversation as of that turn, not the
// messages the call started with.
func TestGenerateSpanRecordsAccumulatedMessages(t *testing.T) {
	// Two tool calls and a final answer: three model calls in all, whose
	// requests hold 1, 3, and 5 messages as each turn appends a model and a
	// tool message. Through the action the counts are the same, since the
	// action's own span stands in for the first turn's: a fourth count here
	// would mean the two are duplicating each other.
	const turns = 3
	want := []int{1, 3, 5}

	setup := func(t *testing.T) (*Genkit, *tracingtest.Recorder) {
		t.Helper()
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name:    "test/loopModel",
			handler: loopingToolModel("myTool", turns-1),
		})
		defineTool(r, "myTool", "A test tool",
			func(ctx context.Context, in map[string]any) (string, error) { return "ok", nil })
		return r, tracingtest.Capture(t)
	}

	t.Run("through Generate", func(t *testing.T) {
		r, spans := setup(t)

		_, err := r.Generate(testCtx, WithModelName("test/loopModel"),
			WithPrompt("start"),
			WithTools(r.LookupTool("myTool")),
		)
		assertNoError(t, err)

		if got := generateSpanMessageCounts(t, spans); !slices.Equal(got, want) {
			t.Errorf("generate spans recorded %v messages, want %v", got, want)
		}
		// The loop's spans are annotated by type alone. A subtype would show
		// up in their trace paths, and in every path built under them.
		for _, s := range spans.ByName("generate") {
			assertSpanAttr(t, s, "genkit:type", "util")
			if got, ok := tracingtest.Attr(s, "genkit:metadata:subtype"); ok {
				t.Errorf("generate span carries subtype %q, want none", got)
			}
		}
	})

	t.Run("through the generate action", func(t *testing.T) {
		r, spans := setup(t)
		action := defineGenerateAction(r)

		_, err := action.Run(testCtx, &GenerateActionRequest{
			Model:    "test/loopModel",
			Messages: []*Message{NewUserTextMessage("start")},
			Tools:    []string{"myTool"},
		}, nil)
		assertNoError(t, err)

		if got := generateSpanMessageCounts(t, spans); !slices.Equal(got, want) {
			t.Errorf("generate spans recorded %v messages, want %v", got, want)
		}
	})
}

func TestGenerateTotalUsage(t *testing.T) {
	t.Parallel()

	// usageModel answers with a tool request for its first `turns` calls and
	// with text after that. Call n reports n input tokens, one output token,
	// and half a unit of custom cost.
	usageModel := func(turns int) func(context.Context, *ModelRequest, ModelStreamCallback) (*ModelResponse, error) {
		loop := loopingToolModel("myTool", turns)
		call := 0
		return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			call++
			resp, err := loop(ctx, req, cb)
			resp.Usage = &GenerationUsage{InputTokens: call, OutputTokens: 1, Custom: map[string]float64{"cost": 0.5}}
			return resp, err
		}
	}
	setup := func(t *testing.T, turns int) *Genkit {
		t.Helper()
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{name: "test/usageModel", handler: usageModel(turns)})
		defineTool(r, "myTool", "A test tool",
			func(ctx context.Context, in map[string]any) (string, error) { return "ok", nil })
		return r
	}

	t.Run("sums every model call while Usage stays the last call's", func(t *testing.T) {
		r := setup(t, 2)
		resp, err := r.Generate(testCtx, WithModelName("test/usageModel"),
			WithPrompt("start"),
			WithTools(r.LookupTool("myTool")),
		)
		if err != nil {
			t.Fatal(err)
		}
		// The model action also fills in character counts, so compare only
		// the fields the model reported.
		total := resp.TotalUsage
		if total == nil || total.InputTokens != 1+2+3 || total.OutputTokens != 3 || total.Custom["cost"] != 1.5 {
			t.Errorf("TotalUsage = %+v, want InputTokens 6, OutputTokens 3, Custom cost 1.5", total)
		}
		if resp.Usage.InputTokens != 3 {
			t.Errorf("Usage.InputTokens = %d, want 3 (the last call only)", resp.Usage.InputTokens)
		}
	})

	t.Run("counts each call a hook makes to the model", func(t *testing.T) {
		r := setup(t, 0)
		retry := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
					if _, err := next(ctx, p); err != nil {
						return nil, err
					}
					return next(ctx, p)
				},
			}, nil
		})
		resp, err := r.Generate(testCtx, WithModelName("test/usageModel"),
			WithPrompt("start"),
			WithUse(retry),
		)
		if err != nil {
			t.Fatal(err)
		}
		// The discarded first call was billed too.
		if resp.TotalUsage == nil || resp.TotalUsage.InputTokens != 1+2 {
			t.Errorf("TotalUsage = %+v, want InputTokens 3 from both calls", resp.TotalUsage)
		}
	})

	// backup defines a second model that reports 100 input tokens per call.
	backup := func(t *testing.T, r *Genkit) *Model {
		t.Helper()
		return defineFakeModel(t, r, fakeModelConfig{
			name: "test/backup",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Request: req, Message: NewModelTextMessage("backup"), Usage: &GenerationUsage{InputTokens: 100}}, nil
			},
		})
	}

	t.Run("counts a call a hook makes to another model", func(t *testing.T) {
		r := setup(t, 0)
		bm := backup(t, r)
		// The way Fallback answers from its next model: a direct call to that
		// model, outside the chain the loop built.
		fallback := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
					if _, err := next(ctx, p); err != nil {
						return nil, err
					}
					return bm.Generate(ctx, p.Request, nil)
				},
			}, nil
		})
		resp, err := r.Generate(testCtx, WithModelName("test/usageModel"),
			WithPrompt("start"),
			WithUse(fallback),
		)
		if err != nil {
			t.Fatal(err)
		}
		if resp.TotalUsage == nil || resp.TotalUsage.InputTokens != 1+100 {
			t.Errorf("TotalUsage = %+v, want InputTokens 101 from both models", resp.TotalUsage)
		}
	})

	t.Run("counts a nested generate a tool makes", func(t *testing.T) {
		r := newTestRegistry(t)
		backup(t, r)
		loop := loopingToolModel("summarize", 1)
		call := 0
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/usageModel",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				call++
				resp, err := loop(ctx, req, cb)
				resp.Usage = &GenerationUsage{InputTokens: call}
				return resp, err
			},
		})
		summarize := defineTool(r, "summarize", "Summarizes with another model",
			func(ctx context.Context, in map[string]any) (string, error) {
				resp, err := r.Generate(ctx, WithModelName("test/backup"), WithPrompt("summarize"))
				if err != nil {
					return "", err
				}
				return resp.Text(), nil
			})
		resp, err := r.Generate(testCtx, WithModelName("test/usageModel"),
			WithPrompt("start"),
			WithTools(summarize),
		)
		if err != nil {
			t.Fatal(err)
		}
		// The loop's two calls report 1 and 2; the tool's call reports 100.
		if resp.TotalUsage == nil || resp.TotalUsage.InputTokens != 1+2+100 {
			t.Errorf("TotalUsage = %+v, want InputTokens 103", resp.TotalUsage)
		}
	})

	t.Run("a budget stop is aborted and keeps what the run spent", func(t *testing.T) {
		r := setup(t, 100)
		budget := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			spent := 0
			return &Hooks{
				WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
					if spent >= 3 {
						return nil, status.Errorf(ErrBudgetExceeded, "spent %d of 3 input tokens", spent)
					}
					resp, err := next(ctx, p)
					if resp != nil && resp.Usage != nil {
						spent += resp.Usage.InputTokens
					}
					return resp, err
				},
			}, nil
		})
		resp, err := r.Generate(testCtx, WithModelName("test/usageModel"),
			WithPrompt("start"),
			WithTools(r.LookupTool("myTool")),
			WithUse(budget),
		)
		if !errors.Is(err, ErrBudgetExceeded) {
			t.Fatalf("err = %v, want ErrBudgetExceeded", err)
		}
		// The caller set the limit, so reaching it stopped the run rather
		// than breaking it.
		if resp.FinishReason != FinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonAborted)
		}
		if resp.TotalUsage == nil || resp.TotalUsage.InputTokens != 1+2 {
			t.Errorf("TotalUsage = %+v, want InputTokens 3 from the two calls that ran", resp.TotalUsage)
		}
	})
}

// A field added to GenerationUsage in the schema must also be added to
// SumUsage, or run totals silently drop it.
func TestSumUsageSumsEveryField(t *testing.T) {
	var u GenerationUsage
	v := reflect.ValueOf(&u).Elem()
	for i := range v.NumField() {
		switch f := v.Field(i); f.Kind() {
		case reflect.Int:
			f.SetInt(1)
		case reflect.Map:
			f.Set(reflect.ValueOf(map[string]float64{"k": 1}))
		default:
			t.Fatalf("GenerationUsage.%s has kind %s, which SumUsage does not handle", v.Type().Field(i).Name, f.Kind())
		}
	}
	sum := reflect.ValueOf(SumUsage(&u, nil, &u)).Elem()
	for i := range sum.NumField() {
		name := sum.Type().Field(i).Name
		switch f := sum.Field(i); f.Kind() {
		case reflect.Int:
			if f.Int() != 2 {
				t.Errorf("sum.%s = %d, want 2", name, f.Int())
			}
		case reflect.Map:
			if got := f.Interface().(map[string]float64)["k"]; got != 2 {
				t.Errorf("sum.%s[k] = %v, want 2", name, got)
			}
		}
	}
	if u.InputTokens != 1 || u.Custom["k"] != 1 {
		t.Errorf("SumUsage mutated its argument: %+v", u)
	}
}

// A model that claims constrained output may constrain the json format
// alone, so the array and enum formats keep their instructions under a
// native constraint, and only json goes without them.
func TestGenerateConstrainedFormatInstructions(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	var got *ModelRequest
	m := defineModel(r, "test/constrainedInstructions", &ModelOptions{
		Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		got = req
		return &ModelResponse{Request: req, Message: NewModelTextMessage(`"red"`)}, nil
	})

	for _, tc := range []struct {
		name             string
		opts             []GenerateOption
		wantInstructions bool
	}{
		{"json", []GenerateOption{WithOutputType(struct{ Name string }{})}, false},
		{"array", []GenerateOption{WithOutputType([]string{}), WithOutputFormat(OutputFormatArray)}, true},
		{"enum", []GenerateOption{WithOutputEnums("red", "green")}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got = nil
			opts := append([]GenerateOption{WithModel(m), WithPrompt("hi")}, tc.opts...)
			r.Generate(context.Background(), opts...) // only the request matters
			if got == nil {
				t.Fatal("the model was not called")
			}
			if !got.Output.Constrained {
				t.Errorf("Output.Constrained = false, want the native constraint kept")
			}
			var instructed bool
			for _, msg := range got.Messages {
				for _, p := range msg.Content {
					instructed = instructed || p.Metadata["purpose"] == "output"
				}
			}
			if instructed != tc.wantInstructions {
				t.Errorf("format instructions sent = %v, want %v", instructed, tc.wantInstructions)
			}
		})
	}

	// The wire form can carry a native constraint and explicit instructions
	// together, as a JS client or the Dev UI may send.
	t.Run("json with explicit instructions", func(t *testing.T) {
		got = nil
		custom := "Reply with a JSON object."
		r.GenerateWithRequest(context.Background(), &GenerateActionRequest{
			Model:    m.Name(),
			Messages: []*Message{NewUserTextMessage("hi")},
			Output: &GenerateActionOutputConfig{
				Format:       OutputFormatJSON,
				JSONSchema:   map[string]any{"type": "object"},
				Constrained:  true,
				Instructions: &custom,
			},
		}) // only the request matters
		if got == nil {
			t.Fatal("the model was not called")
		}
		if !got.Output.Constrained {
			t.Errorf("Output.Constrained = false, want the native constraint kept")
		}
		var sent string
		for _, msg := range got.Messages {
			for _, p := range msg.Content {
				if p.Metadata["purpose"] == "output" {
					sent = p.Text
				}
			}
		}
		if sent != custom {
			t.Errorf("output instructions = %q, want %q", sent, custom)
		}
	})
}

// TestArgContractsAreDisjoint pins that each model, embedder, and tool value
// satisfies only its own argument interface. The sealed marker methods turn a
// crossed kind into a compile error; this test catches a marker added to the
// wrong type, which the compiler cannot.
func TestArgContractsAreDisjoint(t *testing.T) {
	model := NewModel("test/m", nil, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return nil, nil
	})
	bg := NewBackgroundModel("test/bg", nil,
		func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) { return nil, nil },
		func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil })
	embedder := NewEmbedder("test/e", nil, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
		return nil, nil
	})
	tool := NewTool("test/t", "a tool", func(ctx context.Context, in string) (string, error) { return in, nil })

	for _, tt := range []struct {
		name                    string
		v                       any
		model, embedder, isTool bool
	}{
		{"Model", model, true, false, false},
		{"BackgroundModel", bg, true, false, false},
		{"ModelRef", NewModelRef("test/m", nil), true, false, false},
		{"Embedder", embedder, false, true, false},
		{"EmbedderRef", NewEmbedderRef("test/e", nil), false, true, false},
		{"Tool", tool, false, false, true},
		{"ToolName", ToolName("test/t"), false, false, true},
	} {
		_, isModel := tt.v.(ModelArg)
		_, isEmbedder := tt.v.(EmbedderArg)
		_, isTool := tt.v.(ToolArg)
		if isModel != tt.model || isEmbedder != tt.embedder || isTool != tt.isTool {
			t.Errorf("%s: ModelArg %v, EmbedderArg %v, ToolArg %v; want %v, %v, %v",
				tt.name, isModel, isEmbedder, isTool, tt.model, tt.embedder, tt.isTool)
		}
	}
}

func TestMessageAndChunkAccessorSymmetry(t *testing.T) {
	reasonPart := NewReasoningPart("thinking", nil)
	reqPart := NewToolRequestPart(&ToolRequest{Name: "search", Ref: "r1"})
	respPart := NewToolResponsePart(&ToolResponse{Name: "search", Ref: "r1", Output: "ok"})
	interruptPart := NewToolRequestPart(&ToolRequest{Name: "confirm", Ref: "r2"})
	interruptPart.Metadata = map[string]any{"interrupt": map[string]any{"prompt": "sure?"}}
	media1 := NewMediaPart("image/png", "data:image/png;base64,a")
	media2 := NewMediaPart("image/jpeg", "data:image/jpeg;base64,b")

	parts := []*Part{reasonPart, reqPart, respPart, interruptPart, media1, media2}
	msg := &Message{Role: RoleModel, Content: parts}
	chunk := &ModelResponseChunk{Role: RoleModel, Content: parts}

	if got := msg.Reasoning(); got != "thinking" {
		t.Errorf("Message.Reasoning() = %q, want %q", got, "thinking")
	}
	if got := msg.ToolRequests(); len(got) != 2 {
		t.Errorf("len(Message.ToolRequests()) = %d, want 2", len(got))
	}
	if got := msg.ToolResponses(); len(got) != 1 || got[0] != respPart {
		t.Errorf("Message.ToolResponses() = %v, want [%v]", got, respPart)
	}
	if got := msg.Interrupts(); len(got) != 1 || got[0] != interruptPart {
		t.Errorf("Message.Interrupts() = %v, want [%v]", got, interruptPart)
	}
	if got := msg.Media(); got != media1.Text {
		t.Errorf("Message.Media() = %q, want %q", got, media1.Text)
	}

	if got := chunk.ToolRequests(); len(got) != 2 {
		t.Errorf("len(Chunk.ToolRequests()) = %d, want 2", len(got))
	}
	if got := chunk.Media(); got != media1.Text {
		t.Errorf("Chunk.Media() = %q, want %q", got, media1.Text)
	}
	if got := chunk.MediaParts(); len(got) != 2 || got[0] != media1 || got[1] != media2 {
		t.Errorf("Chunk.MediaParts() = %v, want 2 media parts", got)
	}

	// Nil receivers return zero values without panicking.
	var nilMsg *Message
	if nilMsg.Reasoning() != "" || nilMsg.Media() != "" || len(nilMsg.ToolRequests()) != 0 || len(nilMsg.ToolResponses()) != 0 || len(nilMsg.Interrupts()) != 0 {
		t.Error("nil *Message accessors returned non-empty values")
	}
	var nilChunk *ModelResponseChunk
	if nilChunk.Media() != "" || len(nilChunk.ToolRequests()) != 0 || len(nilChunk.MediaParts()) != 0 {
		t.Error("nil *ModelResponseChunk accessors returned non-empty values")
	}
}

type specSuite struct {
	Tests []testCase `yaml:"tests"`
}

type testCase struct {
	Name           string                  `yaml:"name"`
	Input          *GenerateActionRequest  `yaml:"input"`
	StreamChunks   [][]*ModelResponseChunk `yaml:"streamChunks,omitempty"`
	ModelResponses []*ModelResponse        `yaml:"modelResponses"`
	ExpectResponse *ModelResponse          `yaml:"expectResponse,omitempty"`
	Stream         bool                    `yaml:"stream,omitempty"`
	ExpectChunks   []*ModelResponseChunk   `yaml:"expectChunks,omitempty"`
}

type programmableModel struct {
	r           *Genkit
	handleResp  func(ctx context.Context, req *ModelRequest, cb func(context.Context, *ModelResponseChunk) error) (*ModelResponse, error)
	lastRequest *ModelRequest
}

func (pm *programmableModel) Name() string {
	return "programmableModel"
}

func (pm *programmableModel) Generate(ctx context.Context, r *Genkit, req *ModelRequest, cb func(context.Context, *ModelResponseChunk) error) (*ModelResponse, error) {
	// Make a copy of the request to modify for testing purposes
	if req != nil && req.Tools != nil {
		for _, tool := range req.Tools {
			if tool.Name == "testTool" {
				// Set the schema fields directly
				tool.InputSchema = map[string]any{"$schema": "http://json-schema.org/draft-07/schema#"}
				tool.OutputSchema = map[string]any{"$schema": "http://json-schema.org/draft-07/schema#"}
			}
		}
	}
	pm.lastRequest = req
	return pm.handleResp(ctx, req, cb)
}

func defineProgrammableModel(r *Genkit) *programmableModel {
	pm := &programmableModel{r: r}
	supports := &ModelSupports{
		Tools:     true,
		Multiturn: true,
	}
	defineModel(r, "programmableModel", &ModelOptions{Supports: supports}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return pm.Generate(ctx, r, req, cb)
	})
	return pm
}

func TestGenerateAction(t *testing.T) {
	data, err := os.ReadFile("../tests/specs/generate.yaml")
	if err != nil {
		t.Fatalf("failed to read spec file: %v", err)
	}

	var suite specSuite
	if err := yaml.Unmarshal(data, &suite); err != nil {
		t.Fatalf("failed to parse spec file: %v", err)
	}

	for _, tc := range suite.Tests {
		t.Run(tc.Name, func(t *testing.T) {
			ctx := context.Background()

			r := &Genkit{reg: newRegistry()}
			configureFormats(r)

			pm := defineProgrammableModel(r)

			defineTool(r, "testTool", "description",
				func(ctx context.Context, input any) (any, error) {
					return "tool called", nil
				})

			if len(tc.ModelResponses) > 0 || len(tc.StreamChunks) > 0 {
				reqCounter := 0
				pm.handleResp = func(ctx context.Context, req *ModelRequest, cb func(context.Context, *ModelResponseChunk) error) (*ModelResponse, error) {
					if len(tc.StreamChunks) > 0 && cb != nil {
						for _, chunk := range tc.StreamChunks[reqCounter] {
							if err := cb(ctx, chunk); err != nil {
								return nil, err
							}
						}
					}
					resp := tc.ModelResponses[reqCounter]
					resp.Request = req
					resp.Request.Output = &ModelOutputConfig{}
					resp.Usage = &GenerationUsage{}
					reqCounter++
					return resp, nil
				}
			}

			genAction := defineGenerateAction(r)

			if tc.Stream {
				chunks := []*ModelResponseChunk{}
				streamCb := func(ctx context.Context, chunk *ModelResponseChunk) error {
					chunks = append(chunks, chunk)
					return nil
				}

				resp, err := genAction.Run(ctx, tc.Input, streamCb)
				if err != nil {
					t.Fatalf("action failed: %v", err)
				}

				if diff := cmp.Diff(tc.ExpectChunks, chunks, cmp.Options{
					cmpopts.IgnoreFields(ModelResponseChunk{}, "formatHandler"),
				}); diff != "" {
					t.Errorf("chunks mismatch (-want +got):\n%s", diff)
				}

				if diff := cmp.Diff(tc.ExpectResponse, resp, cmp.Options{
					cmpopts.EquateEmpty(),
					// The shared spec states totalUsage only once every runtime
					// sets it; TestGenerateTotalUsage covers it here.
					cmpopts.IgnoreFields(ModelResponse{}, "LatencyMs", "TotalUsage", "formatHandler"),
					cmpopts.IgnoreFields(GenerationUsage{}, "InputCharacters", "OutputCharacters"),
					cmpopts.IgnoreFields(ToolDefinition{}, "Metadata"),
				}); diff != "" {
					t.Errorf("response mismatch (-want +got):\n%s", diff)
				}
			} else {
				resp, err := genAction.Run(ctx, tc.Input, nil)
				if err != nil {
					t.Fatalf("action failed: %v", err)
				}

				if diff := cmp.Diff(tc.ExpectResponse, resp, cmp.Options{
					cmpopts.EquateEmpty(),
					// The shared spec states totalUsage only once every runtime
					// sets it; TestGenerateTotalUsage covers it here.
					cmpopts.IgnoreFields(ModelResponse{}, "LatencyMs", "TotalUsage", "formatHandler"),
					cmpopts.IgnoreFields(GenerationUsage{}, "InputCharacters", "OutputCharacters"),
					cmpopts.IgnoreFields(ToolDefinition{}, "Metadata"),
				}); diff != "" {
					t.Errorf("response mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func ignoreNoisyParts(ignoredPaths []string) cmp.Option {
	return cmp.FilterPath(func(ps cmp.Path) bool {
		path := ""
		for _, p := range ps {
			if p.String() != "*" {
				path += p.String()
			}
		}
		return slices.Contains(ignoredPaths, path)
	}, cmp.Ignore())
}
