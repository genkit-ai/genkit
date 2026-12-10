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
	"errors"
	"fmt"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/internal/genkittest"
	"genkit.dev/genkit/v2/tool"
	"github.com/google/go-cmp/cmp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestStreamingChunksHaveRoleAndIndex(t *testing.T) {
	t.Parallel()

	r := genkittest.MustInit(t)
	ctx := context.Background()

	convertTempTool := r.DefineTool("convertTemp", "converts temperature",
		func(ctx context.Context, input struct {
			From        string
			To          string
			Temperature float64
		},
		) (float64, error) {
			if input.From == "celsius" && input.To == "fahrenheit" {
				return input.Temperature*9/5 + 32, nil
			}
			return input.Temperature, nil
		},
	)

	toolModel := genkittest.DefineModelWithOptions(r, "test/toolModel", &genkit.ModelOptions{
		Label:    "echo",
		Supports: genkittest.DefaultSupports(),
	}, func(ctx context.Context, gr *genkit.ModelRequest, msc genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		hasToolResponse := false
		for _, msg := range gr.Messages {
			if msg.Role == genkit.RoleTool {
				hasToolResponse = true
				break
			}
		}

		if hasToolResponse {
			if msc != nil {
				msc(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("20 degrees Celsius is 68 degrees Fahrenheit.")},
				})
			}
			return &genkit.ModelResponse{
				Request: gr,
				Message: genkit.NewModelTextMessage("20 degrees Celsius is 68 degrees Fahrenheit."),
			}, nil
		}

		if msc != nil {
			msc(ctx, &genkit.ModelResponseChunk{
				Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
					Name: "convertTemp",
					Input: map[string]any{
						"From":        "celsius",
						"To":          "fahrenheit",
						"Temperature": 20.0,
					},
					Ref: "0",
				})},
			})
		}
		return &genkit.ModelResponse{
			Request: gr,
			Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
					Name: "convertTemp",
					Input: map[string]any{
						"From":        "celsius",
						"To":          "fahrenheit",
						"Temperature": 20.0,
					},
					Ref: "0",
				})},
			},
		}, nil
	})

	var chunks []*genkit.ModelResponseChunk
	_, err := r.Generate(ctx, genkit.WithModel(toolModel),
		genkit.WithMessages(genkit.NewUserTextMessage("convert 20 c to f")),
		genkit.WithTools(convertTempTool),
		genkit.WithStreaming(func(ctx context.Context, chunk *genkit.ModelResponseChunk) error {
			chunks = append(chunks, chunk)
			return nil
		}),
	)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	if len(chunks) < 2 {
		t.Fatalf("Expected at least 2 chunks, got %d", len(chunks))
	}

	for i, chunk := range chunks {
		if chunk.Role == "" {
			t.Errorf("Chunk %d: Role is empty", i)
		}
		t.Logf("Chunk %d: Role=%s, Index=%d", i, chunk.Role, chunk.Index)
	}

	if chunks[0].Role != genkit.RoleModel {
		t.Errorf("Expected first chunk to have role 'model', got %s", chunks[0].Role)
	}
	if chunks[0].Index != 0 {
		t.Errorf("Expected first chunk to have index 0, got %d", chunks[0].Index)
	}

	toolChunkFound := false
	for _, chunk := range chunks {
		if chunk.Role == genkit.RoleTool {
			toolChunkFound = true
			if chunk.Index != 1 {
				t.Errorf("Expected tool chunk to have index 1, got %d", chunk.Index)
			}
		}
	}
	if !toolChunkFound {
		t.Error("Expected to find at least one tool chunk")
	}
}

// streamingTestData holds test output structures
type streamingTestData struct {
	Name  string `json:"name"`
	Value int    `json:"value"`
}

func TestGenerateStream(t *testing.T) {
	r := genkittest.MustInit(t)

	t.Run("yields chunks then final response", func(t *testing.T) {
		chunkTexts := []string{"Hello", " ", "World"}
		chunkIndex := 0

		streamModel := genkittest.DefineModelWithOptions(r, "test/streamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				for _, text := range chunkTexts {
					cb(ctx, &genkit.ModelResponseChunk{
						Content: []*genkit.Part{genkit.NewTextPart(text)},
					})
				}
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("Hello World"),
			}, nil
		})

		var receivedChunks []*genkit.ModelResponseChunk
		var finalResponse *genkit.ModelResponse

		for val, err := range r.GenerateStream(context.Background(), genkit.WithModel(streamModel),
			genkit.WithPrompt("test streaming"),
		) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalResponse = val.Response
			} else {
				receivedChunks = append(receivedChunks, val.Chunk)
				chunkIndex++
			}
		}

		if len(receivedChunks) != len(chunkTexts) {
			t.Errorf("expected %d chunks, got %d", len(chunkTexts), len(receivedChunks))
		}

		for i, chunk := range receivedChunks {
			if chunk.Text() != chunkTexts[i] {
				t.Errorf("chunk %d: expected %q, got %q", i, chunkTexts[i], chunk.Text())
			}
		}

		if finalResponse == nil {
			t.Fatal("expected final response")
		}
		if finalResponse.Text() != "Hello World" {
			t.Errorf("expected final text %q, got %q", "Hello World", finalResponse.Text())
		}
	})

	t.Run("handles no streaming callback gracefully", func(t *testing.T) {
		noStreamModel := genkittest.DefineModelWithOptions(r, "test/noStreamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("response without streaming"),
			}, nil
		})

		var finalResponse *genkit.ModelResponse
		chunkCount := 0

		for val, err := range r.GenerateStream(context.Background(), genkit.WithModel(noStreamModel),
			genkit.WithPrompt("test no stream"),
		) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalResponse = val.Response
			} else {
				chunkCount++
			}
		}

		if chunkCount != 0 {
			t.Errorf("expected 0 chunks when model doesn't stream, got %d", chunkCount)
		}
		if finalResponse == nil {
			t.Fatal("expected final response")
		}
		if finalResponse.Text() != "response without streaming" {
			t.Errorf("expected text %q, got %q", "response without streaming", finalResponse.Text())
		}
	})

	t.Run("propagates generation errors", func(t *testing.T) {
		expectedErr := errors.New("generation failed")

		errorModel := genkittest.DefineModelWithOptions(r, "test/errorModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return nil, expectedErr
		})

		var receivedErr error
		for _, err := range r.GenerateStream(context.Background(), genkit.WithModel(errorModel),
			genkit.WithPrompt("test error"),
		) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Fatal("expected error to be propagated")
		}
		if !errors.Is(receivedErr, expectedErr) {
			t.Errorf("expected error %v, got %v", expectedErr, receivedErr)
		}
	})

	t.Run("context cancellation stops iteration", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		streamModel := genkittest.DefineModelWithOptions(r, "test/cancelModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				for i := 0; i < 100; i++ {
					err := cb(ctx, &genkit.ModelResponseChunk{
						Content: []*genkit.Part{genkit.NewTextPart("chunk")},
					})
					if err != nil {
						return nil, err
					}
				}
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("done"),
			}, nil
		})

		chunksReceived := 0
		var receivedErr error
		for val, err := range r.GenerateStream(ctx, genkit.WithModel(streamModel),
			genkit.WithPrompt("test cancel"),
		) {
			if err != nil {
				receivedErr = err
				break
			}
			if !val.Done {
				chunksReceived++
				if chunksReceived == 2 {
					cancel()
				}
			}
		}

		if chunksReceived < 2 {
			t.Errorf("expected at least 2 chunks before cancellation, got %d", chunksReceived)
		}
		if receivedErr == nil {
			t.Error("expected error from cancelled context")
		}
	})

	t.Run("should not yield after stop", func(t *testing.T) {
		streamModel := genkittest.DefineModelWithOptions(r, "test/breakStreamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn: true,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			for range 3 {
				if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("chunk")}}); err != nil {
					return nil, err
				}
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("done"),
			}, nil
		})

		for _, err := range r.GenerateStream(t.Context(), genkit.WithModel(streamModel)) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
}

func TestGenerateDataStream(t *testing.T) {
	r := genkittest.MustInit(t)

	t.Run("yields typed chunks and final output", func(t *testing.T) {
		streamModel := genkittest.DefineModelWithOptions(r, "test/typedStreamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart(`{"name":"partial","value":1}`)},
				})
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart(`{"name":"complete","value":42}`)},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewTextPart(`{"name":"final","value":42}`)},
				},
			}, nil
		})

		var chunks []streamingTestData
		var finalOutput streamingTestData
		var finalResponse *genkit.ModelResponse

		for val, err := range r.GenerateDataStream[streamingTestData](context.Background(), genkit.WithModel(streamModel),
			genkit.WithPrompt("test typed streaming"),
		) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalOutput = val.Output
				finalResponse = val.Response
			} else {
				chunks = append(chunks, val.Chunk)
			}
		}

		if len(chunks) < 1 {
			t.Errorf("expected at least 1 chunk, got %d", len(chunks))
		}

		if finalOutput.Name != "final" || finalOutput.Value != 42 {
			t.Errorf("expected final output {final, 42}, got %+v", finalOutput)
		}
		if finalResponse == nil {
			t.Fatal("expected final response")
		}
	})

	// A struct output type has no nil value, so a chunk with nothing to parse
	// yet must be skipped by what the parser reports, not by the value.
	t.Run("skips chunks with no output yet for a struct type", func(t *testing.T) {
		streamModel := genkittest.DefineModelWithOptions(r, "test/fencedStreamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true, Constrained: genkit.ConstrainedSupportAll},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("```json\n")}})
			cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(`{"name":"a","value":1}`)}})
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("```json\n" + `{"name":"a","value":1}` + "\n```"),
			}, nil
		})

		var chunks []streamingTestData
		for val, err := range r.GenerateDataStream[streamingTestData](context.Background(), genkit.WithModel(streamModel), genkit.WithPrompt("go")) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !val.Done {
				chunks = append(chunks, val.Chunk)
			}
		}
		want := []streamingTestData{{Name: "a", Value: 1}}
		if diff := cmp.Diff(want, chunks); diff != "" {
			t.Errorf("chunks mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("final output is correctly typed", func(t *testing.T) {
		streamModel := genkittest.DefineModelWithOptions(r, "test/finalTypedModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewTextPart(`{"name":"result","value":123}`)},
				},
			}, nil
		})

		var finalOutput streamingTestData
		var gotFinal bool

		for val, err := range r.GenerateDataStream[streamingTestData](context.Background(), genkit.WithModel(streamModel),
			genkit.WithPrompt("test final typed"),
		) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalOutput = val.Output
				gotFinal = true
			}
		}

		if !gotFinal {
			t.Fatal("expected to receive final output")
		}
		if finalOutput.Name != "result" || finalOutput.Value != 123 {
			t.Errorf("expected final output {result, 123}, got %+v", finalOutput)
		}
	})

	t.Run("automatically sets output type", func(t *testing.T) {
		var capturedRequest *genkit.ModelRequest

		streamModel := genkittest.DefineModelWithOptions(r, "test/autoOutputModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			capturedRequest = req
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewTextPart(`{"name":"test","value":1}`)},
				},
			}, nil
		})

		for range r.GenerateDataStream[streamingTestData](context.Background(), genkit.WithModel(streamModel),
			genkit.WithPrompt("test auto output type"),
		) {
		}

		if capturedRequest == nil {
			t.Fatal("expected request to be captured")
		}
		if capturedRequest.Output == nil || capturedRequest.Output.Schema == nil {
			t.Error("expected output schema to be set automatically")
		}
	})

	t.Run("handles tool interrupts", func(t *testing.T) {
		interruptTool := r.DefineTool("streamInterruptor", "always interrupts",
			func(ctx context.Context, input any) (any, error) {
				return nil, tool.Interrupt(ctx, map[string]any{
					"reason": "needs confirmation",
				})
			},
		)

		streamModel := genkittest.DefineModelWithOptions(r, "test/streamInterruptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Tools:       true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("thinking...")},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewToolRequestPart(&genkit.ToolRequest{
							Name:  "streamInterruptor",
							Input: nil,
						}),
					},
				},
			}, nil
		})

		var finalResponse *genkit.ModelResponse
		var gotError error

		for val, err := range r.GenerateDataStream[streamingTestData](context.Background(), genkit.WithModel(streamModel),
			genkit.WithPrompt("trigger interrupt"),
			genkit.WithTools(interruptTool),
		) {
			if err != nil {
				gotError = err
				break
			}
			if val.Done {
				finalResponse = val.Response
			}
		}

		if gotError != nil {
			t.Fatalf("unexpected error: %v", gotError)
		}
		if finalResponse == nil {
			t.Fatal("expected final response")
		}
		if finalResponse.FinishReason != "interrupted" {
			t.Errorf("expected finish reason 'interrupted', got %q", finalResponse.FinishReason)
		}
		if len(finalResponse.Interrupts()) != 1 {
			t.Errorf("expected 1 interrupt, got %d", len(finalResponse.Interrupts()))
		}
	})

	t.Run("handles returnToolRequests", func(t *testing.T) {
		greetTool := r.DefineTool("streamGreeter", "greets",
			func(ctx context.Context, input any) (any, error) {
				return "hello", nil
			},
		)

		streamModel := genkittest.DefineModelWithOptions(r, "test/streamReturnToolModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Tools:       true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{
						genkit.NewToolRequestPart(&genkit.ToolRequest{
							Name:  "streamGreeter",
							Input: map[string]any{"name": "world"},
						}),
					},
				},
			}, nil
		})

		var finalResponse *genkit.ModelResponse
		var gotError error

		for val, err := range r.GenerateDataStream[streamingTestData](context.Background(), genkit.WithModel(streamModel),
			genkit.WithPrompt("greet"),
			genkit.WithTools(greetTool),
			genkit.WithReturnToolRequests(true),
		) {
			if err != nil {
				gotError = err
				break
			}
			if val.Done {
				finalResponse = val.Response
			}
		}

		if gotError != nil {
			t.Fatalf("unexpected error: %v", gotError)
		}
		if finalResponse == nil {
			t.Fatal("expected final response")
		}
		if len(finalResponse.ToolRequests()) != 1 {
			t.Errorf("expected 1 tool request, got %d", len(finalResponse.ToolRequests()))
		}
	})

	t.Run("propagates chunk parsing errors", func(t *testing.T) {
		streamModel := genkittest.DefineModelWithOptions(r, "test/parseErrorModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("not valid json")},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("done"),
			}, nil
		})

		var receivedErr error
		for _, err := range r.GenerateDataStream[streamingTestData](context.Background(), genkit.WithModel(streamModel),
			genkit.WithPrompt("test parse error"),
		) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Error("expected parsing error to be propagated")
		}
	})

	t.Run("should not yield after stop", func(t *testing.T) {
		streamModel := genkittest.DefineModelWithOptions(r, "test/breakDataStreamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			for i := range 3 {
				if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(fmt.Sprintf(`{"name":"chunk","value":%d}`, i))}}); err != nil {
					return nil, err
				}
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewTextPart(`{"name":"done","value":4}`)},
				},
			}, nil
		})

		for _, err := range r.GenerateDataStream[streamingTestData](t.Context(), genkit.WithModel(streamModel)) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})

	t.Run("streams scalar roots and prose-prefixed objects", func(t *testing.T) {
		scalarStreamModel := func(name string, parts ...string) *genkit.Model {
			return genkittest.DefineModelWithOptions(r, name, &genkit.ModelOptions{
				Supports: &genkit.ModelSupports{Multiturn: true, Constrained: genkit.ConstrainedSupportAll},
			}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				for _, p := range parts {
					if cb != nil {
						cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(p)}})
					}
				}
				return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage(strings.Join(parts, ""))}, nil
			})
		}

		t.Run("int", func(t *testing.T) {
			chunks, final := collectStream[int](t, r, scalarStreamModel("test/streamInt", "4", "2"))
			if len(chunks) != 0 || final != 42 {
				t.Errorf("chunks = %v, final = %v; want no chunks and 42", chunks, final)
			}
		})
		t.Run("object after leading prose", func(t *testing.T) {
			model := scalarStreamModel("test/streamProseObject", "2", " results:\n", "```json\n{\"name\":\"a\",\"value\":1}\n```")
			_, final := collectStream[streamingTestData](t, r, model)
			if final.Name != "a" || final.Value != 1 {
				t.Errorf("final = %+v, want {a 1}", final)
			}
		})
		t.Run("bool", func(t *testing.T) {
			chunks, final := collectStream[bool](t, r, scalarStreamModel("test/streamBool", "tr", "ue"))
			if len(chunks) != 0 || !final {
				t.Errorf("chunks = %v, final = %v; want no chunks and true", chunks, final)
			}
		})
		t.Run("string", func(t *testing.T) {
			model := genkittest.DefineModelWithOptions(r, "test/streamString", &genkit.ModelOptions{
				Supports: &genkit.ModelSupports{Multiturn: true, Constrained: genkit.ConstrainedSupportAll},
			}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				for _, c := range []*genkit.ModelResponseChunk{
					{Content: []*genkit.Part{genkit.NewTextPart(`"hel`)}},
					{Content: []*genkit.Part{genkit.NewReasoningPart("thinking", "")}},
					{Content: []*genkit.Part{genkit.NewTextPart(`lo"`)}},
				} {
					if cb != nil {
						cb(ctx, c)
					}
				}
				return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage(`"hello"`)}, nil
			})
			chunks, final := collectStream[string](t, r, model)
			if len(chunks) != 0 || final != "hello" {
				t.Errorf("chunks = %q, final = %q; want no chunks and %q", chunks, final, "hello")
			}
		})
	})

	t.Run("streams string through format handler", func(t *testing.T) {
		t.Run("enum holds partial chunks back", func(t *testing.T) {
			model := genkittest.DefineModelWithOptions(r, "test/streamEnum", &genkit.ModelOptions{
				Supports: &genkit.ModelSupports{Multiturn: true, Constrained: genkit.ConstrainedSupportAll},
			}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				for _, p := range []string{"  R", "ED\n"} {
					if cb != nil {
						cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(p)}})
					}
				}
				return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("  RED\n")}, nil
			})
			var chunks []string
			var final string
			for val, err := range r.GenerateDataStream[string](context.Background(),
				genkit.WithModel(model),
				genkit.WithPrompt("go"),
				genkit.WithOutputEnums("RED", "BLUE"),
			) {
				if err != nil {
					t.Fatalf("GenerateDataStream error: %v", err)
				}
				if val.Done {
					final = val.Output
				} else {
					chunks = append(chunks, val.Chunk)
				}
			}
			if want := []string{"RED"}; !slices.Equal(chunks, want) || final != "RED" {
				t.Errorf("chunks = %q, final = %q; want %q and %q", chunks, final, want, "RED")
			}
		})

		t.Run("text format accumulates chunks", func(t *testing.T) {
			model := genkittest.DefineModelWithOptions(r, "test/streamTextFormat", &genkit.ModelOptions{
				Supports: &genkit.ModelSupports{Multiturn: true},
			}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				for _, p := range []string{"hel", "lo"} {
					if cb != nil {
						cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(p)}})
					}
				}
				return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("hello")}, nil
			})
			var chunks []string
			var final string
			for val, err := range r.GenerateDataStream[string](context.Background(),
				genkit.WithModel(model),
				genkit.WithPrompt("go"),
				genkit.WithOutputFormat(genkit.OutputFormatText),
			) {
				if err != nil {
					t.Fatalf("GenerateDataStream error: %v", err)
				}
				if val.Done {
					final = val.Output
				} else {
					chunks = append(chunks, val.Chunk)
				}
			}
			if want := []string{"hel", "hello"}; !slices.Equal(chunks, want) || final != "hello" {
				t.Errorf("chunks = %q, final = %q; want %q and %q", chunks, final, want, "hello")
			}
		})
	})

	t.Run("skips jsonl chunks without a line", func(t *testing.T) {
		type item struct {
			A int `json:"a"`
		}
		chunks := []*genkit.ModelResponseChunk{
			{Content: []*genkit.Part{genkit.NewTextPart("")}},
			{Content: []*genkit.Part{genkit.NewTextPart("{\"a\":1}\n")}},
			{Content: []*genkit.Part{genkit.NewTextPart("")}},
			{Content: []*genkit.Part{genkit.NewReasoningPart("thinking", "")}},
		}
		model := genkittest.DefineModelWithOptions(r, "test/streamJSONL", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true, Constrained: genkit.ConstrainedSupportAll},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			for _, c := range chunks {
				if cb != nil {
					cb(ctx, c)
				}
			}
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("{\"a\":1}\n")}, nil
		})

		var got [][]item
		for val, err := range r.GenerateDataStream[[]item](context.Background(), genkit.WithModel(model), genkit.WithPrompt("go"), genkit.WithOutputFormat(genkit.OutputFormatJSONL)) {
			if err != nil {
				t.Fatalf("GenerateDataStream error: %v", err)
			}
			if !val.Done {
				got = append(got, val.Chunk)
			}
		}
		if len(got) != 1 || len(got[0]) != 1 || got[0][0].A != 1 {
			t.Errorf("chunks = %+v, want only [[{A:1}]]", got)
		}
	})
}

func collectStream[Out any](t *testing.T, r *genkit.Genkit, model *genkit.Model) ([]Out, Out) {
	t.Helper()
	var chunks []Out
	var final Out
	for val, err := range r.GenerateDataStream[Out](context.Background(), genkit.WithModel(model), genkit.WithPrompt("go")) {
		if err != nil {
			t.Fatalf("GenerateDataStream error: %v", err)
		}
		if val.Done {
			final = val.Output
		} else {
			chunks = append(chunks, val.Chunk)
		}
	}
	return chunks, final
}

// TestGenerateStreamChainsUserCallback verifies that the stream-returning
// wrappers chain a caller-supplied WithStreaming callback with their internal
// iterator callback instead of displacing it: both must see every chunk.
func TestGenerateStreamChainsUserCallback(t *testing.T) {
	r := newTestRegistry(t)

	model := defineFakeModel(t, r, fakeModelConfig{
		name: "test/chunkedModel",
		handler: func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("one")}}); err != nil {
					return nil, err
				}
				if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("two")}}); err != nil {
					return nil, err
				}
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("onetwo"),
			}, nil
		},
	})

	var userChunks []string
	userCB := func(ctx context.Context, chunk *genkit.ModelResponseChunk) error {
		userChunks = append(userChunks, chunk.Text())
		return nil
	}

	var iterChunks []string
	for v, err := range r.GenerateStream(context.Background(), genkit.WithModel(model),
		genkit.WithPrompt("count"),
		genkit.WithStreaming(userCB),
	) {
		if err != nil {
			t.Fatalf("GenerateStream error: %v", err)
		}
		if v.Done {
			break
		}
		iterChunks = append(iterChunks, v.Chunk.Text())
	}

	want := []string{"one", "two"}
	assertEqual(t, userChunks, want)
	assertEqual(t, iterChunks, want)
}

// TestGenerateDataStreamBlockedAfterChunks covers the path the one-shot tests
// miss: a model that streams output and only then reports a block. Chunks are
// parsed as they arrive, before any finish reason exists, so the caller can see
// a populated chunk for a generation that is ultimately refused. The contract
// is that the terminal value settles it, and here that means the refusal
// surfaces as an error rather than as a zeroed Output the caller reads as an
// empty answer.
func TestGenerateDataStreamBlockedAfterChunks(t *testing.T) {
	r := genkittest.MustInit(t)

	type Report struct {
		Title string `json:"title"`
	}

	tests := []struct {
		name      string
		streamed  string
		wantChunk *Report
	}{
		{
			// Partial structured output arrives, then the block lands.
			name:      "partial json then blocked",
			streamed:  `{"title":"partial`,
			wantChunk: &Report{Title: "partial"},
		},
		{
			// A refusal streamed as prose parses to nothing useful, which must
			// not be mistaken for a stream failure: the finish reason still has
			// to reach the caller.
			name:     "prose then blocked",
			streamed: "I cannot help with that request.",
		},
	}

	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := genkittest.DefineModelWithOptions(r, fmt.Sprintf("test/streamBlocked-%d", i), &genkit.ModelOptions{Supports: genkittest.DefaultSupports()},
				func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
					if cb != nil {
						if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(tt.streamed)}}); err != nil {
							return nil, err
						}
					}
					return &genkit.ModelResponse{
						Request:       req,
						FinishReason:  genkit.FinishReasonBlocked,
						FinishMessage: "blocked by safety settings",
						Message:       genkit.NewModelTextMessage(tt.streamed),
					}, nil
				})

			var (
				chunks []Report
				gotErr error
				done   bool
			)
			for v, err := range r.GenerateDataStream[Report](context.Background(), genkit.WithModel(model), genkit.WithPrompt("please respond")) {
				if err != nil {
					gotErr = err
					break
				}
				if v.Done {
					done = true
					continue
				}
				chunks = append(chunks, v.Chunk)
			}

			if !errors.Is(gotErr, genkit.ErrGenerationBlocked) {
				t.Fatalf("stream err = %v, want %v", gotErr, genkit.ErrGenerationBlocked)
			}
			if !strings.Contains(gotErr.Error(), "blocked by safety settings") {
				t.Errorf("stream err = %v, want it to carry the finish message", gotErr)
			}
			if done {
				t.Error("stream yielded a done value for a refused generation")
			}
			if tt.wantChunk != nil {
				// Documenting the provisional chunk rather than asserting it
				// away: it is why the terminal value has to be authoritative.
				if len(chunks) == 0 || chunks[len(chunks)-1] != *tt.wantChunk {
					t.Errorf("chunks = %+v, want the last to be %+v", chunks, *tt.wantChunk)
				}
			}
		})
	}
}

func TestGenerateNoGoroutineLeak(t *testing.T) {
	r := genkittest.MustInit(t)

	done := make(chan struct{})

	slowTool := r.DefineTool("slow", "slow",
		func(context.Context, any) (any, error) {
			<-done
			return nil, nil
		},
	)

	failTool := r.DefineTool("fail", "fail",
		func(ctx context.Context, _ any) (any, error) {
			return nil, tool.Fail(ctx, errors.New("boom"))
		},
	)

	testModel := genkittest.DefineModelWithOptions(r, "test/testModel", &genkit.ModelOptions{
		Supports: &genkit.ModelSupports{
			Multiturn: true,
			Tools:     true,
		},
	}, func(_ context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return &genkit.ModelResponse{
			Request: req,
			Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "slow", Input: map[string]any{}, Ref: "a"}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "slow", Input: map[string]any{}, Ref: "b"}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "slow", Input: map[string]any{}, Ref: "c"}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "fail", Input: map[string]any{}, Ref: "d"}),
				},
			},
		}, nil
	})

	before := runtime.NumGoroutine()

	if _, err := r.Generate(t.Context(), genkit.WithModel(testModel),
		genkit.WithTools(slowTool, failTool),
	); err == nil {
		t.Fatal("expected tool error")
	}

	close(done)

	for i := 0; i < 100; i++ {
		if runtime.NumGoroutine() <= before {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}

	t.Fatalf("goroutines leaked: %d", runtime.NumGoroutine()-before)
}

func TestNewPartialToolResponsePart(t *testing.T) {
	p := genkit.NewPartialToolResponsePart(&genkit.ToolResponse{Name: "t", Output: map[string]any{"progress": 50}})
	if !p.IsToolResponse() {
		t.Fatal("partial part must be a tool response")
	}
	if !p.ToolResponse.IsPartial() {
		t.Error("NewPartialToolResponsePart must be marked partial")
	}
	if genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "t"}).ToolResponse.IsPartial() {
		t.Error("a plain tool response must not be partial")
	}
	if genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "t"}).ToolResponse.IsPartial() {
		t.Error("a tool request must not have a partial tool response")
	}
	if (*genkit.ToolResponse)(nil).IsPartial() {
		t.Error("nil tool response must not be partial")
	}
}

func TestModelResponseChunk_ToolResponses(t *testing.T) {
	partial := genkit.NewPartialToolResponsePart(&genkit.ToolResponse{Name: "t", Output: "progress"})
	final := genkit.NewToolResponsePart(&genkit.ToolResponse{Name: "t", Output: "done"})
	chunk := &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("hi"), partial, final}}

	got := chunk.ToolResponses()
	if len(got) != 2 {
		t.Fatalf("ToolResponses() len = %d, want 2", len(got))
	}
	if !got[0].ToolResponse.IsPartial() {
		t.Error("first tool response should be the streamed partial")
	}
	if got[1].ToolResponse.IsPartial() {
		t.Error("second tool response should be the final (non-partial) result")
	}

	if got := (*genkit.ModelResponseChunk)(nil).ToolResponses(); len(got) != 0 {
		t.Errorf("nil chunk ToolResponses() = %v, want empty", got)
	}
}

func TestModelResponseChunk_TextIgnoresNonTextParts(t *testing.T) {
	// A lone non-text part (here reasoning) must not leak into Text(); the old
	// single-part fast path returned Content[0].Text regardless of kind.
	if got := (&genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewReasoningPart("thinking", "")}}).Text(); got != "" {
		t.Errorf("Text() with a single reasoning part = %q, want empty", got)
	}
	// Text and data parts concatenate; other kinds are skipped.
	mixed := &genkit.ModelResponseChunk{Content: []*genkit.Part{
		genkit.NewTextPart("a"),
		genkit.NewReasoningPart("ignore", ""),
		genkit.NewTextPart("b"),
	}}
	if got := mixed.Text(); got != "ab" {
		t.Errorf("Text() = %q, want %q", got, "ab")
	}
	if got := (*genkit.ModelResponseChunk)(nil).Text(); got != "" {
		t.Errorf("nil chunk Text() = %q, want empty", got)
	}
}

func TestGenerateDataStream_NoEmptyChunks(t *testing.T) {
	t.Run("array format skips empty chunks for strings", func(t *testing.T) {
		r := genkittest.MustInit(t)
		strModel := genkittest.DefineScriptModel(t, r, "test/arr-str", genkittest.Turn{
			Text:   `["alpha", "beta"]`,
			Chunks: []string{`[`, `"al`, `pha"`, `, "be`, `ta"`, `]`},
		})

		var chunks [][]string
		var final []string
		for v, err := range r.GenerateDataStream[[]string](t.Context(),
			genkit.WithModel(strModel.Model),
			genkit.WithPrompt("list"),
			genkit.WithOutputFormat(genkit.OutputFormatArray),
		) {
			if err != nil {
				t.Fatalf("GenerateDataStream error: %v", err)
			}
			if v.Done {
				final = v.Output
				continue
			}
			if len(v.Chunk) == 0 {
				t.Error("received empty array chunk")
			}
			chunks = append(chunks, v.Chunk)
		}
		if diff := cmp.Diff([][]string{{"alpha"}, {"beta"}}, chunks); diff != "" {
			t.Errorf("chunks mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"alpha", "beta"}, final); diff != "" {
			t.Errorf("final mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("jsonl format skips empty chunks", func(t *testing.T) {
		type item struct {
			ID int `json:"id"`
		}
		r := genkittest.MustInit(t)
		m := genkittest.DefineScriptModel(t, r, "test/jsonl-stream", genkittest.Turn{
			Text:   "{\"id\":1}\n{\"id\":2}",
			Chunks: []string{`{"id":`, `1}`, "\n", `{"id":`, `2}`},
		})

		var chunks [][]item
		for v, err := range r.GenerateDataStream[[]item](t.Context(),
			genkit.WithModel(m.Model),
			genkit.WithPrompt("list"),
			genkit.WithOutputFormat(genkit.OutputFormatJSONL),
		) {
			if err != nil {
				t.Fatalf("GenerateDataStream error: %v", err)
			}
			if v.Done {
				continue
			}
			if len(v.Chunk) == 0 {
				t.Error("received empty jsonl chunk")
			}
			chunks = append(chunks, v.Chunk)
		}
		if diff := cmp.Diff([][]item{{{ID: 1}}, {{ID: 2}}}, chunks); diff != "" {
			t.Errorf("chunks mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("enum format skips partial chunks", func(t *testing.T) {
		type color string
		r := genkittest.MustInit(t)
		m := genkittest.DefineScriptModel(t, r, "test/enum-stream", genkittest.Turn{
			Text:   "green",
			Chunks: []string{"gr", "ee", "n"},
		})

		var chunks []color
		var final color
		for v, err := range r.GenerateDataStream[color](t.Context(),
			genkit.WithModel(m.Model),
			genkit.WithPrompt("pick"),
			genkit.WithOutputEnums(color("red"), color("green"), color("blue")),
		) {
			if err != nil {
				t.Fatalf("GenerateDataStream error: %v", err)
			}
			if v.Done {
				final = v.Output
				continue
			}
			if v.Chunk == "" {
				t.Error("received empty enum chunk")
			}
			chunks = append(chunks, v.Chunk)
		}
		if diff := cmp.Diff([]color{"green"}, chunks); diff != "" {
			t.Errorf("chunks mismatch (-want +got):\n%s", diff)
		}
		if final != "green" {
			t.Errorf("final = %q, want green", final)
		}
	})
}

func TestToolConcurrencyAndSiblingCancellation(t *testing.T) {
	t.Run("WithMaxToolConcurrency(1) runs tools sequentially in request order", func(t *testing.T) {
		r := genkittest.MustInit(t)
		var mu sync.Mutex
		var active, maxActive int
		var order []string

		step := r.DefineTool("step", "records order", func(_ context.Context, in struct {
			ID string `json:"id"`
		}) (string, error) {
			mu.Lock()
			active++
			if active > maxActive {
				maxActive = active
			}
			order = append(order, "start:"+in.ID)
			mu.Unlock()

			time.Sleep(15 * time.Millisecond)

			mu.Lock()
			order = append(order, "end:"+in.ID)
			active--
			mu.Unlock()
			return in.ID, nil
		})

		sm := genkittest.DefineScriptModel(t, r, "test/seq-tools",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "step", Ref: "1", Input: map[string]any{"id": "a"}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "step", Ref: "2", Input: map[string]any{"id": "b"}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "step", Ref: "3", Input: map[string]any{"id": "c"}}),
				},
			}},
			genkittest.Turn{Text: "done"},
		)

		resp, err := r.Generate(t.Context(),
			genkit.WithModel(sm.Model),
			genkit.WithTools(step),
			genkit.WithPrompt("go"),
			genkit.WithMaxToolConcurrency(1),
		)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if resp.Text() != "done" {
			t.Fatalf("Text() = %q, want done", resp.Text())
		}
		if maxActive != 1 {
			t.Errorf("maxActive = %d, want 1", maxActive)
		}
		want := []string{"start:a", "end:a", "start:b", "end:b", "start:c", "end:c"}
		if diff := cmp.Diff(want, order); diff != "" {
			t.Errorf("order mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("WithMaxToolConcurrency bounds parallel tool calls", func(t *testing.T) {
		r := genkittest.MustInit(t)
		var current, peak atomic.Int32

		work := r.DefineTool("work", "does work", func(_ context.Context, _ struct{}) (string, error) {
			n := current.Add(1)
			for {
				p := peak.Load()
				if n <= p || peak.CompareAndSwap(p, n) {
					break
				}
			}
			time.Sleep(25 * time.Millisecond)
			current.Add(-1)
			return "ok", nil
		})

		sm := genkittest.DefineScriptModel(t, r, "test/bounded-tools",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "work", Ref: "1", Input: map[string]any{}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "work", Ref: "2", Input: map[string]any{}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "work", Ref: "3", Input: map[string]any{}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "work", Ref: "4", Input: map[string]any{}}),
				},
			}},
			genkittest.Turn{Text: "done"},
		)

		if _, err := r.Generate(t.Context(),
			genkit.WithModel(sm.Model),
			genkit.WithTools(work),
			genkit.WithPrompt("go"),
			genkit.WithMaxToolConcurrency(2),
		); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if peak.Load() > 2 {
			t.Errorf("peak concurrency = %d, want <= 2", peak.Load())
		}
	})

	t.Run("hard failure cancels sibling context and skips queued tools", func(t *testing.T) {
		r := genkittest.MustInit(t)
		siblingStarted := make(chan struct{})
		siblingCancelled := make(chan struct{})
		var queuedRan atomic.Bool

		slow := r.DefineTool("slow", "blocks until cancelled", func(ctx context.Context, _ struct{}) (string, error) {
			close(siblingStarted)
			<-ctx.Done()
			close(siblingCancelled)
			return "", ctx.Err()
		})
		hardFail := r.DefineTool("hardFail", "hard fails", func(ctx context.Context, _ struct{}) (string, error) {
			<-siblingStarted
			return "", tool.Fail(ctx, errors.New("fatal boom"))
		})
		queued := r.DefineTool("queued", "must not run", func(ctx context.Context, _ struct{}) (string, error) {
			queuedRan.Store(true)
			return "ran", nil
		})

		sm := genkittest.DefineScriptModel(t, r, "test/hard-fail-cancel",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "slow", Ref: "1", Input: map[string]any{}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "hardFail", Ref: "2", Input: map[string]any{}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "queued", Ref: "3", Input: map[string]any{}}),
				},
			}},
		)

		_, err := r.Generate(t.Context(),
			genkit.WithModel(sm.Model),
			genkit.WithTools(slow, hardFail, queued),
			genkit.WithPrompt("go"),
			genkit.WithMaxToolConcurrency(2),
		)
		if !errors.Is(err, genkit.ErrToolFailed) || !strings.Contains(err.Error(), "fatal boom") {
			t.Fatalf("Generate err = %v, want ErrToolFailed with fatal boom", err)
		}

		select {
		case <-siblingCancelled:
		case <-time.After(2 * time.Second):
			t.Fatal("sibling goroutine context was not cancelled on hard failure")
		}
		if queuedRan.Load() {
			t.Error("queued tool ran despite earlier hard failure")
		}
	})

	t.Run("soft tool error does not cancel sibling goroutines", func(t *testing.T) {
		r := genkittest.MustInit(t)
		softDone := make(chan struct{})
		var siblingCancelled atomic.Bool

		softErr := r.DefineTool("softErr", "returns soft error", func(ctx context.Context, _ struct{}) (string, error) {
			defer close(softDone)
			return "", errors.New("recoverable error")
		})
		sibling := r.DefineTool("sibling", "waits after soft error", func(ctx context.Context, _ struct{}) (string, error) {
			<-softDone
			select {
			case <-ctx.Done():
				siblingCancelled.Store(true)
				return "", ctx.Err()
			case <-time.After(25 * time.Millisecond):
				return "sibling-ok", nil
			}
		})

		sm := genkittest.DefineScriptModel(t, r, "test/soft-no-cancel",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "softErr", Ref: "1", Input: map[string]any{}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "sibling", Ref: "2", Input: map[string]any{}}),
				},
			}},
			genkittest.Turn{Text: "recovered"},
		)

		resp, err := r.Generate(t.Context(),
			genkit.WithModel(sm.Model),
			genkit.WithTools(softErr, sibling),
			genkit.WithPrompt("go"),
		)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if resp.Text() != "recovered" {
			t.Errorf("Text() = %q, want recovered", resp.Text())
		}
		if siblingCancelled.Load() {
			t.Error("sibling context was cancelled by a soft tool error")
		}
	})

	t.Run("WithMaxToolConcurrency(1) bounds resumed tools in request order", func(t *testing.T) {
		r := genkittest.MustInit(t)
		type stepIn struct {
			ID string `json:"id"`
		}
		type confirm struct {
			OK bool `json:"ok"`
		}

		var mu sync.Mutex
		var active, maxActive int
		var order []string

		gate := r.DefineResumableTool[stepIn, string, confirm]("gate", "pauses then runs",
			func(callCtx context.Context, in stepIn, c *confirm) (string, error) {
				if c == nil {
					return "", tool.Interrupt(callCtx, nil)
				}
				mu.Lock()
				active++
				if active > maxActive {
					maxActive = active
				}
				order = append(order, "start:"+in.ID)
				mu.Unlock()

				time.Sleep(15 * time.Millisecond)

				mu.Lock()
				order = append(order, "end:"+in.ID)
				active--
				mu.Unlock()
				return in.ID, nil
			},
		)

		sm := genkittest.DefineScriptModel(t, r, "test/seq-resume",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "gate", Ref: "1", Input: map[string]any{"id": "a"}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "gate", Ref: "2", Input: map[string]any{"id": "b"}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "gate", Ref: "3", Input: map[string]any{"id": "c"}}),
				},
			}},
			genkittest.Turn{Text: "done"},
		)

		first, err := r.Generate(t.Context(),
			genkit.WithModel(sm.Model),
			genkit.WithTools(gate),
			genkit.WithPrompt("go"),
		)
		if err != nil {
			t.Fatalf("Generate(initial): %v", err)
		}
		var resumeParts []*genkit.Part
		for _, p := range first.Interrupts() {
			call, ok := gate.Interrupted(p)
			if !ok {
				t.Fatalf("Interrupted did not claim %+v", p)
			}
			resumeParts = append(resumeParts, call.Restart(confirm{OK: true}))
		}

		resp, err := r.Generate(t.Context(),
			genkit.WithModel(sm.Model),
			genkit.WithTools(gate),
			genkit.WithMessages(first.History()...),
			genkit.WithResume(resumeParts...),
			genkit.WithMaxToolConcurrency(1),
		)
		if err != nil {
			t.Fatalf("Generate(resume): %v", err)
		}
		if resp.Text() != "done" {
			t.Fatalf("Text() = %q, want done", resp.Text())
		}
		if maxActive != 1 {
			t.Errorf("maxActive = %d, want 1", maxActive)
		}
		want := []string{"start:a", "end:a", "start:b", "end:b", "start:c", "end:c"}
		if diff := cmp.Diff(want, order); diff != "" {
			t.Errorf("resume order mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("bounded resume stops launching queued tools on context cancellation", func(t *testing.T) {
		r := genkittest.MustInit(t)
		type stepIn struct {
			ID string `json:"id"`
		}
		type confirm struct {
			OK bool `json:"ok"`
		}

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		var secondRan atomic.Bool
		gate := r.DefineResumableTool[stepIn, string, confirm]("cancelGate", "pauses then cancels",
			func(callCtx context.Context, in stepIn, c *confirm) (string, error) {
				if c == nil {
					return "", tool.Interrupt(callCtx, nil)
				}
				if in.ID == "a" {
					cancel()
					return "", callCtx.Err()
				}
				secondRan.Store(true)
				return in.ID, nil
			},
		)

		sm := genkittest.DefineScriptModel(t, r, "test/cancel-resume",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "cancelGate", Ref: "1", Input: map[string]any{"id": "a"}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "cancelGate", Ref: "2", Input: map[string]any{"id": "b"}}),
				},
			}},
		)

		first, err := r.Generate(t.Context(),
			genkit.WithModel(sm.Model),
			genkit.WithTools(gate),
			genkit.WithPrompt("go"),
		)
		if err != nil {
			t.Fatalf("Generate(initial): %v", err)
		}
		var resumeParts []*genkit.Part
		for _, p := range first.Interrupts() {
			call, ok := gate.Interrupted(p)
			if !ok {
				t.Fatalf("Interrupted did not claim %+v", p)
			}
			resumeParts = append(resumeParts, call.Restart(confirm{OK: true}))
		}

		_, err = r.Generate(ctx,
			genkit.WithModel(sm.Model),
			genkit.WithTools(gate),
			genkit.WithMessages(first.History()...),
			genkit.WithResume(resumeParts...),
			genkit.WithMaxToolConcurrency(1),
		)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Generate(resume) err = %v, want context.Canceled", err)
		}
		if secondRan.Load() {
			t.Error("second resumed tool ran after context cancellation")
		}
	})

	t.Run("mid-round cancellation attributes error to the first unlaunched tool", func(t *testing.T) {
		r := genkittest.MustInit(t)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		var secondRan atomic.Bool
		firstTool := r.DefineTool("firstTool", "succeeds and cancels ctx", func(context.Context, struct{}) (string, error) {
			cancel()
			return "ok", nil
		})
		secondTool := r.DefineTool("secondTool", "should not run", func(context.Context, struct{}) (string, error) {
			secondRan.Store(true)
			return "ok", nil
		})

		sm := genkittest.DefineScriptModel(t, r, "test/mid-round-cancel",
			genkittest.Turn{Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "firstTool", Ref: "1", Input: map[string]any{}}),
					genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "secondTool", Ref: "2", Input: map[string]any{}}),
				},
			}},
		)

		_, err := r.Generate(ctx,
			genkit.WithModel(sm.Model),
			genkit.WithTools(firstTool, secondTool),
			genkit.WithMaxToolConcurrency(1),
			genkit.WithPrompt("go"),
		)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Generate err = %v, want context.Canceled", err)
		}
		if !strings.Contains(err.Error(), "secondTool") {
			t.Errorf("Generate err = %v, want attribution to unlaunched secondTool", err)
		}
		if secondRan.Load() {
			t.Error("secondTool ran after context cancellation")
		}
	})
}
