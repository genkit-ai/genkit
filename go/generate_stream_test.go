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
	"errors"
	"fmt"
	"github.com/google/go-cmp/cmp"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestStreamingChunksHaveRoleAndIndex(t *testing.T) {
	t.Parallel()

	r := childRegistry(t)
	ctx := context.Background()

	convertTempTool := defineTool(r, "convertTemp", "converts temperature",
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

	toolModel := defineModel(r, "test/toolModel", &metadata, func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
		hasToolResponse := false
		for _, msg := range gr.Messages {
			if msg.Role == RoleTool {
				hasToolResponse = true
				break
			}
		}

		if hasToolResponse {
			if msc != nil {
				msc(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("20 degrees Celsius is 68 degrees Fahrenheit.")},
				})
			}
			return &ModelResponse{
				Request: gr,
				Message: NewModelTextMessage("20 degrees Celsius is 68 degrees Fahrenheit."),
			}, nil
		}

		if msc != nil {
			msc(ctx, &ModelResponseChunk{
				Content: []*Part{NewToolRequestPart(&ToolRequest{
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
		return &ModelResponse{
			Request: gr,
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{NewToolRequestPart(&ToolRequest{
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

	var chunks []*ModelResponseChunk
	_, err := Generate(ctx, r,
		WithModel(toolModel),
		WithMessages(NewUserTextMessage("convert 20 c to f")),
		WithTools(convertTempTool),
		WithStreaming(func(ctx context.Context, chunk *ModelResponseChunk) error {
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

	if chunks[0].Role != RoleModel {
		t.Errorf("Expected first chunk to have role 'model', got %s", chunks[0].Role)
	}
	if chunks[0].Index != 0 {
		t.Errorf("Expected first chunk to have index 0, got %d", chunks[0].Index)
	}

	toolChunkFound := false
	for _, chunk := range chunks {
		if chunk.Role == RoleTool {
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
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	t.Run("yields chunks then final response", func(t *testing.T) {
		chunkTexts := []string{"Hello", " ", "World"}
		chunkIndex := 0

		streamModel := defineModel(r, "test/streamModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				for _, text := range chunkTexts {
					cb(ctx, &ModelResponseChunk{
						Content: []*Part{NewTextPart(text)},
					})
				}
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("Hello World"),
			}, nil
		})

		var receivedChunks []*ModelResponseChunk
		var finalResponse *ModelResponse

		for val, err := range GenerateStream(context.Background(), r,
			WithModel(streamModel),
			WithPrompt("test streaming"),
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
		noStreamModel := defineModel(r, "test/noStreamModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("response without streaming"),
			}, nil
		})

		var finalResponse *ModelResponse
		chunkCount := 0

		for val, err := range GenerateStream(context.Background(), r,
			WithModel(noStreamModel),
			WithPrompt("test no stream"),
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

		errorModel := defineModel(r, "test/errorModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return nil, expectedErr
		})

		var receivedErr error
		for _, err := range GenerateStream(context.Background(), r,
			WithModel(errorModel),
			WithPrompt("test error"),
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

		streamModel := defineModel(r, "test/cancelModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				for i := 0; i < 100; i++ {
					err := cb(ctx, &ModelResponseChunk{
						Content: []*Part{NewTextPart("chunk")},
					})
					if err != nil {
						return nil, err
					}
				}
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("done"),
			}, nil
		})

		chunksReceived := 0
		var receivedErr error
		for val, err := range GenerateStream(ctx, r,
			WithModel(streamModel),
			WithPrompt("test cancel"),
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
		streamModel := defineModel(r, "test/breakStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn: true,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for range 3 {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("chunk")}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("done"),
			}, nil
		})

		for _, err := range GenerateStream(t.Context(), r, WithModel(streamModel)) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
}

func TestGenerateDataStream(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	t.Run("yields typed chunks and final output", func(t *testing.T) {
		streamModel := defineModel(r, "test/typedStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"name":"partial","value":1}`)},
				})
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"name":"complete","value":42}`)},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"name":"final","value":42}`)},
				},
			}, nil
		})

		var chunks []streamingTestData
		var finalOutput streamingTestData
		var finalResponse *ModelResponse

		for val, err := range GenerateDataStream[streamingTestData](context.Background(), r,
			WithModel(streamModel),
			WithPrompt("test typed streaming"),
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
		streamModel := defineModel(r, "test/fencedStreamModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true, Constrained: ConstrainedSupportAll},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("```json\n")}})
			cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart(`{"name":"a","value":1}`)}})
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("```json\n" + `{"name":"a","value":1}` + "\n```"),
			}, nil
		})

		var chunks []streamingTestData
		for val, err := range GenerateDataStream[streamingTestData](context.Background(), r,
			WithModel(streamModel), WithPrompt("go"),
		) {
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
		streamModel := defineModel(r, "test/finalTypedModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"name":"result","value":123}`)},
				},
			}, nil
		})

		var finalOutput streamingTestData
		var gotFinal bool

		for val, err := range GenerateDataStream[streamingTestData](context.Background(), r,
			WithModel(streamModel),
			WithPrompt("test final typed"),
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
		var capturedRequest *ModelRequest

		streamModel := defineModel(r, "test/autoOutputModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedRequest = req
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"name":"test","value":1}`)},
				},
			}, nil
		})

		for range GenerateDataStream[streamingTestData](context.Background(), r,
			WithModel(streamModel),
			WithPrompt("test auto output type"),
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
		interruptTool := defineTool(r, "streamInterruptor", "always interrupts",
			func(ctx context.Context, input any) (any, error) {
				return nil, interruptErr(map[string]any{
					"reason": "needs confirmation",
				})
			},
		)

		streamModel := defineModel(r, "test/streamInterruptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Tools:       true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("thinking...")},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{
							Name:  "streamInterruptor",
							Input: nil,
						}),
					},
				},
			}, nil
		})

		var finalResponse *ModelResponse
		var gotError error

		for val, err := range GenerateDataStream[streamingTestData](context.Background(), r,
			WithModel(streamModel),
			WithPrompt("trigger interrupt"),
			WithTools(interruptTool),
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
		greetTool := defineTool(r, "streamGreeter", "greets",
			func(ctx context.Context, input any) (any, error) {
				return "hello", nil
			},
		)

		streamModel := defineModel(r, "test/streamReturnToolModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Tools:       true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{
							Name:  "streamGreeter",
							Input: map[string]any{"name": "world"},
						}),
					},
				},
			}, nil
		})

		var finalResponse *ModelResponse
		var gotError error

		for val, err := range GenerateDataStream[streamingTestData](context.Background(), r,
			WithModel(streamModel),
			WithPrompt("greet"),
			WithTools(greetTool),
			WithReturnToolRequests(true),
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
		streamModel := defineModel(r, "test/parseErrorModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("not valid json")},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("done"),
			}, nil
		})

		var receivedErr error
		for _, err := range GenerateDataStream[streamingTestData](context.Background(), r,
			WithModel(streamModel),
			WithPrompt("test parse error"),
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
		streamModel := defineModel(r, "test/breakDataStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for i := range 3 {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewJSONPart(fmt.Sprintf(`{"name":"chunk","value":%d}`, i))}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"name":"done","value":4}`)},
				},
			}, nil
		})

		for _, err := range GenerateDataStream[streamingTestData](t.Context(), r, WithModel(streamModel)) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
}

// TestGenerateStreamChainsUserCallback verifies that the stream-returning
// wrappers chain a caller-supplied WithStreaming callback with their internal
// iterator callback instead of displacing it: both must see every chunk.
func TestGenerateStreamChainsUserCallback(t *testing.T) {
	r := newTestRegistry(t)

	model := defineFakeModel(t, r, fakeModelConfig{
		name: "test/chunkedModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("one")}}); err != nil {
					return nil, err
				}
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("two")}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("onetwo"),
			}, nil
		},
	})

	var userChunks []string
	userCB := func(ctx context.Context, chunk *ModelResponseChunk) error {
		userChunks = append(userChunks, chunk.Text())
		return nil
	}

	var iterChunks []string
	for v, err := range GenerateStream(context.Background(), r,
		WithModel(model),
		WithPrompt("count"),
		WithStreaming(userCB),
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
	r := childRegistry(t)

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
			model := defineModel(r, fmt.Sprintf("test/streamBlocked-%d", i), &ModelOptions{Supports: defaultModelSupports()},
				func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
					if cb != nil {
						if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart(tt.streamed)}}); err != nil {
							return nil, err
						}
					}
					return &ModelResponse{
						Request:       req,
						FinishReason:  FinishReasonBlocked,
						FinishMessage: "blocked by safety settings",
						Message:       NewModelTextMessage(tt.streamed),
					}, nil
				})

			var (
				chunks []Report
				gotErr error
				done   bool
			)
			for v, err := range GenerateDataStream[Report](context.Background(), r,
				WithModel(model), WithPrompt("please respond")) {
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

			if !errors.Is(gotErr, ErrGenerationBlocked) {
				t.Fatalf("stream err = %v, want %v", gotErr, ErrGenerationBlocked)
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
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	done := make(chan struct{})

	slowTool := defineTool(r, "slow", "slow",
		func(context.Context, any) (any, error) {
			<-done
			return nil, nil
		},
	)

	failTool := defineTool(r, "fail", "fail",
		func(context.Context, any) (any, error) {
			return nil, errors.New("boom")
		},
	)

	testModel := defineModel(r, "test/testModel", &ModelOptions{
		Supports: &ModelSupports{
			Multiturn: true,
			Tools:     true,
		},
	}, func(_ context.Context, req *ModelRequest, _ ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: req,
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewToolRequestPart(&ToolRequest{Name: "slow", Input: map[string]any{}, Ref: "a"}),
					NewToolRequestPart(&ToolRequest{Name: "slow", Input: map[string]any{}, Ref: "b"}),
					NewToolRequestPart(&ToolRequest{Name: "slow", Input: map[string]any{}, Ref: "c"}),
					NewToolRequestPart(&ToolRequest{Name: "fail", Input: map[string]any{}, Ref: "d"}),
				},
			},
		}, nil
	})

	before := runtime.NumGoroutine()

	if _, err := Generate(t.Context(), r,
		WithModel(testModel),
		WithTools(slowTool, failTool),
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
	p := NewPartialToolResponsePart(&ToolResponse{Name: "t", Output: map[string]any{"progress": 50}})
	if !p.IsToolResponse() {
		t.Fatal("partial part must be a tool response")
	}
	if !p.IsPartial() {
		t.Error("NewPartialToolResponsePart must be marked partial")
	}
	if NewToolResponsePart(&ToolResponse{Name: "t"}).IsPartial() {
		t.Error("a plain tool response must not be partial")
	}
	if NewToolRequestPart(&ToolRequest{Name: "t"}).IsPartial() {
		t.Error("a tool request must not be partial")
	}
	if (*Part)(nil).IsPartial() {
		t.Error("nil part must not be partial")
	}
}

func TestModelResponseChunk_ToolResponses(t *testing.T) {
	partial := NewPartialToolResponsePart(&ToolResponse{Name: "t", Output: "progress"})
	final := NewToolResponsePart(&ToolResponse{Name: "t", Output: "done"})
	chunk := &ModelResponseChunk{Content: []*Part{NewTextPart("hi"), partial, final}}

	got := chunk.ToolResponses()
	if len(got) != 2 {
		t.Fatalf("ToolResponses() len = %d, want 2", len(got))
	}
	if !got[0].IsPartial() {
		t.Error("first tool response should be the streamed partial")
	}
	if got[1].IsPartial() {
		t.Error("second tool response should be the final (non-partial) result")
	}

	if got := (*ModelResponseChunk)(nil).ToolResponses(); len(got) != 0 {
		t.Errorf("nil chunk ToolResponses() = %v, want empty", got)
	}
}

func TestModelResponseChunk_TextIgnoresNonTextParts(t *testing.T) {
	// A lone non-text part (here reasoning) must not leak into Text(); the old
	// single-part fast path returned Content[0].Text regardless of kind.
	if got := (&ModelResponseChunk{Content: []*Part{NewReasoningPart("thinking", nil)}}).Text(); got != "" {
		t.Errorf("Text() with a single reasoning part = %q, want empty", got)
	}
	// Text and data parts concatenate; other kinds are skipped.
	mixed := &ModelResponseChunk{Content: []*Part{
		NewTextPart("a"),
		NewReasoningPart("ignore", nil),
		NewTextPart("b"),
	}}
	if got := mixed.Text(); got != "ab" {
		t.Errorf("Text() = %q, want %q", got, "ab")
	}
	if got := (*ModelResponseChunk)(nil).Text(); got != "" {
		t.Errorf("nil chunk Text() = %q, want empty", got)
	}
}
