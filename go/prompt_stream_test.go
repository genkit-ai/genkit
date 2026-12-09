// Copyright 2024 Google LLC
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

package genkit

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
)

func TestDataPromptExecute(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type GreetingInput struct {
		Name string `json:"name"`
	}

	type GreetingOutput struct {
		Message string `json:"message"`
		Count   int    `json:"count"`
	}

	t.Run("typed input and output", func(t *testing.T) {
		var capturedInput any

		testModel := defineModel(r, "test/dataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedInput = req.Messages[0].Text()
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"message":"Hello, Alice!","count":1}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, GreetingOutput](r, "greetingPrompt",
			WithModel(testModel),
			WithPrompt("Greet {{name}}"),
		)

		output, resp, err := dp.Execute(context.Background(), GreetingInput{Name: "Alice"})
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		if capturedInput != "Greet Alice" {
			t.Errorf("expected input %q, got %q", "Greet Alice", capturedInput)
		}

		if output.Message != "Hello, Alice!" {
			t.Errorf("expected message %q, got %q", "Hello, Alice!", output.Message)
		}
		if output.Count != 1 {
			t.Errorf("expected count 1, got %d", output.Count)
		}
		if resp == nil {
			t.Error("expected response to be returned")
		}
	})

	t.Run("string output type", func(t *testing.T) {
		testModel := defineModel(r, "test/stringDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("Hello, World!"),
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, string](r, "stringOutputPrompt",
			WithModel(testModel),
			WithPrompt("Say hello to {{name}}"),
		)

		output, resp, err := dp.Execute(context.Background(), GreetingInput{Name: "World"})
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		if output != "Hello, World!" {
			t.Errorf("expected output %q, got %q", "Hello, World!", output)
		}
		if resp == nil {
			t.Error("expected response to be returned")
		}
	})

	t.Run("nil prompt returns error", func(t *testing.T) {
		var dp *DataPrompt[GreetingInput, GreetingOutput]

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"})
		if err == nil {
			t.Error("expected error for nil prompt")
		}
	})

	t.Run("additional options passed through", func(t *testing.T) {
		var capturedConfig any

		testModel := defineModel(r, "test/optionsDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedConfig = req.Config
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"message":"test","count":0}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, GreetingOutput](r, "optionsPrompt",
			WithModel(testModel),
			WithPrompt("Test {{name}}"),
		)

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"},
			WithConfig(&testGenConfig{Temperature: 0.5}),
		)
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		config, ok := capturedConfig.(*testGenConfig)
		if !ok {
			t.Fatalf("expected *testGenConfig, got %T", capturedConfig)
		}
		if config.Temperature != 0.5 {
			t.Errorf("expected temperature 0.5, got %v", config.Temperature)
		}
	})

	t.Run("returns error for invalid output parsing", func(t *testing.T) {
		testModel := defineModel(r, "test/parseFailDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("not valid json"),
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, GreetingOutput](r, "parseFailPrompt",
			WithModel(testModel),
			WithPrompt("Test {{name}}"),
		)

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"})
		if err == nil {
			t.Error("expected error for invalid JSON output")
		}
	})
}

// TestDataPromptAbnormalFinish verifies that DataPrompt.Execute and
// DataPrompt.ExecuteStream apply the same abnormal-finish rule as Generate and
// GenerateData: a response that ended blocked, aborted, interrupted, or other
// is handed back unparsed so the caller reads the finish reason, instead of
// being reported as a parse failure that names the wrong cause.
func TestDataPromptAbnormalFinish(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type Query struct {
		Topic string `json:"topic"`
	}

	type Report struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	tests := []struct {
		name     string
		response *ModelResponse
		wantData *Report
		wantErr  error
		// wantParseErr marks a plain parse failure, which carries no sentinel.
		wantParseErr bool
	}{
		{
			// The common path: a provider reports a safety block and returns
			// prose explaining it, with no middleware involved. A refusal
			// cannot produce a Report, so it is an error rather than a zero
			// value the caller would read as success.
			name: "blocked with explanatory text",
			response: &ModelResponse{
				FinishReason:  FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       NewModelTextMessage("Response was blocked for safety reasons."),
			},
			wantErr: ErrGenerationBlocked,
		},
		{
			name: "blocked with no content",
			response: &ModelResponse{
				FinishReason:  FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       &Message{Role: RoleModel},
			},
			wantErr: ErrGenerationBlocked,
		},
		{
			// What a soft-failing middleware produces when the provider is
			// unreachable: an aborted response carrying the failure text.
			name: "aborted with failure text",
			response: &ModelResponse{
				FinishReason:  FinishReasonAborted,
				FinishMessage: "provider down",
				Message:       NewModelTextMessage("Error: provider down"),
			},
		},
		{
			// What the loop's failure partial reports; parsing must skip it
			// the same way.
			name: "failed with failure text",
			response: &ModelResponse{
				FinishReason:  FinishReasonFailed,
				FinishMessage: "provider down",
				Message:       NewModelTextMessage("Error: provider down"),
			},
		},
		{
			name: "other with filter details",
			response: &ModelResponse{
				FinishReason:  FinishReasonOther,
				FinishMessage: "malformed function call",
				Message:       NewModelTextMessage("filter details, not JSON"),
			},
		},
		{
			// A normal completion still parses: the fix must not turn every
			// parse failure into a silent zero value.
			name: "stop with non-conforming text still fails parsing",
			response: &ModelResponse{
				FinishReason: FinishReasonStop,
				Message:      NewModelTextMessage("not json at all"),
			},
			wantParseErr: true,
		},
		{
			name: "stop with conforming text parses",
			response: &ModelResponse{
				FinishReason: FinishReasonStop,
				Message:      NewModelTextMessage(`{"title":"ok","score":7}`),
			},
			wantData: &Report{Title: "ok", Score: 7},
		},
	}

	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := defineModel(r, fmt.Sprintf("test/promptAbnormalFinish%d", i), &ModelOptions{
				Supports: &ModelSupports{Multiturn: true, Constrained: ConstrainedSupportAll},
			}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				resp := *tt.response
				resp.Request = req
				return &resp, nil
			})
			structPrompt := DefineDataPrompt[Query, Report](r, fmt.Sprintf("abnormalFinishStruct%d", i),
				WithModel(model), WithPrompt("Report on {{topic}}"))
			input := Query{Topic: "widgets"}

			want := Report{}
			if tt.wantData != nil {
				want = *tt.wantData
			}

			t.Run("Execute", func(t *testing.T) {
				output, resp, err := structPrompt.Execute(context.Background(), input)
				if tt.wantParseErr {
					if err == nil {
						t.Fatalf("Execute() err = nil, want a parse failure")
					}
					return
				}
				if tt.wantErr != nil {
					if !errors.Is(err, tt.wantErr) {
						t.Fatalf("Execute() err = %v, want %v", err, tt.wantErr)
					}
					if !strings.Contains(err.Error(), tt.response.FinishMessage) {
						t.Errorf("Execute() err = %v, want it to carry %q", err, tt.response.FinishMessage)
					}
					checkResponse(t, resp, tt.response)
					return
				}
				if err != nil {
					t.Fatalf("Execute() returned error for %q response: %v", tt.response.FinishReason, err)
				}
				checkResponse(t, resp, tt.response)
				if output != want {
					t.Errorf("Execute() output = %+v, want %+v", output, want)
				}
			})

			t.Run("ExecuteStream", func(t *testing.T) {
				var (
					final *GenerateStreamValue[Report, Report]
					err   error
				)
				for v, streamErr := range structPrompt.ExecuteStream(context.Background(), input) {
					if streamErr != nil {
						err = streamErr
						break
					}
					if v.Done {
						final = v
					}
				}
				if tt.wantParseErr {
					if err == nil {
						t.Fatalf("ExecuteStream() err = nil, want a parse failure")
					}
					return
				}
				if tt.wantErr != nil {
					if !errors.Is(err, tt.wantErr) {
						t.Fatalf("ExecuteStream() err = %v, want %v", err, tt.wantErr)
					}
					return
				}
				if err != nil {
					t.Fatalf("ExecuteStream() returned error for %q response: %v", tt.response.FinishReason, err)
				}
				if final == nil {
					t.Fatal("ExecuteStream() never yielded a done value")
				}
				checkResponse(t, final.Response, tt.response)
				if final.Output != want {
					t.Errorf("ExecuteStream() output = %+v, want %+v", final.Output, want)
				}
			})
		})
	}

	// A string Out has no schema to violate, so a refusal used to come back as
	// the answer. It reports the same error as every other Out: a block notice
	// is not the completion the prompt asked for, and the notice itself stays
	// on the response.
	t.Run("string output reports a refusal", func(t *testing.T) {
		blocked := &ModelResponse{
			FinishReason:  FinishReasonBlocked,
			FinishMessage: "blocked by safety settings",
			Message:       NewModelTextMessage("Response was blocked for safety reasons."),
		}
		model := defineModel(r, "test/promptAbnormalFinishString", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			resp := *blocked
			resp.Request = req
			return &resp, nil
		})
		stringPrompt := DefineDataPrompt[Query, string](r, "abnormalFinishString",
			WithModel(model), WithPrompt("Report on {{topic}}"))

		output, resp, err := stringPrompt.Execute(context.Background(), Query{Topic: "widgets"})
		if !errors.Is(err, ErrGenerationBlocked) {
			t.Fatalf("Execute() err = %v, want %v", err, ErrGenerationBlocked)
		}
		checkResponse(t, resp, blocked)
		if output != "" {
			t.Errorf("Execute() output = %q, want empty", output)
		}
	})
}

// TestDataPromptNoTextOutput verifies that a normally-finished response with
// no text to parse (a turn holding only tool requests, which is what
// WithReturnToolRequests asks for) yields the zero value and no error, the same
// answer GenerateData gives. Parsing it would report a schema failure for a
// turn that succeeded.
func TestDataPromptNoTextOutput(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type Query struct {
		Topic string `json:"topic"`
	}

	type Report struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	tool := defineTool(r, "noTextTool", "returns a fact",
		func(ctx context.Context, input struct{}) (string, error) { return "fact", nil })

	model := defineModel(r, "test/promptNoText", &ModelOptions{
		Supports: &ModelSupports{Multiturn: true, Tools: true, Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request:      req,
			FinishReason: FinishReasonStop,
			Message: &Message{Role: RoleModel, Content: []*Part{
				NewToolRequestPart(&ToolRequest{Name: "noTextTool", Input: map[string]any{}}),
			}},
		}, nil
	})

	dp := DefineDataPrompt[Query, Report](r, "noTextPrompt",
		WithModel(model),
		WithPrompt("Report on {{topic}}"),
		WithTools(tool),
		WithReturnToolRequests(true))
	input := Query{Topic: "widgets"}

	checkToolRequestOnly := func(t *testing.T, resp *ModelResponse) {
		t.Helper()
		if resp == nil {
			t.Fatal("response = nil, want the model response")
		}
		if resp.Text() != "" {
			t.Errorf("Text() = %q, want empty", resp.Text())
		}
		if len(resp.ToolRequests()) != 1 {
			t.Errorf("ToolRequests() = %d, want 1", len(resp.ToolRequests()))
		}
	}

	t.Run("Execute", func(t *testing.T) {
		output, resp, err := dp.Execute(context.Background(), input)
		if err != nil {
			t.Fatalf("Execute() returned error: %v", err)
		}
		checkToolRequestOnly(t, resp)
		if output != (Report{}) {
			t.Errorf("Execute() output = %+v, want zero value", output)
		}
	})

	t.Run("ExecuteStream", func(t *testing.T) {
		var (
			final *GenerateStreamValue[Report, Report]
			err   error
		)
		for v, streamErr := range dp.ExecuteStream(context.Background(), input) {
			if streamErr != nil {
				err = streamErr
				break
			}
			if v.Done {
				final = v
			}
		}
		if err != nil {
			t.Fatalf("ExecuteStream() returned error: %v", err)
		}
		if final == nil {
			t.Fatal("ExecuteStream() never yielded a done value")
		}
		checkToolRequestOnly(t, final.Response)
		if final.Output != (Report{}) {
			t.Errorf("ExecuteStream() output = %+v, want zero value", final.Output)
		}
	})
}

func TestDataPromptExecuteStream(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type StreamInput struct {
		Topic string `json:"topic"`
	}

	type StreamOutput struct {
		Text  string `json:"text"`
		Index int    `json:"index"`
	}

	t.Run("typed streaming with struct output", func(t *testing.T) {
		testModel := defineModel(r, "test/streamDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"text":"chunk1","index":1}`)},
				})
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"text":"final","index":99}`)},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"text":"final","index":99}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "streamPrompt",
			WithModel(testModel),
			WithPrompt("Stream about {{topic}}"),
		)

		var chunks []StreamOutput
		var finalOutput StreamOutput
		var finalResponse *ModelResponse

		for val, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "testing"}) {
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

		if finalOutput.Text != "final" || finalOutput.Index != 99 {
			t.Errorf("expected final {final, 99}, got %+v", finalOutput)
		}
		if finalResponse == nil {
			t.Error("expected final response")
		}
	})

	t.Run("string output streaming", func(t *testing.T) {
		testModel := defineModel(r, "test/stringStreamDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("First ")},
				})
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("Second")},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("First Second"),
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, string](r, "stringStreamPrompt",
			WithModel(testModel),
			WithPrompt("Generate text about {{topic}}"),
		)

		var chunks []string
		var finalOutput string

		for val, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "strings"}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalOutput = val.Output
			} else {
				chunks = append(chunks, val.Chunk)
			}
		}

		if len(chunks) != 2 {
			t.Errorf("expected 2 chunks, got %d", len(chunks))
		}
		if chunks[0] != "First " {
			t.Errorf("chunk 0: expected %q, got %q", "First ", chunks[0])
		}
		if chunks[1] != "Second" {
			t.Errorf("chunk 1: expected %q, got %q", "Second", chunks[1])
		}

		if finalOutput != "First Second" {
			t.Errorf("expected final %q, got %q", "First Second", finalOutput)
		}
	})

	t.Run("nil prompt returns error", func(t *testing.T) {
		var dp *DataPrompt[StreamInput, StreamOutput]

		var receivedErr error
		for _, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "test"}) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Error("expected error for nil prompt")
		}
	})

	t.Run("handles options passed at execute time", func(t *testing.T) {
		var capturedConfig any

		testModel := defineModel(r, "test/optionsStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedConfig = req.Config
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"text":"chunk","index":1}`)},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"text":"done","index":2}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "optionsStreamPrompt",
			WithModel(testModel),
			WithPrompt("Test {{topic}}"),
		)

		for range dp.ExecuteStream(context.Background(), StreamInput{Topic: "options"},
			WithConfig(&testGenConfig{Temperature: 0.7}),
		) {
		}

		config, ok := capturedConfig.(*testGenConfig)
		if !ok {
			t.Fatalf("expected *testGenConfig, got %T", capturedConfig)
		}
		if config.Temperature != 0.7 {
			t.Errorf("expected temperature 0.7, got %v", config.Temperature)
		}
	})

	t.Run("propagates errors", func(t *testing.T) {
		expectedErr := errors.New("stream failed")

		testModel := defineModel(r, "test/errorStreamDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return nil, expectedErr
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "errorStreamPrompt",
			WithModel(testModel),
			WithPrompt("Test {{topic}}"),
		)

		var receivedErr error
		for _, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "error"}) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Error("expected error to be propagated")
		}
		if !errors.Is(receivedErr, expectedErr) {
			t.Errorf("expected error %v, got %v", expectedErr, receivedErr)
		}
	})

	t.Run("should not yield after stop", func(t *testing.T) {
		testModel := defineModel(r, "test/breakDataPromptStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for i := range 3 {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewJSONPart(fmt.Sprintf(`{"text":"chunk","index":%d}`, i))}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"text":"done","index":4}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "breakStreamPrompt",
			WithModel(testModel),
			WithPrompt("Test {{topic}}"),
		)

		for _, err := range dp.ExecuteStream(t.Context(), StreamInput{Topic: "yielding"}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
}

func TestPromptExecuteStream(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	t.Run("yields chunks then final response", func(t *testing.T) {
		chunkTexts := []string{"A", "B", "C"}

		testModel := defineModel(r, "test/promptStreamModel", &ModelOptions{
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
				Message: NewModelTextMessage("ABC"),
			}, nil
		})

		p := DefinePrompt[any](r, "streamTestPrompt",
			WithModel(testModel),
			WithPrompt("Test"),
		)

		var chunks []*ModelResponseChunk
		var finalResponse *ModelResponse

		for val, err := range p.ExecuteStream(context.Background(), nil) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalResponse = val.Response
			} else {
				chunks = append(chunks, val.Chunk)
			}
		}

		if len(chunks) != 3 {
			t.Errorf("expected 3 chunks, got %d", len(chunks))
		}
		for i, chunk := range chunks {
			if chunk.Text() != chunkTexts[i] {
				t.Errorf("chunk %d: expected %q, got %q", i, chunkTexts[i], chunk.Text())
			}
		}

		if finalResponse == nil {
			t.Fatal("expected final response")
		}
		if finalResponse.Text() != "ABC" {
			t.Errorf("expected final text %q, got %q", "ABC", finalResponse.Text())
		}
	})

	t.Run("nil prompt returns error", func(t *testing.T) {
		var p *TextPrompt[any]

		var receivedErr error
		for _, err := range p.ExecuteStream(context.Background(), nil) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Error("expected error for nil prompt")
		}
	})

	t.Run("handles execution options", func(t *testing.T) {
		var capturedConfig any

		testModel := defineModel(r, "test/optionsPromptExecModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedConfig = req.Config
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("chunk")},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("done"),
			}, nil
		})

		p := DefinePrompt[any](r, "execOptionsTestPrompt",
			WithModel(testModel),
			WithPrompt("Test"),
		)

		for range p.ExecuteStream(context.Background(),
			nil,
			WithConfig(&testGenConfig{Temperature: 0.9})) {
		}

		config, ok := capturedConfig.(*testGenConfig)
		if !ok {
			t.Fatalf("expected *testGenConfig, got %T", capturedConfig)
		}
		if config.Temperature != 0.9 {
			t.Errorf("expected temperature 0.9, got %v", config.Temperature)
		}
	})

	t.Run("should not yield after stop", func(t *testing.T) {
		testModel := defineModel(r, "test/breakPromptStreamModel", &ModelOptions{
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

		p := DefinePrompt[any](r, "breakStreamTestPrompt",
			WithModel(testModel),
			WithPrompt("Test"),
		)

		for _, err := range p.ExecuteStream(t.Context(), nil) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
}

// TestDataPromptRender tests DataPrompt.Render method.
func TestDataPromptRender(t *testing.T) {
	r := newTestRegistry(t)

	type RenderInput struct {
		Name string `json:"name"`
	}

	type RenderOutput struct {
		Greeting string `json:"greeting"`
	}

	model := defineFakeModel(t, r, fakeModelConfig{
		name: "test/renderModel",
	})

	dp := DefineDataPrompt[RenderInput, RenderOutput](r, "renderPrompt",
		WithModel(model),
		WithPrompt("Hello {{name}}"),
	)

	t.Run("renders with typed input", func(t *testing.T) {
		opts, err := dp.Render(context.Background(), RenderInput{Name: "World"})
		assertNoError(t, err)

		if len(opts.Messages) == 0 {
			t.Fatal("expected messages")
		}
		if opts.Messages[0].Text() != "Hello World" {
			t.Errorf("rendered text = %q, want %q", opts.Messages[0].Text(), "Hello World")
		}
	})

	t.Run("nil DataPrompt returns error", func(t *testing.T) {
		var nilDP *DataPrompt[RenderInput, RenderOutput]
		_, err := nilDP.Render(context.Background(), RenderInput{})
		if err == nil {
			t.Error("expected error for nil DataPrompt")
		}
	})
}

// TestLookupDataPrompt tests LookupDataPrompt function.
func TestLookupDataPrompt(t *testing.T) {
	r := newTestRegistry(t)

	model := defineFakeModel(t, r, fakeModelConfig{
		name: "test/lookupDataModel",
	})

	DefinePrompt[any](r, "lookupDataPrompt",
		WithModel(model),
		WithPrompt("test"),
	)

	t.Run("returns DataPrompt for existing prompt", func(t *testing.T) {
		dp := LookupDataPrompt[map[string]any, string](r, "lookupDataPrompt")
		if dp == nil {
			t.Error("expected DataPrompt, got nil")
		}
	})

	t.Run("returns nil for non-existent prompt", func(t *testing.T) {
		dp := LookupDataPrompt[map[string]any, string](r, "nonexistent")
		if dp != nil {
			t.Error("expected nil for non-existent prompt")
		}
	})
}
