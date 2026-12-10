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

package genkit_test

import (
	"context"
	"errors"
	"fmt"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/internal/genkittest"
	"slices"
	"strings"
	"testing"
)

func TestDataPromptExecute(t *testing.T) {
	r := genkittest.MustInit(t)

	type GreetingInput struct {
		Name string `json:"name"`
	}

	type GreetingOutput struct {
		Message string `json:"message"`
		Count   int    `json:"count"`
	}

	t.Run("typed input and output", func(t *testing.T) {
		var capturedInput any

		testModel := genkittest.DefineModelWithOptions(r, "test/dataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			capturedInput = req.Messages[0].Text()
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewJSONPart(`{"message":"Hello, Alice!","count":1}`)},
				},
			}, nil
		})

		dp := r.DefineDataPrompt[GreetingInput, GreetingOutput]("greetingPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Greet {{name}}"),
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
		testModel := genkittest.DefineModelWithOptions(r, "test/stringDataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("Hello, World!"),
			}, nil
		})

		dp := r.DefineDataPrompt[GreetingInput, string]("stringOutputPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Say hello to {{name}}"),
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
		var dp *genkit.DataPrompt[GreetingInput, GreetingOutput]

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"})
		if err == nil {
			t.Error("expected error for nil prompt")
		}
	})

	t.Run("additional options passed through", func(t *testing.T) {
		var capturedConfig any

		testModel := genkittest.DefineModelWithOptions(r, "test/optionsDataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			capturedConfig = req.Config
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewJSONPart(`{"message":"test","count":0}`)},
				},
			}, nil
		})

		dp := r.DefineDataPrompt[GreetingInput, GreetingOutput]("optionsPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test {{name}}"),
		)

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"},
			genkit.WithConfig(&testGenConfig{Temperature: 0.5}),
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
		testModel := genkittest.DefineModelWithOptions(r, "test/parseFailDataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("not valid json"),
			}, nil
		})

		dp := r.DefineDataPrompt[GreetingInput, GreetingOutput]("parseFailPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test {{name}}"),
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
	r := genkittest.MustInit(t)

	type Query struct {
		Topic string `json:"topic"`
	}

	type Report struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	tests := []struct {
		name     string
		response *genkit.ModelResponse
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
			response: &genkit.ModelResponse{
				FinishReason:  genkit.FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       genkit.NewModelTextMessage("Response was blocked for safety reasons."),
			},
			wantErr: genkit.ErrGenerationBlocked,
		},
		{
			name: "blocked with no content",
			response: &genkit.ModelResponse{
				FinishReason:  genkit.FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       &genkit.Message{Role: genkit.RoleModel},
			},
			wantErr: genkit.ErrGenerationBlocked,
		},
		{
			// What a soft-failing middleware produces when the provider is
			// unreachable: an aborted response carrying the failure text.
			name: "aborted with failure text",
			response: &genkit.ModelResponse{
				FinishReason:  genkit.FinishReasonAborted,
				FinishMessage: "provider down",
				Message:       genkit.NewModelTextMessage("Error: provider down"),
			},
		},
		{
			// What the loop's failure partial reports; parsing must skip it
			// the same way.
			name: "failed with failure text",
			response: &genkit.ModelResponse{
				FinishReason:  genkit.FinishReasonFailed,
				FinishMessage: "provider down",
				Message:       genkit.NewModelTextMessage("Error: provider down"),
			},
		},
		{
			name: "other with filter details",
			response: &genkit.ModelResponse{
				FinishReason:  genkit.FinishReasonOther,
				FinishMessage: "malformed function call",
				Message:       genkit.NewModelTextMessage("filter details, not JSON"),
			},
		},
		{
			// A normal completion still parses: the fix must not turn every
			// parse failure into a silent zero value.
			name: "stop with non-conforming text still fails parsing",
			response: &genkit.ModelResponse{
				FinishReason: genkit.FinishReasonStop,
				Message:      genkit.NewModelTextMessage("not json at all"),
			},
			wantParseErr: true,
		},
		{
			name: "stop with conforming text parses",
			response: &genkit.ModelResponse{
				FinishReason: genkit.FinishReasonStop,
				Message:      genkit.NewModelTextMessage(`{"title":"ok","score":7}`),
			},
			wantData: &Report{Title: "ok", Score: 7},
		},
	}

	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := genkittest.DefineModelWithOptions(r, fmt.Sprintf("test/promptAbnormalFinish%d", i), &genkit.ModelOptions{
				Supports: &genkit.ModelSupports{Multiturn: true, Constrained: genkit.ConstrainedSupportAll},
			}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				resp := *tt.response
				resp.Request = req
				return &resp, nil
			})
			structPrompt := r.DefineDataPrompt[Query, Report](fmt.Sprintf("abnormalFinishStruct%d", i),
				genkit.WithModel(model), genkit.WithPrompt("Report on {{topic}}"))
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
					final *genkit.GenerateStreamValue[Report, Report]
					err   error
				)
				for v, streamErr := range structPrompt.ExecuteStream(context.Background(), input) {
					if streamErr != nil {
						err = streamErr
						break
					}
					if v.Done {
						final = &v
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
		blocked := &genkit.ModelResponse{
			FinishReason:  genkit.FinishReasonBlocked,
			FinishMessage: "blocked by safety settings",
			Message:       genkit.NewModelTextMessage("Response was blocked for safety reasons."),
		}
		model := genkittest.DefineModelWithOptions(r, "test/promptAbnormalFinishString", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			resp := *blocked
			resp.Request = req
			return &resp, nil
		})
		stringPrompt := r.DefineDataPrompt[Query, string]("abnormalFinishString",
			genkit.WithModel(model), genkit.WithPrompt("Report on {{topic}}"))

		output, resp, err := stringPrompt.Execute(context.Background(), Query{Topic: "widgets"})
		if !errors.Is(err, genkit.ErrGenerationBlocked) {
			t.Fatalf("Execute() err = %v, want %v", err, genkit.ErrGenerationBlocked)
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
	r := genkittest.MustInit(t)

	type Query struct {
		Topic string `json:"topic"`
	}

	type Report struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	tool := r.DefineTool("noTextTool", "returns a fact",
		func(ctx context.Context, input struct{}) (string, error) { return "fact", nil })

	model := genkittest.DefineModelWithOptions(r, "test/promptNoText", &genkit.ModelOptions{
		Supports: &genkit.ModelSupports{Multiturn: true, Tools: true, Constrained: genkit.ConstrainedSupportAll},
	}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return &genkit.ModelResponse{
			Request:      req,
			FinishReason: genkit.FinishReasonStop,
			Message: &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{
				genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "noTextTool", Input: map[string]any{}}),
			}},
		}, nil
	})

	dp := r.DefineDataPrompt[Query, Report]("noTextPrompt",
		genkit.WithModel(model),
		genkit.WithPrompt("Report on {{topic}}"),
		genkit.WithTools(tool),
		genkit.WithReturnToolRequests(true))
	input := Query{Topic: "widgets"}

	checkToolRequestOnly := func(t *testing.T, resp *genkit.ModelResponse) {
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
			final *genkit.GenerateStreamValue[Report, Report]
			err   error
		)
		for v, streamErr := range dp.ExecuteStream(context.Background(), input) {
			if streamErr != nil {
				err = streamErr
				break
			}
			if v.Done {
				final = &v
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
	r := genkittest.MustInit(t)

	type StreamInput struct {
		Topic string `json:"topic"`
	}

	type StreamOutput struct {
		Text  string `json:"text"`
		Index int    `json:"index"`
	}

	t.Run("typed streaming with struct output", func(t *testing.T) {
		testModel := genkittest.DefineModelWithOptions(r, "test/streamDataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewJSONPart(`{"text":"chunk1","index":1}`)},
				})
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewJSONPart(`{"text":"final","index":99}`)},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewJSONPart(`{"text":"final","index":99}`)},
				},
			}, nil
		})

		dp := r.DefineDataPrompt[StreamInput, StreamOutput]("streamPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Stream about {{topic}}"),
		)

		var chunks []StreamOutput
		var finalOutput StreamOutput
		var finalResponse *genkit.ModelResponse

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
		testModel := genkittest.DefineModelWithOptions(r, "test/stringStreamDataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("First ")},
				})
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("Second")},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("First Second"),
			}, nil
		})

		dp := r.DefineDataPrompt[StreamInput, string]("stringStreamPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Generate text about {{topic}}"),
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
		if chunks[1] != "First Second" {
			t.Errorf("chunk 1: expected %q, got %q", "First Second", chunks[1])
		}

		if finalOutput != "First Second" {
			t.Errorf("expected final %q, got %q", "First Second", finalOutput)
		}
	})

	t.Run("any output type parses json chunks", func(t *testing.T) {
		testModel := genkittest.DefineModelWithOptions(r, "test/streamAnyDataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart(`{"text":"hel`)},
				})
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart(`lo"}`)},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage(`{"text":"hello"}`),
			}, nil
		})

		dp := r.DefineDataPrompt[StreamInput, any]("anyStreamPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Stream {{topic}}"),
			genkit.WithOutputFormat(genkit.OutputFormatJSON),
		)

		var chunks []any
		var finalOutput any
		for val, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "any"}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalOutput = val.Output
			} else {
				chunks = append(chunks, val.Chunk)
			}
		}

		if len(chunks) == 0 {
			t.Fatal("expected parsed chunks, got none")
		}
		for i, c := range chunks {
			if _, ok := c.(map[string]any); !ok {
				t.Errorf("chunk %d = %T (%v), want map[string]any", i, c, c)
			}
		}
		got, ok := finalOutput.(map[string]any)
		if !ok || got["text"] != "hello" {
			t.Errorf("finalOutput = %T (%v), want map with text=hello", finalOutput, finalOutput)
		}
	})

	t.Run("nil prompt returns error", func(t *testing.T) {
		var dp *genkit.DataPrompt[StreamInput, StreamOutput]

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

		testModel := genkittest.DefineModelWithOptions(r, "test/optionsStreamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			capturedConfig = req.Config
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewJSONPart(`{"text":"chunk","index":1}`)},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewJSONPart(`{"text":"done","index":2}`)},
				},
			}, nil
		})

		dp := r.DefineDataPrompt[StreamInput, StreamOutput]("optionsStreamPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test {{topic}}"),
		)

		for range dp.ExecuteStream(context.Background(), StreamInput{Topic: "options"},
			genkit.WithConfig(&testGenConfig{Temperature: 0.7}),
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

		testModel := genkittest.DefineModelWithOptions(r, "test/errorStreamDataPromptModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return nil, expectedErr
		})

		dp := r.DefineDataPrompt[StreamInput, StreamOutput]("errorStreamPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test {{topic}}"),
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
		testModel := genkittest.DefineModelWithOptions(r, "test/breakDataPromptStreamModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{
				Multiturn:   true,
				Constrained: genkit.ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			for i := range 3 {
				if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewJSONPart(fmt.Sprintf(`{"text":"chunk","index":%d}`, i))}}); err != nil {
					return nil, err
				}
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewJSONPart(`{"text":"done","index":4}`)},
				},
			}, nil
		})

		dp := r.DefineDataPrompt[StreamInput, StreamOutput]("breakStreamPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test {{topic}}"),
		)

		for _, err := range dp.ExecuteStream(t.Context(), StreamInput{Topic: "yielding"}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
}

// TestDataPromptExecuteStreamSkipsUnparsedChunks pins that DataPrompt streams
// skip chunks with nothing parseable yet, as GenerateDataStream does, rather
// than yielding a zero value for them.
func TestDataPromptExecuteStreamSkipsUnparsedChunks(t *testing.T) {
	r := genkittest.MustInit(t)

	streamModel := func(name, final string, parts ...string) *genkit.Model {
		return genkittest.DefineModelWithOptions(r, name, &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true, Constrained: genkit.ConstrainedSupportAll},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			for _, p := range parts {
				if cb != nil {
					cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(p)}})
				}
			}
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage(final)}, nil
		})
	}

	t.Run("bool", func(t *testing.T) {
		dp := r.DefineDataPrompt[struct{}, bool]("boolStreamPrompt",
			genkit.WithModel(streamModel("test/dpStreamBool", "true", "tr", "ue")), genkit.WithPrompt("go"))
		var chunks []bool
		var final bool
		for v, err := range dp.ExecuteStream(context.Background(), struct{}{}) {
			if err != nil {
				t.Fatalf("ExecuteStream() error = %v", err)
			}
			if v.Done {
				final = v.Output
			} else {
				chunks = append(chunks, v.Chunk)
			}
		}
		if len(chunks) != 0 || !final {
			t.Errorf("chunks = %v, final = %v; want no chunks and true", chunks, final)
		}
	})

	t.Run("struct after prose", func(t *testing.T) {
		type out struct {
			Name string `json:"name"`
		}
		dp := r.DefineDataPrompt[struct{}, out]("structStreamPrompt",
			genkit.WithModel(streamModel("test/dpStreamStruct", `{"name":"a"}`, "Sure: ", `{"name":"a"}`)), genkit.WithPrompt("go"))
		for v, err := range dp.ExecuteStream(context.Background(), struct{}{}) {
			if err != nil {
				t.Fatalf("ExecuteStream() error = %v", err)
			}
			if !v.Done && v.Chunk.Name == "" {
				t.Errorf("yielded a zero chunk %+v before any output", v.Chunk)
			}
		}
	})
}

func TestPromptExecuteStream(t *testing.T) {
	r := genkittest.MustInit(t)

	t.Run("yields chunks then final response", func(t *testing.T) {
		chunkTexts := []string{"A", "B", "C"}

		testModel := genkittest.DefineModelWithOptions(r, "test/promptStreamModel", &genkit.ModelOptions{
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
				Message: genkit.NewModelTextMessage("ABC"),
			}, nil
		})

		p := r.DefinePrompt[any]("streamTestPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test"),
		)

		var chunks []*genkit.ModelResponseChunk
		var finalResponse *genkit.ModelResponse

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
		var p *genkit.TextPrompt[any]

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

		testModel := genkittest.DefineModelWithOptions(r, "test/optionsPromptExecModel", &genkit.ModelOptions{
			Supports: &genkit.ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			capturedConfig = req.Config
			if cb != nil {
				cb(ctx, &genkit.ModelResponseChunk{
					Content: []*genkit.Part{genkit.NewTextPart("chunk")},
				})
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("done"),
			}, nil
		})

		p := r.DefinePrompt[any]("execOptionsTestPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test"),
		)

		for range p.ExecuteStream(context.Background(),
			nil,
			genkit.WithConfig(&testGenConfig{Temperature: 0.9})) {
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
		testModel := genkittest.DefineModelWithOptions(r, "test/breakPromptStreamModel", &genkit.ModelOptions{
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

		p := r.DefinePrompt[any]("breakStreamTestPrompt",
			genkit.WithModel(testModel),
			genkit.WithPrompt("Test"),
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

	dp := r.DefineDataPrompt[RenderInput, RenderOutput]("renderPrompt",
		genkit.WithModel(model),
		genkit.WithPrompt("Hello {{name}}"),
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
		var nilDP *genkit.DataPrompt[RenderInput, RenderOutput]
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

	r.DefinePrompt[any]("lookupDataPrompt",
		genkit.WithModel(model),
		genkit.WithPrompt("test"),
	)

	t.Run("returns DataPrompt for existing prompt", func(t *testing.T) {
		dp := r.LookupDataPrompt[map[string]any, string]("lookupDataPrompt")
		if dp == nil {
			t.Error("expected DataPrompt, got nil")
		}
	})

	t.Run("returns nil for non-existent prompt", func(t *testing.T) {
		dp := r.LookupDataPrompt[map[string]any, string]("nonexistent")
		if dp != nil {
			t.Error("expected nil for non-existent prompt")
		}
	})
}

func TestDataPromptExecuteStream_StringEnumSkipsPartialChunks(t *testing.T) {
	r := genkittest.MustInit(t)
	m := genkittest.DefineScriptModel(t, r, "test/prompt-enum-stream", genkittest.Turn{
		Text:   "green",
		Chunks: []string{"gr", "ee", "n"},
	})

	dp := r.DefineDataPrompt[any, string]("enumPrompt",
		genkit.WithModel(m.Model),
		genkit.WithPrompt("pick a color"),
		genkit.WithOutputEnums("red", "green", "blue"),
	)

	var chunks []string
	var final string
	for v, err := range dp.ExecuteStream(t.Context(), nil) {
		if err != nil {
			t.Fatalf("ExecuteStream error: %v", err)
		}
		if v.Done {
			final = v.Output
			continue
		}
		chunks = append(chunks, v.Chunk)
	}
	if !slices.Equal(chunks, []string{"green"}) {
		t.Errorf("chunks = %v, want [green]", chunks)
	}
	if final != "green" {
		t.Errorf("final = %q, want green", final)
	}
}
