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
	"github.com/genkit-ai/genkit-go/v2/status"
	"strings"
	"testing"
)

// TestGenerateAbnormalFinishSkipsOutputParsing verifies that a response that
// did not run to a normal completion (e.g. safety-blocked) is returned as-is
// when structured output is requested, instead of failing output parsing and
// masking the finish reason with a schema error.
func TestGenerateAbnormalFinishSkipsOutputParsing(t *testing.T) {
	r := childRegistry(t)

	type OutputData struct {
		Name  string `json:"name"`
		Value int    `json:"value"`
	}

	tests := []struct {
		name     string
		response *ModelResponse
		opts     []GenerateOption
		wantErr  error
	}{
		{
			name: "blocked contentless message with output type",
			response: &ModelResponse{
				FinishReason:  FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       &Message{Role: RoleModel},
			},
			opts: []GenerateOption{WithOutputType(OutputData{})},
		},
		{
			name: "blocked nil message with output type",
			response: &ModelResponse{
				FinishReason:  FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
			},
			opts: []GenerateOption{WithOutputType(OutputData{})},
		},
		{
			name: "blocked contentless message with enum output",
			response: &ModelResponse{
				FinishReason:  FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       &Message{Role: RoleModel},
			},
			opts: []GenerateOption{WithOutputEnums("YES", "NO")},
		},
		{
			name: "other finish reason keeps unparsed text",
			response: &ModelResponse{
				FinishReason:  FinishReasonOther,
				FinishMessage: "malformed function call",
				Message:       NewModelTextMessage("filter details, not JSON"),
			},
			opts: []GenerateOption{WithOutputType(OutputData{})},
		},
		{
			name: "stop with non-conforming text still fails parsing",
			response: &ModelResponse{
				FinishReason: FinishReasonStop,
				Message:      NewModelTextMessage("not json at all"),
			},
			opts:    []GenerateOption{WithOutputType(OutputData{})},
			wantErr: status.ErrInvalidOutput,
		},
		{
			// Plugins map unrecognized provider finish reasons to unknown, so
			// it keeps the parse path: only reasons known to be abnormal skip
			// output validation.
			name: "unknown with non-conforming text still fails parsing",
			response: &ModelResponse{
				FinishReason: FinishReasonUnknown,
				Message:      NewModelTextMessage("not json at all"),
			},
			opts:    []GenerateOption{WithOutputType(OutputData{})},
			wantErr: status.ErrInvalidOutput,
		},
	}

	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := defineModel(r, fmt.Sprintf("test/abnormal-finish-%d", i), &ModelOptions{Supports: defaultModelSupports()},
				func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
					resp := *tt.response
					resp.Request = req
					return &resp, nil
				})
			wantText := tt.response.Text()

			resp, err := Generate(context.Background(), r, append([]GenerateOption{
				WithModel(model),
				WithPrompt("please respond"),
			}, tt.opts...)...)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("Generate() err = %v, want %v", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Generate() returned error for %q response: %v", tt.response.FinishReason, err)
			}
			if resp.FinishReason != tt.response.FinishReason {
				t.Errorf("FinishReason = %q, want %q", resp.FinishReason, tt.response.FinishReason)
			}
			if resp.FinishMessage != tt.response.FinishMessage {
				t.Errorf("FinishMessage = %q, want %q", resp.FinishMessage, tt.response.FinishMessage)
			}
			if got := resp.Text(); got != wantText {
				t.Errorf("Text() = %q, want %q", got, wantText)
			}
		})
	}
}

// TestGenerateDataAbnormalFinish verifies that GenerateData and
// GenerateDataStream apply the same abnormal-finish rule as Generate: a
// response that ended blocked, aborted, interrupted, or other is handed back
// unparsed so the caller reads the finish reason, instead of being reported as
// a schema mismatch that names the wrong cause.
func TestGenerateDataAbnormalFinish(t *testing.T) {
	r := childRegistry(t)

	type Report struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	tests := []struct {
		name     string
		response *ModelResponse
		wantData *Report
		wantErr  error
	}{
		{
			// The common path: a provider reports a safety block and returns
			// prose explaining it, with no middleware involved. A refusal
			// cannot produce a Report, so it is an error rather than a nil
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
			// A normal completion still validates: the fix must not turn every
			// schema mismatch into a silent nil.
			name: "stop with non-conforming text still fails parsing",
			response: &ModelResponse{
				FinishReason: FinishReasonStop,
				Message:      NewModelTextMessage("not json at all"),
			},
			wantErr: status.ErrInvalidOutput,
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
			model := defineModel(r, fmt.Sprintf("test/data-abnormal-finish-%d", i), &ModelOptions{Supports: defaultModelSupports()},
				func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
					resp := *tt.response
					resp.Request = req
					return &resp, nil
				})
			opts := []GenerateOption{WithModel(model), WithPrompt("please respond")}

			t.Run("GenerateData", func(t *testing.T) {
				data, resp, err := GenerateData[Report](context.Background(), r, opts...)
				if tt.wantErr != nil {
					if !errors.Is(err, tt.wantErr) {
						t.Fatalf("GenerateData() err = %v, want %v", err, tt.wantErr)
					}
					if errors.Is(err, ErrGenerationBlocked) {
						if !strings.Contains(err.Error(), tt.response.FinishMessage) {
							t.Errorf("GenerateData() err = %v, want it to carry %q", err, tt.response.FinishMessage)
						}
						// The response rides along so the caller can still
						// inspect the turn that was refused.
						checkResponse(t, resp, tt.response)
					}
					return
				}
				if err != nil {
					t.Fatalf("GenerateData() returned error for %q response: %v", tt.response.FinishReason, err)
				}
				checkResponse(t, resp, tt.response)
				var want Report
				if tt.wantData != nil {
					want = *tt.wantData
				}
				if data != want {
					t.Errorf("GenerateData() data = %+v, want %+v", data, want)
				}
			})

			t.Run("GenerateDataStream", func(t *testing.T) {
				var (
					final *GenerateStreamValue[Report, Report]
					err   error
				)
				for v, streamErr := range GenerateDataStream[Report](context.Background(), r, opts...) {
					if streamErr != nil {
						err = streamErr
						break
					}
					if v.Done {
						final = v
					}
				}
				if tt.wantErr != nil {
					if !errors.Is(err, tt.wantErr) {
						t.Fatalf("GenerateDataStream() err = %v, want %v", err, tt.wantErr)
					}
					return
				}
				if err != nil {
					t.Fatalf("GenerateDataStream() returned error for %q response: %v", tt.response.FinishReason, err)
				}
				if final == nil {
					t.Fatal("GenerateDataStream() never yielded a done value")
				}
				checkResponse(t, final.Response, tt.response)
				want := Report{}
				if tt.wantData != nil {
					want = *tt.wantData
				}
				if final.Output != want {
					t.Errorf("GenerateDataStream() output = %+v, want %+v", final.Output, want)
				}
			})
		})
	}
}

// checkResponse asserts that the caller was handed the model's own finish
// reason, message, and text rather than a rewritten or parsed stand-in.
func checkResponse(t *testing.T, got, want *ModelResponse) {
	t.Helper()
	if got == nil {
		t.Fatal("response = nil, want the model response")
	}
	if got.FinishReason != want.FinishReason {
		t.Errorf("FinishReason = %q, want %q", got.FinishReason, want.FinishReason)
	}
	if got.FinishMessage != want.FinishMessage {
		t.Errorf("FinishMessage = %q, want %q", got.FinishMessage, want.FinishMessage)
	}
	if got.Text() != want.Text() {
		t.Errorf("Text() = %q, want %q", got.Text(), want.Text())
	}
}

// TestGeneratePartialResponseOnFailure covers the partial-response contract:
// when the generate loop fails after the request has resolved, the classified
// error is returned together with a partial [ModelResponse] that preserves
// the loop's progress.
func TestGeneratePartialResponseOnFailure(t *testing.T) {
	t.Parallel()

	// loopSetup defines a model that always answers with a tool request and a
	// tool that succeeds, so only the configured turn limit ends the loop.
	loopSetup := func(t *testing.T) *Genkit {
		t.Helper()
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name:    "test/loopModel",
			handler: loopingToolModel("myTool", 100),
		})
		defineTool(r, "myTool", "A test tool",
			func(ctx context.Context, in map[string]any) (string, error) { return "ok", nil })
		return r
	}

	// badJSONSetup defines a model whose final text does not parse against a
	// requested JSON output schema.
	badJSONSetup := func(t *testing.T) *Genkit {
		t.Helper()
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/badJSON",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{
					Request:      req,
					FinishReason: FinishReasonStop,
					Message:      NewModelTextMessage("this is not json"),
				}, nil
			},
		})
		return r
	}

	t.Run("max turns drops the round it will not run", func(t *testing.T) {
		r := loopSetup(t)

		resp, err := Generate(testCtx, r,
			WithModelName("test/loopModel"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "myTool")),
			WithMaxTurns(2),
		)
		if !errors.Is(err, ErrMaxTurnsExceeded) {
			t.Fatalf("err = %v, want ErrMaxTurnsExceeded", err)
		}
		if resp == nil {
			t.Fatal("response is nil, want the loop's partial response")
		}
		// The caller set the limit, so reaching it stopped the loop rather
		// than breaking it.
		if resp.FinishReason != FinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonAborted)
		}
		if !strings.Contains(resp.FinishMessage, "exceeded maximum tool call iterations (2)") {
			t.Errorf("FinishMessage = %q, want the max-turns cause", resp.FinishMessage)
		}
		// The same cause classified, so a consumer reading the response as
		// data branches on a status rather than matching the message.
		if resp.Error == nil {
			t.Fatal("Error is nil, want the classified cause")
		}
		if resp.Error.Status != status.Aborted {
			t.Errorf("Error.Status = %q, want %q", resp.Error.Status, status.Aborted)
		}
		if resp.Error.Message != resp.FinishMessage {
			t.Errorf("Error.Message = %q, want the FinishMessage %q", resp.Error.Message, resp.FinishMessage)
		}
		// Two completed rounds and nothing else: the model message whose
		// tools the limit refused to run goes with the round it opened.
		history := resp.History()
		if len(history) != 5 {
			t.Fatalf("History() has %d messages, want 5 (user, model, tool, model, tool)", len(history))
		}
		if history[4].Role != RoleTool {
			t.Errorf("history ends with a %s message, want the tool message closing the last round", history[4].Role)
		}
		if resp.Message != nil {
			t.Errorf("Message = %v, want nil: the refused round is not handed back", resp.Message)
		}
	})

	t.Run("model failure keeps completed turns", func(t *testing.T) {
		r := newTestRegistry(t)
		calls := 0
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/failsSecond",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				calls++
				if calls == 1 {
					return &ModelResponse{Request: req, Message: &Message{
						Role:    RoleModel,
						Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "myTool", Input: map[string]any{}})},
					}}, nil
				}
				return nil, errors.New("model exploded")
			},
		})
		defineTool(r, "myTool", "A test tool",
			func(ctx context.Context, in map[string]any) (string, error) { return "ok", nil })

		resp, err := Generate(testCtx, r,
			WithModelName("test/failsSecond"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "myTool")),
		)
		errorContains(t, err, "model exploded")
		if resp == nil {
			t.Fatal("response is nil, want the loop's partial response")
		}
		if resp.FinishReason != FinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonFailed)
		}
		if !strings.Contains(resp.FinishMessage, "model exploded") {
			t.Errorf("FinishMessage = %q, want the model error", resp.FinishMessage)
		}
		if resp.Message != nil {
			t.Errorf("Message = %v, want nil: the failing call produced nothing", resp.Message)
		}
		history := resp.History()
		if len(history) != 3 {
			t.Fatalf("History() has %d messages, want 3 (user, model, tool)", len(history))
		}
		if history[1].Role != RoleModel || history[2].Role != RoleTool {
			t.Errorf("history roles = %s, %s, want model, tool", history[1].Role, history[2].Role)
		}
	})

	t.Run("cancellation reports aborted, not failed", func(t *testing.T) {
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/cancelled",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return nil, fmt.Errorf("call gave up: %w", context.Canceled)
			},
		})

		resp, err := Generate(testCtx, r,
			WithModelName("test/cancelled"),
			WithPrompt("start"),
		)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if resp == nil {
			t.Fatal("response is nil, want the loop's partial response")
		}
		if resp.FinishReason != FinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q: the caller stopped the loop", resp.FinishReason, FinishReasonAborted)
		}
		if resp.Error == nil || resp.Error.Status != status.Cancelled {
			t.Errorf("Error = %+v, want a CANCELLED classification", resp.Error)
		}
	})

	t.Run("a service that answers ABORTED reports failed", func(t *testing.T) {
		// The status map turns HTTP 409 into ABORTED and 504 into
		// DEADLINE_EXCEEDED, so a provider stamping the service's own status
		// reaches the same names a stopped caller does. Only the context and
		// the limits the caller set say aborted: a service dropping the
		// request broke the run, which is what a retry client reads.
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/serviceAborted",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return nil, status.Errorf(status.ErrAborted, "409 from the service")
			},
		})

		resp, err := Generate(testCtx, r,
			WithModelName("test/serviceAborted"),
			WithPrompt("start"),
		)
		if err == nil {
			t.Fatal("expected the service's error")
		}
		if resp == nil {
			t.Fatal("response is nil, want the loop's partial response")
		}
		if resp.FinishReason != FinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q: the service stopped the request, not the caller", resp.FinishReason, FinishReasonFailed)
		}
		// The classification is untouched; only who ended the run is decided
		// here.
		if resp.Error == nil || resp.Error.Status != status.Aborted {
			t.Errorf("Error = %+v, want the service's ABORTED preserved", resp.Error)
		}
	})

	t.Run("cancellation inside a tool reports aborted", func(t *testing.T) {
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/toolCancel",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Request: req, Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "blockingTool", Input: map[string]any{}})},
				}}, nil
			},
		})
		running := make(chan struct{})
		defineTool(r, "blockingTool", "blocks until the call is cancelled",
			func(tc context.Context, in map[string]any) (string, error) {
				close(running)
				<-tc.Done()
				return "", tc.Err()
			})

		ctx, cancel := context.WithCancel(testCtx)
		go func() {
			<-running
			cancel()
		}()
		resp, err := Generate(ctx, r,
			WithModelName("test/toolCancel"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "blockingTool")),
		)
		// The tool stopped because the caller did, so the loop reports the
		// cancellation rather than blaming the tool for it.
		if errors.Is(err, ErrToolFailed) {
			t.Errorf("err = %v, want a cancellation rather than ErrToolFailed", err)
		}
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if resp == nil {
			t.Fatal("response is nil, want the loop's partial response")
		}
		if resp.FinishReason != FinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q: the caller stopped the loop", resp.FinishReason, FinishReasonAborted)
		}
		if resp.Error == nil || resp.Error.Status != status.Cancelled {
			t.Errorf("Error = %+v, want a CANCELLED classification", resp.Error)
		}
		history := resp.History()
		if len(history) != 1 || history[0].Role != RoleUser {
			t.Errorf("History() = %d messages, want the user message alone: the unfinished round goes", len(history))
		}
	})

	t.Run("mid-stream failure drops the unfinished message", func(t *testing.T) {
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/failsMidStream",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("Hello, ")}})
				cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("wor")}})
				return nil, errors.New("stream died")
			},
		})

		var streamed strings.Builder
		resp, err := Generate(testCtx, r,
			WithModelName("test/failsMidStream"),
			WithPrompt("start"),
			WithStreaming(func(ctx context.Context, c *ModelResponseChunk) error {
				streamed.WriteString(c.Text())
				return nil
			}),
		)
		errorContains(t, err, "stream died")
		if resp == nil {
			t.Fatal("response is nil, want the loop's partial response")
		}
		// The prefix reached the caller through the stream; it does not also
		// ride back on a conversation the caller would send again.
		if got := streamed.String(); got != "Hello, wor" {
			t.Errorf("streamed = %q, want the prefix %q", got, "Hello, wor")
		}
		if resp.Message != nil {
			t.Errorf("Message = %v, want nil: the model never finished it", resp.Message)
		}
		if got := len(resp.History()); got != 1 {
			t.Errorf("History() has %d messages, want 1 (the user message alone)", got)
		}
		if resp.FinishReason != FinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonFailed)
		}
	})

	t.Run("tool failure drops the whole round", func(t *testing.T) {
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/twoTools",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Request: req, Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "boomTool", Input: map[string]any{}}),
						NewToolRequestPart(&ToolRequest{Name: "okTool", Input: map[string]any{}}),
					},
				}}, nil
			},
		})
		// The handshake orders the failure after okTool completes, so the
		// round demonstrably held a finished sibling before it was dropped.
		okDone := make(chan struct{})
		defineTool(r, "boomTool", "always fails",
			func(ctx context.Context, in map[string]any) (string, error) {
				<-okDone
				return "", errors.New("boom")
			})
		defineTool(r, "okTool", "succeeds",
			func(ctx context.Context, in map[string]any) (string, error) {
				defer close(okDone)
				return "fine", nil
			})

		resp, err := Generate(testCtx, r,
			WithModelName("test/twoTools"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "boomTool"), LookupTool(r, "okTool")),
		)
		if !errors.Is(err, ErrToolFailed) {
			t.Fatalf("err = %v, want ErrToolFailed", err)
		}
		if resp == nil {
			t.Fatal("response is nil, want the loop's partial response")
		}
		if resp.FinishReason != FinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonFailed)
		}
		// okTool finished, but its output cannot be handed back on its own:
		// the round's other request has no response, and a conversation that
		// ends there is one no provider accepts.
		if resp.Message != nil {
			t.Errorf("Message = %v, want nil: the round goes with the tool that failed", resp.Message)
		}
		if got := len(resp.ToolRequests()); got != 0 {
			t.Errorf("ToolRequests() = %d parts, want none", got)
		}
		history := resp.History()
		if len(history) != 1 || history[0].Role != RoleUser {
			t.Errorf("History() = %d messages ending in %v, want the user message alone", len(history), history[len(history)-1].Role)
		}
	})

	t.Run("invalid structured output returns the full response", func(t *testing.T) {
		r := badJSONSetup(t)

		resp, err := Generate(testCtx, r,
			WithModelName("test/badJSON"),
			WithPrompt("start"),
			WithOutputType(StructuredResponse{}),
		)
		if !errors.Is(err, status.ErrInvalidOutput) {
			t.Fatalf("err = %v, want ErrInvalidOutput", err)
		}
		if resp == nil {
			t.Fatal("response is nil, want the model's full response")
		}
		// The model finished; only post-processing failed. The response keeps
		// the model's own finish reason and raw output.
		if resp.FinishReason != FinishReasonStop {
			t.Errorf("FinishReason = %q, want the model's own %q", resp.FinishReason, FinishReasonStop)
		}
		if got := resp.Text(); got != "this is not json" {
			t.Errorf("Text() = %q, want the raw model output", got)
		}
	})

	t.Run("GenerateData returns the partial response with the error", func(t *testing.T) {
		r := badJSONSetup(t)

		out, resp, err := GenerateData[StructuredResponse](testCtx, r,
			WithModelName("test/badJSON"),
			WithPrompt("start"),
		)
		if !errors.Is(err, status.ErrInvalidOutput) {
			t.Fatalf("err = %v, want ErrInvalidOutput", err)
		}
		if out != (StructuredResponse{}) {
			t.Errorf("output = %+v, want the zero value", out)
		}
		if resp == nil || resp.Text() != "this is not json" {
			t.Errorf("response = %v, want the raw model output", resp)
		}
	})

	t.Run("GenerateText returns the partial text", func(t *testing.T) {
		r := badJSONSetup(t)

		text, err := GenerateText(testCtx, r,
			WithModelName("test/badJSON"),
			WithPrompt("start"),
			WithOutputType(StructuredResponse{}),
		)
		if !errors.Is(err, status.ErrInvalidOutput) {
			t.Fatalf("err = %v, want ErrInvalidOutput", err)
		}
		if text != "this is not json" {
			t.Errorf("text = %q, want the raw model output", text)
		}
	})

	t.Run("a hook dropping the response still yields the partial", func(t *testing.T) {
		r := loopSetup(t)
		drop := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapGenerate: func(ctx context.Context, p *GenerateParams, next GenerateNext) (*ModelResponse, error) {
					resp, err := next(ctx, p)
					if err != nil {
						return nil, err // The common reflex that loses the response.
					}
					return resp, nil
				},
			}, nil
		})

		resp, err := Generate(testCtx, r,
			WithModelName("test/loopModel"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "myTool")),
			WithMaxTurns(1),
			WithUse(drop),
		)
		if !errors.Is(err, ErrMaxTurnsExceeded) {
			t.Fatalf("err = %v, want ErrMaxTurnsExceeded", err)
		}
		if resp == nil {
			t.Fatal("response is nil, want the loop's recorded partial restored")
		}
		// The caller set the limit, so reaching it stopped the loop rather
		// than breaking it.
		if resp.FinishReason != FinishReasonAborted {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonAborted)
		}
		// One completed round: the model message the limit refused goes with
		// the round it opened, restored partial or not.
		if got := len(resp.History()); got != 3 {
			t.Errorf("History() has %d messages, want 3 (user, model, tool)", got)
		}
	})

	t.Run("an error outside a turn synthesizes a partial", func(t *testing.T) {
		r := loopSetup(t)
		deny := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapGenerate: func(ctx context.Context, p *GenerateParams, next GenerateNext) (*ModelResponse, error) {
					if p.Iteration == 1 {
						return nil, errors.New("hook denied")
					}
					return next(ctx, p)
				},
			}, nil
		})

		resp, err := Generate(testCtx, r,
			WithModelName("test/loopModel"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "myTool")),
			WithUse(deny),
		)
		errorContains(t, err, "hook denied")
		if resp == nil {
			t.Fatal("response is nil, want a synthesized partial")
		}
		if resp.FinishReason != FinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonFailed)
		}
		if resp.Message != nil {
			t.Errorf("Message = %v, want nil: no turn produced a message for this failure", resp.Message)
		}
		// The conversation entering the denied turn: user, model, tool.
		if got := len(resp.History()); got != 3 {
			t.Errorf("History() has %d messages, want 3", got)
		}
	})

	t.Run("the stream helpers yield the partial with the error", func(t *testing.T) {
		r := loopSetup(t)

		var last *ModelStreamValue
		var streamErr error
		for v, err := range GenerateStream(testCtx, r,
			WithModelName("test/loopModel"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "myTool")),
			WithMaxTurns(1),
		) {
			if err != nil {
				last, streamErr = v, err
			}
		}
		if !errors.Is(streamErr, ErrMaxTurnsExceeded) {
			t.Fatalf("err = %v, want ErrMaxTurnsExceeded", streamErr)
		}
		if last == nil || last.Response == nil {
			t.Fatal("stream yielded no response with its error, want the partial")
		}
		if !last.Done {
			t.Error("the failing value is not marked Done")
		}
		if got := len(last.Response.History()); got != 3 {
			t.Errorf("History() has %d messages, want 3 (user, model, tool)", got)
		}

		var typed *GenerateStreamValue[StructuredResponse, StructuredResponse]
		for v, err := range GenerateDataStream[StructuredResponse](testCtx, r,
			WithModelName("test/loopModel"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "myTool")),
			WithMaxTurns(1),
		) {
			if err != nil {
				typed, streamErr = v, err
			}
		}
		if !errors.Is(streamErr, ErrMaxTurnsExceeded) {
			t.Fatalf("typed err = %v, want ErrMaxTurnsExceeded", streamErr)
		}
		if typed == nil || typed.Response == nil {
			t.Fatal("typed stream yielded no response with its error, want the partial")
		}
		var zero StructuredResponse
		if typed.Output != zero {
			t.Errorf("Output = %v, want the zero value: the call produced none", typed.Output)
		}
	})
}

// TestGenerateLoopFailureHardening covers edge cases of the partial-response
// machinery: stale partials do not survive recovered failures, sibling
// outcomes (interrupts, resolved restarts) survive into partials and
// resumes, and the model layer's own partial responses are adopted.
func TestGenerateLoopFailureHardening(t *testing.T) {
	t.Parallel()

	t.Run("a recovered failure does not leak a stale partial", func(t *testing.T) {
		r := newTestRegistry(t)
		calls := 0
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/flakyThenTool",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				calls++
				if calls == 1 {
					return nil, errors.New("transient model error")
				}
				return &ModelResponse{Request: req, Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "myTool", Input: map[string]any{}})},
				}}, nil
			},
		})
		defineTool(r, "myTool", "A test tool",
			func(ctx context.Context, in map[string]any) (string, error) { return "ok", nil })

		retryThenDeny := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapGenerate: func(ctx context.Context, p *GenerateParams, next GenerateNext) (*ModelResponse, error) {
					if p.Iteration == 1 {
						return nil, errors.New("budget denied")
					}
					resp, err := next(ctx, p)
					if err != nil {
						return next(ctx, p) // Retry the turn once.
					}
					return resp, nil
				},
			}, nil
		})

		resp, err := Generate(testCtx, r,
			WithModelName("test/flakyThenTool"),
			WithPrompt("start"),
			WithTools(LookupTool(r, "myTool")),
			WithUse(retryThenDeny),
		)
		errorContains(t, err, "budget denied")
		if resp == nil {
			t.Fatal("response is nil, want a synthesized partial")
		}
		if !strings.Contains(resp.FinishMessage, "budget denied") {
			t.Errorf("FinishMessage = %q, want the current failure, not the recovered one", resp.FinishMessage)
		}
		// The conversation entering the denied turn: user, model, tool. The
		// recovered turn-0 failure must not regress it to just the user
		// message.
		if got := len(resp.History()); got != 3 {
			t.Errorf("History() has %d messages, want 3", got)
		}
	})

	t.Run("a sibling interrupt goes with the failed round", func(t *testing.T) {
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/interruptAndBoom",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Request: req, Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "pauser", Input: map[string]any{}}),
						NewToolRequestPart(&ToolRequest{Name: "boomTool", Input: map[string]any{}}),
					},
				}}, nil
			},
		})
		pauseDone := make(chan struct{})
		pauser := defineTool(r, "pauser", "interrupts",
			func(ctx context.Context, in map[string]any) (string, error) {
				defer close(pauseDone)
				return "", interruptErr(map[string]any{"reason": "approval"})
			})
		boom := defineTool(r, "boomTool", "fails after the interrupt arrived",
			func(ctx context.Context, in map[string]any) (string, error) {
				<-pauseDone
				return "", errors.New("boom")
			})

		resp, err := Generate(testCtx, r,
			WithModelName("test/interruptAndBoom"),
			WithPrompt("start"),
			WithTools(pauser, boom),
		)
		if !errors.Is(err, ErrToolFailed) {
			t.Fatalf("err = %v, want ErrToolFailed", err)
		}
		// An interrupt is a resume point only while its round can still be
		// answered. This one cannot, so it is dropped rather than handed
		// back as an interrupt the caller could never resolve.
		if got := len(resp.Interrupts()); got != 0 {
			t.Errorf("partial has %d interrupt parts, want none", got)
		}
		if resp.Message != nil {
			t.Errorf("Message = %v, want nil", resp.Message)
		}
		if got := len(resp.History()); got != 1 {
			t.Errorf("History() has %d messages, want 1 (the user message alone)", got)
		}
	})

	t.Run("response metadata survives a resume replay", func(t *testing.T) {
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/auditPlusInterrupt",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				for _, m := range req.Messages {
					if m.Role == RoleTool {
						return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
					}
				}
				return &ModelResponse{Request: req, Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "pauser", Input: map[string]any{}}),
						NewToolRequestPart(&ToolRequest{Name: "auditTool", Input: map[string]any{}}),
					},
				}}, nil
			},
		})
		pauser := defineTool(r, "pauser", "interrupts",
			func(ctx context.Context, in map[string]any) (string, error) {
				return "", interruptErr(map[string]any{"reason": "approval"})
			})
		audit := defineMultipartTool(r, "auditTool", "annotates its response",
			func(ctx context.Context, in map[string]any) (*MultipartToolResponse, error) {
				return &MultipartToolResponse{
					Output:   "ok",
					Metadata: map[string]any{"audit": "checked"},
				}, nil
			})

		res, err := Generate(testCtx, r,
			WithModelName("test/auditPlusInterrupt"),
			WithPrompt("start"),
			WithTools(pauser, audit),
		)
		assertNoError(t, err)
		if res.FinishReason != FinishReasonInterrupted {
			t.Fatalf("FinishReason = %q, want interrupted", res.FinishReason)
		}

		respond := respondPart(res.Interrupts()[0], "approved", nil)
		resumed, err := Generate(testCtx, r,
			WithModelName("test/auditPlusInterrupt"),
			WithMessages(res.History()...),
			WithTools(pauser, audit),
			WithResume(respond),
		)
		assertNoError(t, err)

		var auditResp *Part
		for _, m := range resumed.History() {
			if m.Role != RoleTool {
				continue
			}
			for _, p := range m.Content {
				if p.IsToolResponse() && p.ToolResponse.Name == "auditTool" {
					auditResp = p
				}
			}
		}
		if auditResp == nil {
			t.Fatal("resumed history has no tool response for auditTool")
		}
		if auditResp.Metadata["audit"] != "checked" {
			t.Errorf("replayed metadata = %v, want the tool's own audit key restored", auditResp.Metadata)
		}
		if auditResp.Metadata["source"] != "pending" {
			t.Errorf("replayed metadata = %v, want source pending kept", auditResp.Metadata)
		}
	})

	t.Run("the model layer's accounting outlives its dropped message", func(t *testing.T) {
		r := newTestRegistry(t)
		defineFakeModel(t, r, fakeModelConfig{name: "test/plainModel"})

		partialModel := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
					return &ModelResponse{
						Message: NewModelTextMessage("half an answer"),
						Usage:   &GenerationUsage{OutputTokens: 7},
					}, errors.New("model died")
				},
			}, nil
		})

		resp, err := Generate(testCtx, r,
			WithModelName("test/plainModel"),
			WithPrompt("start"),
			WithUse(partialModel),
		)
		errorContains(t, err, "model died")
		// The tokens were spent, so the accounting rides back; the message
		// they produced does not, since the call did not finish.
		if resp.Message != nil {
			t.Errorf("Message = %v, want nil", resp.Message)
		}
		if resp.Usage == nil || resp.Usage.OutputTokens != 7 {
			t.Errorf("Usage = %+v, want the model layer's accounting kept", resp.Usage)
		}
		if resp.FinishReason != FinishReasonFailed {
			t.Errorf("FinishReason = %q, want %q", resp.FinishReason, FinishReasonFailed)
		}
	})

	t.Run("restarted interrupt with no metadata is still an interrupt", func(t *testing.T) {
		r := newTestRegistry(t)
		calls := 0
		fragile := defineTool(r, "fragile", "always interrupts",
			func(ctx context.Context, in map[string]any) (string, error) {
				calls++
				return "", interruptErr(nil)
			})
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/reinterrupt",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Request: req, Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "fragile", Input: map[string]any{}})},
				}}, nil
			},
		})

		res, err := Generate(testCtx, r,
			WithModelName("test/reinterrupt"),
			WithPrompt("start"),
			WithTools(fragile),
		)
		assertNoError(t, err)

		restart := restartPart(res.Interrupts()[0], nil, nil)
		resumed, err := Generate(testCtx, r,
			WithModelName("test/reinterrupt"),
			WithMessages(res.History()...),
			WithTools(fragile),
			WithResume(restart),
		)
		assertNoError(t, err)
		if resumed.FinishReason != FinishReasonInterrupted {
			t.Errorf("FinishReason = %q, want interrupted", resumed.FinishReason)
		}
		if got := len(resumed.Interrupts()); got != 1 {
			t.Errorf("Interrupts() = %d parts, want the metadata-free interrupt detectable", got)
		}
		if got := len(resumed.History()); got != len(res.History()) {
			t.Errorf("History() has %d messages, want %d", got, len(res.History()))
		}
		if calls != 2 {
			t.Errorf("tool ran %d times, want 2", calls)
		}
	})

	t.Run("re-interrupt preserves resolved siblings", func(t *testing.T) {
		r := newTestRegistry(t)
		aCalls, bCalls := 0, 0
		toolA := defineTool(r, "toolA", "interrupts once, then succeeds",
			func(ctx context.Context, in map[string]any) (string, error) {
				aCalls++
				if aCalls == 1 {
					return "", interruptErr(map[string]any{"which": "A"})
				}
				return "A done", nil
			})
		toolB := defineTool(r, "toolB", "always interrupts",
			func(ctx context.Context, in map[string]any) (string, error) {
				bCalls++
				return "", interruptErr(map[string]any{"which": "B"})
			})
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/twoInterrupts",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Request: req, Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "toolA", Input: map[string]any{}}),
						NewToolRequestPart(&ToolRequest{Name: "toolB", Input: map[string]any{}}),
					},
				}}, nil
			},
		})

		res, err := Generate(testCtx, r,
			WithModelName("test/twoInterrupts"),
			WithPrompt("start"),
			WithTools(toolA, toolB),
		)
		assertNoError(t, err)

		var partA, partB *Part
		for _, p := range res.Interrupts() {
			switch p.ToolRequest.Name {
			case "toolA":
				partA = p
			case "toolB":
				partB = p
			}
		}
		resumed, err := Generate(testCtx, r,
			WithModelName("test/twoInterrupts"),
			WithMessages(res.History()...),
			WithTools(toolA, toolB),
			WithResume(restartPart(partA, nil, nil), restartPart(partB, nil, nil)),
		)
		assertNoError(t, err)
		if resumed.FinishReason != FinishReasonInterrupted {
			t.Errorf("FinishReason = %q, want interrupted by toolB", resumed.FinishReason)
		}
		var resolvedA *Part
		for _, p := range resumed.Message.Content {
			if p.IsToolRequest() && p.ToolRequest.Name == "toolA" {
				resolvedA = p
			}
		}
		if resolvedA == nil {
			t.Fatal("toolA's request part missing from the partial")
		}
		if resolvedA.Metadata["pendingOutput"] != "A done" {
			t.Errorf("toolA pendingOutput = %v, want its completed output preserved", resolvedA.Metadata["pendingOutput"])
		}
	})
}
