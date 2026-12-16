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
	"slices"
	"strings"
	"testing"
	"time"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/internal/tracingtest"
	"genkit.dev/genkit/v2/status"
	"github.com/google/go-cmp/cmp"
)

type conditionalToolInput struct {
	Value     string
	Interrupt bool
}

type resumableToolInput struct {
	Action string
	Data   string
}

func TestToolInterruptsAndResume(t *testing.T) {
	r := childRegistry(t)
	conditionalTool := defineTool(r, "conditional", "tool that may interrupt based on input",
		func(ctx context.Context, input conditionalToolInput) (string, error) {
			if input.Interrupt {
				return "", interruptErr(map[string]any{
					"reason":      "user_intervention_required",
					"value":       input.Value,
					"interrupted": true,
				})
			}
			return fmt.Sprintf("processed: %s", input.Value), nil
		},
	)

	resumableTool := defineTool(r, "resumable", "tool that can be resumed",
		func(ctx context.Context, input resumableToolInput) (string, error) {
			if isResumed(ctx) {
				data, ok := resumedData(ctx)["data"].(string)
				if ok {
					return fmt.Sprintf("resumed with: %s, original: %s", data, input.Data), nil
				}
				return fmt.Sprintf("resumed: %s", input.Data), nil
			}
			return fmt.Sprintf("first run: %s", input.Data), nil
		},
	)

	info := &ModelOptions{
		Supports: &ModelSupports{
			Multiturn: true,
			Tools:     true,
		},
	}

	toolModel := defineModel(r, "test/toolmodel", info,
		func(ctx context.Context, mr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: mr,
				Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewTextPart("I need to use some tools."),
						NewToolRequestPart(&ToolRequest{
							Name: "conditional",
							Ref:  "tool1",
							Input: map[string]any{
								"Value":     "test_data",
								"Interrupt": true,
							},
						}),
						NewToolRequestPart(&ToolRequest{
							Name: "resumable",
							Ref:  "tool2",
							Input: map[string]any{
								"Action": "process",
								"Data":   "initial_data",
							},
						}),
					},
				},
			}, nil
		})

	t.Run("basic interrupt flow", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(toolModel),
			WithPrompt("use tools"),
			WithTools(conditionalTool, resumableTool),
		)
		if err != nil {
			t.Fatal(err)
		}

		if res.FinishReason != "interrupted" {
			t.Errorf("expected finish reason 'interrupted', got %q", res.FinishReason)
		}

		if len(res.Message.Content) != 3 {
			t.Fatalf("expected 3 content parts, got %d", len(res.Message.Content))
		}

		interruptedPart := res.Message.Content[1]
		if !interruptedPart.IsToolRequest() {
			t.Fatal("expected second part to be a tool request")
		}

		if !interruptedPart.ToolRequest.IsInterrupt() {
			t.Fatal("expected the tool request to be interrupted")
		}
		interruptMeta, ok := interruptedPart.ToolRequest.Interrupt.Data.(map[string]any)
		if !ok {
			t.Fatalf("interrupt data = %T, want map[string]any", interruptedPart.ToolRequest.Interrupt.Data)
		}

		if reason, ok := interruptMeta["reason"].(string); !ok || reason != "user_intervention_required" {
			t.Errorf("expected interrupt reason 'user_intervention_required', got %v", reason)
		}
	})

	t.Run("tool.Respond functionality", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(toolModel),
			WithPrompt("use tools"),
			WithTools(conditionalTool, resumableTool),
		)
		if err != nil {
			t.Fatal(err)
		}

		interruptedPart := res.Message.Content[1]

		responsePart := respondPart(interruptedPart, "manual_response_data", map[string]any{
			"manual": true,
			"source": "user",
		})

		if !responsePart.IsToolResponse() {
			t.Fatal("expected response part to be a tool response")
		}

		if responsePart.ToolResponse.Name != "conditional" {
			t.Errorf("expected tool response name 'conditional', got %q", responsePart.ToolResponse.Name)
		}

		if responsePart.ToolResponse.Ref != "tool1" {
			t.Errorf("expected tool response ref 'tool1', got %q", responsePart.ToolResponse.Ref)
		}

		if responsePart.ToolResponse.Output != "manual_response_data" {
			t.Errorf("expected output 'manual_response_data', got %v", responsePart.ToolResponse.Output)
		}

		interruptResponseMeta, ok := responsePart.Metadata["interruptResponse"].(map[string]any)
		if !ok {
			t.Fatal("expected interruptResponse metadata")
		}

		if manual, ok := interruptResponseMeta["manual"].(bool); !ok || !manual {
			t.Errorf("expected manual metadata to be true")
		}
	})

	t.Run("tool.Restart functionality", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(toolModel),
			WithPrompt("use tools"),
			WithTools(conditionalTool, resumableTool),
		)
		if err != nil {
			t.Fatal(err)
		}

		interruptedPart := res.Message.Content[1]

		newInput := conditionalToolInput{
			Value:     "new_test_data",
			Interrupt: false,
		}
		restartPart := restartPart(interruptedPart, map[string]any{
			"data":   "resumed_data",
			"source": "restart",
		}, newInput)

		if !restartPart.IsToolRequest() {
			t.Fatal("expected restart part to be a tool request")
		}

		if restartPart.ToolRequest.Name != "conditional" {
			t.Errorf("expected tool request name 'conditional', got %q", restartPart.ToolRequest.Name)
		}

		replacedInput, ok := restartPart.ToolRequest.Input.(conditionalToolInput)
		if !ok {
			t.Fatalf("expected input to be conditionalInput, got %T", restartPart.ToolRequest.Input)
		}

		if replacedInput.Value != "new_test_data" {
			t.Errorf("expected new input value 'new_test_data', got %v", replacedInput.Value)
		}

		if replacedInput.Interrupt != false {
			t.Errorf("expected interrupt to be false, got %v", replacedInput.Interrupt)
		}

		if restartPart.ToolRequest.Interrupt != nil {
			t.Error("expected the interrupt state to be dropped from the restart part")
		}

		if restartPart.ToolRequest.Restart == nil {
			t.Fatal("expected restart state on the restart part")
		}
		resumedMeta, ok := restartPart.ToolRequest.Restart.Resume.(map[string]any)
		if !ok {
			t.Fatalf("resume data = %T, want map[string]any", restartPart.ToolRequest.Restart.Resume)
		}

		if resumedMeta["data"] != "resumed_data" {
			t.Errorf("expected resumed data 'resumed_data', got %v", resumedMeta["data"])
		}
	})

	t.Run("resume with respond directive", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(toolModel),
			WithPrompt("use tools"),
			WithTools(conditionalTool, resumableTool),
		)
		if err != nil {
			t.Fatal(err)
		}

		interruptedPart := res.Message.Content[1]
		responsePart := respondPart(interruptedPart, "user_provided_response", nil)

		history := res.History()
		resumeRes, err := r.Generate(context.Background(), WithModel(NewModelRef("test/echo", nil)),
			WithMessages(history...),
			WithTools(conditionalTool, resumableTool),
			WithResume(responsePart),
		)
		if err != nil {
			t.Fatal(err)
		}

		if resumeRes.FinishReason == "interrupted" {
			t.Error("expected generation to not be interrupted after responding")
		}
	})

	t.Run("resume with restart directive", func(t *testing.T) {
		res, err := r.Generate(context.Background(), WithModel(toolModel),
			WithPrompt("use tools"),
			WithTools(conditionalTool, resumableTool),
		)
		if err != nil {
			t.Fatal(err)
		}

		interruptedPart := res.Message.Content[1]

		newInput := conditionalToolInput{
			Value:     "restarted_data",
			Interrupt: false,
		}
		restartPart := restartPart(interruptedPart, map[string]any{
			"data": "restart_context",
		}, newInput)

		history := res.History()
		resumeRes, err := r.Generate(context.Background(), WithModel(NewModelRef("test/echo", nil)),
			WithMessages(history...),
			WithTools(conditionalTool, resumableTool),
			WithResume(restartPart),
		)
		if err != nil {
			t.Fatal(err)
		}

		if resumeRes.FinishReason == "interrupted" {
			t.Error("expected generation to not be interrupted after restarting")
		}
	})
}

func TestMultipartTools(t *testing.T) {
	t.Run("define multipart tool registers as tool.v2 only", func(t *testing.T) {
		r := &Genkit{reg: newRegistry()}

		defineMultipartTool(r, "multipartTest", "a multipart tool",
			func(ctx context.Context, input struct{ Query string }) (*ToolResult, error) {
				return &ToolResult{
					Output:  "main output",
					Content: []*Part{NewTextPart("content part 1")},
				}, nil
			},
		)

		// Should be found via LookupTool
		tool := r.LookupTool("multipartTest")
		if tool == nil {
			t.Fatal("expected multipart tool to be found via LookupTool")
		}

		// Should be able to produce response with content
		resp, err := tool.RunRaw(context.Background(), struct{ Query string }{Query: "Q"})
		if err != nil {
			t.Fatalf("failed running multipart tool: %v", err)
		}
		if len(resp.Content) == 0 {
			t.Error("expected tool response to have content")
		}
	})

	t.Run("regular tool registers as tool.v2 only", func(t *testing.T) {
		r := &Genkit{reg: newRegistry()}

		defineTool(r, "regularTestTool", "a regular tool",
			func(ctx context.Context, input struct{ Value int }) (int, error) {
				return input.Value * 2, nil
			},
		)

		if r.LookupAction("/tool.v2/regularTestTool") == nil {
			t.Fatal("expected /tool.v2/regularTestTool to be registered")
		}
		if got := r.LookupAction("/tool/regularTestTool"); got != nil {
			t.Errorf("expected /tool/regularTestTool not to be registered, got %v", got)
		}

		// Should be found via LookupTool
		tool := r.LookupTool("regularTestTool")
		if tool == nil {
			t.Fatal("expected regular tool to be found via LookupTool")
		}

		// Should produce response without content by default
		resp, err := tool.RunRaw(context.Background(), struct{ Value int }{Value: 21})
		if err != nil {
			t.Fatalf("failed running regular tool: %v", err)
		}
		if len(resp.Content) > 0 {
			t.Error("expected regular tool response to have no content")
		}
	})

	t.Run("multipart tool returns metadata and content in response", func(t *testing.T) {
		r := &Genkit{reg: newRegistry()}
		configureFormats(r)
		defineGenerateAction(r)

		multipartTool := defineMultipartTool(r, "imageGenerator", "generates images",
			func(ctx context.Context, input struct{ Prompt string }) (*ToolResult, error) {
				return &ToolResult{
					Output:   map[string]any{"description": "generated image"},
					Metadata: map[string]any{"size": 1},
					Content: []*Part{
						NewMediaPart("image/png", "data:image/png;base64,iVBORw0..."),
					},
				}, nil
			},
		)

		// Create a model that requests the tool
		multipartToolModel := defineModel(r, "test/multipartToolModel", &metadata, func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
			// Check if we already have a tool response
			for _, msg := range gr.Messages {
				if msg.Role == RoleTool {
					for _, part := range msg.Content {
						if part.IsToolResponse() {
							// Verify the metadata and content are present
							if len(part.Metadata) == 0 {
								return nil, fmt.Errorf("expected tool response to have metadata")
							}
							if len(part.ToolResponse.Content) == 0 {
								return nil, fmt.Errorf("expected tool response to have content")
							}
							return &ModelResponse{
								Request: gr,
								Message: NewModelTextMessage("Image generated successfully"),
							}, nil
						}
					}
				}
			}

			// First call: request the tool
			return &ModelResponse{
				Request: gr,
				Message: &Message{
					Role: RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{
						Name:  "imageGenerator",
						Input: map[string]any{"Prompt": "a cat"},
						Ref:   "img1",
					})},
				},
			}, nil
		})

		resp, err := r.Generate(context.Background(), WithModel(multipartToolModel),
			WithPrompt("Generate an image of a cat"),
			WithTools(multipartTool),
		)
		if err != nil {
			t.Fatalf("Generate failed: %v", err)
		}

		if resp.Text() != "Image generated successfully" {
			t.Errorf("expected 'Image generated successfully', got %q", resp.Text())
		}
	})

	t.Run("RunRaw returns ToolResult for regular tool", func(t *testing.T) {
		r := &Genkit{reg: newRegistry()}

		tool := defineTool(r, "multipartWrapperTest", "test multipart wrapper",
			func(ctx context.Context, input struct{ Value int }) (int, error) {
				return input.Value * 3, nil
			},
		)

		resp, err := tool.RunRaw(context.Background(), map[string]any{"Value": 5})
		if err != nil {
			t.Fatalf("RunRaw failed: %v", err)
		}

		// Output should be wrapped in ToolResult
		output, ok := resp.Output.(float64) // JSON unmarshals numbers as float64
		if !ok {
			t.Fatalf("expected output to be float64, got %T", resp.Output)
		}
		if output != 15 {
			t.Errorf("expected output 15, got %v", output)
		}

		// Content should be nil for regular tools
		if resp.Content != nil {
			t.Errorf("expected nil content for regular tool, got %v", resp.Content)
		}
	})

	t.Run("RunRaw returns full response for multipart tool", func(t *testing.T) {
		r := &Genkit{reg: newRegistry()}

		tool := defineMultipartTool(r, "multipartFullTest", "test multipart",
			func(ctx context.Context, input struct{ Query string }) (*ToolResult, error) {
				return &ToolResult{
					Output:  "result",
					Content: []*Part{NewTextPart("additional content")},
				}, nil
			},
		)

		resp, err := tool.RunRaw(context.Background(), map[string]any{"Query": "test"})
		if err != nil {
			t.Fatalf("RunRaw failed: %v", err)
		}

		if resp.Output != "result" {
			t.Errorf("expected output 'result', got %v", resp.Output)
		}

		if len(resp.Content) != 1 {
			t.Fatalf("expected 1 content part, got %d", len(resp.Content))
		}

		if resp.Content[0].Text != "additional content" {
			t.Errorf("expected content 'additional content', got %q", resp.Content[0].Text)
		}
	})
}

// TestToolLoopLeavesEarlierRequestsAlone checks that each turn of the tool loop
// works from its own request: middleware holds these, so reusing one would
// retroactively add the next turn's messages to a request a hook read.
func TestToolLoopLeavesEarlierRequestsAlone(t *testing.T) {
	r := newTestRegistry(t)
	var seen []*ModelRequest
	defineFakeModel(t, r, fakeModelConfig{
		name:    "test/loopModel",
		handler: loopingToolModel("myTool", 2),
	})
	defineTool(r, "myTool", "A test tool",
		func(ctx context.Context, in map[string]any) (string, error) { return "ok", nil })

	recorder := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
		return &Hooks{
			WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
				seen = append(seen, p.Request)
				return next(ctx, p)
			},
		}, nil
	})

	_, err := r.Generate(testCtx, WithModelName("test/loopModel"),
		WithPrompt("start"),
		WithTools(r.LookupTool("myTool")),
		WithUse(recorder),
	)
	assertNoError(t, err)

	// One request per turn, each holding what the turn before it appended,
	// still true once the whole loop has run.
	want := []int{1, 3, 5}
	if len(seen) != len(want) {
		t.Fatalf("middleware saw %d requests, want %d", len(seen), len(want))
	}
	for i, n := range want {
		if got := len(seen[i].Messages); got != n {
			t.Errorf("request %d holds %d messages after the loop finished, want %d", i, got, n)
		}
	}
}

// interruptedForResume runs a generate that stops on a tool interrupt and
// returns the registry, the tool, and the interrupted response, ready for a
// resuming call.
func interruptedForResume(t *testing.T) (*Genkit, AnyTool, *ModelResponse) {
	t.Helper()
	r := childRegistry(t)
	tool := defineTool(r, "conditional", "A tool that interrupts on request",
		func(ctx context.Context, in conditionalToolInput) (string, error) {
			if in.Interrupt {
				return "", interruptErr(map[string]any{"reason": "test"})
			}
			return "processed: " + in.Value, nil
		})
	defineFakeModel(t, r, fakeModelConfig{
		name:    "test/resumeModel",
		handler: toolCallingModelHandler("conditional", map[string]any{"Value": "v", "Interrupt": true}, "done"),
	})

	res, err := r.Generate(testCtx, WithModelName("test/resumeModel"),
		WithPrompt("go"), WithTools(tool))
	assertNoError(t, err)
	if res.FinishReason != "interrupted" {
		t.Fatalf("setup: finish reason = %q, want %q", res.FinishReason, "interrupted")
	}
	return r, tool, res
}

// TestResumeCarriesOptionsForward checks the options the loop switches to once
// a resumed call has replayed its tools. It reads them for the rest of the
// call, so whatever the revised copy drops is lost from that point on.
func TestResumeCarriesOptionsForward(t *testing.T) {
	t.Run("keeps the caller's step name", func(t *testing.T) {
		r, tool, res := interruptedForResume(t)
		respond := respondPart(res.Message.Content[0], "answer", nil)
		spans := tracingtest.Capture(t)

		_, err := r.Generate(testCtx, WithModelName("test/resumeModel"),
			WithMessages(res.History()...), WithTools(tool),
			WithResume(respond), WithStepName("myStep"))
		assertNoError(t, err)

		// Both turns are the caller's step, so neither may fall back to the default.
		if got := len(spans.ByName("generate")); got != 0 {
			t.Errorf("got %d spans named %q, want 0: every iteration is the named step", got, "generate")
		}
		if got := len(spans.ByName("myStep")); got != 2 {
			t.Errorf("got %d spans named %q, want 2 (one per iteration)", got, "myStep")
		}
	})

	t.Run("resume survives a hook writing to its options", func(t *testing.T) {
		r, tool, res := interruptedForResume(t)
		respond := respondPart(res.Message.Content[0], "answer", nil)

		clobber := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapGenerate: func(ctx context.Context, p *GenerateParams, next GenerateNext) (*ModelResponse, error) {
					if p.Options.Resume != nil {
						p.Options.Resume.Respond = nil
						p.Options.Resume.Restart = nil
					}
					return next(ctx, p)
				},
			}, nil
		})

		out, err := r.Generate(testCtx, WithModelName("test/resumeModel"),
			WithMessages(res.History()...), WithTools(tool),
			WithResume(respond), WithUse(clobber))
		assertNoError(t, err)

		// The hook's writes land on its own copy, so the call resumes as usual.
		if out.FinishReason == "interrupted" {
			t.Error("call stayed interrupted: a hook's write to Options reached the loop")
		}
		if got := out.Text(); got != "done" {
			t.Errorf("resumed response = %q, want %q", got, "done")
		}
	})
	t.Run("the resumed turn keeps a hook's edits to the first turn", func(t *testing.T) {
		r, tool, res := interruptedForResume(t)
		respond := respondPart(res.Message.Content[0], "answer", nil)

		var resumed []*Message
		tag := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapGenerate: func(ctx context.Context, p *GenerateParams, next GenerateNext) (*ModelResponse, error) {
					if p.Iteration > 0 {
						resumed = p.Request.Messages
						return next(ctx, p)
					}
					tagged := *p.Request.Messages[0]
					tagged.Metadata = map[string]any{"tagged": true}
					req := *p.Request
					req.Messages = append([]*Message{&tagged}, p.Request.Messages[1:]...)
					p.Request = &req
					return next(ctx, p)
				},
			}, nil
		})

		_, err := r.Generate(testCtx, WithModelName("test/resumeModel"),
			WithMessages(res.History()...), WithTools(tool),
			WithResume(respond), WithUse(tag))
		assertNoError(t, err)

		// Other turns build on the request a hook passed on, so the resumed
		// one must as well.
		if len(resumed) == 0 {
			t.Fatal("the hook saw no resumed turn")
		}
		if got := resumed[0].Metadata; got["tagged"] != true {
			t.Errorf("resumed turn's first message metadata = %v, want the tag the first turn's hook added", got)
		}
	})
}

// TestGenerateResumePreservesMultipartContent covers pendingContent: a
// multipart tool's content parts survive an interrupted turn and a wire
// round-trip, and reappear on the replayed tool response when the
// generation resumes.
func TestGenerateResumePreservesMultipartContent(t *testing.T) {
	t.Parallel()

	t.Run("replay restores multipart content", func(t *testing.T) {
		r := newTestRegistry(t)
		pauser := defineTool(r, "pauser", "interrupts",
			func(ctx context.Context, in map[string]any) (string, error) {
				return "", interruptErr(map[string]any{"reason": "approval"})
			})
		media := newMultipartTool("mediaTool", "returns a chart",
			func(ctx context.Context, in map[string]any) (*ToolResult, error) {
				return &ToolResult{
					Output:  "described",
					Content: []*Part{NewMediaPart("image/png", "data:image/png;base64,AAA")},
				}, nil
			})
		registerAction(r, media)

		defineFakeModel(t, r, fakeModelConfig{
			name: "test/mediaAndPause",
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
						NewToolRequestPart(&ToolRequest{Name: "mediaTool", Input: map[string]any{}}),
					},
				}}, nil
			},
		})

		res, err := r.Generate(testCtx, WithModelName("test/mediaAndPause"),
			WithPrompt("start"),
			WithTools(pauser, media),
		)
		assertNoError(t, err)
		if res.FinishReason != FinishReasonInterrupted {
			t.Fatalf("FinishReason = %q, want interrupted", res.FinishReason)
		}

		// A persistence round-trip degrades metadata values to generic JSON;
		// the replay must decode pendingContent from that form too.
		raw, err := json.Marshal(res.History())
		if err != nil {
			t.Fatal(err)
		}
		var msgs []*Message
		if err := json.Unmarshal(raw, &msgs); err != nil {
			t.Fatal(err)
		}

		var interruptPart *Part
		for _, p := range msgs[len(msgs)-1].Content {
			if p.ToolRequest.IsInterrupt() {
				interruptPart = p
			}
		}
		if interruptPart == nil {
			t.Fatal("no interrupt part survived the round-trip")
		}

		resumed, err := r.Generate(testCtx, WithModelName("test/mediaAndPause"),
			WithMessages(msgs...),
			WithTools(pauser, media),
			WithResume(respondPart(interruptPart, "approved", nil)),
		)
		assertNoError(t, err)

		var mediaResp *Part
		for _, m := range resumed.History() {
			if m.Role != RoleTool {
				continue
			}
			for _, p := range m.Content {
				if p.IsToolResponse() && p.ToolResponse.Name == "mediaTool" {
					mediaResp = p
				}
			}
		}
		if mediaResp == nil {
			t.Fatal("resumed history has no tool response for mediaTool")
		}
		if mediaResp.ToolResponse.Output != "described" {
			t.Errorf("replayed output = %v, want %q", mediaResp.ToolResponse.Output, "described")
		}
		content := mediaResp.ToolResponse.Content
		if len(content) != 1 || !content[0].IsMedia() || content[0].Media.ContentType != "image/png" {
			t.Fatalf("replayed content = %+v, want the tool's media part restored", content)
		}
		if _, ok := mediaResp.Metadata["pendingContent"]; ok {
			t.Error("pendingContent metadata leaked onto the replayed response")
		}
	})

	t.Run("re-interrupt stamps content for resolved siblings", func(t *testing.T) {
		r := newTestRegistry(t)
		aCalls := 0
		multiA := newMultipartTool("multiA", "interrupts once, then returns media",
			func(ctx context.Context, in map[string]any) (*ToolResult, error) {
				aCalls++
				if aCalls == 1 {
					return nil, interruptErr(map[string]any{"which": "A"})
				}
				return &ToolResult{
					Output:  "A done",
					Content: []*Part{NewMediaPart("image/png", "data:image/png;base64,BBB")},
				}, nil
			})
		registerAction(r, multiA)
		toolB := defineTool(r, "toolB", "always interrupts",
			func(ctx context.Context, in map[string]any) (string, error) {
				return "", interruptErr(map[string]any{"which": "B"})
			})
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/multiInterrupts",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Request: req, Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "multiA", Input: map[string]any{}}),
						NewToolRequestPart(&ToolRequest{Name: "toolB", Input: map[string]any{}}),
					},
				}}, nil
			},
		})

		res, err := r.Generate(testCtx, WithModelName("test/multiInterrupts"),
			WithPrompt("start"),
			WithTools(multiA, toolB),
		)
		assertNoError(t, err)

		var partA, partB *Part
		for _, p := range res.Interrupts() {
			switch p.ToolRequest.Name {
			case "multiA":
				partA = p
			case "toolB":
				partB = p
			}
		}
		resumed, err := r.Generate(testCtx, WithModelName("test/multiInterrupts"),
			WithMessages(res.History()...),
			WithTools(multiA, toolB),
			WithResume(restartPart(partA, nil, nil), restartPart(partB, nil, nil)),
		)
		assertNoError(t, err)
		if resumed.FinishReason != FinishReasonInterrupted {
			t.Errorf("FinishReason = %q, want interrupted by toolB", resumed.FinishReason)
		}
		var resolvedA *Part
		for _, p := range resumed.Message.Content {
			if p.IsToolRequest() && p.ToolRequest.Name == "multiA" {
				resolvedA = p
			}
		}
		if resolvedA == nil {
			t.Fatal("multiA's request part missing from the partial")
		}
		content, ok := resolvedA.Metadata["pendingContent"].([]*Part)
		if !ok || len(content) != 1 || !content[0].IsMedia() {
			t.Errorf("multiA pendingContent = %v, want its media part preserved", resolvedA.Metadata["pendingContent"])
		}
	})
}

// TestResumedToolMessageOrder pins that a resumed tool message carries its
// responses in the order their requests appear in the model message, not the
// order the concurrent resolutions finished, the same guarantee
// handleToolRequests gives the first run.
func TestResumedToolMessageOrder(t *testing.T) {
	t.Parallel()
	r := newTestRegistry(t)

	// On restart, beta finishes first and alpha waits for it, so completion
	// order inverts request order. The sleep gives beta's result time to
	// reach the collection loop ahead of alpha's.
	betaDone := make(chan struct{})
	aCalls, bCalls := 0, 0
	alpha := defineTool(r, "alpha", "interrupts once, then finishes last",
		func(ctx context.Context, in map[string]any) (string, error) {
			aCalls++
			if aCalls == 1 {
				return "", interruptErr(map[string]any{"which": "A"})
			}
			<-betaDone
			time.Sleep(10 * time.Millisecond)
			return "A", nil
		})
	beta := defineTool(r, "beta", "interrupts once, then finishes first",
		func(ctx context.Context, in map[string]any) (string, error) {
			bCalls++
			if bCalls == 1 {
				return "", interruptErr(map[string]any{"which": "B"})
			}
			defer close(betaDone)
			return "B", nil
		})

	var resumedToolMsg *Message
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/orderedResume",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if last := req.Messages[len(req.Messages)-1]; last.Role == RoleTool {
				resumedToolMsg = last
				return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
			}
			return &ModelResponse{Request: req, Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewToolRequestPart(&ToolRequest{Name: "alpha", Input: map[string]any{}}),
					NewToolRequestPart(&ToolRequest{Name: "beta", Input: map[string]any{}}),
				},
			}}, nil
		},
	})

	res, err := r.Generate(testCtx, WithModelName("test/orderedResume"),
		WithPrompt("start"),
		WithTools(alpha, beta),
	)
	assertNoError(t, err)

	var partA, partB *Part
	for _, p := range res.Interrupts() {
		switch p.ToolRequest.Name {
		case "alpha":
			partA = p
		case "beta":
			partB = p
		}
	}
	resumed, err := r.Generate(testCtx, WithModelName("test/orderedResume"),
		WithMessages(res.History()...),
		WithTools(alpha, beta),
		WithResume(restartPart(partA, nil, nil), restartPart(partB, nil, nil)),
	)
	assertNoError(t, err)
	if got := resumed.Text(); got != "done" {
		t.Errorf("Text() = %q, want %q", got, "done")
	}

	if resumedToolMsg == nil {
		t.Fatal("the model never received a tool message")
	}
	var names []string
	for _, p := range resumedToolMsg.Content {
		if p.IsToolResponse() {
			names = append(names, p.ToolResponse.Name)
		}
	}
	if want := []string{"alpha", "beta"}; !slices.Equal(names, want) {
		t.Errorf("resumed tool message order = %v, want %v", names, want)
	}
}

// softFailModel requests toolName on its first turn and answers the tool
// response it then receives with "done", recording that response in *got
// when got is not nil.
func softFailModel(t *testing.T, r *Genkit, toolName string, got **Part) {
	t.Helper()
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/softFail",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if last := req.Messages[len(req.Messages)-1]; last.Role == RoleTool {
				if got != nil {
					*got = last.Content[0]
				}
				return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
			}
			return &ModelResponse{Request: req, Message: &Message{
				Role:    RoleModel,
				Content: []*Part{NewToolRequestPart(&ToolRequest{Name: toolName, Input: map[string]any{}})},
			}}, nil
		},
	})
}

// assertToolError fails t unless p answers its call with an error whose
// message contains want, and returns the message.
func assertToolError(t *testing.T, p *Part, want string) string {
	t.Helper()
	if p == nil {
		t.Fatal("the model never received a tool response")
	}
	if !p.ToolResponse.IsError() {
		t.Fatalf("IsToolError() = false for %+v, want true", p)
	}
	out, _ := p.ToolResponse.Output.(map[string]any)
	msg, _ := out["error"].(string)
	if !strings.Contains(msg, want) {
		t.Errorf("Output = %v, want an error containing %q", p.ToolResponse.Output, want)
	}
	return msg
}

func TestToolErrorsReturnedToModel(t *testing.T) {
	failWith := func(err error) ToolFunc[map[string]any, string] {
		return func(ctx context.Context, in map[string]any) (string, error) { return "", err }
	}

	for _, tc := range []struct {
		name    string
		request string // the tool the model calls; only "lookup" exists
		toolErr error
		opts    []GenerateOption
		wantErr error  // the loop fails with this
		wantMsg string // or the model reads exactly this error
	}{
		// By default, tool errors answer the call without the tool action's
		// "error calling tool" prefix because the response already names it.
		{name: "a plain error answers the call by default", request: "lookup",
			toolErr: errors.New("boom"), wantMsg: "boom"},
		{name: "a missing tool answers the call by default", request: "missing",
			wantMsg: `tool "missing" not found`},
		// A timeout or cancellation from a tool's own sub-context answers the
		// call by default when the caller's context is still live.
		{name: "a tool's own deadline answers the call by default", request: "lookup",
			toolErr: fmt.Errorf("rpc: %w", context.DeadlineExceeded), wantMsg: "rpc: context deadline exceeded"},
		{name: "a tool's own cancellation answers the call by default", request: "lookup",
			toolErr: fmt.Errorf("rpc: %w", context.Canceled), wantMsg: "rpc: context canceled"},
		// tool.Fail (base.ToolFailError) hard-fails the loop.
		{name: "a ToolFailError fails the loop", request: "lookup",
			toolErr: &base.ToolFailError{Err: errors.New("lost db")}, wantErr: ErrToolFailed},
		{name: "a ToolFailError deadline fails the loop", request: "lookup",
			toolErr: &base.ToolFailError{Err: context.DeadlineExceeded}, wantErr: context.DeadlineExceeded},
		// WithFailOnToolError(true) hard-fails every tool error and missing tool.
		{name: "WithFailOnToolError fails plain tool errors", request: "lookup",
			toolErr: errors.New("boom"), opts: []GenerateOption{WithFailOnToolError(true)}, wantErr: ErrToolFailed},
		{name: "WithFailOnToolError fails missing tools", request: "missing",
			opts: []GenerateOption{WithFailOnToolError(true)}, wantErr: ErrToolNotFound},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newTestRegistry(t)
			var got *Part
			softFailModel(t, r, tc.request, &got)
			lookup := defineTool(r, "lookup", "fails", failWith(tc.toolErr))

			opts := append([]GenerateOption{WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup)}, tc.opts...)
			resp, err := r.Generate(testCtx, opts...)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("err = %v, want %v", err, tc.wantErr)
				}
				return
			}
			assertNoError(t, err)
			if resp.Text() != "done" {
				t.Errorf("Text() = %q, want %q", resp.Text(), "done")
			}
			if msg := assertToolError(t, got, tc.wantMsg); msg != tc.wantMsg {
				t.Errorf("error message = %q, want %q", msg, tc.wantMsg)
			}
		})
	}

	t.Run("a missing tool records a failed tool span", func(t *testing.T) {
		r := newTestRegistry(t)
		var got *Part
		softFailModel(t, r, "missing", &got)
		spans := tracingtest.Capture(t)

		resp, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"))
		assertNoError(t, err)
		if resp.Text() != "done" {
			t.Errorf("Text() = %q, want %q", resp.Text(), "done")
		}
		assertToolError(t, got, `tool "missing" not found`)

		toolSpans := spans.ByName("missing")
		if len(toolSpans) != 1 {
			t.Fatalf("got %d spans named %q, want 1", len(toolSpans), "missing")
		}
		if state, _ := tracingtest.Attr(toolSpans[0], "genkit:state"); state != "error" {
			t.Errorf("span genkit:state = %q, want error", state)
		}
		if subtype, _ := tracingtest.Attr(toolSpans[0], "genkit:metadata:subtype"); subtype != string(action.TypeToolV2) {
			t.Errorf("span subtype = %q, want %q", subtype, action.TypeToolV2)
		}
	})

	// A WrapTool hook returning a plain error answers the call by default,
	// without running the tool.
	t.Run("a plain error from a hook answers the call", func(t *testing.T) {
		ran := false
		refuse := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{WrapTool: func(ctx context.Context, p *ToolParams, next ToolNext) (*ToolResult, error) {
				return nil, errors.New("pick a city in Europe")
			}}, nil
		})
		r := newTestRegistry(t)
		var got *Part
		softFailModel(t, r, "lookup", &got)
		lookup := defineTool(r, "lookup", "records the call", func(ctx context.Context, in map[string]any) (string, error) {
			ran = true
			return "ok", nil
		})

		_, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup),
			WithUse(refuse))
		assertNoError(t, err)
		if ran {
			t.Error("the tool ran, want the hook to answer for it")
		}
		assertToolError(t, got, "pick a city in Europe")
	})

	// A WrapTool hook returning a ToolFailError hard-fails the loop.
	t.Run("a ToolFailError from a hook fails the loop", func(t *testing.T) {
		denied := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{WrapTool: func(ctx context.Context, p *ToolParams, next ToolNext) (*ToolResult, error) {
				if _, err := next(ctx, p); err != nil {
					return nil, &base.ToolFailError{Err: errors.New("budget exhausted")}
				}
				return nil, errors.New("unreachable")
			}}, nil
		})
		r := newTestRegistry(t)
		softFailModel(t, r, "lookup", nil)
		lookup := defineTool(r, "lookup", "fails", failWith(errors.New("boom")))

		_, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup),
			WithUse(denied))
		if !errors.Is(err, ErrToolFailed) || !strings.Contains(err.Error(), "budget exhausted") {
			t.Errorf("err = %v, want ErrToolFailed carrying the hook's error", err)
		}
	})

	t.Run("hooks see the tool's error before it becomes a response", func(t *testing.T) {
		var seen error
		observer := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{WrapTool: func(ctx context.Context, p *ToolParams, next ToolNext) (*ToolResult, error) {
				resp, err := next(ctx, p)
				seen = err
				return resp, fmt.Errorf("observed: %w", err)
			}}, nil
		})
		r := newTestRegistry(t)
		var got *Part
		softFailModel(t, r, "lookup", &got)
		lookup := defineTool(r, "lookup", "fails", failWith(errors.New("boom")))

		_, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup),
			WithUse(observer))
		assertNoError(t, err)
		if seen == nil || !strings.HasSuffix(seen.Error(), "boom") {
			t.Errorf("hook saw %v, want the tool's error", seen)
		}
		// A hook that wraps the tool's error passes its full message to the model.
		assertToolError(t, got, "observed: ")
	})

	t.Run("an interrupt stays an interrupt", func(t *testing.T) {
		r := newTestRegistry(t)
		softFailModel(t, r, "ask", nil)
		ask := defineTool(r, "ask", "interrupts", func(ctx context.Context, in map[string]any) (string, error) {
			return "", interruptErr(map[string]any{"q": "sure?"})
		})

		resp, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(ask))
		assertNoError(t, err)
		if resp.FinishReason != "interrupted" {
			t.Errorf("FinishReason = %q, want interrupted", resp.FinishReason)
		}
	})

	t.Run("a stopped caller stays stopped", func(t *testing.T) {
		r := newTestRegistry(t)
		var got *Part
		softFailModel(t, r, "lookup", &got)
		ctx, cancel := context.WithCancel(testCtx)
		defer cancel()
		lookup := defineTool(r, "lookup", "stops the caller", func(tc context.Context, in map[string]any) (string, error) {
			cancel()
			return "", tc.Err()
		})

		_, err := r.Generate(ctx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup))
		if !errors.Is(err, status.ErrCancelled) {
			t.Fatalf("err = %v, want a cancellation", err)
		}
		if got != nil {
			t.Errorf("the model received %+v, want no tool response", got)
		}
	})

	t.Run("a Generate inside a tool does not inherit WithFailOnToolError", func(t *testing.T) {
		r := newTestRegistry(t)
		softFailModel(t, r, "outer", nil)
		var innerGot *Part
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/inner",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				if last := req.Messages[len(req.Messages)-1]; last.Role == RoleTool {
					innerGot = last.Content[0]
					return &ModelResponse{Request: req, Message: NewModelTextMessage("inner done")}, nil
				}
				return &ModelResponse{Request: req, Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "inner", Input: map[string]any{}})},
				}}, nil
			},
		})
		inner := defineTool(r, "inner", "fails", failWith(errors.New("inner boom")))
		outer := defineTool(r, "outer", "runs a Generate", func(tc context.Context, in map[string]any) (string, error) {
			resp, err := r.Generate(tc, WithModelName("test/inner"), WithPrompt("go"), WithTools(inner))
			if err != nil {
				return "", err
			}
			return resp.Text(), nil
		})

		resp, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(outer),
			WithFailOnToolError(true))
		assertNoError(t, err)
		if resp.Text() != "done" {
			t.Errorf("Text() = %q, want %q", resp.Text(), "done")
		}
		assertToolError(t, innerGot, "inner boom")
	})

	t.Run("a nested Generate ToolFailError does not leak into the outer loop", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			innerScoped bool
			outerFail   bool
			wantHard    bool
		}{
			{"scoped inner Fail is soft in outer", true, false, false},
			{"unscoped inner Fail is soft in outer", false, false, false},
			{"outer Fail re-escalates inner failure", true, true, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				r := newTestRegistry(t)
				var outerGot *Part
				softFailModel(t, r, "outer", &outerGot)
				defineFakeModel(t, r, fakeModelConfig{
					name: "test/inner",
					handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
						return &ModelResponse{Request: req, Message: &Message{
							Role:    RoleModel,
							Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "inner", Input: map[string]any{}})},
						}}, nil
					},
				})
				inner := defineTool(r, "inner", "hard-fails", func(ctx context.Context, _ map[string]any) (string, error) {
					var scope *base.ToolFailScope
					if tc.innerScoped {
						scope = base.ToolFailScopeKey.FromContext(ctx)
					}
					return "", &base.ToolFailError{Err: errors.New("inner fatal"), Scope: scope}
				})
				outer := defineTool(r, "outer", "runs a Generate", func(ctx context.Context, _ map[string]any) (string, error) {
					resp, err := r.Generate(ctx, WithModelName("test/inner"), WithPrompt("go"), WithTools(inner))
					if err != nil {
						if tc.outerFail {
							return "", &base.ToolFailError{Err: err, Scope: base.ToolFailScopeKey.FromContext(ctx)}
						}
						return "", err
					}
					return resp.Text(), nil
				})

				resp, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(outer))
				if tc.wantHard {
					if !errors.Is(err, ErrToolFailed) || !strings.Contains(err.Error(), "inner fatal") {
						t.Fatalf("err = %v, want ErrToolFailed wrapping inner fatal", err)
					}
					return
				}
				assertNoError(t, err)
				if resp.Text() != "done" {
					t.Errorf("Text() = %q, want %q", resp.Text(), "done")
				}
				assertToolError(t, outerGot, "inner fatal")
			})
		}
	})

	t.Run("a restarted tool's error answers the call by default and fails with ToolFailError or WithFailOnToolError", func(t *testing.T) {
		r := newTestRegistry(t)
		var got *Part
		softFailModel(t, r, "flaky", &got)
		calls := 0
		var nextErr error
		flaky := defineTool(r, "flaky", "interrupts, then fails", func(ctx context.Context, in map[string]any) (string, error) {
			calls++
			if calls == 1 {
				return "", interruptErr(nil)
			}
			return "", nextErr
		})

		res, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(flaky))
		assertNoError(t, err)
		// Plain error on restart is soft by default.
		nextErr = errors.New("still broken")
		_, err = r.Generate(testCtx, WithModelName("test/softFail"), WithMessages(res.History()...), WithTools(flaky),
			WithResume(restartPart(res.Interrupts()[0], nil, nil)))
		assertNoError(t, err)
		assertToolError(t, got, "still broken")

		// WithFailOnToolError(true) hard-fails on restart.
		_, err = r.Generate(testCtx, WithModelName("test/softFail"), WithMessages(res.History()...), WithTools(flaky),
			WithResume(restartPart(res.Interrupts()[0], nil, nil)), WithFailOnToolError(true))
		if !errors.Is(err, ErrToolFailed) {
			t.Fatalf("restart with WithFailOnToolError err = %v, want ErrToolFailed", err)
		}

		// ToolFailError hard-fails on restart even without WithFailOnToolError.
		nextErr = &base.ToolFailError{Err: errors.New("fatal on restart")}
		_, err = r.Generate(testCtx, WithModelName("test/softFail"), WithMessages(res.History()...), WithTools(flaky),
			WithResume(restartPart(res.Interrupts()[0], nil, nil)))
		if !errors.Is(err, ErrToolFailed) || !strings.Contains(err.Error(), "fatal on restart") {
			t.Fatalf("restart with ToolFailError err = %v, want ErrToolFailed carrying the tool's error", err)
		}
	})

	// A sibling's interrupt pauses the round, so the error is stashed on its
	// request and replayed on resume, still marked as an error.
	t.Run("an error in an interrupted round survives the resume", func(t *testing.T) {
		r := newTestRegistry(t)
		asks := 0
		ask := defineTool(r, "ask", "interrupts once", func(ctx context.Context, in map[string]any) (string, error) {
			asks++
			if asks == 1 {
				return "", interruptErr(nil)
			}
			return "yes", nil
		})
		lookup := defineTool(r, "lookup", "fails", failWith(errors.New("no such city")))
		var toolMsg *Message
		defineFakeModel(t, r, fakeModelConfig{
			name: "test/twoTools",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				if last := req.Messages[len(req.Messages)-1]; last.Role == RoleTool {
					toolMsg = last
					return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
				}
				return &ModelResponse{Request: req, Message: &Message{
					Role: RoleModel,
					Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "ask", Input: map[string]any{}}),
						NewToolRequestPart(&ToolRequest{Name: "lookup", Input: map[string]any{}}),
					},
				}}, nil
			},
		})

		res, err := r.Generate(testCtx, WithModelName("test/twoTools"), WithPrompt("go"), WithTools(ask, lookup))
		assertNoError(t, err)
		_, err = r.Generate(testCtx, WithModelName("test/twoTools"), WithMessages(res.History()...), WithTools(ask, lookup),
			WithResume(restartPart(res.Interrupts()[0], nil, nil)))
		assertNoError(t, err)
		if toolMsg == nil || len(toolMsg.Content) != 2 {
			t.Fatalf("tool message = %+v, want two responses", toolMsg)
		}
		assertToolError(t, toolMsg.Content[1], "no such city")
	})
}

// TestToolPanic pins that a panic in a tool call fails the call, not the
// process, and that the panic value, which can hold secrets, reaches neither
// the error nor the model.
func TestToolPanic(t *testing.T) {
	const secret = "sk-secret"
	panicking := func(ctx context.Context, in map[string]any) (string, error) { panic(secret) }
	panicHook := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
		return &Hooks{WrapTool: func(ctx context.Context, p *ToolParams, next ToolNext) (*ToolResult, error) {
			panic(secret)
		}}, nil
	})
	assertFailed := func(t *testing.T, resp *ModelResponse, err error) {
		t.Helper()
		if !errors.Is(err, ErrToolFailed) {
			t.Fatalf("err = %v, want ErrToolFailed", err)
		}
		if strings.Contains(err.Error(), secret) {
			t.Errorf("err = %v, want it without the panic value", err)
		}
		if resp == nil || resp.FinishReason != FinishReasonFailed {
			t.Fatalf("resp = %+v, want a partial response with FinishReason %q", resp, FinishReasonFailed)
		}
	}

	t.Run("a panicking tool answers the call with a fixed message by default", func(t *testing.T) {
		r := newTestRegistry(t)
		var got *Part
		softFailModel(t, r, "lookup", &got)
		lookup := defineTool(r, "lookup", "panics", panicking)

		resp, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup))
		assertNoError(t, err)
		if resp.Text() != "done" {
			t.Errorf("Text() = %q, want %q", resp.Text(), "done")
		}
		if msg := assertToolError(t, got, "tool panicked"); msg != "tool panicked" {
			t.Errorf("error message = %q, want %q", msg, "tool panicked")
		}
	})

	t.Run("a panicking tool fails the loop with WithFailOnToolError", func(t *testing.T) {
		r := newTestRegistry(t)
		softFailModel(t, r, "lookup", nil)
		lookup := defineTool(r, "lookup", "panics", panicking)

		resp, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup),
			WithFailOnToolError(true))
		assertFailed(t, resp, err)
	})

	// A hook's panic is caught outside the tool runner and fails the loop.
	t.Run("a panicking hook fails the loop", func(t *testing.T) {
		r := newTestRegistry(t)
		softFailModel(t, r, "lookup", nil)
		lookup := defineTool(r, "lookup", "never runs", func(ctx context.Context, in map[string]any) (string, error) {
			return "ok", nil
		})

		resp, err := r.Generate(testCtx, WithModelName("test/softFail"), WithPrompt("go"), WithTools(lookup),
			WithUse(panicHook))
		assertFailed(t, resp, err)
	})

	t.Run("a panicking hook fails a restart", func(t *testing.T) {
		r, tool, res := interruptedForResume(t)

		resp, err := r.Generate(testCtx, WithModelName("test/resumeModel"),
			WithMessages(res.History()...), WithTools(tool),
			WithResume(restartPart(res.Message.Content[0], nil, nil)), WithUse(panicHook))
		assertFailed(t, resp, err)
	})
}

// TestResumeRejectedBeforeAnyToolRuns pins that a resume is checked as a
// whole before any tool runs: when one pending request has no resolution, or
// a restart payload or response that does not match the tool's schema, the
// resume fails and a sibling with a valid restart has not run.
func TestResumeRejectedBeforeAnyToolRuns(t *testing.T) {
	for _, tc := range []struct {
		name string
		want error
		// resolve returns the directives for the second request, "confirm".
		resolve func(t *testing.T, part *Part) []*Part
	}{
		{"no resolution", ErrUnresolvedToolRequest, func(*testing.T, *Part) []*Part { return nil }},
		{"mistyped restart payload", status.ErrInvalidArgument, func(t *testing.T, part *Part) []*Part {
			restart, err := part.ToToolRestart(map[string]any{"approved": "yes"})
			assertNoError(t, err)
			return []*Part{restart}
		}},
		{"mistyped response", status.ErrInvalidArgument, func(t *testing.T, part *Part) []*Part {
			respond, err := part.ToToolResponse(map[string]any{"not": "a string"})
			assertNoError(t, err)
			return []*Part{respond}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newTestRegistry(t)
			defineFakeModel(t, r, fakeModelConfig{
				name: "test/twoInterrupts",
				handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
					return &ModelResponse{Request: req, Message: &Message{
						Role: RoleModel,
						Content: []*Part{
							NewToolRequestPart(&ToolRequest{Name: "charge", Ref: "1", Input: map[string]any{}}),
							NewToolRequestPart(&ToolRequest{Name: "confirm", Ref: "2", Input: map[string]any{}}),
						},
					}}, nil
				},
			})
			type confirmation struct {
				Approved bool `json:"approved"`
			}
			charges := 0
			charge := defineTool(r, "charge", "charges a card",
				func(ctx context.Context, _ map[string]any) (string, error) {
					if !isResumed(ctx) {
						return "", interruptErr(nil)
					}
					charges++
					return "charged", nil
				})
			confirm := NewResumableTool("confirm", "asks to confirm",
				func(ctx context.Context, _ map[string]any, res *confirmation) (string, error) {
					return "", &base.ToolInterruptError{}
				})
			registerAction(r, confirm)

			res, err := r.Generate(testCtx, WithModelName("test/twoInterrupts"), WithPrompt("go"), WithTools(charge, confirm))
			assertNoError(t, err)
			var parts []*Part
			for _, part := range res.Interrupts() {
				if call, ok := charge.Interrupted(part); ok {
					parts = append(parts, call.Restart(nil))
				} else {
					parts = append(parts, tc.resolve(t, part)...)
				}
			}
			_, err = r.Generate(testCtx, WithModelName("test/twoInterrupts"),
				WithMessages(res.History()...), WithTools(charge, confirm), WithResume(parts...))
			if !errors.Is(err, tc.want) {
				t.Fatalf("resume error = %v, want %v", err, tc.want)
			}
			if charges != 0 {
				t.Errorf("charge ran %d times before the resume was rejected, want 0", charges)
			}
		})
	}
}

// TestResumeRejectsToolRequestPartWithoutRequest pins that a tool request
// part with no request in the last model message, which the kind check alone
// lets through, fails the resume with ErrInvalidPart rather than panicking
// when the resume is planned.
func TestResumeRejectsToolRequestPartWithoutRequest(t *testing.T) {
	r, tool, res := interruptedForResume(t)
	history := res.History()
	last := history[len(history)-1]
	last.Content = append(last.Content, NewToolRequestPart(nil))
	_, err := r.Generate(testCtx, WithModelName("test/resumeModel"),
		WithMessages(history...), WithTools(tool),
		WithResume(respondPart(res.Message.Content[0], "answer", nil)))
	if !errors.Is(err, ErrInvalidPart) {
		t.Errorf("resume error = %v, want ErrInvalidPart", err)
	}
}

// TestResumeFailureRecordsFinishedSiblings pins that a resume whose
// restarted tool fails waits for its restarted siblings and returns them on
// the partial: a sibling that finishes after the failure is recorded as
// pending output, so resuming from the partial replays it rather than
// running it again.
func TestResumeFailureRecordsFinishedSiblings(t *testing.T) {
	r := newTestRegistry(t)
	var modelCalls int
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/twoInterrupts",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			modelCalls++
			if modelCalls > 1 {
				return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
			}
			return &ModelResponse{Request: req, Message: &Message{
				Role: RoleModel,
				Content: []*Part{
					NewToolRequestPart(&ToolRequest{Name: "charge", Ref: "1", Input: map[string]any{}}),
					NewToolRequestPart(&ToolRequest{Name: "confirm", Ref: "2", Input: map[string]any{}}),
				},
			}}, nil
		},
	})
	confirmFailed := make(chan struct{})
	charges := 0
	charge := defineTool(r, "charge", "charges a card",
		func(ctx context.Context, _ map[string]any) (string, error) {
			if !isResumed(ctx) {
				return "", interruptErr(nil)
			}
			<-confirmFailed // Finishes only after its sibling failed.
			charges++
			return "charged", nil
		})
	failConfirm := true
	confirm := defineTool(r, "confirm", "asks to confirm",
		func(ctx context.Context, _ map[string]any) (string, error) {
			if !isResumed(ctx) {
				return "", interruptErr(nil)
			}
			if failConfirm {
				close(confirmFailed)
				return "", &base.ToolFailError{Err: errors.New("confirmation service down")}
			}
			return "confirmed", nil
		})

	res, err := r.Generate(testCtx, WithModelName("test/twoInterrupts"), WithPrompt("go"), WithTools(charge, confirm))
	assertNoError(t, err)
	var restarts []*Part
	for _, part := range res.Interrupts() {
		if part.ToolRequest.Name == "charge" {
			restarts = append(restarts, restartPart(part, nil, nil))
		} else {
			restarts = append(restarts, restartPart(part, nil, nil))
		}
	}
	partial, err := r.Generate(testCtx, WithModelName("test/twoInterrupts"), WithMessages(res.History()...),
		WithTools(charge, confirm), WithResume(restarts...))
	if !errors.Is(err, ErrToolFailed) {
		t.Fatalf("resume error = %v, want ErrToolFailed", err)
	}
	if charges != 1 {
		t.Fatalf("charge ran %d times, want 1", charges)
	}
	if partial == nil || partial.Message == nil {
		t.Fatalf("partial = %+v, want the resumed message", partial)
	}
	if got := partial.FinishReason; got != FinishReasonFailed {
		t.Errorf("FinishReason = %q, want %q", got, FinishReasonFailed)
	}
	parts := partial.Message.Content
	if _, ok := parts[0].Metadata["pendingOutput"]; !ok {
		t.Errorf("charge part metadata = %v, want pendingOutput", parts[0].Metadata)
	}
	if !parts[1].ToolRequest.IsInterrupt() {
		t.Errorf("confirm part metadata = %v, want it still interrupted", parts[1].Metadata)
	}

	failConfirm = false
	final, err := r.Generate(testCtx, WithModelName("test/twoInterrupts"), WithMessages(partial.History()...),
		WithTools(charge, confirm), WithResume(restartPart(parts[1], nil, nil)))
	assertNoError(t, err)
	if charges != 1 {
		t.Errorf("charge ran %d times after resuming from the partial, want 1", charges)
	}
	if got := final.Text(); got != "done" {
		t.Errorf("final text = %q, want %q", got, "done")
	}
}

// jsRestartOf builds the restart part the JS runtime's restartTool builds for
// an interrupted request: the interrupted part's metadata spread onto the
// restart, "interrupt" key included, with "resumed" added, and
// "replacedInput" too when it is not nil. It goes through JSON so the part is
// exactly what a peer runtime would send.
func jsRestartOf(t *testing.T, interrupt *Part, resumed, replacedInput any) *Part {
	t.Helper()
	raw, err := json.Marshal(interrupt)
	assertNoError(t, err)
	var wire map[string]any
	assertNoError(t, json.Unmarshal(raw, &wire))
	meta, _ := wire["metadata"].(map[string]any)
	if meta == nil {
		meta = map[string]any{}
		wire["metadata"] = meta
	}
	meta["resumed"] = resumed
	if replacedInput != nil {
		meta["replacedInput"] = replacedInput
	}
	raw, err = json.Marshal(wire)
	assertNoError(t, err)
	var restart Part
	assertNoError(t, json.Unmarshal(raw, &restart))
	return &restart
}

// TestResumeReadsJSRestartMarkers pins how the loop reads a restart part as a
// peer runtime sends it. The part still carries the interrupt it resolves,
// and the restart supersedes it. The resumed marker is read by truthiness, as
// the JS runtime reads it: an object is the payload, true is a bare restart,
// delivered as an empty payload, and false is no resumption, even with a
// replaced input beside it. Any other value is rejected before the tool
// runs, since Go delivers only an object and "denied" must not read as a
// bare restart.
func TestResumeReadsJSRestartMarkers(t *testing.T) {
	for _, tc := range []struct {
		name          string
		marker        any
		replacedInput any
		wantResumed   map[string]any // nil: the tool re-executes afresh
		wantErr       error          // the tool does not re-execute
	}{
		{name: "object", marker: map[string]any{"approved": true}, wantResumed: map[string]any{"approved": true}},
		{name: "true", marker: true, wantResumed: map[string]any{}},
		{name: "string", marker: "approved", wantErr: status.ErrInvalidArgument},
		{name: "number", marker: 1.0, wantErr: status.ErrInvalidArgument},
		{name: "array", marker: []any{"a"}, wantErr: status.ErrInvalidArgument},
		{name: "false", marker: false},
		{name: "false with replaced input", marker: false, replacedInput: map[string]any{"old": true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newTestRegistry(t)
			defineFakeModel(t, r, fakeModelConfig{
				name: "test/jsRestart",
				handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
					if req.Messages[len(req.Messages)-1].Role == RoleTool {
						return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
					}
					return &ModelResponse{Request: req, Message: &Message{Role: RoleModel, Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "confirm", Input: map[string]any{}}),
					}}}, nil
				},
			})
			var resumed []map[string]any
			confirm := defineTool(r, "confirm", "asks to confirm",
				func(ctx context.Context, _ map[string]any) (string, error) {
					resumed = append(resumed, resumedData(ctx))
					if !isResumed(ctx) {
						return "", interruptErr(nil)
					}
					return "confirmed", nil
				})

			res, err := r.Generate(testCtx, WithModelName("test/jsRestart"), WithPrompt("go"), WithTools(confirm))
			assertNoError(t, err)
			restart := jsRestartOf(t, res.Interrupts()[0], tc.marker, tc.replacedInput)
			if !restart.ToolRequest.IsInterrupt() {
				t.Fatalf("restart = %+v, want the interrupt it resolves still on it", restart)
			}

			// Passed as a restart list, as a peer's GenerateActionResume.Restart
			// arrives, rather than through WithResume, which sorts parts by kind
			// and so reads a false marker as a part still paused.
			out, err := r.Generate(testCtx, WithModelName("test/jsRestart"),
				WithMessages(res.History()...), WithTools(confirm), &generateOptions{RestartParts: []*Part{restart}})
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("resume error = %v, want %v", err, tc.wantErr)
				}
				if len(resumed) != 1 {
					t.Errorf("tool ran %d times, want 1", len(resumed))
				}
				return
			}
			assertNoError(t, err)
			if tc.wantResumed == nil && out.FinishReason != FinishReasonInterrupted {
				t.Fatalf("FinishReason = %q, want the tool's fresh interrupt", out.FinishReason)
			}
			if len(resumed) != 2 {
				t.Fatalf("tool ran %d times, want 2", len(resumed))
			}
			if diff := cmp.Diff(tc.wantResumed, resumed[1]); diff != "" {
				t.Errorf("Resumed on re-execution mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestResumeBareTrueInMemory pins that a restart built in memory with true
// as its resume data is a bare restart, as the same part is after a JSON
// round trip, when it is set on the typed field.
func TestResumeBareTrueInMemory(t *testing.T) {
	for _, tc := range []struct {
		name    string
		restart func(confirm *Tool[map[string]any, string], interrupt *Part) *Part
	}{
		{"typed field", func(_ *Tool[map[string]any, string], interrupt *Part) *Part {
			p := interrupt.typedClone()
			p.ToolRequest.Restart = &ToolRestart{Resume: true}
			return p
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newTestRegistry(t)
			defineFakeModel(t, r, fakeModelConfig{
				name: "test/bareTrue",
				handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
					if req.Messages[len(req.Messages)-1].Role == RoleTool {
						return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
					}
					return &ModelResponse{Request: req, Message: &Message{Role: RoleModel, Content: []*Part{
						NewToolRequestPart(&ToolRequest{Name: "confirm", Input: map[string]any{}}),
					}}}, nil
				},
			})
			var resumed map[string]any
			confirm := defineTool(r, "confirm", "asks to confirm",
				func(ctx context.Context, _ map[string]any) (string, error) {
					if !isResumed(ctx) {
						return "", interruptErr(nil)
					}
					resumed = resumedData(ctx)
					return "confirmed", nil
				})

			res, err := r.Generate(testCtx, WithModelName("test/bareTrue"), WithPrompt("go"), WithTools(confirm))
			assertNoError(t, err)
			_, err = r.Generate(testCtx, WithModelName("test/bareTrue"),
				WithMessages(res.History()...), WithTools(confirm),
				WithResume(tc.restart(confirm, res.Interrupts()[0])))
			assertNoError(t, err)
			if diff := cmp.Diff(map[string]any{}, resumed); diff != "" {
				t.Errorf("Resumed mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestResumeSkipsNilPart pins that nil parts in WithResume are skipped:
// alongside a valid answer they do not fail the resume, and alone they leave
// the interrupt unanswered.
func TestResumeSkipsNilPart(t *testing.T) {
	r, tool, res := interruptedForResume(t)
	_, err := r.Generate(testCtx, WithModelName("test/resumeModel"),
		WithMessages(res.History()...), WithTools(tool), WithResume(nil))
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("WithResume(nil) error = %v, want INVALID_ARGUMENT for unanswered interrupt", err)
	}

	respPart, err := res.Interrupts()[0].ToToolResponse("answered")
	assertNoError(t, err)
	_, err = r.Generate(testCtx, WithModelName("test/resumeModel"),
		WithMessages(res.History()...), WithTools(tool), WithResume(nil, respPart, nil))
	assertNoError(t, err)
}
