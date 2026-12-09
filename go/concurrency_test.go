// Copyright 2026 Google LLC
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
	"encoding/json"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/internal/genkittest"
	"github.com/genkit-ai/genkit-go/v2/internal/tracingtest"
	"github.com/genkit-ai/genkit-go/v2/tool"
)

// TestConcurrentGenerateAndPromptIsolation hammers one shared Genkit instance,
// model, tool, prompt, and middleware with parallel Generate, GenerateStream,
// GenerateData, and Prompt.Execute requests, checking for data races and
// cross-request leakage.
func TestConcurrentGenerateAndPromptIsolation(t *testing.T) {
	t.Parallel()
	g := genkittest.MustInit(t)

	type echoIn struct {
		Tag string `json:"tag"`
	}
	type echoOut struct {
		Tag    string `json:"tag"`
		Result string `json:"result"`
	}

	tl := genkit.DefineTool(g, "tagEcho", "echoes a caller tag",
		func(ctx context.Context, in echoIn) (string, error) {
			return "tool:" + in.Tag, nil
		},
	)

	model := genkittest.DefineModelFunc(t, g, "test/concurrent-model",
		func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			// If a tool response is present, echo it back as JSON or text depending on output format.
			for _, m := range req.Messages {
				for _, p := range m.Content {
					if p.IsToolResponse() {
						outStr := fmt.Sprint(p.ToolResponse.Output)
						tag := strings.TrimPrefix(outStr, "tool:")
						if req.Output != nil && req.Output.Format == genkit.OutputFormatJSON {
							payload, _ := json.Marshal(echoOut{Tag: tag, Result: outStr})
							return &genkit.ModelResponse{
								Request: req,
								Message: &genkit.Message{Role: genkit.RoleModel, Content: []*genkit.Part{genkit.NewJSONPart(string(payload))}},
							}, nil
						}
						if cb != nil {
							for _, chunk := range []string{"ans:", tag} {
								if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(chunk)}}); err != nil {
									return nil, err
								}
							}
						}
						return &genkit.ModelResponse{
							Request: req,
							Message: genkit.NewModelTextMessage("ans:" + tag),
						}, nil
					}
				}
			}

			// First turn: extract caller tag from the last user message and invoke tool.
			var tag string
			for _, m := range req.Messages {
				if m.Role == genkit.RoleUser {
					tag = strings.TrimSpace(m.Text())
				}
			}
			return &genkit.ModelResponse{
				Request: req,
				Message: &genkit.Message{
					Role: genkit.RoleModel,
					Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
						Name:  "tagEcho",
						Input: map[string]any{"tag": tag},
						Ref:   tag,
					})},
				},
			}, nil
		},
	)

	var hookCalls atomic.Int64
	sharedMW := genkit.MiddlewareFunc(func(context.Context) (*genkit.Hooks, error) {
		return &genkit.Hooks{
			WrapModel: func(ctx context.Context, p *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
				hookCalls.Add(1)
				return next(ctx, p)
			},
		}, nil
	})

	prompt := genkit.DefinePrompt[echoIn](g, "concurrent-prompt",
		genkit.WithModel(model),
		genkit.WithTools(tl),
		genkit.WithPrompt("{{tag}}"),
	)

	const workers = 24
	genkittest.Parallel(t, workers, func(id int) error {
		tag := fmt.Sprintf("caller-%d", id)
		switch id % 4 {
		case 0:
			resp, err := genkit.Generate(t.Context(), g,
				genkit.WithModel(model),
				genkit.WithTools(tl),
				genkit.WithPrompt(tag),
				genkit.WithUse(sharedMW),
			)
			if err != nil {
				return err
			}
			if got, want := resp.Text(), "ans:"+tag; got != want {
				return fmt.Errorf("Generate text = %q, want %q", got, want)
			}
		case 1:
			var streamed strings.Builder
			var finalText string
			for v, err := range genkit.GenerateStream(t.Context(), g,
				genkit.WithModel(model),
				genkit.WithTools(tl),
				genkit.WithPrompt(tag),
				genkit.WithUse(sharedMW),
			) {
				if err != nil {
					return err
				}
				if v.Done {
					finalText = v.Response.Text()
				} else {
					streamed.WriteString(v.Chunk.Text())
				}
			}
			if want := "ans:" + tag; finalText != want || streamed.String() != want {
				return fmt.Errorf("stream=(%q, final=%q), want %q", streamed.String(), finalText, want)
			}
		case 2:
			out, _, err := genkit.GenerateData[echoOut](t.Context(), g,
				genkit.WithModel(model),
				genkit.WithTools(tl),
				genkit.WithPrompt(tag),
				genkit.WithUse(sharedMW),
			)
			if err != nil {
				return err
			}
			if out.Tag != tag || out.Result != "tool:"+tag {
				return fmt.Errorf("GenerateData = %+v, want tag %q", out, tag)
			}
		case 3:
			_, resp, err := prompt.Execute(t.Context(), echoIn{Tag: tag}, genkit.WithUse(sharedMW))
			if err != nil {
				return err
			}
			if got, want := resp.Text(), "ans:"+tag; got != want {
				return fmt.Errorf("Prompt.Execute text = %q, want %q", got, want)
			}
		}
		return nil
	})

	// Each worker runs 2 model turns (tool request + final answer).
	if got, want := hookCalls.Load(), int64(workers*2); got != want {
		t.Errorf("middleware model calls = %d, want %d", got, want)
	}
}

type dynTestPlugin struct {
	resolved atomic.Int64
}

func (p *dynTestPlugin) Name() string { return "dyn" }
func (p *dynTestPlugin) Init(context.Context) ([]genkit.AnyAction, error) {
	return nil, nil
}
func (p *dynTestPlugin) ListActions(context.Context) ([]genkit.ActionDesc, error) {
	return []genkit.ActionDesc{
		{Type: genkit.ActionTypeModel, Name: "dyn/model-a"},
		{Type: genkit.ActionTypeModel, Name: "dyn/model-b"},
	}, nil
}
func (p *dynTestPlugin) ResolveAction(atype genkit.ActionType, id string) genkit.AnyAction {
	if atype != genkit.ActionTypeModel || !strings.HasPrefix(id, "model-") {
		return nil
	}
	p.resolved.Add(1)
	return genkit.NewModel("dyn/"+id, &genkit.ModelOptions{Supports: genkittest.DefaultSupports()},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage(id + ":" + req.Messages[0].Text()),
			}, nil
		},
	)
}

// TestConcurrentDynamicRegistryAndFlows exercises concurrent dynamic plugin
// resolution, registry listing, and flow execution on one shared Genkit instance.
func TestConcurrentDynamicRegistryAndFlows(t *testing.T) {
	t.Parallel()
	plug := &dynTestPlugin{}
	g := genkittest.MustInit(t, genkit.WithPlugins(plug))

	flow := genkit.DefineStreamingFlow(g, "echoFlow",
		func(ctx context.Context, in string, cb genkit.StreamCallback[string]) (string, error) {
			if cb != nil {
				if err := cb(ctx, "chunk:"+in); err != nil {
					return "", err
				}
			}
			return "flow:" + in, nil
		},
	)

	const workers = 24
	genkittest.Parallel(t, workers, func(id int) error {
		modelName := fmt.Sprintf("dyn/model-%d", id%4)
		resp, err := genkit.Generate(t.Context(), g,
			genkit.WithModelName(modelName),
			genkit.WithPrompt(fmt.Sprintf("msg-%d", id)),
		)
		if err != nil {
			return fmt.Errorf("Generate(%s): %w", modelName, err)
		}
		want := fmt.Sprintf("model-%d:msg-%d", id%4, id)
		if resp.Text() != want {
			return fmt.Errorf("text = %q, want %q", resp.Text(), want)
		}

		// Mix registry reads and streaming flow runs concurrently with resolution.
		if len(genkit.ListFlows(g)) == 0 {
			return fmt.Errorf("ListFlows returned empty")
		}
		if genkit.LookupModel(g, modelName) == nil {
			return fmt.Errorf("LookupModel(%q) = nil after Generate", modelName)
		}

		var gotOut, gotChunk string
		for v, err := range flow.Stream(t.Context(), fmt.Sprintf("f-%d", id)) {
			if err != nil {
				return err
			}
			if v.Done {
				gotOut = v.Output
			} else {
				gotChunk = v.Chunk
			}
		}
		if gotOut != fmt.Sprintf("flow:f-%d", id) || gotChunk != fmt.Sprintf("chunk:f-%d", id) {
			return fmt.Errorf("flow stream=(%q, %q)", gotChunk, gotOut)
		}
		return nil
	})

	// Four distinct dynamic models were used; each resolves once and is cached.
	if got := plug.resolved.Load(); got != 4 {
		t.Errorf("ResolveAction calls = %d, want 4 (one per distinct model)", got)
	}
}

// TestGeneratePipeline_EndToEnd exercises a realistic multi-feature flow in one
// pass: prompt template, middleware hooks, multi-turn tool call with interrupt
// and restart resume, typed JSON output, streaming chunks, and trace spans.
func TestGeneratePipeline_EndToEnd(t *testing.T) {
	rec := tracingtest.Capture(t)
	g := genkittest.MustInit(t)

	type approveIn struct {
		Action string `json:"action"`
	}
	type approval struct {
		Approved bool `json:"approved"`
	}
	type summary struct {
		Status string `json:"status"`
		Detail string `json:"detail"`
	}

	approveTool := genkit.DefineResumableTool[approveIn, string, approval](g, "approveAction", "requests approval before acting",
		func(ctx context.Context, in approveIn, resume *approval) (string, error) {
			if resume == nil {
				return "", tool.Interrupt(ctx, map[string]any{"action": in.Action})
			}
			if !resume.Approved {
				return "denied", nil
			}
			return "executed:" + in.Action, nil
		},
	)

	sm := genkittest.DefineScriptModel(t, g, "test/pipeline",
		genkittest.Turn{
			Message: &genkit.Message{
				Role: genkit.RoleModel,
				Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{
					Name:  "approveAction",
					Input: map[string]any{"action": "deploy"},
					Ref:   "call-1",
				})},
			},
		},
		genkittest.Turn{
			Chunks: []string{`{"status":"ok",`, `"detail":"executed:deploy"}`},
			Message: &genkit.Message{
				Role:    genkit.RoleModel,
				Content: []*genkit.Part{genkit.NewJSONPart(`{"status":"ok","detail":"executed:deploy"}`)},
			},
		},
	)

	var genHooks, modelHooks, toolHooks int
	mw := genkit.MiddlewareFunc(func(context.Context) (*genkit.Hooks, error) {
		return &genkit.Hooks{
			WrapGenerate: func(ctx context.Context, p *genkit.GenerateParams, next genkit.GenerateNext) (*genkit.ModelResponse, error) {
				genHooks++
				return next(ctx, p)
			},
			WrapModel: func(ctx context.Context, p *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
				modelHooks++
				return next(ctx, p)
			},
			WrapTool: func(ctx context.Context, p *genkit.ToolParams, next genkit.ToolNext) (*genkit.MultipartToolResponse, error) {
				toolHooks++
				return next(ctx, p)
			},
		}, nil
	})

	type promptIn struct {
		Target string `json:"target"`
	}
	p := genkit.DefineDataPrompt[promptIn, summary](g, "deploy-prompt",
		genkit.WithModel(sm.Model),
		genkit.WithTools(approveTool),
		genkit.WithSystem("You manage deployments."),
		genkit.WithPrompt("Deploy {{target}}."),
	)

	// Step 1: initial run interrupts on the approval tool.
	_, resp1, err := p.Execute(t.Context(), promptIn{Target: "prod"}, genkit.WithUse(mw))
	if err != nil {
		t.Fatalf("Execute (initial): %v", err)
	}
	if resp1.FinishReason != genkit.FinishReasonInterrupted {
		t.Fatalf("FinishReason = %q, want %q", resp1.FinishReason, genkit.FinishReasonInterrupted)
	}
	interrupts := resp1.Interrupts()
	if len(interrupts) != 1 {
		t.Fatalf("len(Interrupts) = %d, want 1", len(interrupts))
	}
	call, ok := approveTool.Interrupted(interrupts[0])
	if !ok {
		t.Fatalf("approveTool.Interrupted did not claim %+v", interrupts[0])
	}

	// Step 2: resume with approval, stream chunks, and decode typed output.
	var chunkCount int
	var final summary
	var finalResp *genkit.ModelResponse
	for v, err := range genkit.GenerateDataStream[summary](t.Context(), g,
		genkit.WithModel(sm.Model),
		genkit.WithTools(approveTool),
		genkit.WithMessages(resp1.History()...),
		genkit.WithResume(call.Restart(approval{Approved: true})),
		genkit.WithUse(mw),
	) {
		if err != nil {
			t.Fatalf("GenerateDataStream (resume): %v", err)
		}
		if v.Done {
			final = v.Output
			finalResp = v.Response
		} else {
			chunkCount++
		}
	}

	if final.Status != "ok" || final.Detail != "executed:deploy" {
		t.Errorf("final output = %+v, want {ok executed:deploy}", final)
	}
	if finalResp == nil || finalResp.FinishReason != genkit.FinishReasonStop {
		t.Errorf("finalResp = %+v, want stop", finalResp)
	}
	if chunkCount == 0 {
		t.Error("expected streamed chunks during resumed generation")
	}
	// WrapGenerate runs once for the initial turn, once for the resumed tool turn,
	// and once for the post-tool model turn.
	if genHooks != 3 || modelHooks != 2 || toolHooks != 2 {
		t.Errorf("hook counts = (gen:%d model:%d tool:%d), want (3, 2, 2)", genHooks, modelHooks, toolHooks)
	}
	if len(rec.ByName("approveAction")) < 2 {
		t.Errorf("recorded approveAction spans = %d, want >= 2", len(rec.ByName("approveAction")))
	}
}
