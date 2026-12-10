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
	"fmt"
	"github.com/genkit-ai/genkit-go/v2/action"
	"strings"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/internal/tracingtest"
	"github.com/genkit-ai/genkit-go/v2/tracing"
	"github.com/google/go-cmp/cmp"
)

func registerMiddleware(r *Genkit, d *MiddlewareDesc) {
	r.reg.registerValue(middlewareRegistryKey(d.Name), d)
}

// newTestRegistry creates a fresh registry for testing with formats configured.
func newTestRegistry(t *testing.T) *Genkit {
	t.Helper()
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	return r
}

// childRegistry returns a per-test child of the package-level registry r. It
// inherits r's fixtures (echoModel, gablorkenTool, the configured formats) by
// lookup fallback, while anything the test defines lands in the child and is
// discarded with it.
//
// Shadow r with it (`r := childRegistry(t)`) in any test that registers into
// the package-level registry: r is built once per process, so a test that
// registers directly into it panics on the second pass of `go test -count=N`,
// which is how ordering and scheduling bugs get shaken out locally.
func childRegistry(t *testing.T) *Genkit {
	t.Helper()
	return r.newChild()
}

// fakeModelConfig holds configuration for creating a fake model.
type fakeModelConfig struct {
	name     string
	supports *ModelSupports
	handler  func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error)
}

// defaultModelSupports returns a ModelSupports with common capabilities enabled.
func defaultModelSupports() *ModelSupports {
	return &ModelSupports{
		Tools:       true,
		Multiturn:   true,
		ToolChoice:  true,
		SystemRole:  true,
		Constrained: ConstrainedSupportAll,
	}
}

// defineFakeModel creates a configurable fake model for testing.
func defineFakeModel(t *testing.T, r *Genkit, cfg fakeModelConfig) *Model {
	t.Helper()
	if cfg.name == "" {
		cfg.name = "test/fakeModel"
	}
	if cfg.supports == nil {
		cfg.supports = defaultModelSupports()
	}
	if cfg.handler == nil {
		cfg.handler = func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("fake response"),
			}, nil
		}
	}
	return defineModel(r, cfg.name, &ModelOptions{Supports: cfg.supports}, cfg.handler)
}

// loopingToolModel returns a handler that answers its first turns calls with a
// tool request and the rest with text.
func loopingToolModel(toolName string, turns int) func(context.Context, *ModelRequest, ModelStreamCallback) (*ModelResponse, error) {
	call := 0
	return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		call++
		if call > turns {
			return &ModelResponse{Request: req, Message: NewModelTextMessage("done")}, nil
		}
		return &ModelResponse{Request: req, Message: &Message{
			Role:    RoleModel,
			Content: []*Part{NewToolRequestPart(&ToolRequest{Name: toolName, Input: map[string]any{"n": call}})},
		}}, nil
	}
}

type testGenConfig struct {
	Version         string   `json:"version,omitempty"`
	Temperature     float64  `json:"temperature,omitempty"`
	MaxOutputTokens int      `json:"maxOutputTokens,omitempty"`
	TopK            int      `json:"topK,omitempty"`
	TopP            float64  `json:"topP,omitempty"`
	StopSequences   []string `json:"stopSequences,omitempty"`
}

// echoModelHandler creates a handler that echoes back information about the request.
// Useful for verifying that options are properly passed through.
func echoModelHandler() func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
	return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		var parts []string

		// Echo messages
		for _, msg := range req.Messages {
			parts = append(parts, fmt.Sprintf("%s: %s", msg.Role, msg.Text()))
		}

		// Echo config if present
		if req.Config != nil {
			if cfg, ok := req.Config.(*testGenConfig); ok {
				parts = append(parts, fmt.Sprintf("temp=%.1f", cfg.Temperature))
			}
		}

		// Echo tool count
		if len(req.Tools) > 0 {
			parts = append(parts, fmt.Sprintf("tools=%d", len(req.Tools)))
		}

		// Echo tool choice
		if req.ToolChoice != "" {
			parts = append(parts, fmt.Sprintf("toolChoice=%s", req.ToolChoice))
		}

		// Echo docs count
		if len(req.Docs) > 0 {
			parts = append(parts, fmt.Sprintf("docs=%d", len(req.Docs)))
		}

		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage(strings.Join(parts, "; ")),
		}, nil
	}
}

// capturingModelHandler returns a handler that captures the request for inspection.
func capturingModelHandler(captured **ModelRequest) func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
	return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		*captured = req
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage("captured"),
		}, nil
	}
}

// streamingModelHandler creates a handler that sends chunks before returning.
func streamingModelHandler(chunks []string, finalText string) func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
	return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		if cb != nil {
			for _, chunk := range chunks {
				if err := cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart(chunk)},
				}); err != nil {
					return nil, err
				}
			}
		}
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage(finalText),
		}, nil
	}
}

// jsonModelHandler creates a handler that returns JSON output.
func jsonModelHandler(jsonOutput string) func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
	return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request: req,
			Message: &Message{
				Role:    RoleModel,
				Content: []*Part{NewTextPart(jsonOutput)},
			},
		}, nil
	}
}

// toolCallingModelHandler creates a handler that makes a tool call on first request,
// then returns the final response after receiving the tool response.
func toolCallingModelHandler(toolName string, toolInput map[string]any, finalResponse string) func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
	callCount := 0
	return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		callCount++

		// Check if we already have a tool response
		hasToolResponse := false
		for _, msg := range req.Messages {
			for _, part := range msg.Content {
				if part.IsToolResponse() {
					hasToolResponse = true
					break
				}
			}
		}

		if !hasToolResponse && len(req.Tools) > 0 {
			// First call - request tool execution
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role: RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{
						Name:  toolName,
						Input: toolInput,
					})},
				},
			}, nil
		}

		// Tool response received or no tools - return final response
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage(finalResponse),
		}, nil
	}
}

// cmpPartEqual is a Part comparator for cmp.Diff that compares essential fields.
func cmpPartEqual(a, b *Part) bool {
	if a == nil || b == nil {
		return a == b
	}
	if a.Kind != b.Kind {
		return false
	}
	if a.Text != b.Text {
		return false
	}
	if a.Reasoning != b.Reasoning {
		return false
	}
	if a.Media != nil || b.Media != nil {
		if a.Media == nil || b.Media == nil {
			return false
		}
		if a.Media.ContentType != b.Media.ContentType || a.Media.URL != b.Media.URL || string(a.Media.Data) != string(b.Media.Data) {
			return false
		}
	}
	return true
}

// cmpPartComparer returns a cmp.Option for comparing Parts.
func cmpPartComparer() cmp.Option {
	return cmp.Comparer(cmpPartEqual)
}

// assertEqual compares two values and reports differences.
func assertEqual[T any](t *testing.T, got, want T, opts ...cmp.Option) {
	t.Helper()
	if diff := cmp.Diff(want, got, opts...); diff != "" {
		t.Errorf("mismatch (-want +got):\n%s", diff)
	}
}

// assertError verifies error is non-nil and contains expected substring.
func assertError(t *testing.T, err error, wantContains string) {
	t.Helper()
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), wantContains) {
		t.Errorf("error %q does not contain %q", err.Error(), wantContains)
	}
}

// assertNoError fails the test if err is not nil.
func assertNoError(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

// assertPanic verifies that fn panics and the panic value contains wantContains.
func assertPanic(t *testing.T, fn func(), wantContains string) {
	t.Helper()
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected panic, got none")
		}
		msg := fmt.Sprint(r)
		if !strings.Contains(msg, wantContains) {
			t.Errorf("panic %q does not contain %q", msg, wantContains)
		}
	}()
	fn()
}

// assertNoPanic verifies that fn does not panic.
func assertNoPanic(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("unexpected panic: %v", r)
		}
	}()
	fn()
}

// defineFakeTool creates a simple tool for testing.
func defineFakeTool(t *testing.T, r *Genkit, name, description string) AnyTool {
	t.Helper()
	return defineTool(r, name, description,
		func(ctx context.Context, input struct {
			Value string `json:"value"`
		}) (string, error) {
			return "tool result: " + input.Value, nil
		})
}

// assertSpanAttr fails the test unless span carries key with value want.
func assertSpanAttr(t *testing.T, span *tracing.SpanData, key, want string) {
	t.Helper()
	got, ok := tracingtest.Attr(span, key)
	if !ok {
		t.Errorf("span %q: missing attribute %q", span.DisplayName, key)
		return
	}
	if got != want {
		t.Errorf("span %q: %s = %q, want %q", span.DisplayName, key, got, want)
	}
}

// defineFakeEmbedder creates a simple embedder for testing.
func defineFakeEmbedder(t *testing.T, r *Genkit, name string) *Embedder {
	t.Helper()
	return defineEmbedder(r, name, nil, func(ctx context.Context, req *EmbedRequest) (*EmbedResponse, error) {
		embeddings := make([]*Embedding, len(req.Input))
		for i := range req.Input {
			embeddings[i] = &Embedding{
				Embedding: []float32{0.1, 0.2, 0.3},
			}
		}
		return &EmbedResponse{Embeddings: embeddings}, nil
	})
}

// Stand-ins for the in-tool verbs of package ai/tool, which this package's own
// tests cannot import, and for building resume parts without the error
// results of the public verbs.

// interruptErr is the error tool.Interrupt returns for data.
func interruptErr(data map[string]any) error {
	return &base.ToolInterruptError{Data: data}
}

// isResumed reports whether ctx is a restarted tool call.
func isResumed(ctx context.Context) bool {
	return base.ToolResumeKey.FromContext(ctx) != nil
}

// resumedData returns the resume payload of a restarted tool call as a map,
// empty for a bare restart, and nil on a first call.
func resumedData(ctx context.Context) map[string]any {
	v := base.ToolResumeKey.FromContext(ctx)
	if v == nil {
		return nil
	}
	if m, ok := base.ConvertTo[map[string]any](v); ok && m != nil {
		return m
	}
	return map[string]any{}
}

// originalInput returns the input a restarted call replaced, or nil.
func originalInput(ctx context.Context) any {
	return base.ToolOriginalInputKey.FromContext(ctx)
}

// restartPart builds the part that restarts the interrupted request p with
// resume, replacing its input when newInput is not nil.
func restartPart(p *Part, resume, newInput any) *Part {
	return buildRestartPart(p, resume, newInput, !base.IsNil(newInput))
}

// respondPart builds the part that answers the interrupted request p with
// output and response metadata.
func respondPart(p *Part, output any, metadata map[string]any) *Part {
	return newResponsePart(p, output, metadata)
}

// Test-local define helpers: New* + registerAction in one call.

func defineAction[In, Out any](r *Genkit, name string, atype action.Type, metadata map[string]any, inputSchema map[string]any, fn action.Func[In, Out]) *action.Action[In, Out, struct{}] {
	a := action.New(atype, name, &action.Options{Metadata: metadata, InputSchema: inputSchema}, fn)
	registerAction(r, a)
	return a
}

func defineStreamingAction[In, Out, Stream any](r *Genkit, name string, atype action.Type, metadata map[string]any, inputSchema map[string]any, fn action.StreamingFunc[In, Out, Stream]) *action.Action[In, Out, Stream] {
	a := action.NewStreaming(atype, name, &action.Options{Metadata: metadata, InputSchema: inputSchema}, fn)
	registerAction(r, a)
	return a
}

func defineBackgroundAction[In, Out any](r *Genkit, name string, atype action.Type, metadata map[string]any, startFn action.StartOpFunc[In, Out], checkFn action.CheckOpFunc[Out], cancelFn action.CancelOpFunc[Out]) *action.Background[In, Out] {
	a := newBackgroundAction(name, atype, metadata, startFn, checkFn, cancelFn)
	registerAction(r, a)
	return a
}

func newBackgroundAction[In, Out any](name string, atype action.Type, metadata map[string]any, startFn action.StartOpFunc[In, Out], checkFn action.CheckOpFunc[Out], cancelFn action.CancelOpFunc[Out]) *action.Background[In, Out] {
	return action.NewBackground(atype, name, &action.BackgroundOptions[In, Out]{Metadata: metadata, Check: checkFn, Cancel: cancelFn}, startFn)
}

func defineFlow[In, Out any](r *Genkit, name string, fn action.Func[In, Out]) *Flow[In, Out, struct{}] {
	f := NewFlow(name, fn)
	registerAction(r, f)
	return f
}

func defineStreamingFlow[In, Out, Stream any](r *Genkit, name string, fn action.StreamingFunc[In, Out, Stream]) *Flow[In, Out, Stream] {
	f := NewStreamingFlow(name, fn)
	registerAction(r, f)
	return f
}

func defineModel(r *Genkit, name string, opts *ModelOptions, fn modelFunc) *Model {
	m := NewModel(name, opts, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return fn(ctx, req, cb)
	})
	registerAction(r, m)
	return m
}

func defineEmbedder(r *Genkit, name string, opts *EmbedderOptions, fn func(context.Context, *EmbedRequest) (*EmbedResponse, error)) *Embedder {
	e := NewEmbedder(name, opts, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
		return fn(ctx, req)
	})
	registerAction(r, e)
	return e
}

func defineTool[In, Out any](r *Genkit, name, description string, fn ToolFunc[In, Out], opts ...ToolOption) *Tool[In, Out] {
	t := NewTool(name, description, fn, opts...)
	registerAction(r, t)
	return t
}

// defineMultipartTool registers a tool made by [newMultipartTool].
func defineMultipartTool[In any](r *Genkit, name, description string, fn func(context.Context, In) (*MultipartToolResponse, error), opts ...ToolOption) *Tool[In, any] {
	t := newMultipartTool(name, description, fn, opts...)
	registerAction(r, t)
	return t
}

// newMultipartTool makes a tool that builds its whole response envelope,
// splitting it the way a tool does through the tool verbs: the output is
// returned, and the content and metadata are attached to the call.
func newMultipartTool[In any](name, description string, fn func(context.Context, In) (*MultipartToolResponse, error), opts ...ToolOption) *Tool[In, any] {
	return NewTool(name, description, func(ctx context.Context, in In) (any, error) {
		resp, err := fn(ctx, in)
		if err != nil || resp == nil {
			return nil, err
		}
		if sink := base.ToolPartSinkKey.FromContext(ctx); sink != nil {
			for _, p := range resp.Content {
				sink.Add(p)
			}
			sink.AddMetadata(resp.Metadata)
		}
		return resp.Output, nil
	}, opts...)
}

func defineResource(r *Genkit, name, uri string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResource(name, uri, fn, opts...)
	registerAction(r, res)
	return res
}

func defineResourceTemplate(r *Genkit, name, template string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResourceTemplate(name, template, fn, opts...)
	registerAction(r, res)
	return res
}
