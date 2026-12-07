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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/internal/tracingtest"
	"github.com/genkit-ai/genkit-go/v2/schema"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
	"github.com/google/go-cmp/cmp"
)

func incStream(_ context.Context, x int, _ noStream) (int, error) {
	return x + 1, nil
}

func TestActionRun(t *testing.T) {
	r := MustInit(context.Background())
	a := defineStreamingAction(r, "test/inc", ActionTypeCustom, nil, nil, incStream)
	got, err := a.Run(context.Background(), 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := 4; got != want {
		t.Errorf("got %d, want %d", got, want)
	}
}

// TestActionRunPartialResult pins that a failure carries whatever the
// function produced. The generate loop returns the conversation it completed
// alongside its error, and that value has to survive the action boundary to
// reach a caller or the reflection wire.
func TestActionRunPartialResult(t *testing.T) {
	boom := errors.New("boom")

	t.Run("a partial value rides back with the error", func(t *testing.T) {
		r := MustInit(context.Background())
		a := defineStreamingAction(r, "test/partial", ActionTypeCustom, nil, nil,
			func(_ context.Context, x int, _ noStream) (int, error) { return x + 1, boom })

		got, err := a.Run(context.Background(), 3, nil)
		if !errors.Is(err, boom) {
			t.Fatalf("err = %v, want boom", err)
		}
		if want := 4; got != want {
			t.Errorf("got %d, want the partial %d", got, want)
		}

		raw, err := a.RunJSON(context.Background(), []byte("3"), nil)
		if !errors.Is(err, boom) {
			t.Fatalf("RunJSON err = %v, want boom", err)
		}
		if !bytes.Equal(raw.Output, []byte("4")) {
			t.Errorf("RunJSON result = %s, want the marshaled partial 4", raw.Output)
		}
	})

	t.Run("a function that produced nothing yields no result", func(t *testing.T) {
		r := MustInit(context.Background())
		a := defineStreamingAction(r, "test/nothing", ActionTypeCustom, nil, nil,
			func(_ context.Context, _ int, _ noStream) (*int, error) { return nil, boom })

		res, err := a.RunJSON(context.Background(), []byte("3"), nil)
		if !errors.Is(err, boom) {
			t.Fatalf("err = %v, want boom", err)
		}
		if res.Output != nil {
			t.Errorf("result = %s, want none rather than a null", res.Output)
		}
	})
}

// TestActionInvalidInput pins how an action classifies input it refuses, on
// both entry points: Run validates the typed value against the schema, and
// RunJSON fails earlier, deserializing the bytes. Each is reported with
// [status.ErrInvalidInput] so callers match a sentinel rather than a concrete
// error type, and each keeps the underlying validation error reachable
// through errors.Unwrap.
func TestActionInvalidInput(t *testing.T) {
	r := MustInit(context.Background())
	// Stricter than the Go type, so a valid int can still violate it.
	a := defineStreamingAction(r, "test/inc", ActionTypeCustom, nil,
		map[string]any{"type": "integer", "minimum": 10}, incStream)

	tests := []struct {
		name string
		run  func() error
	}{
		{"Run rejects a value the schema refuses", func() error {
			_, err := a.Run(context.Background(), 3, nil)
			return err
		}},
		{"RunJSON rejects bytes that do not deserialize", func() error {
			_, err := a.RunJSON(context.Background(), []byte(`"not a number"`), nil)
			return err
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.run()
			if err == nil {
				t.Fatal("expected an error, got nil")
			}
			if !errors.Is(err, status.ErrInvalidInput) {
				t.Errorf("errors.Is(err, ErrInvalidInput) = false, err = %v", err)
			}
			// The subtype classifies as its base, which is what reaches the wire.
			if !errors.Is(err, status.ErrInvalidArgument) {
				t.Error("errors.Is(err, ErrInvalidArgument) = false")
			}
			if got := status.Of(err); got != status.InvalidArgument {
				t.Errorf("status.Of = %q, want %q", got, status.InvalidArgument)
			}
			// %w rather than %v, so the validation error stays matchable.
			if errors.Unwrap(err) == nil {
				t.Error("errors.Unwrap = nil, want the underlying validation error")
			}
		})
	}
}

// countStream streams the numbers from 0 to n-1, then returns n.
func countStream(ctx context.Context, n int, cb func(context.Context, int) error) (int, error) {
	if cb != nil {
		for i := range n {
			if err := cb(ctx, i); err != nil {
				return 0, err
			}
		}
	}
	return n, nil
}

func TestActionStreaming(t *testing.T) {
	ctx := context.Background()
	r := MustInit(context.Background())
	a := defineStreamingAction(r, "test/count", ActionTypeCustom, nil, nil, countStream)
	const n = 3

	// Non-streaming.
	got, err := a.Run(ctx, n, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != n {
		t.Fatalf("got %d, want %d", got, n)
	}

	// Streaming.
	var gotStreamed []int
	got, err = a.Run(ctx, n, func(_ context.Context, i int) error {
		gotStreamed = append(gotStreamed, i)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	wantStreamed := []int{0, 1, 2}
	if !slices.Equal(gotStreamed, wantStreamed) {
		t.Errorf("got %v, want %v", gotStreamed, wantStreamed)
	}
	if got != n {
		t.Errorf("got %d, want %d", got, n)
	}
}

func TestActionTracing(t *testing.T) {
	r := MustInit(context.Background())
	// An isolated client, so the assertions hold under -count=N.
	tc := tracingtest.Capture(t)
	name := NewName("test", "TestTracing-inc")
	a := defineStreamingAction(r, name, ActionTypeCustom, nil, nil, incStream)
	if _, err := a.Run(context.Background(), 3, nil); err != nil {
		t.Fatal(err)
	}
	if len(tc.Traces) != 1 {
		t.Fatalf("got %d traces, want 1", len(tc.Traces))
	}
	for _, td := range tc.Traces {
		if len(td.Spans) != 1 {
			t.Fatalf("got %d spans, want 1", len(td.Spans))
		}
		var span *tracing.SpanData
		for _, s := range td.Spans {
			span = s
		}
		// The root span sets the trace envelope.
		if td.DisplayName != name {
			t.Errorf("trace DisplayName = %q, want %q", td.DisplayName, name)
		}
		if td.StartTime != span.StartTime || td.EndTime != span.EndTime || td.EndTime == 0 {
			t.Errorf("trace times = [%v, %v], want the root span's [%v, %v]",
				td.StartTime, td.EndTime, span.StartTime, span.EndTime)
		}
	}
}

func TestActionDesc(t *testing.T) {
	t.Run("returns action descriptor", func(t *testing.T) {
		meta := map[string]any{
			"description": "Test description",
			"custom":      "value",
		}
		fn := func(ctx context.Context, input struct {
			Name string `json:"name"`
		}) (struct {
			Greeting string `json:"greeting"`
		}, error) {
			return struct {
				Greeting string `json:"greeting"`
			}{Greeting: "Hello"}, nil
		}

		r := MustInit(context.Background())
		a := defineAction(r, "test/describe", ActionTypeCustom, meta, nil, fn)

		desc := a.Desc()

		if desc.Name != "test/describe" {
			t.Errorf("Name = %q, want %q", desc.Name, "test/describe")
		}
		if desc.Description != "Test description" {
			t.Errorf("Description = %q, want %q", desc.Description, "Test description")
		}
		if desc.Type != ActionTypeCustom {
			t.Errorf("Type = %v, want %v", desc.Type, ActionTypeCustom)
		}
		if desc.InputSchema == nil {
			t.Error("InputSchema is nil")
		}
		if desc.OutputSchema == nil {
			t.Error("OutputSchema is nil")
		}
	})

	t.Run("resolves genkit schema references", func(t *testing.T) {
		r := MustInit(context.Background())

		inputSchema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{"type": "string"},
			},
		}
		outputSchema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"answer": map[string]any{"type": "string"},
			},
		}
		DefineSchema(r, "AgentRequest", inputSchema)
		DefineSchema(r, "AgentResponse", outputSchema)

		fn := func(ctx context.Context, input any) (any, error) { return nil, nil }
		a := NewAction(ActionTypeCustom, "test/refs", &ActionOptions{
			InputSchema:  schema.Ref("AgentRequest"),
			OutputSchema: schema.Ref("AgentResponse"),
		}, fn)
		RegisterAction(r, a)

		desc := a.Desc()

		if _, ok := desc.InputSchema["$ref"]; ok {
			t.Errorf("InputSchema still contains $ref: %v", desc.InputSchema)
		}
		if got, want := desc.InputSchema["type"], "object"; got != want {
			t.Errorf("InputSchema type = %v, want %v", got, want)
		}
		if _, ok := desc.OutputSchema["$ref"]; ok {
			t.Errorf("OutputSchema still contains $ref: %v", desc.OutputSchema)
		}
		if got, want := desc.OutputSchema["type"], "object"; got != want {
			t.Errorf("OutputSchema type = %v, want %v", got, want)
		}
	})

	t.Run("preserves $ref when schema is unregistered", func(t *testing.T) {
		r := MustInit(context.Background())

		fn := func(ctx context.Context, input any) (any, error) { return nil, nil }
		a := defineAction(r, "test/unresolved", ActionTypeCustom, nil, schema.Ref("Missing"), fn)

		desc := a.Desc()

		ref, ok := desc.InputSchema["$ref"].(string)
		if !ok {
			t.Fatalf("expected InputSchema to retain $ref, got: %v", desc.InputSchema)
		}
		if want := "genkit:Missing"; ref != want {
			t.Errorf("InputSchema $ref = %q, want %q", ref, want)
		}
	})
}

func TestRunJSON(t *testing.T) {
	t.Run("returns telemetry info with result", func(t *testing.T) {
		r := MustInit(context.Background())
		fn := func(ctx context.Context, input int) (int, error) {
			return input * 2, nil
		}
		a := defineAction(r, "test/telemetry", ActionTypeCustom, nil, nil, fn)

		result, err := a.RunJSON(context.Background(), []byte("5"), nil)

		if err != nil {
			t.Fatalf("RunJSON error: %v", err)
		}
		if string(result.Output) != "10" {
			t.Errorf("Result = %s, want %q", result.Output, "10")
		}
		// TraceID and SpanID should be set
		if result.TraceID == "" {
			t.Error("TraceID is empty")
		}
		if result.SpanID == "" {
			t.Error("SpanID is empty")
		}
	})

	t.Run("handles streaming callback", func(t *testing.T) {
		r := MustInit(context.Background())
		fn := func(ctx context.Context, n int, cb func(context.Context, int) error) (int, error) {
			if cb != nil {
				for i := 0; i < n; i++ {
					if err := cb(ctx, i); err != nil {
						return 0, err
					}
				}
			}
			return n, nil
		}
		a := defineStreamingAction(r, "test/streamTelemetry", ActionTypeCustom, nil, nil, fn)

		var chunks []string
		cb := func(ctx context.Context, chunk json.RawMessage) error {
			chunks = append(chunks, string(chunk))
			return nil
		}

		if _, err := a.RunJSON(context.Background(), []byte("3"), cb); err != nil {
			t.Fatalf("RunJSON error: %v", err)
		}
		if len(chunks) != 3 {
			t.Errorf("len(chunks) = %d, want 3", len(chunks))
		}
	})

	t.Run("returns error for invalid JSON input", func(t *testing.T) {
		r := MustInit(context.Background())
		fn := func(ctx context.Context, input int) (int, error) {
			return input, nil
		}
		a := defineAction(r, "test/invalidInput", ActionTypeCustom, nil, nil, fn)

		_, err := a.RunJSON(context.Background(), []byte("not valid json"), nil)

		if err == nil {
			t.Error("expected error for invalid JSON, got nil")
		}
	})
}

func TestNewActionOf(t *testing.T) {
	t.Run("nil options infers schemas", func(t *testing.T) {
		a := NewAction(ActionTypeCustom, "double", nil,
			func(ctx context.Context, n int) (int, error) { return n * 2, nil })

		got, err := a.Run(context.Background(), 5, nil)
		if err != nil {
			t.Fatalf("Run error: %v", err)
		}
		if got != 10 {
			t.Errorf("got %d, want 10", got)
		}

		desc := a.Desc()
		if desc.InputSchema == nil || desc.OutputSchema == nil {
			t.Errorf("schemas not inferred: input=%v output=%v", desc.InputSchema, desc.OutputSchema)
		}
		if desc.StreamSchema != nil {
			t.Errorf("non-streaming action advertises StreamSchema %v", desc.StreamSchema)
		}
	})

	t.Run("description field wins over metadata", func(t *testing.T) {
		a := NewAction(ActionTypeCustom, "desc", &ActionOptions{
			Description: "explicit",
			Metadata:    map[string]any{"description": "from metadata"},
		}, func(ctx context.Context, in struct{}) (bool, error) { return true, nil })

		if got := a.Desc().Description; got != "explicit" {
			t.Errorf("Description = %q, want %q", got, "explicit")
		}
		// The fallback is one-way: metadata reaches the descriptor as given,
		// so the caller's key is never rewritten to match Description.
		if got := a.Desc().Metadata["description"]; got != "from metadata" {
			t.Errorf(`Metadata["description"] = %v, want %q`, got, "from metadata")
		}
	})

	t.Run("description falls back to metadata", func(t *testing.T) {
		a := NewAction(ActionTypeCustom, "desc-meta", &ActionOptions{
			Metadata: map[string]any{"description": "from metadata"},
		}, func(ctx context.Context, in struct{}) (bool, error) { return true, nil })

		if got := a.Desc().Description; got != "from metadata" {
			t.Errorf("Description = %q, want %q", got, "from metadata")
		}
	})

	t.Run("explicit schemas override inference", func(t *testing.T) {
		in := map[string]any{"type": "string", "title": "in"}
		out := map[string]any{"type": "string", "title": "out"}
		stream := map[string]any{"type": "string", "title": "stream"}
		a := NewStreamingAction(ActionTypeCustom, "override", &ActionOptions{
			InputSchema:  in,
			OutputSchema: out,
			StreamSchema: stream,
		}, func(ctx context.Context, s string, cb StreamCallback[string]) (string, error) {
			return s, nil
		})

		desc := a.Desc()
		if !reflect.DeepEqual(desc.InputSchema, in) {
			t.Errorf("InputSchema = %v, want %v", desc.InputSchema, in)
		}
		if !reflect.DeepEqual(desc.OutputSchema, out) {
			t.Errorf("OutputSchema = %v, want %v", desc.OutputSchema, out)
		}
		if !reflect.DeepEqual(desc.StreamSchema, stream) {
			t.Errorf("StreamSchema = %v, want %v", desc.StreamSchema, stream)
		}
	})

	t.Run("streaming action infers stream schema", func(t *testing.T) {
		a := NewStreamingAction(ActionTypeCustom, "streamer", nil,
			func(ctx context.Context, n int, cb StreamCallback[string]) (int, error) {
				return n, nil
			})

		if a.Desc().StreamSchema == nil {
			t.Error("streaming action did not infer StreamSchema")
		}
	})

	t.Run("register makes the action resolvable", func(t *testing.T) {
		r := MustInit(context.Background())
		a := NewAction(ActionTypeCustom, "registered", nil,
			func(ctx context.Context, s string) (string, error) { return s, nil })
		RegisterAction(r, a)

		if a := resolveActionFor[string, string, struct{}](r, ActionTypeCustom, "registered"); a == nil {
			t.Error("action not resolvable after Register")
		}
	})
}

// TestRegisterClearsDynamicMarker pins that the "dynamic" metadata marker
// ("created at runtime, outside any registry") is registration-derived: it
// survives on detached actions and is removed when the action registers into
// a definition-time registry. Registration into a per-request child registry
// (how Generate handles detached tools) keeps the marker and never writes to
// the metadata map, which may be caller-owned and shared across concurrent
// requests.
func TestRegisterClearsDynamicMarker(t *testing.T) {
	newDynamic := func(name string, metadata map[string]any) *Action[string, string, struct{}] {
		return NewAction(ActionTypeCustom, name, &ActionOptions{Metadata: metadata},
			func(ctx context.Context, s string) (string, error) { return s, nil })
	}

	t.Run("definition-time registration strips the marker", func(t *testing.T) {
		r := MustInit(context.Background())
		a := newDynamic("detached", map[string]any{"dynamic": true})

		if v, ok := a.Desc().Metadata["dynamic"]; !ok || v != true {
			t.Fatalf("unregistered action missing dynamic marker: %v", a.Desc().Metadata)
		}
		RegisterAction(r, a)
		if _, ok := a.Desc().Metadata["dynamic"]; ok {
			t.Errorf("registered action still carries dynamic marker: %v", a.Desc().Metadata)
		}
	})

	t.Run("child-registry registration keeps the marker", func(t *testing.T) {
		child := MustInit(context.Background()).newChild()
		a := newDynamic("detached", map[string]any{"dynamic": true})

		RegisterAction(child, a)
		if v, ok := a.Desc().Metadata["dynamic"]; !ok || v != true {
			t.Errorf("child registration stripped the dynamic marker: %v", a.Desc().Metadata)
		}
	})

	t.Run("caller's metadata map is not mutated", func(t *testing.T) {
		r := MustInit(context.Background())
		metadata := map[string]any{"dynamic": true, "keep": "me"}
		a := newDynamic("detached", metadata)

		RegisterAction(r, a)
		if v, ok := metadata["dynamic"]; !ok || v != true {
			t.Errorf("Register mutated the caller's metadata map: %v", metadata)
		}
		if _, ok := a.Desc().Metadata["keep"]; !ok {
			t.Errorf("stripped metadata lost unrelated keys: %v", a.Desc().Metadata)
		}
	})

	t.Run("actions sharing a metadata map stay independent", func(t *testing.T) {
		r := MustInit(context.Background())
		shared := map[string]any{"dynamic": true}
		a := newDynamic("one", shared)
		b := newDynamic("two", shared)

		RegisterAction(r, a)
		if _, ok := b.Desc().Metadata["dynamic"]; !ok {
			t.Errorf("registering one action stripped the marker from its sibling: %v", b.Desc().Metadata)
		}
	})
}

// The concrete primitives hold their core action in a named field and forward
// the AnyAction methods to it. A forwarder that calls itself instead of the
// field recurses until the stack overflows. Exercise every forwarder: Generate
// and Embed are covered elsewhere, but RunJSON is not called anywhere else in
// the suite, which is exactly where such a mistake would survive.
func TestPrimitiveMethodsForwardToAction(t *testing.T) {
	modelFn := func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
	}

	tests := []struct {
		name   string
		action AnyAction
		atype  ActionType
		input  string
	}{
		{
			name:   "model",
			action: NewModel("test/model", nil, modelFn),
			atype:  ActionTypeModel,
			input:  `{"messages":[{"role":"user","content":[{"text":"hi"}]}]}`,
		},
		{
			name: "embedder",
			action: NewEmbedder("test/embedder", nil, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
				return &EmbedResponse{Embeddings: []*Embedding{{Embedding: []float32{1, 2}}}}, nil
			}),
			atype: ActionTypeEmbedder,
			input: `{"input":[{"content":[{"text":"hi"}]}]}`,
		},
		{
			name: "tool",
			action: NewTool("test/tool", "a test tool", func(ctx context.Context, in string) (string, error) {
				return in + "!", nil
			}),
			atype: ActionTypeToolV2,
			input: `"hi"`,
		},
		{
			name: "resource",
			action: NewResource("test/resource", &ResourceOptions{URI: "test://doc"}, func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
				return &ResourceOutput{Content: []*Part{NewTextPart("doc")}}, nil
			}),
			atype: ActionTypeResource,
			input: `{"uri":"test://doc"}`,
		},
		{
			name: "background model",
			action: NewBackgroundModel("test/background", nil,
				func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
					return &ModelOperation{ID: "op-1"}, nil
				},
				func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
					return &ModelOperation{ID: op.ID, Done: true}, nil
				}),
			atype: ActionTypeBackgroundModel,
			input: `{"messages":[{"role":"user","content":[{"text":"hi"}]}]}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &Genkit{reg: newRegistry()}
			registerAction(r, tt.action)

			desc := tt.action.Desc()
			if desc.Name != tt.action.Name() {
				t.Errorf("Desc().Name = %q, Name() = %q; the two forwarders disagree", desc.Name, tt.action.Name())
			}
			if desc.Type != tt.atype {
				t.Errorf("Desc().Type = %q, want %q", desc.Type, tt.atype)
			}
			if r.reg.lookupAction(desc.Key) == nil {
				t.Errorf("Register() did not reach the registry: no action at key %q", desc.Key)
			}

			res, err := tt.action.RunJSON(context.Background(), json.RawMessage(tt.input), nil)
			if err != nil {
				t.Fatalf("RunJSON() error: %v", err)
			}
			if len(res.Output) == 0 {
				t.Error("RunJSON() returned no result")
			}
		})
	}
}

// A nil receiver reaches a run method whenever a caller holds an
// uninitialized primitive, and dereferencing the embedded action would panic.
// The methods application code calls return INVALID_ARGUMENT instead. RunJSON,
// which only the framework calls on registered actions, is not covered.
func TestForwardersRejectNilReceivers(t *testing.T) {
	ctx := context.Background()

	tests := []struct {
		name string
		call func() error
	}{
		{"tool RunRawMultipart", func() error {
			var tl *Tool[any, any]
			_, err := tl.RunRawMultipart(ctx, nil)
			return err
		}},
		{"resumable tool RunRaw", func() error {
			var tl *ResumableTool[any, any, struct{}]
			_, err := tl.RunRaw(ctx, nil)
			return err
		}},
		{"background Start", func() error {
			var b *BackgroundModel
			_, err := b.Start(ctx, &ModelRequest{})
			return err
		}},
		{"background Check", func() error {
			var b *BackgroundModel
			_, err := b.Check(ctx, &ModelOperation{})
			return err
		}},
		{"background Cancel", func() error {
			var b *BackgroundModel
			_, err := b.Cancel(ctx, &ModelOperation{})
			return err
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.call()
			if err == nil {
				t.Fatal("got nil error, want an error on a nil receiver")
			}
			if !errors.Is(err, status.ErrInvalidArgument) {
				t.Errorf("err = %v, want it to match status.ErrInvalidArgument", err)
			}
		})
	}
}

// Prompt is not in the table above because it has no Register method: a
// prompt is registered when it is defined. Its RunJSON forwarder needs the
// same check.
func TestPromptRunJSONForwardsToAction(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	p := DefinePrompt[any](r, "test/prompt", WithPrompt("hi"))

	res, err := p.RunJSON(context.Background(), json.RawMessage(`{}`), nil)
	if err != nil {
		t.Fatalf("RunJSON() error: %v", err)
	}
	if len(res.Output) == 0 {
		t.Error("RunJSON() returned no result")
	}
}

func TestWithActionContextValue(t *testing.T) {
	parent := WithActionContextValue(context.Background(), "tenant", "acme")
	child := WithActionContextValue(parent, "auth", "ada")

	want := map[string]any{"tenant": "acme", "auth": "ada"}
	if diff := cmp.Diff(want, actionContextFrom(child)); diff != "" {
		t.Errorf("child action context mismatch (-want +got):\n%s", diff)
	}
	// Middleware adding a value must not change what its caller's context holds.
	if diff := cmp.Diff(map[string]any{"tenant": "acme"}, actionContextFrom(parent)); diff != "" {
		t.Errorf("parent action context changed (-want +got):\n%s", diff)
	}
}

func TestActionContextValue(t *testing.T) {
	type user struct {
		UID string `json:"uid"`
	}
	ctx := withActionContext(context.Background(), map[string]any{
		"go":    user{UID: "ada"},
		"json":  map[string]any{"uid": "bob"}, // as the Dev UI sends it
		"count": float64(3),
		"nil":   nil,
	})

	for _, name := range []string{"go", "json"} {
		if got, ok := ActionContextValue[user](ctx, name); !ok || got.UID == "" {
			t.Errorf("ActionContextValue[user](%q) = %+v, %v; want a user", name, got, ok)
		}
	}
	if got, ok := ActionContextValue[int](ctx, "count"); !ok || got != 3 {
		t.Errorf("ActionContextValue[int](count) = %v, %v; want 3, true", got, ok)
	}
	for _, name := range []string{"missing", "nil"} {
		if _, ok := ActionContextValue[user](ctx, name); ok {
			t.Errorf("ActionContextValue[user](%q) ok = true, want false", name)
		}
	}
	if _, ok := ActionContextValue[int](ctx, "json"); ok {
		t.Error("ActionContextValue[int](json) ok = true, want false")
	}
}
