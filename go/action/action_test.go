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

package action_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/internal/tracingtest"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
	"github.com/google/go-cmp/cmp"
)

func incStream(_ context.Context, x int, _ func(context.Context, struct{}) error) (int, error) {
	return x + 1, nil
}

func TestActionRun(t *testing.T) {
	r := genkit.MustInit(context.Background())
	a := defineStreamingAction(r, "test/inc", action.TypeCustom, nil, nil, incStream)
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
		r := genkit.MustInit(context.Background())
		a := defineStreamingAction(r, "test/partial", action.TypeCustom, nil, nil,
			func(_ context.Context, x int, _ func(context.Context, struct{}) error) (int, error) {
				return x + 1, boom
			})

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
		r := genkit.MustInit(context.Background())
		a := defineStreamingAction(r, "test/nothing", action.TypeCustom, nil, nil,
			func(_ context.Context, _ int, _ func(context.Context, struct{}) error) (*int, error) {
				return nil, boom
			})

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
	r := genkit.MustInit(context.Background())
	// Stricter than the Go type, so a valid int can still violate it.
	a := defineStreamingAction(r, "test/inc", action.TypeCustom, nil,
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
	r := genkit.MustInit(context.Background())
	a := defineStreamingAction(r, "test/count", action.TypeCustom, nil, nil, countStream)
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
	r := genkit.MustInit(context.Background())
	// An isolated client, so the assertions hold under -count=N.
	tc := tracingtest.Capture(t)
	name := action.NewName("test", "TestTracing-inc")
	a := defineStreamingAction(r, name, action.TypeCustom, nil, nil, incStream)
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

		r := genkit.MustInit(context.Background())
		a := defineAction(r, "test/describe", action.TypeCustom, meta, nil, fn)

		desc := a.Desc()

		if desc.Name != "test/describe" {
			t.Errorf("Name = %q, want %q", desc.Name, "test/describe")
		}
		if desc.Description != "Test description" {
			t.Errorf("Description = %q, want %q", desc.Description, "Test description")
		}
		if desc.Type != action.TypeCustom {
			t.Errorf("Type = %v, want %v", desc.Type, action.TypeCustom)
		}
		if desc.InputSchema == nil {
			t.Error("InputSchema is nil")
		}
		if desc.OutputSchema == nil {
			t.Error("OutputSchema is nil")
		}
	})

	t.Run("resolves genkit schema references", func(t *testing.T) {
		r := genkit.MustInit(context.Background())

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
		r.RegisterSchema("AgentRequest", inputSchema)
		r.RegisterSchema("AgentResponse", outputSchema)

		fn := func(ctx context.Context, input any) (any, error) { return nil, nil }
		a := action.New(action.TypeCustom, "test/refs", &action.Options{
			InputSchema:  schema.Ref("AgentRequest"),
			OutputSchema: schema.Ref("AgentResponse"),
		}, fn)
		r.RegisterActions(a)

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
		r := genkit.MustInit(context.Background())

		fn := func(ctx context.Context, input any) (any, error) { return nil, nil }
		a := defineAction(r, "test/unresolved", action.TypeCustom, nil, schema.Ref("Missing"), fn)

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
		r := genkit.MustInit(context.Background())
		fn := func(ctx context.Context, input int) (int, error) {
			return input * 2, nil
		}
		a := defineAction(r, "test/telemetry", action.TypeCustom, nil, nil, fn)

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
		r := genkit.MustInit(context.Background())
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
		a := defineStreamingAction(r, "test/streamTelemetry", action.TypeCustom, nil, nil, fn)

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
		r := genkit.MustInit(context.Background())
		fn := func(ctx context.Context, input int) (int, error) {
			return input, nil
		}
		a := defineAction(r, "test/invalidInput", action.TypeCustom, nil, nil, fn)

		_, err := a.RunJSON(context.Background(), []byte("not valid json"), nil)

		if err == nil {
			t.Error("expected error for invalid JSON, got nil")
		}
	})
}

func TestNewActionOf(t *testing.T) {
	t.Run("nil options infers schemas", func(t *testing.T) {
		a := action.New(action.TypeCustom, "double", nil,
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
		a := action.New(action.TypeCustom, "desc", &action.Options{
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
		a := action.New(action.TypeCustom, "desc-meta", &action.Options{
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
		a := action.NewStreaming(action.TypeCustom, "override", &action.Options{
			InputSchema:  in,
			OutputSchema: out,
			StreamSchema: stream,
		}, func(ctx context.Context, s string, cb action.StreamCallback[string]) (string, error) {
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
		a := action.NewStreaming(action.TypeCustom, "streamer", nil,
			func(ctx context.Context, n int, cb action.StreamCallback[string]) (int, error) {
				return n, nil
			})

		if a.Desc().StreamSchema == nil {
			t.Error("streaming action did not infer StreamSchema")
		}
	})

	t.Run("register makes the action resolvable", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		a := action.New(action.TypeCustom, "registered", nil,
			func(ctx context.Context, s string) (string, error) { return s, nil })
		r.RegisterActions(a)

		if got := r.LookupAction(action.KeyFromName(action.TypeCustom, "registered")); got == nil {
			t.Error("action not resolvable after Register")
		}
	})
}

// TestRegisterClearsDynamicMarker pins that the "dynamic" metadata marker
// ("created at runtime, outside any registry") is registration-derived: it
// survives on detached actions and is removed when the action registers into
// a definition-time registry.
func TestRegisterClearsDynamicMarker(t *testing.T) {
	newDynamic := func(name string, metadata map[string]any) *action.Action[string, string, struct{}] {
		return action.New(action.TypeCustom, name, &action.Options{Metadata: metadata},
			func(ctx context.Context, s string) (string, error) { return s, nil })
	}

	t.Run("definition-time registration strips the marker", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		a := newDynamic("detached", map[string]any{"dynamic": true})

		if v, ok := a.Desc().Metadata["dynamic"]; !ok || v != true {
			t.Fatalf("unregistered action missing dynamic marker: %v", a.Desc().Metadata)
		}
		r.RegisterActions(a)
		if _, ok := a.Desc().Metadata["dynamic"]; ok {
			t.Errorf("registered action still carries dynamic marker: %v", a.Desc().Metadata)
		}
	})

	t.Run("caller's metadata map is not mutated", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		metadata := map[string]any{"dynamic": true, "keep": "me"}
		a := newDynamic("detached", metadata)

		r.RegisterActions(a)
		if v, ok := metadata["dynamic"]; !ok || v != true {
			t.Errorf("Register mutated the caller's metadata map: %v", metadata)
		}
		if _, ok := a.Desc().Metadata["keep"]; !ok {
			t.Errorf("stripped metadata lost unrelated keys: %v", a.Desc().Metadata)
		}
	})

	t.Run("actions sharing a metadata map stay independent", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		shared := map[string]any{"dynamic": true}
		a := newDynamic("one", shared)
		b := newDynamic("two", shared)

		r.RegisterActions(a)
		if _, ok := b.Desc().Metadata["dynamic"]; !ok {
			t.Errorf("registering one action stripped the marker from its sibling: %v", b.Desc().Metadata)
		}
	})
}

func TestWithActionContextValue(t *testing.T) {
	parent := action.WithContextValue(context.Background(), "tenant", "acme")
	child := action.WithContextValue(parent, "auth", "ada")

	want := map[string]any{"tenant": "acme", "auth": "ada"}
	if diff := cmp.Diff(want, base.ActionContextFrom(child)); diff != "" {
		t.Errorf("child action context mismatch (-want +got):\n%s", diff)
	}
	// Middleware adding a value must not change what its caller's context holds.
	if diff := cmp.Diff(map[string]any{"tenant": "acme"}, base.ActionContextFrom(parent)); diff != "" {
		t.Errorf("parent action context changed (-want +got):\n%s", diff)
	}
}

func TestActionContextValue(t *testing.T) {
	type user struct {
		UID string `json:"uid"`
	}
	ctx := base.WithActionContext(context.Background(), map[string]any{
		"go":    user{UID: "ada"},
		"json":  map[string]any{"uid": "bob"}, // as the Dev UI sends it
		"count": float64(3),
		"nil":   nil,
	})

	for _, name := range []string{"go", "json"} {
		if got, ok := action.ContextValueAs[user](ctx, name); !ok || got.UID == "" {
			t.Errorf("action.ContextValueAs[user](%q) = %+v, %v; want a user", name, got, ok)
		}
	}
	if got, ok := action.ContextValueAs[int](ctx, "count"); !ok || got != 3 {
		t.Errorf("action.ContextValueAs[int](count) = %v, %v; want 3, true", got, ok)
	}
	for _, name := range []string{"missing", "nil"} {
		if _, ok := action.ContextValueAs[user](ctx, name); ok {
			t.Errorf("action.ContextValueAs[user](%q) ok = true, want false", name)
		}
	}
	if _, ok := action.ContextValueAs[int](ctx, "json"); ok {
		t.Error("action.ContextValueAs[int](json) ok = true, want false")
	}
}

func TestActionDescBoundaryIsolation(t *testing.T) {
	r := genkit.MustInit(context.Background())
	r.RegisterSchema("SharedIn", map[string]any{
		"type":       "object",
		"properties": map[string]any{"name": map[string]any{"type": "string"}},
		"required":   []string{"name"},
	})

	meta := map[string]any{
		"nested": map[string]any{"flag": true},
		"tags":   []string{"a", "b"},
	}
	outSchema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"ok": map[string]any{"type": "boolean"}},
	}
	a := action.New(action.TypeCustom, "isolated", &action.Options{
		Metadata:     meta,
		InputSchema:  map[string]any{"$ref": "genkit:SharedIn"},
		OutputSchema: outSchema,
	}, func(ctx context.Context, in any) (any, error) { return in, nil })
	r.RegisterActions(a)

	// Mutate caller inputs after construction.
	meta["nested"].(map[string]any)["flag"] = false
	meta["tags"].([]string)[0] = "mutated"
	outSchema["properties"].(map[string]any)["ok"].(map[string]any)["type"] = "integer"

	desc1 := a.Desc()
	if got := desc1.Metadata["nested"].(map[string]any)["flag"]; got != true {
		t.Errorf("caller metadata mutation leaked into action: %v", got)
	}
	if got := desc1.Metadata["tags"].([]string)[0]; got != "a" {
		t.Errorf("caller metadata slice mutation leaked into action: %v", got)
	}
	if got := desc1.OutputSchema["properties"].(map[string]any)["ok"].(map[string]any)["type"]; got != "boolean" {
		t.Errorf("caller output schema mutation leaked into action: %v", got)
	}

	// Mutate returned Desc maps, including resolved registry schema.
	desc1.Metadata["nested"].(map[string]any)["flag"] = false
	desc1.Metadata["tags"].([]string)[0] = "mutated"
	desc1.InputSchema["properties"].(map[string]any)["name"].(map[string]any)["type"] = "integer"
	desc1.InputSchema["required"].([]string)[0] = "mutated"
	desc1.OutputSchema["properties"].(map[string]any)["ok"].(map[string]any)["type"] = "string"

	desc2 := a.Desc()
	if got := desc2.Metadata["nested"].(map[string]any)["flag"]; got != true {
		t.Errorf("Desc() metadata mutation leaked back into action: %v", got)
	}
	if got := desc2.Metadata["tags"].([]string)[0]; got != "a" {
		t.Errorf("Desc() slice mutation leaked back into action: %v", got)
	}
	if got := desc2.InputSchema["properties"].(map[string]any)["name"].(map[string]any)["type"]; got != "string" {
		t.Errorf("Desc() resolved input schema mutation leaked into registry: %v", got)
	}
	if got := desc2.InputSchema["required"].([]string)[0]; got != "name" {
		t.Errorf("Desc() resolved input schema required slice mutation leaked into registry: %v", got)
	}
	if got := desc2.OutputSchema["properties"].(map[string]any)["ok"].(map[string]any)["type"]; got != "boolean" {
		t.Errorf("Desc() output schema mutation leaked back into action: %v", got)
	}
}

func defineAction[In, Out any](r *genkit.Genkit, name string, atype action.Type, metadata map[string]any, inputSchema map[string]any, fn action.Func[In, Out]) *action.Action[In, Out, struct{}] {
	a := action.New(atype, name, &action.Options{Metadata: metadata, InputSchema: inputSchema}, fn)
	r.RegisterActions(a)
	return a
}

func defineStreamingAction[In, Out, Stream any](r *genkit.Genkit, name string, atype action.Type, metadata map[string]any, inputSchema map[string]any, fn action.StreamingFunc[In, Out, Stream]) *action.Action[In, Out, Stream] {
	a := action.NewStreaming(atype, name, &action.Options{Metadata: metadata, InputSchema: inputSchema}, fn)
	r.RegisterActions(a)
	return a
}

func TestParseKey(t *testing.T) {
	tests := []struct {
		key          string
		wantType     action.Type
		wantProvider string
		wantID       string
	}{
		{action.NewKey(action.TypeFlow, "", "greet"), action.TypeFlow, "", "greet"},
		{action.NewKey(action.TypeBackgroundModel, "", "my-bg"), action.TypeBackgroundModel, "", "my-bg"},
		{action.NewKey(action.TypeModel, "googlegenai", "gemini"), action.TypeModel, "googlegenai", "gemini"},
		{action.NewKey(action.TypeModel, "vertexai", "a/b/c"), action.TypeModel, "vertexai", "a/b/c"},
		{"", "", "", ""},
		{"flow/greet", "", "", ""},
		{"/flow", "", "", ""},
		{"/flow/", "", "", ""},
		{"//greet", "", "", ""},
		{"/model//gemini", "", "", ""},
	}
	for _, tc := range tests {
		gotType, gotProvider, gotID := action.ParseKey(tc.key)
		if gotType != tc.wantType || gotProvider != tc.wantProvider || gotID != tc.wantID {
			t.Errorf("ParseKey(%q) = (%q, %q, %q), want (%q, %q, %q)",
				tc.key, gotType, gotProvider, gotID, tc.wantType, tc.wantProvider, tc.wantID)
		}
	}
}
