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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/schema"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/internal/tracingtest"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

type noStream = genkit.StreamCallback[struct{}]

func inc(_ context.Context, x int, _ noStream) (int, error) {
	return x + 1, nil
}

func TestActionRun(t *testing.T) {
	r := genkit.MustInit(context.Background())
	a := defineStreamingAction(r, "test/inc", genkit.ActionTypeCustom, nil, nil, inc)
	got, err := a.Run(context.Background(), 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := 4; got != want {
		t.Errorf("got %d, want %d", got, want)
	}
}

func TestActionRunJSON(t *testing.T) {
	r := genkit.MustInit(context.Background())
	a := defineStreamingAction(r, "test/inc", genkit.ActionTypeCustom, nil, nil, inc)
	input := []byte("3")
	want := []byte("4")
	got, err := a.RunJSON(context.Background(), input, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got.Output, want) {
		t.Errorf("got %v, want %v", got, want)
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
		a := defineStreamingAction(r, "test/partial", genkit.ActionTypeCustom, nil, nil,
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
		r := genkit.MustInit(context.Background())
		a := defineStreamingAction(r, "test/nothing", genkit.ActionTypeCustom, nil, nil,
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
	r := genkit.MustInit(context.Background())
	// Stricter than the Go type, so a valid int can still violate it.
	a := defineStreamingAction(r, "test/inc", genkit.ActionTypeCustom, nil,
		map[string]any{"type": "integer", "minimum": 10}, inc)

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

// count streams the numbers from 0 to n-1, then returns n.
func count(ctx context.Context, n int, cb func(context.Context, int) error) (int, error) {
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
	a := defineStreamingAction(r, "test/count", genkit.ActionTypeCustom, nil, nil, count)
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
	name := genkit.NewName("test", "TestTracing-inc")
	a := defineStreamingAction(r, name, genkit.ActionTypeCustom, nil, nil, inc)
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

func TestNewAction(t *testing.T) {
	t.Run("creates unregistered action", func(t *testing.T) {
		fn := func(ctx context.Context, input string) (string, error) {
			return "Hello, " + input, nil
		}
		a := genkit.NewAction(genkit.ActionTypeCustom, "greet", nil, fn)

		if a == nil {
			t.Fatal("genkit.NewAction returned nil")
		}
		if a.Name() != "greet" {
			t.Errorf("Name() = %q, want %q", a.Name(), "greet")
		}
	})

	t.Run("action can be executed", func(t *testing.T) {
		fn := func(ctx context.Context, input int) (int, error) {
			return input * 2, nil
		}
		a := genkit.NewAction(genkit.ActionTypeCustom, "double", nil, fn)

		got, err := a.Run(context.Background(), 5, nil)
		if err != nil {
			t.Fatalf("Run error: %v", err)
		}
		if got != 10 {
			t.Errorf("got %d, want 10", got)
		}
	})

	t.Run("action with custom input schema", func(t *testing.T) {
		customSchema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"name": map[string]any{"type": "string"},
			},
		}
		fn := func(ctx context.Context, input any) (string, error) {
			return "ok", nil
		}
		a := genkit.NewAction(genkit.ActionTypeCustom, "withSchema", &genkit.ActionOptions{InputSchema: customSchema}, fn)

		desc := a.Desc()
		if desc.InputSchema == nil {
			t.Error("InputSchema is nil")
		}
	})

	t.Run("action with metadata", func(t *testing.T) {
		meta := map[string]any{
			"description": "A test action",
			"version":     "1.0",
		}
		fn := func(ctx context.Context, input struct{}) (bool, error) {
			return true, nil
		}
		a := genkit.NewAction(genkit.ActionTypeCustom, "withMeta", &genkit.ActionOptions{Metadata: meta}, fn)

		desc := a.Desc()
		if desc.Description != "A test action" {
			t.Errorf("Description = %q, want %q", desc.Description, "A test action")
		}
	})
}

func TestNewStreamingAction(t *testing.T) {
	t.Run("creates streaming action", func(t *testing.T) {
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
		a := genkit.NewStreamingAction(genkit.ActionTypeCustom, "counter", nil, fn)

		if a == nil {
			t.Fatal("genkit.NewStreamingAction returned nil")
		}
		if a.Name() != "counter" {
			t.Errorf("Name() = %q, want %q", a.Name(), "counter")
		}
	})

	t.Run("streaming action streams correctly", func(t *testing.T) {
		fn := func(ctx context.Context, n int, cb func(context.Context, string) error) (int, error) {
			if cb != nil {
				for i := 0; i < n; i++ {
					if err := cb(ctx, "chunk"); err != nil {
						return 0, err
					}
				}
			}
			return n, nil
		}
		a := genkit.NewStreamingAction(genkit.ActionTypeCustom, "streamer", nil, fn)

		var chunks []string
		got, err := a.Run(context.Background(), 3, func(ctx context.Context, chunk string) error {
			chunks = append(chunks, chunk)
			return nil
		})

		if err != nil {
			t.Fatalf("Run error: %v", err)
		}
		if got != 3 {
			t.Errorf("got %d, want 3", got)
		}
		if len(chunks) != 3 {
			t.Errorf("len(chunks) = %d, want 3", len(chunks))
		}
	})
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
		a := defineAction(r, "test/describe", genkit.ActionTypeCustom, meta, nil, fn)

		desc := a.Desc()

		if desc.Name != "test/describe" {
			t.Errorf("Name = %q, want %q", desc.Name, "test/describe")
		}
		if desc.Description != "Test description" {
			t.Errorf("Description = %q, want %q", desc.Description, "Test description")
		}
		if desc.Type != genkit.ActionTypeCustom {
			t.Errorf("Type = %v, want %v", desc.Type, genkit.ActionTypeCustom)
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
		genkit.DefineSchema(r, "AgentRequest", inputSchema)
		genkit.DefineSchema(r, "AgentResponse", outputSchema)

		fn := func(ctx context.Context, input any) (any, error) { return nil, nil }
		a := genkit.NewAction(genkit.ActionTypeCustom, "test/refs", &genkit.ActionOptions{
			InputSchema:  schema.Ref("AgentRequest"),
			OutputSchema: schema.Ref("AgentResponse"),
		}, fn)
		genkit.RegisterAction(r, a)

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
		a := defineAction(r, "test/unresolved", genkit.ActionTypeCustom, nil, schema.Ref("Missing"), fn)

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

func TestActionRegister(t *testing.T) {
	t.Run("registers action with registry", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		fn := func(ctx context.Context, input string) (string, error) {
			return input, nil
		}
		a := genkit.NewAction(genkit.ActionTypeCustom, "test/register", nil, fn)

		genkit.RegisterAction(r, a)

		key := genkit.KeyFromName(genkit.ActionTypeCustom, "test/register")
		found := genkit.LookupAction(r, key)
		if found == nil {
			t.Error("registered action not found in registry")
		}
	})
}

func TestResolveActionFor(t *testing.T) {
	t.Run("finds registered action", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		fn := func(ctx context.Context, input int) (int, error) {
			return input + 1, nil
		}
		defineAction(r, "test/resolvable", genkit.ActionTypeCustom, nil, nil, fn)

		found := genkit.LookupAction(r, genkit.KeyFromName(genkit.ActionTypeCustom, "test/resolvable")).(*genkit.Action[int, int, struct{}])

		if found == nil {
			t.Fatal("registry.ResolveActionFor returned nil")
		}
		if found.Name() != "test/resolvable" {
			t.Errorf("Name() = %q, want %q", found.Name(), "test/resolvable")
		}
	})

	t.Run("returns nil for non-existent action", func(t *testing.T) {
		r := genkit.MustInit(context.Background())

		found := genkit.LookupAction(r, genkit.KeyFromName(genkit.ActionTypeCustom, "test/nonexistent"))

		if found != nil {
			t.Errorf("registry.ResolveActionFor returned %v, want nil", found)
		}
	})
}

func TestRunJSON(t *testing.T) {
	t.Run("returns telemetry info with result", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		fn := func(ctx context.Context, input int) (int, error) {
			return input * 2, nil
		}
		a := defineAction(r, "test/telemetry", genkit.ActionTypeCustom, nil, nil, fn)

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
		a := defineStreamingAction(r, "test/streamTelemetry", genkit.ActionTypeCustom, nil, nil, fn)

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
		a := defineAction(r, "test/invalidInput", genkit.ActionTypeCustom, nil, nil, fn)

		_, err := a.RunJSON(context.Background(), []byte("not valid json"), nil)

		if err == nil {
			t.Error("expected error for invalid JSON, got nil")
		}
	})
}
