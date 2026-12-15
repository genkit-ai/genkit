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
	"slices"
	"strings"
	"testing"

	"genkit.dev/genkit/v2/internal/tracingtest"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
)

func TestRunInFlow(t *testing.T) {
	r := MustInit(context.Background())
	n := 0
	stepf := func(context.Context) (int, error) {
		n++
		return n, nil
	}

	flow := defineFlow(r, "run", func(ctx context.Context, _ any) ([]int, error) {
		g1, err := Run(ctx, "s1", stepf)
		if err != nil {
			return nil, err
		}
		g2, err := Run(ctx, "s2", stepf)
		if err != nil {
			return nil, err
		}
		return []int{g1, g2}, nil
	})
	got, err := flow.Run(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{1, 2}
	if !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestRunFlow(t *testing.T) {
	r := MustInit(context.Background())
	f := defineFlow(r, "inc", func(ctx context.Context, i int) (int, error) {
		return i + 1, nil
	})
	got, err := f.Run(context.Background(), 2)
	if err != nil {
		t.Fatal(err)
	}
	if want := 3; got != want {
		t.Errorf("got %d, want %d", got, want)
	}
}

func TestRunInFlowPreservesPartialResult(t *testing.T) {
	r := MustInit(context.Background())
	capture := tracingtest.Capture(t)
	boom := errors.New("step failed")
	var stepErr error
	flow := defineFlow(r, "recover-partial", func(ctx context.Context, input string) (string, error) {
		output, err := Run(ctx, "partial-step", func(context.Context) (string, error) {
			return input, boom
		})
		stepErr = err
		return output, nil
	})

	const want = "partial result"
	got, err := flow.Run(context.Background(), want)
	if err != nil {
		t.Fatal(err)
	}
	if !errors.Is(stepErr, boom) {
		t.Errorf("step error = %v, want %v", stepErr, boom)
	}
	if got != want {
		t.Errorf("recovered flow output = %q, want %q", got, want)
	}

	step := capture.First("partial-step")
	if step == nil {
		t.Fatal("partial step span was not recorded")
	}
	if output, ok := tracingtest.Attr(step, "genkit:output"); !ok || output != `"partial result"` {
		t.Errorf("step trace output = %q (present %v), want %q", output, ok, `"partial result"`)
	}
}

func TestFlowNameFromContext(t *testing.T) {
	r := MustInit(context.Background())
	flows := []*Flow[struct{}, string, struct{}]{
		defineFlow(r, "DefineFlow", func(ctx context.Context, _ struct{}) (string, error) {
			return FlowNameFromContext(ctx), nil
		}),
		defineStreamingFlow(r, "DefineStreamingFlow", func(ctx context.Context, _ struct{}, s StreamCallback[struct{}]) (string, error) {
			return FlowNameFromContext(ctx), nil
		}),
	}
	for _, flow := range flows {
		t.Run(flow.Name(), func(t *testing.T) {
			got, err := flow.Run(context.Background(), struct{}{})
			if err != nil {
				t.Fatal(err)
			}
			if want := flow.Name(); got != want {
				t.Errorf("got '%s', want '%s'", got, want)
			}
		})
	}
}

func TestFlowStream(t *testing.T) {
	t.Run("streams values correctly", func(t *testing.T) {
		r := MustInit(context.Background())
		f := defineStreamingFlow(r, "counter", func(ctx context.Context, n int, cb StreamCallback[int]) (int, error) {
			for i := 0; i < n; i++ {
				if err := cb(ctx, i); err != nil {
					return 0, err
				}
			}
			return n, nil
		})

		var streamedValues []int
		var finalOutput int
		var finalDone bool

		for v, err := range f.Stream(context.Background(), 3) {
			if err != nil {
				t.Fatalf("Stream error: %v", err)
			}
			if v.Done {
				finalDone = true
				finalOutput = v.Output
			} else {
				streamedValues = append(streamedValues, v.Chunk)
			}
		}

		wantStreamed := []int{0, 1, 2}
		if !slices.Equal(streamedValues, wantStreamed) {
			t.Errorf("streamed values = %v, want %v", streamedValues, wantStreamed)
		}
		if !finalDone {
			t.Error("expected final Done value")
		}
		if finalOutput != 3 {
			t.Errorf("final output = %d, want 3", finalOutput)
		}
	})

	t.Run("yields error on flow failure", func(t *testing.T) {
		r := MustInit(context.Background())
		f := defineStreamingFlow(r, "failing", func(ctx context.Context, input int, cb StreamCallback[int]) (int, error) {
			return 0, status.Errorf(status.ErrInternal, "flow failed")
		})

		var gotErr error
		for _, err := range f.Stream(context.Background(), 1) {
			if err != nil {
				gotErr = err
			}
		}

		if gotErr == nil {
			t.Error("expected error from failing flow, got nil")
		}
	})
}

func TestFlowRegister(t *testing.T) {
	t.Run("flow can be registered with registry", func(t *testing.T) {
		r := MustInit(context.Background())
		f := defineFlow(r, "test/registerable", func(ctx context.Context, input string) (string, error) {
			return input, nil
		})

		// Flow should already be registered by DefineFlow
		if f.Name() != "test/registerable" {
			t.Errorf("Name() = %q, want %q", f.Name(), "test/registerable")
		}
	})
}

func TestFlowDesc(t *testing.T) {
	t.Run("returns flow descriptor", func(t *testing.T) {
		r := MustInit(context.Background())
		f := defineFlow(r, "test/described", func(ctx context.Context, input struct {
			Name string `json:"name"`
		}) (struct {
			Greeting string `json:"greeting"`
		}, error) {
			return struct {
				Greeting string `json:"greeting"`
			}{Greeting: "Hello " + input.Name}, nil
		})

		desc := f.Desc()

		if desc.Name != "test/described" {
			t.Errorf("Name = %q, want %q", desc.Name, "test/described")
		}
		if desc.InputSchema == nil {
			t.Error("InputSchema is nil")
		}
		if desc.OutputSchema == nil {
			t.Error("OutputSchema is nil")
		}
	})
}

func TestFlowRunJSON(t *testing.T) {
	t.Run("runs flow with JSON input and output", func(t *testing.T) {
		r := MustInit(context.Background())
		f := defineFlow(r, "test/jsonFlow", func(ctx context.Context, input int) (int, error) {
			return input * 2, nil
		})

		got, err := f.RunJSON(context.Background(), []byte("5"), nil)
		if err != nil {
			t.Fatalf("RunJSON error: %v", err)
		}

		if string(got.Output) != "10" {
			t.Errorf("RunJSON result = %s, want %q", got.Output, "10")
		}
	})
}

func TestFlowRunJSONTelemetry(t *testing.T) {
	t.Run("returns telemetry info with result", func(t *testing.T) {
		r := MustInit(context.Background())
		f := defineFlow(r, "test/telemetryFlow", func(ctx context.Context, input int) (int, error) {
			return input + 1, nil
		})

		result, err := f.RunJSON(context.Background(), []byte("5"), nil)
		if err != nil {
			t.Fatalf("RunJSON error: %v", err)
		}

		if string(result.Output) != "6" {
			t.Errorf("Result = %s, want %q", result.Output, "6")
		}
		if result.TraceID == "" {
			t.Error("TraceID is empty")
		}
		if result.SpanID == "" {
			t.Error("SpanID is empty")
		}
	})
}

func TestFlowNameFromContextOutsideFlow(t *testing.T) {
	t.Run("returns empty string outside flow", func(t *testing.T) {
		ctx := context.Background()
		got := FlowNameFromContext(ctx)
		if got != "" {
			t.Errorf("FlowNameFromContext outside flow = %q, want empty string", got)
		}
	})
}

// TestRunNesting pins that work started with the context Run hands to fn
// belongs to the step in the trace.
func TestRunNesting(t *testing.T) {
	r := MustInit(context.Background())
	c := tracingtest.Capture(t)

	flow := defineFlow(r, "nesting", func(ctx context.Context, _ any) (int, error) {
		return Run(ctx, "step", func(ctx context.Context) (int, error) {
			return tracing.RunInNewSpan(ctx, &tracing.SpanMetadata{Name: "inner"}, nil,
				func(context.Context, any) (int, error) { return 1, nil })
		})
	})

	if _, err := flow.Run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	step, inner := c.First("step"), c.First("inner")
	if step == nil || inner == nil {
		t.Fatalf("spans step = %v, inner = %v, want both recorded", step, inner)
	}
	if got, want := inner.ParentSpanID, step.SpanID; got != want {
		t.Errorf("inner parent = %s, want the step %s", got, want)
	}
}

func TestRunOutsideFlow(t *testing.T) {
	_, err := Run(context.Background(), "step", func(context.Context) (int, error) {
		return 42, nil
	})
	if err == nil {
		t.Fatal("expected an error when called outside a flow")
	}
	if !strings.Contains(err.Error(), "flow.Run") {
		t.Errorf("error %q should name the function that was called", err)
	}
}

func TestFlowOptions(t *testing.T) {
	t.Run("DefineFlow and NewFlow apply description and metadata", func(t *testing.T) {
		g := MustInit(context.Background())
		meta := map[string]any{"owner": "platform"}

		f := g.DefineFlow("describedFlow",
			func(ctx context.Context, in string) (string, error) { return in, nil },
			nil,
			WithDescription("first"),
			WithDescription("Greets a caller."),
			WithMetadata(map[string]any{"old": true}),
			WithMetadata(meta),
			WithMetadata(nil),
		)
		// Mutating caller map after definition must not change the descriptor.
		meta["owner"] = "mutated"

		desc := f.Desc()
		if desc.Description != "Greets a caller." {
			t.Errorf("Description = %q, want %q", desc.Description, "Greets a caller.")
		}
		if desc.Metadata["owner"] != "platform" {
			t.Errorf("Metadata[owner] = %v, want %q", desc.Metadata["owner"], "platform")
		}
		if _, hasOld := desc.Metadata["old"]; hasOld {
			t.Errorf("Metadata = %v, want later WithMetadata to replace earlier map", desc.Metadata)
		}
	})

	t.Run("DefineStreamingFlow and NewStreamingFlow apply description and metadata", func(t *testing.T) {
		g := MustInit(context.Background())
		f := g.DefineStreamingFlow("describedStream",
			func(ctx context.Context, in string, cb StreamCallback[string]) (string, error) { return in, nil },
			WithDescription("Streams tokens."),
			WithMetadata(map[string]any{"tier": "gold"}),
		)

		desc := f.Desc()
		if desc.Description != "Streams tokens." {
			t.Errorf("Description = %q, want %q", desc.Description, "Streams tokens.")
		}
		if desc.Metadata["tier"] != "gold" {
			t.Errorf("Metadata[tier] = %v, want %q", desc.Metadata["tier"], "gold")
		}
	})

	t.Run("WithMetadata cannot forge flow description", func(t *testing.T) {
		g := MustInit(context.Background())
		noDesc := g.DefineFlow("noDescFlow",
			func(ctx context.Context, in string) (string, error) { return in, nil },
			WithMetadata(map[string]any{"description": "forged", "owner": "team"}),
		)
		if d := noDesc.Desc(); d.Description != "" || d.Metadata["description"] != nil || d.Metadata["owner"] != "team" {
			t.Errorf("noDesc Desc = {Description:%q Metadata:%v}, want empty description and owner=team", d.Description, d.Metadata)
		}

		withDesc := g.DefineFlow("withDescFlow",
			func(ctx context.Context, in string) (string, error) { return in, nil },
			WithDescription("real"),
			WithMetadata(map[string]any{"description": "forged"}),
		)
		if d := withDesc.Desc(); d.Description != "real" || d.Metadata["description"] != nil {
			t.Errorf("withDesc Desc = {Description:%q Metadata:%v}, want Description=real and no Metadata[description]", d.Description, d.Metadata)
		}
	})
}
