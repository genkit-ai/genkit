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

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"github.com/google/go-cmp/cmp"
)

func TestIsInterruptError(t *testing.T) {
	withData := &base.ToolInterruptError{Data: map[string]any{"step": 3}}
	bare := &base.ToolInterruptError{}
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"with data", withData, true},
		{"bare", bare, true},
		{"wrapped", fmt.Errorf("context: %w", withData), true},
		{"regular error", errors.New("boom"), false},
		{"nil", nil, false},
	} {
		if got := IsInterruptError(tc.err); got != tc.want {
			t.Errorf("%s: IsInterruptError() = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestInterruptErrorAs(t *testing.T) {
	type confirmPayload struct {
		Reason string `json:"reason"`
		Step   int    `json:"step"`
	}
	type reasonView struct {
		Reason string `json:"reason"`
	}

	fromMap := &base.ToolInterruptError{Data: map[string]any{"reason": "approval", "step": 3}}
	fromStruct := &base.ToolInterruptError{Data: confirmPayload{Reason: "approval", Step: 3}}

	for _, tc := range []struct {
		name string
		err  error
	}{
		{"map payload", fromMap},
		{"struct payload", fromStruct},
		{"wrapped", fmt.Errorf("hook: %w", fromMap)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := InterruptErrorAs[confirmPayload](tc.err)
			if !ok || got != (confirmPayload{Reason: "approval", Step: 3}) {
				t.Errorf("InterruptErrorAs[confirmPayload] = (%+v, %v), want ({approval 3}, true)", got, ok)
			}
			view, ok := InterruptErrorAs[reasonView](tc.err)
			if !ok || view.Reason != "approval" {
				t.Errorf("InterruptErrorAs[reasonView] = (%+v, %v), want ({approval}, true)", view, ok)
			}
		})
	}

	for _, tc := range []struct {
		name string
		err  error
	}{
		{"bare interrupt", &base.ToolInterruptError{}},
		{"regular error", errors.New("boom")},
		{"nil", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got, ok := InterruptErrorAs[confirmPayload](tc.err); ok || got != (confirmPayload{}) {
				t.Errorf("InterruptErrorAs = (%+v, %v), want (zero, false)", got, ok)
			}
		})
	}

	t.Run("type mismatch returns false", func(t *testing.T) {
		if _, ok := InterruptErrorAs[string](fromMap); ok {
			t.Error("InterruptErrorAs[string] = true, want false")
		}
	})
}

// TestToolDefinition_OutputSchema pins what a tool advertises as its output,
// to models and on its action (the Dev UI reads the action): the schema of
// its output type, an explicit override when given, and nothing at all when
// the output type carries no schema. The multipart envelope every tool
// function is wrapped in must never be advertised.
func TestToolDefinition_OutputSchema(t *testing.T) {
	type weather struct {
		Temp int    `json:"temp"`
		Sky  string `json:"sky"`
	}

	t.Run("typed output advertises its schema", func(t *testing.T) {
		tl := NewTool("typed", "d", func(ctx context.Context, _ struct{}) (weather, error) {
			return weather{}, nil
		})
		props, _ := tl.Definition().OutputSchema["properties"].(map[string]any)
		if _, ok := props["temp"]; !ok {
			t.Errorf("output schema = %#v, want the weather fields", tl.Definition().OutputSchema)
		}
		if diff := cmp.Diff(tl.Definition().OutputSchema, tl.Desc().OutputSchema); diff != "" {
			t.Errorf("action output schema mismatch (-definition +action):\n%s", diff)
		}
	})

	t.Run("any output advertises no schema", func(t *testing.T) {
		tl := NewTool("anyOut", "d", func(ctx context.Context, _ struct{}) (any, error) {
			return "anything at all", nil
		})
		if got := tl.Definition().OutputSchema; got != nil {
			t.Errorf("output schema = %#v, want none: an unconstrained output is described by no schema", got)
		}
		if got := tl.Desc().OutputSchema; got != nil {
			t.Errorf("action output schema = %#v, want none, not the envelope", got)
		}
	})

	t.Run("explicit output schema wins", func(t *testing.T) {
		custom := map[string]any{
			"type":       "object",
			"properties": map[string]any{"custom": map[string]any{"type": "string"}},
		}
		tl := NewTool("override", "d",
			func(ctx context.Context, _ struct{}) (any, error) { return "not an object", nil },
			WithOutputSchema(custom))
		if diff := cmp.Diff(custom, tl.Definition().OutputSchema); diff != "" {
			t.Errorf("output schema mismatch (-want +got):\n%s", diff)
		}
		// The schema describes the envelope's output field, so the action
		// must not check the envelope against it.
		if _, err := tl.RunRaw(context.Background(), map[string]any{}); err != nil {
			t.Errorf("RunRaw: %v", err)
		}
	})
}

// TestToolWithMetadata pins where a tool's own metadata appears: on its
// definition, where middleware reads it, and on its action, under the keys
// the framework sets.
func TestToolWithMetadata(t *testing.T) {
	tl := NewTool("annotated", "d",
		func(ctx context.Context, _ struct{}) (string, error) { return "", nil },
		WithMetadata(map[string]any{"mcp": map[string]any{"readOnlyHint": true}, "multipart": "mine", "type": "mine"}),
		WithStrictSchema(true))

	def := tl.Definition()
	want := map[string]any{"mcp": map[string]any{"readOnlyHint": true}, "multipart": false, "strict": true, "resumeSchema": def.Metadata["resumeSchema"]}
	if diff := cmp.Diff(want, def.Metadata); diff != "" {
		t.Errorf("definition metadata mismatch (-want +got):\n%s", diff)
	}
	desc := tl.Desc()
	if fmt.Sprint(desc.Metadata["type"]) != "tool.v2" || desc.Metadata["mcp"] == nil {
		t.Errorf("action metadata = %v, want the tool's metadata under the framework's keys", desc.Metadata)
	}
}

func TestLookupTool(t *testing.T) {
	r := newTestRegistry(t)
	if got := r.LookupTool(""); got != nil {
		t.Errorf("LookupTool(\"\") = %v, want nil", got)
	}
	if got := r.LookupTool("nonexistent/tool"); got != nil {
		t.Errorf("LookupTool(nonexistent) = %v, want nil", got)
	}

	defineTool(r, "provider/echo", "echoes input", func(ctx context.Context, s string) (string, error) {
		return s, nil
	})
	if r.LookupAction("/tool.v2/provider/echo") == nil {
		t.Fatal("expected /tool.v2/provider/echo to be registered")
	}
	if got := r.LookupAction("/tool/provider/echo"); got != nil {
		t.Errorf("LookupAction(/tool/provider/echo) = %v, want nil", got)
	}
	var toolEntries int
	for _, a := range r.ListActions() {
		if a.Name() == "provider/echo" {
			toolEntries++
		}
	}
	if toolEntries != 1 {
		t.Errorf("ListActions() has %d entries for provider/echo, want 1", toolEntries)
	}

	// Legacy "tool" actions are not picked up by LookupTool or ListTools.
	legacy := action.New(action.TypeTool, "provider/legacy", nil, func(ctx context.Context, s string) (string, error) {
		return s, nil
	})
	registerAction(r, legacy)
	if got := r.LookupTool("provider/legacy"); got != nil {
		t.Errorf("LookupTool(provider/legacy) = %v, want nil", got)
	}
	for _, tl := range r.ListTools() {
		if tl.Name() == "provider/legacy" {
			t.Error("ListTools() returned legacy tool action")
		}
	}
}

// TestWithStrictSchema verifies the strict-schema flag round-trips through
// Definition().Metadata["strict"] and LookupTool, for both registered and
// dynamic tools.
func TestWithStrictSchema(t *testing.T) {
	type runOnTool func(*testing.T, AnyTool)

	t.Run("absent by default", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineTool(r, "strict/default", "no strict opt", func(ctx context.Context, input struct{}) (string, error) {
			return "", nil
		})
		def := tl.Definition()
		if _, ok := def.Metadata["strict"]; ok {
			t.Errorf("expected strict metadata to be absent by default, got %v", def.Metadata["strict"])
		}
	})

	check := func(want bool) runOnTool {
		return func(t *testing.T, tl AnyTool) {
			t.Helper()
			def := tl.Definition()
			got, ok := def.Metadata["strict"]
			if !ok {
				t.Fatalf("expected strict metadata to be present, got nothing")
			}
			if got != want {
				t.Errorf("strict metadata = %v, want %v", got, want)
			}
		}
	}

	t.Run("DefineTool with WithStrictSchema(true) is surfaced on Definition", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineTool(r, "strict/registered-true", "registered strict",
			func(ctx context.Context, input struct{}) (string, error) { return "", nil },
			WithStrictSchema(true),
		)
		check(true)(t, tl)
	})

	t.Run("DefineTool with WithStrictSchema(false) is surfaced on Definition", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineTool(r, "strict/registered-false", "registered loose",
			func(ctx context.Context, input struct{}) (string, error) { return "", nil },
			WithStrictSchema(false),
		)
		check(false)(t, tl)
	})

	t.Run("LookupTool round-trips the strict flag for registered tools", func(t *testing.T) {
		r := newTestRegistry(t)
		defineTool(r, "strict/lookup-true", "registered strict",
			func(ctx context.Context, input struct{}) (string, error) { return "", nil },
			WithStrictSchema(true),
		)
		found := r.LookupTool("strict/lookup-true")
		if found == nil {
			t.Fatal("LookupTool returned nil")
		}
		check(true)(t, found)
	})

	t.Run("LookupTool round-trips the strict flag for dynamic tools after Register", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := NewTool("strict/dynamic-false", "dynamic loose",
			func(ctx context.Context, input struct{}) (string, error) { return "", nil },
			WithStrictSchema(false),
		)
		check(false)(t, tl)

		registerAction(r, tl)
		found := r.LookupTool("strict/dynamic-false")
		if found == nil {
			t.Fatal("LookupTool returned nil")
		}
		check(false)(t, found)
	})

	t.Run("setting strict twice takes the last value", func(t *testing.T) {
		// WithStrictSchema fills a single slot, so repeating it overwrites
		// rather than failing.
		r := newTestRegistry(t)
		tl := defineTool(r, "strict/double-set", "double set",
			func(ctx context.Context, input struct{}) (string, error) { return "", nil },
			WithStrictSchema(true),
			WithStrictSchema(false),
		)
		check(false)(t, tl)
	})
}

func TestToolRun(t *testing.T) {
	type in struct{ N int }
	type out struct{ Double int }
	double := NewTool("double", "doubles N", func(ctx context.Context, i in) (out, error) {
		if i.N < 0 {
			return out{}, errors.New("negative")
		}
		return out{Double: 2 * i.N}, nil
	})

	t.Run("returns the typed output", func(t *testing.T) {
		got, err := double.Run(context.Background(), in{N: 21})
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if got != (out{Double: 42}) {
			t.Errorf("Run() = %+v, want {Double:42}", got)
		}
	})

	t.Run("returns the tool's error", func(t *testing.T) {
		if _, err := double.Run(context.Background(), in{N: -1}); err == nil || !strings.Contains(err.Error(), "negative") {
			t.Errorf("Run() error = %v, want the tool's error", err)
		}
	})
}

func TestToolRunRaw(t *testing.T) {
	t.Run("returns output from regular tool", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineTool(r, "provider/sum", "Sums numbers", func(ctx context.Context, input struct {
			Nums []int `json:"nums"`
		}) (int, error) {
			sum := 0
			for _, n := range input.Nums {
				sum += n
			}
			return sum, nil
		})

		output, err := tl.RunRaw(context.Background(), map[string]any{
			"nums": []any{1, 2, 3, 4, 5},
		})

		if err != nil {
			t.Fatalf("RunRaw error: %v", err)
		}
		// JSON unmarshalling returns float64 for numbers
		if output.Output != float64(15) {
			t.Errorf("output = %v (%T), want 15", output.Output, output.Output)
		}
	})

	t.Run("returns error from tool", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineTool(r, "provider/fail", "Always fails", func(ctx context.Context, input struct{}) (string, error) {
			return "", errors.New("intentional failure")
		})

		_, err := tl.RunRaw(context.Background(), map[string]any{})
		if err == nil {
			t.Error("expected error, got nil")
		}
	})
}

func TestToolRunRawMultipart(t *testing.T) {
	t.Run("returns full response from multipart tool", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineMultipartTool(r, "provider/fullResp", "Full response",
			func(ctx context.Context, input struct{}) (*ToolResult, error) {
				return &ToolResult{
					Output: "main output",
					Content: []*Part{
						NewTextPart("extra"),
					},
				}, nil
			})

		resp, err := tl.RunRaw(context.Background(), map[string]any{})
		if err != nil {
			t.Fatalf("RunRaw error: %v", err)
		}

		if resp.Output != "main output" {
			t.Errorf("Output = %v, want %q", resp.Output, "main output")
		}
		if len(resp.Content) != 1 {
			t.Errorf("len(Content) = %d, want 1", len(resp.Content))
		}
	})
}

func TestToolInterrupt(t *testing.T) {
	t.Run("tool can interrupt execution", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineTool(r, "provider/interrupter", "Can interrupt",
			func(ctx context.Context, input struct {
				ShouldInterrupt bool `json:"shouldInterrupt"`
			}) (string, error) {
				if input.ShouldInterrupt {
					return "", interruptErr(map[string]any{"step": "confirmation"})
				}
				return "completed", nil
			})

		_, err := tl.RunRaw(context.Background(), map[string]any{
			"shouldInterrupt": true,
		})

		if err == nil {
			t.Fatal("expected interrupt error, got nil")
		}

		var ie *base.ToolInterruptError
		if !errors.As(err, &ie) {
			t.Fatalf("expected *base.ToolInterruptError, got %T", err)
		}
		meta, _ := ie.Data.(map[string]any)
		if meta["step"] != "confirmation" {
			t.Errorf("metadata[step] = %v, want %q", meta["step"], "confirmation")
		}
	})

	t.Run("tool completes without interrupt", func(t *testing.T) {
		r := newTestRegistry(t)
		tl := defineTool(r, "provider/noInterrupt", "No interrupt",
			func(ctx context.Context, input struct {
				ShouldInterrupt bool `json:"shouldInterrupt"`
			}) (string, error) {
				if input.ShouldInterrupt {
					return "", interruptErr(nil)
				}
				return "completed", nil
			})

		output, err := tl.RunRaw(context.Background(), map[string]any{
			"shouldInterrupt": false,
		})

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if output.Output != "completed" {
			t.Errorf("output = %v, want %q", output.Output, "completed")
		}
	})
}

func TestToolWithInputSchemaOption(t *testing.T) {
	t.Run("DefineTool with WithInputSchema", func(t *testing.T) {
		r := newTestRegistry(t)
		customSchema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"customField": map[string]any{"type": "string"},
			},
		}

		tl := defineTool(r, "provider/customInput", "Custom input schema",
			func(ctx context.Context, input any) (string, error) {
				m := input.(map[string]any)
				return m["customField"].(string), nil
			},
			WithInputSchema(customSchema))

		def := tl.Definition()
		if def.InputSchema == nil {
			t.Error("InputSchema is nil")
		}
	})

	t.Run("NewTool with WithInputSchema", func(t *testing.T) {
		customSchema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"field": map[string]any{"type": "number"},
			},
		}

		tl := NewTool("customNew", "Custom new tool",
			func(ctx context.Context, input any) (bool, error) {
				return true, nil
			},
			WithInputSchema(customSchema))

		def := tl.Definition()
		if def.InputSchema == nil {
			t.Error("InputSchema is nil")
		}
	})
}

func TestToolWithOutputSchemaOptions(t *testing.T) {
	customSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"answer": map[string]any{"type": "string"},
		},
	}

	t.Run("registered tool with WithOutputSchema", func(t *testing.T) {
		r := newTestRegistry(t)

		tl := defineTool(r, "provider/customOutput", "Custom output schema",
			func(ctx context.Context, input struct{}) (any, error) { return nil, nil },
			WithOutputSchema(customSchema))

		def := tl.Definition()
		props, ok := def.OutputSchema["properties"].(map[string]any)
		if !ok || props["answer"] == nil {
			t.Errorf("OutputSchema = %v, want the custom schema", def.OutputSchema)
		}
	})

	t.Run("NewTool with WithOutputSchema", func(t *testing.T) {
		tl := NewTool("customOutputNew", "Custom output schema",
			func(ctx context.Context, input struct{}) (any, error) { return nil, nil },
			WithOutputSchema(customSchema))

		def := tl.Definition()
		props, ok := def.OutputSchema["properties"].(map[string]any)
		if !ok || props["answer"] == nil {
			t.Errorf("OutputSchema = %v, want the custom schema", def.OutputSchema)
		}
	})

	t.Run("WithOutputSchemaName resolves through the registry", func(t *testing.T) {
		r := newTestRegistry(t)
		r.reg.registerSchema("Answer", customSchema)

		tl := defineTool(r, "provider/namedOutput", "Named output schema",
			func(ctx context.Context, input struct{}) (any, error) { return nil, nil },
			WithOutputSchemaName("Answer"))

		def := tl.Definition()
		props, ok := def.OutputSchema["properties"].(map[string]any)
		if !ok || props["answer"] == nil {
			t.Errorf("OutputSchema = %v, want the registered Answer schema", def.OutputSchema)
		}
	})

	t.Run("panics when Out is not any", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Error("expected panic for concrete Out with a custom output schema")
			}
		}()

		NewTool("badOut", "Concrete out",
			func(ctx context.Context, input struct{}) (string, error) { return "", nil },
			WithOutputSchema(customSchema))
	})

	t.Run("last output schema wins", func(t *testing.T) {
		tl := NewTool("doubleOut", "Two output schemas",
			func(ctx context.Context, input struct{}) (any, error) { return nil, nil },
			WithOutputSchemaName("Answer"), WithOutputSchema(customSchema))

		def := tl.Definition()
		props, ok := def.OutputSchema["properties"].(map[string]any)
		if !ok || props["answer"] == nil {
			t.Errorf("OutputSchema = %v, want the last schema set", def.OutputSchema)
		}
	})

}

func TestResolveUniqueTools(t *testing.T) {
	t.Run("resolves tools from registry", func(t *testing.T) {
		r := newTestRegistry(t)
		defineTool(r, "provider/tool1", "Tool 1", func(ctx context.Context, input struct{}) (bool, error) {
			return true, nil
		})
		defineTool(r, "provider/tool2", "Tool 2", func(ctx context.Context, input struct{}) (bool, error) {
			return true, nil
		})

		toolRefs := []ToolArg{
			ToolName("provider/tool1"),
			ToolName("provider/tool2"),
		}

		names, newTools, err := resolveUniqueTools(context.Background(), r, toolRefs)

		if err != nil {
			t.Fatalf("resolveUniqueTools error: %v", err)
		}
		if len(names) != 2 {
			t.Errorf("len(names) = %d, want 2", len(names))
		}
		if len(newTools) != 0 {
			t.Errorf("len(newTools) = %d, want 0 (tools already registered)", len(newTools))
		}
	})

	t.Run("deduplicates identical tool refs", func(t *testing.T) {
		r := newTestRegistry(t)
		toolRefs := []ToolArg{
			ToolName("provider/dup"),
			ToolName("provider/dup"),
		}

		names, _, err := resolveUniqueTools(context.Background(), r, toolRefs)
		if err != nil {
			t.Fatalf("resolveUniqueTools error: %v", err)
		}
		if len(names) != 1 || names[0] != "provider/dup" {
			t.Errorf("names = %v, want [provider/dup]", names)
		}
	})

	t.Run("identifies new tools to register", func(t *testing.T) {
		r := newTestRegistry(t)
		newTl := NewTool("provider/brandNew", "Brand new", func(ctx context.Context, input struct{}) (string, error) {
			return "new", nil
		})

		toolRefs := []ToolArg{newTl}

		names, newTools, err := resolveUniqueTools(context.Background(), r, toolRefs)

		if err != nil {
			t.Fatalf("resolveUniqueTools error: %v", err)
		}
		if len(names) != 1 {
			t.Errorf("len(names) = %d, want 1", len(names))
		}
		if len(newTools) != 1 {
			t.Errorf("len(newTools) = %d, want 1", len(newTools))
		}
	})
}

func TestInterruptMetadata(t *testing.T) {
	type ConfirmMeta struct {
		Reason    string  `json:"reason"`
		Amount    float64 `json:"amount"`
		Recipient string  `json:"recipient"`
	}

	t.Run("extracts typed metadata from interrupt part", func(t *testing.T) {
		part := NewToolRequestPart(&ToolRequest{
			Name:  "testTool",
			Input: map[string]any{},
		})
		part.ToolRequest.Interrupt = &ToolInterrupt{Data: map[string]any{
			"reason":    "large amount",
			"amount":    200.0,
			"recipient": "Bob",
		}}

		meta, ok := part.InterruptAs[ConfirmMeta]()
		if !ok {
			t.Fatal("InterruptMetadata() ok = false, want true")
		}
		if meta.Reason != "large amount" {
			t.Errorf("meta.Reason = %q, want %q", meta.Reason, "large amount")
		}
		if meta.Amount != 200.0 {
			t.Errorf("meta.Amount = %v, want %v", meta.Amount, 200.0)
		}
		if meta.Recipient != "Bob" {
			t.Errorf("meta.Recipient = %q, want %q", meta.Recipient, "Bob")
		}
	})

	t.Run("returns false for non-interrupt part", func(t *testing.T) {
		part := NewTextPart("not an interrupt")

		_, ok := part.InterruptAs[ConfirmMeta]()
		if ok {
			t.Error("InterruptMetadata() ok = true for text part, want false")
		}
	})

	t.Run("returns false for nil part", func(t *testing.T) {
		var part *Part
		_, ok := part.InterruptAs[ConfirmMeta]()
		if ok {
			t.Error("InterruptMetadata() ok = true for nil, want false")
		}
	})

	t.Run("returns false when the interrupt carries no data", func(t *testing.T) {
		part := NewToolRequestPart(&ToolRequest{Name: "test"})
		part.ToolRequest.Interrupt = &ToolInterrupt{} // bare interrupt, no data

		_, ok := part.InterruptAs[ConfirmMeta]()
		if ok {
			t.Error("InterruptMetadata() ok = true for a bare interrupt, want false")
		}
	})
}

// wireMetadataOf marshals a part and returns the metadata map it produced, so
// tests can assert the wire contract (the JS-compatible metadata keys) that the
// typed Interrupt and Restart fields fold into.
func wireMetadataOf(t *testing.T, p *Part) map[string]any {
	t.Helper()
	b, err := json.Marshal(p)
	if err != nil {
		t.Fatalf("marshal part: %v", err)
	}
	var wire struct {
		Metadata map[string]any `json:"metadata"`
	}
	if err := json.Unmarshal(b, &wire); err != nil {
		t.Fatalf("unmarshal part: %v", err)
	}
	return wire.Metadata
}

// TestPartClone_IsolatesInterruptPayloads pins that Clone copies the top-level
// container of every payload the interrupt and restart state carry, the way it
// does for Data, so mutating the clone's payload maps leaves the original
// untouched.
func TestPartClone_IsolatesInterruptPayloads(t *testing.T) {
	part := NewToolRequestPart(&ToolRequest{
		Name:      "transfer",
		Input:     map[string]any{"amount": 200},
		Interrupt: &ToolInterrupt{Data: map[string]any{"reason": "confirm"}},
		Restart: &ToolRestart{
			Resume:        map[string]any{"approved": true},
			OriginalInput: []any{"original"},
		},
	})

	cp := part.Clone()
	cp.ToolRequest.Interrupt.Data.(map[string]any)["reason"] = "changed"
	cp.ToolRequest.Restart.Resume.(map[string]any)["approved"] = false
	cp.ToolRequest.Restart.OriginalInput.([]any)[0] = "changed"

	if got := part.ToolRequest.Interrupt.Data.(map[string]any)["reason"]; got != "confirm" {
		t.Errorf("original Interrupt.Data[reason] = %v, want confirm", got)
	}
	if got := part.ToolRequest.Restart.Resume.(map[string]any)["approved"]; got != true {
		t.Errorf("original Restart.Resume[approved] = %v, want true", got)
	}
	if got := part.ToolRequest.Restart.OriginalInput.([]any)[0]; got != "original" {
		t.Errorf("original Restart.OriginalInput[0] = %v, want original", got)
	}

	// A struct payload is shared as is: there is no container to copy.
	type reason struct{ Why string }
	part.ToolRequest.Interrupt.Data = reason{Why: "struct"}
	if got := part.Clone().ToolRequest.Interrupt.Data; got != (reason{Why: "struct"}) {
		t.Errorf("cloned struct payload = %v, want the value copied through", got)
	}
}

// TestInterruptVerbs_NilToolRequest pins that a tool request part with no
// request, which the kind check alone lets through, is declined by every
// verb that would otherwise dereference it: the typed claim reports false,
// and the part verbs return an error.
func TestInterruptVerbs_NilToolRequest(t *testing.T) {
	tl := NewTool("t", "d", func(ctx context.Context, _ struct{}) (string, error) { return "", nil })

	rawKeyed := NewToolRequestPart(nil)
	rawKeyed.Metadata = map[string]any{"interrupt": true}

	for name, part := range map[string]*Part{"raw key": rawKeyed} {
		t.Run(name, func(t *testing.T) {
			if part.ToolRequest.IsInterrupt() || part.ToolRequest.IsRestart() {
				t.Error("a tool request part with no ToolRequest must not read as an interrupt or a restart")
			}
			if err := part.Validate(); err == nil {
				t.Error("Validate() = nil, want the missing request reported")
			}
			if _, ok := tl.Interrupted(part); ok {
				t.Error("Interrupted claimed a part with no request")
			}
			if _, err := part.ToToolRestart(nil); err == nil {
				t.Error("ToToolRestart accepted a part with no request")
			}
			if _, err := part.ToToolRestartWithInput(struct{}{}, nil); err == nil {
				t.Error("ToToolRestartWithInput accepted a part with no request")
			}
			if _, err := part.ToToolResponse("out"); err == nil {
				t.Error("ToToolResponse accepted a part with no request")
			}
		})
	}
}

// TestRestartWithInput_ReplacementIsExplicit pins that the verbs decide
// whether the input is replaced, not the value: the typed verb replaces with
// whatever it is given, a nil pointer included, and the untyped part verb
// refuses a nil input outright.
func TestRestartWithInput_ReplacementIsExplicit(t *testing.T) {
	type in struct {
		Amount int `json:"amount"`
	}
	type confirmation struct {
		Approved bool `json:"approved"`
	}
	original := map[string]any{"amount": float64(200)}
	interrupted := func() *Part {
		p := NewToolRequestPart(&ToolRequest{Name: "transfer", Input: original})
		p.ToolRequest.Interrupt = &ToolInterrupt{}
		return p
	}

	t.Run("typed verb replaces with a nil pointer", func(t *testing.T) {
		tl := NewResumableTool("transfer", "d",
			func(ctx context.Context, _ *in, _ *confirmation) (string, error) { return "", nil })
		call, ok := tl.Interrupted(interrupted())
		if !ok {
			t.Fatal("Interrupted did not claim the part")
		}
		restart := call.RestartWithInput(nil, confirmation{Approved: true})
		if got, ok := restart.ToolRequest.Input.(*in); !ok || got != nil {
			t.Errorf("input = %#v, want the nil pointer the caller gave", restart.ToolRequest.Input)
		}
		if diff := cmp.Diff(original, restart.ToolRequest.Restart.OriginalInput); diff != "" {
			t.Errorf("OriginalInput mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("part verb refuses a nil input", func(t *testing.T) {
		for name, input := range map[string]any{"untyped nil": nil, "typed nil": (*in)(nil)} {
			if _, err := interrupted().ToToolRestartWithInput(input, nil); err == nil {
				t.Errorf("ToToolRestartWithInput(%s) = nil error, want a rejection", name)
			}
		}
	})
}

// TestBuildRestartPart_DropsPendingBookkeeping pins that a restart part does
// not carry the loop's record of a completed sibling (pendingOutput and its
// companions) off the interrupted part it is built from: that record
// describes the request in history, and a restart must not replay it.
func TestBuildRestartPart_DropsPendingBookkeeping(t *testing.T) {
	part := NewToolRequestPart(&ToolRequest{Name: "transfer"})
	part.ToolRequest.Interrupt = &ToolInterrupt{}
	part.Metadata = map[string]any{"pendingOutput": "stale", "pendingMetadata": map[string]any{}, "pendingContent": []any{}, "keep": "me"}

	restart, err := part.ToToolRestart(nil)
	if err != nil {
		t.Fatalf("ToToolRestart: %v", err)
	}
	if diff := cmp.Diff(map[string]any{"keep": "me"}, restart.Metadata); diff != "" {
		t.Errorf("restart metadata mismatch (-want +got):\n%s", diff)
	}
}

// TestPartToRestart_PreservesIdentity pins the shape of a restart part: the
// identity the generate loop matches on survives, unrelated metadata is carried
// over, the interrupt state is dropped, and the source part is left alone. It
// also pins the wire keys the typed state folds into, which the JS runtime
// reads.
func TestPartToRestart_PreservesIdentity(t *testing.T) {
	part := NewToolRequestPart(&ToolRequest{
		Name:  "transfer",
		Ref:   "call-1",
		Input: map[string]any{"amount": float64(200)},
	})
	part.ToolRequest.Interrupt = &ToolInterrupt{Data: map[string]any{"reason": "large_amount"}}
	part.Metadata = map[string]any{"keep": "me"}

	type confirmation struct {
		Approved bool `json:"approved"`
	}
	got, err := part.ToToolRestart(confirmation{Approved: true})
	if err != nil {
		t.Fatalf("ToToolRestart: %v", err)
	}
	if !got.IsToolRequest() {
		t.Fatal("ToToolRestart must produce a tool request part")
	}
	if got.ToolRequest.IsInterrupt() || got.ToolRequest.Interrupt != nil {
		t.Error("the restart part must not carry interrupt state")
	}
	if got.ToolRequest.Name != "transfer" || got.ToolRequest.Ref != "call-1" {
		t.Errorf("identity = %q/%q, want transfer/call-1", got.ToolRequest.Name, got.ToolRequest.Ref)
	}
	if got.ToolRequest.Restart == nil || got.ToolRequest.Restart.Resume.(confirmation) != (confirmation{Approved: true}) {
		t.Errorf("Restart = %+v, want the resume payload", got.ToolRequest.Restart)
	}
	if got.Metadata["keep"] != "me" {
		t.Errorf("unrelated metadata was dropped: %v", got.Metadata)
	}
	if part.ToolRequest.Interrupt == nil || part.ToolRequest.Interrupt.Resolved {
		t.Error("ToToolRestart must not mutate the source part")
	}

	// On the wire the typed state becomes the JS-compatible metadata keys.
	wire := wireMetadataOf(t, got)
	resumed, ok := wire["resumed"].(map[string]any)
	if !ok {
		t.Fatalf("wire resumed = %T, want map[string]any", wire["resumed"])
	}
	if resumed["approved"] != true {
		t.Errorf("wire resumed[approved] = %v, want true", resumed["approved"])
	}
	if _, ok := wire["interrupt"]; ok {
		t.Error("the restart part must not carry an interrupt key on the wire")
	}
	if wire["keep"] != "me" {
		t.Errorf("unrelated metadata missing from the wire: %v", wire)
	}

	// A bare restart marks the call as resumed without carrying data.
	bare, err := part.ToToolRestart(nil)
	if err != nil {
		t.Fatalf("bare ToToolRestart: %v", err)
	}
	if bare.ToolRequest.Restart == nil || bare.ToolRequest.Restart.Resume != nil {
		t.Errorf("bare restart = %+v, want no resume payload", bare.ToolRequest.Restart)
	}
	if wireMetadataOf(t, bare)["resumed"] != true {
		t.Error("a bare restart must be marked resumed on the wire")
	}
}

// TestPartToRestartToResponse_RejectNonInterrupt keeps the part verbs from
// building parts out of anything that isn't an interrupted tool request.
func TestPartToRestartToResponse_RejectNonInterrupt(t *testing.T) {
	plain := NewToolRequestPart(&ToolRequest{Name: "x"}) // never interrupted
	resolved := NewToolRequestPart(&ToolRequest{Name: "x", Interrupt: &ToolInterrupt{Resolved: true}})

	for _, tc := range []struct {
		name string
		part *Part
	}{
		{"non-interrupt tool request", plain},
		{"already resolved interrupt", resolved},
		{"text part", NewTextPart("hi")},
	} {
		if _, err := tc.part.ToToolRestart(nil); err == nil {
			t.Errorf("ToToolRestart(%s) must error", tc.name)
		}
		if _, err := tc.part.ToToolRestartWithInput(map[string]any{}, nil); err == nil {
			t.Errorf("ToToolRestartWithInput(%s) must error", tc.name)
		}
		if _, err := tc.part.ToToolResponse("out"); err == nil {
			t.Errorf("ToToolResponse(%s) must error", tc.name)
		}
	}
}

// TestPartToRestart_NonObjectResume covers the documented constraint: resume
// data must serialize to a JSON object, and a scalar yields an actionable error
// rather than an opaque json failure.
func TestPartToRestart_NonObjectResume(t *testing.T) {
	part := NewToolRequestPart(&ToolRequest{Name: "x"})
	part.ToolRequest.Interrupt = &ToolInterrupt{}

	_, err := part.ToToolRestart("just a string")
	if err == nil {
		t.Fatal("expected an error restarting with non-object resume data")
	}
	if !strings.Contains(err.Error(), "JSON object") {
		t.Errorf("error = %q, want it to mention the JSON object constraint", err)
	}
}

// TestPartToResponse_MarksInterruptResponse pins the marker the generate loop
// keys on to resolve an interrupt instead of re-executing the tool.
func TestPartToResponse_MarksInterruptResponse(t *testing.T) {
	part := NewToolRequestPart(&ToolRequest{Name: "transfer", Ref: "call-1"})
	part.ToolRequest.Interrupt = &ToolInterrupt{}

	got, err := part.ToToolResponse(map[string]any{"status": "cancelled"})
	if err != nil {
		t.Fatalf("ToToolResponse: %v", err)
	}
	if !got.IsToolResponse() {
		t.Fatal("ToToolResponse must produce a tool response part")
	}
	if got.ToolResponse.Name != "transfer" || got.ToolResponse.Ref != "call-1" {
		t.Errorf("identity = %q/%q, want transfer/call-1", got.ToolResponse.Name, got.ToolResponse.Ref)
	}
	if got.Metadata["interruptResponse"] != true {
		t.Errorf("interruptResponse = %v, want true", got.Metadata["interruptResponse"])
	}
}

// TestPartToRestart_LiftsRawInterruptMetadata keeps the part verbs as lenient
// as the type-erased tool verbs they replace: a part hand-assembled with the
// JS "interrupt" metadata key restarts, the caller's map is untouched, and the
// key does not ride along onto the part built from it.
func TestPartToRestart_LiftsRawInterruptMetadata(t *testing.T) {
	raw := map[string]any{"interrupt": map[string]any{"reason": "confirm"}, "keep": "me"}
	part := NewToolRequestPart(&ToolRequest{Name: "transfer", Input: map[string]any{"amount": float64(200)}})
	part.Metadata = raw

	restart, err := part.ToToolRestart(map[string]any{"approved": true})
	if err != nil {
		t.Fatalf("ToToolRestart: %v", err)
	}
	if !restart.ToolRequest.IsRestart() || restart.ToolRequest.Interrupt != nil {
		t.Errorf("restart = %+v, want typed restart state and no interrupt state", restart)
	}
	if _, ok := restart.Metadata["interrupt"]; ok {
		t.Error("the raw interrupt key rode along onto the restart part")
	}
	if restart.Metadata["keep"] != "me" {
		t.Errorf("unrelated metadata was dropped: %v", restart.Metadata)
	}
	if _, ok := raw["interrupt"]; !ok || part.ToolRequest.Interrupt != nil {
		t.Error("ToToolRestart must not mutate the source part")
	}
	wire := wireMetadataOf(t, restart)
	if _, ok := wire["interrupt"]; ok {
		t.Errorf("wire metadata = %v, want no interrupt key", wire)
	}
	if wire["resumed"] == nil {
		t.Errorf("wire metadata = %v, want resumed", wire)
	}

	response, err := part.ToToolResponse("out")
	if err != nil {
		t.Fatalf("ToToolResponse: %v", err)
	}
	if !response.IsToolResponse() {
		t.Error("ToToolResponse must produce a tool response part")
	}

	resolved := NewToolRequestPart(&ToolRequest{Name: "transfer"})
	resolved.Metadata = map[string]any{"resolvedInterrupt": true}
	if _, err := resolved.ToToolRestart(nil); err == nil {
		t.Error("a raw resolvedInterrupt part must not restart")
	}
}

// TestInterrupted_LiftsRawInterruptMetadata is the same leniency on the claim:
// a part hand-assembled with the JS "interrupt" metadata key is claimed on a
// copy, so the parts built from it carry typed state and the source part is
// untouched.
func TestInterrupted_LiftsRawInterruptMetadata(t *testing.T) {
	type approval struct {
		Approved bool `json:"approved"`
	}
	transfer := NewResumableTool("transfer", "d",
		func(ctx context.Context, _ struct{}, _ *approval) (string, error) { return "", nil })

	part := NewToolRequestPart(&ToolRequest{Name: "transfer"})
	part.Metadata = map[string]any{"interrupt": true}

	call, ok := transfer.Interrupted(part)
	if !ok {
		t.Fatal("Interrupted must lift raw interrupt metadata and claim the part")
	}
	restart := call.Restart(approval{Approved: true})
	if !restart.ToolRequest.IsRestart() || restart.Metadata != nil {
		t.Errorf("restart = %+v (metadata %v), want typed restart state and no leftover metadata", restart, restart.Metadata)
	}
	if resp := call.Respond("declined"); !resp.IsToolResponse() {
		t.Errorf("Respond = %+v, want a tool response part", resp)
	}
	if part.ToolRequest.Interrupt != nil || part.Metadata["interrupt"] != true {
		t.Error("the claim must not mutate the source part")
	}
}

// TestInterruptedCall_Verbs pins the parts each verb of a claimed call builds,
// on a Tool, whose resume type is a map.
func TestInterruptedCall_Verbs(t *testing.T) {
	type in struct {
		Value int `json:"value"`
	}
	tl := NewTool("restarter", "d", func(ctx context.Context, input in) (int, error) { return input.Value, nil })
	part := NewToolRequestPart(&ToolRequest{Name: "restarter", Ref: "r1", Input: map[string]any{"value": 10}, Interrupt: &ToolInterrupt{}})
	call, ok := tl.Interrupted(part)
	if !ok {
		t.Fatal("Interrupted did not claim the tool's own interrupt")
	}
	if call.Input.Value != 10 {
		t.Errorf("call.Input = %+v, want the input decoded to the tool's In type", call.Input)
	}

	t.Run("nil map is a bare restart", func(t *testing.T) {
		restart := call.Restart(nil)
		if !restart.ToolRequest.IsRestart() || restart.ToolRequest.Restart.Resume != nil {
			t.Errorf("Restart = %+v, want a bare restart", restart.ToolRequest.Restart)
		}
		if wireMetadataOf(t, restart)["resumed"] != true {
			t.Error("a bare restart must be marked resumed on the wire")
		}
		if restart.ToolRequest.Name != "restarter" || restart.ToolRequest.Ref != "r1" {
			t.Errorf("identity = %q/%q, want restarter/r1", restart.ToolRequest.Name, restart.ToolRequest.Ref)
		}
	})

	t.Run("map resume rides on the part", func(t *testing.T) {
		restart := call.Restart(map[string]any{"approved": true})
		resumed, _ := restart.ToolRequest.Restart.Resume.(map[string]any)
		if resumed["approved"] != true {
			t.Errorf("Resume = %v, want the map", restart.ToolRequest.Restart.Resume)
		}
	})

	t.Run("RestartWithInput preserves the original", func(t *testing.T) {
		restart := call.RestartWithInput(in{Value: 20}, nil)
		if got, _ := restart.ToolRequest.Input.(in); got.Value != 20 {
			t.Errorf("input = %+v, want the new input {20}", restart.ToolRequest.Input)
		}
		orig, _ := restart.ToolRequest.Restart.OriginalInput.(map[string]any)
		if orig["value"] != 10 {
			t.Errorf("OriginalInput = %v, want the original {10}", restart.ToolRequest.Restart.OriginalInput)
		}
		if wireMetadataOf(t, restart)["replacedInput"] == nil {
			t.Error("replacedInput not set on the wire")
		}
	})

	t.Run("Respond marks the interrupt response", func(t *testing.T) {
		resp := call.Respond(7)
		if !resp.IsToolResponse() || resp.ToolResponse.Output != 7 {
			t.Errorf("Respond = %+v, want a tool response carrying 7", resp)
		}
		if resp.ToolResponse.Name != "restarter" || resp.ToolResponse.Ref != "r1" {
			t.Errorf("identity = %q/%q, want restarter/r1", resp.ToolResponse.Name, resp.ToolResponse.Ref)
		}
		if resp.Metadata["interruptResponse"] != true {
			t.Errorf("interruptResponse = %v, want true", resp.Metadata["interruptResponse"])
		}
	})
}

type echoIn struct {
	Text string `json:"text"`
}

func newEchoTool(name string) *Tool[echoIn, string] {
	return NewTool(name, "echoes", func(ctx context.Context, in echoIn) (string, error) {
		return "echo: " + in.Text, nil
	})
}

// callOnceModel asks for the named tool on its first turn and answers with the
// tool's output on the next. It records the tool names of every request and
// streams the tool request when streaming.
func callOnceModel(t *testing.T, r *Genkit, name, toolName string, seen *[][]string) {
	t.Helper()
	defineFakeModel(t, r, fakeModelConfig{
		name: name,
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			var names []string
			for _, d := range req.Tools {
				names = append(names, d.Name)
			}
			*seen = append(*seen, names)
			last := req.Messages[len(req.Messages)-1]
			if last.Role == RoleTool {
				return &ModelResponse{Message: NewModelTextMessage(last.Content[0].ToolResponse.Output.(string))}, nil
			}
			reqPart := NewToolRequestPart(&ToolRequest{Name: toolName, Ref: "1", Input: map[string]any{"text": "hi"}})
			if cb != nil {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{reqPart}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{Message: NewModelMessage(reqPart)}, nil
		},
	})
}

func TestToolsetGenerate(t *testing.T) {
	r := newTestRegistry(t)
	var seen [][]string
	callOnceModel(t, r, "test/toolsetModel", "echo", &seen)

	var gotCtx bool
	type ctxKey struct{}
	ts := NewToolset("srv", func(ctx context.Context) ([]AnyTool, error) {
		gotCtx = ctx.Value(ctxKey{}) == "v"
		return []AnyTool{newEchoTool("srv/echo")}, nil
	})

	var chunkNames []string
	ctx := context.WithValue(testCtx, ctxKey{}, "v")
	resp, err := r.Generate(ctx, WithModelName("test/toolsetModel"),
		WithPrompt("hi"),
		WithTools(ts),
		WithStreaming(func(ctx context.Context, c *ModelResponseChunk) error {
			for _, p := range c.Content {
				if p.IsToolRequest() {
					chunkNames = append(chunkNames, p.ToolRequest.Name)
				}
			}
			return nil
		}),
	)
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if !gotCtx {
		t.Error("toolset did not receive the generation's context")
	}
	if got, want := resp.Text(), "echo: hi"; got != want {
		t.Errorf("resp.Text() = %q, want %q", got, want)
	}
	// The model sees the bare name; the generation keeps the full one.
	if diff := cmp.Diff([][]string{{"echo"}, {"echo"}}, seen); diff != "" {
		t.Errorf("tool names the model saw (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"srv/echo"}, chunkNames); diff != "" {
		t.Errorf("streamed tool request names (-want +got):\n%s", diff)
	}
	var historyNames []string
	for _, msg := range resp.History() {
		for _, p := range msg.Content {
			switch {
			case p.IsToolRequest():
				historyNames = append(historyNames, p.ToolRequest.Name)
			case p.IsToolResponse():
				historyNames = append(historyNames, p.ToolResponse.Name)
			}
		}
	}
	if diff := cmp.Diff([]string{"srv/echo", "srv/echo"}, historyNames); diff != "" {
		t.Errorf("tool names in history (-want +got):\n%s", diff)
	}
}

func TestToolsetErrors(t *testing.T) {
	r := newTestRegistry(t)
	defineFakeModel(t, r, fakeModelConfig{name: "test/toolsetErrModel"})
	defineTool(r, "taken", "registered", func(ctx context.Context, in struct{}) (string, error) { return "", nil })

	tests := []struct {
		name  string
		tools []ToolArg
		want  string
	}{
		{
			name: "toolset fails",
			tools: []ToolArg{NewToolset("broken", func(ctx context.Context) ([]AnyTool, error) {
				return nil, errors.New("server down")
			})},
			want: `toolset "broken": server down`,
		},
		{
			name: "toolset tool has a registered name",
			tools: []ToolArg{NewToolset("set", func(ctx context.Context) ([]AnyTool, error) {
				return []AnyTool{newEchoTool("taken")}, nil
			})},
			want: `tool "taken" of toolset "set" has the name of a registered tool`,
		},
		{
			name: "toolset tool duplicates a tool",
			tools: []ToolArg{
				newEchoTool("echo"),
				NewToolset("set", func(ctx context.Context) ([]AnyTool, error) {
					return []AnyTool{newEchoTool("echo")}, nil
				}),
			},
			want: `duplicate tool "echo"`,
		},
		{
			name: "toolset returns nil tool",
			tools: []ToolArg{NewToolset("set", func(ctx context.Context) ([]AnyTool, error) {
				return []AnyTool{nil}, nil
			})},
			want: "nil tool",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := r.Generate(testCtx, WithModelName("test/toolsetErrModel"), WithPrompt("hi"), WithTools(tc.tools...))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("Generate error = %v, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestBareToolNamesKeepFullNameOnCollision(t *testing.T) {
	r := newTestRegistry(t)
	var got []string
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/collisionModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for _, d := range req.Tools {
				got = append(got, d.Name)
			}
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})

	_, err := r.Generate(testCtx, WithModelName("test/collisionModel"),
		WithPrompt("hi"),
		WithTools(newEchoTool("a/search"), newEchoTool("b/search"), newEchoTool("x/lookup"), newEchoTool("plain")),
	)
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	slices.Sort(got)
	if diff := cmp.Diff([]string{"a/search", "b/search", "lookup", "plain"}, got); diff != "" {
		t.Errorf("tool names the model saw (-want +got):\n%s", diff)
	}
}

func TestPromptWithToolset(t *testing.T) {
	r := newTestRegistry(t)
	var seen [][]string
	callOnceModel(t, r, "test/promptToolsetModel", "echo", &seen)

	ts := NewToolset("srv", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{newEchoTool("srv/echo")}, nil
	})
	p := r.DefinePrompt[any]("withToolset",
		WithModelName("test/promptToolsetModel"),
		WithPrompt("hi"),
		WithTools(ts),
	)
	// The handle a lookup returns executes with the toolset too.
	for name, p := range map[string]*TextPrompt[any]{"defined": p, "looked up": r.LookupPrompt("withToolset")} {
		out, _, err := p.Execute(testCtx, nil)
		if err != nil {
			t.Fatalf("%s: Execute: %v", name, err)
		}
		if want := "echo: hi"; out != want {
			t.Errorf("%s: Execute output = %q, want %q", name, out, want)
		}
	}
}

func TestToolsetRegisteredTools(t *testing.T) {
	r := newTestRegistry(t)
	var seen [][]string
	callOnceModel(t, r, "test/regToolsetModel", "regEcho", &seen)

	reg := defineTool(r, "regEcho", "registered echo", func(ctx context.Context, in echoIn) (string, error) {
		return "reg: " + in.Text, nil
	})
	ts := NewToolset("user-tools", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{reg}, nil
	})

	resp, err := r.Generate(testCtx, WithModelName("test/regToolsetModel"),
		WithPrompt("hi"),
		WithTools(ts),
	)
	if err != nil {
		t.Fatalf("Generate with registered tool in toolset: %v", err)
	}
	if want := "reg: hi"; resp.Text() != want {
		t.Errorf("Generate() = %q, want %q", resp.Text(), want)
	}
}

type embeddedNilToolset struct {
	Toolset
}

func (embeddedNilToolset) Name() string { return "custom" }

func (embeddedNilToolset) Tools(ctx context.Context) ([]AnyTool, error) {
	var nilTool *Tool[struct{}, string]
	return []AnyTool{nilTool}, nil
}

func TestEmbeddedToolsetNilTool(t *testing.T) {
	r := newTestRegistry(t)
	defineFakeModel(t, r, fakeModelConfig{name: "test/nilToolModel"})

	_, err := r.Generate(testCtx, WithModelName("test/nilToolModel"),
		WithPrompt("hi"),
		WithTools(embeddedNilToolset{}),
	)
	if err == nil || !strings.Contains(err.Error(), "nil tool") {
		t.Errorf("Generate error = %v, want nil tool error", err)
	}
}

func TestPromptWithDuplicateToolsetNames(t *testing.T) {
	r := newTestRegistry(t)
	var offered []string
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/dupToolsetPromptModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for _, d := range req.Tools {
				offered = append(offered, d.Name)
			}
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})

	ts1 := NewToolset("github", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{newEchoTool("github_a")}, nil
	})
	ts2 := NewToolset("github", func(ctx context.Context) ([]AnyTool, error) {
		return []AnyTool{newEchoTool("github_b")}, nil
	})
	p := r.DefinePrompt[any]("dupToolsets",
		WithModelName("test/dupToolsetPromptModel"),
		WithPrompt("hi"),
		WithTools(ts1, ts2),
	)
	if _, _, err := p.Execute(testCtx, nil); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	slices.Sort(offered)
	if diff := cmp.Diff([]string{"github_a", "github_b"}, offered); diff != "" {
		t.Errorf("offered tools (-want +got):\n%s", diff)
	}
}
