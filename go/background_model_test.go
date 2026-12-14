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
	"genkit.dev/genkit/v2/action"
	"testing"

	"genkit.dev/genkit/v2/status"
)

func TestNewBackgroundModelInputSchema(t *testing.T) {
	startFn := func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
		return &ModelOperation{ID: "op-1"}, nil
	}
	checkFn := func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
		return op, nil
	}

	configSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"temperature": map[string]any{"type": "number"},
		},
	}

	t.Run("config schema is advertised on the start action", func(t *testing.T) {
		m := NewBackgroundModel("test/bgmodel", &BackgroundModelOptions{
			ConfigSchema: configSchema,
		}, startFn, checkFn)

		var action action.Any = m

		props, ok := action.Desc().InputSchema["properties"].(map[string]any)
		if !ok {
			t.Fatalf("input schema has no properties: %v", action.Desc().InputSchema)
		}
		config, ok := props["config"].(map[string]any)
		if !ok {
			t.Fatalf("input schema has no config property: %v", props)
		}
		// The config slot is advertised as the schema or an explicit null so
		// that a typed-nil config passes input validation.
		anyOf, ok := config["anyOf"].([]any)
		if !ok || len(anyOf) != 2 {
			t.Fatalf("config property is not null-tolerant: %v", config)
		}
		schema, ok := anyOf[0].(map[string]any)
		if !ok {
			t.Fatalf("config property is not the supplied schema: %v", anyOf[0])
		}
		configProps, ok := schema["properties"].(map[string]any)
		if !ok {
			t.Fatalf("config property is not the supplied schema: %v", schema)
		}
		if configProps["temperature"] == nil {
			t.Errorf("config schema was not carried through, got %v", configProps)
		}
	})

	t.Run("caller metadata is merged and built-ins win", func(t *testing.T) {
		m := NewBackgroundModel("test/bgmodel", &BackgroundModelOptions{
			Metadata: map[string]any{"team": "media", "type": "bogus"},
		}, startFn, checkFn)

		md := m.Desc().Metadata
		if md["team"] != "media" {
			t.Errorf("caller metadata dropped: %v", md)
		}
		if md["type"] != action.TypeBackgroundModel {
			t.Errorf("built-in type key must win over caller metadata, got %v", md["type"])
		}
	})

	t.Run("label doubles as the description", func(t *testing.T) {
		m := NewBackgroundModel("test/bgmodel", &BackgroundModelOptions{
			Label: "Test Background Model",
		}, startFn, checkFn)

		r := &Genkit{reg: newRegistry()}
		registerAction(r, m)
		for _, key := range []string{
			"/background-model/test/bgmodel",
			"/check-operation/test/bgmodel/check",
		} {
			action := r.reg.lookupAction(key)
			if action == nil {
				t.Fatalf("action %q not registered", key)
			}
			if got := action.Desc().Description; got != "Test Background Model" {
				t.Errorf("%s description = %q, want the label", key, got)
			}
		}
	})

	t.Run("metadata description outranks a defaulted label", func(t *testing.T) {
		m := NewBackgroundModel("test/bgmodel", &BackgroundModelOptions{
			Metadata: map[string]any{"description": "generates videos"},
		}, startFn, checkFn)

		if got := m.Desc().Description; got != "generates videos" {
			t.Errorf("Description = %q, want the caller's metadata description", got)
		}
	})

	t.Run("explicit label outranks the metadata description", func(t *testing.T) {
		m := NewBackgroundModel("test/bgmodel", &BackgroundModelOptions{
			Label:    "Test Background Model",
			Metadata: map[string]any{"description": "generates videos"},
		}, startFn, checkFn)

		if got := m.Desc().Description; got != "Test Background Model" {
			t.Errorf("Description = %q, want the explicit label", got)
		}
	})

	t.Run("input schema is inferred without a config schema", func(t *testing.T) {
		m := NewBackgroundModel("test/bgmodel", nil, startFn, checkFn)

		var action action.Any = m

		props, ok := action.Desc().InputSchema["properties"].(map[string]any)
		if !ok {
			t.Fatalf("input schema has no properties: %v", action.Desc().InputSchema)
		}
		if props["messages"] == nil {
			t.Errorf("input schema is not a ModelRequest schema, got %v", props)
		}
	})
}

// An operation's failure keeps its status through Generate with WithBackground,
// which carries the operation on a model response and back.
func TestGenerateBackgroundKeepsErrorStatus(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)
	registerAction(r, NewBackgroundModel("test/failing", &BackgroundModelOptions{},
		func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
			return &ModelOperation{ID: "op-1", Done: true, Error: status.Errorf(status.ErrInvalidArgument, "bad prompt")}, nil
		},
		func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
	))

	resp, err := r.Generate(context.Background(), WithModelName("test/failing"), WithPrompt("go"), WithBackground())
	if err != nil {
		t.Fatalf("Generate(WithBackground) error = %v", err)
	}
	if !errors.Is(resp.Operation.Error, status.ErrInvalidArgument) {
		t.Errorf("resp.Operation.Error = %v, want it to match ErrInvalidArgument", resp.Operation.Error)
	}
}

// A background model's lifecycle methods are forwarders too, and Cancel and
// SupportsCancel have no other coverage on the concrete type.
func TestBackgroundModelActionLifecycleForwarders(t *testing.T) {
	startFn := func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
		return &ModelOperation{ID: "op-1"}, nil
	}
	checkFn := func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
		return &ModelOperation{ID: op.ID, Done: true}, nil
	}

	t.Run("without cancel", func(t *testing.T) {
		b := NewBackgroundModel("test/no-cancel", nil, startFn, checkFn)
		if b.SupportsCancel() {
			t.Error("SupportsCancel() = true, want false when no cancel function is given")
		}
		if _, err := b.Cancel(context.Background(), &ModelOperation{ID: "op-1"}); !errors.Is(err, status.ErrUnimplemented) {
			t.Errorf("Cancel() error = %v, want %v", err, status.ErrUnimplemented)
		}
	})

	t.Run("with cancel", func(t *testing.T) {
		b := NewBackgroundModel("test/cancel", &BackgroundModelOptions{
			Cancel: func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				return &ModelOperation{ID: op.ID, Done: true}, nil
			},
		}, startFn, checkFn)

		if !b.SupportsCancel() {
			t.Error("SupportsCancel() = false, want true")
		}

		op, err := b.Start(context.Background(), &ModelRequest{Messages: []*Message{NewUserTextMessage("hi")}})
		if err != nil {
			t.Fatalf("Start() error: %v", err)
		}
		if op.ID != "op-1" {
			t.Errorf("Start() ID = %q, want %q", op.ID, "op-1")
		}

		checked, err := b.Check(context.Background(), op)
		if err != nil {
			t.Fatalf("Check() error: %v", err)
		}
		if !checked.Done {
			t.Error("Check() Done = false, want true")
		}

		cancelled, err := b.Cancel(context.Background(), op)
		if err != nil {
			t.Fatalf("Cancel() error: %v", err)
		}
		if !cancelled.Done {
			t.Error("Cancel() Done = false, want true")
		}
	})
}

func TestExplicitBackgroundMode(t *testing.T) {
	ctx := context.Background()

	t.Run("same model name can be registered as both sync and background", func(t *testing.T) {
		g := MustInit(ctx)
		var syncCalls, bgCalls int

		g.DefineModel("test/dual", nil,
			func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
				syncCalls++
				return &ModelResponse{Message: NewModelTextMessage("sync"), FinishReason: FinishReasonStop}, nil
			},
		)
		g.DefineBackgroundModel("test/dual", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				bgCalls++
				return &ModelOperation{ID: "bg-op-1", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				return &ModelOperation{ID: op.ID, Done: true, Output: &ModelResponse{Message: NewModelTextMessage("bg")}}, nil
			},
		)

		resp, err := g.Generate(ctx, WithModelName("test/dual"), WithPrompt("hi"))
		if err != nil {
			t.Fatalf("Generate(sync) error = %v", err)
		}
		if resp.Text() != "sync" || resp.Operation != nil {
			t.Errorf("Generate(sync) = (text=%q, op=%v), want sync without operation", resp.Text(), resp.Operation)
		}

		bgResp, err := g.Generate(ctx, WithModelName("test/dual"), WithPrompt("hi"), WithBackground())
		if err != nil {
			t.Fatalf("Generate(background) error = %v", err)
		}
		if bgResp.Operation == nil || bgResp.Operation.ID != "bg-op-1" {
			t.Fatalf("Generate(background) operation = %+v, want id bg-op-1", bgResp.Operation)
		}
		if syncCalls != 1 || bgCalls != 1 {
			t.Errorf("calls = (sync=%d, bg=%d), want (1, 1)", syncCalls, bgCalls)
		}
	})

	t.Run("lookup by name only resolves matching kind", func(t *testing.T) {
		g := MustInit(ctx)
		var syncCalls, bgCalls int

		g.DefineModel("test/sync-only", nil,
			func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
				syncCalls++
				return &ModelResponse{Message: NewModelTextMessage("sync")}, nil
			},
		)
		g.DefineBackgroundModel("test/bg-only", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				bgCalls++
				return &ModelOperation{ID: "op-1"}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
		)

		if _, err := g.Generate(ctx, WithModelName("test/bg-only"), WithPrompt("hi")); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Generate(bg-only without WithBackground) error = %v, want ErrModelNotFound", err)
		}
		if _, err := g.Generate(ctx, WithModelName("test/sync-only"), WithPrompt("hi"), WithBackground()); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Generate(sync-only with WithBackground) error = %v, want ErrModelNotFound", err)
		}
		if syncCalls != 0 || bgCalls != 0 {
			t.Errorf("no mismatched model should run, got sync=%d bg=%d", syncCalls, bgCalls)
		}
	})

	t.Run("direct model value rejects mismatched mode", func(t *testing.T) {
		g := MustInit(ctx)
		syncModel := NewModel("test/direct-sync", nil,
			func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{Message: NewModelTextMessage("sync")}, nil
			},
		)
		bgModel := NewBackgroundModel("test/direct-bg", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "direct-op"}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
		)

		if _, err := g.Generate(ctx, WithModel(bgModel), WithPrompt("hi")); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("Generate(BackgroundModel without WithBackground) error = %v, want ErrInvalidArgument", err)
		}
		if _, err := g.Generate(ctx, WithModel(syncModel), WithPrompt("hi"), WithBackground()); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("Generate(Model with WithBackground) error = %v, want ErrInvalidArgument", err)
		}

		resp, err := g.Generate(ctx, WithModel(bgModel), WithPrompt("hi"), WithBackground())
		if err != nil || resp.Operation == nil || resp.Operation.ID != "direct-op" {
			t.Errorf("Generate(BackgroundModel, WithBackground) = (%+v, %v), want direct-op", resp, err)
		}
	})

	t.Run("streaming with background fails fast before model resolution", func(t *testing.T) {
		g := MustInit(ctx)
		noopStream := func(context.Context, *ModelResponseChunk) error { return nil }

		if _, err := g.Generate(ctx, WithModelName("does/not-exist"), WithPrompt("hi"), WithBackground(), WithStreaming(noopStream)); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("Generate(WithBackground+WithStreaming) error = %v, want ErrInvalidArgument", err)
		}
		if _, err := g.GenerateWithRequest(ctx, &GenerateActionRequest{
			Model:      "does/not-exist",
			Background: true,
			Messages:   []*Message{NewUserTextMessage("hi")},
		}, WithStreaming(noopStream)); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("GenerateWithRequest(Background+WithStreaming) error = %v, want ErrInvalidArgument", err)
		}

		var streamErr error
		for _, err := range g.GenerateStream(ctx, WithModelName("does/not-exist"), WithPrompt("hi"), WithBackground()) {
			streamErr = err
		}
		if !errors.Is(streamErr, status.ErrInvalidArgument) {
			t.Errorf("GenerateStream(WithBackground) error = %v, want ErrInvalidArgument", streamErr)
		}

		var dataStreamErr error
		for _, err := range g.GenerateDataStream[struct{ X string }](ctx, WithModelName("does/not-exist"), WithPrompt("hi"), WithBackground()) {
			dataStreamErr = err
		}
		if !errors.Is(dataStreamErr, status.ErrInvalidArgument) {
			t.Errorf("GenerateDataStream(WithBackground) error = %v, want ErrInvalidArgument", dataStreamErr)
		}
	})

	t.Run("prompt supports WithBackground and rejects streaming", func(t *testing.T) {
		g := MustInit(ctx)
		g.DefineBackgroundModel("test/prompt-bg", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "prompt-op"}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
		)

		definedBg := g.DefinePrompt[any]("bgPrompt",
			WithModelName("test/prompt-bg"),
			WithBackground(),
			WithPrompt("hello {{name}}"),
		)
		rendered, err := definedBg.Render(ctx, map[string]any{"name": "world"})
		if err != nil {
			t.Fatalf("Render() error = %v", err)
		}
		if !rendered.Background {
			t.Error("Render().Background = false, want true")
		}
		_, resp, err := definedBg.Execute(ctx, map[string]any{"name": "world"})
		if err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
		if resp.Operation == nil || resp.Operation.ID != "prompt-op" {
			t.Errorf("Execute() operation = %+v, want prompt-op", resp.Operation)
		}

		var execStreamErr error
		for _, err := range definedBg.ExecuteStream(ctx, map[string]any{"name": "world"}) {
			execStreamErr = err
		}
		if !errors.Is(execStreamErr, status.ErrInvalidArgument) {
			t.Errorf("ExecuteStream(bgPrompt) error = %v, want ErrInvalidArgument", execStreamErr)
		}

		plain := g.DefinePrompt[any]("plainPrompt", WithModelName("test/prompt-bg"), WithPrompt("hello"))
		_, resp, err = plain.Execute(ctx, nil, WithBackground())
		if err != nil {
			t.Fatalf("Execute(WithBackground) error = %v", err)
		}
		if resp.Operation == nil || resp.Operation.ID != "prompt-op" {
			t.Errorf("Execute(WithBackground) operation = %+v, want prompt-op", resp.Operation)
		}

		if err := g.LoadPromptFromSource("---\nmodel: test/prompt-bg\nbackground: true\n---\nhello {{name}}", "loadedBg"); err != nil {
			t.Fatalf("LoadPromptFromSource() error = %v", err)
		}
		loaded := g.LookupPrompt("loadedBg")
		if loaded == nil {
			t.Fatal("LookupPrompt(loadedBg) = nil")
		}
		loadedRendered, err := loaded.Render(ctx, map[string]any{"name": "world"})
		if err != nil {
			t.Fatalf("loaded.Render() error = %v", err)
		}
		if !loadedRendered.Background {
			t.Error("loaded.Render().Background = false, want true")
		}
		_, resp, err = loaded.Execute(ctx, map[string]any{"name": "world"})
		if err != nil {
			t.Fatalf("loaded.Execute() error = %v", err)
		}
		if resp.Operation == nil || resp.Operation.ID != "prompt-op" {
			t.Errorf("loaded.Execute() operation = %+v, want prompt-op", resp.Operation)
		}
	})

	t.Run("background model constrained output support is honored", func(t *testing.T) {
		g := MustInit(ctx)
		var gotConstrained bool
		g.DefineBackgroundModel("test/constrained-bg", &BackgroundModelOptions{
			Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
		},
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				gotConstrained = req.Output != nil && req.Output.Constrained
				return &ModelOperation{ID: "c-op"}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
		)

		type out struct {
			Answer string `json:"answer"`
		}
		if _, err := g.Generate(ctx, WithModelName("test/constrained-bg"), WithPrompt("hi"), WithOutputType(out{}), WithBackground()); err != nil {
			t.Fatalf("Generate(WithBackground) error = %v", err)
		}
		if !gotConstrained {
			t.Error("req.Output.Constrained = false, want true for background model advertising ConstrainedSupportAll")
		}

		// Descriptor metadata decoded from JSON holds a plain string rather than
		// the typed ConstrainedSupport value.
		wireDesc := action.Desc{
			Metadata: map[string]any{
				"model": map[string]any{
					"supports": map[string]any{
						"constrained": string(ConstrainedSupportAll),
					},
				},
			},
		}
		if !descSupportsConstrained(wireDesc, false) {
			t.Error("descSupportsConstrained(string metadata) = false, want true")
		}
	})

	t.Run("default background model requires WithBackground", func(t *testing.T) {
		bgModel := NewBackgroundModel("test/default-bg", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "def-op"}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
		)
		g := MustInit(ctx, WithDefaultModel(bgModel))

		if _, err := g.Generate(ctx, WithPrompt("hi")); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("Generate(default bg without WithBackground) error = %v, want ErrInvalidArgument", err)
		}
		resp, err := g.Generate(ctx, WithPrompt("hi"), WithBackground())
		if err != nil || resp.Operation == nil || resp.Operation.ID != "def-op" {
			t.Errorf("Generate(default bg, WithBackground) = (%+v, %v), want def-op", resp, err)
		}
	})

	t.Run("missing operation in background response returns ErrFailedPrecondition", func(t *testing.T) {
		g := MustInit(ctx)
		g.DefineBackgroundModel("test/strip-op", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-1"}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
		)
		stripOp := Hooks{
			WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
				return &ModelResponse{}, nil
			},
		}
		if _, err := g.Generate(ctx, WithModelName("test/strip-op"), WithPrompt("hi"), WithBackground(), WithUse(stripOp)); !errors.Is(err, status.ErrFailedPrecondition) {
			t.Errorf("Generate(nil operation) error = %v, want ErrFailedPrecondition", err)
		}
	})
}
