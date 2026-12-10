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
	"github.com/genkit-ai/genkit-go/v2/action"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/status"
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
			ModelOptions: ModelOptions{ConfigSchema: configSchema},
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
			ModelOptions: ModelOptions{Label: "Test Background Model"},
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
			ModelOptions: ModelOptions{Label: "Test Background Model"},
			Metadata:     map[string]any{"description": "generates videos"},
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

// An operation's failure keeps its status through GenerateOperation, which
// carries the operation on a model response and back.
func TestGenerateOperationKeepsErrorStatus(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)
	registerAction(r, NewBackgroundModel("test/failing", &BackgroundModelOptions{},
		func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
			return &ModelOperation{ID: "op-1", Done: true, Error: status.Errorf(status.ErrInvalidArgument, "bad prompt")}, nil
		},
		func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) { return op, nil },
	))

	op, err := GenerateOperation(context.Background(), r, WithModelName("test/failing"), WithPrompt("go"))
	if err != nil {
		t.Fatalf("GenerateOperation() error = %v", err)
	}
	if !errors.Is(op.Error, status.ErrInvalidArgument) {
		t.Errorf("op.Error = %v, want it to match ErrInvalidArgument", op.Error)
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
		if _, err := b.Cancel(context.Background(), &ModelOperation{ID: "op-1"}); err == nil {
			t.Error("Cancel() error = nil, want an error when cancellation is unsupported")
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
