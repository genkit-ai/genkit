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

package ai

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/internal/registry"
)

// The concrete primitives hold their core action in a named field and forward
// the core.AnyAction methods to it. A forwarder that calls itself instead of the
// field recurses until the stack overflows. Exercise every forwarder: Generate
// and Embed are covered elsewhere, but RunJSON is not called anywhere else in
// the suite, which is exactly where such a mistake would survive.
func TestPrimitiveMethodsForwardToAction(t *testing.T) {
	modelFn := func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
	}

	tests := []struct {
		name   string
		action core.AnyAction
		atype  core.ActionType
		input  string
	}{
		{
			name:   "model",
			action: NewModel("test/model", nil, modelFn),
			atype:  core.ActionTypeModel,
			input:  `{"messages":[{"role":"user","content":[{"text":"hi"}]}]}`,
		},
		{
			name: "embedder",
			action: NewEmbedder("test/embedder", nil, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
				return &EmbedResponse{Embeddings: []*Embedding{{Embedding: []float32{1, 2}}}}, nil
			}),
			atype: core.ActionTypeEmbedder,
			input: `{"input":[{"content":[{"text":"hi"}]}]}`,
		},
		{
			name: "tool",
			action: NewTool("test/tool", "a test tool", func(ctx context.Context, in string) (string, error) {
				return in + "!", nil
			}),
			atype: core.ActionTypeToolV2,
			input: `"hi"`,
		},
		{
			name: "resource",
			action: NewResource("test/resource", &ResourceOptions{URI: "test://doc"}, func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
				return &ResourceOutput{Content: []*Part{NewTextPart("doc")}}, nil
			}),
			atype: core.ActionTypeResource,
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
			atype: core.ActionTypeBackgroundModel,
			input: `{"messages":[{"role":"user","content":[{"text":"hi"}]}]}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := registry.New()
			registry.Register(r, tt.action)

			desc := tt.action.Desc()
			if desc.Name != tt.action.Name() {
				t.Errorf("Desc().Name = %q, Name() = %q; the two forwarders disagree", desc.Name, tt.action.Name())
			}
			if desc.Type != tt.atype {
				t.Errorf("Desc().Type = %q, want %q", desc.Type, tt.atype)
			}
			if r.LookupAction(desc.Key) == nil {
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

// Prompt is not in the table above because it has no Register method: a
// prompt is registered when it is defined. Its RunJSON forwarder needs the
// same check.
func TestPromptRunJSONForwardsToAction(t *testing.T) {
	r := registry.New()
	p := DefinePrompt[any](r, "test/prompt", WithPrompt("hi"))

	res, err := p.RunJSON(context.Background(), json.RawMessage(`{}`), nil)
	if err != nil {
		t.Fatalf("RunJSON() error: %v", err)
	}
	if len(res.Output) == 0 {
		t.Error("RunJSON() returned no result")
	}
}
