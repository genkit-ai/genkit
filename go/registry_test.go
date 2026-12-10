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
	"testing"

	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/google/go-cmp/cmp"
)

func TestRegisterSchema(t *testing.T) {
	t.Run("registers schema in registry", func(t *testing.T) {
		r := newRegistry()
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"name": map[string]any{"type": "string"},
				"age":  map[string]any{"type": "integer"},
			},
			"required": []any{"name"},
		}

		r.registerSchema("Person", schema)

		found := r.lookupSchema("Person")
		if found == nil {
			t.Fatal("schema not found in registry")
		}
		if diff := cmp.Diff(schema, found); diff != "" {
			t.Errorf("schema mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestResolveSchemaMap(t *testing.T) {
	t.Run("returns nil for nil schema", func(t *testing.T) {
		r := newRegistry()

		resolved, err := resolveSchema(r, nil)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if resolved != nil {
			t.Errorf("expected nil, got %v", resolved)
		}
	})

	t.Run("returns original schema without ref", func(t *testing.T) {
		r := newRegistry()
		schema := map[string]any{
			"type": "string",
		}

		resolved, err := resolveSchema(r, schema)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if diff := cmp.Diff(schema, resolved); diff != "" {
			t.Errorf("schema mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("resolves genkit ref", func(t *testing.T) {
		r := newRegistry()
		originalSchema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id": map[string]any{"type": "integer"},
			},
		}
		r.registerSchema("Entity", originalSchema)

		refSchema := map[string]any{
			"$ref": "genkit:Entity",
		}

		resolved, err := resolveSchema(r, refSchema)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if diff := cmp.Diff(originalSchema, resolved); diff != "" {
			t.Errorf("resolved schema mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("returns original schema for non-genkit ref", func(t *testing.T) {
		r := newRegistry()
		schema := map[string]any{
			"$ref": "#/definitions/Other",
		}

		resolved, err := resolveSchema(r, schema)

		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if diff := cmp.Diff(schema, resolved); diff != "" {
			t.Errorf("schema mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("returns error for missing schema", func(t *testing.T) {
		r := newRegistry()
		refSchema := map[string]any{
			"$ref": "genkit:NonExistent",
		}

		_, err := resolveSchema(r, refSchema)

		if err == nil {
			t.Error("expected error for missing schema, got nil")
		}
	})
}

func TestChildRegistryKeepsDynamicMarker(t *testing.T) {
	child := MustInit(context.Background()).newChild()
	a := action.New(action.TypeCustom, "detached", &action.Options{Metadata: map[string]any{"dynamic": true}},
		func(ctx context.Context, s string) (string, error) { return s, nil })

	RegisterAction(child, a)
	if v, ok := a.Desc().Metadata["dynamic"]; !ok || v != true {
		t.Errorf("child registration stripped the dynamic marker: %v", a.Desc().Metadata)
	}
}

func TestPrimitiveMethodsForwardToAction(t *testing.T) {
	modelFn := func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
	}

	tests := []struct {
		name   string
		action action.Any
		atype  action.Type
		input  string
	}{
		{
			name:   "model",
			action: NewModel("test/model", nil, modelFn),
			atype:  action.TypeModel,
			input:  `{"messages":[{"role":"user","content":[{"text":"hi"}]}]}`,
		},
		{
			name: "embedder",
			action: NewEmbedder("test/embedder", nil, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
				return &EmbedResponse{Embeddings: []*Embedding{{Embedding: []float32{1, 2}}}}, nil
			}),
			atype: action.TypeEmbedder,
			input: `{"input":[{"content":[{"text":"hi"}]}]}`,
		},
		{
			name: "tool",
			action: NewTool("test/tool", "a test tool", func(ctx context.Context, in string) (string, error) {
				return in + "!", nil
			}),
			atype: action.TypeToolV2,
			input: `"hi"`,
		},
		{
			name: "resource",
			action: NewResource("test/resource", "test://doc", func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
				return &ResourceOutput{Content: []*Part{NewTextPart("doc")}}, nil
			}),
			atype: action.TypeResource,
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
			atype: action.TypeBackgroundModel,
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
