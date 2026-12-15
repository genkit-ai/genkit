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
	"sync"
	"sync/atomic"
	"testing"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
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

	child.RegisterActions(a)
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
		{"tool RunRaw", func() error {
			var tl *Tool[any, any]
			_, err := tl.RunRaw(ctx, nil)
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
	p := r.DefinePrompt[any]("test/prompt", WithPrompt("hi"))

	res, err := p.RunJSON(context.Background(), json.RawMessage(`{}`), nil)
	if err != nil {
		t.Fatalf("RunJSON() error: %v", err)
	}
	if len(res.Output) == 0 {
		t.Error("RunJSON() returned no result")
	}
}

type testIsolationMW struct {
	Label string `json:"label,omitempty"`
}

func (testIsolationMW) Name() string                        { return "test/iso" }
func (testIsolationMW) New(context.Context) (*Hooks, error) { return &Hooks{}, nil }

func TestRegistryPlainDataIsolation(t *testing.T) {
	t.Run("RegisterSchema isolates caller map", func(t *testing.T) {
		g := MustInit(context.Background())
		s := map[string]any{
			"type":       "object",
			"properties": map[string]any{"name": map[string]any{"type": "string"}},
			"required":   []string{"name"},
		}
		g.RegisterSchema("User", s)

		s["properties"].(map[string]any)["name"].(map[string]any)["type"] = "integer"
		s["required"].([]string)[0] = "mutated"

		stored := g.reg.lookupSchema("User")
		if got := stored["properties"].(map[string]any)["name"].(map[string]any)["type"]; got != "string" {
			t.Errorf("caller schema mutation leaked into registry: %v", got)
		}
		if got := stored["required"].([]string)[0]; got != "name" {
			t.Errorf("caller required slice mutation leaked into registry: %v", got)
		}
	})

	t.Run("RegisterMiddlewares and LookupMiddleware isolate descriptors", func(t *testing.T) {
		g := MustInit(context.Background())
		meta := map[string]any{"nested": map[string]any{"a": "b"}}
		desc := NewMiddlewareDesc(testIsolationMW{}, WithDescription("orig"), WithMetadata(meta))
		g.RegisterMiddlewares(desc)

		// Mutate caller metadata and registered descriptor after registration.
		meta["nested"].(map[string]any)["a"] = "mutated"
		desc.Description = "mutated"
		desc.Metadata["nested"].(map[string]any)["a"] = "mutated2"
		desc.ConfigSchema["type"] = "mutated"

		got1 := g.LookupMiddleware("test/iso")
		if got1.Description != "orig" {
			t.Errorf("Description mutated: %q", got1.Description)
		}
		if got := got1.Metadata["nested"].(map[string]any)["a"]; got != "b" {
			t.Errorf("Metadata mutated: %v", got)
		}
		if got1.ConfigSchema["type"] != "object" {
			t.Errorf("ConfigSchema mutated: %v", got1.ConfigSchema["type"])
		}

		// Mutate looked-up descriptor.
		got1.Description = "changed"
		got1.Metadata["nested"].(map[string]any)["a"] = "changed"
		got1.ConfigSchema["type"] = "changed"

		got2 := g.LookupMiddleware("test/iso")
		if got2.Description != "orig" || got2.Metadata["nested"].(map[string]any)["a"] != "b" || got2.ConfigSchema["type"] != "object" {
			t.Errorf("LookupMiddleware mutation leaked into registry: %+v", got2)
		}
	})

	t.Run("NewModel isolates versions, configSchema, and metadata", func(t *testing.T) {
		versions := []string{"v1", "v2"}
		cfgSchema := map[string]any{"type": "object", "properties": map[string]any{"temp": map[string]any{"type": "number"}}}
		meta := map[string]any{"nested": map[string]any{"k": "v"}}
		m := NewModel("test/iso-model", &ModelOptions{
			Versions:     versions,
			ConfigSchema: cfgSchema,
			Metadata:     meta,
		}, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok"), Request: req}, nil
		})

		versions[0] = "mutated"
		cfgSchema["properties"].(map[string]any)["temp"].(map[string]any)["type"] = "string"
		meta["nested"].(map[string]any)["k"] = "mutated"

		d1 := m.Desc()
		modelMeta := d1.Metadata["model"].(map[string]any)
		if got := modelMeta["versions"].([]string)[0]; got != "v1" {
			t.Errorf("Versions mutation leaked: %v", got)
		}
		customOpts := modelMeta["customOptions"].(map[string]any)
		if got := customOpts["properties"].(map[string]any)["temp"].(map[string]any)["type"]; got != "number" {
			t.Errorf("ConfigSchema mutation leaked: %v", got)
		}
		if got := d1.Metadata["nested"].(map[string]any)["k"]; got != "v" {
			t.Errorf("Metadata mutation leaked: %v", got)
		}

		// Mutate returned Desc maps and slices.
		modelMeta["versions"].([]string)[0] = "changed"
		customOpts["properties"].(map[string]any)["temp"].(map[string]any)["type"] = "boolean"
		d1.Metadata["nested"].(map[string]any)["k"] = "changed"

		d2 := m.Desc()
		modelMeta2 := d2.Metadata["model"].(map[string]any)
		if got := modelMeta2["versions"].([]string)[0]; got != "v1" {
			t.Errorf("Desc() versions mutation leaked: %v", got)
		}
		if got := d2.Metadata["nested"].(map[string]any)["k"]; got != "v" {
			t.Errorf("Desc() metadata mutation leaked: %v", got)
		}
	})

	t.Run("DefinePrompt isolates caller metadata, Desc schemas, and Render output schema", func(t *testing.T) {
		g := MustInit(context.Background())
		g.RegisterSchema("In", map[string]any{
			"type":       "object",
			"properties": map[string]any{"a": map[string]any{"type": "string"}},
		})
		g.RegisterSchema("Out", map[string]any{
			"type":       "object",
			"properties": map[string]any{"x": map[string]any{"type": "string"}},
		})
		callerMeta := map[string]any{"nested": map[string]any{"k": "v"}}
		p := g.DefinePrompt[any]("iso-prompt",
			WithPrompt("hi"),
			WithMetadata(callerMeta),
			WithInputSchemaName("In"),
			WithOutputSchemaName("Out"),
		)

		// DefinePrompt must not mutate callerMeta in place.
		if _, leaked := callerMeta["type"]; leaked {
			t.Errorf("DefinePrompt mutated caller metadata map: %v", callerMeta)
		}
		callerMeta["nested"].(map[string]any)["k"] = "mutated"
		desc := p.Desc()
		if got := desc.Metadata["nested"].(map[string]any)["k"]; got != "v" {
			t.Errorf("caller metadata mutation leaked into prompt: %v", got)
		}

		// Mutate resolved input/output schemas in Prompt.Desc() metadata.
		promptMeta := desc.Metadata["prompt"].(map[string]any)
		promptMeta["input"].(map[string]any)["schema"].(map[string]any)["properties"].(map[string]any)["a"].(map[string]any)["type"] = "integer"
		promptMeta["output"].(map[string]any)["schema"].(map[string]any)["properties"].(map[string]any)["x"].(map[string]any)["type"] = "integer"
		if got := g.reg.lookupSchema("In")["properties"].(map[string]any)["a"].(map[string]any)["type"]; got != "string" {
			t.Errorf("Desc() input schema mutation leaked into registry: %v", got)
		}
		if got := g.reg.lookupSchema("Out")["properties"].(map[string]any)["x"].(map[string]any)["type"]; got != "string" {
			t.Errorf("Desc() output schema mutation leaked into registry: %v", got)
		}

		req, err := p.Render(context.Background(), map[string]any{"a": "hi"})
		if err != nil {
			t.Fatalf("Render: %v", err)
		}
		req.Output.JSONSchema["properties"].(map[string]any)["x"].(map[string]any)["type"] = "integer"
		if got := g.reg.lookupSchema("Out")["properties"].(map[string]any)["x"].(map[string]any)["type"]; got != "string" {
			t.Errorf("Render() Output.JSONSchema mutation leaked into registry: %v", got)
		}
	})

	t.Run("Tool.Definition isolates returned schemas and metadata", func(t *testing.T) {
		g := MustInit(context.Background())
		g.RegisterSchema("ToolIn", map[string]any{
			"type":       "object",
			"properties": map[string]any{"q": map[string]any{"type": "string"}},
		})
		tl := g.DefineTool("isoTool", "desc", func(ctx context.Context, in any) (string, error) {
			return "ok", nil
		}, WithInputSchemaName("ToolIn"), WithMetadata(map[string]any{"nested": map[string]any{"k": "v"}}))

		def1 := tl.Definition()
		def1.InputSchema["properties"].(map[string]any)["q"].(map[string]any)["type"] = "integer"
		def1.Metadata["nested"].(map[string]any)["k"] = "mutated"

		def2 := tl.Definition()
		if got := def2.InputSchema["properties"].(map[string]any)["q"].(map[string]any)["type"]; got != "string" {
			t.Errorf("Tool.Definition InputSchema mutation leaked: %v", got)
		}
		if got := def2.Metadata["nested"].(map[string]any)["k"]; got != "v" {
			t.Errorf("Tool.Definition Metadata mutation leaked: %v", got)
		}
	})
}

func TestChildListActionsDeduplicatesByKeyNotName(t *testing.T) {
	root := MustInit(context.Background())
	root.DefineFlow("shared", func(ctx context.Context, s string) (string, error) { return s, nil })

	child := root.newChild()
	tl := NewTool("shared", "tool sharing bare name with parent flow", func(ctx context.Context, s string) (string, error) {
		return s, nil
	})
	tl.registerDynamicTool(child)

	var foundFlow, foundTool bool
	for _, a := range child.ListActions() {
		switch a.Desc().Type {
		case action.TypeFlow:
			if a.Name() == "shared" {
				foundFlow = true
			}
		case action.TypeToolV2:
			if a.Name() == "shared" {
				foundTool = true
			}
		}
	}
	if !foundFlow || !foundTool {
		t.Errorf("child.ListActions() foundFlow=%v foundTool=%v, want both true", foundFlow, foundTool)
	}
}

type countingDynamicPlugin struct {
	resolved atomic.Int64
}

func (p *countingDynamicPlugin) Name() string                               { return "cdyn" }
func (p *countingDynamicPlugin) Init(context.Context) ([]action.Any, error) { return nil, nil }
func (p *countingDynamicPlugin) ListActions(context.Context) ([]action.Desc, error) {
	return nil, nil
}
func (p *countingDynamicPlugin) ResolveAction(atype action.Type, id string) action.Any {
	if atype != action.TypeModel {
		return nil
	}
	p.resolved.Add(1)
	return NewModel("cdyn/"+id, nil, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage(id), Request: req}, nil
	})
}

func TestChildResolveActionCachesOnOwnerPluginRegistry(t *testing.T) {
	plug := &countingDynamicPlugin{}
	root := MustInit(context.Background(), WithPlugins(plug))

	const workers = 16
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			child := root.newChild()
			if m := child.LookupModel("cdyn/shared-model"); m == nil {
				t.Errorf("child.LookupModel returned nil")
			}
		}()
	}
	wg.Wait()

	if got := plug.resolved.Load(); got != 1 {
		t.Errorf("ResolveAction calls across child registries = %d, want 1", got)
	}
	if root.reg.lookupAction(action.KeyFromName(action.TypeModel, "cdyn/shared-model")) == nil {
		t.Error("resolved action was not cached on root registry")
	}
}

func TestChildToolResolvesSchemasWithoutMutatingTool(t *testing.T) {
	root := MustInit(context.Background())
	root.RegisterSchema("ChildIn", map[string]any{
		"type":       "object",
		"properties": map[string]any{"q": map[string]any{"type": "string"}},
		"required":   []string{"q"},
	})
	dynTool := NewTool("dynChildTool", "echo", func(ctx context.Context, in any) (string, error) {
		return in.(map[string]any)["q"].(string), nil
	}, WithInputSchemaName("ChildIn"))

	child := root.newChild()
	dynTool.registerDynamicTool(child)

	// Shared tool remains unbound so concurrent requests never race.
	if dynTool.registry != nil {
		t.Error("registerDynamicTool on child mutated shared tool.registry")
	}

	// Raw LookupAction and ListActions resolve named genkit: schemas too.
	raw := child.LookupAction(action.KeyFromName(action.TypeToolV2, "dynChildTool"))
	if raw == nil {
		t.Fatal("child.LookupAction returned nil")
	}
	if got := raw.Desc().InputSchema["type"]; got != "object" {
		t.Errorf("child.LookupAction().Desc().InputSchema[type] = %v, want object", got)
	}

	looked := child.LookupTool("dynChildTool")
	if looked == nil {
		t.Fatal("child.LookupTool returned nil")
	}
	if !sameAction(looked.toolAction(), dynTool.toolAction()) {
		t.Error("child registry should preserve action identity via sameAction")
	}
	if got := looked.(action.Any).Desc().InputSchema["type"]; got != "object" {
		t.Errorf("LookupTool().Desc().InputSchema[type] = %v, want object", got)
	}
	if got := looked.Definition().InputSchema["type"]; got != "object" {
		t.Errorf("LookupTool().Definition().InputSchema[type] = %v, want object", got)
	}
	// RunRaw resolves genkit: schemas even with a bare context.Background().
	res, err := looked.RunRaw(context.Background(), map[string]any{"q": "hello"})
	if err != nil {
		t.Fatalf("LookupTool().RunRaw: %v", err)
	}
	if res.Output != "hello" {
		t.Errorf("RunRaw output = %v, want hello", res.Output)
	}
}

func TestFromContextSeesMiddlewareToolsWithDynamicTools(t *testing.T) {
	g := MustInit(context.Background())
	mwTool := NewTool("mwVisible", "middleware tool", func(ctx context.Context, s string) (string, error) {
		return s, nil
	})
	dynTool := NewTool("dynCaller", "checks FromContext", func(ctx context.Context, _ string) (string, error) {
		if FromContext(ctx).LookupTool("mwVisible") == nil {
			return "", errors.New("FromContext(ctx).LookupTool(mwVisible) returned nil")
		}
		return "found", nil
	})
	model := g.DefineModel("test/mw-ctx-model", &ModelOptions{Supports: &ModelSupports{Multiturn: true, Tools: true}}, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
		for _, m := range req.Messages {
			for _, p := range m.Content {
				if p.IsToolResponse() {
					return &ModelResponse{Request: req, Message: NewModelTextMessage(p.ToolResponse.Output.(string))}, nil
				}
			}
		}
		return &ModelResponse{
			Request: req,
			Message: &Message{
				Role: RoleModel,
				Content: []*Part{NewToolRequestPart(&ToolRequest{
					Name:  "dynCaller",
					Input: "go",
					Ref:   "1",
				})},
			},
		}, nil
	})

	resp, err := g.Generate(context.Background(),
		WithModel(model),
		WithTools(dynTool),
		WithUse(Hooks{Tools: []AnyTool{mwTool}}),
		WithPrompt("run"),
	)
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if got := resp.Text(); got != "found" {
		t.Errorf("got %q, want %q", got, "found")
	}
}

func TestPromptIsolatesConfigDefaultInputAndMiddlewareRefs(t *testing.T) {
	g := MustInit(context.Background())
	cfg := map[string]any{"temperature": 0.2, "nested": map[string]any{"a": "b"}}
	defIn := map[string]any{"name": "alice", "meta": map[string]any{"k": "v"}}
	mwCfg := map[string]any{"mode": "strict"}

	p := g.DefinePrompt[any]("iso-config-prompt",
		WithPrompt("hi {{name}}"),
		WithConfig(cfg),
		WithInputType(defIn),
		WithUse(middlewareRefArg{name: "test/mw", config: mwCfg}),
	)

	// Mutate caller inputs after DefinePrompt.
	cfg["temperature"] = 0.9
	cfg["nested"].(map[string]any)["a"] = "mutated"
	defIn["name"] = "bob"
	defIn["meta"].(map[string]any)["k"] = "mutated"
	mwCfg["mode"] = "mutated"

	// Render returns isolated Config and Use entries.
	req1, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render 1: %v", err)
	}
	if got := req1.Config.(map[string]any)["temperature"]; got != 0.2 {
		t.Errorf("caller Config mutation leaked: %v", got)
	}
	if got := req1.Messages[0].Text(); got != "hi alice" {
		t.Errorf("caller DefaultInput mutation leaked: %q", got)
	}
	if got := req1.Use[0].Config.(map[string]any)["mode"]; got != "strict" {
		t.Errorf("caller MiddlewareRef config mutation leaked: %v", got)
	}

	// Mutating req1 must not affect req2.
	req1.Config.(map[string]any)["temperature"] = 0.8
	req1.Config.(map[string]any)["nested"].(map[string]any)["a"] = "changed"
	req1.Use[0].Name = "changed"
	req1.Use[0].Config.(map[string]any)["mode"] = "changed"

	req2, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render 2: %v", err)
	}
	if got := req2.Config.(map[string]any)["temperature"]; got != 0.2 {
		t.Errorf("Render Config mutation leaked: %v", got)
	}
	if got := req2.Config.(map[string]any)["nested"].(map[string]any)["a"]; got != "b" {
		t.Errorf("Render nested Config mutation leaked: %v", got)
	}
	if got := req2.Use[0].Config.(map[string]any)["mode"]; got != "strict" {
		t.Errorf("Render Use Config mutation leaked: %v", got)
	}

	// Mutating Desc().Metadata["prompt"]["use"] must not affect stored descriptor.
	d1 := p.Desc()
	use1 := d1.Metadata["prompt"].(map[string]any)["use"].([]*MiddlewareRef)
	use1[0].Name = "tampered"
	use1[0].Config.(map[string]any)["mode"] = "tampered"

	d2 := p.Desc()
	use2 := d2.Metadata["prompt"].(map[string]any)["use"].([]*MiddlewareRef)
	if use2[0].Name != "test/mw" || use2[0].Config.(map[string]any)["mode"] != "strict" {
		t.Errorf("Desc() MiddlewareRef mutation leaked: %+v", use2[0])
	}
}

func TestNestedGenerateWithToolsShadowsOuterTool(t *testing.T) {
	g := MustInit(context.Background())

	innerModel := g.DefineModel("test/shadow-inner", &ModelOptions{Supports: &ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
			for _, m := range req.Messages {
				for _, p := range m.Content {
					if p.IsToolResponse() {
						return &ModelResponse{Request: req, Message: NewModelTextMessage(p.ToolResponse.Output.(string))}, nil
					}
				}
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "helper", Input: "go", Ref: "1"})},
				},
			}, nil
		},
	)

	outerHelper := NewTool("helper", "outer helper", func(ctx context.Context, _ string) (string, error) {
		return "outer", nil
	})
	caller := NewTool("caller", "calls inner Generate with shadowing helper", func(ctx context.Context, _ string) (string, error) {
		innerHelper := NewTool("helper", "inner helper", func(ctx context.Context, _ string) (string, error) {
			return "inner", nil
		})
		resp, err := FromContext(ctx).Generate(ctx,
			WithModel(innerModel),
			WithTools(innerHelper),
			WithPrompt("run"),
		)
		if err != nil {
			return "", err
		}
		return resp.Text(), nil
	})

	outerModel := g.DefineModel("test/shadow-outer", &ModelOptions{Supports: &ModelSupports{Multiturn: true, Tools: true}},
		func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
			for _, m := range req.Messages {
				for _, p := range m.Content {
					if p.IsToolResponse() {
						return &ModelResponse{Request: req, Message: NewModelTextMessage(p.ToolResponse.Output.(string))}, nil
					}
				}
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "caller", Input: "go", Ref: "1"})},
				},
			}, nil
		},
	)

	resp, err := g.Generate(context.Background(),
		WithModel(outerModel),
		WithTools(outerHelper, caller),
		WithPrompt("start"),
	)
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if got := resp.Text(); got != "inner" {
		t.Errorf("got %q, want %q", got, "inner")
	}
}

func TestDefinePromptAndToolOnChildRegistryBindSchemas(t *testing.T) {
	root := MustInit(context.Background())
	root.RegisterSchema("S", map[string]any{
		"type":       "object",
		"properties": map[string]any{"q": map[string]any{"type": "string"}},
		"required":   []string{"q"},
	})
	child := root.newChild()

	p := child.DefinePrompt[any]("child-p", WithInputSchemaName("S"), WithPrompt("hi {{q}}"))
	if got := p.Desc().InputSchema["type"]; got != "object" {
		t.Errorf("child DefinePrompt Desc().InputSchema[type] = %v, want object", got)
	}
	req, err := p.Render(context.Background(), map[string]any{"q": "world"})
	if err != nil {
		t.Fatalf("child prompt Render(context.Background()): %v", err)
	}
	if got := req.Messages[0].Text(); got != "hi world" {
		t.Errorf("Render text = %q, want %q", got, "hi world")
	}

	tl := child.DefineTool("child-t", "desc", func(ctx context.Context, in any) (string, error) {
		return in.(map[string]any)["q"].(string), nil
	}, WithInputSchemaName("S"))
	if got := tl.Definition().InputSchema["type"]; got != "object" {
		t.Errorf("child DefineTool Definition().InputSchema[type] = %v, want object", got)
	}
	out, err := tl.Run(context.Background(), map[string]any{"q": "ok"})
	if err != nil {
		t.Fatalf("child tool Run(context.Background()): %v", err)
	}
	if out != "ok" {
		t.Errorf("tool Run = %q, want %q", out, "ok")
	}
}

func TestChildRegisterPartialAndHelperStayLocal(t *testing.T) {
	root := MustInit(context.Background())
	root.RegisterPartial("shared", "root")

	c1 := root.newChild()
	c2 := root.newChild()

	c1.RegisterPartial("header", "c1-header")
	c2.RegisterPartial("header", "c2-header")
	c1.RegisterHelper("wrap", func(s string) string { return "[" + s + "]" })
	c2.RegisterHelper("wrap", func(s string) string { return "(" + s + ")" })

	p1 := c1.DefinePrompt[any]("p1", WithPrompt("{{> header}}-{{wrap \"x\"}}"))
	p2 := c2.DefinePrompt[any]("p2", WithPrompt("{{> header}}-{{wrap \"x\"}}"))
	r1, err := p1.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("c1 Render: %v", err)
	}
	r2, err := p2.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("c2 Render: %v", err)
	}
	if got := r1.Messages[0].Text(); got != "c1-header-[x]" {
		t.Errorf("c1 rendered %q, want %q", got, "c1-header-[x]")
	}
	if got := r2.Messages[0].Text(); got != "c2-header-(x)" {
		t.Errorf("c2 rendered %q, want %q", got, "c2-header-(x)")
	}
	// Root must not contain child-registered partials or helpers.
	if _, ok := root.reg.cloneDotprompt().Partials["header"]; ok {
		t.Error("child partial leaked into root registry")
	}
	if _, ok := root.reg.cloneDotprompt().Helpers["wrap"]; ok {
		t.Error("child helper leaked into root registry")
	}
}

func TestToolRunDoesNotLeakForeignSchemaLookupIntoContext(t *testing.T) {
	g1 := MustInit(context.Background())
	g1.RegisterSchema("OnlyG1", map[string]any{
		"type":       "object",
		"properties": map[string]any{"x": map[string]any{"type": "string"}},
		"required":   []string{"x"},
	})
	g2 := MustInit(context.Background())
	g2.RegisterSchema("OnlyG2", map[string]any{
		"type":       "object",
		"properties": map[string]any{"y": map[string]any{"type": "string"}},
		"required":   []string{"y"},
	})

	unreg := NewTool("unregG2", "uses OnlyG2", func(ctx context.Context, in any) (string, error) {
		return in.(map[string]any)["y"].(string), nil
	}, WithInputSchemaName("OnlyG2"))

	// Tool registered on g1 runs inside a ctx belonging to g2.
	t1 := g1.DefineTool("t1", "registered on g1", func(ctx context.Context, in any) (string, error) {
		return unreg.Run(ctx, map[string]any{"y": "from-g2"})
	}, WithInputSchemaName("OnlyG1"))

	out, err := t1.Run(withGenkit(context.Background(), g2), map[string]any{"x": "from-g1"})
	if err != nil {
		t.Fatalf("t1.Run inside g2 context: %v", err)
	}
	if out != "from-g2" {
		t.Errorf("got %q, want %q", out, "from-g2")
	}
}

type lookupTestMiddleware struct{}

func (lookupTestMiddleware) Name() string                        { return "test/mw" }
func (lookupTestMiddleware) New(context.Context) (*Hooks, error) { return &Hooks{}, nil }

type lookupDynModelPlugin struct{}

func (lookupDynModelPlugin) Name() string { return "dynprov" }
func (lookupDynModelPlugin) Init(context.Context) ([]action.Any, error) {
	return nil, nil
}
func (lookupDynModelPlugin) ListActions(context.Context) ([]action.Desc, error) { return nil, nil }
func (lookupDynModelPlugin) ResolveAction(atype action.Type, id string) action.Any {
	if atype != action.TypeModel {
		return nil
	}
	return NewModel("dynprov/"+id, nil, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage(id)}, nil
	})
}

func TestLookupAcceptsPrefixedKeys(t *testing.T) {
	g := MustInit(context.Background(), WithPlugins(lookupDynModelPlugin{}))

	g.DefineModel("prov/m1", nil, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
	})
	// Model whose provider happens to be "tool" verifies that a mismatched
	// "/tool/tricky" key is rejected rather than colliding with "/model/tool/tricky".
	g.DefineModel("tool/tricky", nil, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
	})
	g.DefineBackgroundModel("prov/bg1", nil,
		func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
			return &ModelOperation{ID: "op"}, nil
		},
		func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
			return op, nil
		},
	)
	g.DefineEmbedder("prov/e1", nil, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
		return &EmbedResponse{}, nil
	})
	g.DefineTool("prov/t1", "test tool", func(ctx context.Context, in string) (string, error) {
		return in, nil
	})
	g.reg.registerAction("/tool/legacyOnly", action.New(action.TypeTool, "legacyOnly", nil, func(ctx context.Context, in any) (any, error) {
		return in, nil
	}))
	g.DefineResource("prov/r1", "test://r1", func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
		return &ResourceOutput{}, nil
	})
	g.DefinePrompt[any]("sub/p1", WithPrompt("hi"))
	g.reg.registerValue(promptFallbackPrefix+"p1", &promptFallback{name: "sub/p1"})
	g.RegisterMiddlewares(NewMiddlewareDesc(lookupTestMiddleware{}))

	t.Run("LookupModel", func(t *testing.T) {
		if m := g.LookupModel("/model/prov/m1"); m == nil || m.Name() != "prov/m1" {
			t.Errorf("LookupModel(/model/prov/m1) = %v, want prov/m1", m)
		}
		if m := g.LookupModel("/model/dynprov/lazy"); m == nil || m.Name() != "dynprov/lazy" {
			t.Errorf("LookupModel(/model/dynprov/lazy) = %v, want dynprov/lazy", m)
		}
		for _, bad := range []string{"/embedder/prov/m1", "/tool/tricky", "/model/", "/model//prov/m1", "/"} {
			if m := g.LookupModel(bad); m != nil {
				t.Errorf("LookupModel(%q) = %v, want nil", bad, m)
			}
		}
	})

	t.Run("LookupBackgroundModel", func(t *testing.T) {
		if m := g.LookupBackgroundModel("/background-model/prov/bg1"); m == nil || m.Name() != "prov/bg1" {
			t.Errorf("LookupBackgroundModel(/background-model/prov/bg1) = %v, want prov/bg1", m)
		}
		if m := g.LookupBackgroundModel("/model/prov/bg1"); m != nil {
			t.Errorf("LookupBackgroundModel(/model/prov/bg1) = %v, want nil", m)
		}
	})

	t.Run("LookupEmbedder", func(t *testing.T) {
		if e := g.LookupEmbedder("/embedder/prov/e1"); e == nil || e.Name() != "prov/e1" {
			t.Errorf("LookupEmbedder(/embedder/prov/e1) = %v, want prov/e1", e)
		}
		if e := g.LookupEmbedder("/model/prov/e1"); e != nil {
			t.Errorf("LookupEmbedder(/model/prov/e1) = %v, want nil", e)
		}
	})

	t.Run("LookupTool", func(t *testing.T) {
		if tl := g.LookupTool("/tool.v2/prov/t1"); tl == nil || tl.Name() != "prov/t1" {
			t.Errorf("LookupTool(/tool.v2/prov/t1) = %v, want prov/t1", tl)
		}
		for _, bad := range []string{"/tool/prov/t1", "/tool/legacyOnly", "/tool.v2/legacyOnly", "/model/prov/t1"} {
			if tl := g.LookupTool(bad); tl != nil {
				t.Errorf("LookupTool(%q) = %v, want nil", bad, tl)
			}
		}
	})

	t.Run("LookupResource", func(t *testing.T) {
		if r := g.LookupResource("/resource/prov/r1"); r == nil || r.Name() != "prov/r1" {
			t.Errorf("LookupResource(/resource/prov/r1) = %v, want prov/r1", r)
		}
		if r := g.LookupResource("/tool/prov/r1"); r != nil {
			t.Errorf("LookupResource(/tool/prov/r1) = %v, want nil", r)
		}
	})

	t.Run("LookupPrompt and LookupDataPrompt", func(t *testing.T) {
		if p := g.LookupPrompt("/executable-prompt/sub/p1"); p == nil || p.Name() != "sub/p1" {
			t.Errorf("LookupPrompt(/executable-prompt/sub/p1) = %v, want sub/p1", p)
		}
		if p := g.LookupDataPrompt[any, string]("/executable-prompt/sub/p1"); p == nil || p.Name() != "sub/p1" {
			t.Errorf("LookupDataPrompt(/executable-prompt/sub/p1) = %v, want sub/p1", p)
		}
		if p := g.LookupPrompt("/executable-prompt/p1"); p == nil || p.Name() != "sub/p1" {
			t.Errorf("LookupPrompt(/executable-prompt/p1) = %v, want fallback sub/p1", p)
		}
		if p := g.LookupPrompt("/model/sub/p1"); p != nil {
			t.Errorf("LookupPrompt(/model/sub/p1) = %v, want nil", p)
		}
		if p := g.LookupPrompt("/model/p1"); p != nil {
			t.Errorf("LookupPrompt(/model/p1) = %v, want nil (must not hit fallback)", p)
		}
	})

	t.Run("LookupMiddleware", func(t *testing.T) {
		if d := g.LookupMiddleware("/middleware/test/mw"); d == nil || d.Name != "test/mw" {
			t.Errorf("LookupMiddleware(/middleware/test/mw) = %v, want test/mw", d)
		}
		if d := g.LookupMiddleware("/format/test/mw"); d != nil {
			t.Errorf("LookupMiddleware(/format/test/mw) = %v, want nil", d)
		}
	})

	t.Run("LookupFormatter", func(t *testing.T) {
		if f := g.LookupFormatter("/format/json"); f == nil || f.Name() != "json" {
			t.Errorf("LookupFormatter(/format/json) = %v, want json", f)
		}
		if f := g.LookupFormatter("/middleware/json"); f != nil {
			t.Errorf("LookupFormatter(/middleware/json) = %v, want nil", f)
		}
	})

	t.Run("resolveRefs rejects prefixed inline name", func(t *testing.T) {
		g.reg.registerValue(base.MiddlewareRegistryPrefix+inlineMiddlewareName, &MiddlewareDesc{
			Name: inlineMiddlewareName,
			buildFromJSON: func(context.Context, []byte) (*Hooks, error) {
				return &Hooks{}, nil
			},
		})
		_, err := resolveRefs(context.Background(), g, []*MiddlewareRef{{Name: "/middleware/" + inlineMiddlewareName}})
		if !errors.Is(err, status.ErrFailedPrecondition) {
			t.Errorf("resolveRefs(/middleware/inline) err = %v, want ErrFailedPrecondition", err)
		}
	})

	t.Run("prefixed tool keys deduplicate and conflict with middleware tools", func(t *testing.T) {
		myTool := g.DefineTool("myTool", "test", func(ctx context.Context, in string) (string, error) {
			return in, nil
		})
		names, newTools, err := resolveUniqueTools(context.Background(), g, []ToolArg{ToolName("/tool.v2/myTool"), myTool})
		if err != nil {
			t.Fatalf("resolveUniqueTools() error = %v", err)
		}
		if len(names) != 1 || names[0] != "myTool" || len(newTools) != 0 {
			t.Errorf("resolveUniqueTools() = (%v, %v), want ([myTool], [])", names, newTools)
		}

		var gotToolCount int
		m := g.DefineModel("prov/toolCheck", &ModelOptions{Supports: &ModelSupports{Tools: true}}, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
			gotToolCount = len(req.Tools)
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		})
		_, err = generateWithRequest(context.Background(), g, &GenerateActionRequest{
			Model:    m.Name(),
			Messages: []*Message{NewUserTextMessage("hi")},
			Tools:    []string{"/tool.v2/myTool", "myTool"},
		}, m, nil, nil, false)
		if err != nil {
			t.Fatalf("generateWithRequest() dedup error = %v", err)
		}
		if gotToolCount != 1 {
			t.Errorf("model received %d tool definitions, want 1", gotToolCount)
		}

		mwTool := NewTool("myTool", "mw tool", func(ctx context.Context, in string) (string, error) {
			return in, nil
		})
		_, err = generateWithRequest(context.Background(), g, &GenerateActionRequest{
			Model:    m.Name(),
			Messages: []*Message{NewUserTextMessage("hi")},
			Tools:    []string{"/tool.v2/myTool"},
			Use:      []*MiddlewareRef{{Name: inlineMiddlewareName, Config: Hooks{Tools: []AnyTool{mwTool}}}},
		}, m, nil, nil, false)
		if !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("generateWithRequest() prefixed tool vs middleware tool err = %v, want ErrInvalidArgument", err)
		}
	})
}
