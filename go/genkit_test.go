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
	"genkit.dev/genkit/v2/action"
	"slices"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/google/go-cmp/cmp"
)

func TestStreamFlow(t *testing.T) {
	g := MustInit(context.Background())

	f := DefineStreamingFlow(g, "count", count)
	iter := f.Stream(context.Background(), 2)
	want := 0
	iter(func(val FlowStreamValue[int, int], err error) bool {
		if err != nil {
			t.Fatal(err)
		}
		var got int
		if val.Done {
			got = val.Output
		} else {
			got = val.Chunk
		}
		if got != want {
			t.Errorf("got %d, want %d", got, want)
		}
		want++
		return true
	})
}

type csvTestFormatter struct{}

func (csvTestFormatter) Name() string { return "csv" }

func (csvTestFormatter) Handler(schema map[string]any) (FormatHandler, error) {
	return csvTestHandler{}, nil
}

// jsonNameFormatter collides with the built-in "json" format.
type jsonNameFormatter struct{ csvTestFormatter }

func (jsonNameFormatter) Name() string { return "json" }

type csvTestHandler struct{}

func (csvTestHandler) ParseMessage(m *Message) (any, error) { return m.Text(), nil }

func (csvTestHandler) ParseChunk(*ModelResponseChunk) (any, error) { return nil, nil }

func (csvTestHandler) Instructions() string { return "Respond with CSV." }

func (csvTestHandler) Config() ModelOutputConfig {
	return ModelOutputConfig{Format: "csv", ContentType: "text/csv"}
}

func TestDefineFormats(t *testing.T) {
	ctx := context.Background()
	g := MustInit(ctx)

	echo := DefineModel(g, "test/echo", &ModelOptions{
		Supports: &ModelSupports{Multiturn: true},
	}, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{Request: req, Message: NewModelTextMessage("a,b,c")}, nil
	})

	DefineFormats(g, csvTestFormatter{})

	if !IsDefinedFormat(g, "csv") {
		t.Fatal("IsDefinedFormat() = false, want true")
	}

	res, err := Generate(ctx, g,
		WithModel(echo),
		WithPrompt("list some letters"),
		WithOutputFormat("csv"),
	)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if res.Request.Output.Format != "csv" {
		t.Errorf("output format = %q, want %q", res.Request.Output.Format, "csv")
	}
	if res.Request.Output.ContentType != "text/csv" {
		t.Errorf("output content type = %q, want %q", res.Request.Output.ContentType, "text/csv")
	}

	t.Run("DefineFormats panics on a built-in name", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Error("DefineFormats() should panic when the name collides with a built-in")
			}
		}()
		DefineFormats(g, jsonNameFormatter{})
	})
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

func TestDefineSchemaWithType(t *testing.T) {
	g := MustInit(context.Background())

	type UserInfo struct {
		Name string `json:"name"`
		Age  int    `json:"age,omitempty"`
	}

	DefineSchemasFor(g, UserInfo{})

	schema := g.reg.lookupSchema("UserInfo")
	if schema == nil {
		t.Fatal("Schema UserInfo not found")
	}

	if schema["type"] != "object" {
		t.Errorf("Expected type object, got %v", schema["type"])
	}

	props, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatal("Properties not found or invalid type")
	}

	if _, ok := props["name"]; !ok {
		t.Error("Property 'name' not found")
	}
	if _, ok := props["age"]; !ok {
		t.Error("Property 'age' not found")
	}

	required, ok := schema["required"].([]any)
	if !ok {
		t.Fatal("Required fields not found or invalid type")
	}
	// jsonschema reflection makes fields required by default unless omitempty
	foundName := false
	for _, r := range required {
		if r == "name" {
			foundName = true
			break
		}
	}
	if !foundName {
		t.Error("Expected 'name' to be required")
	}
}

func TestDefineSchemaWithType_Error(t *testing.T) {
	g := MustInit(context.Background())

	// We expect a panic because DefineSchemaWithType panics on error
	defer func() {
		if r := recover(); r == nil {
			t.Errorf("The code did not panic")
		}
	}()

	type Invalid struct {
		Foo func() `json:"foo"`
	}

	DefineSchemasFor(g, Invalid{})
}

func TestDefineSchemasFor(t *testing.T) {
	t.Run("registers multiple schemas at once", func(t *testing.T) {
		g := MustInit(context.Background())

		type User struct {
			Name string `json:"name"`
		}
		type Order struct {
			ID string `json:"id"`
		}

		DefineSchemasFor(g, User{}, &Order{})

		for _, name := range []string{"User", "Order"} {
			if g.reg.lookupSchema(name) == nil {
				t.Errorf("Schema %s not found", name)
			}
		}
	})

	t.Run("panics on map value", func(t *testing.T) {
		g := MustInit(context.Background())

		defer func() {
			if recover() == nil {
				t.Error("expected panic for map value")
			}
		}()

		DefineSchemasFor(g, map[string]any{"type": "object"})
	})

	t.Run("panics on unnamed type", func(t *testing.T) {
		g := MustInit(context.Background())

		defer func() {
			if recover() == nil {
				t.Error("expected panic for unnamed type")
			}
		}()

		DefineSchemasFor(g, struct{ Name string }{})
	})

	t.Run("panics on nil value", func(t *testing.T) {
		g := MustInit(context.Background())

		defer func() {
			if recover() == nil {
				t.Error("expected panic for nil value")
			}
		}()

		DefineSchemasFor(g, nil)
	})
}

func TestDefineSchemaFor(t *testing.T) {
	g := MustInit(context.Background())

	type Legacy struct {
		Name string `json:"name"`
	}
	type LegacyPtr struct {
		Name string `json:"name"`
	}

	DefineSchemaFor[Legacy](g)
	DefineSchemaFor[*LegacyPtr](g)

	for _, name := range []string{"Legacy", "LegacyPtr"} {
		if g.reg.lookupSchema(name) == nil {
			t.Errorf("Schema %s not found", name)
		}
	}

	t.Run("guard panic names DefineSchemaFor", func(t *testing.T) {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatal("expected panic for map type")
			}
			if msg, ok := r.(string); !ok || !strings.HasPrefix(msg, "genkit.DefineSchemaFor:") {
				t.Errorf("panic = %v, want it to name genkit.DefineSchemaFor", r)
			}
		}()

		DefineSchemaFor[map[string]any](g)
	})
}

func TestWithPromptFS(t *testing.T) {
	tests := []struct {
		name       string
		fsys       fstest.MapFS
		promptDir  string
		promptName string
	}{
		{
			name: "with custom prompt directory",
			fsys: fstest.MapFS{
				"custom-prompts/test.prompt": &fstest.MapFile{
					Data: []byte(`---
model: googleai/gemini-2.5-flash
input:
  schema:
    text: string
---
{{text}}`),
				},
			},
			promptDir:  "custom-prompts",
			promptName: "test",
		},
		{
			name: "with default prompts directory",
			fsys: fstest.MapFS{
				"prompts/test.prompt": &fstest.MapFile{
					Data: []byte(`---
model: googleai/gemini-2.5-flash
input:
  schema:
    text: string
---
{{text}}`),
				},
			},
			promptDir:  "", // empty means use default
			promptName: "test",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := context.Background()
			var opts []InitOption
			opts = append(opts, WithPromptFS(tt.fsys))
			if tt.promptDir != "" {
				opts = append(opts, WithPromptDir(tt.promptDir))
			}

			g := MustInit(ctx, opts...)

			prompt := LookupPrompt(g, tt.promptName)
			if prompt == nil {
				t.Fatalf("Expected prompt %q to be loaded", tt.promptName)
			}
		})
	}
}

// pluginWithTool returns one of each primitive that a plugin is expected to be
// able to ship, matching the plugin-authoring example in the core package
// documentation.
type pluginWithTool struct{}

func (p *pluginWithTool) Name() string { return "toolplugin" }

func (p *pluginWithTool) Init(ctx context.Context) ([]action.Any, error) {
	model := NewModel("toolplugin/model", nil,
		func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		})
	tool := NewTool("toolplugin/tool", "a tool shipped by a plugin",
		func(ctx context.Context, in string) (string, error) {
			return in + "!", nil
		})
	return []action.Any{model, tool}, nil
}

// A plugin ships tools the same way it ships models: by returning them in its
// action slice. This is the shape the core package documentation prescribes,
// and it only compiles because *Tool satisfies action.Any.
func TestListTools(t *testing.T) {
	g := MustInit(context.Background())
	echo := func(ctx context.Context, in string) (string, error) { return in, nil }
	// Defined out of order, and with a flow sharing a tool's name, to check
	// that each tool is listed once and sorted.
	DefineTool(g, "zeta", "zeta tool", echo)
	DefineTool(g, "alpha", "alpha tool", echo)
	DefineFlow(g, "alpha", func(ctx context.Context, in string) (string, error) { return in, nil })

	var got []string
	for _, tool := range ListTools(g) {
		got = append(got, tool.Name())
	}
	if want := []string{"alpha", "zeta"}; !slices.Equal(got, want) {
		t.Errorf("ListTools() names = %v, want %v", got, want)
	}
}

func TestListPrompts(t *testing.T) {
	g := MustInit(context.Background(), WithPromptFS(fstest.MapFS{
		"prompts/loaded.prompt": {Data: []byte("hi")},
	}))
	DefinePrompt[any](g, "zeta", WithPrompt("z"))
	DefinePrompt[any](g, "alpha", WithPrompt("a"))
	DefineFlow(g, "beta", func(ctx context.Context, in string) (string, error) { return in, nil })

	var got []string
	for _, p := range ListPrompts(g) {
		got = append(got, p.Name())
	}
	if want := []string{"alpha", "loaded", "zeta"}; !slices.Equal(got, want) {
		t.Errorf("ListPrompts() names = %v, want %v", got, want)
	}
}

func TestPluginCanReturnTools(t *testing.T) {
	g := MustInit(context.Background(), WithPlugins(&pluginWithTool{}))

	if m := LookupModel(g, "toolplugin/model"); m == nil {
		t.Error("LookupModel() = nil, want the model the plugin returned")
	}

	tool := LookupTool(g, "toolplugin/tool")
	if tool == nil {
		t.Fatal("LookupTool() = nil, want the tool the plugin returned")
	}
	out, err := tool.RunRaw(context.Background(), "hi")
	if err != nil {
		t.Fatalf("RunRaw() error: %v", err)
	}
	if out.Output != "hi!" {
		t.Errorf("RunRaw() = %v, want %q", out.Output, "hi!")
	}
}

// authedFlow embeds a flow to override how it runs.
type authedFlow struct {
	*Flow[string, string, struct{}]
}

func (authedFlow) RunJSON(context.Context, json.RawMessage, func(context.Context, json.RawMessage) error) (action.RunResult, error) {
	return action.RunResult{}, errors.New("unauthorized")
}

func TestRegisterAction(t *testing.T) {
	t.Run("a prompt registers its action in another instance", func(t *testing.T) {
		g1 := MustInit(context.Background())
		p := DefinePrompt[any](g1, "greet", WithPrompt("hello"))
		g2 := MustInit(context.Background())
		RegisterAction(g2, p)
		if LookupPrompt(g2, "greet") == nil {
			t.Error("LookupPrompt() = nil, want the registered prompt")
		}
	})

	t.Run("a type that embeds a primitive panics", func(t *testing.T) {
		g := MustInit(context.Background())
		w := authedFlow{NewFlow("authed", func(_ context.Context, s string) (string, error) { return s, nil })}
		defer func() {
			msg, _ := recover().(string)
			if !strings.Contains(msg, "embeds a Genkit primitive") {
				t.Errorf("recover() = %q, want a panic naming the embedded primitive", msg)
			}
			if a := LookupAction(g, "/flow/authed"); a != nil {
				t.Errorf("LookupAction() = %T, want nothing registered", a)
			}
		}()
		RegisterAction(g, w)
	})
}

type namedPlugin string

func (p namedPlugin) Name() string                             { return string(p) }
func (namedPlugin) Init(context.Context) ([]action.Any, error) { return nil, nil }

// Repeated WithPlugins options add up, so a helper can extend a base list.
func TestWithPluginsAccumulates(t *testing.T) {
	g, err := Init(context.Background(), WithPlugins(namedPlugin("a")), WithPlugins(namedPlugin("b")))
	if err != nil {
		t.Fatalf("Init() error = %v", err)
	}
	for _, name := range []string{"a", "b"} {
		if LookupPlugin(g, name) == nil {
			t.Errorf("LookupPlugin(%q) = nil, want the plugin", name)
		}
	}
}

type failingPlugin struct{}

func (failingPlugin) Name() string { return "failing" }

func (failingPlugin) Init(context.Context) ([]action.Any, error) {
	return nil, errors.New("no credentials")
}

type panickingPlugin struct{}

func (panickingPlugin) Name() string { return "panicky" }

func (panickingPlugin) Init(context.Context) ([]action.Any, error) { panic("plugin bug") }

func TestInitReturnsErrors(t *testing.T) {
	ctx := context.Background()
	for _, tt := range []struct {
		name string
		opts []InitOption
		want string
	}{
		{"nil default middleware", []InitOption{WithDefaultUse(nil)}, "nil middleware"},
		{"plugin error", []InitOption{WithPlugins(failingPlugin{})}, `plugin "failing": no credentials`},
		{"plugin panic", []InitOption{WithPlugins(panickingPlugin{})}, "plugin bug"},
		{"missing prompt dir", []InitOption{WithPromptDir(t.TempDir() + "/missing")}, "prompt directory"},
		{"bad prompt file", []InitOption{WithPromptFS(fstest.MapFS{
			"prompts/bad.prompt": {Data: []byte("---\nuse: [42]\n---\nhi")},
		})}, "bad.prompt"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			g, err := Init(ctx, tt.opts...)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Init() error = %v, want one containing %q", err, tt.want)
			}
			if g != nil {
				t.Error("Init() returned a Genkit alongside its error")
			}
		})
	}
}

// closingPlugin records when Genkit closes it.
type closingPlugin struct {
	name string
	log  *[]string
}

func (p *closingPlugin) Name() string { return p.name }

func (p *closingPlugin) Init(context.Context) ([]action.Any, error) { return nil, nil }

func (p *closingPlugin) Close() error {
	*p.log = append(*p.log, "close "+p.name)
	return nil
}

// deadlinePlugin records when Genkit shuts it down; it is also an io.Closer.
type deadlinePlugin struct{ closingPlugin }

func (p *deadlinePlugin) Shutdown(ctx context.Context) error {
	*p.log = append(*p.log, "shutdown "+p.name)
	return errors.New("stuck")
}

func TestShutdownStopsPlugins(t *testing.T) {
	var log []string
	g, err := Init(context.Background(), WithPlugins(
		&closingPlugin{name: "a", log: &log},
		Plugin(&pluginWithTool{}),
		&deadlinePlugin{closingPlugin{name: "b", log: &log}},
	))
	if err != nil {
		t.Fatalf("Init: %v", err)
	}
	err = g.Shutdown(context.Background())
	if err == nil || !strings.Contains(err.Error(), `plugin "b": stuck`) {
		t.Errorf("Shutdown() error = %v, want the error of plugin b", err)
	}
	if err := g.Close(); err != nil {
		t.Errorf("second Close() = %v, want nil", err)
	}
	// Reverse order, each once, Shutdown preferred over Close.
	if diff := cmp.Diff([]string{"shutdown b", "close a"}, log); diff != "" {
		t.Errorf("shutdown calls (-want +got):\n%s", diff)
	}

	log = nil
	_, err = Init(context.Background(), WithPlugins(&closingPlugin{name: "a", log: &log}, failingPlugin{}))
	if err == nil {
		t.Fatal("Init() succeeded, want the failing plugin's error")
	}
	if diff := cmp.Diff([]string{"close a"}, log); diff != "" {
		t.Errorf("shutdown calls after a failed Init (-want +got):\n%s", diff)
	}
}

func TestMustInitPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("MustInit() did not panic on a failed Init")
		}
	}()
	MustInit(context.Background(), WithPlugins(failingPlugin{}))
}

func TestGenkitResources(t *testing.T) {
	g := MustInit(context.Background())
	defer g.Close()

	DefineResource(g, "z-doc", "docs://z",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("z")}}, nil
		},
		WithDescription("Z doc"),
	)
	DefineResourceTemplate(g, "a-page", "docs://pages/{id}",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("page " + in.Variables["id"])}}, nil
		},
		WithDescription("A page"),
	)

	if r := LookupResource(g, "z-doc"); r == nil || r.URI() != "docs://z" || r.Description() != "Z doc" {
		t.Fatalf("LookupResource(z-doc) = %v, want docs://z with description", r)
	}
	if r := LookupResource(g, "missing"); r != nil {
		t.Errorf("LookupResource(missing) = %v, want nil", r)
	}
	if r := FindMatchingResource(g, "docs://pages/42"); r == nil || r.Name() != "a-page" {
		t.Fatalf("FindMatchingResource(pages/42) = %v, want a-page", r)
	}
	if r := FindMatchingResource(g, "docs://none"); r != nil {
		t.Errorf("FindMatchingResource(none) = %v, want nil", r)
	}

	list := ListResources(g)
	var names []string
	for _, r := range list {
		names = append(names, r.Name())
	}
	if diff := cmp.Diff([]string{"a-page", "z-doc"}, names); diff != "" {
		t.Errorf("ListResources() names mismatch (-want +got):\n%s", diff)
	}
}

func TestWithDefaultModelAndDefaultUse(t *testing.T) {
	ctx := context.Background()

	t.Run("WithDefaultModel ModelRef supplies model and config unless overridden", func(t *testing.T) {
		type cfg struct {
			Temp float64 `json:"temp"`
		}
		var captured []*ModelRequest
		g := MustInit(ctx,
			WithDefaultModelName("ignored/model"),
			WithDefaultModel(NewModelRef("test/defaultRef", &cfg{Temp: 0.3})),
			WithDefaultModel((*Model)(nil)), // nil does not erase default
		)
		DefineModel(g, "test/defaultRef", nil, func(ctx context.Context, req *ModelRequest, _ *cfg, _ ModelStreamCallback) (*ModelResponse, error) {
			captured = append(captured, req)
			return &ModelResponse{Message: NewModelTextMessage("default")}, nil
		})
		DefineModel(g, "test/other", nil, func(ctx context.Context, req *ModelRequest, _ *cfg, _ ModelStreamCallback) (*ModelResponse, error) {
			captured = append(captured, req)
			return &ModelResponse{Message: NewModelTextMessage("other")}, nil
		})

		// Uses default model and its ModelRef config.
		resp, err := Generate(ctx, g, WithPrompt("a"))
		if err != nil {
			t.Fatalf("Generate(default): %v", err)
		}
		if resp.Text() != "default" {
			t.Fatalf("Text() = %q, want default", resp.Text())
		}
		if got, ok := captured[0].Config.(*cfg); !ok || got == nil || got.Temp != 0.3 {
			t.Errorf("Config = %#v, want Temp 0.3", captured[0].Config)
		}

		// Explicit WithConfig overrides default ModelRef config.
		if _, err := Generate(ctx, g, WithPrompt("b"), WithConfig(&cfg{Temp: 0.9})); err != nil {
			t.Fatalf("Generate(override cfg): %v", err)
		}
		if got, ok := captured[1].Config.(*cfg); !ok || got == nil || got.Temp != 0.9 {
			t.Errorf("Config = %#v, want Temp 0.9", captured[1].Config)
		}

		// Explicit WithModelName does not inherit default ModelRef config.
		if _, err := Generate(ctx, g, WithModelName("test/other"), WithPrompt("c")); err != nil {
			t.Fatalf("Generate(other model): %v", err)
		}
		if got, ok := captured[2].Config.(*cfg); ok && got != nil {
			t.Errorf("Config = %#v, want nil when overriding model", captured[2].Config)
		}
	})

	t.Run("WithDefaultModel accepts unregistered Model handle", func(t *testing.T) {
		unreg := NewModel("unreg/model", nil, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage("from-unreg")}, nil
		})
		g := MustInit(ctx, WithDefaultModel(unreg))
		resp, err := Generate(ctx, g, WithPrompt("hi"))
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if resp.Text() != "from-unreg" {
			t.Errorf("Text() = %q, want from-unreg", resp.Text())
		}
	})

	t.Run("WithDefaultUse accumulates and wraps prompt and call middleware outermost", func(t *testing.T) {
		var order []string
		record := func(label string) Hooks {
			return Hooks{
				WrapModel: func(ctx context.Context, p *ModelParams, next ModelNext) (*ModelResponse, error) {
					order = append(order, label)
					return next(ctx, p)
				},
			}
		}

		g := MustInit(ctx,
			WithDefaultModelName("test/m"),
			WithDefaultUse(record("init1")),
			WithDefaultUse(record("init2")),
		)
		DefineModel(g, "test/m", nil, func(ctx context.Context, req *ModelRequest, _ any, _ ModelStreamCallback) (*ModelResponse, error) {
			order = append(order, "model")
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		})

		p := DefinePrompt[any](g, "p", WithPrompt("hi"), WithUse(record("prompt")))
		if _, _, err := p.Execute(ctx, nil, WithUse(record("call"))); err != nil {
			t.Fatalf("Execute: %v", err)
		}

		want := []string{"init1", "init2", "prompt", "call", "model"}
		if diff := cmp.Diff(want, order); diff != "" {
			t.Errorf("middleware order mismatch (-want +got):\n%s", diff)
		}
	})
}
