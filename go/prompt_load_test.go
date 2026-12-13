// Copyright 2024 Google LLC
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

package genkit

import (
	"context"
	"github.com/google/go-cmp/cmp"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
)

func TestLoadPromptSnakeCase(t *testing.T) {
	tempDir := t.TempDir()
	mockPromptFile := filepath.Join(tempDir, "snake.prompt")
	mockPromptContent := `---
model: googleai/gemini-2.5-flash
input:
  schema:
    items(array):
      teamColor: string
      team_name: string
---
{{#each items as |it|}}
{{ it.teamColor }},{{ it.team_name }}
{{/each}}
`
	err := os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0o644)
	if err != nil {
		t.Fatalf("Failed to create mock prompt file: %v", err)
	}

	reg := &Genkit{reg: newRegistry()}
	if err := reg.LoadPrompt("snake.prompt", WithPromptFS(os.DirFS(tempDir)), WithPromptNamespace("snake-namespace")); err != nil {
		t.Fatal(err)
	}

	prompt := reg.LookupPrompt("snake-namespace/snake")
	if prompt == nil {
		t.Fatalf("prompt was not registered")
	}

	type SnakeInput struct {
		TeamColor string `json:"teamColor"` // intentionally leaving camel case to test snake + camel support
		TeamName  string `json:"team_name"`
	}

	input := map[string]any{"items": []SnakeInput{
		{TeamColor: "RED", TeamName: "Firebase"},
		{TeamColor: "BLUE", TeamName: "Gophers"},
		{TeamColor: "GREEN", TeamName: "Google"},
	}}

	actionOpts, err := prompt.Render(context.Background(), input)
	if err != nil {
		t.Fatalf("error rendering prompt: %v", err)
	}
	if actionOpts.Messages == nil {
		t.Fatal("expecting messages to be rendered")
	}
	renderedPrompt := actionOpts.Messages[0].Text()
	for line := range strings.SplitSeq(renderedPrompt, "\n") {
		trimmedLine := strings.TrimSpace(line)
		if strings.HasPrefix(trimmedLine, "RED") {
			if !strings.Contains(trimmedLine, "Firebase") {
				t.Fatalf("wrong template render, want: RED,Firebase, got: %s", trimmedLine)
			}
		} else if strings.HasPrefix(trimmedLine, "BLUE") {
			if !strings.Contains(trimmedLine, "Gophers") {
				t.Fatalf("wrong template render, want: BLUE,Gophers, got: %s", trimmedLine)
			}
		} else if strings.HasPrefix(trimmedLine, "GREEN") {
			if !strings.Contains(trimmedLine, "Google") {
				t.Fatalf("wrong template render, want: GREEN,Google, got: %s", trimmedLine)
			}
		}
	}
}

func TestLoadPrompt_FileNotFound(t *testing.T) {
	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}

	// Call LoadPrompt with a non-existent file in a valid temp directory
	tempDir := t.TempDir()
	if err := reg.LoadPrompt("missing.prompt", WithPromptFS(os.DirFS(tempDir)), WithPromptNamespace("test-namespace")); err == nil {
		t.Fatal("expected error for missing file")
	}

	// Verify that the prompt was not registered
	prompt := reg.LookupPrompt("missing")
	if prompt != nil {
		t.Fatalf("Prompt should not have been registered for a missing file")
	}
}

func TestLoadPrompt_InvalidPromptFile(t *testing.T) {
	// Create a temporary directory for testing
	tempDir := t.TempDir()

	// Create an invalid .prompt file
	invalidPromptFile := filepath.Join(tempDir, "invalid.prompt")
	invalidPromptContent := `invalid json content`
	err := os.WriteFile(invalidPromptFile, []byte(invalidPromptContent), 0o644)
	if err != nil {
		t.Fatalf("Failed to create invalid prompt file: %v", err)
	}

	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}

	// Call LoadPrompt
	_ = reg.LoadPrompt("invalid.prompt", WithPromptFS(os.DirFS(tempDir)), WithPromptNamespace("test-namespace"))

	// Verify that the prompt was not registered
	prompt := reg.LookupPrompt("invalid")
	if prompt != nil {
		t.Fatalf("Prompt should not have been registered for an invalid file")
	}
}

func TestLoadPrompt_WithVariant(t *testing.T) {
	// Create a temporary directory for testing
	tempDir := t.TempDir()

	// Create a mock .prompt file with a variant
	mockPromptFile := filepath.Join(tempDir, "example.variant.prompt")
	mockPromptContent := `---
model: test-model
description: A test prompt
---

Hello, {{name}}!
`
	err := os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0o644)
	if err != nil {
		t.Fatalf("Failed to create mock prompt file: %v", err)
	}

	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}

	// Call LoadPrompt
	if err := reg.LoadPrompt("example.variant.prompt", WithPromptFS(os.DirFS(tempDir)), WithPromptNamespace("test-namespace")); err != nil {
		t.Fatal(err)
	}

	// Verify that the prompt was registered correctly
	prompt := reg.LookupPrompt("test-namespace/example.variant")
	if prompt == nil {
		t.Fatalf("Prompt was not registered")
	}

	// Verify that the metadata name does NOT include the variant
	promptMetadata, ok := prompt.Desc().Metadata["prompt"].(map[string]any)
	if !ok {
		t.Fatalf("Expected Metadata['prompt'] to be a map")
	}
	if promptMetadata["name"] != "test-namespace/example" {
		t.Errorf("Expected metadata name 'test-namespace/example', got '%s'", promptMetadata["name"])
	}
	if promptMetadata["variant"] != "variant" {
		t.Errorf("Expected variant 'variant', got '%s'", promptMetadata["variant"])
	}
}

func TestLoadPromptFolder(t *testing.T) {
	// Create a temporary directory for testing
	tempDir := t.TempDir()

	// Create mock prompt and partial files
	mockPromptFile := filepath.Join(tempDir, "example.prompt")
	mockSubDir := filepath.Join(tempDir, "subdir")
	err := os.Mkdir(mockSubDir, 0o755)
	if err != nil {
		t.Fatalf("Failed to create subdirectory: %v", err)
	}

	mockPromptContent := `---
model: test-model
description: A test prompt
input:
  schema:
    type: object
    properties:
      name:
        type: string
output:
  format: text
  schema:
    type: string
---

Hello, {{name}}!
`

	err = os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0o644)
	if err != nil {
		t.Fatalf("Failed to create mock prompt file: %v", err)
	}

	// Create a mock prompt file in the subdirectory
	mockSubPromptFile := filepath.Join(mockSubDir, "sub_example.prompt")
	err = os.WriteFile(mockSubPromptFile, []byte(mockPromptContent), 0o644)
	if err != nil {
		t.Fatalf("Failed to create mock prompt file in subdirectory: %v", err)
	}

	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}

	// Call LoadPromptDir
	if err := reg.LoadPromptDir(".", WithPromptFS(os.DirFS(tempDir)), WithPromptNamespace("test-namespace")); err != nil {
		t.Fatal(err)
	}

	// Verify that the prompt was registered correctly
	prompt := reg.LookupPrompt("test-namespace/example")
	if prompt == nil {
		t.Fatalf("Prompt was not registered")
	}

	// Verify the prompt in the subdirectory was registered correctly
	subPrompt := reg.LookupPrompt("test-namespace/subdir/sub_example")
	if subPrompt == nil {
		t.Fatalf("Prompt in subdirectory was not registered")
	}
}

func TestLoadPromptFolder_EmptyDirectory(t *testing.T) {
	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}

	// Create an empty temp directory
	tempDir := t.TempDir()

	// Call LoadPromptDir with an empty directory
	if err := reg.LoadPromptDir(".", WithPromptFS(os.DirFS(tempDir)), WithPromptNamespace("test-namespace")); err != nil {
		t.Fatal(err)
	}

	// Verify that no prompts were registered
	if prompt := reg.LookupPrompt("example"); prompt != nil {
		t.Fatalf("Prompt should not have been registered for an empty directory")
	}
}

func TestLoadPromptFS(t *testing.T) {
	mockPromptContent := `---
model: test/chat
description: A test prompt
input:
  schema:
    type: object
    properties:
      name:
        type: string
output:
  format: text
  schema:
    type: string
---

Hello, {{name}}!
`
	mockPartialContent := `Welcome {{name}}!`

	fsys := fstest.MapFS{
		"prompts/example.prompt":    &fstest.MapFile{Data: []byte(mockPromptContent)},
		"prompts/sub/nested.prompt": &fstest.MapFile{Data: []byte(mockPromptContent)},
		"prompts/_greeting.prompt":  &fstest.MapFile{Data: []byte(mockPartialContent)},
	}

	reg := &Genkit{reg: newRegistry()}

	if err := reg.LoadPromptDir("prompts", WithPromptFS(fsys), WithPromptNamespace("test-namespace")); err != nil {
		t.Fatal(err)
	}

	prompt := reg.LookupPrompt("test-namespace/example")
	if prompt == nil {
		t.Fatalf("Prompt 'test-namespace/example' was not registered")
	}

	nestedPrompt := reg.LookupPrompt("test-namespace/sub/nested")
	if nestedPrompt == nil {
		t.Fatalf("Nested prompt 'test-namespace/sub/nested' was not registered")
	}
}

func TestLoadPromptDirFromFS_NestedPrompts(t *testing.T) {
	file := func(text string) *fstest.MapFile {
		return &fstest.MapFile{Data: []byte("---\nmodel: test/chat\n---\n" + text)}
	}
	fsys := fstest.MapFS{
		"prompts/main.prompt":                    file("root main"),
		"prompts/a/main.prompt":                  file("a main"),
		"prompts/a/chat.prompt":                  file("a chat"),
		"prompts/a/chat.casual.prompt":           file("a chat casual"),
		"prompts/b/chat.prompt":                  file("b chat"),
		"prompts/v1.0/greet.fun.prompt":          file("v1.0 greet fun"),
		"prompts/main/sales/sales-prompt.prompt": file("deep sales"),
	}

	reg := &Genkit{reg: newRegistry()}
	if err := reg.LoadPromptDir("prompts", WithPromptFS(fsys), WithPromptNamespace("ns")); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		lookup   string
		wantName string
	}{
		{"ns/main", "ns/main"},                                       // a root prompt keeps its name
		{"ns/a/main", "ns/a/main"},                                   // full names always resolve
		{"ns/b/chat", "ns/b/chat"},                                   // same file name, no collision
		{"ns/chat", "ns/a/chat"},                                     // file name falls back to the first nested prompt
		{"ns/chat.casual", "ns/a/chat.casual"},                       // fallback keeps the variant
		{"ns/v1.0/greet.fun", "ns/v1.0/greet.fun"},                   // a dot in a directory is not a variant
		{"ns/main/sales/sales-prompt", "ns/main/sales/sales-prompt"}, // multi-level subdirectories stay in the key
	}
	for _, tc := range tests {
		t.Run(tc.lookup, func(t *testing.T) {
			p := reg.LookupPrompt(tc.lookup)
			if p == nil {
				t.Fatalf("LookupPrompt(%q) = nil, want %q", tc.lookup, tc.wantName)
			}
			if got := p.Name(); got != tc.wantName {
				t.Errorf("LookupPrompt(%q).Name() = %q, want %q", tc.lookup, got, tc.wantName)
			}
		})
	}

	// The stored metadata must split the variant the same way as the name.
	meta := reg.LookupPrompt("ns/v1.0/greet.fun").Desc().Metadata["prompt"].(map[string]any)
	if meta["name"] != "ns/v1.0/greet" || meta["variant"] != "fun" {
		t.Errorf("metadata name, variant = %q, %q, want %q, %q", meta["name"], meta["variant"], "ns/v1.0/greet", "fun")
	}
}

func TestLoadPromptDirFromFS_NestedPartials(t *testing.T) {
	fsys := fstest.MapFS{
		"prompts/main.prompt":         &fstest.MapFile{Data: []byte("---\nmodel: test/chat\n---\n{{> a/system}}|{{> b/system}}|{{> system}}|{{> greeting}}|{{> a/greeting}}|{{> tone}}")},
		"prompts/_greeting.prompt":    &fstest.MapFile{Data: []byte("root greeting")},
		"prompts/a/_greeting.prompt":  &fstest.MapFile{Data: []byte("a greeting")},
		"prompts/a/_system.prompt":    &fstest.MapFile{Data: []byte("a system")},
		"prompts/b/_system.prompt":    &fstest.MapFile{Data: []byte("b system")},
		"prompts/b/deep/_tone.prompt": &fstest.MapFile{Data: []byte("deep tone")},
	}

	reg := &Genkit{reg: newRegistry()}
	if err := reg.LoadPromptDir("prompts", WithPromptFS(fsys)); err != nil {
		t.Fatal(err)
	}

	p := reg.LookupPrompt("main")
	if p == nil {
		t.Fatal("prompt \"main\" was not registered")
	}
	opts, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render() error = %v", err)
	}

	// Full names always resolve; short names go to the root partial first, then to
	// the first nested partial in walk order.
	want := "a system|b system|a system|root greeting|a greeting|deep tone"
	if got := opts.Messages[0].Text(); got != want {
		t.Errorf("rendered text = %q, want %q", got, want)
	}
}

func TestLoadPromptFS_WithVariant(t *testing.T) {
	mockPromptContent := `---
model: test/chat
description: A test prompt with variant
---

Hello from variant!
`

	fsys := fstest.MapFS{
		"prompts/greeting.experimental.prompt": &fstest.MapFile{Data: []byte(mockPromptContent)},
	}

	reg := &Genkit{reg: newRegistry()}

	if err := reg.LoadPromptDir("prompts", WithPromptFS(fsys)); err != nil {
		t.Fatal(err)
	}

	prompt := reg.LookupPrompt("greeting.experimental")
	if prompt == nil {
		t.Fatalf("Prompt with variant 'greeting.experimental' was not registered")
	}
}

func TestLoadPromptFailOnToolError(t *testing.T) {
	fsys := fstest.MapFS{
		"strict.prompt": &fstest.MapFile{Data: []byte("---\nmodel: test/chat\nfailOnToolError: true\n---\nHello\n")},
	}
	reg := &Genkit{reg: newRegistry()}
	if err := reg.LoadPrompt("strict.prompt", WithPromptFS(fsys)); err != nil {
		t.Fatalf("LoadPrompt: %v", err)
	}
	p := reg.LookupPrompt("strict")
	if p == nil {
		t.Fatal("prompt \"strict\" was not registered")
	}
	opts, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render: %v", err)
	}
	if !opts.FailOnToolError {
		t.Error("opts.FailOnToolError = false, want true")
	}
}

func TestLoadPromptFS_NilFS(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	if err := reg.LoadPromptDir("prompts", WithPromptFS(nil), WithPromptNamespace("test-namespace")); err == nil {
		t.Error("Expected an error for nil filesystem")
	}
	if err := reg.LoadPrompt("prompts/a.prompt", WithPromptFS(nil)); err == nil {
		t.Error("Expected an error for nil filesystem on LoadPrompt")
	}
}

func TestLoadPromptFS_InvalidRoot(t *testing.T) {
	fsys := fstest.MapFS{
		"other/example.prompt": &fstest.MapFile{Data: []byte("test")},
	}

	reg := &Genkit{reg: newRegistry()}

	if err := reg.LoadPromptDir("nonexistent", WithPromptFS(fsys), WithPromptNamespace("test-namespace")); err == nil {
		t.Error("Expected an error for invalid root directory")
	}
}

func TestLoadPromptFromFS(t *testing.T) {
	mockPromptContent := `---
model: test/chat
description: A single prompt test
---

Test content
`

	fsys := fstest.MapFS{
		"prompts/single.prompt": &fstest.MapFile{Data: []byte(mockPromptContent)},
	}

	reg := &Genkit{reg: newRegistry()}

	if err := reg.LoadPrompt("prompts/single.prompt", WithPromptFS(fsys), WithPromptNamespace("ns")); err != nil {
		t.Fatal(err)
	}

	lookedUp := reg.LookupPrompt("ns/single")
	if lookedUp == nil {
		t.Fatalf("Prompt 'ns/single' was not registered")
	}
	// Tooling such as the Dev UI and the agents middleware reads the descriptor.
	if got, want := lookedUp.Desc().Description, "A single prompt test"; got != want {
		t.Errorf("Desc().Description = %q, want %q", got, want)
	}
}

func TestLoadPromptFromRaw(t *testing.T) {
	t.Run("basic prompt", func(t *testing.T) {
		reg := &Genkit{reg: newRegistry()}

		source := `---
model: test/chat
description: A raw prompt test
input:
  schema:
    name: string
---
Hello, {{name}}!
`
		if err := reg.LoadPromptFromSource(source, "rawPrompt", WithPromptNamespace("test-ns")); err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}

		prompt := reg.LookupPrompt("test-ns/rawPrompt")
		if prompt == nil {
			t.Fatal("Prompt 'test-ns/rawPrompt' was not registered")
		}

		actionOpts, err := prompt.Render(context.Background(), map[string]any{"name": "World"})
		if err != nil {
			t.Fatalf("Render failed: %v", err)
		}
		if len(actionOpts.Messages) == 0 {
			t.Fatal("Expected messages to be rendered")
		}
		renderedText := actionOpts.Messages[0].Text()
		if renderedText != "Hello, World!" {
			t.Errorf("Expected 'Hello, World!', got %q", renderedText)
		}
	})

	t.Run("prompt with variant", func(t *testing.T) {
		reg := &Genkit{reg: newRegistry()}

		source := `---
model: test/chat
description: A variant prompt
---
Formal greeting
`
		if err := reg.LoadPromptFromSource(source, "greeting.formal"); err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}

		lookedUp := reg.LookupPrompt("greeting.formal")
		if lookedUp == nil {
			t.Fatal("Prompt 'greeting.formal' was not registered")
		}

		promptMetadata, ok := lookedUp.Desc().Metadata["prompt"].(map[string]any)
		if !ok {
			t.Fatal("Expected Metadata['prompt'] to be a map")
		}
		if promptMetadata["name"] != "greeting" {
			t.Errorf("Expected metadata name 'greeting', got '%s'", promptMetadata["name"])
		}
		if promptMetadata["variant"] != "formal" {
			t.Errorf("Expected variant 'formal', got '%v'", promptMetadata["variant"])
		}
	})

	t.Run("prompt without namespace", func(t *testing.T) {
		reg := &Genkit{reg: newRegistry()}

		source := `---
model: test/chat
---
Simple prompt
`
		if err := reg.LoadPromptFromSource(source, "simple"); err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}

		lookedUp := reg.LookupPrompt("simple")
		if lookedUp == nil {
			t.Fatal("Prompt 'simple' was not registered")
		}
	})

	t.Run("prompt with inline output schema", func(t *testing.T) {
		reg := &Genkit{reg: newRegistry()}
		configureFormats(reg)

		source := `---
model: test/chat
output:
  format: json
  schema:
    type: object
    properties:
      title:
        type: string
      description:
        type: string
    required:
      - title
      - description
---
Generate something
`
		if err := reg.LoadPromptFromSource(source, "outputSchemaPrompt"); err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}
		prompt := reg.LookupPrompt("outputSchemaPrompt")
		if prompt == nil {
			t.Fatal("Prompt 'outputSchemaPrompt' was not registered")
		}

		actionOpts, err := prompt.Render(context.Background(), nil)
		if err != nil {
			t.Fatalf("Render failed: %v", err)
		}

		// Verify that the output config is set correctly
		if actionOpts.Output == nil {
			t.Fatal("Expected Output config to be set")
		}
		if actionOpts.Output.Format != OutputFormatJSON {
			t.Errorf("Expected output format 'json', got %q", actionOpts.Output.Format)
		}
		if actionOpts.Output.JSONSchema == nil {
			t.Fatal("Expected output JsonSchema to be set for inline schema")
		}

		// Verify the schema structure
		schema := actionOpts.Output.JSONSchema
		if schema["type"] != "object" {
			t.Errorf("Expected schema type 'object', got %v", schema["type"])
		}
		properties, ok := schema["properties"].(map[string]any)
		if !ok {
			t.Fatal("Expected schema properties to be a map")
		}
		if _, ok := properties["title"]; !ok {
			t.Error("Expected schema to have 'title' property")
		}
		if _, ok := properties["description"]; !ok {
			t.Error("Expected schema to have 'description' property")
		}
	})
}

// TestDefinePartialAndHelperJourney demonstrates a complete user journey for defining
// and using both partials and helpers.
func TestDefinePartialAndHelper(t *testing.T) {
	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}
	configureFormats(reg)

	model := definePromptModel(reg)

	reg.reg.registerPartial("header", "Welcome {{name}}!")
	reg.reg.registerHelper("uppercase", func(s string) string {
		return strings.ToUpper(s)
	})

	p := reg.DefinePrompt[any](
		"test",
		WithPrompt(`{{> header}} {{uppercase greeting}}`),
		WithModel(model))

	_, result, err := p.Execute(context.Background(), map[string]any{
		"name":     "User",
		"greeting": "hello",
	})
	if err != nil {
		t.Fatalf("Failed to execute prompt: %v", err)
	}

	testOutput := "Welcome User!HELLO"
	if result.Request.Messages[0].Content[0].Text != testOutput {
		t.Errorf("got %q want %q", result.Request.Messages[0].Content[0].Text, testOutput)
	}
}

func TestDeferredSchemaResolution(t *testing.T) {
	tempDir := t.TempDir()

	// prompt file that references a schema "Recipe"
	mockPromptFile := filepath.Join(tempDir, "deferred.prompt")
	mockPromptContent := `---
model: test-model
output:
  schema: Recipe
---
Generate a recipe for {{food}}.
`
	if err := os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0o644); err != nil {
		t.Fatalf("Failed to create mock prompt file: %v", err)
	}

	reg := &Genkit{reg: newRegistry()}
	configureFormats(reg)

	defineModel(reg, "test-model", &ModelOptions{
		Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		// Mock response that matches the expected schema structure
		return &ModelResponse{
			Message: NewModelTextMessage(`{"title": "Tacos", "ingredients": [{"name": "Tortilla", "quantity": "3"}]}`),
			Request: req,
		}, nil
	})

	// this should succeed and create a placeholder schema in the registry
	if err := reg.LoadPrompt(filepath.Join(tempDir, "deferred.prompt"), WithPromptNamespace("test")); err != nil {
		t.Fatal(err)
	}
	prompt := reg.LookupPrompt("test/deferred")

	// verify the prompt is loaded with a schema reference
	// the internal representation stores the schema with $ref for lazy resolution
	desc := prompt.Desc()
	outputSchema := desc.Metadata["prompt"].(map[string]any)["output"].(map[string]any)["schema"]
	if outputSchema == nil {
		t.Fatal("Output schema should not be nil")
	}
	schemaMap, ok := outputSchema.(map[string]any)
	if !ok {
		t.Fatalf("Expected output schema to be a map, got: %T", outputSchema)
	}
	ref, ok := schemaMap["$ref"].(string)
	if !ok {
		t.Fatalf("Expected output schema to have $ref, got: %v", schemaMap)
	}
	if ref != "genkit:Recipe" {
		t.Fatalf("Expected output schema $ref to be 'genkit:Recipe', got: %v", ref)
	}

	// define the "Recipe" schema (deferred resolution)
	reg.reg.registerSchema("Recipe", map[string]any{
		"type": "object",
		"properties": map[string]any{
			"title": map[string]any{"type": "string"},
			"ingredients": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"name":     map[string]any{"type": "string"},
						"quantity": map[string]any{"type": "string"},
					},
					"required": []string{"name", "quantity"},
				},
			},
		},
		"required": []string{"title", "ingredients"},
	})

	// we should now resolve "Recipe" correctly
	_, resp, err := prompt.Execute(context.Background(), map[string]any{"food": "tacos"})
	if err != nil {
		t.Fatalf("Failed to execute prompt with deferred schema: %v", err)
	}

	if resp.Request.Output.Schema == nil {
		t.Fatal("Expected request to have a resolved output schema")
	}

	schema := resp.Request.Output.Schema
	if ref, ok := schema["$ref"].(string); ok {
		// Schema is a reference, resolve it from $defs
		defs, ok := schema["$defs"].(map[string]any)
		if !ok {
			t.Fatalf("Schema has $ref %q but no $defs", ref)
		}
		// Assuming ref is like "#/$defs/Recipe"
		parts := strings.Split(ref, "/")
		defName := parts[len(parts)-1]
		if def, ok := defs[defName].(map[string]any); ok {
			schema = def
		} else {
			t.Fatalf("Could not resolve definition for %q", defName)
		}
	}

	props, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatalf("Resolved schema should have properties, got: %v", schema)
	}
	if _, ok := props["ingredients"]; !ok {
		t.Error("Resolved schema should have 'ingredients' property")
	}
}

func TestDeferredSchemaResolution_Missing(t *testing.T) {
	tempDir := t.TempDir()

	// prompt file that references a schema "MissingRecipe"
	mockPromptFile := filepath.Join(tempDir, "deferred_missing.prompt")
	mockPromptContent := `---
model: test-model
output:
  schema: MissingRecipe
---
Generate a recipe.
`
	if err := os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0o644); err != nil {
		t.Fatalf("Failed to create mock prompt file: %v", err)
	}

	reg := &Genkit{reg: newRegistry()}
	configureFormats(reg)

	defineModel(reg, "test-model", &ModelOptions{
		Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Message: NewModelTextMessage(`{}`),
			Request: req,
		}, nil
	})

	if err := reg.LoadPrompt(filepath.Join(tempDir, "deferred_missing.prompt"), WithPromptNamespace("test")); err != nil {
		t.Fatal(err)
	}
	prompt := reg.LookupPrompt("test/deferred_missing")

	_, _, err := prompt.Execute(context.Background(), nil)
	if err == nil {
		t.Fatal("Expected error when executing prompt with missing schema")
	}
	// "schema \"MissingRecipe\" not found"
	if !strings.Contains(err.Error(), "schema \"MissingRecipe\" not found") {
		t.Errorf("Expected error 'schema \"MissingRecipe\" not found', got: %v", err)
	}
}

// TestLoadPromptTemplateVariableSubstitution tests that template variables are
// properly substituted with actual input values at execution time.
// This is a regression test for https://github.com/genkit-ai/genkit/issues/3924
func TestLoadPromptTemplateVariableSubstitution(t *testing.T) {
	t.Run("single role", func(t *testing.T) {
		tempDir := t.TempDir()

		mockPromptFile := filepath.Join(tempDir, "greeting.prompt")
		mockPromptContent := `---
model: test/chat
description: A greeting prompt with variables
---
Hello {{name}}, welcome to {{place}}!
`

		if err := os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0644); err != nil {
			t.Fatalf("Failed to create mock prompt file: %v", err)
		}

		reg := &Genkit{reg: newRegistry()}
		if err := reg.LoadPrompt(filepath.Join(tempDir, "greeting.prompt"), WithPromptNamespace("template-var-test")); err != nil {
			t.Fatal(err)
		}
		prompt := reg.LookupPrompt("template-var-test/greeting")

		// Test with first set of input values
		actionOpts1, err := prompt.Render(context.Background(), map[string]any{
			"name":  "Alice",
			"place": "Wonderland",
		})
		if err != nil {
			t.Fatalf("Failed to render prompt with first input: %v", err)
		}

		if len(actionOpts1.Messages) != 1 {
			t.Fatalf("Expected 1 message, got %d", len(actionOpts1.Messages))
		}

		text1 := actionOpts1.Messages[0].Content[0].Text
		if !strings.Contains(text1, "Alice") {
			t.Errorf("Expected message to contain 'Alice', got: %s", text1)
		}
		if !strings.Contains(text1, "Wonderland") {
			t.Errorf("Expected message to contain 'Wonderland', got: %s", text1)
		}

		// Test with second set of input values (different from first)
		actionOpts2, err := prompt.Render(context.Background(), map[string]any{
			"name":  "Bob",
			"place": "Paradise",
		})
		if err != nil {
			t.Fatalf("Failed to render prompt with second input: %v", err)
		}

		if len(actionOpts2.Messages) != 1 {
			t.Fatalf("Expected 1 message, got %d", len(actionOpts2.Messages))
		}

		text2 := actionOpts2.Messages[0].Content[0].Text
		if !strings.Contains(text2, "Bob") {
			t.Errorf("Expected message to contain 'Bob', got: %s", text2)
		}
		if !strings.Contains(text2, "Paradise") {
			t.Errorf("Expected message to contain 'Paradise', got: %s", text2)
		}

		// Critical: Ensure the second render did NOT use the first input values
		if strings.Contains(text2, "Alice") {
			t.Errorf("BUG: Second render contains 'Alice' from first input! Got: %s", text2)
		}
		if strings.Contains(text2, "Wonderland") {
			t.Errorf("BUG: Second render contains 'Wonderland' from first input! Got: %s", text2)
		}
	})

	t.Run("multi role", func(t *testing.T) {
		tempDir := t.TempDir()

		mockPromptFile := filepath.Join(tempDir, "handlebars_role.prompt")
		mockPromptContent := `---
model: test/chat
description: A multi-role prompt using Handlebars role syntax
---
{{role "system"}}
You are a {{personality}} assistant.

{{role "user"}}
Hello {{name}}, please help me with {{task}}.
`

		if err := os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0644); err != nil {
			t.Fatalf("Failed to create mock prompt file: %v", err)
		}

		reg := &Genkit{reg: newRegistry()}
		if err := reg.LoadPrompt(filepath.Join(tempDir, "handlebars_role.prompt"), WithPromptNamespace("handlebars-role-test")); err != nil {
			t.Fatal(err)
		}
		prompt := reg.LookupPrompt("handlebars-role-test/handlebars_role")

		// Test with first set of input values
		actionOpts1, err := prompt.Render(context.Background(), map[string]any{
			"personality": "helpful",
			"name":        "Alice",
			"task":        "coding",
		})
		if err != nil {
			t.Fatalf("Failed to render prompt with first input: %v", err)
		}

		if len(actionOpts1.Messages) != 2 {
			t.Fatalf("Expected 2 messages, got %d", len(actionOpts1.Messages))
		}

		// Check system message
		systemMsg := actionOpts1.Messages[0]
		if systemMsg.Role != RoleSystem {
			t.Errorf("Expected first message role to be 'system', got '%s'", systemMsg.Role)
		}
		systemText := systemMsg.Content[0].Text
		if !strings.Contains(systemText, "helpful") {
			t.Errorf("Expected system message to contain 'helpful', got: %s", systemText)
		}

		// Check user message
		userMsg := actionOpts1.Messages[1]
		if userMsg.Role != RoleUser {
			t.Errorf("Expected second message role to be 'user', got '%s'", userMsg.Role)
		}
		userText := userMsg.Content[0].Text
		if !strings.Contains(userText, "Alice") {
			t.Errorf("Expected user message to contain 'Alice', got: %s", userText)
		}
		if !strings.Contains(userText, "coding") {
			t.Errorf("Expected user message to contain 'coding', got: %s", userText)
		}

		// Test with second set of input values (different from first)
		actionOpts2, err := prompt.Render(context.Background(), map[string]any{
			"personality": "professional",
			"name":        "Bob",
			"task":        "writing",
		})
		if err != nil {
			t.Fatalf("Failed to render prompt with second input: %v", err)
		}

		if len(actionOpts2.Messages) != 2 {
			t.Fatalf("Expected 2 messages, got %d", len(actionOpts2.Messages))
		}

		// Check system message with new values
		systemMsg2 := actionOpts2.Messages[0]
		systemText2 := systemMsg2.Content[0].Text
		if !strings.Contains(systemText2, "professional") {
			t.Errorf("Expected system message to contain 'professional', got: %s", systemText2)
		}
		if strings.Contains(systemText2, "helpful") {
			t.Errorf("BUG: Second render system message contains 'helpful' from first input! Got: %s", systemText2)
		}

		// Check user message with new values
		userMsg2 := actionOpts2.Messages[1]
		userText2 := userMsg2.Content[0].Text
		if !strings.Contains(userText2, "Bob") {
			t.Errorf("Expected user message to contain 'Bob', got: %s", userText2)
		}
		if !strings.Contains(userText2, "writing") {
			t.Errorf("Expected user message to contain 'writing', got: %s", userText2)
		}
		if strings.Contains(userText2, "Alice") {
			t.Errorf("BUG: Second render user message contains 'Alice' from first input! Got: %s", userText2)
		}
		if strings.Contains(userText2, "coding") {
			t.Errorf("BUG: Second render user message contains 'coding' from first input! Got: %s", userText2)
		}
	})
}

func TestParseDotpromptUse(t *testing.T) {
	tests := []struct {
		name    string
		raw     any
		want    []Middleware
		wantErr bool
	}{
		{name: "nil", raw: nil, want: nil},
		{name: "empty list", raw: []any{}, want: []Middleware{}},
		{
			name: "bare names",
			raw:  []any{"a", "b"},
			want: []Middleware{middlewareRefArg{name: "a"}, middlewareRefArg{name: "b"}},
		},
		{
			name: "mixed names and refs with config",
			raw: []any{
				"a",
				map[string]any{"name": "b", "config": map[string]any{"k": 1}},
			},
			want: []Middleware{
				middlewareRefArg{name: "a"},
				middlewareRefArg{name: "b", config: map[string]any{"k": 1}},
			},
		},
		{
			name: "ref without config",
			raw:  []any{map[string]any{"name": "x"}},
			want: []Middleware{middlewareRefArg{name: "x"}},
		},
		{name: "not a list", raw: "single", wantErr: true},
		{name: "empty string entry", raw: []any{""}, wantErr: true},
		{name: "map missing name", raw: []any{map[string]any{"config": "x"}}, wantErr: true},
		{name: "unsupported entry type", raw: []any{42}, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseDotpromptUse(tc.raw)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %v", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if diff := cmp.Diff(tc.want, got, cmp.AllowUnexported(middlewareRefArg{})); diff != "" {
				t.Errorf("mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLoadPrompt_WithUseMiddleware(t *testing.T) {
	const promptSource = `---
model: test/fakeModel
use:
  - test/counter
  - name: test/counter
    config:
      label: from-yaml
---
hello
`
	reg := newTestRegistry(t)
	defineFakeModel(t, reg, fakeModelConfig{})

	var modelCalls int32
	reg.RegisterMiddlewares(NewMiddlewareDesc(counterConfig{sharedModelCalls: &modelCalls}, WithDescription("counter")))

	if err := reg.LoadPromptFromSource(promptSource, "withuse"); err != nil {
		t.Fatalf("LoadPromptFromSource: %v", err)
	}
	p := reg.LookupPrompt("withuse")

	if _, _, err := p.Execute(context.Background(), nil); err != nil {
		t.Fatalf("Execute: %v", err)
	}

	// Both `use:` entries fire on the single model call: 2 hooks layered.
	if got := modelCalls; got != 2 {
		t.Errorf("model hook calls = %d, want 2 (one per use entry)", got)
	}
}

func TestLoadPrompt_WithUseMiddleware_NotRegistered(t *testing.T) {
	const promptSource = `---
model: test/fakeModel
use:
  - test/missing
---
hi
`
	reg := newTestRegistry(t)
	defineFakeModel(t, reg, fakeModelConfig{})

	if err := reg.LoadPromptFromSource(promptSource, "missingmw"); err != nil {
		t.Fatalf("LoadPromptFromSource: %v", err)
	}
	p := reg.LookupPrompt("missingmw")

	if _, _, err := p.Execute(context.Background(), nil); err == nil {
		t.Fatal("expected NOT_FOUND error for unregistered middleware referenced from `use:`")
	}
}

func TestLoadPrompt_WithUseMiddleware_InvalidShape(t *testing.T) {
	const promptSource = `---
model: test/fakeModel
use: "not-a-list"
---
hi
`
	reg := newTestRegistry(t)
	if err := reg.LoadPromptFromSource(promptSource, "badshape"); err == nil {
		t.Fatal("expected error for non-list `use:`")
	}
}

func TestLoadPrompt_WithUseMiddlewareMetadata(t *testing.T) {
	const promptSource = `---
model: test/fakeModel
use:
  - test/mw1
  - name: test/mw2
    config:
      foo: bar
---
hello
`
	reg := newTestRegistry(t)
	defineFakeModel(t, reg, fakeModelConfig{})

	if err := reg.LoadPromptFromSource(promptSource, "withusemetadata"); err != nil {
		t.Fatalf("LoadPromptFromSource: %v", err)
	}
	p := reg.LookupPrompt("withusemetadata")

	promptMetadata, ok := p.Desc().Metadata["prompt"].(map[string]any)
	if !ok {
		t.Fatalf("Expected Metadata['prompt'] to be a map")
	}

	use, ok := promptMetadata["use"].([]*MiddlewareRef)
	if !ok {
		t.Fatalf("Expected Metadata['prompt']['use'] to be []*MiddlewareRef, got %T", promptMetadata["use"])
	}

	if len(use) != 2 {
		t.Fatalf("Expected 2 middleware refs, got %d", len(use))
	}

	if use[0].Name != "test/mw1" {
		t.Errorf("Expected middleware[0] name 'test/mw1', got '%s'", use[0].Name)
	}

	if use[1].Name != "test/mw2" {
		t.Errorf("Expected middleware[1] name 'test/mw2', got '%s'", use[1].Name)
	}

	if diff := cmp.Diff(map[string]any{"foo": "bar"}, use[1].Config); diff != "" {
		t.Errorf("Middleware[1] config mismatch (-want +got):\n%s", diff)
	}
}
