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
	"encoding/json"
	"errors"
	"fmt"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
	"github.com/google/dotprompt/go/dotprompt"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

type InputOutput struct {
	Text string `json:"text"`
}

func testTool(reg *Genkit, name string) AnyTool {
	return defineTool(reg, name, "use when need to execute a test",
		func(ctx context.Context, input struct {
			Test string
		},
		) (string, error) {
			return input.Test, nil
		},
	)
}

func TestInputFormat(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	type hello struct {
		Name string `json:"name"`
	}

	tests := []struct {
		name         string
		templateText string
		inputType    any
		input        map[string]any
		render       string
	}{
		{
			name:         "structInput",
			templateText: "hello {{name}}",
			inputType:    hello{},
			input:        map[string]any{"name": "world"},
			render:       "hello world",
		},
		{
			name:         "mapInput",
			templateText: "hello {{name}}",
			inputType:    map[string]any{"name": "world"},
			input:        map[string]any{"name": "world"},
			render:       "hello world",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var err error
			var p *TextPrompt[any]

			if test.inputType != nil {
				p = reg.DefinePrompt[any](test.name, WithPrompt(test.templateText), WithInputType(test.inputType))
			} else {
				p = reg.DefinePrompt[any](test.name, WithPrompt(test.templateText))
			}

			req, err := p.Render(context.Background(), test.input)
			if err != nil {
				t.Fatal(err)
			}

			if req.Messages[0].Content[0].Text != test.render {
				t.Errorf("got %q want %q", req.Messages[0].Content[0].Text, test.render)
			}
		})
	}
}

type HelloPromptInput struct {
	Name string
}

func definePromptModel(reg *Genkit) *Model {
	return defineModel(reg, "test/chat",
		&ModelOptions{Supports: &ModelSupports{
			Tools:      true,
			Multiturn:  true,
			ToolChoice: true,
			SystemRole: true,
		}},
		func(ctx context.Context, gr *ModelRequest, msc ModelStreamCallback) (*ModelResponse, error) {
			toolCalled := false
			for _, msg := range gr.Messages {
				if msg.Content[0].IsToolResponse() {
					toolCalled = true
				}
			}

			if !toolCalled && len(gr.Tools) == 1 {
				part := NewToolRequestPart(&ToolRequest{
					Name:  "testTool",
					Input: map[string]any{"Test": "Bar"},
				})

				return &ModelResponse{
					Request: gr,
					Message: &Message{
						Role:    RoleModel,
						Content: []*Part{part},
					},
				}, nil
			}

			if msc != nil {
				msc(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("3!")},
				})
				msc(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("2!")},
				})
				msc(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("1!")},
				})
			}

			textResponse := ""
			var contentTexts []string
			for _, m := range gr.Messages {
				if m.Role != RoleUser && m.Role != RoleModel {
					textResponse += fmt.Sprintf("%s: ", m.Role)
				}

				if m.Role == RoleTool {
					contentTexts = append(contentTexts, m.Content[0].ToolResponse.Output.(string))
				}

				for _, c := range m.Content {
					contentTexts = append(contentTexts, c.Text)
				}
			}

			textResponse += strings.Join(contentTexts, "; ")
			textResponse += "; config: " + base.PrettyJSONString(gr.Config)

			return &ModelResponse{
				Request: gr,
				Message: NewModelTextMessage(fmt.Sprintf("Echo: %s", textResponse)),
			}, nil
		})
}

func TestValidPrompt(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	configureFormats(reg)

	model := definePromptModel(reg)

	tests := []struct {
		name           string
		model          *Model
		systemText     string
		systemFn       func(context.Context, HelloPromptInput) (string, error)
		promptText     string
		promptFn       func(context.Context, HelloPromptInput) (string, error)
		messages       []*Message
		messagesFn     func(context.Context, HelloPromptInput) ([]*Message, error)
		tools          []ToolArg
		config         *testGenConfig
		inputType      any
		input          any
		executeOptions []PromptExecuteOption
		wantTextOutput string
		wantGenerated  *ModelRequest
		state          any
		only           bool
	}{
		{
			name:           "user and system prompt, basic",
			model:          model,
			config:         &testGenConfig{Temperature: 11},
			inputType:      HelloPromptInput{},
			systemText:     "say hello",
			promptText:     "my name is foo",
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: say hello; my name is foo; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name:      "user and system prompt, functions",
			model:     model,
			config:    &testGenConfig{Temperature: 11},
			inputType: HelloPromptInput{},
			systemFn: func(ctx context.Context, input HelloPromptInput) (string, error) {
				return "say hello to " + input.Name, nil
			},
			promptFn: func(ctx context.Context, input HelloPromptInput) (string, error) {
				return "my name is " + input.Name, nil
			},
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: say hello to foo; my name is foo; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello to foo")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name:       "messages prompt, basic",
			model:      model,
			config:     &testGenConfig{Temperature: 11},
			inputType:  HelloPromptInput{},
			systemText: "say hello",
			promptText: "my name is foo",
			messages: []*Message{
				{
					Role:    RoleUser,
					Content: []*Part{NewTextPart("you're history")},
				},
			},
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: say hello; you're history; my name is foo; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("you're history")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name:       "messages prompt, function",
			model:      model,
			config:     &testGenConfig{Temperature: 11},
			inputType:  HelloPromptInput{},
			systemText: "say hello",
			promptText: "my name is foo",
			messagesFn: func(ctx context.Context, input HelloPromptInput) ([]*Message, error) {
				return []*Message{
					{
						Role:    RoleModel,
						Content: []*Part{NewTextPart("your name is " + input.Name)},
					},
				}, nil
			},
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: say hello; your name is foo; my name is foo; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello")},
					},
					{
						Role:    RoleModel,
						Content: []*Part{NewTextPart("your name is foo")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name:       "messages prompt, input struct",
			model:      model,
			config:     &testGenConfig{Temperature: 11},
			inputType:  HelloPromptInput{},
			systemText: "say hello",
			promptText: "my name is foo",
			messagesFn: func(ctx context.Context, input HelloPromptInput) ([]*Message, error) {
				return []*Message{
					{
						Role:    RoleModel,
						Content: []*Part{NewTextPart(fmt.Sprintf("your name is %s", input.Name))},
					},
				}, nil
			},
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: say hello; your name is foo; my name is foo; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello")},
					},
					{
						Role:    RoleModel,
						Content: []*Part{NewTextPart("your name is foo")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name:           "prompt with tools",
			model:          model,
			config:         &testGenConfig{Temperature: 11},
			inputType:      HelloPromptInput{},
			systemText:     "say hello",
			promptText:     "my name is foo",
			tools:          []ToolArg{testTool(reg, "testTool")},
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: tool: say hello; my name is foo; ; Bar; ; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
					{
						Role:    RoleModel,
						Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "testTool", Input: map[string]any{"Test": "Bar"}})},
					},
					{
						Role:    RoleTool,
						Content: []*Part{NewToolResponsePart(&ToolResponse{Output: "Bar"})},
					},
				},
				Tools: []*ToolDefinition{
					{
						Name:        "testTool",
						Description: "use when need to execute a test",
						InputSchema: map[string]any{
							"additionalProperties": bool(false),
							"properties":           map[string]any{"Test": map[string]any{"type": string("string")}},
							"required":             []any{string("Test")},
							"type":                 string("object"),
						},
						OutputSchema: map[string]any{"type": string("string")},
						Metadata: map[string]any{
							"multipart":    false,
							"resumeSchema": map[string]any{"type": string("object")},
						},
					},
				},
			},
		},
		{
			// Message text is verbatim while the user prompt is still a
			// template, so within one request {{Name}} survives in the
			// message and expands in the prompt.
			name:       "execute with Messages option",
			model:      model,
			config:     &testGenConfig{Temperature: 11},
			inputType:  HelloPromptInput{},
			systemText: "say hello",
			promptText: "my name is {{Name}}",
			input:      HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{
				WithMessages(NewModelTextMessage("I remember you said your name is {{Name}}")),
			},
			wantTextOutput: "Echo: system: say hello; I remember you said your name is {{Name}}; my name is foo; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello")},
					},
					{
						Role:    RoleModel,
						Content: []*Part{NewTextPart("I remember you said your name is {{Name}}")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name:       "execute with tools appending to prompt-level tools",
			model:      model,
			config:     &testGenConfig{Temperature: 11},
			inputType:  HelloPromptInput{},
			systemText: "say hello",
			promptText: "my name is foo",
			tools:      []ToolArg{testTool(reg, "promptTool")},
			input:      HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{
				WithTools(testTool(reg, "executeAppendTool")),
			},
			wantTextOutput: "Echo: system: say hello; my name is foo; config: {\n  \"temperature\": 11\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 11,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				ToolChoice: "required",
				Messages: []*Message{
					{
						Role:    RoleSystem,
						Content: []*Part{NewTextPart("say hello")},
					},
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
				Tools: []*ToolDefinition{
					{
						Name:        "promptTool",
						Description: "use when need to execute a test",
						InputSchema: map[string]any{
							"additionalProperties": bool(false),
							"properties":           map[string]any{"Test": map[string]any{"type": string("string")}},
							"required":             []any{string("Test")},
							"type":                 string("object"),
						},
						OutputSchema: map[string]any{"type": string("string")},
						Metadata: map[string]any{
							"multipart":    false,
							"resumeSchema": map[string]any{"type": string("object")},
						},
					},
					{
						Name:        "executeAppendTool",
						Description: "use when need to execute a test",
						InputSchema: map[string]any{
							"additionalProperties": bool(false),
							"properties":           map[string]any{"Test": map[string]any{"type": string("string")}},
							"required":             []any{string("Test")},
							"type":                 string("object"),
						},
						OutputSchema: map[string]any{"type": string("string")},
						Metadata: map[string]any{
							"multipart":    false,
							"resumeSchema": map[string]any{"type": string("object")},
						},
					},
				},
			},
		},
	}

	cmpPart := func(a, b *Part) bool {
		if a.IsText() != b.IsText() {
			return false
		}
		if a.Text != b.Text {
			return false
		}
		if a.ContentType != b.ContentType {
			return false
		}
		return true
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var opts []PromptOption
			opts = append(opts, WithInputType(test.inputType))
			opts = append(opts, WithModel(test.model))
			opts = append(opts, WithConfig(test.config))
			opts = append(opts, WithToolChoice(ToolChoiceRequired))
			opts = append(opts, WithTools(test.tools...))
			opts = append(opts, WithMaxTurns(1))

			if test.systemText != "" {
				opts = append(opts, WithSystem(test.systemText))
			}
			if test.systemFn != nil {
				opts = append(opts, WithSystemFn(test.systemFn))
			}
			if test.messages != nil {
				opts = append(opts, WithMessages(test.messages...))
			}
			if test.messagesFn != nil {
				opts = append(opts, WithMessagesFn(test.messagesFn))
			}
			if test.promptText != "" {
				opts = append(opts, WithPrompt(test.promptText))
			}
			if test.promptFn != nil {
				opts = append(opts, WithPromptFn(test.promptFn))
			}

			p := reg.DefinePrompt[any](test.name, opts...)

			_, output, err := p.Execute(context.Background(), test.input, test.executeOptions...)
			if err != nil {
				t.Fatal(err)
			}

			if output.Text() != test.wantTextOutput {
				t.Errorf("got %q want %q", output.Text(), test.wantTextOutput)
			}

			if diff := cmp.Diff(test.wantGenerated, output.Request, cmp.Comparer(cmpPart), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("mismatch (-want, +got):\n%s", diff)
			}
		})
	}
}

func testGenerate(ctx context.Context, req *ModelRequest, cb func(context.Context, *ModelResponseChunk) error) (*ModelResponse, error) {
	input := req.Messages[0].Content[0].Text
	output := fmt.Sprintf("AI reply to %q", input)

	if req.Output.Format == "json" {
		output = `{"text": "AI reply to JSON"}`
	}

	if cb != nil {
		cb(ctx, &ModelResponseChunk{
			Content: []*Part{NewTextPart("stream!")},
		})
	}

	r := &ModelResponse{
		Message: &Message{
			Content: []*Part{
				NewTextPart(output),
			},
		},
		Request: req,
	}
	return r, nil
}

func TestOptionsPatternExecute(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	configureFormats(reg)

	testModel := defineModel(reg, "options/test", nil, testGenerate)

	t.Run("Streaming", func(t *testing.T) {
		p := reg.DefinePrompt[any]("TestExecute", WithInputType(InputOutput{}), WithPrompt("TestExecute"))

		streamText := ""
		_, resp, err := p.Execute(
			context.Background(),
			InputOutput{
				Text: "TestExecute",
			},
			WithStreaming(func(ctx context.Context, grc *ModelResponseChunk) error {
				streamText += grc.Text()
				return nil
			}),
			WithModel(testModel),
		)
		if err != nil {
			t.Fatal(err)
		}

		assertResponse(t, resp, `AI reply to "TestExecute"`)
		if diff := cmp.Diff(streamText, "stream!"); diff != "" {
			t.Errorf("Text() diff (+got -want):\n%s", diff)
		}
	})

	t.Run("WithModelName", func(t *testing.T) {
		p := reg.DefinePrompt[any]("TestModelname", WithInputType(InputOutput{}), WithPrompt("TestModelname"))

		_, resp, err := p.Execute(
			context.Background(),
			InputOutput{
				Text: "testing",
			},
			WithModelName("options/test"),
		)
		if err != nil {
			t.Fatal(err)
		}

		assertResponse(t, resp, `AI reply to "TestModelname"`)
	})

	t.Run("WithModel unregistered", func(t *testing.T) {
		p := reg.DefinePrompt[any]("TestUnregisteredModel", WithInputType(InputOutput{}), WithPrompt("TestUnregisteredModel"))

		_, resp, err := p.Execute(
			context.Background(),
			InputOutput{
				Text: "testing",
			},
			WithModel(NewModel("options/unregistered", nil, func(ctx context.Context, req *ModelRequest, _ any, cb ModelStreamCallback) (*ModelResponse, error) {
				return testGenerate(ctx, req, cb)
			})),
		)
		if err != nil {
			t.Fatal(err)
		}

		assertResponse(t, resp, `AI reply to "TestUnregisteredModel"`)
	})
}

func TestDefaultsOverride(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	// Set up default formats
	configureFormats(reg)

	testModel := defineModel(reg, "defineoptions/test", nil, testGenerate)
	model := definePromptModel(reg)

	tests := []struct {
		name           string
		define         []PromptOption
		execute        []PromptExecuteOption
		wantTextOutput string
		wantGenerated  *ModelRequest
	}{
		{
			name: "Config",
			define: []PromptOption{
				WithPrompt("my name is foo"),
				WithConfig(&testGenConfig{Temperature: 11}),
				WithModel(model),
			},
			execute: []PromptExecuteOption{
				WithConfig(&testGenConfig{Temperature: 12}),
			},
			wantTextOutput: "Echo: my name is foo; config: {\n  \"temperature\": 12\n}",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 12,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				Messages: []*Message{
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name: "Model",
			define: []PromptOption{
				WithPrompt("my name is foo"),
				WithModel(model),
			},
			execute: []PromptExecuteOption{
				WithConfig(&testGenConfig{Temperature: 12}),
				WithModel(testModel),
			},
			wantTextOutput: "AI reply to \"my name is foo\"",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 12,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				Messages: []*Message{
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
		{
			name: "ModelName",
			define: []PromptOption{
				WithPrompt("my name is foo"),
				WithModelName("test/chat"),
			},
			execute: []PromptExecuteOption{
				WithConfig(&testGenConfig{Temperature: 12}),
				WithModelName("defineoptions/test"),
			},
			wantTextOutput: "AI reply to \"my name is foo\"",
			wantGenerated: &ModelRequest{
				Config: &testGenConfig{
					Temperature: 12,
				},
				Output: &ModelOutputConfig{
					ContentType: "text/plain",
				},
				Messages: []*Message{
					{
						Role:    RoleUser,
						Content: []*Part{NewTextPart("my name is foo")},
					},
				},
			},
		},
	}

	cmpPart := func(a, b *Part) bool {
		if a.IsText() != b.IsText() {
			return false
		}
		if a.Text != b.Text {
			return false
		}
		if a.ContentType != b.ContentType {
			return false
		}
		return true
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			p := reg.DefinePrompt[any](test.name, test.define...)

			_, output, err := p.Execute(
				context.Background(),
				nil,
				test.execute...,
			)
			if err != nil {
				t.Fatal(err)
			}

			if diff := cmp.Diff(test.wantGenerated, output.Request, cmp.Comparer(cmpPart), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("mismatch (-want, +got):\n%s", diff)
			}

			if output.Text() != test.wantTextOutput {
				t.Errorf("got %q want %q", output.Text(), test.wantTextOutput)
			}
		})
	}
}

func assertResponse(t *testing.T, resp *ModelResponse, want string) {
	if resp.Message == nil {
		t.Fatal("response has candidate with no message")
	}
	if len(resp.Message.Content) != 1 {
		t.Errorf("got %d message parts, want 1", len(resp.Message.Content))
		if len(resp.Message.Content) < 1 {
			t.FailNow()
		}
	}
	got := resp.Message.Content[0].Text
	if got != want {
		t.Errorf("fake model replied with %q, want %q", got, want)
	}
}

func TestDefinePrompt_WithVariant(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	reg.DefinePrompt[any]("example.code", WithPrompt("Hello, {{name}}!"))

	prompt := reg.LookupPrompt("example.code")
	if prompt == nil {
		t.Fatalf("Prompt was not registered")
	}

	promptMetadata, ok := prompt.Desc().Metadata["prompt"].(map[string]any)
	if !ok {
		t.Fatalf("Expected Metadata['prompt'] to be a map")
	}
	if promptMetadata["name"] != "example" {
		t.Errorf("Expected metadata name 'example', got '%s'", promptMetadata["name"])
	}
	if promptMetadata["variant"] != "code" {
		t.Errorf("Expected variant 'code', got '%v'", promptMetadata["variant"])
	}
}

func TestDefinePrompt_WithoutVariant(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	reg.DefinePrompt[any]("simple", WithPrompt("Hello, world!"))

	prompt := reg.LookupPrompt("simple")
	if prompt == nil {
		t.Fatalf("Prompt was not registered")
	}

	promptMetadata, ok := prompt.Desc().Metadata["prompt"].(map[string]any)
	if !ok {
		t.Fatalf("Expected Metadata['prompt'] to be a map")
	}
	if promptMetadata["name"] != "simple" {
		t.Errorf("Expected metadata name 'simple', got '%s'", promptMetadata["name"])
	}
	if _, exists := promptMetadata["variant"]; exists {
		t.Errorf("Expected no variant for prompt without dot, got '%v'", promptMetadata["variant"])
	}
}

func TestDefinePrompt_WithMiddlewareMetadata(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	mw := middlewareRefArg{name: "test/mw", config: map[string]any{"foo": "bar"}}
	reg.DefinePrompt[any]("test-mw", WithUse(mw))

	prompt := reg.LookupPrompt("test-mw")
	if prompt == nil {
		t.Fatalf("Prompt was not registered")
	}

	promptMetadata, ok := prompt.Desc().Metadata["prompt"].(map[string]any)
	if !ok {
		t.Fatalf("Expected Metadata['prompt'] to be a map")
	}

	use, ok := promptMetadata["use"].([]*MiddlewareRef)
	if !ok {
		t.Fatalf("Expected Metadata['prompt']['use'] to be []*MiddlewareRef, got %T", promptMetadata["use"])
	}

	if len(use) != 1 {
		t.Fatalf("Expected 1 middleware ref, got %d", len(use))
	}

	if use[0].Name != "test/mw" {
		t.Errorf("Expected middleware name 'test/mw', got '%s'", use[0].Name)
	}

	if diff := cmp.Diff(map[string]any{"foo": "bar"}, use[0].Config); diff != "" {
		t.Errorf("Middleware config mismatch (-want +got):\n%s", diff)
	}
}

func TestDefinePrompt_WithMiddlewareFunc(t *testing.T) {
	reg := newTestRegistry(t)
	m := defineFakeModel(t, reg, fakeModelConfig{})

	var called bool
	mw := MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
		return &Hooks{
			WrapGenerate: func(ctx context.Context, p *GenerateParams, next GenerateNext) (*ModelResponse, error) {
				called = true
				return next(ctx, p)
			},
		}, nil
	})
	p := reg.DefinePrompt[any]("test-mwfunc", WithModel(m), WithPrompt("hello"), WithUse(mw))

	// The prompt action's output (the rendered request) is encoded for
	// validation, so a closure in it must encode too.
	if _, _, err := p.Execute(testCtx, nil); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if !called {
		t.Error("inline middleware hook not called")
	}

	// The reflection API lists actions by encoding their metadata.
	got, err := json.Marshal(p.Desc().Metadata["prompt"].(map[string]any)["use"])
	if err != nil {
		t.Fatalf("marshal prompt metadata use: %v", err)
	}
	if want := `[{"config":null,"name":"inline"}]`; string(got) != want {
		t.Errorf("prompt metadata use = %s, want %s", got, want)
	}
}

// Middleware passed to Execute adds to the prompt's own and runs inside it,
// so a guard defined on the prompt cannot be dropped by a caller.
func TestPromptExecute_WithUseAddsToPromptMiddleware(t *testing.T) {
	reg := newTestRegistry(t)
	m := defineFakeModel(t, reg, fakeModelConfig{})

	var order []string
	record := func(name string) Middleware {
		return MiddlewareFunc(func(ctx context.Context) (*Hooks, error) {
			return &Hooks{
				WrapGenerate: func(ctx context.Context, p *GenerateParams, next GenerateNext) (*ModelResponse, error) {
					order = append(order, name)
					return next(ctx, p)
				},
			}, nil
		})
	}
	p := reg.DefinePrompt[any]("test-mw-order", WithModel(m), WithPrompt("hello"), WithUse(record("prompt")))

	if _, _, err := p.Execute(testCtx, nil, WithUse(record("execute"))); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if want := []string{"prompt", "execute"}; !slices.Equal(order, want) {
		t.Errorf("middleware order = %v, want %v", order, want)
	}
}

func TestMultiMessagesPrompt(t *testing.T) {
	// Create a temporary directory for testing
	tempDir := t.TempDir()

	mockPromptFile := filepath.Join(tempDir, "example.prompt")
	mockPromptContent := `---
model: test/chat
description: A test prompt
---
{{ role "system" }}

You are a pirate!

{{ role "user" }}
Hello!
`
	err := os.WriteFile(mockPromptFile, []byte(mockPromptContent), 0o644)
	if err != nil {
		t.Fatalf("Failed to create mock prompt file: %v", err)
	}

	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}
	configureFormats(reg)
	definePromptModel(reg)

	if err := reg.LoadPrompt("example.prompt", WithPromptFS(os.DirFS(tempDir)), WithPromptNamespace("multi-namespace")); err != nil {
		t.Fatal(err)
	}
	prompt := reg.LookupPrompt("multi-namespace/example")

	_, result, err := prompt.Execute(context.Background(), nil)
	if err != nil {
		t.Fatalf("Failed to execute prompt: %v", err)
	}

	// Check that we have exactly 2 messages (system and user)
	if len(result.Request.Messages) != 2 {
		t.Fatalf("Expected 2 messages, got %d", len(result.Request.Messages))
	}

	// Check first message (system role)
	systemMsg := result.Request.Messages[0]
	if systemMsg.Role != RoleSystem {
		t.Errorf("Expected first message role to be 'system', got '%s'", systemMsg.Role)
	}
	if strings.TrimSpace(systemMsg.Text()) != "You are a pirate!" {
		t.Errorf("Expected system message text to be 'You are a pirate!', got '%s'", systemMsg.Text())
	}

	// Check second message (user role)
	userMsg := result.Request.Messages[1]
	if userMsg.Role != RoleUser {
		t.Errorf("Expected second message role to be 'user', got '%s'", userMsg.Role)
	}
	if strings.TrimSpace(userMsg.Text()) != "Hello!" {
		t.Errorf("Expected user message text to be 'Hello!', got '%s'", userMsg.Text())
	}
}

func TestWithOutputSchemaName_DefinePrompt(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}
	configureFormats(reg)

	defineModel(reg, "test-model", &ModelOptions{
		Supports: &ModelSupports{Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Message: NewModelTextMessage(`{"foo": "bar"}`),
			Request: req,
		}, nil
	})

	// Define schema
	reg.reg.registerSchema("FooSchema", map[string]any{
		"type": "object",
		"properties": map[string]any{
			"foo": map[string]any{"type": "string"},
		},
	})

	// Define prompt using WithOutputSchemaName
	prompt := reg.DefinePrompt[any]("testPrompt",
		WithModelName("test-model"),
		WithPrompt("test"),
		WithOutputSchemaName("FooSchema"),
	)

	_, resp, err := prompt.Execute(context.Background(), nil)
	if err != nil {
		t.Fatalf("Execute failed: %v", err)
	}

	if resp.Request.Output.Schema == nil {
		t.Fatal("Expected output schema to be set")
	}
}

func TestWithOutputSchemaName_DefinePrompt_Missing(t *testing.T) {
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

	// Define prompt using WithOutputSchemaName, but Schema is missing
	prompt := reg.DefinePrompt[any]("testPromptMissing",
		WithModelName("test-model"),
		WithPrompt("test"),
		WithOutputSchemaName("MissingSchema"),
	)

	_, _, err := prompt.Execute(context.Background(), nil)
	if err == nil {
		t.Fatal("Expected error when executing prompt with missing schema")
	}
	if !strings.Contains(err.Error(), "schema \"MissingSchema\" not found") {
		t.Errorf("Expected error 'schema \"MissingSchema\" not found', got: %v", err)
	}
}

// A struct that HTTP middleware adds to the action context reaches templates
// by its JSON field names, as the Dev UI's decoded JSON does.
func TestActionContextInTemplate(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	type user struct {
		UID     string `json:"uid"`
		Expires int64  `json:"exp"`
	}
	p := r.DefinePrompt[any]("actionContextPrompt",
		WithPrompt("Hello {{@auth.uid}} until {{@auth.exp}}, tenant {{@tenant}}"))

	ctx := action.WithContextValue(context.Background(), "auth", &user{UID: "ada", Expires: 1733265000})
	ctx = action.WithContextValue(ctx, "tenant", "acme")
	opts, err := p.Render(ctx, nil)
	if err != nil {
		t.Fatalf("Render() error = %v", err)
	}
	if got, want := opts.Messages[0].Text(), "Hello ada until 1733265000, tenant acme"; got != want {
		t.Errorf("rendered prompt = %q, want %q", got, want)
	}
}

// TestSessionStateInjection tests that state attached to the context via
// base.WithPromptState is automatically injected into prompt templates and
// accessible via {{@state.field}} syntax. Sessions attach their custom state
// this way (see aix.NewSessionContext), decoupled so go/ai needs no dependency
// on the session package.
func TestSessionStateInjection(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)

	t.Run("state accessible in prompt template", func(t *testing.T) {
		var capturedPrompt string

		testModel := defineModel(r, "test/sessionStateModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedPrompt = req.Messages[0].Text()
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("response"),
			}, nil
		})

		// Create a prompt that uses {{@state.name}} syntax
		p := r.DefinePrompt[any]("sessionStatePrompt",
			WithModel(testModel),
			WithPrompt("Hello {{@state.name}}, your theme is {{@state.preferences.theme}}"),
		)

		// Attach state to the context the way a session does.
		ctx := base.WithPromptState(context.Background(), func() any {
			return map[string]any{
				"name":        "Alice",
				"preferences": map[string]any{"theme": "dark"},
			}
		})

		// Execute prompt with state in context
		if _, _, err := p.Execute(ctx, nil); err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		// Verify the state was injected into the template
		expected := "Hello Alice, your theme is dark"
		if capturedPrompt != expected {
			t.Errorf("Expected prompt %q, got %q", expected, capturedPrompt)
		}
	})

	t.Run("prompt works without state in context", func(t *testing.T) {
		var capturedPrompt string

		testModel := defineModel(r, "test/noSessionModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedPrompt = req.Messages[0].Text()
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("response"),
			}, nil
		})

		// Create a prompt that uses regular input variables (not session state)
		p := r.DefinePrompt[any]("noSessionPrompt",
			WithModel(testModel),
			WithPrompt("Hello {{name}}"),
			WithInputType(struct {
				Name string `json:"name"`
			}{}),
		)

		// Execute without session in context
		ctx := context.Background()
		_, _, err := p.Execute(ctx, map[string]any{"name": "Bob"})
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		expected := "Hello Bob"
		if capturedPrompt != expected {
			t.Errorf("Expected prompt %q, got %q", expected, capturedPrompt)
		}
	})

	t.Run("state and input variables can be used together", func(t *testing.T) {
		var capturedPrompt string

		testModel := defineModel(r, "test/mixedModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedPrompt = req.Messages[0].Text()
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("response"),
			}, nil
		})

		// Create a prompt that uses both input and session state
		p := r.DefinePrompt[any]("mixedPrompt",
			WithModel(testModel),
			WithPrompt("User {{@state.name}} asks: {{question}}"),
			WithInputType(struct {
				Question string `json:"question"`
			}{}),
		)

		// Attach state to the context the way a session does.
		ctx := base.WithPromptState(context.Background(), func() any {
			return map[string]any{"name": "Charlie"}
		})

		// Execute with both state and input
		_, _, err := p.Execute(ctx, map[string]any{"question": "What is the weather?"})
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		expected := "User Charlie asks: What is the weather?"
		if capturedPrompt != expected {
			t.Errorf("Expected prompt %q, got %q", expected, capturedPrompt)
		}
	})
}

// TestDefineExecuteOptionInteractions tests the complex interactions between
// options set at DefinePrompt time vs Execute time.
func TestDefineExecuteOptionInteractions(t *testing.T) {
	t.Run("ToolChoice override", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/toolChoiceModel",
			handler: capturingModelHandler(&captured),
		})

		tool := defineFakeTool(t, r, "testTool", "a test tool")

		// Define with ToolChoiceAuto
		p := r.DefinePrompt[any]("toolChoicePrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(tool),
			WithToolChoice(ToolChoiceAuto),
			WithMaxTurns(1),
		)

		// Execute with ToolChoiceRequired - should override
		_, _, err := p.Execute(context.Background(),
			nil,
			WithToolChoice(ToolChoiceRequired))
		assertNoError(t, err)

		if captured.ToolChoice != ToolChoiceRequired {
			t.Errorf("ToolChoice = %q, want %q", captured.ToolChoice, ToolChoiceRequired)
		}
	})

	t.Run("ToolChoice no override when not specified at execute", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/toolChoiceNoOverride",
			handler: capturingModelHandler(&captured),
		})

		tool := defineFakeTool(t, r, "testTool2", "a test tool")

		// Define with ToolChoiceRequired
		p := r.DefinePrompt[any]("toolChoiceNoOverridePrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(tool),
			WithToolChoice(ToolChoiceRequired),
			WithMaxTurns(1),
		)

		// Execute without specifying ToolChoice - should use define-time value
		_, _, err := p.Execute(context.Background(), nil)
		assertNoError(t, err)

		if captured.ToolChoice != ToolChoiceRequired {
			t.Errorf("ToolChoice = %q, want %q", captured.ToolChoice, ToolChoiceRequired)
		}
	})

	t.Run("MaxTurns override", func(t *testing.T) {
		r := newTestRegistry(t)
		callCount := 0

		model := defineFakeModel(t, r, fakeModelConfig{
			name: "test/maxTurnsModel",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				callCount++
				// Always request tool call to test max turns
				if callCount < 10 {
					return &ModelResponse{
						Request: req,
						Message: &Message{
							Role: RoleModel,
							Content: []*Part{NewToolRequestPart(&ToolRequest{
								Name:  "maxTurnsTool",
								Input: map[string]any{"value": "test"},
							})},
						},
					}, nil
				}
				return &ModelResponse{
					Request: req,
					Message: NewModelTextMessage("done"),
				}, nil
			},
		})

		tool := defineFakeTool(t, r, "maxTurnsTool", "a tool for max turns test")

		// Define with MaxTurns 5
		p := r.DefinePrompt[any]("maxTurnsPrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(tool),
			WithMaxTurns(5),
		)

		// Execute with MaxTurns 2 - should override and stop after 2 turns
		_, _, err := p.Execute(context.Background(),
			nil,
			WithMaxTurns(2))

		// Should error due to max turns exceeded
		if err == nil {
			t.Error("expected max turns error, got nil")
		}
		// Call count should be limited by execute-time MaxTurns (2) + 1 for initial
		if callCount > 3 {
			t.Errorf("callCount = %d, expected <= 3 (limited by execute MaxTurns)", callCount)
		}
	})

	t.Run("ReturnToolRequests override", func(t *testing.T) {
		r := newTestRegistry(t)

		model := defineFakeModel(t, r, fakeModelConfig{
			name: "test/returnToolReqsModel",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{
					Request: req,
					Message: &Message{
						Role: RoleModel,
						Content: []*Part{NewToolRequestPart(&ToolRequest{
							Name:  "returnToolReqsTool",
							Input: map[string]any{"value": "test"},
						})},
					},
				}, nil
			},
		})

		tool := defineFakeTool(t, r, "returnToolReqsTool", "tool for return requests test")

		// Define with ReturnToolRequests false (default)
		p := r.DefinePrompt[any]("returnToolReqsPrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(tool),
			WithReturnToolRequests(false),
			WithMaxTurns(1),
		)

		// Execute with ReturnToolRequests true - should override and return tool requests
		_, resp, err := p.Execute(context.Background(),
			nil,
			WithReturnToolRequests(true))
		assertNoError(t, err)

		// Should have tool request in response
		hasToolRequest := false
		for _, part := range resp.Message.Content {
			if part.IsToolRequest() {
				hasToolRequest = true
				break
			}
		}
		if !hasToolRequest {
			t.Error("expected tool request in response when ReturnToolRequests=true")
		}
	})

	t.Run("FailOnToolError override", func(t *testing.T) {
		r := newTestRegistry(t)

		model := defineFakeModel(t, r, fakeModelConfig{
			name: "test/failOnToolErrorModel",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				if last := req.Messages[len(req.Messages)-1]; last.Role == RoleTool {
					return &ModelResponse{Request: req, Message: NewModelTextMessage("recovered")}, nil
				}
				return &ModelResponse{
					Request: req,
					Message: &Message{
						Role: RoleModel,
						Content: []*Part{NewToolRequestPart(&ToolRequest{
							Name:  "failTool",
							Input: map[string]any{},
						})},
					},
				}, nil
			},
		})
		ft := defineTool(r, "failTool", "always fails", func(ctx context.Context, _ map[string]any) (string, error) {
			return "", errors.New("boom")
		})

		p := r.DefinePrompt[any]("failOnToolErrorPrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(ft),
			WithFailOnToolError(true),
		)

		rendered, err := p.Render(context.Background(), nil)
		assertNoError(t, err)
		if !rendered.FailOnToolError {
			t.Fatal("rendered.FailOnToolError = false, want true")
		}

		if _, _, err := p.Execute(context.Background(), nil); !errors.Is(err, ErrToolFailed) {
			t.Fatalf("Execute() err = %v, want ErrToolFailed", err)
		}

		// Execute with WithFailOnToolError(false) overrides the prompt's default.
		out, _, err := p.Execute(context.Background(), nil, WithFailOnToolError(false))
		assertNoError(t, err)
		if out != "recovered" {
			t.Errorf("out = %q, want %q", out, "recovered")
		}
	})

	t.Run("Tools append and deduplicate", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/toolsAppendModel",
			handler: capturingModelHandler(&captured),
		})

		toolA := defineFakeTool(t, r, "toolA", "tool A")
		toolB := defineFakeTool(t, r, "toolB", "tool B")
		toolC := defineFakeTool(t, r, "toolC", "tool C")

		// Define with tools A and B
		p := r.DefinePrompt[any]("toolsAppendPrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(toolA, toolB),
			WithMaxTurns(1),
		)

		// Execute with tool B (duplicate) and tool C - should append and dedupe
		_, _, err := p.Execute(context.Background(),
			nil,
			WithTools(toolB, toolC))
		assertNoError(t, err)

		var got []string
		for _, td := range captured.Tools {
			got = append(got, td.Name)
		}
		if diff := cmp.Diff([]string{"toolA", "toolB", "toolC"}, got); diff != "" {
			t.Errorf("Tools mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("Tools inherit when not specified at execute", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/toolsInheritModel",
			handler: capturingModelHandler(&captured),
		})

		toolA := defineFakeTool(t, r, "toolInheritA", "tool A")
		toolB := defineFakeTool(t, r, "toolInheritB", "tool B")

		// Define with tools A and B
		p := r.DefinePrompt[any]("toolsInheritPrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(toolA, toolB),
			WithMaxTurns(1),
		)

		// Execute without specifying tools - should inherit define-time tools
		_, _, err := p.Execute(context.Background(), nil)
		assertNoError(t, err)

		if len(captured.Tools) != 2 {
			t.Errorf("len(Tools) = %d, want 2", len(captured.Tools))
		}
	})

	t.Run("Config replacement not merge", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/configReplaceModel",
			handler: capturingModelHandler(&captured),
		})

		// Define with Temperature and TopK
		p := r.DefinePrompt[any]("configReplacePrompt",
			WithModel(model),
			WithPrompt("test"),
			WithConfig(&testGenConfig{Temperature: 0.5, TopK: 10}),
		)

		// Execute with only Temperature - config is REPLACED, not merged
		_, _, err := p.Execute(context.Background(),
			nil,
			WithConfig(&testGenConfig{Temperature: 0.9}),
		)
		assertNoError(t, err)

		config, ok := captured.Config.(*testGenConfig)
		if !ok {
			t.Fatalf("Config type = %T, want *testGenConfig", captured.Config)
		}
		if config.Temperature != 0.9 {
			t.Errorf("Temperature = %v, want 0.9", config.Temperature)
		}
		// TopK should be zero (default) since config was replaced
		if config.TopK != 0 {
			t.Errorf("TopK = %v, want 0 (config replaced, not merged)", config.TopK)
		}
	})

	t.Run("Model override at execute time", func(t *testing.T) {
		r := newTestRegistry(t)

		defineModel := defineFakeModel(t, r, fakeModelConfig{
			name: "test/defineModel",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{
					Request: req,
					Message: NewModelTextMessage("from define model"),
				}, nil
			},
		})

		executeModel := defineFakeModel(t, r, fakeModelConfig{
			name: "test/executeModel",
			handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				return &ModelResponse{
					Request: req,
					Message: NewModelTextMessage("from execute model"),
				}, nil
			},
		})

		// Define with defineModel
		p := r.DefinePrompt[any]("modelOverridePrompt",
			WithModel(defineModel),
			WithPrompt("test"),
		)

		// Execute with executeModel - should use execute model
		_, resp, err := p.Execute(context.Background(),
			nil,
			WithModel(executeModel))
		assertNoError(t, err)

		if resp.Text() != "from execute model" {
			t.Errorf("response = %q, want %q", resp.Text(), "from execute model")
		}
	})

	t.Run("MessagesFn at execute time inserts between system and user", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/messagesFnModel",
			handler: capturingModelHandler(&captured),
		})

		// Define with system and user prompt
		p := r.DefinePrompt[any]("messagesFnPrompt",
			WithModel(model),
			WithSystem("system instruction"),
			WithPrompt("user question"),
		)

		// Execute with MessagesFn - messages should be inserted between system and user
		_, _, err := p.Execute(context.Background(),
			nil,
			WithMessages(NewModelTextMessage("conversation history")))
		assertNoError(t, err)

		// Expected order: system, MessagesFn content, user
		if len(captured.Messages) != 3 {
			t.Fatalf("len(Messages) = %d, want 3", len(captured.Messages))
		}
		if captured.Messages[0].Role != RoleSystem {
			t.Errorf("Messages[0].Role = %q, want %q", captured.Messages[0].Role, RoleSystem)
		}
		if captured.Messages[1].Role != RoleModel {
			t.Errorf("Messages[1].Role = %q, want %q", captured.Messages[1].Role, RoleModel)
		}
		if captured.Messages[2].Role != RoleUser {
			t.Errorf("Messages[2].Role = %q, want %q", captured.Messages[2].Role, RoleUser)
		}
	})

	t.Run("ModelRef config used when no explicit config", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		// Define model first
		defineFakeModel(t, r, fakeModelConfig{
			name:    "test/modelRefConfigModel",
			handler: capturingModelHandler(&captured),
		})

		// Create ModelRef with embedded config
		modelRef := NewModelRef("test/modelRefConfigModel", &testGenConfig{Temperature: 0.7})

		p := r.DefinePrompt[any]("modelRefConfigPrompt",
			WithModel(modelRef),
			WithPrompt("test"),
		)

		// Execute without config - should use ModelRef's config
		_, _, err := p.Execute(context.Background(), nil)
		assertNoError(t, err)

		config, ok := captured.Config.(*testGenConfig)
		if !ok {
			t.Fatalf("Config type = %T, want *testGenConfig", captured.Config)
		}
		if config.Temperature != 0.7 {
			t.Errorf("Temperature = %v, want 0.7", config.Temperature)
		}
	})

	t.Run("Explicit config overrides ModelRef config", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		defineFakeModel(t, r, fakeModelConfig{
			name:    "test/modelRefOverrideModel",
			handler: capturingModelHandler(&captured),
		})

		modelRef := NewModelRef("test/modelRefOverrideModel", &testGenConfig{Temperature: 0.7})

		p := r.DefinePrompt[any]("modelRefOverridePrompt",
			WithModel(modelRef),
			WithPrompt("test"),
		)

		// Execute with explicit config - should override ModelRef's config
		_, _, err := p.Execute(context.Background(),
			nil,
			WithConfig(&testGenConfig{Temperature: 0.3}),
		)
		assertNoError(t, err)

		config, ok := captured.Config.(*testGenConfig)
		if !ok {
			t.Fatalf("Config type = %T, want *testGenConfig", captured.Config)
		}
		if config.Temperature != 0.3 {
			t.Errorf("Temperature = %v, want 0.3", config.Temperature)
		}
	})
}

// TestPromptErrorPaths tests error handling in prompt operations.
func TestPromptErrorPaths(t *testing.T) {
	t.Run("DefinePrompt with empty name panics", func(t *testing.T) {
		r := newTestRegistry(t)
		assertPanic(t, func() {
			r.DefinePrompt[any]("")
		}, "name is required")
	})

	t.Run("Execute on nil prompt returns error", func(t *testing.T) {
		var p *TextPrompt[any]
		_, _, err := p.Execute(context.Background(), nil)
		assertError(t, err, "prompt is nil")
	})

	t.Run("Render on nil prompt returns error", func(t *testing.T) {
		var p *TextPrompt[any]
		_, err := p.Render(context.Background(), nil)
		assertError(t, err, "prompt is nil")
	})

	t.Run("ExecuteStream on nil prompt yields error", func(t *testing.T) {
		var p *TextPrompt[any]
		var gotErr error
		for _, err := range p.ExecuteStream(context.Background(), nil) {
			if err != nil {
				gotErr = err
				break
			}
		}
		assertError(t, gotErr, "prompt is nil")
	})

	t.Run("buildVariables with invalid type returns error", func(t *testing.T) {
		// buildVariables expects struct, pointer to struct, or map
		_, err := buildVariables(42) // int is not valid
		if err == nil {
			t.Error("expected error for invalid type, got nil")
		}
	})
}

// TestLookupPromptCoverage tests LookupPrompt edge cases.
func TestLookupPromptCoverage(t *testing.T) {
	t.Run("returns nil for non-existent prompt", func(t *testing.T) {
		r := newTestRegistry(t)
		p := r.LookupPrompt("nonexistent")
		if p != nil {
			t.Error("expected nil for non-existent prompt")
		}
	})

	t.Run("returns prompt for existing prompt", func(t *testing.T) {
		r := newTestRegistry(t)
		r.DefinePrompt[any]("existingPrompt", WithPrompt("hello"))
		p := r.LookupPrompt("existingPrompt")
		if p == nil {
			t.Error("expected prompt, got nil")
		}
		if p.Name() != "existingPrompt" {
			t.Errorf("Name() = %q, want %q", p.Name(), "existingPrompt")
		}
	})
}

// TestPromptKeyVariantKey tests the prompt key generation helpers.
func TestPromptKeyVariantKey(t *testing.T) {
	tests := []struct {
		name       string
		promptName string
		variant    string
		namespace  string
		want       string
	}{
		{
			name:       "simple name",
			promptName: "greeting",
			want:       "greeting",
		},
		{
			name:       "with variant",
			promptName: "greeting",
			variant:    "formal",
			want:       "greeting.formal",
		},
		{
			name:       "with namespace",
			promptName: "greeting",
			namespace:  "myapp",
			want:       "myapp/greeting",
		},
		{
			name:       "with namespace and variant",
			promptName: "greeting",
			variant:    "formal",
			namespace:  "myapp",
			want:       "myapp/greeting.formal",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := promptKey(tt.promptName, tt.variant, tt.namespace)
			if got != tt.want {
				t.Errorf("promptKey(%q, %q, %q) = %q, want %q",
					tt.promptName, tt.variant, tt.namespace, got, tt.want)
			}
		})
	}
}

// TestContentType tests the contentType helper function.
func TestContentType(t *testing.T) {
	tests := []struct {
		name        string
		ct          string
		uri         string
		wantCT      string
		wantData    string
		wantErr     bool
		errContains string
	}{
		{
			name:     "gs:// URL with content type",
			ct:       "image/png",
			uri:      "gs://bucket/image.png",
			wantCT:   "image/png",
			wantData: "gs://bucket/image.png",
		},
		{
			// The content type is optional at render time; the model/plugin
			// layer resolves gs:// URLs natively.
			name:     "gs:// URL without content type",
			ct:       "",
			uri:      "gs://bucket/image.png",
			wantCT:   "",
			wantData: "gs://bucket/image.png",
		},
		{
			name:     "http URL with content type",
			ct:       "image/jpeg",
			uri:      "https://example.com/image.jpg",
			wantCT:   "image/jpeg",
			wantData: "https://example.com/image.jpg",
		},
		{
			// The content type is optional at render time; the download
			// middleware fetches http(s) media and fills it in from the
			// response's Content-Type header.
			name:     "http URL without content type",
			ct:       "",
			uri:      "https://example.com/image.jpg",
			wantCT:   "",
			wantData: "https://example.com/image.jpg",
		},
		{
			name:     "data URI with base64",
			ct:       "",
			uri:      "data:image/png;base64,iVBORw0KGgo=",
			wantCT:   "image/png",
			wantData: "data:image/png;base64,iVBORw0KGgo=",
		},
		{
			name:     "data URI with explicit content type override",
			ct:       "image/jpeg",
			uri:      "data:image/png;base64,iVBORw0KGgo=",
			wantCT:   "image/jpeg",
			wantData: "data:image/png;base64,iVBORw0KGgo=",
		},
		{
			name:        "empty URI",
			ct:          "image/png",
			uri:         "",
			wantErr:     true,
			errContains: "found empty URI",
		},
		{
			name:        "malformed data URI",
			ct:          "",
			uri:         "data:image/png",
			wantErr:     true,
			errContains: "missing comma",
		},
		{
			name:        "unknown URI scheme",
			ct:          "",
			uri:         "file:///path/to/file",
			wantErr:     true,
			errContains: "uri content type not found",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotCT, gotData, err := contentType(tt.ct, tt.uri)

			if tt.wantErr {
				if err == nil {
					t.Errorf("expected error containing %q, got nil", tt.errContains)
				} else if !strings.Contains(err.Error(), tt.errContains) {
					t.Errorf("error = %q, want containing %q", err.Error(), tt.errContains)
				}
				return
			}

			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if gotCT != tt.wantCT {
				t.Errorf("contentType = %q, want %q", gotCT, tt.wantCT)
			}
			if string(gotData) != tt.wantData {
				t.Errorf("data = %q, want %q", string(gotData), tt.wantData)
			}
		})
	}
}

// TestPromptRenderMediaURL verifies that a prompt using {{media url=...}} with
// an http(s) or gs:// URL renders without requiring an explicit content type.
// The content type is resolved downstream: the download middleware fetches
// http(s) media, and the model natively resolves gs:// and similar URLs.
// Regression test for https://github.com/genkit-ai/genkit/issues/5332.
func TestPromptRenderMediaURL(t *testing.T) {
	tests := []struct {
		name string
		url  string
	}{
		{name: "http URL", url: "https://example.com/image.jpg"},
		{name: "gs:// URL", url: "gs://bucket/image.png"},
	}

	source := `---
model: test/chat
input:
  schema:
    image: string
---
Analyze the image.

{{media url=image}}
`

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reg := &Genkit{reg: newRegistry()}
			if err := reg.LoadPromptFromSource(source, "analyze"); err != nil {
				t.Fatalf("LoadPromptFromSource failed: %v", err)
			}
			p := reg.LookupPrompt("analyze")

			actionOpts, err := p.Render(context.Background(), map[string]any{"image": tt.url})
			if err != nil {
				t.Fatalf("Render failed: %v", err)
			}

			var media *Part
			for _, msg := range actionOpts.Messages {
				for _, part := range msg.Content {
					if part.IsMedia() {
						media = part
					}
				}
			}
			if media == nil {
				t.Fatal("expected a media part in the rendered messages, got none")
			}
			if media.Text != tt.url {
				t.Errorf("media URL = %q, want %q", media.Text, tt.url)
			}
			if media.ContentType != "" {
				t.Errorf("content type = %q, want empty (resolved downstream)", media.ContentType)
			}
		})
	}
}

func TestLoadPromptFromSourceMaxToolConcurrency(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}
	source := `---
model: test/model
maxTurns: 4
maxToolConcurrency: 2
---
hello
`
	if err := reg.LoadPromptFromSource(source, "bounded"); err != nil {
		t.Fatalf("LoadPromptFromSource: %v", err)
	}
	p := reg.LookupPrompt("bounded")
	actionOpts, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render: %v", err)
	}
	if actionOpts.MaxTurns != 4 {
		t.Errorf("MaxTurns = %d, want 4", actionOpts.MaxTurns)
	}
	if actionOpts.MaxToolConcurrency != 2 {
		t.Errorf("MaxToolConcurrency = %d, want 2", actionOpts.MaxToolConcurrency)
	}
}

// TestDefineDataPromptPanics tests panic conditions in DefineDataPrompt.
func TestDefineDataPromptPanics(t *testing.T) {
	t.Run("empty name panics", func(t *testing.T) {
		r := newTestRegistry(t)
		assertPanic(t, func() {
			r.DefineDataPrompt[map[string]any, string]("")
		}, "name is required")
	})

	// A template binds named fields, so a scalar input cannot render. It fails
	// where the prompt is defined rather than on the first execution.
	t.Run("scalar input type panics", func(t *testing.T) {
		r := newTestRegistry(t)
		assertPanic(t, func() {
			r.DefineDataPrompt[string, string]("scalarInput")
		}, "must be a struct, a pointer to one, or a map")
	})
}

// TestTextPrompt covers what DefinePrompt[In] adds over the untyped prompt: the
// input schema comes from In, Execute and the final stream value carry the
// response text, and an untyped prompt refuses an option where the input goes.
func TestTextPrompt(t *testing.T) {
	type greetingInput struct {
		Name string `json:"name"`
	}
	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("chunk")}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{Request: req, Message: NewModelTextMessage(req.Messages[len(req.Messages)-1].Text())}, nil
		},
	})
	p := r.DefinePrompt[greetingInput]("typedGreeting", WithModel(m), WithPrompt("hello {{name}}"))

	props, _ := p.Desc().InputSchema["properties"].(map[string]any)
	if _, ok := props["name"]; !ok {
		t.Errorf("input schema = %v, want a name property inferred from the type parameter", p.Desc().InputSchema)
	}

	text, resp, err := p.Execute(context.Background(), greetingInput{Name: "bob"})
	if err != nil {
		t.Fatal(err)
	}
	if text != "hello bob" || text != resp.Text() {
		t.Errorf("Execute text = %q, response text = %q, want both %q", text, resp.Text(), "hello bob")
	}

	var chunks int
	var final string
	for v, err := range p.ExecuteStream(context.Background(), greetingInput{Name: "ann"}) {
		if err != nil {
			t.Fatal(err)
		}
		if v.Done {
			final = v.Output
		} else if v.Chunk.Text() == "chunk" {
			chunks++
		}
	}
	if chunks != 1 || final != "hello ann" {
		t.Errorf("ExecuteStream: %d raw chunks and final output %q, want 1 and %q", chunks, final, "hello ann")
	}

	// With no schema to reject it, only the guard stops an option from being
	// rendered as template variables.
	untyped := r.DefinePrompt[any]("untypedGreeting", WithModel(m), WithPrompt("hello"))
	_, _, err = untyped.Execute(context.Background(), WithConfig(map[string]any{}))
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("Execute with an option as the input: err = %v, want ErrInvalidArgument", err)
	}
}

func TestDefinePromptMetadataCloning(t *testing.T) {
	r := newTestRegistry(t)
	nested := map[string]any{"customPromptKey": "original"}
	meta := map[string]any{
		"owner":  "platform",
		"prompt": nested,
	}

	p := r.DefinePrompt[any]("metaPrompt",
		WithDescription("greets"),
		WithPrompt("hi"),
		WithMetadata(meta),
	)

	// DefinePrompt must not mutate caller maps.
	if _, leaked := nested["description"]; leaked {
		t.Errorf("caller nested prompt map was mutated: %v", nested)
	}
	if meta["type"] != nil {
		t.Errorf("caller metadata map was mutated: %v", meta)
	}

	// Mutating caller maps after definition must not affect the descriptor.
	meta["owner"] = "mutated"
	nested["customPromptKey"] = "mutated"

	desc := p.Desc()
	if desc.Metadata["owner"] != "platform" {
		t.Errorf("Metadata[owner] = %v, want %q", desc.Metadata["owner"], "platform")
	}
	promptMeta, ok := desc.Metadata["prompt"].(map[string]any)
	if !ok {
		t.Fatalf("Metadata[prompt] = %T, want map[string]any", desc.Metadata["prompt"])
	}
	if promptMeta["customPromptKey"] != "original" {
		t.Errorf("Metadata[prompt][customPromptKey] = %v, want %q", promptMeta["customPromptKey"], "original")
	}
	if promptMeta["description"] != "greets" {
		t.Errorf("Metadata[prompt][description] = %v, want %q", promptMeta["description"], "greets")
	}

	// Top-level "description" in WithMetadata must not forge Desc().Description.
	forged := r.DefinePrompt[any]("forgedDescPrompt",
		WithPrompt("hi"),
		WithMetadata(map[string]any{"description": "forged"}),
	)
	if d := forged.Desc(); d.Description != "" || d.Metadata["description"] != nil {
		t.Errorf("forged Desc = {Description:%q Metadata:%v}, want empty Description and stripped Metadata[description]", d.Description, d.Metadata)
	}
}

func TestDotpromptYAMLToolChoiceAndMaxTurns(t *testing.T) {
	dir := t.TempDir()
	promptFile := filepath.Join(dir, "tools.prompt")
	src := `---
toolChoice: required
maxTurns: 4
---
Use a tool.`
	if err := os.WriteFile(promptFile, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	g := MustInit(context.Background())
	if err := g.LoadPrompt(promptFile); err != nil {
		t.Fatal(err)
	}
	p := g.LookupPrompt("tools")
	if p == nil {
		t.Fatal("prompt not loaded")
	}
	req, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if req.ToolChoice != ToolChoiceRequired {
		t.Errorf("ToolChoice = %q, want %q", req.ToolChoice, ToolChoiceRequired)
	}
	if req.MaxTurns != 4 {
		t.Errorf("MaxTurns = %d, want 4", req.MaxTurns)
	}
}

type ptrZeroFlag struct {
	set bool
}

func (p *ptrZeroFlag) IsZero() bool { return !p.set }

type testUnexportedPromptBase struct {
	Promoted string `json:"promoted"`
	Shadowed string `json:"shadowed"`
}

func TestBuildVariablesStructTagsAndEmbedding(t *testing.T) {
	type PtrBase struct {
		FromPtr string `json:"fromPtr"`
	}
	type NilBase struct {
		Never string `json:"never"`
	}
	type input struct {
		testUnexportedPromptBase
		*PtrBase
		*NilBase
		Shadowed   string    `json:"shadowed"`
		Skipped    string    `json:"-"`
		LiteralKey string    `json:"-,"`
		ZeroTime   time.Time `json:"zeroTime,omitzero"`
		SetTime    time.Time `json:"setTime,omitzero"`
		ZeroCount  int       `json:"zeroCount,omitzero"`
	}

	now := time.Date(2026, 12, 15, 0, 0, 0, 0, time.UTC)
	got, err := buildVariables(input{
		testUnexportedPromptBase: testUnexportedPromptBase{Promoted: "yes", Shadowed: "inner"},
		PtrBase:                  &PtrBase{FromPtr: "ptr"},
		Shadowed:                 "outer",
		Skipped:                  "secret",
		LiteralKey:               "dash",
		SetTime:                  now,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"promoted": "yes",
		"fromPtr":  "ptr",
		"shadowed": "outer",
		"-":        "dash",
		"setTime":  now,
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("buildVariables mismatch (-want +got):\n%s", diff)
	}

	t.Run("breadth-first precedence and cyclic embedded pointer", func(t *testing.T) {
		type Deep struct {
			X string `json:"x"`
			D string `json:"d"`
		}
		type BranchA struct {
			Deep
		}
		type BranchB struct {
			X string `json:"x"`
		}
		type bfsInput struct {
			BranchA
			BranchB
		}
		bfsGot, err := buildVariables(bfsInput{
			BranchA: BranchA{Deep: Deep{X: "deep", D: "only-deep"}},
			BranchB: BranchB{X: "shallow"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if bfsGot["x"] != "shallow" || bfsGot["d"] != "only-deep" {
			t.Errorf("BFS variables = %v, want x=shallow d=only-deep", bfsGot)
		}

		type cyclicNode struct {
			*cyclicNode
			Label string `json:"label"`
		}
		n := &cyclicNode{Label: "root"}
		n.cyclicNode = n
		cycGot, err := buildVariables(n)
		if err != nil {
			t.Fatal(err)
		}
		if cycGot["label"] != "root" {
			t.Errorf("cyclic variables = %v, want label=root", cycGot)
		}
	})

	t.Run("offset-0 embedded pointer is not skipped as a cycle", func(t *testing.T) {
		type Inner struct {
			Promoted string `json:"promoted"`
		}
		type Outer struct {
			First Inner `json:"first"`
			*Inner
		}
		o := Outer{First: Inner{Promoted: "from-offset-0"}}
		o.Inner = &o.First
		got, err := buildVariables(&o)
		if err != nil {
			t.Fatal(err)
		}
		if got["promoted"] != "from-offset-0" {
			t.Errorf("variables = %v, want promoted=from-offset-0", got)
		}
	})

	t.Run("omitempty omits empty slices/maps and omitzero honors pointer-receiver IsZero", func(t *testing.T) {
		type optsInput struct {
			EmptySlice  []string       `json:"emptySlice,omitempty"`
			EmptyMap    map[string]any `json:"emptyMap,omitempty"`
			FullSlice   []string       `json:"fullSlice,omitempty"`
			ZeroPtrRecv ptrZeroFlag    `json:"zeroPtrRecv,omitzero"`
			SetPtrRecv  ptrZeroFlag    `json:"setPtrRecv,omitzero"`
		}
		in := optsInput{
			EmptySlice: []string{},
			EmptyMap:   map[string]any{},
			FullSlice:  []string{"a"},
			SetPtrRecv: ptrZeroFlag{set: true},
		}
		for _, tc := range []struct {
			name string
			arg  any
		}{
			{"by value", in},
			{"by pointer", &in},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := buildVariables(tc.arg)
				if err != nil {
					t.Fatal(err)
				}
				if _, exists := got["emptySlice"]; exists {
					t.Errorf("emptySlice should be omitted under omitempty, got %v", got)
				}
				if _, exists := got["emptyMap"]; exists {
					t.Errorf("emptyMap should be omitted under omitempty, got %v", got)
				}
				if _, exists := got["zeroPtrRecv"]; exists {
					t.Errorf("zeroPtrRecv should be omitted via pointer-receiver IsZero, got %v", got)
				}
				if _, exists := got["setPtrRecv"]; !exists {
					t.Errorf("setPtrRecv should be kept, got %v", got)
				}
				if _, exists := got["fullSlice"]; !exists {
					t.Errorf("fullSlice should be kept, got %v", got)
				}
			})
		}
	})
}

func TestParsePromptIntBounds(t *testing.T) {
	if v, ok := parsePromptInt(float64(uint64(1) << 63)); ok {
		t.Errorf("parsePromptInt(2^63) = (%d, true), want (_, false)", v)
	}
	if v, ok := parsePromptInt(float64(42)); !ok || v != 42 {
		t.Errorf("parsePromptInt(42.0) = (%d, %v), want (42, true)", v, ok)
	}
	if v, ok := parsePromptInt(float64(3.5)); ok {
		t.Errorf("parsePromptInt(3.5) = (%d, true), want (_, false)", v)
	}
}

func TestConvertToPartPointersSkipsEmptyText(t *testing.T) {
	parts, err := convertToPartPointers([]dotprompt.Part{
		&dotprompt.TextPart{Text: ""},
		&dotprompt.TextPart{Text: "hello"},
		&dotprompt.TextPart{Text: ""},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(parts) != 1 || parts[0] == nil || parts[0].Text != "hello" {
		t.Errorf("parts = %+v, want single text part %q", parts, "hello")
	}
}

func TestPromptExecuteHistoryDoesNotDuplicateSystemMessage(t *testing.T) {
	countSystem := func(msgs []*Message) int {
		n := 0
		for _, m := range msgs {
			if m.Role == RoleSystem {
				n++
			}
		}
		return n
	}

	t.Run("WithSystem prompt across three turns", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest
		m := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/sys-dedup-1",
			handler: capturingModelHandler(&captured),
		})
		p := r.DefinePrompt[struct {
			Q string `json:"q"`
		}]("chat",
			WithModel(m),
			WithSystem("You are helpful."),
			WithPrompt("{{q}}"),
		)

		var history []*Message
		for turn := 1; turn <= 3; turn++ {
			var opts []PromptExecuteOption
			if len(history) > 0 {
				opts = append(opts, WithMessages(history...))
			}
			_, resp, err := p.Execute(context.Background(), struct {
				Q string `json:"q"`
			}{Q: fmt.Sprintf("turn %d", turn)}, opts...)
			if err != nil {
				t.Fatalf("turn %d: %v", turn, err)
			}
			if got := countSystem(captured.Messages); got != 1 {
				t.Errorf("turn %d: system message count = %d, want 1", turn, got)
			}
			history = resp.History()
		}
	})

	t.Run("WithMessagesTemplate system role across three turns", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest
		m := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/sys-dedup-2",
			handler: capturingModelHandler(&captured),
		})
		p := r.DefinePrompt[struct {
			Q string `json:"q"`
		}]("chatTpl",
			WithModel(m),
			WithMessagesTemplate("{{role \"system\"}}You are a chef.\n{{role \"user\"}}{{q}}"),
		)

		var history []*Message
		for turn := 1; turn <= 3; turn++ {
			var opts []PromptExecuteOption
			if len(history) > 0 {
				opts = append(opts, WithMessages(history...))
			}
			_, resp, err := p.Execute(context.Background(), struct {
				Q string `json:"q"`
			}{Q: fmt.Sprintf("turn %d", turn)}, opts...)
			if err != nil {
				t.Fatalf("turn %d: %v", turn, err)
			}
			if got := countSystem(captured.Messages); got != 1 {
				t.Errorf("turn %d: system message count = %d, want 1", turn, got)
			}
			history = resp.History()
		}
	})

	t.Run("prompt without system message preserves caller history system message", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest
		m := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/sys-keep",
			handler: capturingModelHandler(&captured),
		})
		p := r.DefinePrompt[any]("noSys", WithModel(m), WithPrompt("next"))

		_, _, err := p.Execute(context.Background(), nil, WithMessages(
			NewSystemTextMessage("caller system"),
			NewUserTextMessage("prev"),
			NewModelTextMessage("reply"),
		))
		if err != nil {
			t.Fatal(err)
		}
		if got := countSystem(captured.Messages); got != 1 {
			t.Errorf("system message count = %d, want 1", got)
		}
	})
}
