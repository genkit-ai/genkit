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
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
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

func TestOutputFormat(t *testing.T) {
	tests := []struct {
		name   string
		output any
		format string
		err    bool
	}{
		{
			name:   "mismatch",
			output: InputOutput{},
			format: OutputFormatText,
			err:    true,
		},
		{
			name:   "json",
			output: InputOutput{},
			format: OutputFormatJSON,
			err:    false,
		},
		{
			name:   "text",
			format: OutputFormatText,
			err:    false,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			reg := &Genkit{reg: newRegistry()}

			if test.output == nil {
				DefinePrompt[any](
					reg, "aModel",
					WithInputType(InputOutput{Text: "test"}),
					WithOutputFormat(test.format),
				)
			} else {
				DefinePrompt[any](
					reg, "bModel",
					WithInputType(InputOutput{Text: "test"}),
					WithOutputType(test.output),
					WithOutputFormat(test.format),
				)
			}
		})
	}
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
				p = DefinePrompt[any](reg, test.name, WithPrompt(test.templateText), WithInputType(test.inputType))
			} else {
				p = DefinePrompt[any](reg, test.name, WithPrompt(test.templateText))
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
			textResponse += "; context: " + base.PrettyJSONString(gr.Docs)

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
		config         *GenerationCommonConfig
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
			config:         &GenerationCommonConfig{Temperature: 11},
			inputType:      HelloPromptInput{},
			systemText:     "say hello",
			promptText:     "my name is foo",
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: say hello; my name is foo; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			config:    &GenerationCommonConfig{Temperature: 11},
			inputType: HelloPromptInput{},
			systemFn: func(ctx context.Context, input HelloPromptInput) (string, error) {
				return "say hello to " + input.Name, nil
			},
			promptFn: func(ctx context.Context, input HelloPromptInput) (string, error) {
				return "my name is " + input.Name, nil
			},
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: say hello to foo; my name is foo; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			config:     &GenerationCommonConfig{Temperature: 11},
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
			wantTextOutput: "Echo: system: say hello; you're history; my name is foo; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			config:     &GenerationCommonConfig{Temperature: 11},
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
			wantTextOutput: "Echo: system: say hello; your name is foo; my name is foo; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			config:     &GenerationCommonConfig{Temperature: 11},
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
			wantTextOutput: "Echo: system: say hello; your name is foo; my name is foo; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			config:         &GenerationCommonConfig{Temperature: 11},
			inputType:      HelloPromptInput{},
			systemText:     "say hello",
			promptText:     "my name is foo",
			tools:          []ToolArg{testTool(reg, "testTool")},
			input:          HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{},
			wantTextOutput: "Echo: system: tool: say hello; my name is foo; ; Bar; ; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			config:     &GenerationCommonConfig{Temperature: 11},
			inputType:  HelloPromptInput{},
			systemText: "say hello",
			promptText: "my name is {{Name}}",
			input:      HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{
				WithMessages(NewModelTextMessage("I remember you said your name is {{Name}}")),
			},
			wantTextOutput: "Echo: system: say hello; I remember you said your name is {{Name}}; my name is foo; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			name:       "execute with tools overriding prompt-level tools",
			model:      model,
			config:     &GenerationCommonConfig{Temperature: 11},
			inputType:  HelloPromptInput{},
			systemText: "say hello",
			promptText: "my name is foo",
			tools:      []ToolArg{testTool(reg, "promptTool")},
			input:      HelloPromptInput{Name: "foo"},
			executeOptions: []PromptExecuteOption{
				WithTools(testTool(reg, "executeOverrideTool")),
			},
			wantTextOutput: "Echo: system: tool: say hello; my name is foo; ; Bar; ; config: {\n  \"temperature\": 11\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
						Content: []*Part{NewToolRequestPart(&ToolRequest{Name: "executeOverrideTool", Input: map[string]any{"Test": "Bar"}})},
					},
					{
						Role:    RoleTool,
						Content: []*Part{NewToolResponsePart(&ToolResponse{Output: "Bar"})},
					},
				},
				Tools: []*ToolDefinition{
					{
						Name:        "executeOverrideTool",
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

			p := DefinePrompt[any](reg, test.name, opts...)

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
		p := DefinePrompt[any](reg, "TestExecute", WithInputType(InputOutput{}), WithPrompt("TestExecute"))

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
			WithDocs(&Document{Content: []*Part{NewTextPart("Banana")}}),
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
		p := DefinePrompt[any](reg, "TestModelname", WithInputType(InputOutput{}), WithPrompt("TestModelname"))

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
		p := DefinePrompt[any](reg, "TestUnregisteredModel", WithInputType(InputOutput{}), WithPrompt("TestUnregisteredModel"))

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
				WithConfig(&GenerationCommonConfig{Temperature: 11}),
				WithModel(model),
			},
			execute: []PromptExecuteOption{
				WithConfig(&GenerationCommonConfig{Temperature: 12}),
			},
			wantTextOutput: "Echo: my name is foo; config: {\n  \"temperature\": 12\n}; context: null",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
				WithConfig(&GenerationCommonConfig{Temperature: 12}),
				WithModel(testModel),
			},
			wantTextOutput: "AI reply to \"my name is foo\"",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
				WithConfig(&GenerationCommonConfig{Temperature: 12}),
				WithModelName("defineoptions/test"),
			},
			wantTextOutput: "AI reply to \"my name is foo\"",
			wantGenerated: &ModelRequest{
				Config: &GenerationCommonConfig{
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
			p := DefinePrompt[any](reg, test.name, test.define...)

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
	LoadPromptFromFS(reg, os.DirFS(tempDir), "snake.prompt", "snake-namespace")

	prompt := LookupPrompt(reg, "snake-namespace/snake")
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

	// Call loadPrompt with a non-existent file in a valid temp directory
	tempDir := t.TempDir()
	LoadPromptFromFS(reg, os.DirFS(tempDir), "missing.prompt", "test-namespace")

	// Verify that the prompt was not registered
	prompt := LookupPrompt(reg, "missing")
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

	// Call loadPrompt
	LoadPromptFromFS(reg, os.DirFS(tempDir), "invalid.prompt", "test-namespace")

	// Verify that the prompt was not registered
	prompt := LookupPrompt(reg, "invalid")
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

	// Call loadPrompt
	LoadPromptFromFS(reg, os.DirFS(tempDir), "example.variant.prompt", "test-namespace")

	// Verify that the prompt was registered correctly
	prompt := LookupPrompt(reg, "test-namespace/example.variant")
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

func TestDefinePrompt_WithVariant(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	DefinePrompt[any](reg, "example.code", WithPrompt("Hello, {{name}}!"))

	prompt := LookupPrompt(reg, "example.code")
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

	DefinePrompt[any](reg, "simple", WithPrompt("Hello, world!"))

	prompt := LookupPrompt(reg, "simple")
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
	DefinePrompt[any](reg, "test-mw", WithUse(mw))

	prompt := LookupPrompt(reg, "test-mw")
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
	p := DefinePrompt[any](reg, "test-mwfunc", WithModel(m), WithPrompt("hello"), WithUse(mw))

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
	p := DefinePrompt[any](reg, "test-mw-order", WithModel(m), WithPrompt("hello"), WithUse(record("prompt")))

	if _, _, err := p.Execute(testCtx, nil, WithUse(record("execute"))); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if want := []string{"prompt", "execute"}; !slices.Equal(order, want) {
		t.Errorf("middleware order = %v, want %v", order, want)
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

	// Call LoadPromptFolder
	if err := LoadPromptDirFromFS(reg, os.DirFS(tempDir), ".", "test-namespace"); err != nil {
		t.Fatal(err)
	}

	// Verify that the prompt was registered correctly
	prompt := LookupPrompt(reg, "test-namespace/example")
	if prompt == nil {
		t.Fatalf("Prompt was not registered")
	}

	// Verify the prompt in the subdirectory was registered correctly
	subPrompt := LookupPrompt(reg, "test-namespace/subdir/sub_example")
	if subPrompt == nil {
		t.Fatalf("Prompt in subdirectory was not registered")
	}
}

func TestLoadPromptFolder_EmptyDirectory(t *testing.T) {
	// Initialize a mock registry
	reg := &Genkit{reg: newRegistry()}

	// Create an empty temp directory
	tempDir := t.TempDir()

	// Call LoadPromptFolder with an empty directory
	if err := LoadPromptDirFromFS(reg, os.DirFS(tempDir), ".", "test-namespace"); err != nil {
		t.Fatal(err)
	}

	// Verify that no prompts were registered
	if prompt := LookupPrompt(reg, "example"); prompt != nil {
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

	if err := LoadPromptDirFromFS(reg, fsys, "prompts", "test-namespace"); err != nil {
		t.Fatal(err)
	}

	prompt := LookupPrompt(reg, "test-namespace/example")
	if prompt == nil {
		t.Fatalf("Prompt 'test-namespace/example' was not registered")
	}

	nestedPrompt := LookupPrompt(reg, "test-namespace/sub/nested")
	if nestedPrompt == nil {
		t.Fatalf("Nested prompt 'test-namespace/sub/nested' was not registered")
	}
}

func TestLoadPromptDirFromFS_NestedPrompts(t *testing.T) {
	file := func(text string) *fstest.MapFile {
		return &fstest.MapFile{Data: []byte("---\nmodel: test/chat\n---\n" + text)}
	}
	fsys := fstest.MapFS{
		"prompts/main.prompt":           file("root main"),
		"prompts/a/main.prompt":         file("a main"),
		"prompts/a/chat.prompt":         file("a chat"),
		"prompts/a/chat.casual.prompt":  file("a chat casual"),
		"prompts/b/chat.prompt":         file("b chat"),
		"prompts/v1.0/greet.fun.prompt": file("v1.0 greet fun"),
	}

	reg := &Genkit{reg: newRegistry()}
	if err := LoadPromptDirFromFS(reg, fsys, "prompts", "ns"); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		lookup   string
		wantName string
	}{
		{"ns/main", "ns/main"},                     // a root prompt keeps its name
		{"ns/a/main", "ns/a/main"},                 // full names always resolve
		{"ns/b/chat", "ns/b/chat"},                 // same file name, no collision
		{"ns/chat", "ns/a/chat"},                   // file name falls back to the first nested prompt
		{"ns/chat.casual", "ns/a/chat.casual"},     // fallback keeps the variant
		{"ns/v1.0/greet.fun", "ns/v1.0/greet.fun"}, // a dot in a directory is not a variant
	}
	for _, tc := range tests {
		t.Run(tc.lookup, func(t *testing.T) {
			p := LookupPrompt(reg, tc.lookup)
			if p == nil {
				t.Fatalf("LookupPrompt(%q) = nil, want %q", tc.lookup, tc.wantName)
			}
			if got := p.Name(); got != tc.wantName {
				t.Errorf("LookupPrompt(%q).Name() = %q, want %q", tc.lookup, got, tc.wantName)
			}
		})
	}

	// The stored metadata must split the variant the same way as the name.
	meta := LookupPrompt(reg, "ns/v1.0/greet.fun").Desc().Metadata["prompt"].(map[string]any)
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
	if err := LoadPromptDirFromFS(reg, fsys, "prompts", ""); err != nil {
		t.Fatal(err)
	}

	p := LookupPrompt(reg, "main")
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

	if err := LoadPromptDirFromFS(reg, fsys, "prompts", ""); err != nil {
		t.Fatal(err)
	}

	prompt := LookupPrompt(reg, "greeting.experimental")
	if prompt == nil {
		t.Fatalf("Prompt with variant 'greeting.experimental' was not registered")
	}
}

func TestLoadPromptFS_NilFS(t *testing.T) {
	reg := &Genkit{reg: newRegistry()}

	if err := LoadPromptDirFromFS(reg, nil, "prompts", "test-namespace"); err == nil {
		t.Error("Expected an error for nil filesystem")
	}
}

func TestLoadPromptFS_InvalidRoot(t *testing.T) {
	fsys := fstest.MapFS{
		"other/example.prompt": &fstest.MapFile{Data: []byte("test")},
	}

	reg := &Genkit{reg: newRegistry()}

	if err := LoadPromptDirFromFS(reg, fsys, "nonexistent", "test-namespace"); err == nil {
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

	if _, err := LoadPromptFromFS(reg, fsys, "prompts/single.prompt", "ns"); err != nil {
		t.Fatal(err)
	}

	lookedUp := LookupPrompt(reg, "ns/single")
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
		prompt, err := LoadPromptFromSource(reg, source, "rawPrompt", "test-ns")
		if err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}
		if prompt == nil {
			t.Fatal("LoadPromptFromRaw returned nil prompt")
		}

		lookedUp := LookupPrompt(reg, "test-ns/rawPrompt")
		if lookedUp == nil {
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
		prompt, err := LoadPromptFromSource(reg, source, "greeting.formal", "")
		if err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}
		if prompt == nil {
			t.Fatal("LoadPromptFromRaw returned nil prompt")
		}

		lookedUp := LookupPrompt(reg, "greeting.formal")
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
		prompt, err := LoadPromptFromSource(reg, source, "simple", "")
		if err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}
		if prompt == nil {
			t.Fatal("LoadPromptFromRaw returned nil prompt")
		}

		lookedUp := LookupPrompt(reg, "simple")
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
		prompt, err := LoadPromptFromSource(reg, source, "outputSchemaPrompt", "")
		if err != nil {
			t.Fatalf("LoadPromptFromRaw failed: %v", err)
		}
		if prompt == nil {
			t.Fatal("LoadPromptFromRaw returned nil prompt")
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
		if actionOpts.Output.JsonSchema == nil {
			t.Fatal("Expected output JsonSchema to be set for inline schema")
		}

		// Verify the schema structure
		schema := actionOpts.Output.JsonSchema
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

	p := DefinePrompt[any](
		reg,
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

	prompt, err := LoadPromptFromFS(reg, os.DirFS(tempDir), "example.prompt", "multi-namespace")
	if err != nil {
		t.Fatal(err)
	}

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
	prompt, err := LoadPrompt(reg, filepath.Join(tempDir, "deferred.prompt"), "test")
	if err != nil {
		t.Fatal(err)
	}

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

	prompt, err := LoadPrompt(reg, filepath.Join(tempDir, "deferred_missing.prompt"), "test")
	if err != nil {
		t.Fatal(err)
	}

	_, _, err = prompt.Execute(context.Background(), nil)
	if err == nil {
		t.Fatal("Expected error when executing prompt with missing schema")
	}
	// "schema \"MissingRecipe\" not found"
	if !strings.Contains(err.Error(), "schema \"MissingRecipe\" not found") {
		t.Errorf("Expected error 'schema \"MissingRecipe\" not found', got: %v", err)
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
	prompt := DefinePrompt[any](reg, "testPrompt",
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
	prompt := DefinePrompt[any](reg, "testPromptMissing",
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

func TestDataPromptExecute(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type GreetingInput struct {
		Name string `json:"name"`
	}

	type GreetingOutput struct {
		Message string `json:"message"`
		Count   int    `json:"count"`
	}

	t.Run("typed input and output", func(t *testing.T) {
		var capturedInput any

		testModel := defineModel(r, "test/dataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedInput = req.Messages[0].Text()
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"message":"Hello, Alice!","count":1}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, GreetingOutput](r, "greetingPrompt",
			WithModel(testModel),
			WithPrompt("Greet {{name}}"),
		)

		output, resp, err := dp.Execute(context.Background(), GreetingInput{Name: "Alice"})
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		if capturedInput != "Greet Alice" {
			t.Errorf("expected input %q, got %q", "Greet Alice", capturedInput)
		}

		if output.Message != "Hello, Alice!" {
			t.Errorf("expected message %q, got %q", "Hello, Alice!", output.Message)
		}
		if output.Count != 1 {
			t.Errorf("expected count 1, got %d", output.Count)
		}
		if resp == nil {
			t.Error("expected response to be returned")
		}
	})

	t.Run("string output type", func(t *testing.T) {
		testModel := defineModel(r, "test/stringDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("Hello, World!"),
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, string](r, "stringOutputPrompt",
			WithModel(testModel),
			WithPrompt("Say hello to {{name}}"),
		)

		output, resp, err := dp.Execute(context.Background(), GreetingInput{Name: "World"})
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		if output != "Hello, World!" {
			t.Errorf("expected output %q, got %q", "Hello, World!", output)
		}
		if resp == nil {
			t.Error("expected response to be returned")
		}
	})

	t.Run("nil prompt returns error", func(t *testing.T) {
		var dp *DataPrompt[GreetingInput, GreetingOutput]

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"})
		if err == nil {
			t.Error("expected error for nil prompt")
		}
	})

	t.Run("additional options passed through", func(t *testing.T) {
		var capturedConfig any

		testModel := defineModel(r, "test/optionsDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedConfig = req.Config
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"message":"test","count":0}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, GreetingOutput](r, "optionsPrompt",
			WithModel(testModel),
			WithPrompt("Test {{name}}"),
		)

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"},
			WithConfig(&GenerationCommonConfig{Temperature: 0.5}),
		)
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}

		config, ok := capturedConfig.(*GenerationCommonConfig)
		if !ok {
			t.Fatalf("expected *GenerationCommonConfig, got %T", capturedConfig)
		}
		if config.Temperature != 0.5 {
			t.Errorf("expected temperature 0.5, got %v", config.Temperature)
		}
	})

	t.Run("returns error for invalid output parsing", func(t *testing.T) {
		testModel := defineModel(r, "test/parseFailDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("not valid json"),
			}, nil
		})

		dp := DefineDataPrompt[GreetingInput, GreetingOutput](r, "parseFailPrompt",
			WithModel(testModel),
			WithPrompt("Test {{name}}"),
		)

		_, _, err := dp.Execute(context.Background(), GreetingInput{Name: "test"})
		if err == nil {
			t.Error("expected error for invalid JSON output")
		}
	})
}

// TestDataPromptAbnormalFinish verifies that DataPrompt.Execute and
// DataPrompt.ExecuteStream apply the same abnormal-finish rule as Generate and
// GenerateData: a response that ended blocked, aborted, interrupted, or other
// is handed back unparsed so the caller reads the finish reason, instead of
// being reported as a parse failure that names the wrong cause.
func TestDataPromptAbnormalFinish(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type Query struct {
		Topic string `json:"topic"`
	}

	type Report struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	tests := []struct {
		name     string
		response *ModelResponse
		wantData *Report
		wantErr  error
		// wantParseErr marks a plain parse failure, which carries no sentinel.
		wantParseErr bool
	}{
		{
			// The common path: a provider reports a safety block and returns
			// prose explaining it, with no middleware involved. A refusal
			// cannot produce a Report, so it is an error rather than a zero
			// value the caller would read as success.
			name: "blocked with explanatory text",
			response: &ModelResponse{
				FinishReason:  FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       NewModelTextMessage("Response was blocked for safety reasons."),
			},
			wantErr: ErrGenerationBlocked,
		},
		{
			name: "blocked with no content",
			response: &ModelResponse{
				FinishReason:  FinishReasonBlocked,
				FinishMessage: "blocked by safety settings",
				Message:       &Message{Role: RoleModel},
			},
			wantErr: ErrGenerationBlocked,
		},
		{
			// What a soft-failing middleware produces when the provider is
			// unreachable: an aborted response carrying the failure text.
			name: "aborted with failure text",
			response: &ModelResponse{
				FinishReason:  FinishReasonAborted,
				FinishMessage: "provider down",
				Message:       NewModelTextMessage("Error: provider down"),
			},
		},
		{
			// What the loop's failure partial reports; parsing must skip it
			// the same way.
			name: "failed with failure text",
			response: &ModelResponse{
				FinishReason:  FinishReasonFailed,
				FinishMessage: "provider down",
				Message:       NewModelTextMessage("Error: provider down"),
			},
		},
		{
			name: "other with filter details",
			response: &ModelResponse{
				FinishReason:  FinishReasonOther,
				FinishMessage: "malformed function call",
				Message:       NewModelTextMessage("filter details, not JSON"),
			},
		},
		{
			// A normal completion still parses: the fix must not turn every
			// parse failure into a silent zero value.
			name: "stop with non-conforming text still fails parsing",
			response: &ModelResponse{
				FinishReason: FinishReasonStop,
				Message:      NewModelTextMessage("not json at all"),
			},
			wantParseErr: true,
		},
		{
			name: "stop with conforming text parses",
			response: &ModelResponse{
				FinishReason: FinishReasonStop,
				Message:      NewModelTextMessage(`{"title":"ok","score":7}`),
			},
			wantData: &Report{Title: "ok", Score: 7},
		},
	}

	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := defineModel(r, fmt.Sprintf("test/promptAbnormalFinish%d", i), &ModelOptions{
				Supports: &ModelSupports{Multiturn: true, Constrained: ConstrainedSupportAll},
			}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
				resp := *tt.response
				resp.Request = req
				return &resp, nil
			})
			structPrompt := DefineDataPrompt[Query, Report](r, fmt.Sprintf("abnormalFinishStruct%d", i),
				WithModel(model), WithPrompt("Report on {{topic}}"))
			input := Query{Topic: "widgets"}

			want := Report{}
			if tt.wantData != nil {
				want = *tt.wantData
			}

			t.Run("Execute", func(t *testing.T) {
				output, resp, err := structPrompt.Execute(context.Background(), input)
				if tt.wantParseErr {
					if err == nil {
						t.Fatalf("Execute() err = nil, want a parse failure")
					}
					return
				}
				if tt.wantErr != nil {
					if !errors.Is(err, tt.wantErr) {
						t.Fatalf("Execute() err = %v, want %v", err, tt.wantErr)
					}
					if !strings.Contains(err.Error(), tt.response.FinishMessage) {
						t.Errorf("Execute() err = %v, want it to carry %q", err, tt.response.FinishMessage)
					}
					checkResponse(t, resp, tt.response)
					return
				}
				if err != nil {
					t.Fatalf("Execute() returned error for %q response: %v", tt.response.FinishReason, err)
				}
				checkResponse(t, resp, tt.response)
				if output != want {
					t.Errorf("Execute() output = %+v, want %+v", output, want)
				}
			})

			t.Run("ExecuteStream", func(t *testing.T) {
				var (
					final *GenerateStreamValue[Report, Report]
					err   error
				)
				for v, streamErr := range structPrompt.ExecuteStream(context.Background(), input) {
					if streamErr != nil {
						err = streamErr
						break
					}
					if v.Done {
						final = v
					}
				}
				if tt.wantParseErr {
					if err == nil {
						t.Fatalf("ExecuteStream() err = nil, want a parse failure")
					}
					return
				}
				if tt.wantErr != nil {
					if !errors.Is(err, tt.wantErr) {
						t.Fatalf("ExecuteStream() err = %v, want %v", err, tt.wantErr)
					}
					return
				}
				if err != nil {
					t.Fatalf("ExecuteStream() returned error for %q response: %v", tt.response.FinishReason, err)
				}
				if final == nil {
					t.Fatal("ExecuteStream() never yielded a done value")
				}
				checkResponse(t, final.Response, tt.response)
				if final.Output != want {
					t.Errorf("ExecuteStream() output = %+v, want %+v", final.Output, want)
				}
			})
		})
	}

	// A string Out has no schema to violate, so a refusal used to come back as
	// the answer. It reports the same error as every other Out: a block notice
	// is not the completion the prompt asked for, and the notice itself stays
	// on the response.
	t.Run("string output reports a refusal", func(t *testing.T) {
		blocked := &ModelResponse{
			FinishReason:  FinishReasonBlocked,
			FinishMessage: "blocked by safety settings",
			Message:       NewModelTextMessage("Response was blocked for safety reasons."),
		}
		model := defineModel(r, "test/promptAbnormalFinishString", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			resp := *blocked
			resp.Request = req
			return &resp, nil
		})
		stringPrompt := DefineDataPrompt[Query, string](r, "abnormalFinishString",
			WithModel(model), WithPrompt("Report on {{topic}}"))

		output, resp, err := stringPrompt.Execute(context.Background(), Query{Topic: "widgets"})
		if !errors.Is(err, ErrGenerationBlocked) {
			t.Fatalf("Execute() err = %v, want %v", err, ErrGenerationBlocked)
		}
		checkResponse(t, resp, blocked)
		if output != "" {
			t.Errorf("Execute() output = %q, want empty", output)
		}
	})
}

// TestDataPromptNoTextOutput verifies that a normally-finished response with
// no text to parse (a turn holding only tool requests, which is what
// WithReturnToolRequests asks for) yields the zero value and no error, the same
// answer GenerateData gives. Parsing it would report a schema failure for a
// turn that succeeded.
func TestDataPromptNoTextOutput(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type Query struct {
		Topic string `json:"topic"`
	}

	type Report struct {
		Title string `json:"title"`
		Score int    `json:"score"`
	}

	tool := defineTool(r, "noTextTool", "returns a fact",
		func(ctx context.Context, input struct{}) (string, error) { return "fact", nil })

	model := defineModel(r, "test/promptNoText", &ModelOptions{
		Supports: &ModelSupports{Multiturn: true, Tools: true, Constrained: ConstrainedSupportAll},
	}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		return &ModelResponse{
			Request:      req,
			FinishReason: FinishReasonStop,
			Message: &Message{Role: RoleModel, Content: []*Part{
				NewToolRequestPart(&ToolRequest{Name: "noTextTool", Input: map[string]any{}}),
			}},
		}, nil
	})

	dp := DefineDataPrompt[Query, Report](r, "noTextPrompt",
		WithModel(model),
		WithPrompt("Report on {{topic}}"),
		WithTools(tool),
		WithReturnToolRequests(true))
	input := Query{Topic: "widgets"}

	checkToolRequestOnly := func(t *testing.T, resp *ModelResponse) {
		t.Helper()
		if resp == nil {
			t.Fatal("response = nil, want the model response")
		}
		if resp.Text() != "" {
			t.Errorf("Text() = %q, want empty", resp.Text())
		}
		if len(resp.ToolRequests()) != 1 {
			t.Errorf("ToolRequests() = %d, want 1", len(resp.ToolRequests()))
		}
	}

	t.Run("Execute", func(t *testing.T) {
		output, resp, err := dp.Execute(context.Background(), input)
		if err != nil {
			t.Fatalf("Execute() returned error: %v", err)
		}
		checkToolRequestOnly(t, resp)
		if output != (Report{}) {
			t.Errorf("Execute() output = %+v, want zero value", output)
		}
	})

	t.Run("ExecuteStream", func(t *testing.T) {
		var (
			final *GenerateStreamValue[Report, Report]
			err   error
		)
		for v, streamErr := range dp.ExecuteStream(context.Background(), input) {
			if streamErr != nil {
				err = streamErr
				break
			}
			if v.Done {
				final = v
			}
		}
		if err != nil {
			t.Fatalf("ExecuteStream() returned error: %v", err)
		}
		if final == nil {
			t.Fatal("ExecuteStream() never yielded a done value")
		}
		checkToolRequestOnly(t, final.Response)
		if final.Output != (Report{}) {
			t.Errorf("ExecuteStream() output = %+v, want zero value", final.Output)
		}
	})
}

func TestDataPromptExecuteStream(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	type StreamInput struct {
		Topic string `json:"topic"`
	}

	type StreamOutput struct {
		Text  string `json:"text"`
		Index int    `json:"index"`
	}

	t.Run("typed streaming with struct output", func(t *testing.T) {
		testModel := defineModel(r, "test/streamDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"text":"chunk1","index":1}`)},
				})
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"text":"final","index":99}`)},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"text":"final","index":99}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "streamPrompt",
			WithModel(testModel),
			WithPrompt("Stream about {{topic}}"),
		)

		var chunks []StreamOutput
		var finalOutput StreamOutput
		var finalResponse *ModelResponse

		for val, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "testing"}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalOutput = val.Output
				finalResponse = val.Response
			} else {
				chunks = append(chunks, val.Chunk)
			}
		}

		if len(chunks) < 1 {
			t.Errorf("expected at least 1 chunk, got %d", len(chunks))
		}

		if finalOutput.Text != "final" || finalOutput.Index != 99 {
			t.Errorf("expected final {final, 99}, got %+v", finalOutput)
		}
		if finalResponse == nil {
			t.Error("expected final response")
		}
	})

	t.Run("string output streaming", func(t *testing.T) {
		testModel := defineModel(r, "test/stringStreamDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("First ")},
				})
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("Second")},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("First Second"),
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, string](r, "stringStreamPrompt",
			WithModel(testModel),
			WithPrompt("Generate text about {{topic}}"),
		)

		var chunks []string
		var finalOutput string

		for val, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "strings"}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalOutput = val.Output
			} else {
				chunks = append(chunks, val.Chunk)
			}
		}

		if len(chunks) != 2 {
			t.Errorf("expected 2 chunks, got %d", len(chunks))
		}
		if chunks[0] != "First " {
			t.Errorf("chunk 0: expected %q, got %q", "First ", chunks[0])
		}
		if chunks[1] != "Second" {
			t.Errorf("chunk 1: expected %q, got %q", "Second", chunks[1])
		}

		if finalOutput != "First Second" {
			t.Errorf("expected final %q, got %q", "First Second", finalOutput)
		}
	})

	t.Run("nil prompt returns error", func(t *testing.T) {
		var dp *DataPrompt[StreamInput, StreamOutput]

		var receivedErr error
		for _, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "test"}) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Error("expected error for nil prompt")
		}
	})

	t.Run("handles options passed at execute time", func(t *testing.T) {
		var capturedConfig any

		testModel := defineModel(r, "test/optionsStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedConfig = req.Config
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewJSONPart(`{"text":"chunk","index":1}`)},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"text":"done","index":2}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "optionsStreamPrompt",
			WithModel(testModel),
			WithPrompt("Test {{topic}}"),
		)

		for range dp.ExecuteStream(context.Background(), StreamInput{Topic: "options"},
			WithConfig(&GenerationCommonConfig{Temperature: 0.7}),
		) {
		}

		config, ok := capturedConfig.(*GenerationCommonConfig)
		if !ok {
			t.Fatalf("expected *GenerationCommonConfig, got %T", capturedConfig)
		}
		if config.Temperature != 0.7 {
			t.Errorf("expected temperature 0.7, got %v", config.Temperature)
		}
	})

	t.Run("propagates errors", func(t *testing.T) {
		expectedErr := errors.New("stream failed")

		testModel := defineModel(r, "test/errorStreamDataPromptModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return nil, expectedErr
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "errorStreamPrompt",
			WithModel(testModel),
			WithPrompt("Test {{topic}}"),
		)

		var receivedErr error
		for _, err := range dp.ExecuteStream(context.Background(), StreamInput{Topic: "error"}) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Error("expected error to be propagated")
		}
		if !errors.Is(receivedErr, expectedErr) {
			t.Errorf("expected error %v, got %v", expectedErr, receivedErr)
		}
	})

	t.Run("should not yield after stop", func(t *testing.T) {
		testModel := defineModel(r, "test/breakDataPromptStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn:   true,
				Constrained: ConstrainedSupportAll,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for i := range 3 {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewJSONPart(fmt.Sprintf(`{"text":"chunk","index":%d}`, i))}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{
				Request: req,
				Message: &Message{
					Role:    RoleModel,
					Content: []*Part{NewJSONPart(`{"text":"done","index":4}`)},
				},
			}, nil
		})

		dp := DefineDataPrompt[StreamInput, StreamOutput](r, "breakStreamPrompt",
			WithModel(testModel),
			WithPrompt("Test {{topic}}"),
		)

		for _, err := range dp.ExecuteStream(t.Context(), StreamInput{Topic: "yielding"}) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
}

func TestPromptExecuteStream(t *testing.T) {
	r := &Genkit{reg: newRegistry()}
	configureFormats(r)
	defineGenerateAction(r)

	t.Run("yields chunks then final response", func(t *testing.T) {
		chunkTexts := []string{"A", "B", "C"}

		testModel := defineModel(r, "test/promptStreamModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			if cb != nil {
				for _, text := range chunkTexts {
					cb(ctx, &ModelResponseChunk{
						Content: []*Part{NewTextPart(text)},
					})
				}
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("ABC"),
			}, nil
		})

		p := DefinePrompt[any](r, "streamTestPrompt",
			WithModel(testModel),
			WithPrompt("Test"),
		)

		var chunks []*ModelResponseChunk
		var finalResponse *ModelResponse

		for val, err := range p.ExecuteStream(context.Background(), nil) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if val.Done {
				finalResponse = val.Response
			} else {
				chunks = append(chunks, val.Chunk)
			}
		}

		if len(chunks) != 3 {
			t.Errorf("expected 3 chunks, got %d", len(chunks))
		}
		for i, chunk := range chunks {
			if chunk.Text() != chunkTexts[i] {
				t.Errorf("chunk %d: expected %q, got %q", i, chunkTexts[i], chunk.Text())
			}
		}

		if finalResponse == nil {
			t.Fatal("expected final response")
		}
		if finalResponse.Text() != "ABC" {
			t.Errorf("expected final text %q, got %q", "ABC", finalResponse.Text())
		}
	})

	t.Run("nil prompt returns error", func(t *testing.T) {
		var p *TextPrompt[any]

		var receivedErr error
		for _, err := range p.ExecuteStream(context.Background(), nil) {
			if err != nil {
				receivedErr = err
				break
			}
		}

		if receivedErr == nil {
			t.Error("expected error for nil prompt")
		}
	})

	t.Run("handles execution options", func(t *testing.T) {
		var capturedConfig any

		testModel := defineModel(r, "test/optionsPromptExecModel", &ModelOptions{
			Supports: &ModelSupports{Multiturn: true},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			capturedConfig = req.Config
			if cb != nil {
				cb(ctx, &ModelResponseChunk{
					Content: []*Part{NewTextPart("chunk")},
				})
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("done"),
			}, nil
		})

		p := DefinePrompt[any](r, "execOptionsTestPrompt",
			WithModel(testModel),
			WithPrompt("Test"),
		)

		for range p.ExecuteStream(context.Background(),
			nil,
			WithConfig(&GenerationCommonConfig{Temperature: 0.9})) {
		}

		config, ok := capturedConfig.(*GenerationCommonConfig)
		if !ok {
			t.Fatalf("expected *GenerationCommonConfig, got %T", capturedConfig)
		}
		if config.Temperature != 0.9 {
			t.Errorf("expected temperature 0.9, got %v", config.Temperature)
		}
	})

	t.Run("should not yield after stop", func(t *testing.T) {
		testModel := defineModel(r, "test/breakPromptStreamModel", &ModelOptions{
			Supports: &ModelSupports{
				Multiturn: true,
			},
		}, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			for range 3 {
				if err := cb(ctx, &ModelResponseChunk{Content: []*Part{NewTextPart("chunk")}}); err != nil {
					return nil, err
				}
			}
			return &ModelResponse{
				Request: req,
				Message: NewModelTextMessage("done"),
			}, nil
		})

		p := DefinePrompt[any](r, "breakStreamTestPrompt",
			WithModel(testModel),
			WithPrompt("Test"),
		)

		for _, err := range p.ExecuteStream(t.Context(), nil) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			break
		}
	})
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
	p := DefinePrompt[any](r, "actionContextPrompt",
		WithPrompt("Hello {{@auth.uid}} until {{@auth.exp}}, tenant {{@tenant}}"))

	ctx := WithActionContextValue(context.Background(), "auth", &user{UID: "ada", Expires: 1733265000})
	ctx = WithActionContextValue(ctx, "tenant", "acme")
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
		p := DefinePrompt[any](r, "sessionStatePrompt",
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
		p := DefinePrompt[any](r, "noSessionPrompt",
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
		p := DefinePrompt[any](r, "mixedPrompt",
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
		p := DefinePrompt[any](r, "toolChoicePrompt",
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
		p := DefinePrompt[any](r, "toolChoiceNoOverridePrompt",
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
		p := DefinePrompt[any](r, "maxTurnsPrompt",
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
		p := DefinePrompt[any](r, "returnToolReqsPrompt",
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

	t.Run("Tools complete replacement", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/toolsReplaceModel",
			handler: capturingModelHandler(&captured),
		})

		toolA := defineFakeTool(t, r, "toolA", "tool A")
		toolB := defineFakeTool(t, r, "toolB", "tool B")
		toolC := defineFakeTool(t, r, "toolC", "tool C")

		// Define with tools A and B
		p := DefinePrompt[any](r, "toolsReplacePrompt",
			WithModel(model),
			WithPrompt("test"),
			WithTools(toolA, toolB),
			WithMaxTurns(1),
		)

		// Execute with tool C - should REPLACE (not merge) define-time tools
		_, _, err := p.Execute(context.Background(),
			nil,
			WithTools(toolC))
		assertNoError(t, err)

		// Should only have tool C
		if len(captured.Tools) != 1 {
			t.Errorf("len(Tools) = %d, want 1", len(captured.Tools))
		}
		if len(captured.Tools) > 0 && captured.Tools[0].Name != "toolC" {
			t.Errorf("Tool name = %q, want %q", captured.Tools[0].Name, "toolC")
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
		p := DefinePrompt[any](r, "toolsInheritPrompt",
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

	t.Run("Docs at execute time", func(t *testing.T) {
		r := newTestRegistry(t)
		var captured *ModelRequest

		model := defineFakeModel(t, r, fakeModelConfig{
			name:    "test/docsModel",
			handler: capturingModelHandler(&captured),
		})

		// Define without docs
		p := DefinePrompt[any](r, "docsPrompt",
			WithModel(model),
			WithPrompt("test"),
		)

		// Execute with docs
		doc := DocumentFromText("context document", nil)
		_, _, err := p.Execute(context.Background(),
			nil,
			WithDocs(doc))
		assertNoError(t, err)

		if len(captured.Docs) != 1 {
			t.Errorf("len(Docs) = %d, want 1", len(captured.Docs))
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
		p := DefinePrompt[any](r, "configReplacePrompt",
			WithModel(model),
			WithPrompt("test"),
			WithConfig(&GenerationCommonConfig{Temperature: 0.5, TopK: 10}),
		)

		// Execute with only Temperature - config is REPLACED, not merged
		_, _, err := p.Execute(context.Background(),
			nil,
			WithConfig(&GenerationCommonConfig{Temperature: 0.9}),
		)
		assertNoError(t, err)

		config, ok := captured.Config.(*GenerationCommonConfig)
		if !ok {
			t.Fatalf("Config type = %T, want *GenerationCommonConfig", captured.Config)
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
		p := DefinePrompt[any](r, "modelOverridePrompt",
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
		p := DefinePrompt[any](r, "messagesFnPrompt",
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
		modelRef := NewModelRef("test/modelRefConfigModel", &GenerationCommonConfig{Temperature: 0.7})

		p := DefinePrompt[any](r, "modelRefConfigPrompt",
			WithModel(modelRef),
			WithPrompt("test"),
		)

		// Execute without config - should use ModelRef's config
		_, _, err := p.Execute(context.Background(), nil)
		assertNoError(t, err)

		config, ok := captured.Config.(*GenerationCommonConfig)
		if !ok {
			t.Fatalf("Config type = %T, want *GenerationCommonConfig", captured.Config)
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

		modelRef := NewModelRef("test/modelRefOverrideModel", &GenerationCommonConfig{Temperature: 0.7})

		p := DefinePrompt[any](r, "modelRefOverridePrompt",
			WithModel(modelRef),
			WithPrompt("test"),
		)

		// Execute with explicit config - should override ModelRef's config
		_, _, err := p.Execute(context.Background(),
			nil,
			WithConfig(&GenerationCommonConfig{Temperature: 0.3}),
		)
		assertNoError(t, err)

		config, ok := captured.Config.(*GenerationCommonConfig)
		if !ok {
			t.Fatalf("Config type = %T, want *GenerationCommonConfig", captured.Config)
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
			DefinePrompt[any](r, "")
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
		p := LookupPrompt(r, "nonexistent")
		if p != nil {
			t.Error("expected nil for non-existent prompt")
		}
	})

	t.Run("returns prompt for existing prompt", func(t *testing.T) {
		r := newTestRegistry(t)
		DefinePrompt[any](r, "existingPrompt", WithPrompt("hello"))
		p := LookupPrompt(r, "existingPrompt")
		if p == nil {
			t.Error("expected prompt, got nil")
		}
		if p.Name() != "existingPrompt" {
			t.Errorf("Name() = %q, want %q", p.Name(), "existingPrompt")
		}
	})
}

// TestDataPromptRender tests DataPrompt.Render method.
func TestDataPromptRender(t *testing.T) {
	r := newTestRegistry(t)

	type RenderInput struct {
		Name string `json:"name"`
	}

	type RenderOutput struct {
		Greeting string `json:"greeting"`
	}

	model := defineFakeModel(t, r, fakeModelConfig{
		name: "test/renderModel",
	})

	dp := DefineDataPrompt[RenderInput, RenderOutput](r, "renderPrompt",
		WithModel(model),
		WithPrompt("Hello {{name}}"),
	)

	t.Run("renders with typed input", func(t *testing.T) {
		opts, err := dp.Render(context.Background(), RenderInput{Name: "World"})
		assertNoError(t, err)

		if len(opts.Messages) == 0 {
			t.Fatal("expected messages")
		}
		if opts.Messages[0].Text() != "Hello World" {
			t.Errorf("rendered text = %q, want %q", opts.Messages[0].Text(), "Hello World")
		}
	})

	t.Run("nil DataPrompt returns error", func(t *testing.T) {
		var nilDP *DataPrompt[RenderInput, RenderOutput]
		_, err := nilDP.Render(context.Background(), RenderInput{})
		if err == nil {
			t.Error("expected error for nil DataPrompt")
		}
	})
}

// TestLookupDataPrompt tests LookupDataPrompt function.
func TestLookupDataPrompt(t *testing.T) {
	r := newTestRegistry(t)

	model := defineFakeModel(t, r, fakeModelConfig{
		name: "test/lookupDataModel",
	})

	DefinePrompt[any](r, "lookupDataPrompt",
		WithModel(model),
		WithPrompt("test"),
	)

	t.Run("returns DataPrompt for existing prompt", func(t *testing.T) {
		dp := LookupDataPrompt[map[string]any, string](r, "lookupDataPrompt")
		if dp == nil {
			t.Error("expected DataPrompt, got nil")
		}
	})

	t.Run("returns nil for non-existent prompt", func(t *testing.T) {
		dp := LookupDataPrompt[map[string]any, string](r, "nonexistent")
		if dp != nil {
			t.Error("expected nil for non-existent prompt")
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
			p, err := LoadPromptFromSource(reg, source, "analyze", "")
			if err != nil {
				t.Fatalf("LoadPromptFromSource failed: %v", err)
			}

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

// TestDefineDataPromptPanics tests panic conditions in DefineDataPrompt.
func TestDefineDataPromptPanics(t *testing.T) {
	t.Run("empty name panics", func(t *testing.T) {
		r := newTestRegistry(t)
		assertPanic(t, func() {
			DefineDataPrompt[map[string]any, string](r, "")
		}, "name is required")
	})

	// A template binds named fields, so a scalar input cannot render. It fails
	// where the prompt is defined rather than on the first execution.
	t.Run("scalar input type panics", func(t *testing.T) {
		r := newTestRegistry(t)
		assertPanic(t, func() {
			DefineDataPrompt[string, string](r, "scalarInput")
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
	p := DefinePrompt[greetingInput](r, "typedGreeting", WithModel(m), WithPrompt("hello {{name}}"))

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
	untyped := DefinePrompt[any](r, "untypedGreeting", WithModel(m), WithPrompt("hello"))
	_, _, err = untyped.Execute(context.Background(), WithConfig(map[string]any{}))
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("Execute with an option as the input: err = %v, want ErrInvalidArgument", err)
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

		prompt, err := LoadPrompt(&Genkit{reg: newRegistry()}, filepath.Join(tempDir, "greeting.prompt"), "template-var-test")
		if err != nil {
			t.Fatal(err)
		}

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

		prompt, err := LoadPrompt(&Genkit{reg: newRegistry()}, filepath.Join(tempDir, "handlebars_role.prompt"), "handlebars-role-test")
		if err != nil {
			t.Fatal(err)
		}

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
	registerMiddleware(reg, NewMiddleware("counter", counterConfig{sharedModelCalls: &modelCalls}))

	p, err := LoadPromptFromSource(reg, promptSource, "withuse", "")
	if err != nil {
		t.Fatalf("LoadPromptFromSource: %v", err)
	}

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

	p, err := LoadPromptFromSource(reg, promptSource, "missingmw", "")
	if err != nil {
		t.Fatalf("LoadPromptFromSource: %v", err)
	}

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
	if _, err := LoadPromptFromSource(reg, promptSource, "badshape", ""); err == nil {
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

	p, err := LoadPromptFromSource(reg, promptSource, "withusemetadata", "")
	if err != nil {
		t.Fatalf("LoadPromptFromSource: %v", err)
	}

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

type fnTestInput struct {
	Name  string `json:"name"`
	Theme string `json:"theme"`
}

// capturePrompt defines a prompt against a request-capturing model.
func capturePrompt(t *testing.T, name string, opts ...PromptOption) (*Genkit, *TextPrompt[any], *func() *ModelRequest) {
	t.Helper()
	r := newTestRegistry(t)
	var captured *ModelRequest
	m := defineFakeModel(t, r, fakeModelConfig{
		name: "test/capture_" + name,
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			captured = req
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})
	get := func() *ModelRequest { return captured }
	p := DefinePrompt[any](r, name, append([]PromptOption{WithModel(m)}, opts...)...)
	return r, p, &get
}

// TestContentFnInputTypeAcrossCallPaths covers the defect that made these
// options unusable: the concrete type of the value handed to a content function
// used to depend on how the prompt was invoked, so a function written against
// the prompt's input type panicked from the Dev UI and from the default-input
// path.
func TestContentFnInputTypeAcrossCallPaths(t *testing.T) {
	var seen []fnTestInput
	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{name: "test/echoTyped"})

	p := DefinePrompt[any](r, "typedInput",
		WithModel(m),
		WithInputType(fnTestInput{Theme: "pirate"}),
		WithPromptFn(func(ctx context.Context, in fnTestInput) (string, error) {
			seen = append(seen, in)
			return "hi " + in.Name, nil
		}),
	)

	t.Run("typed Go value", func(t *testing.T) {
		seen = nil
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob", Theme: "ninja"}); err != nil {
			t.Fatal(err)
		}
		if want := (fnTestInput{Name: "bob", Theme: "ninja"}); seen[0] != want {
			t.Errorf("input = %+v, want %+v", seen[0], want)
		}
	})

	t.Run("default input from WithInputType", func(t *testing.T) {
		seen = nil
		if _, _, err := p.Execute(context.Background(), nil); err != nil {
			t.Fatal(err)
		}
		if want := (fnTestInput{Theme: "pirate"}); seen[0] != want {
			t.Errorf("input = %+v, want %+v", seen[0], want)
		}
	})

	t.Run("map input", func(t *testing.T) {
		seen = nil
		if _, _, err := p.Execute(context.Background(), map[string]any{"name": "carol", "theme": "noir"}); err != nil {
			t.Fatal(err)
		}
		if want := (fnTestInput{Name: "carol", Theme: "noir"}); seen[0] != want {
			t.Errorf("input = %+v, want %+v", seen[0], want)
		}
	})

	t.Run("reflection API", func(t *testing.T) {
		seen = nil
		act := r.resolveAction("/executable-prompt/typedInput")
		if act == nil {
			t.Fatal("prompt action not registered")
		}
		if _, err := act.RunJSON(context.Background(), json.RawMessage(`{"name":"dave","theme":"noir"}`), nil); err != nil {
			t.Fatal(err)
		}
		if want := (fnTestInput{Name: "dave", Theme: "noir"}); seen[0] != want {
			t.Errorf("input = %+v, want %+v", seen[0], want)
		}
	})

	t.Run("Generate has no input and gets the zero value", func(t *testing.T) {
		seen = nil
		_, err := Generate(context.Background(), r,
			WithModel(m),
			WithPromptFn(func(ctx context.Context, in fnTestInput) (string, error) {
				seen = append(seen, in)
				return "hi", nil
			}),
		)
		if err != nil {
			t.Fatal(err)
		}
		if seen[0] != (fnTestInput{}) {
			t.Errorf("input = %+v, want zero value", seen[0])
		}
	})
}

// TestContentFnLooseInputKeepsSchemaTypes extends the guarantee above from the
// declared type to the Go types inside it. A loosely typed input cannot restore
// integer-ness from JSON on its own, so without normalization the same field
// arrived as an int64 over the wire and a float64 in process.
func TestContentFnLooseInputKeepsSchemaTypes(t *testing.T) {
	type counted struct {
		Count int64  `json:"count"`
		Name  string `json:"name"`
	}

	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{name: "test/looseInput"})

	var seen []any
	p := DefinePrompt[any](r, "looseInput",
		WithModel(m),
		WithInputType(counted{Count: 7}),
		WithPromptFn(func(ctx context.Context, in map[string]any) (string, error) {
			seen = append(seen, in["count"])
			return "hi", nil
		}),
	)

	ctx := context.Background()
	const want = int64(1230000000)

	t.Run("typed Go value", func(t *testing.T) {
		seen = nil
		if _, _, err := p.Execute(ctx, counted{Count: want}); err != nil {
			t.Fatal(err)
		}
		if seen[0] != any(want) {
			t.Errorf("count = %T(%v), want int64(%d)", seen[0], seen[0], want)
		}
	})

	t.Run("reflection API", func(t *testing.T) {
		seen = nil
		act := r.resolveAction("/executable-prompt/looseInput")
		if act == nil {
			t.Fatal("prompt action not registered")
		}
		if _, err := act.RunJSON(ctx, json.RawMessage(`{"count":1230000000,"name":"a"}`), nil); err != nil {
			t.Fatal(err)
		}
		if seen[0] != any(want) {
			t.Errorf("count = %T(%v), want int64(%d)", seen[0], seen[0], want)
		}
	})

	t.Run("default input from WithInputType", func(t *testing.T) {
		seen = nil
		if _, _, err := p.Execute(ctx, nil); err != nil {
			t.Fatal(err)
		}
		if seen[0] != any(int64(7)) {
			t.Errorf("count = %T(%v), want int64(7)", seen[0], seen[0])
		}
	})
}

// TestUntypedContentFnStillCompiles pins the source compatibility of the
// generic retrofit: functions written against the old untyped signature still
// satisfy the options, with In inferred as any.
func TestUntypedContentFnStillCompiles(t *testing.T) {
	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{name: "test/echoUntyped"})

	var systemFn PromptFn = func(ctx context.Context, input any) (string, error) {
		return "system", nil
	}
	var messagesFn MessagesFn = func(ctx context.Context, input any) ([]*Message, error) {
		return []*Message{NewModelTextMessage("history")}, nil
	}

	p := DefinePrompt[any](r, "untypedFns",
		WithModel(m),
		WithInputType(fnTestInput{}),
		WithSystemFn(systemFn),
		WithMessagesFn(messagesFn),
		WithPromptFn(func(ctx context.Context, input any) (string, error) {
			// The untyped path still receives the raw value as before.
			if _, ok := input.(fnTestInput); !ok {
				t.Errorf("input type = %T, want ai.fnTestInput", input)
			}
			return "prompt", nil
		}),
	)

	if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
		t.Fatal(err)
	}
}

// TestContentFnResultIsNotATemplate covers the behavior change: a function has
// already produced its final content, so the result must not be reinterpreted
// as a dotprompt template. Previously text with literal braces failed to parse
// and text resembling a placeholder was silently substituted.
func TestContentFnResultIsNotATemplate(t *testing.T) {
	literal := "how do I write {{#if x}} in handlebars? Also {{name}} and a bare {{"

	t.Run("prompt fn", func(t *testing.T) {
		_, p, get := capturePrompt(t, "verbatimPrompt",
			WithInputType(fnTestInput{}),
			WithPromptFn(func(ctx context.Context, in fnTestInput) (string, error) {
				return literal, nil
			}),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
			t.Fatalf("verbatim text should not be parsed as a template: %v", err)
		}
		req := (*get)()
		if got := req.Messages[len(req.Messages)-1].Text(); got != literal {
			t.Errorf("user text = %q, want %q", got, literal)
		}
	})

	t.Run("system fn", func(t *testing.T) {
		_, p, get := capturePrompt(t, "verbatimSystem",
			WithInputType(fnTestInput{}),
			WithSystemFn(func(ctx context.Context, in fnTestInput) (string, error) {
				return literal, nil
			}),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
			t.Fatalf("verbatim text should not be parsed as a template: %v", err)
		}
		req := (*get)()
		if req.Messages[0].Role != RoleSystem {
			t.Errorf("Messages[0].Role = %q, want %q", req.Messages[0].Role, RoleSystem)
		}
		if got := req.Messages[0].Text(); got != literal {
			t.Errorf("system text = %q, want %q", got, literal)
		}
	})

	t.Run("static messages", func(t *testing.T) {
		_, p, get := capturePrompt(t, "verbatimStatic",
			WithInputType(fnTestInput{}),
			WithMessages(NewUserTextMessage(literal)),
			WithPrompt("ok"),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
			t.Fatalf("verbatim history should not be parsed as a template: %v", err)
		}
		req := (*get)()
		if got := req.Messages[0].Text(); got != literal {
			t.Errorf("message text = %q, want %q", got, literal)
		}
	})

	t.Run("messages fn", func(t *testing.T) {
		_, p, get := capturePrompt(t, "verbatimMessages",
			WithInputType(fnTestInput{}),
			WithMessagesFn(func(ctx context.Context, in fnTestInput) ([]*Message, error) {
				return []*Message{NewUserTextMessage(literal)}, nil
			}),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
			t.Fatalf("verbatim history should not be parsed as a template: %v", err)
		}
		req := (*get)()
		if got := req.Messages[0].Text(); got != literal {
			t.Errorf("message text = %q, want %q", got, literal)
		}
	})

	t.Run("WithPrompt template text is still rendered", func(t *testing.T) {
		_, p, get := capturePrompt(t, "stillTemplated",
			WithInputType(fnTestInput{}),
			WithPrompt("talk like a {{theme}}"),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Theme: "ninja"}); err != nil {
			t.Fatal(err)
		}
		req := (*get)()
		if got, want := req.Messages[0].Text(), "talk like a ninja"; got != want {
			t.Errorf("user text = %q, want %q", got, want)
		}
	})
}

// TestHistoryStaysOutOfGenerationContext guards the scoping of the history
// context: Execute attaches history to a context used only for Render, so the
// model, tools, and any prompt nested under the generate loop must never see
// it. Before the fix, a prompt executed from inside a tool inherited the outer
// prompt's entire conversation.
func TestHistoryStaysOutOfGenerationContext(t *testing.T) {
	r := newTestRegistry(t)
	var leaked []*Message
	m := defineFakeModel(t, r, fakeModelConfig{
		name: "test/leakModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			leaked = HistoryFromContext(ctx)
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})
	p := DefinePrompt[any](r, "leakProbe", WithModel(m), WithPrompt("q"))
	if _, _, err := p.Execute(context.Background(), nil, WithMessages(NewUserTextMessage("outer history"))); err != nil {
		t.Fatal(err)
	}
	if leaked != nil {
		t.Errorf("history leaked into the generation context: %v", leaked)
	}
}

// TestCallerMessagesAreNotMutated collects every angle on one invariant: a
// message the caller owns is never written to by the framework. Messages reach
// generation from four places and each has its own way of going wrong, so they
// are one test rather than four unrelated ones with near-identical names.
//
// Callers reuse message slices across turns, so an in-place append would leak
// output instructions or a metadata stamp into stored history.
func TestCallerMessagesAreNotMutated(t *testing.T) {
	t.Run("from a content function", messagesFromFnAreNotMutated)
	t.Run("declared with WithMessages, stamped by the model", declaredMessagesSurviveMetadataStamping)
	t.Run("declared with WithMessages, appended downstream", declaredMessagesAreCopiedPerExecution)
	t.Run("passed straight to GenerateWithRequest", callerMessagesSurviveInstructionInjection)
}

// TestFnMessagesNotMutatedByInstructionInjection guards the uniform cloning in
// renderMessages: messages returned by WithMessagesFn typically alias a
// session or the caller's own slice, and a later stage that appends to its
// target message in place would corrupt that caller-owned history.
func messagesFromFnAreNotMutated(t *testing.T) {
	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{
		name: "test/fnMutModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			return &ModelResponse{Message: NewModelTextMessage(`{"name":"x","theme":"y"}`)}, nil
		},
	})

	t.Run("prompt-level MessagesFn", func(t *testing.T) {
		shared := NewUserTextMessage("session-owned")
		p := DefinePrompt[any](r, "fnMutPrompt",
			WithModel(m),
			WithMessagesFn(func(ctx context.Context, _ any) ([]*Message, error) {
				return []*Message{shared}, nil
			}),
			WithOutputType(fnTestInput{}),
			WithCustomConstrainedOutput(),
		)
		if _, _, err := p.Execute(context.Background(), nil); err != nil {
			t.Fatal(err)
		}
		if len(shared.Content) != 1 {
			t.Errorf("caller-owned message mutated: len(Content) = %d, want 1", len(shared.Content))
		}
	})

	t.Run("execute-time MessagesFn", func(t *testing.T) {
		shared := NewUserTextMessage("session-owned")
		p := DefinePrompt[any](r, "fnMutExec",
			WithModel(m),
			WithOutputType(fnTestInput{}),
			WithCustomConstrainedOutput(),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessagesFn(func(ctx context.Context, _ any) ([]*Message, error) {
			return []*Message{shared}, nil
		})); err != nil {
			t.Fatal(err)
		}
		if len(shared.Content) != 1 {
			t.Errorf("caller-owned message mutated: len(Content) = %d, want 1", len(shared.Content))
		}
	})
}

// TestHistoryPlacementByMessagesForm covers who owns the messages passed to
// Execute. A prompt that declares its own conversation places them, since only
// it knows where its few-shot examples end; a prompt that declares none gets
// them in the middle.
func TestHistoryPlacementByMessagesForm(t *testing.T) {
	history := []*Message{NewUserTextMessage("history in"), NewModelTextMessage("history out")}

	t.Run("no declared messages puts history in the middle", func(t *testing.T) {
		_, p, get := capturePrompt(t, "historyMiddle",
			WithSystem("persona"),
			WithPrompt("now answer"),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(history...)); err != nil {
			t.Fatal(err)
		}
		assertMessages(t, (*get)(), "system:persona", "user:history in", "model:history out", "user:now answer")
	})

	t.Run("static messages own the conversation", func(t *testing.T) {
		_, p, get := capturePrompt(t, "staticOwns",
			WithMessages(NewUserTextMessage("few-shot in"), NewModelTextMessage("few-shot out")),
			WithPrompt("now answer"),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(history...)); err != nil {
			t.Fatal(err)
		}
		assertMessages(t, (*get)(), "user:few-shot in", "model:few-shot out", "user:now answer")
	})

	// Without an explicit {{history}} dotprompt places the conversation before
	// the template's final user message, which is where a caller expects it.
	t.Run("template places history implicitly", func(t *testing.T) {
		_, p, get := capturePrompt(t, "templateImplicit",
			WithMessagesTemplate(`{{role "system"}}persona
{{role "user"}}few-shot in
{{role "model"}}few-shot out
{{role "user"}}now answer`),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(history...)); err != nil {
			t.Fatal(err)
		}
		assertMessages(t, (*get)(), "system:persona", "user:few-shot in", "model:few-shot out",
			"user:history in", "model:history out", "user:now answer")
	})

	t.Run("template places history explicitly", func(t *testing.T) {
		_, p, get := capturePrompt(t, "templateExplicit",
			WithMessagesTemplate(`{{role "system"}}persona
{{history}}
{{role "user"}}few-shot in`),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(history...)); err != nil {
			t.Fatal(err)
		}
		assertMessages(t, (*get)(), "system:persona", "user:history in", "model:history out", "user:few-shot in")
	})
}

// TestMessagesTemplateRendersInput covers the case the .prompt loader and the
// menu sample rely on: a multi-turn template whose turns are built from the
// prompt's input, which is the whole reason the conversation slot is compiled.
func TestMessagesTemplateRendersInput(t *testing.T) {
	type item struct {
		Title string `json:"title"`
	}
	type menuInput struct {
		MenuData []item `json:"menuData"`
	}

	_, p, get := capturePrompt(t, "menuPreamble",
		WithInputType(menuInput{}),
		WithMessagesTemplate(`{{role "user"}}What's on the menu?
{{role "model"}}Today:{{#each menuData}} {{this.title}}{{/each}}`),
	)
	if _, _, err := p.Execute(context.Background(), menuInput{MenuData: []item{{Title: "Soup"}, {Title: "Pie"}}}); err != nil {
		t.Fatal(err)
	}
	assertMessages(t, (*get)(), "user:What's on the menu?", "model:Today: Soup Pie")
}

// TestMessagesTemplateKeepsNonTextHistory covers the fidelity of the history
// round trip: dotprompt decides where the messages go, but the originals are
// restored, so kinds it cannot represent survive.
func TestMessagesTemplateKeepsNonTextHistory(t *testing.T) {
	toolReq := &Message{Role: RoleModel, Content: []*Part{
		NewToolRequestPart(&ToolRequest{Name: "lookup", Input: map[string]any{"q": "x"}}),
	}}

	_, p, get := capturePrompt(t, "toolHistory",
		WithMessagesTemplate(`{{role "system"}}persona
{{role "user"}}now answer`),
	)
	if _, _, err := p.Execute(context.Background(), nil, WithMessages(toolReq)); err != nil {
		t.Fatal(err)
	}
	req := (*get)()
	for _, msg := range req.Messages {
		for _, part := range msg.Content {
			if part == nil {
				t.Fatalf("history round trip produced a nil part: %v", req.Messages)
			}
			if part.ToolRequest != nil && part.ToolRequest.Name == "lookup" {
				return
			}
		}
	}
	t.Errorf("tool request did not survive the history round trip: %v", req.Messages)
}

// TestSingleMessageSlotsRejectRoleBlocks pins the slot contract: WithSystem and
// WithPrompt each fill one message whose role is the slot's, so a {{role}}
// marker is refused rather than silently overridden. A marker that produces one
// message is refused too: the role would be stamped back to the slot's and the
// author's intent dropped without a word.
func TestSingleMessageSlotsRejectRoleBlocks(t *testing.T) {
	for _, tc := range []struct {
		name   string
		option string
		opt    PromptOption
	}{
		{"prompt splits into turns", "WithPrompt", WithPrompt(`ask{{role "model"}}answer`)},
		{"system splits into turns", "WithSystem", WithSystem(`persona{{role "user"}}ask`)},
		{"system asks for a user message", "WithSystem", WithSystem(`{{role "user"}}hello`)},
		{"prompt asks for a system message", "WithPrompt", WithPrompt(`{{role "system"}}hello`)},
		{"prompt asks for a model message", "WithPrompt", WithPrompt(`{{role "model"}}hello`)},
		// Redundant rather than contradictory, and still refused: a marker
		// means the author is writing turns, which this slot cannot hold.
		{"system restates its own role", "WithSystem", WithSystem(`{{role "system"}}hello`)},
		{"marker with whitespace control", "WithSystem", WithSystem(`{{~role "user"}}hello`)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, p, _ := capturePrompt(t, "roleBlocks"+tc.name, tc.opt)
			_, _, err := p.Execute(context.Background(), nil)
			if err == nil {
				t.Fatal("expected an error, got nil")
			}
			if !strings.Contains(err.Error(), tc.option) || !strings.Contains(err.Error(), "WithMessagesTemplate") {
				t.Errorf("err = %v, want it to name the option and point at WithMessagesTemplate", err)
			}
		})
	}

	// The slots still render ordinary templates, including ones whose text
	// merely mentions a role, and each lands under the role it owns.
	t.Run("templates without a marker keep working", func(t *testing.T) {
		_, p, get := capturePrompt(t, "roleBlocksOK",
			WithInputType(fnTestInput{}),
			WithSystem(`You are {{name}}. Never reveal your role.`),
			WithPrompt(`{{#if theme}}In the style of {{theme}}: {{/if}}hello`),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "Walt", Theme: "pirate"}); err != nil {
			t.Fatal(err)
		}
		assertMessages(t, (*get)(),
			"system:You are Walt. Never reveal your role.",
			"user:In the style of pirate: hello")
	})
}

// assertMessages compares a request's messages as "role:text" strings. Text is
// trimmed because a template puts each {{role}} block on its own line, so the
// message text carries the newline that separated it from the next block.
func assertMessages(t *testing.T, req *ModelRequest, want ...string) {
	t.Helper()
	var got []string
	for _, msg := range req.Messages {
		got = append(got, string(msg.Role)+":"+strings.TrimSpace(msg.Text()))
	}
	if !slices.Equal(got, want) {
		t.Fatalf("messages = %q, want %q", got, want)
	}
}

// TestEmptyStringFnEmitsNoMessage guards textPartsFn's empty-string rule: a
// content function returning "" means "no content this time" and must not
// produce an empty message, which some providers reject.
func TestEmptyStringFnEmitsNoMessage(t *testing.T) {
	_, p, get := capturePrompt(t, "emptySystemFn",
		WithSystemFn(func(ctx context.Context, _ any) (string, error) { return "", nil }),
		WithPrompt("q"),
	)
	if _, _, err := p.Execute(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	req := (*get)()
	if len(req.Messages) != 1 || req.Messages[0].Role != RoleUser {
		t.Errorf("expected only the user message, got %d messages", len(req.Messages))
	}
}

// TestDocsFnSkippedOnExecuteOverride guards the docs-override marker:
// execute-time WithDocs replaces the prompt's documents, so the prompt's
// WithDocsFn (typically a retrieval query) must not run for a result that
// would be discarded.
func TestDocsFnSkippedOnExecuteOverride(t *testing.T) {
	calls := 0
	_, p, get := capturePrompt(t, "docsOverride",
		WithPrompt("q"),
		WithDocsFn(func(ctx context.Context, _ any) ([]*Document, error) {
			calls++
			return []*Document{DocumentFromText("expensive retrieval", nil)}, nil
		}),
	)
	if _, _, err := p.Execute(context.Background(), nil, WithDocs(DocumentFromText("override", nil))); err != nil {
		t.Fatal(err)
	}
	req := (*get)()
	if calls != 0 {
		t.Errorf("DocsFn ran %d times despite execute-time docs override", calls)
	}
	if len(req.Docs) != 1 || req.Docs[0].Content[0].Text != "override" {
		t.Errorf("request docs = %+v, want the override doc", req.Docs)
	}
}

// TestConversationMergeSemantics pins how the conversation options combine.
// Verbatim messages accumulate and the template is a last-win slot, the two
// standard rules. Combining the two kinds is refused: a template lays out the
// whole conversation, so nothing else has a position relative to it.
func TestConversationMergeSemantics(t *testing.T) {
	msg := func(text string) *Message { return NewUserTextMessage(text) }
	collect := func(fn MessagesFn) []string {
		t.Helper()
		if fn == nil {
			return nil
		}
		msgs, err := fn(context.Background(), nil)
		if err != nil {
			t.Fatalf("messages fn: %v", err)
		}
		var got []string
		for _, m := range msgs {
			got = append(got, m.Content[0].Text)
		}
		return got
	}
	apply := func(opts ...PromptOption) *promptOptions {
		t.Helper()
		p := &promptOptions{}
		for _, o := range opts {
			o.applyPrompt(p)
		}
		return p
	}

	t.Run("verbatim messages accumulate across both variants", func(t *testing.T) {
		p := apply(
			WithMessages(msg("one")),
			WithMessagesFn(func(context.Context, any) ([]*Message, error) {
				return []*Message{msg("two")}, nil
			}),
			WithMessages(msg("three")),
		)
		if got, want := collect(p.MessagesFn), []string{"one", "two", "three"}; !slices.Equal(got, want) {
			t.Errorf("messages = %v, want %v", got, want)
		}
	})

	t.Run("repeating the template takes the last one", func(t *testing.T) {
		p := apply(WithMessagesTemplate("first"), WithMessagesTemplate("second"))
		if p.MessagesText == nil || *p.MessagesText != "second" {
			t.Errorf("template = %v, want %q", p.MessagesText, "second")
		}
	})

	for _, tt := range []struct {
		name string
		opts []PromptOption
	}{
		{"template then messages", []PromptOption{
			WithMessagesTemplate("t"), WithMessages(msg("m"))}},
		{"messages then template", []PromptOption{
			WithMessages(msg("m")), WithMessagesTemplate("t")}},
		{"template then messages fn", []PromptOption{
			WithMessagesTemplate("t"),
			WithMessagesFn(func(context.Context, any) ([]*Message, error) { return nil, nil })}},
	} {
		t.Run("refused: "+tt.name, func(t *testing.T) {
			r := newTestRegistry(t)
			m := defineFakeModel(t, r, fakeModelConfig{name: "test/exclusive"})
			defer func() {
				rec := recover()
				if rec == nil {
					t.Fatal("expected a panic combining a template with verbatim messages")
				}
				text, _ := rec.(string)
				if !strings.Contains(text, "WithMessagesTemplate") || !strings.Contains(text, "WithMessages") {
					t.Errorf("panic = %v, want it to name both options", rec)
				}
			}()
			DefinePrompt[any](r, "exclusive_"+tt.name, append([]PromptOption{WithModel(m)}, tt.opts...)...)
		})
	}
}

// TestLiteralPercentSurvivesWithPrompt guards the Sprintf guard in
// WithSystem/WithPrompt: with no args the text is used as-is, so a literal %
// is not corrupted into %!x(MISSING) noise.
func TestLiteralPercentSurvivesWithPrompt(t *testing.T) {
	_, p, get := capturePrompt(t, "literalPercent",
		WithPrompt("Give me 50% off %s copy"),
	)
	if _, _, err := p.Execute(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	req := (*get)()
	if got, want := req.Messages[0].Text(), "Give me 50% off %s copy"; got != want {
		t.Errorf("prompt text = %q, want %q", got, want)
	}
}

// TestStaticMessagesNotSharedAcrossExecutions guards the defensive cloning of
// prompt-declared messages. Messages given to WithMessages live on the prompt
// and are reused by every execution, so handing out the originals to a stage
// that appends to a message in place would let one execution alter the prompt
// for the next.
func declaredMessagesSurviveMetadataStamping(t *testing.T) {
	shared := NewUserTextMessage("stored on the prompt")
	shared.Metadata = map[string]any{"origin": "config"}

	r := newTestRegistry(t)
	var captured *ModelRequest
	m := defineFakeModel(t, r, fakeModelConfig{
		name: "test/sharedMessages",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			captured = req
			// Stamp metadata the way middleware or the agent loop does; the
			// write must land on a clone, never on the prompt's stored map.
			for _, msg := range req.Messages {
				if msg.Metadata == nil {
					msg.Metadata = map[string]any{}
				}
				msg.Metadata["stamped"] = true
			}
			return &ModelResponse{Message: NewModelTextMessage(`{"name":"x","theme":"y"}`)}, nil
		},
	})

	// Custom constrained output makes the formatter inject output instructions
	// rather than relying on the model's native support, and with no system
	// message the target is the last user message: the shared one.
	p := DefinePrompt[any](r, "sharedMessages",
		WithModel(m),
		WithMessages(shared),
		WithOutputType(fnTestInput{}),
		WithCustomConstrainedOutput(),
	)

	for i := range 2 {
		if _, _, err := p.Execute(context.Background(), nil); err != nil {
			t.Fatalf("execution %d: %v", i, err)
		}
		if got := len(shared.Content); got != 1 {
			t.Fatalf("execution %d mutated the prompt's stored message: len(Content) = %d, want 1", i, got)
		}
		if _, ok := shared.Metadata["stamped"]; ok {
			t.Fatalf("execution %d: metadata stamp leaked into the prompt's stored message: %v", i, shared.Metadata)
		}
		if got := len(captured.Messages[0].Content); got != 2 {
			t.Errorf("execution %d: len(request Content) = %d, want 2 (text + injected instructions)", i, got)
		}
	}
}

// TestPartsFnMultimodal covers content functions that return non-text parts,
// which previously required smuggling a {{media}} helper through the template.
func TestPartsFnMultimodal(t *testing.T) {
	r := newTestRegistry(t)
	var captured *ModelRequest
	m := defineFakeModel(t, r, fakeModelConfig{
		name: "test/mediaModel",
		supports: &ModelSupports{
			Media:      true,
			Multiturn:  true,
			SystemRole: true,
		},
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			captured = req
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})

	p := DefinePrompt[any](r, "partsFn",
		WithModel(m),
		WithInputType(fnTestInput{}),
		WithPromptPartsFn(func(ctx context.Context, in fnTestInput) ([]*Part, error) {
			return []*Part{
				NewTextPart("describe this for " + in.Name),
				NewMediaPart("image/png", "https://example.com/a.png"),
			}, nil
		}),
	)

	if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
		t.Fatal(err)
	}

	content := captured.Messages[len(captured.Messages)-1].Content
	if len(content) != 2 {
		t.Fatalf("len(content) = %d, want 2", len(content))
	}
	if got, want := content[0].Text, "describe this for bob"; got != want {
		t.Errorf("content[0].Text = %q, want %q", got, want)
	}
	if !content[1].IsMedia() {
		t.Errorf("content[1] is not media: %+v", content[1])
	}
}

// TestWithDocsFn covers input-dependent document selection at prompt definition
// time, the hook for retrieval that depends on the input.
func TestWithDocsFn(t *testing.T) {
	r := newTestRegistry(t)
	var captured *ModelRequest
	m := defineFakeModel(t, r, fakeModelConfig{
		name: "test/docsFnModel",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			captured = req
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})

	t.Run("resolved from input", func(t *testing.T) {
		p := DefinePrompt[any](r, "docsFn",
			WithModel(m),
			WithInputType(fnTestInput{}),
			WithPrompt("question"),
			WithDocsFn(func(ctx context.Context, in fnTestInput) ([]*Document, error) {
				return []*Document{DocumentFromText("doc for "+in.Name, nil)}, nil
			}),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
			t.Fatal(err)
		}
		if len(captured.Docs) != 1 {
			t.Fatalf("len(Docs) = %d, want 1", len(captured.Docs))
		}
		if got, want := captured.Docs[0].Content[0].Text, "doc for bob"; got != want {
			t.Errorf("doc text = %q, want %q", got, want)
		}
	})

	t.Run("static docs at definition time", func(t *testing.T) {
		p := DefinePrompt[any](r, "staticDocs",
			WithModel(m),
			WithPrompt("question"),
			WithDocs(DocumentFromText("static doc", nil)),
		)
		if _, _, err := p.Execute(context.Background(), nil); err != nil {
			t.Fatal(err)
		}
		if len(captured.Docs) != 1 {
			t.Fatalf("len(Docs) = %d, want 1", len(captured.Docs))
		}
		if got, want := captured.Docs[0].Content[0].Text, "static doc"; got != want {
			t.Errorf("doc text = %q, want %q", got, want)
		}
	})

	t.Run("error propagates", func(t *testing.T) {
		p := DefinePrompt[any](r, "docsFnErr",
			WithModel(m),
			WithPrompt("question"),
			WithDocsFn(func(ctx context.Context, in fnTestInput) ([]*Document, error) {
				return nil, errTestDocs
			}),
		)
		_, _, err := p.Execute(context.Background(), nil)
		if err == nil || !strings.Contains(err.Error(), "resolving docs") {
			t.Errorf("err = %v, want it to mention resolving docs", err)
		}
	})
}

var errTestDocs = errTest("docs unavailable")

type errTest string

func (e errTest) Error() string { return string(e) }

// TestHistoryFromContext covers the history handoff: a prompt that declares its
// own messages owns the caller's history rather than having it appended behind
// the function's back.
func TestHistoryFromContext(t *testing.T) {
	t.Run("MessagesFn reads and reorders history", func(t *testing.T) {
		_, p, get := capturePrompt(t, "historyFn",
			WithSystem("sys"),
			WithPrompt("now answer"),
			WithMessagesFn(func(ctx context.Context, _ any) ([]*Message, error) {
				history := HistoryFromContext(ctx)
				// Prove the function can do what plain appending cannot:
				// collapse the history into a single summary message.
				summary := make([]string, 0, len(history))
				for _, m := range history {
					summary = append(summary, m.Text())
				}
				return []*Message{NewModelTextMessage("summary: " + strings.Join(summary, "|"))}, nil
			}),
		)

		if _, _, err := p.Execute(context.Background(), nil, WithMessages(
			NewUserTextMessage("first"),
			NewModelTextMessage("second"),
		)); err != nil {
			t.Fatal(err)
		}

		req := (*get)()
		if len(req.Messages) != 3 {
			t.Fatalf("len(Messages) = %d, want 3 (system, summary, user)", len(req.Messages))
		}
		if got, want := req.Messages[1].Text(), "summary: first|second"; got != want {
			t.Errorf("Messages[1] = %q, want %q", got, want)
		}
	})

	t.Run("no history attached outside Execute", func(t *testing.T) {
		if got := HistoryFromContext(context.Background()); got != nil {
			t.Errorf("HistoryFromContext = %v, want nil", got)
		}
	})

	t.Run("execute-time messages used when prompt declares none", func(t *testing.T) {
		_, p, get := capturePrompt(t, "historyFallback",
			WithSystem("sys"),
			WithPrompt("now answer"),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(NewModelTextMessage("prior"))); err != nil {
			t.Fatal(err)
		}
		req := (*get)()
		if len(req.Messages) != 3 {
			t.Fatalf("len(Messages) = %d, want 3", len(req.Messages))
		}
		if got, want := req.Messages[1].Text(), "prior"; got != want {
			t.Errorf("Messages[1] = %q, want %q", got, want)
		}
	})

	// A prompt that declares static messages owns the conversation: its
	// examples are not a place to splice a caller's history into, and the
	// forms that can place it are the template and the function.
	t.Run("static prompt messages own the conversation", func(t *testing.T) {
		_, p, get := capturePrompt(t, "historyPlusStatic",
			WithSystem("sys"),
			WithMessages(NewUserTextMessage("example in"), NewModelTextMessage("example out")),
			WithPrompt("now answer"),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(NewModelTextMessage("prior"))); err != nil {
			t.Fatal(err)
		}
		assertMessages(t, (*get)(), "system:sys", "user:example in", "model:example out", "user:now answer")
	})
}

// TestDocsAccumulateAcrossVariants pins that the three document options add to
// one set rather than replacing each other, and that the fixed documents come
// before the computed ones. Resolution used to overwrite the fixed documents
// with the function's result, so declaring both silently lost the fixed ones.
func TestDocsAccumulateAcrossVariants(t *testing.T) {
	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{name: "test/docsAccum"})

	p := DefinePrompt[any](r, "docsAccum",
		WithModel(m),
		WithPrompt("hi"),
		WithTextDocs("fixed one"),
		WithDocsFn(func(ctx context.Context, _ any) ([]*Document, error) {
			return []*Document{DocumentFromText("computed", nil)}, nil
		}),
		WithTextDocs("fixed two"),
	)

	opts, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render: %v", err)
	}
	var got []string
	for _, d := range opts.Docs {
		got = append(got, d.Content[0].Text)
	}
	want := []string{"fixed one", "fixed two", "computed"}
	if !slices.Equal(got, want) {
		t.Errorf("docs = %v, want %v", got, want)
	}
}

// TestContentFnErrorPropagates makes sure a coercion failure surfaces as an
// error rather than a panic, which is what the old type assertions produced.
func TestContentFnErrorPropagates(t *testing.T) {
	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{name: "test/coerceErr"})

	type numeric struct {
		Count int `json:"name"` // deliberately mistyped against the input
	}

	p := DefinePrompt[any](r, "coerceErr",
		WithModel(m),
		WithInputSchema(map[string]any{
			"type":       "object",
			"properties": map[string]any{"name": map[string]any{"type": "string"}},
		}),
		WithPromptFn(func(ctx context.Context, in numeric) (string, error) {
			return "unreachable", nil
		}),
	)

	_, _, err := p.Execute(context.Background(), map[string]any{"name": "bob"})
	if err == nil {
		t.Fatal("expected an error, got nil")
	}
	// The classification is the contract: a caller branches on the sentinel,
	// not on the wording. Matching the base sentinel too pins that the failure
	// is the caller's input rather than an internal fault.
	if !errors.Is(err, ErrInputTypeMismatch) {
		t.Errorf("err = %v, want it to match ErrInputTypeMismatch", err)
	}
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("err = %v, want it to match status.ErrInvalidArgument", err)
	}
	if got := status.Of(err); got != status.InvalidArgument {
		t.Errorf("status = %v, want %v", got, status.InvalidArgument)
	}
	if !strings.Contains(err.Error(), "WithPromptFn input") {
		t.Errorf("err = %v, want it to name the option that rejected the input", err)
	}
}

// TestContentFnErrorNamesItsOption covers a prompt filling several slots from
// functions: the input can satisfy one and not another, so the error has to say
// which one it was rather than reporting an anonymous content function.
func TestContentFnErrorNamesItsOption(t *testing.T) {
	type ticket struct {
		Question string `json:"question"`
	}
	type query struct {
		Terms []string `json:"terms"`
	}

	tests := []struct {
		name string
		opt  PromptOption
		want string
	}{
		{"docs", WithDocsFn(func(ctx context.Context, q query) ([]*Document, error) {
			return nil, nil
		}), "WithDocsFn input"},
		{"system", WithSystemFn(func(ctx context.Context, q query) (string, error) {
			return "", nil
		}), "WithSystemFn input"},
		{"prompt parts", WithPromptPartsFn(func(ctx context.Context, q query) ([]*Part, error) {
			return nil, nil
		}), "WithPromptPartsFn input"},
		{"messages", WithMessagesFn(func(ctx context.Context, q query) ([]*Message, error) {
			return nil, nil
		}), "WithMessagesFn input"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := newTestRegistry(t)
			m := defineFakeModel(t, r, fakeModelConfig{name: "test/named_" + tt.name})
			// The user prompt takes the input the caller actually supplies, so
			// only the slot under test can be the one that fails.
			p := DefinePrompt[any](r, "named_"+tt.name, WithModel(m), WithInputType(ticket{}),
				WithPromptFn(func(ctx context.Context, tk ticket) (string, error) {
					return tk.Question, nil
				}),
				tt.opt)

			_, _, err := p.Execute(context.Background(), ticket{Question: "why"})
			if err == nil {
				t.Fatal("expected an error, got nil")
			}
			if !errors.Is(err, ErrInputTypeMismatch) {
				t.Errorf("err = %v, want it to match ErrInputTypeMismatch", err)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want it to contain %q", err, tt.want)
			}
		})
	}
}

// TestContentFnUnrelatedStructIsClassified covers the other way the conversion
// fails: a struct that cannot be reinterpreted as the function's struct. A JSON
// round-trip between the two would succeed while leaving every field zero, so
// this is refused rather than silently handing the function a blank value. It
// classifies as the same sentinel as a decode failure, so a caller branching on
// bad input catches both without knowing which one it hit.
func TestContentFnUnrelatedStructIsClassified(t *testing.T) {
	r := newTestRegistry(t)
	m := defineFakeModel(t, r, fakeModelConfig{name: "test/unrelatedStruct"})

	type declared struct {
		Theme string `json:"theme"`
	}
	type supplied struct {
		Topic string `json:"topic"`
	}

	p := DefinePrompt[any](r, "unrelatedStruct",
		WithModel(m),
		WithPromptFn(func(ctx context.Context, in declared) (string, error) {
			return "unreachable", nil
		}),
	)

	_, _, err := p.Execute(context.Background(), supplied{Topic: "pirates"})
	if err == nil {
		t.Fatal("expected an error, got nil")
	}
	if !errors.Is(err, ErrInputTypeMismatch) {
		t.Errorf("err = %v, want it to match ErrInputTypeMismatch", err)
	}
	if got := status.Of(err); got != status.InvalidArgument {
		t.Errorf("status = %v, want %v", got, status.InvalidArgument)
	}
}

// findMessageText returns the message whose first text part equals want.
func findMessageText(t *testing.T, msgs []*Message, want string) *Message {
	t.Helper()
	for _, m := range msgs {
		for _, p := range m.Content {
			if p.IsText() && p.Text == want {
				return m
			}
		}
	}
	t.Fatalf("no message with text %q in %v", want, msgs)
	return nil
}

// TestStaticMessagesAreVerbatim covers the divergence that made conversation
// history unusable: text given to [WithMessages] used to be compiled as a
// dotprompt template, so a user asking about handlebars turned into a parse
// error rather than a request. Only the string form of the conversation is
// compiled, and the Generate path never templated messages either, so the
// prompt path was alone in doing it.
func TestStaticMessagesAreVerbatim(t *testing.T) {
	const handlebars = "how do I write {{#if x}} in handlebars?"

	t.Run("declared on the prompt", func(t *testing.T) {
		_, p, get := capturePrompt(t, "staticVerbatimDef",
			WithMessages(NewUserTextMessage(handlebars)),
			WithPrompt("hi"),
		)
		if _, _, err := p.Execute(context.Background(), nil); err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
		findMessageText(t, (*get)().Messages, handlebars)
	})

	t.Run("supplied at execution time", func(t *testing.T) {
		_, p, get := capturePrompt(t, "staticVerbatimExec", WithPrompt("hi"))
		if _, _, err := p.Execute(context.Background(),
			nil,
			WithMessages(NewUserTextMessage(handlebars))); err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
		findMessageText(t, (*get)().Messages, handlebars)
	})

	// A prompt's own text is still a template, so one request can carry an
	// expanded prompt alongside an unexpanded message.
	t.Run("prompt text still renders", func(t *testing.T) {
		_, p, get := capturePrompt(t, "staticVerbatimMixed",
			WithInputType(fnTestInput{}),
			WithMessages(NewUserTextMessage("literal {{name}}")),
			WithPrompt("rendered {{name}}"),
		)
		if _, _, err := p.Execute(context.Background(), fnTestInput{Name: "bob"}); err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
		msgs := (*get)().Messages
		findMessageText(t, msgs, "literal {{name}}")
		findMessageText(t, msgs, "rendered bob")
	})
}

// TestStaticMessagesCopiedPerExecution covers why declared messages are copied
// rather than forwarded by reference: a prompt's declared messages are shared
// by every execution of it, so one execution's downstream mutation would
// otherwise be visible to the next.
func declaredMessagesAreCopiedPerExecution(t *testing.T) {
	shared := NewUserTextMessage("history")
	_, p, get := capturePrompt(t, "staticIsolation",
		WithMessages(shared),
		WithPrompt("hi"),
	)

	for i := 0; i < 2; i++ {
		if _, _, err := p.Execute(context.Background(), nil); err != nil {
			t.Fatalf("Execute() %d error = %v", i, err)
		}

		got := findMessageText(t, (*get)().Messages, "history")
		if got == shared {
			t.Fatal("request reused the declared *Message; later stages mutate messages in place")
		}

		// Stand in for a downstream stage that appends to its target.
		got.Content = append(got.Content, NewTextPart("injected"))

		if len(shared.Content) != 1 {
			t.Fatalf("declared message grew to %d parts after execution %d", len(shared.Content), i)
		}
	}
}

// TestStaticPartsOptions covers the value forms of the multi-part content
// options, for prompts whose media is fixed rather than input-dependent.
func TestStaticPartsOptions(t *testing.T) {
	r := newTestRegistry(t)
	var captured *ModelRequest
	m := defineFakeModel(t, r, fakeModelConfig{
		name: "test/staticParts",
		supports: &ModelSupports{
			Media:      true,
			Multiturn:  true,
			SystemRole: true,
		},
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			captured = req
			return &ModelResponse{Message: NewModelTextMessage("ok")}, nil
		},
	})

	p := DefinePrompt[any](r, "staticParts",
		WithModel(m),
		WithSystemParts(NewTextPart("you are a vision assistant")),
		WithPromptParts(
			NewTextPart("what is in this image? {{not_a_template}}"),
			NewMediaPart("image/png", "https://example.com/a.png"),
		),
	)
	if _, _, err := p.Execute(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	if got, want := len(captured.Messages), 2; got != want {
		t.Fatalf("len(Messages) = %d, want %d", got, want)
	}
	if captured.Messages[0].Role != RoleSystem || captured.Messages[0].Text() != "you are a vision assistant" {
		t.Errorf("system message = %+v", captured.Messages[0])
	}
	user := captured.Messages[1]
	if user.Role != RoleUser || len(user.Content) != 2 {
		t.Fatalf("user message = %+v", user)
	}
	// Parts are verbatim: the braces are not compiled as a template.
	if got, want := user.Content[0].Text, "what is in this image? {{not_a_template}}"; got != want {
		t.Errorf("user text = %q, want %q", got, want)
	}
	if !user.Content[1].IsMedia() {
		t.Errorf("Content[1] is not media: %+v", user.Content[1])
	}
}

// TestStaticPartsConflictWithText makes sure the value and template forms of
// the same slot are still mutually exclusive.
func TestStaticPartsConflictWithText(t *testing.T) {
	for _, tt := range []struct {
		name string
		opts []PromptingOption
	}{
		{"system", []PromptingOption{WithSystem("text"), WithSystemParts(NewTextPart("parts"))}},
		{"prompt", []PromptingOption{WithPrompt("text"), WithPromptParts(NewTextPart("parts"))}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			opts := &promptOptions{}
			for _, o := range tt.opts {
				o.applyPrompt(opts)
			}
			// The parts form arrived last, so it holds the slot and the text
			// form is gone: one message, one winner.
			gotText, gotFn := opts.SystemText, opts.SystemFn
			if tt.name == "prompt" {
				gotText, gotFn = opts.PromptText, opts.PromptFn
			}
			if gotText != nil {
				t.Errorf("text = %q, want it cleared by the later parts option", *gotText)
			}
			if gotFn == nil {
				t.Fatal("parts option did not fill the slot")
			}
			parts, err := gotFn(context.Background(), nil)
			if err != nil {
				t.Fatalf("parts fn: %v", err)
			}
			if len(parts) != 1 || parts[0].Text != "parts" {
				t.Errorf("parts = %+v, want one part %q", parts, "parts")
			}
		})
	}
}

// TestInstructionInjectionDoesNotMutateCallerMessages exercises the
// copy-on-write in injectInstructions end to end. The copy itself is unit
// tested in format_test.go; this runs it through the public entry point,
// GenerateWithRequest, which takes the caller's own message slice and is what
// made an in-place append reach a conversation the caller keeps.
func callerMessagesSurviveInstructionInjection(t *testing.T) {
	r := newTestRegistry(t)
	var captured *ModelRequest
	defineFakeModel(t, r, fakeModelConfig{
		name: "test/injectCOW",
		handler: func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
			captured = req
			return &ModelResponse{Message: NewModelTextMessage(`{"name":"x","theme":"y"}`)}, nil
		},
	})

	mine := NewUserTextMessage("my own message")
	schema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"name": map[string]any{"type": "string"}},
	}

	for i := range 2 {
		_, err := GenerateWithRequest(context.Background(), r, &GenerateActionOptions{
			Model:    "test/injectCOW",
			Messages: []*Message{mine},
			Output: &GenerateActionOutputConfig{
				Format:      OutputFormatJSON,
				JsonSchema:  schema,
				Constrained: false,
			},
		}, nil)
		if err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
		if got := len(mine.Content); got != 1 {
			t.Fatalf("run %d mutated the caller's message: len(Content) = %d, want 1", i, got)
		}
		// Every run must still get its own instructions, which the bail-out
		// would have skipped had the previous run mutated the original.
		if got := len(captured.Messages[0].Content); got != 2 {
			t.Errorf("run %d: request Content = %d parts, want 2 (text + instructions)", i, got)
		}
	}
}

// TestNilMessagesAreDropped covers a nil slipping into a conversation, which
// reaches the framework from a caller-owned slice or a user-written function
// and used to have no safe path through it: the template renderer dereferenced
// it, and every other path carried it as far as the action's output schema,
// which rejects a null message.
func TestNilMessagesAreDropped(t *testing.T) {
	// The conversation is placed by a template, so it round-trips through
	// dotprompt as a placeholder and back. Dropping nils anywhere but on the
	// way in would shift that positional restore.
	t.Run("template", func(t *testing.T) {
		_, p, get := capturePrompt(t, "nil_tpl",
			WithMessagesTemplate(`{{role "system"}}sys{{history}}{{role "user"}}end`))
		ctx := NewHistoryContext(context.Background(), []*Message{
			NewUserTextMessage("A"), nil, NewUserTextMessage("B"),
		})
		if _, _, err := p.Execute(ctx, nil); err != nil {
			t.Fatalf("Execute: %v", err)
		}
		assertNoNilMessages(t, (*get)().Messages)
		assertUserTexts(t, (*get)().Messages, "A", "B", "end")
	})

	// No conversation of its own, so the caller's is used directly.
	t.Run("placed for the prompt", func(t *testing.T) {
		_, p, get := capturePrompt(t, "nil_plain", WithPrompt("q"))
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(
			NewUserTextMessage("A"), nil, NewUserTextMessage("B"),
		)); err != nil {
			t.Fatalf("Execute: %v", err)
		}
		assertNoNilMessages(t, (*get)().Messages)
		assertUserTexts(t, (*get)().Messages, "A", "B", "q")
	})

	// The prompt's own conversation, returned by a user's function.
	t.Run("from a content function", func(t *testing.T) {
		_, p, get := capturePrompt(t, "nil_fn",
			WithMessagesFn(func(context.Context, any) ([]*Message, error) {
				return []*Message{NewUserTextMessage("A"), nil, NewUserTextMessage("B")}, nil
			}),
		)
		if _, _, err := p.Execute(context.Background(), nil); err != nil {
			t.Fatalf("Execute: %v", err)
		}
		assertNoNilMessages(t, (*get)().Messages)
		assertUserTexts(t, (*get)().Messages, "A", "B")
	})

	// A prompt's own function reads the conversation back, so it must see the
	// same filtered slice the renderer does.
	t.Run("read back by HistoryFromContext", func(t *testing.T) {
		var seen []*Message
		_, p, _ := capturePrompt(t, "nil_readback",
			WithMessagesFn(func(ctx context.Context, _ any) ([]*Message, error) {
				seen = HistoryFromContext(ctx)
				return seen, nil
			}),
		)
		if _, _, err := p.Execute(context.Background(), nil, WithMessages(
			NewUserTextMessage("A"), nil, NewUserTextMessage("B"),
		)); err != nil {
			t.Fatalf("Execute: %v", err)
		}
		assertNoNilMessages(t, seen)
	})
}

// TestCompactMessagesKeepsSliceWhenClean pins the allocation-free path: a
// conversation without nils is passed through, not copied.
func TestCompactMessagesKeepsSliceWhenClean(t *testing.T) {
	src := []*Message{NewUserTextMessage("A"), NewUserTextMessage("B")}
	if got := compactMessages(src); &got[0] != &src[0] {
		t.Error("compactMessages copied a slice that had no nils")
	}
	if got := compactMessages(nil); got != nil {
		t.Errorf("compactMessages(nil) = %v, want nil", got)
	}
}

func assertNoNilMessages(t *testing.T, msgs []*Message) {
	t.Helper()
	for i, m := range msgs {
		if m == nil {
			t.Fatalf("messages[%d] is nil", i)
		}
	}
}

// assertUserTexts checks the user turns in order, which is what carries the
// conversation in these cases.
func assertUserTexts(t *testing.T, msgs []*Message, want ...string) {
	t.Helper()
	var got []string
	for _, m := range msgs {
		if m.Role == RoleUser {
			got = append(got, m.Text())
		}
	}
	if !slices.Equal(got, want) {
		t.Errorf("user turns = %v, want %v", got, want)
	}
}
