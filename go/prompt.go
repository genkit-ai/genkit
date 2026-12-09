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
	"io/fs"
	"iter"
	"log/slog"
	"maps"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/genkit-ai/genkit-go/v2/schema"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/google/dotprompt/go/dotprompt"
	"github.com/invopop/jsonschema"
)

// AnyPrompt is the type-erased view of a [Prompt]. Every [TextPrompt] and
// [DataPrompt] satisfies it, regardless of its input and output types.
type AnyPrompt interface {
	AnyAction
	prompt()
}

// Prompt is an executable prompt with typed input and output.
//
// In is the input type, Out is the type Execute returns, and Stream is the
// type of a streamed chunk. The constructor fixes Stream, so it is never
// written by hand: [DefinePrompt] makes a [TextPrompt], whose output is the
// response text, and [DefineDataPrompt] makes a [DataPrompt], whose output is
// parsed into Out. A prompt whose In is an interface type, such as the
// *TextPrompt[any] that [LookupPrompt] returns, accepts any input value.
type Prompt[In, Out, Stream any] struct {
	regBinder
	action *Action[any, *GenerateActionOptions, struct{}] // named, not embedded; see Model
	opts   promptOptions                                  // what the prompt was defined with
	g      *Genkit
}

func (*Prompt[In, Out, Stream]) prompt() {}

var _ AnyPrompt = (*Prompt[any, any, any])(nil)

// newPromptHandle returns a Prompt over action, which may be nil until
// definePrompt sets it, resolving through r. Registering the prompt registers
// action.
func newPromptHandle[In, Out, Stream any](action *Action[any, *GenerateActionOptions, struct{}], g *Genkit) *Prompt[In, Out, Stream] {
	p := &Prompt[In, Out, Stream]{action: action, g: g}
	p.regBinder = base.NewRegisterBinder(p, func(reg any) { registerAction(reg.(*Genkit), p.action) })
	return p
}

// TextPrompt is a prompt that produces text. Execute returns the response
// text, and ExecuteStream yields each [ModelResponseChunk] as the model sends
// it. [DefinePrompt] and [LookupPrompt] return it.
type TextPrompt[In any] = Prompt[In, string, *ModelResponseChunk]

// DataPrompt is a prompt that produces structured output of type Out. Execute
// returns the parsed output, and ExecuteStream yields the output parsed so
// far. [DefineDataPrompt] and [LookupDataPrompt] return it.
type DataPrompt[In, Out any] = Prompt[In, Out, Out]

// DefinePrompt defines a prompt with input of type In and text output,
// registers it as an [Action] of type Prompt, and returns an executable
// [TextPrompt]. The input schema comes from In unless an input schema option
// is given; an interface type such as any leaves the input untyped.
//
// The name follows [Generate]: DefinePrompt produces text, and
// [DefineDataPrompt] produces structured output.
//
// This provides an alternative to defining prompts in `.prompt` files, offering
// more flexibility through Go code. Prompts encapsulate configuration (model, parameters),
// message templates (system, user, history), input/output schemas, and associated tools.
//
// Prompts can be executed in two main ways:
//  1. Render + Generate: Call [Prompt.Render] to get [GenerateActionOptions],
//     modify them if needed, and pass them to [GenerateWithRequest].
//  2. Execute: Call [Prompt.Execute] directly, passing the input and execution
//     options. It returns the response text and the full response.
//
// # Options
//
// Model and Configuration:
//   - [WithModel]: Specify the model (accepts a [Model] or [ModelRef])
//   - [WithModelName]: Specify model by name string
//   - [WithConfig]: Set generation parameters (temperature, max tokens, etc.)
//
// Prompt Content:
//
// Only [WithSystem], [WithPrompt], and [WithMessagesTemplate] take
// dotprompt templates. Everything else is content the caller already produced
// and is used verbatim, so it may hold user data and literal braces. The first
// two each fill a single message whose role is fixed, so a {{role}} marker in
// either is an error; [WithMessagesTemplate] is where turns with their own
// roles belong.
//
// The ...Fn options take a function that declares its own input type. Genkit
// converts whatever the caller supplied, so one function serves an in-process
// call, the default from [WithInputType], and the reflection API alike. An
// input that cannot be converted fails with [ErrInputTypeMismatch].
//
//   - [WithPrompt]: Set the user prompt template (supports {{variable}} syntax)
//   - [WithPromptFn]: Set a function that generates the user prompt from the input
//   - [WithPromptParts]: Set fixed multi-part user content, such as text plus media
//   - [WithPromptPartsFn]: As above, derived from the input
//   - [WithSystem]: Set system instructions template
//   - [WithSystemFn]: Set a function that generates system instructions from the input
//   - [WithSystemParts]: Set fixed multi-part system content, such as text plus media
//   - [WithSystemPartsFn]: As above, derived from the input
//   - [WithMessages]: Provide static conversation history
//   - [WithMessagesTemplate]: Provide the conversation as a multi-turn template
//   - [WithMessagesFn]: Provide a function that generates conversation history
//
// Setting any of the three makes the prompt responsible for the conversation
// passed to [Prompt.Execute]: it is no longer spliced in automatically, and
// the prompt places it with {{history}} in the template or
// [HistoryFromContext] in the function. A prompt that sets none of them has
// the caller's conversation used directly, between the system message and the
// user prompt.
//
// Repeats merge by the rules in the package doc: the four system options
// share one message and the four prompt options share another, so the last one
// set in each group wins, while documents and messages accumulate. The one
// refused combination is [WithMessagesTemplate] alongside [WithMessages]
// or [WithMessagesFn], which panics here.
//
// Context Documents:
//   - [WithDocs]: Attach a fixed set of context documents
//   - [WithDocsFn]: Select context documents from the input, e.g. via a vector store
//
// Input Schema:
//   - [WithInputType]: Set input schema from a Go value, which is also the
//     default input when In is an interface type
//   - [WithInputSchema]: Provide a custom JSON schema for input
//   - [WithInputSchemaName]: Reference a pre-registered schema by name
//
// Output Schema:
//   - [WithOutputType]: Set output schema from a Go type
//   - [WithOutputSchema]: Provide a custom JSON schema for output
//   - [WithOutputSchemaName]: Reference a pre-registered schema by name
//   - [WithOutputFormat]: Specify output format (json, text, etc.)
//
// Tools and Resources:
//   - [WithTools]: Enable tools the model can call
//   - [WithToolChoice]: Control whether tool calls are required, optional, or disabled
//   - [WithMaxTurns]: Set maximum tool call iterations
//   - [WithResources]: Attach resources available during generation
//
// Metadata:
//   - [WithDescription]: Set a description for the prompt
//   - [WithMetadata]: Set arbitrary metadata
//
// Example:
//
//	type GeoInput struct {
//		Country string `json:"country"`
//	}
//
//	// Define the prompt
//	capitalPrompt := genkit.DefinePrompt[GeoInput](g, "findCapital",
//		genkit.WithDescription("Finds the capital of a country."),
//		genkit.WithModelName("googleai/gemini-3-flash-preview"),
//		genkit.WithSystem("You are a helpful geography assistant."),
//		genkit.WithPrompt("What is the capital of {{country}}?"),
//	)
//
//	// Option 1: Render + Generate
//	actionOpts, err := capitalPrompt.Render(ctx, GeoInput{Country: "USA"})
//	if err != nil {
//		log.Fatalf("Render failed: %v", err)
//	}
//	resp, err := genkit.GenerateWithRequest(ctx, g, actionOpts, nil)
//	if err != nil {
//		log.Fatalf("GenerateWithRequest failed: %v", err)
//	}
//	fmt.Println(resp.Text())
//
//	// Option 2: Execute directly
//	text, _, err := capitalPrompt.Execute(ctx, GeoInput{Country: "France"})
//	if err != nil {
//		log.Fatalf("Execute failed: %v", err)
//	}
//	fmt.Println(text)
func DefinePrompt[In any](g *Genkit, name string, opts ...PromptOption) *TextPrompt[In] {
	return definePrompt[In, string, *ModelResponseChunk]("DefinePrompt", g, name, opts)
}

// DefineDataPrompt creates a prompt with input of type In and output of type
// Out, registers it, and returns an executable [DataPrompt]. The input schema
// comes from In, and the output schema and the JSON format come from Out,
// unless the matching schema option is given. An interface type such as any
// leaves that side untyped.
//
// The name follows [GenerateData]: DefineDataPrompt produces structured
// output, and [DefinePrompt] produces text.
//
// DefineDataPrompt accepts the same options as [DefinePrompt]. See [DefinePrompt] for
// the full list of available options.
//
// Example:
//
//	type GeoInput struct {
//		Country string `json:"country"`
//	}
//
//	type GeoOutput struct {
//		Capital string `json:"capital"`
//	}
//
//	capitalPrompt := genkit.DefineDataPrompt[GeoInput, GeoOutput](g, "findCapital",
//		genkit.WithModelName("googleai/gemini-3-flash-preview"),
//		genkit.WithSystem("You are a helpful geography assistant."),
//		genkit.WithPrompt("What is the capital of {{country}}?"),
//	)
//
//	output, _, err := capitalPrompt.Execute(ctx, GeoInput{Country: "France"})
//	if err != nil {
//		log.Fatalf("Execute failed: %v", err)
//	}
//	fmt.Printf("Capital: %s\n", output.Capital)
func DefineDataPrompt[In, Out any](g *Genkit, name string, opts ...PromptOption) *DataPrompt[In, Out] {
	return definePrompt[In, Out, Out]("DefineDataPrompt", g, name, opts)
}

// definePrompt is the shared body of [DefinePrompt] and [DefineDataPrompt].
func definePrompt[In, Out, Stream any](ctor string, g *Genkit, name string, opts []PromptOption) *Prompt[In, Out, Stream] {
	if name == "" {
		panic(ctor + ": name is required")
	}

	pOpts := &promptOptions{}
	for _, opt := range opts {
		opt.applyPrompt(pOpts)
	}
	// Panic at definition rather than at render: this is a wiring mistake, and
	// this is the call that has to change.
	if pOpts.MessagesText != nil && pOpts.MessagesFn != nil {
		panic(fmt.Sprintf("%s: %q sets both WithMessagesTemplate and WithMessages/WithMessagesFn, which have no meaningful combination: the template is the whole conversation. Write the messages as {{role}} blocks in the template, or drop the template and build the conversation from WithMessages and WithMessagesFn.", ctor, name))
	}

	requirePromptInput[In](ctor, name)

	// The type parameters supply a schema only where no option did, so an
	// explicit schema always wins. The zero value is not a useful default
	// input, so none is registered.
	if pOpts.InputSchema == nil && !isInterfaceType[In]() {
		pOpts.InputSchema = schema.Infer(base.Zero[In]())
	}
	if pOpts.OutputSchema == nil && !isInterfaceType[Out]() && reflect.TypeFor[Out]() != reflect.TypeFor[string]() {
		pOpts.OutputSchema = schema.Infer(base.Zero[Out]())
		if pOpts.OutputFormat == "" {
			pOpts.OutputFormat = OutputFormatJSON
		}
	}

	p := newPromptHandle[In, Out, Stream](nil, g)
	p.opts = *pOpts

	var modelName string
	if pOpts.Model != nil {
		modelName = pOpts.Model.Name()
	}

	if modelRef, ok := pOpts.Model.(ModelRef); ok && pOpts.Config == nil {
		if cfg := modelRef.Config(); !base.IsNil(cfg) {
			pOpts.Config = cfg
		}
	}

	var tools []string
	for _, value := range pOpts.commonGenOptions.Tools {
		tools = append(tools, value.Name())
	}

	var resources []string
	for _, value := range pOpts.commonGenOptions.Resources {
		if base.IsNil(value) {
			panic(fmt.Sprintf("%s: %q has a nil resource in WithResources", ctor, name))
		}
		resources = append(resources, value.Name())
	}

	metadata := p.opts.Metadata
	if metadata == nil {
		metadata = map[string]any{}
	}
	metadata["type"] = ActionTypeExecutablePrompt

	baseName, variant := splitVariant(name)

	use, err := configsToRefs(pOpts.commonGenOptions.Use)
	if err != nil {
		panic(fmt.Errorf("%s: error processing middleware: %w", ctor, err))
	}

	promptMetadata := map[string]any{
		"name":         baseName,
		"description":  p.opts.Description,
		"model":        modelName,
		"config":       p.opts.Config,
		"input":        map[string]any{"schema": p.opts.InputSchema},
		"output":       map[string]any{"schema": p.opts.OutputSchema},
		"defaultInput": p.opts.DefaultInput,
		"tools":        tools,
		"toolChoice":   pOpts.ToolChoice,
		"maxTurns":     p.opts.MaxTurns,
	}
	if len(resources) > 0 {
		promptMetadata["resources"] = resources
	}
	if len(use) > 0 {
		promptMetadata["use"] = use
	}
	if variant != "" {
		promptMetadata["variant"] = variant
	}
	if m, ok := metadata["prompt"].(map[string]any); ok {
		maps.Copy(m, promptMetadata)
	} else {
		metadata["prompt"] = promptMetadata
	}

	a := NewAction(ActionTypeExecutablePrompt, name, &ActionOptions{Description: p.opts.Description, Metadata: metadata, InputSchema: p.opts.InputSchema}, p.buildRequest)
	registerAction(g, a)
	p.action = a
	if slices.ContainsFunc(p.opts.Tools, func(t ToolArg) bool { _, named := t.(ToolName); return !named }) {
		g.reg.registerValue(promptToolsPrefix+name, slices.Clone(p.opts.Tools))
	}
	if slices.ContainsFunc(p.opts.Resources, func(res ResourceArg) bool { _, named := res.(ResourceName); return !named }) {
		g.reg.registerValue(promptResourcesPrefix+name, slices.Clone(p.opts.Resources))
	}

	return p
}

// promptToolsPrefix keys the registry values that hold the tools a prompt was
// defined with, when some are tool values or toolsets rather than names, so
// that a handle from [LookupPrompt] executes with them too: the prompt's
// rendered request names its tools, and a toolset or an unregistered tool
// cannot be resolved by name.
const promptToolsPrefix = "/promptTools/"

// promptResourcesPrefix is the counterpart of [promptToolsPrefix] for
// resources and resource sets a prompt was defined with.
const promptResourcesPrefix = "/promptResources/"

// definedTools returns the tools the prompt was defined with: those of the
// handle [DefinePrompt] returned, or those it recorded for a lookup.
func (p *Prompt[In, Out, Stream]) definedTools() []ToolArg {
	if len(p.opts.Tools) > 0 {
		return p.opts.Tools
	}
	tools, _ := p.g.reg.lookupValue(promptToolsPrefix + p.Name()).([]ToolArg)
	return tools
}

// definedResources returns the resources the prompt was defined with: those of
// the handle [DefinePrompt] returned, or those it recorded for a lookup.
func (p *Prompt[In, Out, Stream]) definedResources() []ResourceArg {
	if len(p.opts.Resources) > 0 {
		return p.opts.Resources
	}
	resources, _ := p.g.reg.lookupValue(promptResourcesPrefix + p.Name()).([]ResourceArg)
	return resources
}

// isInterfaceType reports whether T is an interface type, such as any, which
// carries no schema of its own.
func isInterfaceType[T any]() bool {
	return reflect.TypeFor[T]().Kind() == reflect.Interface
}

// requirePromptInput panics unless In is a type a prompt can render from: an
// interface type, a struct, a pointer to a struct, or a map with string keys.
// The template reads named fields, so a scalar input has nothing to bind.
func requirePromptInput[In any](ctor, name string) {
	t := reflect.TypeFor[In]()
	if t.Kind() == reflect.Interface {
		return
	}
	if t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() == reflect.Struct || (t.Kind() == reflect.Map && t.Key().Kind() == reflect.String) {
		return
	}
	panic(fmt.Sprintf("%s %q: input type %v must be a struct, a pointer to one, or a map with string keys", ctor, name, reflect.TypeFor[In]()))
}

// promptFallbackPrefix keys the registry values that let [LookupPrompt] find a
// prompt loaded from a subdirectory by its file name alone.
const promptFallbackPrefix = "/promptFallback/"

// promptFallback points a prompt's file name at its full name.
type promptFallback struct {
	name string    // full prompt name, such as "support/main"
	warn sync.Once // warns the first time a lookup uses the fallback
}

// LookupPrompt looks up a prompt registered by [DefinePrompt] or
// [DefineDataPrompt], or loaded from a .prompt file. The prompt it returns is
// untyped: it accepts any input and returns the response text. Use
// [LookupDataPrompt] to look a prompt up with static types instead.
// It returns nil if the prompt was not defined.
//
// A prompt that [LoadPromptDirFromFS] loaded from a subdirectory is named after
// its path, such as "support/main". LookupPrompt also finds it by its file name
// alone, "main", when no other prompt has that name. That fallback logs a
// warning and goes away in the next major version.
func LookupPrompt(g *Genkit, name string) *TextPrompt[any] {
	action := lookupPromptAction(g, name)
	if action == nil {
		return nil
	}
	return newPromptHandle[any, string, *ModelResponseChunk](action, g)
}

// lookupPromptAction resolves the action of the prompt named name, with the
// file-name fallback [LookupPrompt] describes, or returns nil.
func lookupPromptAction(g *Genkit, name string) *Action[any, *GenerateActionOptions, struct{}] {
	action := resolveActionFor[any, *GenerateActionOptions, struct{}](g, ActionTypeExecutablePrompt, name)
	if action == nil {
		f, ok := g.reg.lookupValue(promptFallbackPrefix + name).(*promptFallback)
		if !ok {
			return nil
		}
		f.warn.Do(func() {
			slog.Warn("prompt looked up by its file name; use its full name, the file-name fallback is removed in the next major version", "name", name, "prompt", f.name)
		})
		if action = resolveActionFor[any, *GenerateActionOptions, struct{}](g, ActionTypeExecutablePrompt, f.name); action == nil {
			return nil
		}
	}
	return action
}

// LookupDataPrompt looks up a prompt by name, as [LookupPrompt] does, and gives
// it static input and output types. It is how a prompt loaded from a .prompt
// file is used with Go types. The types are not checked against the schemas
// the prompt declares; the input is validated when the prompt runs.
// It returns nil if the prompt was not defined.
func LookupDataPrompt[In, Out any](g *Genkit, name string) *DataPrompt[In, Out] {
	action := lookupPromptAction(g, name)
	if action == nil {
		return nil
	}
	return newPromptHandle[In, Out, Out](action, g)
}

// Execute renders the prompt with input and sends the result to the model the
// prompt names. It returns the output, the response text for a [TextPrompt]
// and the parsed value for a [DataPrompt], along with the full [ModelResponse].
//
// A nil input on a prompt whose In is an interface or pointer type renders
// with the default input from [WithInputType], if the prompt has one.
//
// A [TextPrompt] returns the response text as [GenerateText] does. A
// [DataPrompt] follows [GenerateData]: a refusal is an error, the output is
// the zero value of Out and the error is [ErrGenerationBlocked], carrying the
// provider's explanation. The output is also the zero value, with no error,
// when generation ended failed, aborted, interrupted, or other, or when the
// response carried no text to parse, which is what a turn holding tool
// requests, interrupts, or media looks like. Check resp.FinishReason,
// resp.Interrupts(), and resp.ToolRequests() to handle them.
//
// A generation failure returns its error alongside the partial response
// [Generate] documents, with a zero-value output.
//
// # Options
//
// Conversation:
//
//   - [WithMessages]: Supply the conversation this execution continues
//   - [WithMessagesFn]: As above, computed from the input
//
// A prompt that declares a conversation of its own decides where these go,
// with {{history}} or [HistoryFromContext]. One that declares none uses
// them directly, between the system message and the user prompt.
//
// Overrides, each replacing what the prompt was defined with:
//
//   - [WithModel], [WithModelName]: Call a different model
//   - [WithConfig]: Replace the generation config
//   - [WithDocs], [WithTextDocs]: Replace the context documents, skipping any [WithDocsFn]
//   - [WithTools], [WithToolChoice], [WithMaxTurns], [WithReturnToolRequests]: Change tool behavior
//   - [WithStreaming]: Receive streamed chunks
//
// [WithUse] adds middleware for this execution. It runs inside the
// prompt's own middleware, which still applies.
func (p *Prompt[In, Out, Stream]) Execute(ctx context.Context, input In, opts ...PromptExecuteOption) (Out, *ModelResponse, error) {
	resp, err := p.execute(ctx, input, opts)
	if err != nil {
		return base.Zero[Out](), resp, err
	}
	out, err := promptOutput[Out, Stream](resp)
	return out, resp, err
}

// isTextPrompt reports whether the type parameters are those of a
// [TextPrompt], whose output is the raw response text.
func isTextPrompt[Stream any]() bool {
	return reflect.TypeFor[Stream]() == reflect.TypeFor[*ModelResponseChunk]()
}

// promptOutput extracts the output of a finished response. A [TextPrompt]
// takes the text as [GenerateText] does, and a [DataPrompt] parses it as
// [GenerateData] does.
func promptOutput[Out, Stream any](resp *ModelResponse) (Out, error) {
	if isTextPrompt[Stream]() {
		return any(resp.Text()).(Out), nil
	}

	// A refusal cannot produce the value a data prompt promises, so it is
	// reported rather than handed back as a zero value that reads as success.
	// [Generate] still returns the response unwrapped.
	if resp.FinishReason == FinishReasonBlocked {
		return base.Zero[Out](), blockedError(resp)
	}

	// The remaining abnormal finishes, and a response with no text at all
	// (what a turn holding tool requests, interrupts, or media looks like), have
	// nothing to extract but are not failures. The response goes back unparsed
	// rather than as a schema error naming the wrong cause.
	if resp.FinishReason.isAbnormal() || resp.Text() == "" {
		return base.Zero[Out](), nil
	}

	return extractTypedOutput[Out](resp)
}

// execute renders the prompt with input and runs the generate request,
// returning the raw model response.
func (p *Prompt[In, Out, Stream]) execute(ctx context.Context, input In, opts []PromptExecuteOption) (*ModelResponse, error) {
	if p == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Prompt.Execute: prompt is nil")
	}

	// With an untyped input, an option passed where the input goes compiles.
	// Catch it here rather than render the option as template variables.
	if _, ok := any(input).(PromptExecuteOption); ok {
		return nil, status.Errorf(status.ErrInvalidArgument, "Prompt.Execute: an option (%T) was passed as the prompt input; the input is the argument before the options (pass nil for no input)", input)
	}

	execOpts := &promptExecutionOptions{}
	for _, opt := range opts {
		opt.applyPromptExecute(execOpts)
	}
	// Messages passed at execution time reach Render through a context scoped
	// to that call, so the prompt decides where they land. Generation below
	// runs on the original ctx: otherwise they would ride along into every
	// tool call and nested prompt in the generate loop.
	renderCtx := ctx
	if execOpts.MessagesFn != nil {
		history, err := execOpts.MessagesFn(ctx, input)
		if err != nil {
			return nil, err
		}
		renderCtx = withPromptHistory(renderCtx, history)
	}
	if len(execOpts.Documents) > 0 {
		// Documents supplied here replace the prompt's own, so tell Render not
		// to run a WithDocsFn whose result would be discarded.
		renderCtx = withPromptDocsOverride(renderCtx)
	}

	// Render() should populate all data from the prompt. Prompt fields should
	// *not* be referenced in this function as it may have been loaded from
	// the registry and is missing the options passed in at definition.
	actionOpts, err := p.Render(renderCtx, input)
	if err != nil {
		return nil, err
	}

	if modelRef, ok := execOpts.Model.(ModelRef); ok && execOpts.Config == nil {
		if cfg := modelRef.Config(); !base.IsNil(cfg) {
			execOpts.Config = cfg
		}
	}

	if execOpts.Config != nil {
		actionOpts.Config = execOpts.Config
	}

	if len(execOpts.Documents) > 0 {
		actionOpts.Docs = execOpts.Documents
	}

	if execOpts.ToolChoice != "" {
		actionOpts.ToolChoice = execOpts.ToolChoice
	}

	if execOpts.Model != nil {
		actionOpts.Model = execOpts.Model.Name()
	}

	if execOpts.MaxTurns != 0 {
		actionOpts.MaxTurns = execOpts.MaxTurns
	}

	if execOpts.ReturnToolRequests != nil {
		actionOpts.ReturnToolRequests = *execOpts.ReturnToolRequests
	}

	toolRefs := execOpts.Tools
	if len(toolRefs) == 0 {
		// Render reports the prompt's tools by name. Where the prompt was
		// defined in this process, use the tool values it was defined with, so
		// that an unregistered tool or a toolset still resolves; a prompt
		// loaded from a file has only names and resolves through the
		// registry.
		tools := p.definedTools()
		defined := make(map[string][]ToolArg, len(tools))
		for _, t := range tools {
			defined[t.Name()] = append(defined[t.Name()], t)
		}
		toolRefs = make([]ToolArg, 0, len(actionOpts.Tools))
		for _, toolName := range actionOpts.Tools {
			if q := defined[toolName]; len(q) > 0 {
				toolRefs = append(toolRefs, q[0])
				defined[toolName] = q[1:]
				continue
			}
			toolRefs = append(toolRefs, ToolName(toolName))
		}
	}

	toolNames, newTools, err := resolveUniqueTools(ctx, p.g, toolRefs)
	if err != nil {
		return nil, err
	}
	actionOpts.Tools = toolNames

	r := p.g
	if len(newTools) > 0 {
		if !r.isChild() {
			r = r.newChild()
		}
		for _, t := range newTools {
			t.registerTool(r)
		}
	}

	// Reconstruct the prompt's own resource arguments from its rendered names
	// and any recorded values (same FIFO matching as tools), then prepend
	// execution-level resources so per-call overrides take precedence without
	// dropping prompt-level resources.
	var promptResources []ResourceArg
	if len(actionOpts.Resources) > 0 {
		defined := make(map[string][]ResourceArg)
		for _, res := range p.definedResources() {
			defined[res.Name()] = append(defined[res.Name()], res)
		}
		promptResources = make([]ResourceArg, 0, len(actionOpts.Resources))
		for _, resName := range actionOpts.Resources {
			if q := defined[resName]; len(q) > 0 {
				promptResources = append(promptResources, q[0])
				defined[resName] = q[1:]
				continue
			}
			promptResources = append(promptResources, ResourceName(resName))
		}
	}
	resourceRefs := slices.Concat(execOpts.Resources, promptResources)
	if len(execOpts.Resources) > 0 {
		names := make([]string, 0, len(resourceRefs))
		for _, res := range resourceRefs {
			if !base.IsNil(res) {
				names = append(names, res.Name())
			}
		}
		actionOpts.Resources = names
	}

	refs, err := configsToRefs(execOpts.Use)
	if err != nil {
		return nil, fmt.Errorf("Prompt.Execute: %w", err)
	}
	// Execution middleware adds to the prompt's own and runs inside it, so a
	// prompt's guard, such as a tool approval, still wraps every call.
	actionOpts.Use = append(slices.Clone(actionOpts.Use), refs...)

	return generateWithRequest(ctx, r, actionOpts, execOpts.Model, resourceRefs, execOpts.Stream, true /* spanTurnZero */)
}

// ExecuteStream executes the prompt with streaming and returns an iterator.
// It takes the same input and options as [Prompt.Execute].
//
// If the yield function is passed a non-nil error, execution has failed with
// that error; the yield function will not be called again.
//
// If the yield function's [GenerateStreamValue] argument has Done == true, its Output
// and Response fields hold the final output and response, with the same
// meaning as the results of [Prompt.Execute]; the yield function will not be
// called again.
//
// Otherwise the Chunk field holds a streamed chunk: the raw
// [ModelResponseChunk] for a [TextPrompt], or the output parsed so far for a
// [DataPrompt], which skips chunks that do not parse yet. Parsed chunks are
// provisional, for the reason given on [GenerateDataStream]: the Done value is
// the authoritative one.
func (p *Prompt[In, Out, Stream]) ExecuteStream(ctx context.Context, input In, opts ...PromptExecuteOption) iter.Seq2[*GenerateStreamValue[Out, Stream], error] {
	return func(yield func(*GenerateStreamValue[Out, Stream], error) bool) {
		if p == nil {
			yield(nil, status.Errorf(status.ErrInvalidArgument, "Prompt.ExecuteStream: prompt is nil"))
			return
		}

		rawChunks := isTextPrompt[Stream]()
		done := false
		cb := func(ctx context.Context, chunk *ModelResponseChunk) error {
			if done {
				return errStop
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			var value Stream
			if rawChunks {
				value = any(chunk).(Stream)
			} else if text, ok := any(chunk.Text()).(Stream); ok {
				// A string stream type takes the chunk's text, as a string
				// output takes the response's.
				value = text
			} else {
				parsed, ok, err := chunkOutput[Stream](chunk)
				if err != nil {
					err = fmt.Errorf("failed to parse output: %w", err)
					yield(nil, err)
					done = true
					return err
				}
				// Skip chunks with no parseable output yet, such as incomplete JSON.
				if !ok {
					return nil
				}
				value = parsed
			}
			if !yield(&GenerateStreamValue[Out, Stream]{Chunk: value}, nil) {
				done = true
				return errStop
			}
			return nil
		}

		// Chain rather than set the callback so a caller-supplied
		// WithStreaming still receives every chunk.
		allOpts := append(slices.Clone(opts), withChainedStreaming(cb))
		resp, err := p.execute(ctx, input, allOpts)
		if done || errors.Is(err, errStop) {
			return
		}
		if err != nil {
			yield(nil, err)
			return
		}

		output, err := promptOutput[Out, Stream](resp)
		if err != nil {
			yield(nil, err)
			return
		}
		yield(&GenerateStreamValue[Out, Stream]{Done: true, Output: output, Response: resp}, nil)
	}
}

// Render renders the prompt template with input and returns the
// [GenerateActionOptions] to pass to [GenerateWithRequest]. A nil input
// renders with the default input from [WithInputType], if the prompt has one.
func (p *Prompt[In, Out, Stream]) Render(ctx context.Context, input In) (*GenerateActionOptions, error) {
	if p == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Prompt.Render: prompt is nil")
	}

	var in any = input
	if base.IsNil(in) {
		// TODO: This is hacky; we should have a helper that fetches the metadata.
		in = p.Desc().Metadata["prompt"].(map[string]any)["defaultInput"]
	}

	return p.action.Run(ctx, in, nil)
}

// Name returns the registry name of the prompt, or "" for a nil prompt.
func (p *Prompt[In, Out, Stream]) Name() string {
	if p == nil {
		return ""
	}
	return p.action.Name()
}

// RunJSON renders the prompt from JSON-encoded input and returns the
// JSON-encoded [GenerateActionOptions]. The framework calls it to serve the
// prompt; application code calls [Prompt.Execute] or [Prompt.Render].
func (p *Prompt[In, Out, Stream]) RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (RunResult, error) {
	return p.action.RunJSON(ctx, input, cb)
}

// Desc returns a descriptor of the prompt with resolved schema references.
func (p *Prompt[In, Out, Stream]) Desc() ActionDesc {
	desc := p.action.Desc()
	descMeta := maps.Clone(desc.Metadata)
	if promptMeta, ok := descMeta["prompt"].(map[string]any); ok {
		promptMeta = maps.Clone(promptMeta)
		if inputMeta, ok := promptMeta["input"].(map[string]any); ok {
			inputMeta = maps.Clone(inputMeta)
			if inputSchema, ok := inputMeta["schema"].(map[string]any); ok {
				if resolved, err := resolveSchema(p.g.reg, inputSchema); err == nil {
					inputMeta["schema"] = resolved
				}
			}
			promptMeta["input"] = inputMeta
		}
		if outputMeta, ok := promptMeta["output"].(map[string]any); ok {
			outputMeta = maps.Clone(outputMeta)
			if outputSchema, ok := outputMeta["schema"].(map[string]any); ok {
				if resolved, err := resolveSchema(p.g.reg, outputSchema); err == nil {
					outputMeta["schema"] = resolved
				}
			}
			promptMeta["output"] = outputMeta
		}
		descMeta["prompt"] = promptMeta
	}
	desc.Metadata = descMeta
	return desc
}

// buildVariables returns a map holding prompt field values based
// on a struct or a pointer to a struct. The struct value should have
// JSON tags that correspond to the Prompt's input schema.
// Only exported fields of the struct will be used.
func buildVariables(variables any) (map[string]any, error) {
	if variables == nil {
		return nil, nil
	}

	v := reflect.Indirect(reflect.ValueOf(variables))
	if v.Kind() == reflect.Map {
		// ensure JSON tags are taken in consideration (allowing snake case fields)
		jsonData, err := json.Marshal(variables)
		if err != nil {
			return nil, fmt.Errorf("unable to marshal prompt field values: %w", err)
		}
		var resultVariables map[string]any
		if err := json.Unmarshal(jsonData, &resultVariables); err != nil {
			return nil, fmt.Errorf("unable to unmarshal prompt field values: %w", err)
		}
		return resultVariables, nil
	}
	if v.Kind() != reflect.Struct {
		return nil, status.Errorf(status.ErrInvalidArgument, "prompt input must be a struct, a pointer to one, or a map")
	}
	vt := v.Type()

	// TODO: Verify the struct with p.opts.Config.InputSchema.

	m := make(map[string]any)

fieldLoop:
	for i := range vt.NumField() {
		ft := vt.Field(i)
		if ft.PkgPath != "" {
			continue
		}

		jsonTag := ft.Tag.Get("json")
		jsonName, rest, _ := strings.Cut(jsonTag, ",")
		if jsonName == "" {
			jsonName = ft.Name
		}

		vf := v.Field(i)

		// If the field is the zero value, and omitempty is set,
		// don't pass it as a prompt input variable.
		if vf.IsZero() {
			for rest != "" {
				var key string
				key, rest, _ = strings.Cut(rest, ",")
				if key == "omitempty" {
					continue fieldLoop
				}
			}
		}

		m[jsonName] = vf.Interface()
	}

	return m, nil
}

// buildRequest prepares a [GenerateActionOptions] based on the prompt,
// using the input variables and other information in the [Prompt].
func (p *Prompt[In, Out, Stream]) buildRequest(ctx context.Context, input any) (*GenerateActionOptions, error) {
	// Only the text options need template variables; content functions receive
	// the raw input.
	var m map[string]any
	var err error
	if p.opts.SystemText != nil || p.opts.PromptText != nil || p.opts.MessagesText != nil {
		m, err = buildVariables(input)
		if err != nil {
			return nil, err
		}
	}

	dp := p.g.reg.cloneDotprompt()

	messages := []*Message{}
	messages, err = renderSystemPrompt(ctx, p.opts, messages, m, input, dp)
	if err != nil {
		return nil, err
	}
	messages, err = renderMessages(ctx, p.opts, messages, m, input, dp)
	if err != nil {
		return nil, err
	}
	messages, err = renderUserPrompt(ctx, p.opts, messages, m, input, dp)
	if err != nil {
		return nil, err
	}

	var tools []string
	for _, t := range p.opts.Tools {
		tools = append(tools, t.Name())
	}

	var resources []string
	for _, res := range p.opts.Resources {
		resources = append(resources, res.Name())
	}

	config := p.opts.Config
	if modelRef, ok := p.opts.Model.(ModelRef); ok && config == nil {
		config = modelRef.Config()
	}

	var modelName string
	if p.opts.Model != nil {
		modelName = p.opts.Model.Name()
	}

	outputSchema, err := resolveSchema(p.g.reg, p.opts.OutputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "invalid output schema for prompt %q: %w", p.Name(), err)
	}

	useRefs, err := configsToRefs(p.opts.Use)
	if err != nil {
		return nil, fmt.Errorf("prompt %q: %w", p.Name(), err)
	}

	docs := p.opts.Documents
	// Skipped when the execution supplies its own documents, which replace
	// these: running a retrieval query for a discarded result is waste.
	if p.opts.DocsFn != nil && !promptDocsOverridden(ctx) {
		computed, err := p.opts.DocsFn(ctx, input)
		if err != nil {
			return nil, fmt.Errorf("prompt %q: resolving docs: %w", p.Name(), err)
		}
		// Concat rather than append: p.opts.Documents is reused by every execution,
		// so appending would write into the spare capacity behind it.
		docs = slices.Concat(docs, computed)
	}

	return &GenerateActionOptions{
		Model:              modelName,
		Config:             config,
		ToolChoice:         p.opts.ToolChoice,
		MaxTurns:           p.opts.MaxTurns,
		ReturnToolRequests: p.opts.ReturnToolRequests != nil && *p.opts.ReturnToolRequests,
		Messages:           messages,
		Docs:               docs,
		Tools:              tools,
		Resources:          resources,
		Use:                useRefs,
		Output: &GenerateActionOutputConfig{
			Format:       p.opts.OutputFormat,
			JsonSchema:   outputSchema,
			Instructions: p.opts.OutputInstructions,
			Constrained:  !p.opts.CustomConstrained,
		},
	}, nil
}

// renderSystemPrompt renders a system prompt message. Text from [WithSystem]
// is compiled against the input; content from a function is used verbatim,
// since compiling it would reinterpret computed text as a template.
func renderSystemPrompt(ctx context.Context, opts promptOptions, messages []*Message, input map[string]any, raw any, dp *dotprompt.Dotprompt) ([]*Message, error) {
	if opts.SystemFn != nil {
		parts, err := opts.SystemFn(ctx, raw)
		if err != nil {
			return nil, err
		}
		if len(parts) == 0 {
			return messages, nil
		}
		return append(messages, &Message{Role: RoleSystem, Content: parts}), nil
	}

	if opts.SystemText == nil {
		return messages, nil
	}

	rendered, err := renderSingleMessage(ctx, opts, *opts.SystemText, input, dp, "WithSystem", RoleSystem)
	if err != nil {
		return nil, err
	}

	return append(messages, rendered), nil
}

// roleMarkerPattern matches a {{role ...}} helper call in template source.
// Checking the source rather than the rendered messages is what makes the check
// exact: dotprompt starts every render as a user message, so a rendered user
// role is indistinguishable from an explicit {{role "user"}}.
var roleMarkerPattern = regexp.MustCompile(`\{\{~?\s*role\s`)

// renderSingleMessage renders template text that fills exactly one message of
// role want, naming option in the error when the template asks for anything
// else. The role is the slot's, not the template's: the rest of the
// conversation is positioned against these two messages.
func renderSingleMessage(ctx context.Context, opts promptOptions, text string, input map[string]any, dp *dotprompt.Dotprompt, option string, want Role) (*Message, error) {
	if roleMarkerPattern.MatchString(text) {
		return nil, status.Errorf(status.ErrInvalidArgument,
			"%s contains a {{role}} marker: it fills a single %s message whose role is fixed, so use WithMessagesTemplate to write turns",
			option, want)
	}

	rendered, err := renderPrompt(ctx, opts, text, input, nil, dp)
	if err != nil {
		return nil, err
	}
	if len(rendered) != 1 {
		return nil, status.Errorf(status.ErrInvalidArgument,
			"%s produced %d messages, want 1: its template fills a single message, so use WithMessagesTemplate for a multi-turn template",
			option, len(rendered))
	}
	if got := rendered[0].Role; got != want && got != RoleUser {
		// Belt and braces for a marker the pattern did not catch: RoleUser is
		// dotprompt's default and so carries no intent.
		return nil, status.Errorf(status.ErrInvalidArgument,
			"%s produced a %s message, want %s: use WithMessagesTemplate to write turns with other roles",
			option, got, want)
	}

	rendered[0].Role = want
	return rendered[0], nil
}

// renderUserPrompt renders a user prompt message, following the same rules as
// [renderSystemPrompt].
func renderUserPrompt(ctx context.Context, opts promptOptions, messages []*Message, input map[string]any, raw any, dp *dotprompt.Dotprompt) ([]*Message, error) {
	if opts.PromptFn != nil {
		parts, err := opts.PromptFn(ctx, raw)
		if err != nil {
			return nil, err
		}
		if len(parts) == 0 {
			return messages, nil
		}
		return append(messages, &Message{Role: RoleUser, Content: parts}), nil
	}

	if opts.PromptText == nil {
		return messages, nil
	}

	rendered, err := renderSingleMessage(ctx, opts, *opts.PromptText, input, dp, "WithPrompt", RoleUser)
	if err != nil {
		return nil, err
	}

	return append(messages, rendered), nil
}

// renderMessages appends the messages that sit between the system and user
// prompts.
//
// A prompt that declares its own conversation owns the messages supplied at
// execution time, because only it knows where its few-shot examples end and a
// real conversation begins, so it must place them itself. A prompt that
// declares none gets them here, in the middle.
//
// Only [WithMessagesTemplate] text is compiled. Messages are used verbatim, so
// history containing literal braces passes through untouched.
func renderMessages(ctx context.Context, opts promptOptions, messages []*Message, input map[string]any, raw any, dp *dotprompt.Dotprompt) ([]*Message, error) {
	history := HistoryFromContext(ctx)

	if opts.MessagesFn == nil && opts.MessagesText == nil {
		return appendMessageClones(messages, history), nil
	}

	// The template and the verbatim messages are mutually exclusive, so at most
	// one of these runs. Only the template places the caller's history, at
	// {{history}}; a function reaches it through HistoryFromContext instead.
	if opts.MessagesText != nil {
		rendered, err := renderPrompt(ctx, opts, *opts.MessagesText, input, history, dp)
		if err != nil {
			return nil, err
		}
		// The renderer built these fresh, and cloned the history it spliced in.
		return append(messages, rendered...), nil
	}
	msgs, err := opts.MessagesFn(ctx, raw)
	if err != nil {
		return nil, err
	}
	messages = appendMessageClones(messages, compactMessages(msgs))

	return messages, nil
}

// compactMessages returns src without its nil entries, or src itself when it
// has none. A conversation arrives from a caller-owned slice or a user-written
// function, and a nil in one has no representation downstream: the template
// renderer dereferences it, and every other path carries it as far as the
// action's output schema, which rejects it as a null message.
//
// Drop them where the conversation enters, never later. [renderPrompt] hands
// dotprompt one placeholder per message and restores the originals by position,
// so a filter applied to only one of those two lists shifts the rest.
func compactMessages(src []*Message) []*Message {
	if !slices.Contains(src, nil) {
		return src
	}
	out := make([]*Message, 0, len(src))
	for _, m := range src {
		if m != nil {
			out = append(out, m)
		}
	}
	return out
}

// appendMessageClones appends a clone of each message in src to dst.
//
// Everything spliced into a request is cloned, because later stages mutate
// messages in place, as middleware does when it stamps metadata. The originals
// belong to someone else: [WithMessages] messages are stored on the prompt and
// reused by every execution, and history typically aliases a session or the
// caller's own slice. [Message.Clone] copies the Content slice and Metadata map
// too, since appending to a shared array or writing a shared map races even
// when the [Message] itself is fresh.
func appendMessageClones(dst []*Message, src []*Message) []*Message {
	for _, msg := range src {
		dst = append(dst, msg.Clone())
	}
	return dst
}

// renderPrompt renders a prompt template using dotprompt functionalities.
//
// history is the conversation the template may place, at {{history}} or, absent
// that, before the template's final user message. Only the conversation slot
// passes it; the single-message slots have nowhere to put it.
func renderPrompt(ctx context.Context, opts promptOptions, templateText string, input map[string]any, history []*Message, dp *dotprompt.Dotprompt) ([]*Message, error) {
	renderedFunc, err := dp.Compile(templateText, &dotprompt.PromptMetadata{})
	if err != nil {
		return nil, err
	}

	return renderDotpromptToMessages(ctx, renderedFunc, input, history, &dotprompt.PromptMetadata{
		Input: dotprompt.PromptMetadataInput{
			Default: opts.DefaultInput,
		},
	})
}

// renderDotpromptToMessages executes a dotprompt prompt function and converts the result to a slice of messages
func renderDotpromptToMessages(ctx context.Context, promptFn dotprompt.PromptFunction, input map[string]any, history []*Message, additionalMetadata *dotprompt.PromptMetadata) ([]*Message, error) {
	// Prepare the context for rendering
	templateContext := map[string]any{}
	maps.Copy(templateContext, actionContextTemplateValues(ctx))

	// Inject session state if available (accessible via {{@state.field}} in templates)
	if state := base.PromptStateFromContext(ctx); state != nil {
		templateContext["state"] = state
	}

	// Call the prompt function with the input and context
	rendered, err := promptFn(&dotprompt.DataArgument{
		Input:    input,
		Messages: toDotpromptMessages(history),
		Context:  templateContext,
	}, additionalMetadata)
	if err != nil {
		return nil, fmt.Errorf("failed to render prompt: %w", err)
	}

	convertedMessages := []*Message{}
	historyIdx := 0
	for _, message := range rendered.Messages {
		// Restore the original rather than converting the stand-in back: a
		// message carries part kinds dotprompt cannot represent, such as tool
		// requests and resources, which a round trip would drop.
		if message.Metadata["purpose"] == "history" && historyIdx < len(history) {
			convertedMessages = append(convertedMessages, history[historyIdx].Clone())
			historyIdx++
			continue
		}
		parts, err := convertToPartPointers(message.Content)
		if err != nil {
			return nil, fmt.Errorf("failed to convert parts: %w", err)
		}
		role := Role(message.Role)
		convertedMessages = append(convertedMessages, &Message{
			Role:    role,
			Content: parts,
		})
	}

	return convertedMessages, nil
}

// toDotpromptMessages converts history into the messages dotprompt places for
// {{history}}.
//
// Only the roles have to be faithful: the content is a stand-in, since
// renderDotpromptToMessages restores each original once dotprompt has decided
// where it goes. They are marked as history on the way in because dotprompt
// marks them itself only at {{history}}, not when it inserts them before the
// final user message, and the restore has to recognize them either way.
func toDotpromptMessages(history []*Message) []dotprompt.Message {
	if len(history) == 0 {
		return nil
	}
	msgs := make([]dotprompt.Message, 0, len(history))
	for _, m := range history {
		content := make([]dotprompt.Part, 0, len(m.Content))
		for _, p := range m.Content {
			text := ""
			if p.IsText() {
				text = p.Text
			}
			content = append(content, &dotprompt.TextPart{Text: text})
		}
		msgs = append(msgs, dotprompt.Message{
			Role:        dotprompt.Role(m.Role),
			Content:     content,
			HasMetadata: dotprompt.HasMetadata{Metadata: map[string]any{"purpose": "history"}},
		})
	}
	return msgs
}

// convertToPartPointers converts []dotprompt.Part to []*Part
func convertToPartPointers(parts []dotprompt.Part) ([]*Part, error) {
	result := make([]*Part, len(parts))
	for i, part := range parts {
		switch p := part.(type) {
		case *dotprompt.TextPart:
			if p.Text != "" {
				result[i] = NewTextPart(p.Text)
			}
		case *dotprompt.MediaPart:
			ct, data, err := contentType(p.Media.ContentType, p.Media.URL)
			if err != nil {
				return nil, err
			}
			result[i] = NewMediaPart(ct, string(data))
		}
	}
	return result, nil
}

// LoadPromptDirFromFS loads all `.prompt` files from the filesystem `fsys`
// into g, associating them with the given `namespace`.
// Files starting with `_` are treated as partials and are not registered as
// executable prompts but can be included in other prompts.
//
// The `fsys` parameter should be an [fs.FS] implementation (e.g., [embed.FS]).
// The `dir` parameter specifies the directory within the filesystem where
// prompts are located (e.g., "prompts" if using `//go:embed prompts/*`).
// The `namespace` acts as a prefix to the prompt name (e.g., namespace "myApp" and
// file "greeting.prompt" results in prompt name "myApp/greeting"). Use an empty
// string for no namespace.
//
// A prompt file name.prompt in a subdirectory sub registers as "sub/name". [LookupPrompt]
// also finds it as "name" if no other prompt has that name; see there.
//
// A partial file _name.prompt in a subdirectory sub registers as "sub/name". It also
// registers as "name" if no other partial has that name yet. Root-level partials load
// first, so they keep their name. When two nested partials share a base name, only the
// first one in walk order gets the short name; reference the others by the full name.
//
// It returns an error for the first prompt or partial file that cannot be read
// or parsed; the files loaded before it stay registered.
//
// This function provides an alternative to [LoadPromptDir] for loading prompts
// from embedded filesystems, enabling self-contained binaries without external
// prompt files.
//
// Example:
//
//	import "embed"
//
//	//go:embed prompts/*
//	var promptsFS embed.FS
//
//	func main() {
//		g, err := genkit.Init(ctx)
//		if err != nil {
//			log.Fatal(err)
//		}
//		if err := genkit.LoadPromptDirFromFS(g, promptsFS, "prompts", "myNamespace"); err != nil {
//			log.Fatal(err)
//		}
//	}
func LoadPromptDirFromFS(g *Genkit, fsys fs.FS, dir, namespace string) error {
	if fsys == nil {
		return errors.New("LoadPromptDirFromFS: no prompt filesystem provided")
	}

	if _, err := fs.Stat(fsys, dir); err != nil {
		return fmt.Errorf("failed to access prompt directory %q in filesystem: %w", dir, err)
	}

	return loadPromptDirFromFS(g, fsys, dir, "", namespace, g.reg.cloneDotprompt().Partials)
}

// loadPromptDirFromFS loads the prompts and partials in root/subdir, then recurses
// into its subdirectories. partials holds every partial name registered so far and
// is updated as the walk registers more.
func loadPromptDirFromFS(g *Genkit, fsys fs.FS, root, subdir, namespace string, partials map[string]string) error {
	dir := path.Join(root, subdir)
	entries, err := fs.ReadDir(fsys, dir)
	if err != nil {
		return fmt.Errorf("failed to read prompt directory %q: %w", dir, err)
	}

	// Files load before subdirectories so that a shallower file claims its short
	// name first. fs.ReadDir returns entries sorted by name.
	for _, entry := range entries {
		filename := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(filename, ".prompt") {
			continue
		}
		if !strings.HasPrefix(filename, "_") {
			p, err := loadPromptFromFS(g, fsys, root, path.Join(subdir, filename), namespace)
			if err != nil {
				return err
			}
			if subdir != "" {
				shortName, variant := splitVariant(strings.TrimSuffix(filename, ".prompt"))
				registerPromptFallback(g, p.Name(), promptKey(shortName, variant, namespace))
			}
			continue
		}

		filePath := path.Join(dir, filename)
		data, err := fs.ReadFile(fsys, filePath)
		if err != nil {
			return fmt.Errorf("failed to read prompt partial file %q: %w", filePath, err)
		}
		source := string(data)
		shortName := strings.TrimSuffix(filename[1:], ".prompt")
		names := []string{path.Join(subdir, shortName)}
		if subdir != "" {
			if _, ok := partials[shortName]; ok {
				slog.Debug("dotprompt partial short name is taken, registering full name only", "partial", names[0], "file", filePath)
			} else {
				names = append(names, shortName)
			}
		}
		for _, name := range names {
			g.reg.registerPartial(name, source)
			partials[name] = source
			slog.Debug("registered dotprompt partial", "partial", name, "file", filePath)
		}
	}

	for _, entry := range entries {
		if entry.IsDir() {
			if err := loadPromptDirFromFS(g, fsys, root, path.Join(subdir, entry.Name()), namespace, partials); err != nil {
				return err
			}
		}
	}
	return nil
}

// LoadPromptFromFS loads a single prompt from a filesystem into g and returns
// the resulting untyped [TextPrompt].
// The fsys parameter should be an fs.FS implementation (e.g., embed.FS or os.DirFS).
// The filePath parameter specifies the path to the prompt file within fsys.
//
// The prompt is named after the file alone, as with [LoadPrompt]: namespace
// "myApp" and filePath "prompts/support/greeting.prompt" result in prompt name
// "myApp/greeting". The directories in filePath do not become part of the
// name, because LoadPromptFromFS cannot tell which of them is the prompt root.
// To name prompts after their path below a root, as "support/greeting", load
// the root with [LoadPromptDirFromFS].
func LoadPromptFromFS(g *Genkit, fsys fs.FS, filePath, namespace string) (*TextPrompt[any], error) {
	dir, filename := path.Split(filePath)
	if dir == "" {
		dir = "."
	} else {
		dir = path.Clean(dir)
	}
	return loadPromptFromFS(g, fsys, dir, filename, namespace)
}

func loadPromptFromFS(g *Genkit, fsys fs.FS, dir, filename, namespace string) (*TextPrompt[any], error) {
	name := strings.TrimSuffix(filename, ".prompt")

	sourceFile := path.Join(dir, filename)
	source, err := fs.ReadFile(fsys, sourceFile)
	if err != nil {
		return nil, fmt.Errorf("failed to read prompt file %q: %w", sourceFile, err)
	}

	p, err := LoadPromptFromSource(g, string(source), name, namespace)
	if err != nil {
		return nil, fmt.Errorf("failed to load prompt file %q: %w", sourceFile, err)
	}

	slog.Debug("registered dotprompt", "prompt", p.Name(), "file", sourceFile)
	return p, nil
}

// registerPromptFallback lets [LookupPrompt] find the prompt named name by
// shortName, unless another fallback already has that name. A prompt actually
// named shortName always wins at lookup.
func registerPromptFallback(g *Genkit, name, shortName string) {
	if g.reg.lookupValue(promptFallbackPrefix+shortName) != nil {
		slog.Debug("dotprompt file name is taken, prompt is reachable by its full name only", "prompt", name, "taken", shortName)
		return
	}
	g.reg.registerValue(promptFallbackPrefix+shortName, &promptFallback{name: name})
}

// LoadPromptFromSource loads a prompt from raw `.prompt` file content (frontmatter + template)
// into g and returns the resulting untyped [TextPrompt].
//
// The `source` parameter should contain the complete `.prompt` file text, including
// the YAML frontmatter (delimited by `---`) and the template body.
// The `name` parameter is the prompt name, which may include a variant suffix
// (e.g., "greeting" or "greeting.formal").
// The `namespace` acts as a prefix to the prompt name. Use an empty string for no namespace.
//
// This is useful for loading prompts from sources other than the filesystem,
// such as databases, environment variables, or embedded strings.
//
// Example:
//
//	promptSource := `---
//	model: googleai/gemini-3-flash-preview
//	input:
//	  schema:
//	    name: string
//	---
//	Hello, {{name}}!
//	`
//
//	prompt, err := genkit.LoadPromptFromSource(g, promptSource, "greeting", "myApp")
//	if err != nil {
//		log.Fatalf("Failed to load prompt: %v", err)
//	}
//
//	text, _, err := prompt.Execute(ctx, map[string]any{"name": "World"})
//	// ...
func LoadPromptFromSource(g *Genkit, source, name, namespace string) (*TextPrompt[any], error) {
	name, variant := splitVariant(name)

	dp := g.reg.cloneDotprompt()

	parsedPrompt, err := dp.Parse(source)
	if err != nil {
		return nil, fmt.Errorf("failed to parse dotprompt: %w", err)
	}

	metadata, err := dp.RenderMetadata(source, &parsedPrompt.PromptMetadata)
	if err != nil {
		return nil, fmt.Errorf("failed to render dotprompt metadata: %w", err)
	}

	toolRefs := make([]ToolArg, len(metadata.Tools))
	for i, tool := range metadata.Tools {
		toolRefs[i] = ToolName(tool)
	}

	promptOptMetadata := metadata.Metadata
	if promptOptMetadata == nil {
		promptOptMetadata = make(map[string]any)
	}

	var promptMetadata map[string]any
	if m, ok := promptOptMetadata["prompt"].(map[string]any); ok {
		promptMetadata = m
	} else {
		promptMetadata = make(map[string]any)
	}
	promptMetadata["template"] = parsedPrompt.Template
	if variant != "" {
		promptMetadata["variant"] = variant
	}
	promptOptMetadata["prompt"] = promptMetadata
	promptOptMetadata["type"] = ActionTypeExecutablePrompt

	opts := &promptOptions{
		commonGenOptions: commonGenOptions{
			configOptions: configOptions{
				Config: (map[string]any)(metadata.Config),
			},
			Model: NewModelRef(metadata.Model, nil),
			Tools: toolRefs,
		},
		inputOptions: inputOptions{
			DefaultInput: metadata.Input.Default,
		},
		Metadata:    promptOptMetadata,
		Description: metadata.Description,
	}

	if toolChoice, ok := metadata.Raw["toolChoice"].(ToolChoice); ok {
		opts.ToolChoice = toolChoice
	}

	if maxTurns, ok := metadata.Raw["maxTurns"].(uint64); ok {
		opts.MaxTurns = int(maxTurns)
	}

	if returnToolRequests, ok := metadata.Raw["returnToolRequests"].(bool); ok {
		opts.ReturnToolRequests = &returnToolRequests
	}

	if uses, err := parseDotpromptUse(metadata.Raw["use"]); err != nil {
		return nil, fmt.Errorf("prompt %q: %w", name, err)
	} else if len(uses) > 0 {
		opts.Use = uses
	}

	if resRefs, err := parseDotpromptResources(metadata.Raw["resources"]); err != nil {
		return nil, fmt.Errorf("prompt %q: %w", name, err)
	} else if len(resRefs) > 0 {
		opts.Resources = resRefs
	}

	if inputSchema, ok := metadata.Input.Schema.(*jsonschema.Schema); ok {
		if inputSchema.Ref != "" {
			opts.InputSchema = schema.Ref(inputSchema.Ref)
		} else {
			opts.InputSchema = base.SchemaAsMap(inputSchema)
		}
	}

	if inputSchema, ok := metadata.Input.Schema.(map[string]any); ok {
		if ref, ok := inputSchema["$ref"].(string); ok {
			opts.InputSchema = schema.Ref(ref)
		} else {
			opts.InputSchema = inputSchema
		}
	}

	if metadata.Output.Format != "" {
		opts.OutputFormat = metadata.Output.Format
	}

	if outputSchema, ok := metadata.Output.Schema.(*jsonschema.Schema); ok {
		if outputSchema.Ref != "" {
			opts.OutputSchema = schema.Ref(outputSchema.Ref)
		} else {
			opts.OutputSchema = base.SchemaAsMap(outputSchema)
		}
		if opts.OutputFormat == "" {
			opts.OutputFormat = OutputFormatJSON
		}
	}

	if outputSchema, ok := metadata.Output.Schema.(map[string]any); ok {
		if ref, ok := outputSchema["$ref"].(string); ok {
			opts.OutputSchema = schema.Ref(ref)
		} else {
			opts.OutputSchema = outputSchema
		}
		if opts.OutputFormat == "" {
			opts.OutputFormat = OutputFormatJSON
		}
	}

	key := promptKey(name, variant, namespace)

	prompt := DefinePrompt[any](g, key, opts, WithMessagesTemplate(parsedPrompt.Template))

	return prompt, nil
}

// parseDotpromptUse converts the value of the dotprompt `use:` frontmatter
// field into a slice of lazy [Middleware] references. Each entry may be a
// bare string (interpreted as a registered middleware name) or a map with
// `name` and optional `config`, the two shapes the frontmatter accepts.
// Returns nil if the input is nil or an empty slice.
func parseDotpromptUse(raw any) ([]Middleware, error) {
	if raw == nil {
		return nil, nil
	}
	entries, ok := raw.([]any)
	if !ok {
		return nil, status.Errorf(status.ErrInvalidArgument, "`use` must be a list, got %T", raw)
	}
	uses := make([]Middleware, 0, len(entries))
	for i, entry := range entries {
		switch v := entry.(type) {
		case string:
			if v == "" {
				return nil, status.Errorf(status.ErrInvalidArgument, "`use[%d]` is an empty string", i)
			}
			uses = append(uses, middlewareRefArg{name: v})
		case map[string]any:
			name, _ := v["name"].(string)
			if name == "" {
				return nil, status.Errorf(status.ErrInvalidArgument, "`use[%d]` is missing required `name` field", i)
			}
			uses = append(uses, middlewareRefArg{name: name, config: v["config"]})
		default:
			return nil, status.Errorf(status.ErrInvalidArgument, "`use[%d]` must be a string or map, got %T", i, entry)
		}
	}
	return uses, nil
}

// parseDotpromptResources converts the value of the dotprompt `resources:`
// frontmatter field into a slice of [ResourceName] references.
func parseDotpromptResources(raw any) ([]ResourceArg, error) {
	if raw == nil {
		return nil, nil
	}
	entries, ok := raw.([]any)
	if !ok {
		return nil, status.Errorf(status.ErrInvalidArgument, "`resources` must be a list, got %T", raw)
	}
	resources := make([]ResourceArg, 0, len(entries))
	for i, entry := range entries {
		s, ok := entry.(string)
		if !ok {
			return nil, status.Errorf(status.ErrInvalidArgument, "`resources[%d]` must be a string, got %T", i, entry)
		}
		if s == "" {
			return nil, status.Errorf(status.ErrInvalidArgument, "`resources[%d]` is an empty string", i)
		}
		resources = append(resources, ResourceName(s))
	}
	return resources, nil
}

// LoadPromptDir loads all `.prompt` files from the specified directory `dir`
// into g, associating them with the given `namespace`.
// Files starting with `_` are treated as partials and are not registered as
// executable prompts but can be included in other prompts.
//
// If `dir` is empty, it defaults to "./prompts". If the directory doesn't exist,
// it logs a debug message (if using the default) or returns an error (if
// specified). It also returns an error for the first prompt or partial file
// that cannot be read or parsed.
// The `namespace` acts as a prefix to the prompt name (e.g., namespace "myApp" and
// file "greeting.prompt" results in prompt name "myApp/greeting"). Use an empty
// string for no namespace. A file in a subdirectory is named after its path:
// "support/greeting.prompt" results in "myApp/support/greeting".
//
// This function is often called implicitly by [Init] using the directory specified
// by [WithPromptDir], but can be called explicitly to load prompts from other
// locations or with different namespaces.
func LoadPromptDir(g *Genkit, dir string, namespace string) error {
	return loadPromptDirOS(g, dir, namespace)
}

// LoadPrompt loads a single `.prompt` file specified by `filePath` into g,
// associating it with the given `namespace`, and returns the resulting
// untyped [TextPrompt].
//
// The `filePath` should be the full path to the `.prompt` file.
// The `namespace` acts as a prefix to the prompt name (e.g., namespace "myApp" and
// path "/path/to/greeting.prompt" results in prompt name "myApp/greeting"). Use an
// empty string for no namespace.
//
// This provides a way to load specific prompt files programmatically, outside of the
// automatic loading done by [Init] or [LoadPromptDir].
//
// Example:
//
//	// Load a specific prompt file with a namespace
//	customPrompt, err := genkit.LoadPrompt(g, "./prompts/analyzer.prompt", "analysis")
//	if err != nil {
//		log.Fatalf("loading the analyzer prompt: %v", err)
//	}
//
//	// Execute the loaded prompt
//	text, _, err := customPrompt.Execute(ctx, map[string]any{"text": "some data"})
//	// ... handle response and error ...
func LoadPrompt(g *Genkit, filePath, namespace string) (*TextPrompt[any], error) {
	dir, filename := filepath.Split(filePath)
	if dir == "" {
		dir = "."
	} else {
		dir = filepath.Clean(dir)
	}
	return loadPromptFromFS(g, os.DirFS(dir), ".", filename, namespace)
}

// splitVariant splits a prompt name such as "support/main.casual" into its name
// and variant. The variant follows the first dot of the last path segment, so a
// directory such as "v1.0/" stays part of the name.
func splitVariant(name string) (string, string) {
	dir, base := path.Split(name)
	base, variant, _ := strings.Cut(base, ".")
	return dir + base, variant
}

// promptKey generates a unique key for the prompt in the registry.
func promptKey(name string, variant string, namespace string) string {
	if namespace != "" {
		return fmt.Sprintf("%s/%s%s", namespace, name, variantKey(variant))
	}
	return fmt.Sprintf("%s%s", name, variantKey(variant))
}

// variantKey formats the variant part of the key.
func variantKey(variant string) string {
	if variant != "" {
		return fmt.Sprintf(".%s", variant)
	}
	return ""
}

// contentType determines the MIME content type of the given data URI
func contentType(ct, uri string) (string, []byte, error) {
	if uri == "" {
		return "", nil, status.Errorf(ErrInvalidPart, "found empty URI in part")
	}

	if strings.HasPrefix(uri, "gs://") || strings.HasPrefix(uri, "http") {
		// The content type may be unknown at render time for URL-based media.
		// For http(s) URLs the download middleware fetches the resource and
		// fills in the content type; for gs:// and other natively-supported
		// URLs (e.g. YouTube) the model resolves it. Defer content-type
		// validation to the model/plugin layer instead of failing to render
		// the prompt.
		return ct, []byte(uri), nil
	}
	if contents, isData := strings.CutPrefix(uri, "data:"); isData {
		prefix, _, found := strings.Cut(contents, ",")
		if !found {
			return "", nil, status.Errorf(ErrInvalidPart, "failed to parse data URI: missing comma")
		}

		if p, isBase64 := strings.CutSuffix(prefix, ";base64"); isBase64 {
			if ct == "" {
				ct = p
			}
			return ct, []byte(uri), nil
		}
	}

	return "", nil, status.Errorf(ErrInvalidPart, "uri content type not found")
}

// promptHistoryKey carries the messages passed to [Prompt.Execute] so a
// prompt's own content functions can read them. A prompt is an action whose
// only input is the prompt input, so execution options cannot be threaded
// through the call directly.
var promptHistoryKey = base.NewContextKey[[]*Message]()

// promptDocsOverrideKey marks that the execution supplies its own documents,
// telling buildRequest to skip a [WithDocsFn] whose result would be discarded.
var promptDocsOverrideKey = base.NewContextKey[bool]()

// withPromptDocsOverride returns ctx marked so that rendering skips the
// prompt's docs function.
func withPromptDocsOverride(ctx context.Context) context.Context {
	return promptDocsOverrideKey.NewContext(ctx, true)
}

// promptDocsOverridden reports whether the execution supplies its own
// documents.
func promptDocsOverridden(ctx context.Context) bool {
	return promptDocsOverrideKey.FromContext(ctx)
}

// withPromptHistory returns ctx carrying the messages supplied at execution
// time, for [HistoryFromContext] to return. Nil messages are dropped on the way
// in, so every reader, rendering and a prompt's own content functions alike,
// sees the same usable conversation.
func withPromptHistory(ctx context.Context, messages []*Message) context.Context {
	return promptHistoryKey.NewContext(ctx, compactMessages(messages))
}

// NewHistoryContext returns ctx carrying a conversation for the next
// [Prompt.Render] call to place, and is what [HistoryFromContext] reads back.
//
// [Prompt.Execute] does this itself, so its callers never need it. It is for
// code that drives a prompt by hand, pairing Render with [GenerateWithRequest],
// and still wants the prompt to decide where the conversation goes. The agent
// runtime is the main example.
//
// Scope the returned context to the Render call. Generation should run on the
// original, so the conversation does not ride along into tool handlers and
// prompts executed inside the generate loop.
//
// The messages are not copied; Render clones what it places into the request.
// Nil entries are dropped.
func NewHistoryContext(ctx context.Context, messages []*Message) context.Context {
	return withPromptHistory(ctx, messages)
}

// HistoryFromContext returns the conversation history passed to
// [Prompt.Execute] via [WithMessages] or [WithMessagesFn], or nil if there is
// none.
//
// Call it from a prompt's own content functions, where it is the function-form
// counterpart of {{history}}. A prompt that declares a conversation owns the
// history: the caller's messages are not appended on top, so a function that
// wants them must read them here and return them, which is what makes
// summarizing or truncating possible. A prompt that declares no messages of its
// own has the caller's history used as the conversation directly.
//
// The returned slice is the caller's; treat it as read-only.
func HistoryFromContext(ctx context.Context) []*Message {
	return promptHistoryKey.FromContext(ctx)
}
