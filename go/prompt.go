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
	"math"
	"math/bits"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"github.com/google/dotprompt/go/dotprompt"
	"github.com/invopop/jsonschema"
)

// AnyPrompt is the type-erased view of a [Prompt]. Every [TextPrompt] and
// [DataPrompt] satisfies it, regardless of its input and output types.
type AnyPrompt interface {
	action.Any
	prompt()
}

// Prompt is an executable prompt with typed input and output.
//
// In is the input type, Out is the type Execute returns, and Stream is the
// type of a streamed chunk. The constructor fixes Stream, so it is never
// written by hand: [Genkit.DefinePrompt] makes a [TextPrompt], whose output is the
// response text, and [Genkit.DefineDataPrompt] makes a [DataPrompt], whose output is
// parsed into Out. A prompt whose In is an interface type, such as the
// *TextPrompt[any] that [Genkit.LookupPrompt] returns, accepts any input value.
type Prompt[In, Out, Stream any] struct {
	regBinder
	action *action.Action[any, *GenerateActionRequest, struct{}] // named, not embedded; see Model
	opts   promptOptions                                         // what the prompt was defined with
	g      *Genkit
}

func (*Prompt[In, Out, Stream]) prompt() {}

var _ AnyPrompt = (*Prompt[any, any, any])(nil)

// newPromptHandle returns a Prompt over act, which may be nil until
// definePrompt sets it, resolving through r. Registering the prompt registers
// act.
func newPromptHandle[In, Out, Stream any](act *action.Action[any, *GenerateActionRequest, struct{}], g *Genkit) *Prompt[In, Out, Stream] {
	p := &Prompt[In, Out, Stream]{action: act, g: g}
	p.regBinder = base.NewRegisterBinder(p, func(reg any) { registerAction(reg.(*Genkit), p.action) })
	return p
}

// TextPrompt is a prompt that produces text. Execute returns the response
// text, and ExecuteStream yields each [ModelResponseChunk] as the model sends
// it. [Genkit.DefinePrompt] and [Genkit.LookupPrompt] return it.
type TextPrompt[In any] = Prompt[In, string, *ModelResponseChunk]

// DataPrompt is a prompt that produces structured output of type Out. Execute
// returns the parsed output, and ExecuteStream yields the output parsed so
// far. [Genkit.DefineDataPrompt] and [Genkit.LookupDataPrompt] return it.
type DataPrompt[In, Out any] = Prompt[In, Out, Out]

// DefinePrompt defines a prompt with input type In and text output, registers
// it on g as an [action.Action] of type [action.TypeExecutablePrompt], and returns a
// [TextPrompt]. The input schema is inferred from In unless an input schema
// option is given; an interface type such as any leaves the input untyped.
// Use [Genkit.DefineDataPrompt] for structured output instead.
//
// Run the prompt directly with [Prompt.Execute] or [Prompt.ExecuteStream], or
// render it into [GenerateActionRequest] with [Prompt.Render] and pass the
// result to [Genkit.GenerateWithRequest].
//
// # Options
//
//   - Model & config: [WithModel], [WithModelName], [WithConfig]
//   - Prompt content: [WithPrompt], [WithSystem], [WithMessagesTemplate] take
//     Dotprompt templates (a {{role}} marker is only allowed in
//     [WithMessagesTemplate]); [WithPromptParts], [WithSystemParts],
//     [WithMessages], and all ...Fn variants ([WithPromptFn],
//     [WithPromptPartsFn], [WithSystemFn], [WithSystemPartsFn],
//     [WithMessagesFn]) produce verbatim content (functions convert input to
//     their declared type or fail with [ErrInputTypeMismatch]).
//   - Schemas & output: [WithInputType], [WithInputSchema],
//     [WithInputSchemaName], [WithOutputType], [WithOutputSchema],
//     [WithOutputSchemaName], [WithOutputFormat], [WithOutputEnums]
//   - Tools, resources & middleware: [WithTools], [WithToolChoice],
//     [WithMaxTurns], [WithReturnToolRequests], [WithFailOnToolError],
//     [WithResources], [WithUse]
//   - Metadata: [WithDescription], [WithMetadata]
//
// Setting [WithMessages], [WithMessagesTemplate], or [WithMessagesFn] makes
// the prompt own conversation history passed to [Prompt.Execute] (place it
// with {{history}} or [HistoryFromContext]); otherwise Execute splices history
// between the system and user messages. Combining [WithMessagesTemplate] with
// [WithMessages] or [WithMessagesFn] panics.
//
// Example:
//
//	type GeoInput struct {
//		Country string `json:"country"`
//	}
//
//	capitalPrompt := g.DefinePrompt[GeoInput]("findCapital",
//		genkit.WithDescription("Finds the capital of a country."),
//		genkit.WithModelName("googlegenai/gemini-flash-latest"),
//		genkit.WithSystem("You are a helpful geography assistant."),
//		genkit.WithPrompt("What is the capital of {{country}}?"),
//	)
//
//	text, _, err := capitalPrompt.Execute(ctx, GeoInput{Country: "France"})
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Println(text)
func (g *Genkit) DefinePrompt[In any](name string, opts ...PromptOption) *TextPrompt[In] {
	return definePrompt[In, string, *ModelResponseChunk]("DefinePrompt", g, name, opts)
}

// DefineDataPrompt creates a prompt with input of type In and output of type
// Out, registers it, and returns an executable [DataPrompt]. The input schema
// comes from In, and the output schema and JSON format come from Out, unless
// the matching schema option is given. An interface type such as any leaves
// that side untyped.
//
// DefineDataPrompt accepts the same options as [Genkit.DefinePrompt].
//
// Example:
//
//	type GeoInput struct {
//		Country string `json:"country"`
//	}
//	type GeoOutput struct {
//		Capital string `json:"capital"`
//	}
//
//	capitalPrompt := g.DefineDataPrompt[GeoInput, GeoOutput]("findCapital",
//		genkit.WithModelName("googlegenai/gemini-flash-latest"),
//		genkit.WithSystem("You are a helpful geography assistant."),
//		genkit.WithPrompt("What is the capital of {{country}}?"),
//	)
//
//	output, _, err := capitalPrompt.Execute(ctx, GeoInput{Country: "France"})
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Printf("Capital: %s\n", output.Capital)
func (g *Genkit) DefineDataPrompt[In, Out any](name string, opts ...PromptOption) *DataPrompt[In, Out] {
	return definePrompt[In, Out, Out]("DefineDataPrompt", g, name, opts)
}

// definePrompt is the shared body of [Genkit.DefinePrompt] and [Genkit.DefineDataPrompt].
func definePrompt[In, Out, Stream any](ctor string, g *Genkit, name string, opts []PromptOption) *Prompt[In, Out, Stream] {
	if name == "" {
		panic(ctor + ": name is required")
	}

	pOpts := &promptOptions{}
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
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
	p.opts.InputSchema = base.CloneMap(p.opts.InputSchema)
	p.opts.OutputSchema = base.CloneMap(p.opts.OutputSchema)
	p.opts.Config = base.CloneValue(p.opts.Config)
	p.opts.DefaultInput = base.CloneMap(p.opts.DefaultInput)
	p.opts.Use = cloneMiddlewareArgs(p.opts.Use)
	p.opts.Metadata = nil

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
		if base.IsNil(value) {
			continue
		}
		tools = append(tools, value.Name())
	}

	var resources []string
	for _, value := range pOpts.commonGenOptions.Resources {
		if base.IsNil(value) {
			continue
		}
		resources = append(resources, value.Name())
	}

	metadata := maps.Clone(pOpts.Metadata)
	if metadata == nil {
		metadata = map[string]any{}
	}
	delete(metadata, "description")
	metadata["type"] = action.TypeExecutablePrompt

	baseName, variant := splitVariant(name)

	use, err := configsToRefs(p.opts.Use)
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
		"maxTurns":     intVal(p.opts.MaxTurns),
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
		m = maps.Clone(m)
		maps.Copy(m, promptMetadata)
		metadata["prompt"] = m
	} else {
		metadata["prompt"] = promptMetadata
	}

	a := action.New(action.TypeExecutablePrompt, name, &action.Options{Description: p.opts.Description, Metadata: metadata, InputSchema: p.opts.InputSchema}, p.buildRequest)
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
// that a handle from [Genkit.LookupPrompt] executes with them too: the prompt's
// rendered request names its tools, and a toolset or an unregistered tool
// cannot be resolved by name.
const promptToolsPrefix = "/promptTools/"

// promptResourcesPrefix is the counterpart of [promptToolsPrefix] for
// resources and resource sets a prompt was defined with.
const promptResourcesPrefix = "/promptResources/"

// definedTools returns the tools the prompt was defined with: those of the
// handle [Genkit.DefinePrompt] returned, or those it recorded for a lookup.
func (p *Prompt[In, Out, Stream]) definedTools() []ToolArg {
	if len(p.opts.Tools) > 0 {
		return p.opts.Tools
	}
	tools, _ := p.g.reg.lookupValue(promptToolsPrefix + p.Name()).([]ToolArg)
	return tools
}

// definedResources returns the resources the prompt was defined with: those of
// the handle [Genkit.DefinePrompt] returned, or those it recorded for a lookup.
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

// promptFallbackPrefix keys the registry values that let [Genkit.LookupPrompt] find a
// prompt loaded from a subdirectory by its file name alone.
const promptFallbackPrefix = "/promptFallback/"

// promptFallback points a prompt's file name at its full name.
type promptFallback struct {
	name string    // full prompt name, such as "support/main"
	warn sync.Once // warns the first time a lookup uses the fallback
}

// LookupPrompt looks up a prompt registered by [Genkit.DefinePrompt] or
// [Genkit.DefineDataPrompt], or loaded from a .prompt file, by name (or full
// "/executable-prompt/<name>" action key). The prompt it returns is
// untyped: it accepts any input and returns the response text. Use
// [Genkit.LookupDataPrompt] to look a prompt up with static types instead.
// It returns nil if the prompt was not defined.
//
// A prompt that [Genkit.LoadPromptDir] loaded from a subdirectory is named after
// its path, such as "support/main". LookupPrompt also finds it by its file name
// alone, "main", when no other prompt has that name. That fallback logs a
// warning and goes away in the next major version.
func (g *Genkit) LookupPrompt(name string) *TextPrompt[any] {
	act := lookupPromptAction(g, name)
	if act == nil {
		return nil
	}
	return newPromptHandle[any, string, *ModelResponseChunk](act, g)
}

// lookupPromptAction resolves the action of the prompt named name, with the
// file-name fallback [Genkit.LookupPrompt] describes, or returns nil.
func lookupPromptAction(g *Genkit, name string) *action.Action[any, *GenerateActionRequest, struct{}] {
	bare, ok := base.NormalizeLookupName(name, string(action.TypeExecutablePrompt))
	if !ok {
		return nil
	}
	act := resolveActionFor[any, *GenerateActionRequest, struct{}](g, action.TypeExecutablePrompt, bare)
	if act == nil {
		f, ok := g.reg.lookupValue(promptFallbackPrefix + bare).(*promptFallback)
		if !ok {
			return nil
		}
		f.warn.Do(func() {
			slog.Warn("prompt looked up by its file name; use its full name, the file-name fallback is removed in the next major version", "name", bare, "prompt", f.name)
		})
		if act = resolveActionFor[any, *GenerateActionRequest, struct{}](g, action.TypeExecutablePrompt, f.name); act == nil {
			return nil
		}
	}
	return act
}

// LookupDataPrompt looks up a prompt by name (or full
// "/executable-prompt/<name>" action key), as [Genkit.LookupPrompt] does, and gives
// it static input and output types. It is how a prompt loaded from a .prompt
// file is used with Go types. The types are not checked against the schemas
// the prompt declares; the input is validated when the prompt runs.
// It returns nil if the prompt was not defined.
func (g *Genkit) LookupDataPrompt[In, Out any](name string) *DataPrompt[In, Out] {
	act := lookupPromptAction(g, name)
	if act == nil {
		return nil
	}
	return newPromptHandle[In, Out, Out](act, g)
}

// Execute renders the prompt with input and sends the result to the model the
// prompt names. It returns the output, the response text for a [TextPrompt]
// and the parsed value for a [DataPrompt], along with the full [ModelResponse].
//
// A nil input on a prompt whose In is an interface or pointer type renders
// with the default input from [WithInputType], if the prompt has one.
//
// A [TextPrompt] returns the response text as [Genkit.GenerateText] does. A
// [DataPrompt] follows [Genkit.GenerateData]: a refusal is an error, the output is
// the zero value of Out and the error is [ErrGenerationBlocked], carrying the
// provider's explanation. The output is also the zero value, with no error,
// when generation ended failed, aborted, interrupted, or other, or when the
// response carried no text to parse, which is what a turn holding tool
// requests, interrupts, or media looks like. Check resp.FinishReason,
// resp.Interrupts(), and resp.ToolRequests() to handle them.
//
// A generation failure returns its error alongside the partial response
// [Genkit.Generate] documents, with a zero-value output.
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
//   - [WithToolChoice], [WithMaxTurns], [WithMaxToolConcurrency], [WithReturnToolRequests], [WithFailOnToolError]: Change tool behavior
//   - [WithStreaming]: Receive streamed chunks
//
// Additions, each appending to what the prompt was defined with:
//
//   - [WithTools]: Append tools (identical tools are deduplicated)
//   - [WithResources]: Append resources (later resources win on matching URIs)
//   - [WithUse]: Append middleware (runs inside the prompt's own middleware)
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
// takes the text as [Genkit.GenerateText] does, and a [DataPrompt] parses it as
// [Genkit.GenerateData] does.
func promptOutput[Out, Stream any](resp *ModelResponse) (Out, error) {
	if isTextPrompt[Stream]() {
		return any(resp.Text()).(Out), nil
	}

	// A refusal cannot produce the value a data prompt promises, so it is
	// reported rather than handed back as a zero value that reads as success.
	// [Genkit.Generate] still returns the response unwrapped.
	if resp.FinishReason == FinishReasonBlocked {
		return base.Zero[Out](), blockedError(resp)
	}

	// The remaining abnormal finishes, and a response with no text at all
	// (what a turn holding tool requests, interrupts, or media looks like), have
	// nothing to extract but are not failures. The response goes back unparsed
	// rather than as a schema error naming the wrong cause.
	if resp.FinishReason.isAbnormal() || !hasExtractableContent(resp) {
		return base.Zero[Out](), nil
	}

	return resp.OutputAs[Out]()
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
		if base.IsNil(opt) {
			continue
		}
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

	if execOpts.ToolChoice != "" {
		actionOpts.ToolChoice = execOpts.ToolChoice
	}

	if execOpts.Model != nil {
		actionOpts.Model = execOpts.Model.Name()
	}

	if execOpts.MaxTurns != nil {
		actionOpts.MaxTurns = *execOpts.MaxTurns
	}

	if execOpts.MaxToolConcurrency != nil {
		actionOpts.MaxToolConcurrency = *execOpts.MaxToolConcurrency
	}

	if execOpts.ReturnToolRequests != nil {
		actionOpts.ReturnToolRequests = *execOpts.ReturnToolRequests
	}

	if execOpts.FailOnToolError != nil {
		actionOpts.FailOnToolError = *execOpts.FailOnToolError
	}

	if execOpts.Background {
		actionOpts.Background = true
	}

	// Render reports the prompt's tools by name. Where the prompt was
	// defined in this process, use the tool values it was defined with, so
	// that an unregistered tool or a toolset still resolves; a prompt
	// loaded from a file has only names and resolves through the
	// registry. Execution tools append and deduplicate against them.
	var promptTools []ToolArg
	if len(actionOpts.Tools) > 0 {
		tools := p.definedTools()
		defined := make(map[string][]ToolArg, len(tools))
		for _, t := range tools {
			defined[t.Name()] = append(defined[t.Name()], t)
		}
		promptTools = make([]ToolArg, 0, len(actionOpts.Tools))
		for _, toolName := range actionOpts.Tools {
			if q := defined[toolName]; len(q) > 0 {
				promptTools = append(promptTools, q[0])
				defined[toolName] = q[1:]
				continue
			}
			promptTools = append(promptTools, ToolName(toolName))
		}
	}
	toolRefs := slices.Concat(promptTools, execOpts.Tools)

	toolNames, newTools, err := resolveUniqueTools(ctx, p.g, toolRefs)
	if err != nil {
		return nil, err
	}
	actionOpts.Tools = toolNames

	r := p.g
	if len(newTools) > 0 {
		r = r.newChild()
		for _, t := range newTools {
			t.registerDynamicTool(r)
		}
	}

	// Reconstruct the prompt's own resource arguments from its rendered names
	// and any recorded values (same FIFO matching as tools), then append
	// execution-level resources. Resource matching checks last-to-first, so
	// per-call resources take precedence on matching URIs.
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
	resourceRefs := slices.Concat(promptResources, execOpts.Resources)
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
// provisional, for the reason given on [Genkit.GenerateDataStream]: the Done value is
// the authoritative one.
func (p *Prompt[In, Out, Stream]) ExecuteStream(ctx context.Context, input In, opts ...PromptExecuteOption) iter.Seq2[GenerateStreamValue[Out, Stream], error] {
	return func(yield func(GenerateStreamValue[Out, Stream], error) bool) {
		if p == nil {
			yield(GenerateStreamValue[Out, Stream]{}, status.Errorf(status.ErrInvalidArgument, "Prompt.ExecuteStream: prompt is nil"))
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
			} else {
				parsed, ok, err := chunk.parseOutput[Stream]()
				if err != nil {
					err = fmt.Errorf("failed to parse output: %w", err)
					yield(GenerateStreamValue[Out, Stream]{}, err)
					done = true
					return err
				}
				// Skip chunks with no parseable output yet, such as incomplete JSON.
				if !ok {
					return nil
				}
				value = parsed
			}
			if !yield(GenerateStreamValue[Out, Stream]{Chunk: value}, nil) {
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
			yield(GenerateStreamValue[Out, Stream]{Done: resp != nil, Response: resp}, err)
			return
		}

		output, err := promptOutput[Out, Stream](resp)
		if err != nil {
			yield(GenerateStreamValue[Out, Stream]{Done: resp != nil, Response: resp}, err)
			return
		}
		yield(GenerateStreamValue[Out, Stream]{Done: true, Output: output, Response: resp}, nil)
	}
}

// Render renders the prompt template with input and returns the
// [GenerateActionRequest] to pass to [Genkit.GenerateWithRequest]. A nil input
// renders with the default input from [WithInputType], if the prompt has one.
func (p *Prompt[In, Out, Stream]) Render(ctx context.Context, input In) (*GenerateActionRequest, error) {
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
// JSON-encoded [GenerateActionRequest]. The framework calls it to serve the
// prompt; application code calls [Prompt.Execute] or [Prompt.Render].
func (p *Prompt[In, Out, Stream]) RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (action.RunResult, error) {
	return p.action.RunJSON(ctx, input, cb)
}

// Desc returns a descriptor of the prompt with resolved schema references.
func (p *Prompt[In, Out, Stream]) Desc() action.Desc {
	desc := p.action.Desc()
	if promptMeta, ok := desc.Metadata["prompt"].(map[string]any); ok {
		if inputMeta, ok := promptMeta["input"].(map[string]any); ok {
			if inputSchema, ok := inputMeta["schema"].(map[string]any); ok {
				if _, hasRef := inputSchema["$ref"].(string); hasRef {
					if resolved, err := resolveSchema(p.g.reg, inputSchema); err == nil {
						inputMeta["schema"] = base.CloneMap(resolved)
					}
				}
			}
		}
		if outputMeta, ok := promptMeta["output"].(map[string]any); ok {
			if outputSchema, ok := outputMeta["schema"].(map[string]any); ok {
				if _, hasRef := outputSchema["$ref"].(string); hasRef {
					if resolved, err := resolveSchema(p.g.reg, outputSchema); err == nil {
						outputMeta["schema"] = base.CloneMap(resolved)
					}
				}
			}
		}
	}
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
	if !v.IsValid() {
		return nil, nil
	}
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

	// TODO: Verify the struct with p.opts.Config.InputSchema.

	m := make(map[string]any)
	collectStructVariables(v, m)
	return m, nil
}

type visitedStructKey struct {
	typ reflect.Type
	ptr uintptr
}

var isZeroerType = reflect.TypeFor[interface{ IsZero() bool }]()

// collectStructVariables copies exported fields of struct value v into m using
// JSON field names, skipping json:"-" fields, honoring omitempty/omitzero, and
// promoting fields from anonymous embedded structs breadth-first so shallower
// fields take precedence over deeper ones (matching encoding/json). Cyclic
// embedded pointer structs are guarded by (type, address) pairs.
func collectStructVariables(v reflect.Value, m map[string]any) {
	seen := make(map[string]bool)
	visitedPtrs := make(map[visitedStructKey]bool)
	if v.CanAddr() {
		visitedPtrs[visitedStructKey{typ: v.Type(), ptr: v.UnsafeAddr()}] = true
	}
	queue := []reflect.Value{v}

	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		vt := cur.Type()

		for i := range vt.NumField() {
			ft := vt.Field(i)
			jsonTag := ft.Tag.Get("json")
			if jsonTag == "-" {
				continue
			}
			jsonName, rest, _ := strings.Cut(jsonTag, ",")

			if ft.Anonymous && jsonName == "" {
				vf := cur.Field(i)
				if vf.Kind() == reflect.Pointer {
					if vf.IsNil() {
						continue
					}
					elem := vf.Elem()
					key := visitedStructKey{typ: elem.Type(), ptr: vf.Pointer()}
					if visitedPtrs[key] {
						continue
					}
					visitedPtrs[key] = true
					vf = elem
				}
				if vf.Kind() == reflect.Struct {
					queue = append(queue, vf)
					continue
				}
			}

			if ft.PkgPath != "" {
				continue
			}
			if jsonName == "" {
				jsonName = ft.Name
			}
			if seen[jsonName] {
				continue
			}
			seen[jsonName] = true

			vf := cur.Field(i)
			if !vf.CanInterface() {
				continue
			}
			if shouldOmitField(vf, rest) {
				continue
			}

			m[jsonName] = vf.Interface()
		}
	}
}

func shouldOmitField(vf reflect.Value, tagOpts string) bool {
	for tagOpts != "" {
		var opt string
		opt, tagOpts, _ = strings.Cut(tagOpts, ",")
		switch opt {
		case "omitempty":
			if isEmptyPromptValue(vf) {
				return true
			}
		case "omitzero":
			if isZeroPromptValue(vf) {
				return true
			}
		}
	}
	return false
}

func isEmptyPromptValue(vf reflect.Value) bool {
	switch vf.Kind() {
	case reflect.Array, reflect.Map, reflect.Slice, reflect.String:
		return vf.Len() == 0
	}
	return vf.IsZero()
}

func isZeroPromptValue(vf reflect.Value) bool {
	if vf.Kind() == reflect.Pointer && vf.IsNil() {
		return true
	}
	if vf.Type().Implements(isZeroerType) {
		return vf.Interface().(interface{ IsZero() bool }).IsZero()
	}
	if vf.Kind() != reflect.Pointer && reflect.PointerTo(vf.Type()).Implements(isZeroerType) {
		if vf.CanAddr() {
			return vf.Addr().Interface().(interface{ IsZero() bool }).IsZero()
		}
		cp := reflect.New(vf.Type())
		cp.Elem().Set(vf)
		return cp.Interface().(interface{ IsZero() bool }).IsZero()
	}
	return vf.IsZero()
}

// buildRequest prepares a [GenerateActionRequest] based on the prompt,
// using the input variables and other information in the [Prompt].
func (p *Prompt[In, Out, Stream]) buildRequest(ctx context.Context, input any) (*GenerateActionRequest, error) {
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
	config = base.CloneValue(config)

	var modelName string
	if p.opts.Model != nil {
		modelName = p.opts.Model.Name()
	}

	outputSchema, err := resolveSchema(p.g.reg, p.opts.OutputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "invalid output schema for prompt %q: %w", p.Name(), err)
	}
	outputSchema = base.CloneMap(outputSchema)

	useRefs, err := configsToRefs(p.opts.Use)
	if err != nil {
		return nil, fmt.Errorf("prompt %q: %w", p.Name(), err)
	}

	return &GenerateActionRequest{
		Model:              modelName,
		Background:         p.opts.Background,
		Config:             config,
		ToolChoice:         p.opts.ToolChoice,
		MaxTurns:           intVal(p.opts.MaxTurns),
		MaxToolConcurrency: intVal(p.opts.MaxToolConcurrency),
		ReturnToolRequests: p.opts.ReturnToolRequests != nil && *p.opts.ReturnToolRequests,
		FailOnToolError:    p.opts.FailOnToolError != nil && *p.opts.FailOnToolError,
		Messages:           messages,
		Tools:              tools,
		Resources:          resources,
		Use:                useRefs,
		Output: &GenerateActionOutputConfig{
			Format:       p.opts.OutputFormat,
			JSONSchema:   outputSchema,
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

	rendered, err := renderPrompt(ctx, opts, text, input, nil, false, dp)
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
	hasSystem := hasSystemMessage(messages)

	if opts.MessagesFn == nil && opts.MessagesText == nil {
		if hasSystem {
			history = skipLeadingSystem(history)
		}
		return appendMessageClones(messages, history), nil
	}

	// The template and the verbatim messages are mutually exclusive, so at most
	// one of these runs. Only the template places the caller's history, at
	// {{history}}; a function reaches it through HistoryFromContext instead.
	if opts.MessagesText != nil {
		rendered, err := renderPrompt(ctx, opts, *opts.MessagesText, input, history, hasSystem, dp)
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

func hasSystemMessage(msgs []*Message) bool {
	for _, m := range msgs {
		if m != nil && m.Role == RoleSystem {
			return true
		}
	}
	return false
}

// skipLeadingSystem drops leading RoleSystem messages so passing a previous
// turn's resp.History() back into a prompt that defines its own system message
// does not accumulate duplicate system prompts across turns.
func skipLeadingSystem(msgs []*Message) []*Message {
	i := 0
	for i < len(msgs) && msgs[i] != nil && msgs[i].Role == RoleSystem {
		i++
	}
	return msgs[i:]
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
func renderPrompt(ctx context.Context, opts promptOptions, templateText string, input map[string]any, history []*Message, hasSystem bool, dp *dotprompt.Dotprompt) ([]*Message, error) {
	renderedFunc, err := dp.Compile(templateText, &dotprompt.PromptMetadata{})
	if err != nil {
		return nil, err
	}

	return renderDotpromptToMessages(ctx, renderedFunc, input, history, hasSystem, &dotprompt.PromptMetadata{
		Input: dotprompt.PromptMetadataInput{
			Default: opts.DefaultInput,
		},
	})
}

// renderDotpromptToMessages executes a dotprompt prompt function and converts the result to a slice of messages
func renderDotpromptToMessages(ctx context.Context, promptFn dotprompt.PromptFunction, input map[string]any, history []*Message, hasSystem bool, additionalMetadata *dotprompt.PromptMetadata) ([]*Message, error) {
	// Prepare the context for rendering
	templateContext := map[string]any{}
	maps.Copy(templateContext, base.ActionContextTemplateValues(ctx))

	// Inject session state if available (accessible via {{@state.field}} in templates)
	if state := base.PromptStateFromContext(ctx); state != nil {
		templateContext["state"] = state
	}

	if hasSystem {
		history = skipLeadingSystem(history)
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

	stripHistorySystem := hasSystem
	if !stripHistorySystem {
		for _, message := range rendered.Messages {
			if message.Metadata["purpose"] != "history" && Role(message.Role) == RoleSystem {
				stripHistorySystem = true
				break
			}
		}
	}

	convertedMessages := []*Message{}
	historyIdx := 0
	sawNonSystemHistory := false
	for _, message := range rendered.Messages {
		// Restore the original rather than converting the stand-in back: a
		// message carries part kinds dotprompt cannot represent, such as tool
		// requests and resources, which a round trip would drop.
		if message.Metadata["purpose"] == "history" && historyIdx < len(history) {
			orig := history[historyIdx]
			historyIdx++
			if stripHistorySystem && !sawNonSystemHistory && orig != nil && orig.Role == RoleSystem {
				continue
			}
			sawNonSystemHistory = true
			convertedMessages = append(convertedMessages, orig.Clone())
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

// convertToPartPointers converts []dotprompt.Part to []*Part.
func convertToPartPointers(parts []dotprompt.Part) ([]*Part, error) {
	result := make([]*Part, 0, len(parts))
	for _, part := range parts {
		switch p := part.(type) {
		case *dotprompt.TextPart:
			if p.Text != "" {
				result = append(result, NewTextPart(p.Text))
			}
		case *dotprompt.MediaPart:
			ct, data, err := contentType(p.Media.ContentType, p.Media.URL)
			if err != nil {
				return nil, err
			}
			result = append(result, NewMediaPart(ct, string(data)))
		}
	}
	return result, nil
}

// loadPromptDirFS loads all .prompt files under dir in fsys into g with the
// optional namespace prefix.
func loadPromptDirFS(g *Genkit, fsys fs.FS, dir, namespace string) error {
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

func loadPromptFromFS(g *Genkit, fsys fs.FS, dir, filename, namespace string) (*TextPrompt[any], error) {
	name := strings.TrimSuffix(filename, ".prompt")

	sourceFile := path.Join(dir, filename)
	source, err := fs.ReadFile(fsys, sourceFile)
	if err != nil {
		return nil, fmt.Errorf("failed to read prompt file %q: %w", sourceFile, err)
	}

	p, err := loadPromptFromSource(g, string(source), name, namespace)
	if err != nil {
		return nil, fmt.Errorf("failed to load prompt file %q: %w", sourceFile, err)
	}

	slog.Debug("registered dotprompt", "prompt", p.Name(), "file", sourceFile)
	return p, nil
}

// registerPromptFallback lets [Genkit.LookupPrompt] find the prompt named name by
// shortName, unless another fallback already has that name. A prompt actually
// named shortName always wins at lookup.
func registerPromptFallback(g *Genkit, name, shortName string) {
	if g.reg.lookupValue(promptFallbackPrefix+shortName) != nil {
		slog.Debug("dotprompt file name is taken, prompt is reachable by its full name only", "prompt", name, "taken", shortName)
		return
	}
	g.reg.registerValue(promptFallbackPrefix+shortName, &promptFallback{name: name})
}

// LoadPromptFromSource loads a prompt from raw `.prompt` file content
// (frontmatter + template) and registers it on g. Look up the registered prompt
// with [Genkit.LookupPrompt] or [Genkit.LookupDataPrompt].
//
// The `source` parameter contains the complete `.prompt` file text, including
// the YAML frontmatter (delimited by `---`) and the template body.
// The `name` parameter is the prompt name, which may include a variant suffix
// (e.g., "greeting" or "greeting.formal"). Use [WithPromptNamespace] to prefix
// the registered name.
//
// Example:
//
//	promptSource := `---
//	model: googlegenai/gemini-flash-latest
//	input:
//	  schema:
//	    name: string
//	---
//	Hello, {{name}}!
//	`
//
//	if err := g.LoadPromptFromSource(promptSource, "greeting", genkit.WithPromptNamespace("myApp")); err != nil {
//		log.Fatalf("Failed to load prompt: %v", err)
//	}
//	prompt := g.LookupPrompt("myApp/greeting")
//	text, _, err := prompt.Execute(ctx, map[string]any{"name": "World"})
func (g *Genkit) LoadPromptFromSource(source, name string, opts ...PromptNamespaceOption) error {
	lOpts, err := applyLoadPromptOptions(opts)
	if err != nil {
		return err
	}
	_, err = loadPromptFromSource(g, source, name, lOpts.namespace)
	return err
}

func loadPromptFromSource(g *Genkit, source, name, namespace string) (*TextPrompt[any], error) {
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
	promptOptMetadata["type"] = action.TypeExecutablePrompt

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

	switch v := metadata.Raw["toolChoice"].(type) {
	case ToolChoice:
		opts.ToolChoice = v
	case string:
		if v != "" {
			opts.ToolChoice = ToolChoice(v)
		}
	}

	if mt, ok := parsePromptInt(metadata.Raw["maxTurns"]); ok {
		opts.MaxTurns = &mt
	}

	if mc, ok := parsePromptInt(metadata.Raw["maxToolConcurrency"]); ok {
		opts.MaxToolConcurrency = &mc
	}

	if returnToolRequests, ok := metadata.Raw["returnToolRequests"].(bool); ok {
		opts.ReturnToolRequests = &returnToolRequests
	}

	if failOnToolError, ok := metadata.Raw["failOnToolError"].(bool); ok {
		opts.FailOnToolError = &failOnToolError
	}

	if background, ok := metadata.Raw["background"].(bool); ok && background {
		opts.Background = true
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

	prompt := g.DefinePrompt[any](key, opts, WithMessagesTemplate(parsedPrompt.Template))

	return prompt, nil
}

// parsePromptInt extracts an int from a YAML/JSON frontmatter number.
func parsePromptInt(raw any) (int, bool) {
	switch v := raw.(type) {
	case int:
		return v, true
	case int64:
		if v >= math.MinInt && v <= math.MaxInt {
			return int(v), true
		}
	case uint64:
		if v <= math.MaxInt {
			return int(v), true
		}
	case float64:
		if math.IsNaN(v) || math.IsInf(v, 0) || v != math.Trunc(v) {
			return 0, false
		}
		const maxIntPlusOne = float64(uint64(1) << (bits.UintSize - 1))
		if v >= float64(math.MinInt) && v < maxIntPlusOne {
			return int(v), true
		}
	}
	return 0, false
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

// LoadPromptDir loads all `.prompt` files under dir into g. Files starting with
// `_` register as partials rather than executable prompts.
//
// A prompt at "sub/name.prompt" registers as "sub/name" (or
// "namespace/sub/name" with [WithPromptNamespace]). Partials at
// "sub/_name.prompt" register under "sub/name" and also "name" if untaken
// (root-level partials load first). Returns the first read or parse error;
// files loaded before it remain registered.
//
// Pass [WithPromptFS] to load from an [fs.FS] (such as an [embed.FS]) instead
// of the OS filesystem. When loading from the OS filesystem, an empty dir
// defaults to "./prompts" and is skipped if missing.
func (g *Genkit) LoadPromptDir(dir string, opts ...LoadPromptOption) error {
	lOpts, err := applyLoadPromptOptions(opts)
	if err != nil {
		return err
	}
	if lOpts.fsSet {
		return loadPromptDirFS(g, lOpts.fsys, dir, lOpts.namespace)
	}
	return loadPromptDirOS(g, dir, lOpts.namespace)
}

// LoadPrompt loads a single `.prompt` file at filePath and registers it on g.
// Look up the registered prompt with [Genkit.LookupPrompt] or
// [Genkit.LookupDataPrompt].
//
// The prompt is named after the file alone (with any [WithPromptNamespace]
// prefix): "prompts/support/greeting.prompt" with namespace "myApp" registers
// as "myApp/greeting". To name prompts after their path below a root, load the
// root with [Genkit.LoadPromptDir].
//
// Pass [WithPromptFS] to load from an [fs.FS] instead of the OS filesystem.
//
// Example:
//
//	if err := g.LoadPrompt("./prompts/analyzer.prompt", genkit.WithPromptNamespace("analysis")); err != nil {
//		log.Fatalf("loading the analyzer prompt: %v", err)
//	}
//	p := g.LookupPrompt("analysis/analyzer")
func (g *Genkit) LoadPrompt(filePath string, opts ...LoadPromptOption) error {
	lOpts, err := applyLoadPromptOptions(opts)
	if err != nil {
		return err
	}
	if lOpts.fsSet {
		dir, filename := path.Split(filePath)
		if dir == "" {
			dir = "."
		} else {
			dir = path.Clean(dir)
		}
		_, err := loadPromptFromFS(g, lOpts.fsys, dir, filename, lOpts.namespace)
		return err
	}
	dir, filename := filepath.Split(filePath)
	if dir == "" {
		dir = "."
	} else {
		dir = filepath.Clean(dir)
	}
	_, err = loadPromptFromFS(g, os.DirFS(dir), ".", filename, lOpts.namespace)
	return err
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
// code that drives a prompt by hand, pairing Render with [Genkit.GenerateWithRequest],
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
