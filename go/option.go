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
	"fmt"
	"slices"

	"genkit.dev/genkit/v2/schema"

	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
)

// promptFn is a function that generates a prompt from a prompt's input.
type promptFn = func(context.Context, any) (string, error)

// messagesFn is a function that generates messages from a prompt's input.
type messagesFn = func(context.Context, any) ([]*Message, error)

// appendFn composes two content-producing functions so their outputs
// concatenate in call order. It backs the accumulate semantics of the
// collection options: passing several of them, in any mix, appends instead of
// overwriting. Either side may be nil, in which case the other is returned
// unwrapped.
func appendFn[T any](existing, next func(context.Context, any) ([]T, error)) func(context.Context, any) ([]T, error) {
	if existing == nil {
		return next
	}
	if next == nil {
		return existing
	}
	return func(ctx context.Context, input any) ([]T, error) {
		before, err := existing(ctx, input)
		if err != nil {
			return nil, err
		}
		after, err := next(ctx, input)
		if err != nil {
			return nil, err
		}
		// Concat rather than append onto before: WithMessages(history...)
		// hands the caller's slice straight through, so appending in place
		// would write into the spare capacity of the array backing their
		// history. Concat always allocates a fresh slice.
		return slices.Concat(before, after), nil
	}
}

// partsFn is a function that generates message content from a prompt's input.
type partsFn = func(context.Context, any) ([]*Part, error)

// coerceFn adapts a typed content function to the untyped signature the option
// structs store. option names the option in the error, since a prompt can fill
// several slots from functions and only one of them rejected the input.
//
// The raw value's Go type depends on how the prompt was invoked: an in-process
// call to [Prompt.Execute] passes the value through as-is, while the reflection
// API (Dev UI, flows over HTTP) and the default recorded by [WithInputType]
// both arrive as map[string]any. Converting here means content functions see
// the same type whichever way they were reached. A nil raw value yields the
// zero value of In, which is what [Genkit.Generate] passes.
func coerceFn[In, Out any](option string, fn func(context.Context, In) (Out, error)) func(context.Context, any) (Out, error) {
	return func(ctx context.Context, raw any) (Out, error) {
		in, err := base.ConvertToExact[In](raw)
		if err != nil {
			var zero Out
			// base cannot classify this itself: the same failure is only a
			// caller's bad input once a content function disagrees with it.
			return zero, status.Errorf(ErrInputTypeMismatch, "%s input: %w", option, err)
		}
		return fn(ctx, in)
	}
}

// compactNonNil returns a new slice containing the non-nil elements of xs in
// order. It skips both untyped nil and typed-nil interfaces.
func compactNonNil[T any](xs []T) []T {
	if len(xs) == 0 {
		return nil
	}
	out := make([]T, 0, len(xs))
	for _, x := range xs {
		if !base.IsNil(x) {
			out = append(out, x)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// staticPartsFn adapts fixed parts to a [PartsFn]. It clones per render, so a
// later append to the message's content cannot reach the parts stored on the
// prompt.
func staticPartsFn(parts []*Part) partsFn {
	parts = compactNonNil(parts)
	return func(context.Context, any) ([]*Part, error) {
		return slices.Clone(parts), nil
	}
}

// textPartsFn adapts a string-returning content function to a [PartsFn]. An
// empty string yields no parts and so no message, matching empty template text.
func textPartsFn[In any](option string, fn func(context.Context, In) (string, error)) partsFn {
	coerced := coerceFn(option, fn)
	return func(ctx context.Context, raw any) ([]*Part, error) {
		text, err := coerced(ctx, raw)
		if err != nil {
			return nil, err
		}
		if text == "" {
			return nil, nil
		}
		return []*Part{NewTextPart(text)}, nil
	}
}

// configOptions holds configuration options.
type configOptions struct {
	Config any // Primitive (model, embedder, etc) configuration.
}

// ConfigOption is an option for model configuration. It is accepted anywhere
// a primitive takes a config: generation, prompt definition and execution,
// and embedding.
type ConfigOption interface {
	CommonGenOption
	EmbedderOption
	applyConfig(*configOptions)
}

func (o *configOptions) applyConfig(opts *configOptions) {
	if o.Config != nil {
		opts.Config = o.Config
	}
}

func (o *configOptions) applyCommonGen(opts *commonGenOptions) { o.applyConfig(&opts.configOptions) }
func (o *configOptions) applyPrompt(opts *promptOptions)       { o.applyConfig(&opts.configOptions) }
func (o *configOptions) applyGenerate(opts *generateOptions)   { o.applyConfig(&opts.configOptions) }
func (o *configOptions) applyEmbedder(opts *embedderOptions)   { o.applyConfig(&opts.configOptions) }
func (o *configOptions) applyPromptExecute(opts *promptExecutionOptions) {
	o.applyConfig(&opts.configOptions)
}

// WithConfig sets the configuration. Repeating this option takes the last
// config set.
func WithConfig(config any) ConfigOption {
	return &configOptions{Config: config}
}

// commonGenOptions are common options for model generation, prompt definition, and prompt execution.
type commonGenOptions struct {
	configOptions
	Model              ModelArg      // Model to use.
	MessagesFn         messagesFn    // Function to generate messages. Used verbatim.
	MessagesText       *string       // Template text for the conversation, rendered as a dotprompt template.
	Tools              []ToolArg     // References to tools to use.
	Resources          []ResourceArg // Resources available during generation.
	ToolChoice         ToolChoice    // Whether tool calls are required, disabled, or optional.
	MaxTurns           *int          // Maximum number of tool call iterations.
	MaxToolConcurrency *int          // Maximum number of tools executed concurrently per turn (0 = unbounded).
	ReturnToolRequests *bool         // Whether to return tool requests instead of making the tool calls and continuing the generation.
	FailOnToolError    *bool         // Whether a tool execution error fails the generation instead of returning to the model.
	Background         bool          // Whether to run the request as a background (long-running) operation.
	Use                []Middleware  // Middleware to apply to generation (Generate, Model, and Tool hooks).
}

// CommonGenOption is an option common to model generation, prompt definition,
// and prompt execution.
type CommonGenOption interface {
	PromptOption
	GenerateOption
	PromptExecuteOption
	applyCommonGen(*commonGenOptions)
}

func (o *commonGenOptions) applyCommonGen(opts *commonGenOptions) {
	o.configOptions.applyConfig(&opts.configOptions)

	opts.MessagesFn = appendFn(opts.MessagesFn, o.MessagesFn)
	if o.MessagesText != nil {
		opts.MessagesText = o.MessagesText
	}
	if o.Model != nil {
		opts.Model = o.Model
	}
	opts.Tools = append(opts.Tools, o.Tools...)
	opts.Resources = append(opts.Resources, o.Resources...)
	if o.ToolChoice != "" {
		opts.ToolChoice = o.ToolChoice
	}
	if o.MaxTurns != nil {
		opts.MaxTurns = o.MaxTurns
	}
	if o.MaxToolConcurrency != nil {
		opts.MaxToolConcurrency = o.MaxToolConcurrency
	}
	if o.ReturnToolRequests != nil {
		opts.ReturnToolRequests = o.ReturnToolRequests
	}
	if o.FailOnToolError != nil {
		opts.FailOnToolError = o.FailOnToolError
	}
	if o.Background {
		opts.Background = true
	}
	opts.Use = append(opts.Use, o.Use...)
}

func (o *commonGenOptions) applyPrompt(opts *promptOptions) { o.applyCommonGen(&opts.commonGenOptions) }
func (o *commonGenOptions) applyGenerate(opts *generateOptions) {
	o.applyCommonGen(&opts.commonGenOptions)
}

func (o *commonGenOptions) applyPromptExecute(opts *promptExecutionOptions) {
	o.applyCommonGen(&opts.commonGenOptions)
}

// WithMessages adds messages to the request, placed between the system and
// user prompts. Repeating this option, or mixing it with [WithMessagesFn],
// appends: messages accumulate in the order the options are passed.
//
// Message text is used verbatim, never compiled as a dotprompt template, so
// history containing literal braces passes through untouched. To build message
// text from a prompt's input, use [WithMessagesFn], which receives the typed
// input, or [WithMessagesTemplate] for a multi-turn template.
//
// Declaring the conversation makes the prompt responsible for the messages
// passed to [Prompt.Execute]: they are not spliced in automatically, because
// only the prompt knows where its examples end and a real conversation begins.
// Place them with {{history}} in a [WithMessagesTemplate] or
// [HistoryFromContext] in a [WithMessagesFn].
// Nil messages are skipped.
func WithMessages(messages ...*Message) CommonGenOption {
	messages = compactNonNil(messages)
	return WithMessagesFn(func(context.Context, any) ([]*Message, error) {
		return slices.Clone(messages), nil
	})
}

// WithMessagesTemplate sets the conversation to a dotprompt template.
// Optional args are applied to text with [fmt.Sprintf].
//
// This is the multi-turn form: each {{role "..."}} block starts a new message,
// so one template can express a system preamble, few-shot examples, and the
// user turn. It is what a .prompt file's body compiles to.
//
// Messages passed to [Prompt.Execute] reach the template at {{history}}, or,
// without an explicit {{history}}, are inserted before its final user message.
//
// Unlike [WithMessages], the text here is compiled, so literal braces in it are
// template syntax. Content from a user or a remote source belongs in
// [WithMessages] or [WithMessagesFn], which never compile it.
//
// The template is the whole conversation, so nothing else can contribute to it:
// passing this in the same [Genkit.DefinePrompt] call as [WithMessages] or
// [WithMessagesFn] panics. Write those messages as {{role}} blocks instead.
// Repeating this option alone fills one slot, so the last one set wins.
//
// Compiling needs a prompt, so this is a [PromptOption]: passing it to
// [Genkit.Generate] or [Prompt.Execute] does not compile. Use [WithMessages] there.
func WithMessagesTemplate(text string, args ...any) PromptOption {
	text = sprintfText(text, args)
	return &promptOptions{commonGenOptions: commonGenOptions{MessagesText: &text}}
}

// WithMessagesFn adds messages produced by fn at request time, placed between
// the system and user prompts. Like [WithMessages], repeating this option (or
// mixing the two) appends the produced messages in call order.
//
// fn receives the prompt's input converted to In, or the zero value of In when
// there is none, as at [Genkit.Generate]. Its messages are used verbatim, as with
// [WithMessages].
//
// Those messages are the conversation the prompt declares, so messages supplied
// at execution time are not appended on top of them. fn reads them from
// [HistoryFromContext] instead, and can summarize or truncate them rather than
// only prepend to them.
func WithMessagesFn[In any](fn func(context.Context, In) ([]*Message, error)) CommonGenOption {
	return &commonGenOptions{MessagesFn: coerceFn("WithMessagesFn", fn)}
}

// WithTools adds tools to use for the generate request: tools ([AnyTool]),
// tool names ([ToolName]), and [Toolset] values, which are expanded into their
// tools when the request runs. Repeating this option appends and deduplicates
// identical tools; distinct tools with the same name are rejected when the
// request runs. Nil tools are skipped.
func WithTools(tools ...ToolArg) CommonGenOption {
	return &commonGenOptions{Tools: compactNonNil(tools)}
}

// WithModel sets either a [Model] or a [ModelRef] that may contain a config.
// Passing [WithConfig] will take precedence over the config in WithModel.
// Repeating this option, or mixing it with [WithModelName], takes the last
// model set. A nil model, such as the nil *Model of a lookup that found
// nothing, sets no model, so it does not replace an earlier one.
func WithModel(model ModelArg) CommonGenOption {
	if base.IsNil(model) {
		model = nil
	}
	return &commonGenOptions{Model: model}
}

// WithModelName sets the model name to call for generation, typically
// formatted as "<provider>/<model-id>" (for example,
// "googlegenai/gemini-flash-latest").
//
// The name is resolved to a [Model] at request time; the provider prefix is
// what lets a dynamic plugin resolve arbitrary model IDs served by the
// provider on demand without pre-registration. Repeating this option, or
// mixing it with [WithModel], takes the last model set.
func WithModelName(name string) CommonGenOption {
	return WithModel(NewModelRef(name, nil))
}

// WithUse adds middleware to apply to generation. Middleware hooks wrap the
// generate loop, model calls, and tool executions. Repeating this option
// appends to the chain.
//
// Accepts a middleware config struct (produced by a plugin), a [Hooks] value
// for stateless inline hooks, or a [MiddlewareFunc] for per-call inline state.
// The chain applies outer-to-inner, so WithUse(A, B) expands to A { B { ... } }.
// Nil middleware values are skipped.
func WithUse(middleware ...Middleware) CommonGenOption {
	return &commonGenOptions{Use: compactNonNil(middleware)}
}

// WithStepName sets a custom name for the generation step in traces.
func WithStepName(name string) GenerateOption {
	return &generateOptions{StepName: name}
}

// WithMaxTurns sets the maximum number of tool call iterations before erroring.
// A tool call happens when tools are provided in the request and a model decides to call one or more as a response.
// Each round trip, including multiple tools in parallel, counts as one turn.
// Defaults to 50 when 0 or unset. Repeating this option takes the last value set.
func WithMaxTurns(maxTurns int) CommonGenOption {
	return &commonGenOptions{MaxTurns: &maxTurns}
}

// WithMaxToolConcurrency bounds how many tool calls execute concurrently in a
// single turn. Pass 1 to run tools sequentially in request order, or 0 for
// unbounded concurrency (the default). Negative values fail with
// [status.ErrInvalidArgument]. Repeating this option takes the last value set.
func WithMaxToolConcurrency(n int) CommonGenOption {
	return &commonGenOptions{MaxToolConcurrency: &n}
}

// intVal dereferences p, returning 0 when nil.
func intVal(p *int) int {
	if p == nil {
		return 0
	}
	return *p
}

// WithReturnToolRequests configures whether to return tool requests instead of making the tool calls and continuing the generation.
func WithReturnToolRequests(returnReqs bool) CommonGenOption {
	return &commonGenOptions{ReturnToolRequests: &returnReqs}
}

// WithFailOnToolError configures whether a tool error fails the generation loop
// with [ErrToolFailed] instead of returning the error to the model as a
// [Part.IsToolError] tool response. Defaults to false.
func WithFailOnToolError(failOnToolError bool) CommonGenOption {
	return &commonGenOptions{FailOnToolError: &failOnToolError}
}

// WithBackground runs generation as a long-running background operation.
// The model is resolved as a [BackgroundModel] only, and the returned
// [ModelResponse] carries a [ModelResponse.Operation] to poll with
// [Genkit.CheckOperation], wait on with [Genkit.WaitOperation], or cancel with
// [Genkit.CancelOperation].
//
// Streaming is not supported in background mode and fails with
// [status.ErrInvalidArgument]. The tool loop and output schema validation do
// not run on the start response.
func WithBackground() CommonGenOption {
	return &commonGenOptions{Background: true}
}

// WithToolChoice configures whether by default tool calls are required, disabled, or optional for the prompt.
func WithToolChoice(toolChoice ToolChoice) CommonGenOption {
	return &commonGenOptions{ToolChoice: toolChoice}
}

// WithResources makes resources available during generation, ahead of
// registered resources. Repeating this option appends. Each argument may be a
// [*Resource], a [ResourceName] referring to a registered resource, or a
// [ResourceSet] resolved when a resource part is expanded. Nil resources are
// skipped.
func WithResources(resources ...ResourceArg) CommonGenOption {
	return &commonGenOptions{Resources: compactNonNil(resources)}
}

// inputOptions are options for the input of a prompt.
type inputOptions struct {
	InputSchema  map[string]any // JSON schema of the input.
	DefaultInput map[string]any // Default input that will be used if no input is provided.
}

// inputOption is an option for the input of a prompt.
type inputOption interface {
	PromptOption
	applyInput(*inputOptions)
}

// InputSchemaOption is an option for the input schema of a prompt or tool.
// On tool constructors, the input schema it supplies stands in for an In type
// parameter of 'any'. A tool whose input shape a Go type can express should
// use the type parameter instead.
type InputSchemaOption interface {
	inputOption
	ToolOption
}

// applyInput applies the option to the input options. The input configuration
// is one slot: the last option to set it replaces both the schema and the
// default input together, so overriding [WithInputType] with [WithInputSchema]
// or [WithInputSchemaName] does not leave the old type's defaults behind to be
// rendered against the new schema.
func (o *inputOptions) applyInput(opts *inputOptions) {
	if o.InputSchema != nil || o.DefaultInput != nil {
		opts.InputSchema = o.InputSchema
		opts.DefaultInput = o.DefaultInput
	}
}

func (o *inputOptions) applyPrompt(opts *promptOptions) { o.applyInput(&opts.inputOptions) }
func (o *inputOptions) applyTool(opts *toolOptions)     { o.applyInput(&opts.inputOptions) }

// WithInputType uses the type provided to derive the input schema.
// The inputted value may serve as the default input if no input is given at generation time depending on the action.
// Only supports structs and map[string]any.
//
// It applies to the tool constructors too, where the derived schema stands in
// for an In type parameter of 'any'. Prefer the type parameter there: it is
// the same schema plus a typed function signature.
func WithInputType(input any) InputSchemaOption {
	// Converting rather than marshaling by hand gives the default input the
	// same Go types it would have arriving over the wire.
	defaultInput, err := base.ConvertToExact[map[string]any](input)
	if err != nil {
		panic(fmt.Errorf("type %T is not supported, only structs and map[string]any are supported (WithInputType)", input))
	}

	return &inputOptions{
		InputSchema:  schema.Infer(input),
		DefaultInput: defaultInput,
	}
}

// WithInputSchema manually provides a schema map for the input.
func WithInputSchema(schema map[string]any) InputSchemaOption {
	return &inputOptions{InputSchema: schema}
}

// WithInputSchemaName sets a pre-registered schema by name for the input.
// The schema is resolved from the registry at execution time; register it with
// [Genkit.RegisterSchema], [Genkit.RegisterSchemaFor], or [Genkit.RegisterSchemasFor].
func WithInputSchemaName(name string) InputSchemaOption {
	return &inputOptions{InputSchema: schema.Ref(name)}
}

// promptOptions are options for defining a prompt.
type promptOptions struct {
	commonGenOptions
	promptingOptions
	inputOptions
	outputOptions
	Description string         // Description of the prompt.
	Metadata    map[string]any // Arbitrary metadata.
}

// PromptOption is an option for defining a prompt with [Genkit.DefinePrompt] or
// [Genkit.DefineDataPrompt].
type PromptOption interface {
	applyPrompt(*promptOptions)
}

func (o *promptOptions) applyPrompt(opts *promptOptions) {
	o.commonGenOptions.applyPrompt(opts)
	o.promptingOptions.applyPrompt(opts)
	o.inputOptions.applyPrompt(opts)
	o.outputOptions.applyPrompt(opts)

	if o.Description != "" {
		opts.Description = o.Description
	}
	if o.Metadata != nil {
		opts.Metadata = o.Metadata
	}
}

// DescriptionOption sets the description of a flow, a prompt, a resource, or a
// middleware descriptor.
type DescriptionOption interface {
	FlowOption
	PromptOption
	ResourceOption
	MiddlewareOption
}

type descriptionOption string

func (d descriptionOption) applyFlow(opts *flowOptions) {
	if d != "" {
		opts.Description = string(d)
	}
}

func (d descriptionOption) applyPrompt(opts *promptOptions) {
	if d != "" {
		opts.Description = string(d)
	}
}

func (d descriptionOption) applyResource(opts *resourceOptions) {
	if d != "" {
		opts.Description = string(d)
	}
}

func (d descriptionOption) applyMiddleware(opts *middlewareOptions) {
	if d != "" {
		opts.Description = string(d)
	}
}

// WithDescription sets the description of a flow, a prompt, a resource, or a
// middleware descriptor. Repeating this option takes the last description set.
func WithDescription(description string) DescriptionOption {
	return descriptionOption(description)
}

// MetadataOption sets the metadata of a flow, a prompt, a tool, a resource, or
// a middleware descriptor.
type MetadataOption interface {
	FlowOption
	PromptOption
	ToolOption
	ResourceOption
	MiddlewareOption
}

type metadataOption map[string]any

func (m metadataOption) applyFlow(opts *flowOptions) {
	if m != nil {
		opts.Metadata = m
	}
}

func (m metadataOption) applyPrompt(opts *promptOptions) {
	if m != nil {
		opts.Metadata = m
	}
}

func (m metadataOption) applyTool(opts *toolOptions) {
	if m != nil {
		opts.Metadata = m
	}
}

func (m metadataOption) applyResource(opts *resourceOptions) {
	if m != nil {
		opts.Metadata = m
	}
}

func (m metadataOption) applyMiddleware(opts *middlewareOptions) {
	if m != nil {
		opts.Metadata = m
	}
}

// WithMetadata sets arbitrary metadata for a flow, a prompt, a tool, a
// resource, or a middleware descriptor. Repeating this option replaces the
// metadata rather than merging it.
//
// A tool's metadata is on its action and on [ToolDefinition.Metadata], where
// middleware can read it, for example to decide which calls need approval.
// The keys the framework sets win over the same keys given here.
func WithMetadata(metadata map[string]any) MetadataOption {
	return metadataOption(metadata)
}

// flowOptions holds configuration options for defining flows.
type flowOptions struct {
	Description string         // Human-readable description of the flow.
	Metadata    map[string]any // Arbitrary metadata attached to the action descriptor.
}

// FlowOption is an option for defining a flow, accepted by [Genkit.DefineFlow],
// [Genkit.DefineStreamingFlow], [NewFlow], and [NewStreamingFlow].
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the action descriptor
type FlowOption interface {
	applyFlow(*flowOptions)
}

// middlewareOptions holds configuration options for constructing a [MiddlewareDesc].
type middlewareOptions struct {
	Description string         // Human-readable description of the middleware.
	Metadata    map[string]any // Arbitrary metadata attached to the descriptor.
}

// MiddlewareOption is an option for constructing a [MiddlewareDesc], accepted
// by [NewMiddlewareDesc].
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the descriptor
type MiddlewareOption interface {
	applyMiddleware(*middlewareOptions)
}

// resourceOptions holds configuration options for defining resources.
type resourceOptions struct {
	Description string         // Human-readable description of the resource.
	Metadata    map[string]any // Arbitrary metadata attached to the action descriptor.
}

// ResourceOption is an option for defining a resource, accepted by
// [Genkit.DefineResource], [Genkit.DefineResourceTemplate], [NewResource], and
// [NewResourceTemplate].
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the action descriptor
type ResourceOption interface {
	applyResource(*resourceOptions)
}

// promptingOptions are options for the system and user prompts of a prompt or generate request.
//
// Each slot holds either template text or a content function, never both. Text
// is compiled against the prompt's input; a function's result is used verbatim,
// since only text the prompt author wrote is compiled.
type promptingOptions struct {
	SystemText *string // Template text for the system prompt.
	SystemFn   partsFn // Function returning system prompt content.
	PromptText *string // Template text for the user prompt.
	PromptFn   partsFn // Function returning user prompt content.
}

// PromptingOption is an option for the system and user prompts of a prompt or
// generate request. It applies to [Genkit.DefinePrompt], [Genkit.DefineDataPrompt], and
// [Genkit.Generate] (and its variants).
type PromptingOption interface {
	PromptOption
	GenerateOption
	applyPrompting(*promptingOptions)
}

// applyPrompting merges the two single-message slots, each shared by the four
// options that fill it, so the last one set wins.
//
// Both fields of a slot are assigned together to clear the loser: the renderer
// consults them in a fixed order, and a leftover value would let that order
// pick the winner instead of the caller.
func (o *promptingOptions) applyPrompting(opts *promptingOptions) {
	if o.SystemText != nil || o.SystemFn != nil {
		opts.SystemText, opts.SystemFn = o.SystemText, o.SystemFn
	}
	if o.PromptText != nil || o.PromptFn != nil {
		opts.PromptText, opts.PromptFn = o.PromptText, o.PromptFn
	}
}

func (o *promptingOptions) applyPrompt(opts *promptOptions) { o.applyPrompting(&opts.promptingOptions) }
func (o *promptingOptions) applyGenerate(opts *generateOptions) {
	o.applyPrompting(&opts.promptingOptions)
}

// sprintfText applies args to text, leaving it alone when none were given.
func sprintfText(text string, args []any) string {
	if len(args) == 0 {
		return text
	}
	// Assigning avoids a compile-time warning about non-constant text.
	t := text
	return fmt.Sprintf(t, args...)
}

// WithSystem sets the system prompt message.
// The system prompt is always the first message in the list.
//
// With [Genkit.DefinePrompt], the text is compiled as a dotprompt template against the
// prompt's input, so it may reference input fields such as {{name}}. args, if
// given, are applied with [fmt.Sprintf] first.
//
// A {{role}} marker in the text is an error: this slot is one system message.
// [WithMessagesTemplate] is where turns with their own roles belong.
func WithSystem(text string, args ...any) PromptingOption {
	text = sprintfText(text, args)
	return &promptingOptions{SystemText: &text}
}

// WithSystemFn sets the function that generates the system prompt message.
// The system prompt is always the first message in the list.
//
// fn receives the prompt's input converted to In, or the zero value of In when
// there is none, as at [Genkit.Generate]. Its string is used verbatim, never compiled
// as a template, so it may safely hold user content and literal braces. Use
// [WithSystemPartsFn] to return non-text content.
//
// It shares one slot with [WithSystem], [WithSystemParts], and
// [WithSystemPartsFn]: the last one set wins.
func WithSystemFn[In any](fn func(context.Context, In) (string, error)) PromptingOption {
	return &promptingOptions{SystemFn: textPartsFn("WithSystemFn", fn)}
}

// WithSystemParts sets the content of the system prompt message.
// The system prompt is always the first message in the list.
//
// It is the multi-part form of [WithSystem], for instructions that mix text
// with media or other non-text parts. The parts are used verbatim, never
// compiled as a template. Use [WithSystemPartsFn] when the content depends on
// the prompt's input.
//
// It shares one slot with [WithSystem], [WithSystemFn], and
// [WithSystemPartsFn]: the last one set wins. Nil parts are skipped.
func WithSystemParts(parts ...*Part) PromptingOption {
	return &promptingOptions{SystemFn: staticPartsFn(parts)}
}

// WithSystemPartsFn sets the function that generates the content of the system
// prompt message. The system prompt is always the first message in the list.
//
// It is the multi-part form of [WithSystemFn]. The returned parts are used
// verbatim.
//
// It shares one slot with [WithSystem], [WithSystemParts], and [WithSystemFn]:
// the last one set wins.
func WithSystemPartsFn[In any](fn func(context.Context, In) ([]*Part, error)) PromptingOption {
	return &promptingOptions{SystemFn: coerceFn("WithSystemPartsFn", fn)}
}

// WithPrompt sets the user prompt message.
// The user prompt is always the last message in the list.
//
// With [Genkit.DefinePrompt], the text is compiled as a dotprompt template against the
// prompt's input, so it may reference input fields such as {{name}}. args, if
// given, are applied with [fmt.Sprintf] first.
//
// A {{role}} marker in the text is an error: this slot is one user message.
// [WithMessagesTemplate] is where turns with their own roles belong.
func WithPrompt(text string, args ...any) PromptingOption {
	text = sprintfText(text, args)
	return &promptingOptions{PromptText: &text}
}

// WithPromptFn sets the function that generates the user prompt message.
// The user prompt is always the last message in the list.
//
// fn receives the prompt's input converted to In, or the zero value of In when
// there is none, as at [Genkit.Generate]. Its string is used verbatim, never compiled
// as a template, so it may safely hold user content and literal braces. Use
// [WithPromptPartsFn] to return non-text content.
//
// It shares one slot with [WithPrompt], [WithPromptParts], and
// [WithPromptPartsFn]: the last one set wins.
func WithPromptFn[In any](fn func(context.Context, In) (string, error)) PromptingOption {
	return &promptingOptions{PromptFn: textPartsFn("WithPromptFn", fn)}
}

// WithPromptParts sets the content of the user prompt message.
// The user prompt is always the last message in the list.
//
// It is the multi-part form of [WithPrompt], for prompts that mix text with
// media or other non-text parts. The parts are used verbatim, never compiled as
// a template. Use [WithPromptPartsFn] when the content depends on the prompt's
// input.
//
//	g.Generate(ctx,
//		genkit.WithModelName("googlegenai/gemini-flash-latest"),
//		genkit.WithPromptParts(
//			genkit.NewTextPart("What is in this image?"),
//			genkit.NewMediaPart("image/png", imageURL),
//		),
//	)
//
// It shares one slot with [WithPrompt], [WithPromptFn], and
// [WithPromptPartsFn]: the last one set wins. Nil parts are skipped.
func WithPromptParts(parts ...*Part) PromptingOption {
	return &promptingOptions{PromptFn: staticPartsFn(parts)}
}

// WithPromptPartsFn sets the function that generates the content of the user
// prompt message. The user prompt is always the last message in the list.
//
// It is the multi-part form of [WithPromptFn]. The returned parts are used
// verbatim.
//
// It shares one slot with [WithPrompt], [WithPromptParts], and [WithPromptFn]:
// the last one set wins.
func WithPromptPartsFn[In any](fn func(context.Context, In) ([]*Part, error)) PromptingOption {
	return &promptingOptions{PromptFn: coerceFn("WithPromptPartsFn", fn)}
}

// outputOptions are options for the output of a prompt or generate request.
type outputOptions struct {
	OutputSchema       map[string]any // JSON schema of the output.
	OutputFormat       string         // Format of the output. If OutputSchema is set, this is set to OutputFormatJSON.
	OutputInstructions *string        // Instructions to add to conform the output to a schema. If nil, default instructions will be added. If empty string, no instructions will be added.
	CustomConstrained  bool           // Whether generation should use custom constrained output instead of native model constrained output.
}

// OutputOption is an option for the output of a prompt or generate request.
// It applies to [Genkit.DefinePrompt], [Genkit.DefineDataPrompt], and [Genkit.Generate] (and its
// variants).
type OutputOption interface {
	PromptOption
	GenerateOption
	applyOutput(*outputOptions)
}

// OutputSchemaOption is an [OutputOption] that provides an explicit output
// schema, inline or by name. Unlike the schema-inference and
// generation-steering options, it also applies to the tool constructors: a
// tool's output shape is decided by its function, so the only output options
// that make sense there are explicit schemas standing in for an Out type
// parameter of 'any'; a tool whose output a Go type can express should use
// the type parameter instead.
type OutputSchemaOption interface {
	OutputOption
	ToolOption
}

// applyOutput applies the option to the output options. The schema, format,
// and instructions are independent single-value slots, so the last option to
// set each one wins. This is what lets a caller-supplied [WithOutputSchema]
// override the schema [Genkit.GenerateData] injects while still using JSON output.
func (o *outputOptions) applyOutput(opts *outputOptions) {
	if o.OutputSchema != nil {
		opts.OutputSchema = o.OutputSchema
	}
	if o.OutputFormat != "" {
		opts.OutputFormat = o.OutputFormat
	}
	if o.OutputInstructions != nil {
		opts.OutputInstructions = o.OutputInstructions
	}
	if o.CustomConstrained {
		opts.CustomConstrained = true
	}
}

func (o *outputOptions) applyPrompt(opts *promptOptions)     { o.applyOutput(&opts.outputOptions) }
func (o *outputOptions) applyGenerate(opts *generateOptions) { o.applyOutput(&opts.outputOptions) }

// applyTool applies the option to the tool options. Only the explicit-schema
// output options reach here: [OutputSchemaOption] is the sole output option
// type that satisfies [ToolOption]. The schema is a single-value slot, so the
// last option to set it wins.
func (o *outputOptions) applyTool(tOpts *toolOptions) {
	if o.OutputSchema != nil {
		tOpts.OutputSchema = o.OutputSchema
	}
}

// WithOutputType sets the output format to JSON and the schema derived from the given value.
func WithOutputType(output any) OutputOption {
	return &outputOptions{
		OutputSchema: schema.Infer(output),
		OutputFormat: OutputFormatJSON,
	}
}

// WithOutputSchema manually provides a schema map for the output.
func WithOutputSchema(schema map[string]any) OutputSchemaOption {
	return &outputOptions{
		OutputSchema: schema,
		OutputFormat: OutputFormatJSON,
	}
}

// WithOutputSchemaName sets the schema name that will be resolved at execution time.
// Register the schema with [Genkit.RegisterSchema], [Genkit.RegisterSchemaFor], or
// [Genkit.RegisterSchemasFor].
func WithOutputSchemaName(name string) OutputSchemaOption {
	return &outputOptions{
		OutputSchema: schema.Ref(name),
		OutputFormat: OutputFormatJSON,
	}
}

// WithOutputFormat sets the format of the output.
func WithOutputFormat(format string) OutputOption {
	return &outputOptions{OutputFormat: format}
}

// WithOutputEnums sets the output format to enum and the schema based on the given values.
// Accepts any string-based type (e.g. type MyEnum string).
func WithOutputEnums[T ~string](values ...T) OutputOption {
	enumStrs := make([]string, len(values))
	for i, v := range values {
		enumStrs[i] = string(v)
	}
	return &outputOptions{
		OutputSchema: map[string]any{
			"type": "string",
			"enum": enumStrs,
		},
		OutputFormat: OutputFormatEnum,
	}
}

// WithOutputInstructions sets custom instructions for constraining output format in the prompt.
//
// When [WithOutputType] is used without this option, default instructions will be automatically set.
// If you provide empty instructions, no instructions will be added to the prompt.
//
// This will automatically set [WithCustomConstrainedOutput].
func WithOutputInstructions(instructions string) OutputOption {
	return &outputOptions{
		OutputInstructions: &instructions,
		CustomConstrained:  true,
	}
}

// WithCustomConstrainedOutput opts out of using the model's native constrained output generation.
//
// By default, the system will use the model's native constrained output capabilities when available.
// When this option is set, or when the model doesn't support native constraints, the system will
// use custom implementation to guide the model toward producing properly formatted output.
func WithCustomConstrainedOutput() OutputOption {
	return &outputOptions{CustomConstrained: true}
}

// executionOptions are options for the execution of a prompt or generate request.
type executionOptions struct {
	Stream      ModelStreamCallback // Function to call with each chunk of the generated response.
	chainStream bool                // Chain Stream after an existing callback instead of replacing it.
}

// ExecutionOption is an option for the execution of a prompt or generate
// request. It applies to [Genkit.Generate] (and its variants),
// [Genkit.GenerateWithRequest], [Prompt.Execute], and [Prompt.ExecuteStream].
type ExecutionOption interface {
	GenerateOption
	PromptExecuteOption
	applyExecution(*executionOptions)
}

// applyExecution fills the stream slot, honoring chainStream: a chained
// callback runs after any existing one instead of replacing it.
func (o *executionOptions) applyExecution(execOpts *executionOptions) {
	if o.Stream == nil {
		return
	}
	if prev, next := execOpts.Stream, o.Stream; o.chainStream && prev != nil {
		execOpts.Stream = func(ctx context.Context, chunk *ModelResponseChunk) error {
			if err := prev(ctx, chunk); err != nil {
				return err
			}
			return next(ctx, chunk)
		}
		return
	}
	execOpts.Stream = o.Stream
}

func (o *executionOptions) applyGenerate(opts *generateOptions) {
	o.applyExecution(&opts.executionOptions)
}

func (o *executionOptions) applyPromptExecute(opts *promptExecutionOptions) {
	o.applyExecution(&opts.executionOptions)
}

// WithStreaming sets the stream callback for the generate request.
// A callback is a function that is called with each chunk of the generated response before the final response is returned.
// Repeating this option takes the last callback set. The stream-returning
// APIs ([Genkit.GenerateStream], [Prompt.ExecuteStream], and their typed variants)
// attach their own iterator callback without displacing one set here; both
// receive every chunk.
func WithStreaming(callback ModelStreamCallback) ExecutionOption {
	return &executionOptions{Stream: callback}
}

// withChainedStreaming installs a stream callback without displacing one the
// caller already set: any existing callback runs first, then this one. The
// stream-returning wrappers use it to attach their iterator callback while
// keeping a caller-supplied [WithStreaming] observable; a plain WithStreaming
// appended after the caller's options would win the last-win slot and
// silently drop theirs.
func withChainedStreaming(callback ModelStreamCallback) ExecutionOption {
	return &executionOptions{Stream: callback, chainStream: true}
}

// embedderOptions holds configuration and input for an embedder request.
type embedderOptions struct {
	configOptions
	Embedder  EmbedderArg // Embedder to use.
	Documents []*Document // Documents to embed.
}

// EmbedderOption is an option for configuring an embedder request.
// It applies only to [Genkit.Embed].
type EmbedderOption interface {
	applyEmbedder(*embedderOptions)
}

func (o *embedderOptions) applyEmbedder(embedOpts *embedderOptions) {
	o.applyConfig(&embedOpts.configOptions)
	embedOpts.Documents = append(embedOpts.Documents, o.Documents...)

	if o.Embedder != nil {
		embedOpts.Embedder = o.Embedder
	}
}

// WithTextDocs adds text as input documents to an embedder. Repeating this
// option (or mixing it with [WithDocs]) appends.
func WithTextDocs(text ...string) EmbedderOption {
	docs := make([]*Document, len(text))
	for i, t := range text {
		docs[i] = DocumentFromText(t, nil)
	}
	return WithDocs(docs...)
}

// WithDocs adds documents as input to an embedder. Repeating this option (or
// mixing it with [WithTextDocs]) appends. Nil documents are skipped.
func WithDocs(docs ...*Document) EmbedderOption {
	return &embedderOptions{Documents: compactNonNil(docs)}
}

// WithEmbedder sets either an [Embedder] or an [EmbedderRef] that may contain
// a config. Passing [WithConfig] takes precedence over the config in
// WithEmbedder. A nil *Embedder, such as one from a lookup that found nothing,
// sets no embedder and does not replace an earlier one.
func WithEmbedder(embedder EmbedderArg) EmbedderOption {
	if base.IsNil(embedder) {
		embedder = nil
	}
	return &embedderOptions{Embedder: embedder}
}

// WithEmbedderName sets the embedder name to call for document embedding,
// typically formatted as "<provider>/<embedder-id>" (for example,
// "googlegenai/gemini-embedding-001").
//
// The name is resolved to an [Embedder] at request time; the provider prefix
// is what lets a dynamic plugin resolve arbitrary embedder IDs served by the
// provider on demand without pre-registration.
func WithEmbedderName(name string) EmbedderOption {
	return WithEmbedder(NewEmbedderRef(name, nil))
}

// generateOptions are options for generating a model response by calling a model directly.
type generateOptions struct {
	commonGenOptions
	promptingOptions
	outputOptions
	executionOptions
	RespondParts []*Part // Tool responses to return from interrupted tool calls.
	RestartParts []*Part // Tool requests to restart interrupted tools with.
	StepName     string  // Custom name for the generation step in traces.
	resume       bool    // Set by WithResume, even with no parts.
	pausedParts  []*Part // Still-interrupted parts given to WithResume; Generate rejects them.
}

// GenerateOption is an option for model generation, accepted by [Genkit.Generate],
// [Genkit.GenerateText], [Genkit.GenerateData], [Genkit.GenerateStream], and
// [Genkit.GenerateDataStream].
type GenerateOption interface {
	applyGenerate(*generateOptions)
}

func (o *generateOptions) applyGenerate(genOpts *generateOptions) {
	o.commonGenOptions.applyGenerate(genOpts)
	o.promptingOptions.applyGenerate(genOpts)
	o.outputOptions.applyGenerate(genOpts)
	o.executionOptions.applyGenerate(genOpts)

	genOpts.RespondParts = append(genOpts.RespondParts, o.RespondParts...)
	genOpts.RestartParts = append(genOpts.RestartParts, o.RestartParts...)
	genOpts.pausedParts = append(genOpts.pausedParts, o.pausedParts...)
	genOpts.resume = genOpts.resume || o.resume
	if o.StepName != "" {
		genOpts.StepName = o.StepName
	}
}

// WithResume resumes generation after an interrupt with the parts that
// resolve it: a restart part re-executes the tool and a response part answers
// the call outright. Both kinds go in one list, in any order; each part
// records which it is. Build them from the tool, with
// [InterruptedCall.Restart] and [InterruptedCall.Respond], or from the part,
// with [Part.ToToolRestart] and [Part.ToToolResponse]. Repeating this option
// appends.
//
// A part that is still paused, such as one from [ModelResponse.Interrupts]
// passed as is, fails the call with INVALID_ARGUMENT: resolve it first. With
// no parts, the call still resumes when the conversation ends on the model's
// tool requests, so an interrupt left unanswered fails it the same way a
// partial resume does, rather than reaching the model.
//
//	resp, err = g.Generate(ctx,
//		genkit.WithMessages(resp.History()...),
//		genkit.WithTools(transferMoney),
//		genkit.WithResume(parts...),
//	)
//
// Nil parts are skipped.
func WithResume(parts ...*Part) GenerateOption {
	o := &generateOptions{resume: true}
	for _, p := range parts {
		if p == nil {
			continue
		}
		switch {
		case p.IsToolResponse():
			o.RespondParts = append(o.RespondParts, p)
		case p.IsInterrupt() && !p.IsRestart():
			o.pausedParts = append(o.pausedParts, p)
		default:
			o.RestartParts = append(o.RestartParts, p)
		}
	}
	return o
}

// toolOptions holds configuration options for defining tools.
type toolOptions struct {
	inputOptions
	OutputSchema map[string]any // JSON schema of the tool's output.
	StrictSchema *bool
	Metadata     map[string]any // The tool's own metadata.
}

// ToolOption is an option for defining a tool, accepted by [Genkit.DefineTool],
// [Genkit.DefineResumableTool], [NewTool], and [NewResumableTool]. An explicit schema
// stands in for a type parameter, so the input options require In to be any
// and the output options require Out to be any; any other type panics at
// definition.
//
//   - [WithInputSchema]: Provide a JSON schema for the input
//   - [WithInputSchemaName]: Reference a pre-registered input schema by name
//   - [WithInputType]: Derive the input schema from a Go value (prefer the In type parameter)
//   - [WithOutputSchema]: Provide a JSON schema for the output
//   - [WithOutputSchemaName]: Reference a pre-registered output schema by name
//   - [WithStrictSchema]: Have the provider enforce the input schema strictly, where supported
//   - [WithMetadata]: Attach metadata, for example [genkit.dev/genkit/v2/tool.Hints] under [genkit.dev/genkit/v2/tool.HintsMetadataKey]
type ToolOption interface {
	applyTool(*toolOptions)
}

func (o *toolOptions) applyTool(opts *toolOptions) {
	if o.OutputSchema != nil {
		opts.OutputSchema = o.OutputSchema
	}
	if o.StrictSchema != nil {
		opts.StrictSchema = o.StrictSchema
	}
	if o.Metadata != nil {
		opts.Metadata = o.Metadata
	}
	o.inputOptions.applyTool(opts)
}

// WithStrictSchema controls whether the provider enforces strict JSON schema
// validation on this tool's input. Strict mode requires recursive
// additionalProperties: false and may reject some JSON Schema keywords
// (e.g. minItems/maxItems on Anthropic).
//
// When unset, the provider's default applies. Providers without strict-tool
// support ignore this option.
func WithStrictSchema(strict bool) ToolOption {
	return &toolOptions{StrictSchema: &strict}
}

// promptExecutionOptions are options for generating a model response by executing a prompt.
type promptExecutionOptions struct {
	commonGenOptions
	executionOptions
}

// PromptExecuteOption is an option for executing a prompt. It applies only to [Prompt.Execute] and [Prompt.ExecuteStream].
type PromptExecuteOption interface {
	applyPromptExecute(*promptExecutionOptions)
}

func (o *promptExecutionOptions) applyPromptExecute(pgOpts *promptExecutionOptions) {
	o.commonGenOptions.applyPromptExecute(pgOpts)
	o.executionOptions.applyPromptExecute(pgOpts)
}
