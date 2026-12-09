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
	"fmt"
	"maps"
	"reflect"
	"strings"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// ToolFunc is the function type for tool implementations. Inside it, the
// verbs of package [github.com/genkit-ai/genkit-go/v2/tool] act on the
// running call through ctx.
type ToolFunc[In, Out any] = func(ctx context.Context, input In) (Out, error)

// ResumableToolFunc is the function type for tools created with
// [NewResumableTool]. The resume parameter is nil on the first call and
// non-nil when the tool is being re-executed after an interrupt, holding the
// data the caller passed when restarting (the zero value of Res for a bare
// restart).
type ResumableToolFunc[In, Out, Res any] = func(ctx context.Context, input In, resume *Res) (Out, error)

// ToolArg is the interface for tool arguments. It is a tool value
// ([AnyTool]), a [ToolName] that is looked up in the registry, or a [Toolset]
// resolved when a generation starts.
//
// ToolArg is sealed: only the tools, toolsets, and names of this package
// satisfy it, so passing a model or an embedder where a tool is expected fails
// to compile.
type ToolArg interface {
	// Name returns the registry name of the tool or toolset.
	Name() string
	toolArg()
}

// ToolName is a distinct type for a tool name.
// It is meant to be passed where a ToolArg is expected but no Tool is had.
type ToolName string

func (ToolName) toolArg() {}

// Name returns the name of the tool.
func (t ToolName) Name() string {
	return (string)(t)
}

// ToolsetFunc returns the tools of a [Toolset] for one generation.
type ToolsetFunc = func(ctx context.Context) ([]AnyTool, error)

// Toolset is a named set of tools that is resolved when a generation starts,
// with that generation's context, rather than when the generation is
// configured. Pass it to [WithTools] like a single tool:
//
//	genkit.Generate(ctx, g, genkit.WithPrompt("..."), genkit.WithTools(files, search))
//
// A toolset suits tools that come from somewhere else and can change: the
// tools of an MCP server, or registered tools chosen for the user who makes
// the request. Unregistered tools from a toolset are registered for the
// generation only, under their own names, and must not shadow a different
// registered tool.
//
// A prompt defined with a toolset executes with it, also from the handle
// [LookupPrompt] returns. A request that names its tools, such as the one the
// Developer UI sends when it runs a prompt, cannot reach a toolset, which has
// no registered name: for that, register the tools, as the MCP plugin does.
//
// Create one with [NewToolset]. A type that embeds a Toolset is one too, so a
// client of a tool source can be passed to [WithTools] itself.
type Toolset interface {
	ToolArg
	// Tools returns the tools of the set for one generation.
	Tools(ctx context.Context) ([]AnyTool, error)
}

// NewToolset returns a [Toolset] named name whose tools fn returns. The name
// identifies the set in errors and traces; it is not a tool name and the model
// never sees it.
func NewToolset(name string, fn ToolsetFunc) Toolset {
	if name == "" {
		panic("genkit.NewToolset: name is required")
	}
	if fn == nil {
		panic("genkit.NewToolset: fn is required")
	}
	return &toolset{name: name, fn: fn}
}

// toolset is the [Toolset] that [NewToolset] returns.
type toolset struct {
	name string
	fn   ToolsetFunc
}

func (*toolset) toolArg() {}

// Name returns the name of the toolset.
func (t *toolset) Name() string { return t.name }

// Tools returns the tools of the set for one generation.
func (t *toolset) Tools(ctx context.Context) ([]AnyTool, error) {
	tools, err := t.fn(ctx)
	if err != nil {
		return nil, err
	}
	for _, tool := range tools {
		if tool == nil {
			return nil, errors.New("toolset returned a nil tool")
		}
	}
	return tools, nil
}

// ResumableTool is a tool backed by a registry action, the concrete
// type behind every tool constructor. In is the input the model fills in, Out
// is what the tool returns, and Res is what the tool is restarted with after
// it interrupts. [Tool] is the same type with Res fixed to a map, for
// tools that do not declare a resume type.
//
// It implements [AnyTool] and [AnyAction], so it goes wherever either is
// accepted: [WithTools], [Hooks.Tools], or the action slice a plugin returns
// from Init.
//
// An interrupt the tool raises comes back as a part in
// [ModelResponse.Interrupts]. [ResumableTool.Interrupted] claims
// the part for this tool and returns an [InterruptedCall], whose typed verbs
// build the part that resumes generation through [WithResume]:
//
//	for _, part := range resp.Interrupts() {
//		if call, ok := transferMoney.Interrupted(part); ok {
//			approved := askHuman(call.Input.Amount, call.Input.ToAccount)
//			parts = append(parts, call.Restart(Confirmation{Approved: approved}))
//		}
//	}
type ResumableTool[In, Out, Res any] struct {
	regBinder
	// action is named, not embedded; see Model. Unlike the other primitives it
	// is a AnyAction rather than a typed Action: LookupTool wraps a
	// registered tool as a Tool[any, any] without knowing its input type, so
	// the field cannot carry the type parameters.
	action   AnyAction
	registry *registry // Registry for schema resolution. Set when registered.
}

func newResumableToolHandle[In, Out, Res any](action AnyAction, reg *registry) *ResumableTool[In, Out, Res] {
	t := &ResumableTool[In, Out, Res]{
		action:   action,
		registry: reg,
	}
	t.regBinder = base.NewRegisterBinder(t, func(g any) { t.registerTool(g.(*Genkit)) })
	return t
}

// Tool is the tool type [NewTool] returns: a [ResumableTool]
// whose resume payload is an untyped map, which the tool reads with
// [github.com/genkit-ai/genkit-go/v2/tool.ResumeData]. Every method of
// [ResumableTool] is available on it, with [InterruptedCall.Restart]
// taking a map[string]any.
type Tool[In, Out any] = ResumableTool[In, Out, map[string]any]

// Pinned here so that breaking either interface fails the build at the type
// rather than at a call site.
var (
	_ AnyTool   = (*ResumableTool[any, any, any])(nil)
	_ AnyAction = (*ResumableTool[any, any, any])(nil)
)

// AnyTool is the type-erased view of a tool: what a model can call, what
// [Generate] accepts through [WithTools] and [Hooks.Tools], and what
// [LookupTool] finds by name. [Tool] and [ResumableTool] are generic, so a
// list of tools with different input and output types holds them as AnyTool.
// The result of every constructor satisfies it.
//
// An AnyTool runs. An interrupt it raised is resolved on the part, with
// [Part.ToToolRestart] and [Part.ToToolResponse], or with the typed verbs of
// the tool value when it is in scope (see
// [ResumableTool.Interrupted]).
type AnyTool interface {
	ToolArg
	// Definition returns the definition for this tool to be passed to models.
	Definition() *ToolDefinition
	// RunRaw runs this tool using the provided raw input and returns just the output.
	RunRaw(ctx context.Context, input any) (any, error)
	// RunRawMultipart runs this tool and returns the full [MultipartToolResponse].
	RunRawMultipart(ctx context.Context, input any) (*MultipartToolResponse, error)
	// registerTool registers the tool with the given registry. Generation uses it
	// to make a tool passed to [WithTools] or [Hooks.Tools] reachable for the
	// call; a tool from [LookupTool] is registered already.
	registerTool(g *Genkit)
	// toolAction returns the underlying action, so generation can tell when a
	// toolset returns a tool that is already registered.
	toolAction() AnyAction
}

// IsToolInterruptError reports whether err is an interrupt raised by a tool
// call (see [github.com/genkit-ai/genkit-go/v2/tool.Interrupt]) and returns the
// interrupt data as a map, nil for a bare interrupt. It is for code that runs a
// tool outside of [Generate], such as middleware; inside the loop, interrupts
// surface through [ModelResponse.Interrupts].
func IsToolInterruptError(err error) (bool, map[string]any) {
	var ie *base.ToolInterruptError
	if !errors.As(err, &ie) {
		return false, nil
	}
	// tool.Interrupt normalized the payload when it raised the interrupt;
	// the conversion here covers an error built with a struct directly.
	m, _ := base.ObjectPayload(ie.Data, "interrupt data")
	return true, m
}

// IsToolFailError reports whether err, or any error it wraps, was made with
// [github.com/genkit-ai/genkit-go/v2/tool.Fail]: an error the loop returns to
// the model as the tool's response instead of failing the generation. Use it
// to check in a test that a tool returns its error to the model.
func IsToolFailError(err error) bool {
	var fail *base.ToolFailError
	return errors.As(err, &fail)
}

// InterruptAs returns the data an interrupted tool request carries, decoded
// into T. A tool sends that data with
// [github.com/genkit-ai/genkit-go/v2/tool.Interrupt]; it is what the tool chose
// to say about the pause, e.g. why it needs approval. The input the model
// provided is on [InterruptedCall.Input] instead, typed by the tool. Returns
// the zero value and false if the part is not an interrupt, the interrupt
// carries no data, or the data does not decode into T.
//
//	for _, part := range resp.Interrupts() {
//		reason, ok := genkit.InterruptAs[TransferInterrupt](part)
//	}
func InterruptAs[T any](p *Part) (T, bool) {
	var zero T
	it := p.interruptState()
	if it == nil || it.Resolved || it.Data == nil {
		return zero, false
	}
	return base.ConvertTo[T](it.Data)
}

// toolStrictKey is the metadata key under metadata["tool"] used to carry the
// per-tool strict-schema flag through the action metadata and onto
// [ToolDefinition.Metadata]. Plugins consume this key directly.
const toolStrictKey = "strict"

// toolResumeSchemaKey is the metadata key under metadata["tool"] that carries
// the JSON schema of the tool's resume type, Res, and the key under which
// [Tool.Definition] surfaces it on [ToolDefinition.Metadata]. A tool
// made with [NewResumableTool] validates a resume payload that did not
// arrive as its Res against it.
const toolResumeSchemaKey = "resumeSchema"

// ToolHintsMetadataKey is the key in a tool's metadata (set with [WithMetadata]
// and read from [ToolDefinition.Metadata]) that holds the tool's [ToolHints].
const ToolHintsMetadataKey = "hints"

// ToolHints describe how a tool acts on the world, as MCP tool annotations
// do, with the same JSON names. Attach them to a tool with [WithMetadata]
// under [ToolHintsMetadataKey], and read them from [ToolDefinition.Metadata].
// They are hints, not guarantees: the code that reads them decides what to
// trust them for. A tool's own hints are what its author declared; the MCP
// plugin sets the hints of a server's tools only when told to trust them.
//
// A false or nil field is the cautious answer: a tool with no hints may
// change things, may not be safe to call twice, and may destroy data.
type ToolHints struct {
	// ReadOnly reports that the tool does not change its environment.
	ReadOnly bool `json:"readOnlyHint,omitempty"`
	// Idempotent reports that calling the tool again with the same input
	// has no further effect. It matters only when ReadOnly is false.
	Idempotent bool `json:"idempotentHint,omitempty"`
	// Destructive reports whether the tool may delete or overwrite data,
	// rather than only add to it; nil is unknown, which MCP treats as true.
	// It matters only when ReadOnly is false.
	Destructive *bool `json:"destructiveHint,omitempty"`
	// OpenWorld reports whether the tool reaches systems outside the app,
	// such as the web; nil is unknown, which MCP treats as true.
	OpenWorld *bool `json:"openWorldHint,omitempty"`
}

// applyStrictMetadata sets metadata["tool"][toolStrictKey] = *strict when
// strict is non-nil. A nil value leaves the metadata untouched.
func applyStrictMetadata(metadata map[string]any, strict *bool) {
	if strict == nil {
		return
	}
	toolMeta, _ := metadata["tool"].(map[string]any)
	if toolMeta == nil {
		toolMeta = map[string]any{}
		metadata["tool"] = toolMeta
	}
	toolMeta[toolStrictKey] = *strict
}

// requireAnyTypeParam panics unless the type parameter T is an interface type
// (in practice 'any'). The tool constructors call it before honoring an
// explicit schema option: the custom schema stands in for a type parameter of
// 'any', and a concrete T would silently disagree with the advertised schema.
// The requirement argument is the leading clause of the panic message, e.g.
// "WithInputSchema requires In".
func requireAnyTypeParam[T any](ctor, name, requirement string) {
	if typ := reflect.TypeFor[T](); typ.Kind() != reflect.Interface {
		panic(fmt.Errorf("%s %q: %s to be of type 'any', but got %v", ctor, name, requirement, typ))
	}
}

// requireObjectTypeParam panics unless the type parameter T is a struct or a
// map with string keys, the Go types that serialize to a JSON object.
// [NewResumableTool] calls it for Res: the resume payload rides on the
// restart part as a JSON object, and checking the type once at definition is
// what lets [InterruptedCall.Restart] build that part without an error to
// return. what names the type parameter in the panic message.
func requireObjectTypeParam[T any](ctor, name, what string) {
	typ := reflect.TypeFor[T]()
	if typ.Kind() != reflect.Struct && (typ.Kind() != reflect.Map || typ.Key().Kind() != reflect.String) {
		panic(fmt.Errorf("%s %q: %s must be a struct or a map with string keys, so that it serializes to a JSON object, but got %v", ctor, name, what, typ))
	}
	// A struct that encodes itself (time.Time, or one with its own
	// MarshalJSON) need not encode as an object; its schema says what it does.
	if base.SchemaMapFor[T]()["type"] != "object" {
		panic(fmt.Errorf("%s %q: %s must serialize to a JSON object, but %v encodes itself as something else", ctor, name, what, typ))
	}
}

// NewTool creates a new [Tool]. It can be passed directly to [Generate].
// The options it accepts are listed on [ToolOption]. Inside the function,
// [github.com/genkit-ai/genkit-go/v2/tool.AttachParts] adds content parts (e.g.
// media) to the response and
// [github.com/genkit-ai/genkit-go/v2/tool.SendChunk] streams progress, neither
// of which changes the signature.
//
// A tool that pauses generation to ask the caller something is made with
// [NewResumableTool] instead, which hands it the caller's answer.
func NewTool[In, Out any](name, description string, fn ToolFunc[In, Out], opts ...ToolOption) *Tool[In, Out] {
	return newTool[In, Out, map[string]any]("NewTool", name, description, opts, fn)
}

// NewResumableTool creates a new unregistered [ResumableTool]: a
// tool that can pause generation to ask the caller something and resume with
// the caller's answer, typed as Res. It can be passed directly to [Generate],
// which registers it for the duration of the call.
// The options it accepts are listed on [ToolOption].
//
// Inside the function, [github.com/genkit-ai/genkit-go/v2/tool.Interrupt] pauses
// generation; the resume parameter is nil on that first call and set to what
// the caller sent when the tool re-executes. Res must be a struct or a map with
// string keys whose JSON form is an object, so that the payload serializes to
// a JSON object on the restart part; any other type, or one that encodes
// itself as something else (time.Time, say), panics here, at definition.
//
// A payload the caller built as Res in process ([InterruptedCall.Restart]) is
// handed to the function as is. Any other payload, a map that crossed the wire
// or a value of another type, is read by its JSON shape: it is validated
// against the schema inferred from Res, which
// [ResumableTool.Definition] advertises as the "resumeSchema"
// metadata, and then decoded into Res, so a missing or mistyped field fails
// the resume with a clear error rather than arriving as a zero value. Res
// follows In's rules, so a field the caller may leave unset needs an omitempty
// tag.
func NewResumableTool[In, Out, Res any](name, description string, fn ResumableToolFunc[In, Out, Res], opts ...ToolOption) *ResumableTool[In, Out, Res] {
	const ctor = "NewResumableTool"
	requireObjectTypeParam[Res](ctor, name, "the resume type Res")
	resumeSchema := resumeSchemaFor[Res]()
	return newTool[In, Out, Res](ctor, name, description, opts, func(ctx context.Context, input In) (Out, error) {
		var resume *Res
		if v := base.ToolResumeKey.FromContext(ctx); v != nil {
			r, err := decodeResume[Res](v, resumeSchema)
			if err != nil {
				var zero Out
				return zero, status.Errorf(status.ErrInvalidArgument, "tool %q: resume data does not match the resume type: %w", name, err)
			}
			resume = &r
		}
		return fn(ctx, input, resume)
	})
}

// resumeSchemaFor returns the schema a resume payload is validated against:
// the one inferred from Res, with every field widened to accept null, as a
// typed config's schema is (see tolerateNulls). A Res the caller built with a
// pointer, slice, or map field unset serializes that field as null, and the
// inferred schema alone would reject the caller's own value once it crossed
// the wire. A missing required field still fails.
func resumeSchemaFor[Res any]() map[string]any {
	schema := base.SchemaMapFor[Res]()
	tolerateNulls(schema)
	return schema
}

// decodeResume reads a resume payload as Res. A value the caller built as Res
// is handed over as is, with its Go types, since the compiler already checked
// it. Any other value is read by its JSON shape, the one reading that holds
// whether the payload stayed in process or crossed the wire: converted to the
// JSON object it serializes to, validated against schema, and decoded into
// Res.
func decodeResume[Res any](v any, schema map[string]any) (Res, error) {
	if r, ok := v.(Res); ok {
		return r, nil
	}
	if p, ok := v.(*Res); ok && p != nil {
		return *p, nil
	}
	var zero Res
	m, err := base.ObjectPayload(v, "resume data")
	if err != nil {
		return zero, err
	}
	if m == nil {
		m = map[string]any{}
	}
	if err := base.ValidateValue(m, schema); err != nil {
		return zero, err
	}
	return base.MapToStruct[Res](m)
}

// newTool builds the action behind a tool whose function returns Out: it
// applies the options, records Out's schema as the output the tool
// advertises, and wraps run in the multipart envelope every tool speaks
// internally. ctor names the constructor in panic messages.
func newTool[In, Out, Res any](ctor, name, description string, opts []ToolOption, run func(ctx context.Context, input In) (Out, error)) *ResumableTool[In, Out, Res] {
	toolOpts := applyToolOptions[In](ctor, name, opts)
	if toolOpts.OutputSchema != nil {
		requireAnyTypeParam[Out](ctor, name, "WithOutputSchema and WithOutputSchemaName require Out")
	}

	// An explicit schema stands in for the output type, so it is the one
	// advertised; otherwise the schema inferred from Out, none for any.
	outputSchema := toolOpts.OutputSchema
	if outputSchema == nil {
		outputSchema = base.SchemaMapFor[Out]()
	}
	metadata := toolMetadata(name, description, toolOpts.Metadata, resumeSchemaFor[Res]())
	applyStrictMetadata(metadata, toolOpts.StrictSchema)
	wrapped := func(ctx context.Context, input In) (*MultipartToolResponse, error) {
		return runToolFunc(ctx, name, func(ctx context.Context) (*MultipartToolResponse, error) {
			output, err := run(ctx, input)
			if err != nil {
				return nil, err
			}
			return &MultipartToolResponse{Output: output}, nil
		})
	}
	action := NewAction(ActionTypeToolV2, name, &ActionOptions{
		Metadata:     metadata,
		InputSchema:  toolOpts.InputSchema,
		OutputSchema: outputSchema,
	}, wrapped)
	return newResumableToolHandle[In, Out, Res](action, nil)
}

// applyToolOptions applies opts and checks that an explicit input schema comes
// with an In of any, since the schema stands in for the type parameter. ctor
// names the constructor in the panic message.
func applyToolOptions[In any](ctor, name string, opts []ToolOption) *toolOptions {
	toolOpts := &toolOptions{}
	for _, opt := range opts {
		opt.applyTool(toolOpts)
	}
	if toolOpts.InputSchema != nil {
		requireAnyTypeParam[In](ctor, name, "WithInputSchema requires In")
	}
	return toolOpts
}

// toolActionKeys are the keys of a tool action's metadata that the framework
// sets. The other keys are the tool's own metadata (see [WithMetadata]).
var toolActionKeys = []string{"type", "name", "description", "tool", "dynamic"}

// toolMetadata builds the action metadata every tool constructor records:
// the tool's own metadata, given with [WithMetadata], with the framework's
// keys over it, as in the JS runtime. resumeSchema, the schema of the tool's
// resume type, rides under the "tool" map with the per-tool flags. A Go tool
// attaches content parts at run time rather than declaring them, so it is
// never "multipart" in the sense of the JS runtime's flag.
func toolMetadata(name, description string, own, resumeSchema map[string]any) map[string]any {
	toolMeta := map[string]any{"multipart": false}
	if resumeSchema != nil {
		toolMeta[toolResumeSchemaKey] = resumeSchema
	}
	metadata := maps.Clone(own)
	if metadata == nil {
		metadata = map[string]any{}
	}
	maps.Copy(metadata, map[string]any{
		"type":        ActionTypeToolV2,
		"name":        name,
		"description": description,
		"tool":        toolMeta,
		"dynamic":     true,
	})
	return metadata
}

// runToolFunc runs one invocation of the tool named name. The generate loop
// installs the part sink [github.com/genkit-ai/genkit-go/v2/tool.AttachParts]
// writes to around the whole tool call, WrapTool hooks included, folds it
// when the call returns, and marks the tool stage for the tool to claim (see
// [base.ToolCall]). Any other run is a call of its own: a direct run (RunRaw,
// the Dev UI), or a tool run under another call's context, such as a tool
// that calls another tool directly. It gets its own sink, folded here, and
// none of the enclosing call's restart state, so the enclosing call's
// attachments and resume stay with that call.
func runToolFunc(ctx context.Context, name string, run func(ctx context.Context) (*MultipartToolResponse, error)) (*MultipartToolResponse, error) {
	if base.ToolPartSinkKey.FromContext(ctx) != nil && base.ToolCallKey.FromContext(ctx).Claim(name) {
		resp, err := run(ctx)
		if err != nil {
			return nil, err
		}
		if resp == nil {
			resp = &MultipartToolResponse{}
		}
		return resp, nil
	}
	sink := &base.PartSink{}
	defer sink.Close() // On an error, too.
	ctx = base.ToolPartSinkKey.NewContext(ctx, sink)
	ctx = base.ToolCallKey.NewContext(ctx, nil)
	ctx = base.ToolRestartKey.NewContext(ctx, nil)
	ctx = base.ToolHookKey.NewContext(ctx, "")
	ctx = base.ToolResumeKey.NewContext(ctx, nil)
	ctx = base.ToolOriginalInputKey.NewContext(ctx, nil)
	ctx = base.ToolReleasedKey.NewContext(ctx, false)
	resp, err := run(ctx)
	if err != nil {
		return nil, err
	}
	return foldAttachedParts(resp, sink), nil
}

// foldAttachedParts adds what was attached to sink during a tool call to resp
// and returns it: the parts after its content, and the metadata merged over
// its metadata, an attached key replacing the one resp carries. A function may
// return a nil response with no error, which the envelope treats as an empty
// one, so the attachments still have a response to land on.
func foldAttachedParts(resp *MultipartToolResponse, sink *base.PartSink) *MultipartToolResponse {
	if resp == nil {
		resp = &MultipartToolResponse{}
	}
	parts, metadata := sink.Close()
	for _, p := range parts {
		if part, ok := p.(*Part); ok {
			resp.Content = append(resp.Content, part)
		}
	}
	if len(metadata) > 0 {
		// Cloned, so a map the function returned is not written through.
		merged := maps.Clone(resp.Metadata)
		if merged == nil {
			merged = make(map[string]any, len(metadata))
		}
		maps.Copy(merged, metadata)
		resp.Metadata = merged
	}
	return resp
}

func (*ResumableTool[In, Out, Res]) toolArg() {}

func (t *ResumableTool[In, Out, Res]) toolAction() AnyAction {
	if t == nil {
		return nil
	}
	return t.action
}

// Name returns the name of the tool, or "" for a nil tool.
func (t *ResumableTool[In, Out, Res]) Name() string {
	if t == nil {
		return ""
	}
	return t.action.Name()
}

// Definition returns the [ToolDefinition] for this tool: the schemas a model
// sees, plus, under Metadata, the tool's own metadata (see [WithMetadata]),
// the multipart flag, the strict flag when set, and "resumeSchema", the JSON
// schema of the payload a restart delivers to the tool, inferred from Res.
// The tool validates a payload that did not arrive as its Res against it
// before it re-executes.
func (t *ResumableTool[In, Out, Res]) Definition() *ToolDefinition {
	desc := t.action.Desc()

	// Resolve the input schema if it contains a $ref.
	inputSchema := desc.InputSchema
	if t.registry != nil {
		if resolved, err := resolveSchema(t.registry, inputSchema); err == nil {
			inputSchema = resolved
		}
	}

	// The output schema of a tool action is the tool's declared output, none
	// when its output type carries no schema, e.g. any.
	outputSchema := desc.OutputSchema

	// Resolve the output schema if it contains a $ref.
	if t.registry != nil && outputSchema != nil {
		if resolved, err := resolveSchema(t.registry, outputSchema); err == nil {
			outputSchema = resolved
		}
	}

	toolMeta := toolMetaOf(desc)
	metadata := maps.Clone(desc.Metadata)
	for _, k := range toolActionKeys {
		delete(metadata, k)
	}
	if metadata == nil {
		metadata = map[string]any{}
	}
	metadata["multipart"] = toolMeta["multipart"] == true
	if s, ok := toolMeta[toolStrictKey].(bool); ok {
		metadata[toolStrictKey] = s
	}
	if s, ok := toolMeta[toolResumeSchemaKey].(map[string]any); ok {
		metadata[toolResumeSchemaKey] = s
	}

	return &ToolDefinition{
		Name:         desc.Name,
		Description:  desc.Description,
		InputSchema:  inputSchema,
		OutputSchema: outputSchema,
		Metadata:     metadata,
	}
}

// registerTool registers the tool with g under both "tool.v2" and the legacy
// "tool" key.
func (t *ResumableTool[In, Out, Res]) registerTool(g *Genkit) {
	t.registry = g.reg
	registerAction(g, t.action)
	// Also register under the "tool" key, where the Dev UI and the other
	// runtimes look for a tool that is not multipart, which no Go tool is.
	provider, id := ParseName(t.action.Name())
	g.reg.registerAction(NewKey(ActionTypeTool, provider, id), t.action)
}

// Desc returns the tool's action descriptor: its name, schemas, and metadata.
func (t *ResumableTool[In, Out, Res]) Desc() ActionDesc { return t.action.Desc() }

// toolMetaOf returns the "tool" map of an action's metadata, where
// [toolMetadata] records the per-tool flags; nil when absent, so lookups on
// it are safe.
func toolMetaOf(desc ActionDesc) map[string]any {
	m, _ := desc.Metadata["tool"].(map[string]any)
	return m
}

// errNilTool is the error the run methods return when called on a nil tool
// value, typically a package-level tool variable used before it was defined.
func errNilTool(method string) error {
	return status.Errorf(status.ErrInvalidArgument, "Tool.%s: tool called on a nil tool; check that all tools are defined", method)
}

// RunJSON runs the tool on JSON-encoded input and returns the JSON-encoded
// multipart response envelope, which is what the registry serves for this
// tool, with the run's trace and span IDs. Prefer [ResumableTool.RunRaw],
// which unwraps the envelope's output for a regular tool.
func (t *ResumableTool[In, Out, Res]) RunJSON(ctx context.Context, input json.RawMessage, cb StreamCallback[json.RawMessage]) (RunResult, error) {
	return t.action.RunJSON(ctx, input, cb)
}

// Run runs the tool on input and returns its output, as calling the tool's
// function through the framework does: with its tracing span and schema
// checks. A tool raising an interrupt returns the interrupt as the error. A
// tool looked up by name, typed [AnyTool], has an untyped input and output;
// call [ResumableTool.RunRaw] on it instead.
//
//	weather, err := weatherTool.Run(ctx, WeatherInput{City: "Paris"})
func (t *ResumableTool[In, Out, Res]) Run(ctx context.Context, input In) (Out, error) {
	if t == nil {
		return base.Zero[Out](), errNilTool("Run")
	}
	var resp *MultipartToolResponse
	if a, ok := t.action.(*Action[In, *MultipartToolResponse, struct{}]); ok {
		r, err := a.Run(ctx, input, nil)
		if err != nil {
			return base.Zero[Out](), &toolCallError{name: t.Name(), err: err}
		}
		resp = r
	} else {
		// A tool wrapped from a registered action of another input type.
		r, err := t.RunRawMultipart(ctx, input)
		if err != nil {
			return base.Zero[Out](), err
		}
		resp = r
	}
	out, err := base.ConvertToExact[Out](resp.Output)
	if err != nil {
		return base.Zero[Out](), status.Errorf(status.ErrInvalidOutput, "output of tool %q: %w", t.Name(), err)
	}
	return out, nil
}

// RunRaw runs this tool using the provided raw map format data (JSON parsed as map[string]any).
func (t *ResumableTool[In, Out, Res]) RunRaw(ctx context.Context, input any) (any, error) {
	resp, err := t.RunRawMultipart(ctx, input)
	if err != nil {
		return nil, err
	}
	return resp.Output, nil
}

// RunRawMultipart runs this tool using the provided raw map format data (JSON parsed as map[string]any).
// It returns the full multipart response.
func (t *ResumableTool[In, Out, Res]) RunRawMultipart(ctx context.Context, input any) (*MultipartToolResponse, error) {
	if t == nil {
		return nil, errNilTool("RunRawMultipart")
	}
	mi, err := json.Marshal(input)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidInput, "marshalling input for tool %q: %w", t.Name(), err)
	}
	output, err := t.action.RunJSON(ctx, mi, nil)
	if err != nil {
		return nil, &toolCallError{name: t.Name(), err: err}
	}

	var resp MultipartToolResponse
	if err := json.Unmarshal(output.Output, &resp); err != nil {
		return nil, status.Errorf(status.ErrInvalidOutput, "parsing output of tool %q: %w", t.Name(), err)
	}
	return &resp, nil
}

// toolCallError is the error of a tool's action, prefixed with the tool's
// name for the caller. The tool loop drops the prefix when it returns the
// error to the model, whose tool response already names the call.
type toolCallError struct {
	name string
	err  error
}

func (e *toolCallError) Error() string {
	return fmt.Sprintf("error calling tool %v: %v", e.name, e.err)
}

func (e *toolCallError) Unwrap() error { return e.err }

// LookupTool looks up the tool in the registry by provided name and returns it.
// It checks for "tool.v2" first, then falls back to "tool" for legacy compatibility.
// Since the types are not known at lookup time, it returns a type-erased tool;
// an interrupt it raised is resolved on the part, with [Part.ToToolRestart] and
// [Part.ToToolResponse].
func LookupTool(g *Genkit, name string) AnyTool {
	if name == "" {
		return nil
	}
	provider, id := ParseName(name)

	// First try tool.v2 (all new tools are registered here)
	key := NewKey(ActionTypeToolV2, provider, id)
	action := g.resolveAction(key)

	// Fall back to tool for legacy compatibility
	if action == nil {
		key = NewKey(ActionTypeTool, provider, id)
		action = g.resolveAction(key)
	}

	if action == nil {
		return nil
	}
	return newResumableToolHandle[any, any, map[string]any](action, g.reg)
}

// --- Resolving an interrupt ---

// InterruptedCall is a typed view of an interrupted call to one tool: the part
// as received, the input decoded to the tool's In type, and the verbs that
// resolve the interrupt. Res is the type of the answer the stage that paused
// the call reads. [ResumableTool.Interrupted] returns one for the tool's
// own interrupt, where Res is the tool's resume type, and
// [MiddlewareInterrupted] returns one for a hold, an interrupt a middleware's
// WrapTool hook raised before the tool ran, where Res is the hook's answer
// type and In and Out are untyped, since a hook holds any tool. Both return
// one only for an unresolved interrupt, and Res is checked to serialize as a
// JSON object, so nothing here can fail: each verb returns the part that
// resumes generation through [WithResume].
//
// Read the data the stage sent when it paused, if any, with [InterruptAs] on
// Part.
type InterruptedCall[In, Out, Res any] struct {
	// Part is the interrupted tool request, as received.
	Part *Part
	// Input is the tool's input, as the model provided it.
	Input In
}

// Interrupted claims part for this tool: it reports whether part is an
// unresolved interrupt of this tool and, when it is, returns the call with
// its input decoded. A nil part, a part of another kind, an interrupt already
// resolved, an interrupt of another tool, a hold a WrapTool hook raised for
// this tool (a middleware's interrupt, which [MiddlewareInterrupted] claims),
// or an input that no longer decodes as In all report false. Iterate
// [ModelResponse.Interrupts] and claim each part with the tools that could
// have raised it:
//
//	for _, part := range resp.Interrupts() {
//		if call, ok := transferMoney.Interrupted(part); ok {
//			parts = append(parts, call.Respond(&TransferOutput{Status: "declined"}))
//		}
//	}
func (t *ResumableTool[In, Out, Res]) Interrupted(part *Part) (*InterruptedCall[In, Out, Res], bool) {
	if t == nil || !part.IsInterrupt() || part.ToolRequest.Name != t.Name() {
		return nil, false
	}
	if it := part.interruptState(); it.RaisedBy != "" {
		// A WrapTool hook held the call before the tool ran, so the pause
		// is the hook's question, not this tool's: the restart answers the
		// hook, and the tool then runs afresh. The typed verbs would answer
		// the wrong party.
		logger.Debug(context.Background(), "tool declined to claim an interrupt a middleware raised; answer it with Part.ToToolRestart", "tool", t.Name(), "middleware", it.RaisedBy)
		return nil, false
	}
	input, err := base.ConvertToExact[In](part.ToolRequest.Input)
	if err != nil {
		// The part is this tool's, so a decode failure is a mismatch between
		// In and the recorded input (a field's type changed since the
		// session was stored, say), not another tool's part. The claim still
		// reports false, as documented, and says why here, since the
		// unresolved request the next Generate reports cannot.
		logger.Debug(context.Background(), "tool declined to claim its interrupt: the input does not decode as In", "tool", t.Name(), "error", err)
		return nil, false
	}
	return &InterruptedCall[In, Out, Res]{Part: part, Input: input}, true
}

// MiddlewareInterrupted claims part for the middleware named name: it reports
// whether part is an unresolved hold that the WrapTool hook of that middleware
// raised and, when it is, returns the call, with Res as the answer type the
// hook reads. A hold is matched by its [ToolInterrupt.RaisedBy] stage, the
// middleware's name or, when the name repeats in the chain, the name with a
// "#n" suffix, so two instances of one middleware are not told apart. A tool's
// own interrupt, another middleware's hold, and a hold that records no stage
// all report false.
//
// A hold is answered with [InterruptedCall.Restart], whose payload the hook
// reads. [InterruptedCall.Respond] runs neither the hook nor the tool: its
// output stands in for the tool's and must match the tool's output schema,
// so it cannot carry a refusal.
//
// It is for middleware authors, who wrap it in a function of their own that
// fixes name and Res, so that applications claim the middleware's holds the
// way they claim a tool's interrupts:
//
//	func ToolApprovalInterrupted(part *genkit.Part) (*genkit.InterruptedCall[any, any, ToolCallDecision], bool) {
//		return genkit.MiddlewareInterrupted[ToolCallDecision](ToolApproval{}.Name(), part)
//	}
//
// It panics if Res does not serialize to a JSON object (a struct or a map with
// string keys), as [NewResumableTool] does for a tool's resume type.
func MiddlewareInterrupted[Res any](name string, part *Part) (*InterruptedCall[any, any, Res], bool) {
	requireObjectTypeParam[Res]("MiddlewareInterrupted", name, "the answer type Res")
	if !part.IsInterrupt() {
		return nil, false
	}
	it := part.interruptState()
	if it == nil || !isStageOf(it.RaisedBy, name) {
		return nil, false
	}
	return &InterruptedCall[any, any, Res]{Part: part, Input: part.ToolRequest.Input}, true
}

// isStageOf reports whether stage, a [ToolInterrupt.RaisedBy] id, names the
// middleware called name: the name itself, or the name with the "#n" suffix
// toolStages gives a repeat.
func isStageOf(stage, name string) bool {
	if stage == "" || name == "" {
		return false
	}
	if stage == name {
		return true
	}
	n, ok := strings.CutPrefix(stage, name+"#")
	if !ok || n == "" {
		return false
	}
	for _, c := range n {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

// Restart returns the part that re-executes the tool with resume delivered to
// the stage that paused it: the tool's resume parameter, or, for a hold, the WrapTool hook that raised it, which reads it with
// [github.com/genkit-ai/genkit-go/v2/tool.ResumeData] before the tool runs as
// a fresh call. A nil map is a bare restart: the part carries the
// bare marker and the tool re-executes with an empty payload, so restarting
// is itself the approval for a tool that keys on the presence of a resume. A
// struct Res has no bare form: its zero value is sent as an object with zero
// fields, which the tool reads the same way and a peer runtime sees as an
// explicit answer. The tool receives resume as built, so it needs no
// validation, while the same part read back after a wire hop is validated
// against the schema inferred from Res.
func (c *InterruptedCall[In, Out, Res]) Restart(resume Res) *Part {
	return buildRestartPart(c.Part, resume, nil, false)
}

// RestartWithInput is [InterruptedCall.Restart] with the tool's input replaced
// by input, for a person who revised the request before approving it. The tool
// re-executes with the new input, whatever its value (a nil pointer or map is
// sent as JSON null), and the original stays on [ToolRestart.OriginalInput],
// where [github.com/genkit-ai/genkit-go/v2/tool.OriginalInput] reads it.
func (c *InterruptedCall[In, Out, Res]) RestartWithInput(input In, resume Res) *Part {
	return buildRestartPart(c.Part, resume, input, true)
}

// Respond returns the part that answers the call with output, without
// re-executing the tool: the model sees output as the tool's result. The
// output is validated against the tool's output schema when generation
// resumes.
func (c *InterruptedCall[In, Out, Res]) Respond(output Out) *Part {
	return newResponsePart(c.Part, output, nil)
}

// ToToolRestart converts this interrupted tool request into the restart [Part]
// that re-executes the tool, for [WithResume]. It is the verb for code
// that holds only the part, such as a handler resolving an interrupt raised by
// a middleware's tool; with the tool value in scope,
// [ResumableTool.Interrupted] gives the same verb typed.
//
// resume is delivered to the stage that raised the interrupt: the tool's resume
// parameter, for the tool's own interrupt, where a tool with a resume type
// reads it by its JSON shape, validated against its
// resume schema (see [ResumableTool.Definition]), unless it is
// already a value of that type; or the WrapTool hook that held the
// call, which reads it with [github.com/genkit-ai/genkit-go/v2/tool.ResumeData],
// after which the tool runs as a fresh call. It must serialize to a JSON object
// (a struct or a map). nil is a bare restart, an empty object. For the tool's
// own interrupt, restarting is itself the approval when the tool keys on the
// presence of a resume, while a tool whose resume type has required fields
// needs them filled in. A hook's hold needs the payload that hook names, such
// as {"toolApproved": true} for [github.com/genkit-ai/genkit-go/v2/middleware.ToolApproval],
// which refuses the call on any other restart, a bare one included.
//
//	for _, part := range resp.Interrupts() {
//		restart, err := part.ToToolRestart(map[string]any{"toolApproved": true})
//	}
func (p *Part) ToToolRestart(resume any) (*Part, error) {
	return p.toToolRestart("Part.ToToolRestart", resume, nil, false)
}

// ToToolRestartWithInput is [Part.ToToolRestart] with the tool's input
// replaced by input, which must be non-nil: with no type to say what the
// tool expects, a nil input is taken for a mistake rather than sent as JSON
// null. The original input stays on [ToolRestart.OriginalInput].
func (p *Part) ToToolRestartWithInput(input, resume any) (*Part, error) {
	const fnName = "Part.ToToolRestartWithInput"
	if base.IsNil(input) {
		return nil, status.Errorf(status.ErrInvalidArgument, "%s: input is nil; use ToToolRestart to keep the tool's input", fnName)
	}
	return p.toToolRestart(fnName, resume, input, true)
}

// toToolRestart checks p and resume for the exported restart verbs, which
// differ only in the name they report and in whether newInput replaces the
// tool's input.
func (p *Part) toToolRestart(fnName string, resume, newInput any, replace bool) (*Part, error) {
	if !p.IsInterrupt() {
		return nil, status.Errorf(ErrInvalidPart, "%s: part is not an interrupted tool request", fnName)
	}
	if err := base.CheckObjectPayload(resume, "resume data"); err != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "%s: %w", fnName, err)
	}
	return buildRestartPart(p, resume, newInput, replace), nil
}

// ToToolResponse converts this interrupted tool request into the tool response
// [Part] that answers it with output, for [WithResume], without
// re-executing the tool. The output is validated against the tool's output
// schema when generation resumes. With the tool value in scope,
// [ResumableTool.Interrupted] gives the same verb typed.
func (p *Part) ToToolResponse(output any) (*Part, error) {
	if !p.IsInterrupt() {
		return nil, status.Errorf(ErrInvalidPart, "Part.ToToolResponse: part is not an interrupted tool request")
	}
	return newResponsePart(p, output, nil), nil
}

// buildRestartPart builds the tool request [Part] that re-executes an
// interrupted call. The new part keeps the interrupted part's metadata, less
// its interrupt state. resume is the payload delivered to the tool, already
// validated to serialize as a JSON object, or nil for a bare restart; a nil
// map or pointer is a bare restart too. When replace is set, newInput
// replaces the input the tool re-executes with, whatever its value, and the
// original is preserved on [ToolRestart.OriginalInput]; the verbs decide
// replacement, so that a nil newInput is never mistaken for "keep the input"
// or the other way round.
func buildRestartPart(interruptPart *Part, resume, newInput any, replace bool) *Part {
	toolReq := interruptPart.ToolRequest
	input, originalInput := toolReq.Input, any(nil)
	if replace {
		input, originalInput = newInput, input
	}

	restartPart := NewToolRequestPart(&ToolRequest{
		Name:  toolReq.Name,
		Ref:   toolReq.Ref,
		Input: input,
	})
	// The restart keeps the interrupted part's metadata, less its interrupt
	// state and less the loop's bookkeeping of a sibling's outcome
	// (pendingOutput and its companions), which describes the request in
	// history, not the restart.
	restartPart.Metadata = stripPendingKeys(stripWireKeys(maps.Clone(interruptPart.Metadata)))
	restartPart.Restart = &ToolRestart{Resume: bareIfNil(resume), OriginalInput: originalInput}
	return restartPart
}

// bareIfNil normalizes an interrupt or resume payload: an untyped nil, a nil
// map, or a nil pointer all mean a bare interrupt or restart, so they become
// an untyped nil rather than a typed nil inside the interface, which would
// serialize as JSON null instead of the bare marker.
func bareIfNil(v any) any {
	if base.IsNil(v) {
		return nil
	}
	return v
}

// newResponsePart builds the tool response [Part] that resolves an interrupted
// call with a pre-computed output. The generate loop resolves the interrupt by
// the part's place in the Respond list, matched on tool name and ref; the
// interruptResponse marker is the wire contract's mark of a caller-provided
// response, which the JS runtime writes too, and metadata, when non-nil,
// rides under it in place of the bare marker.
func newResponsePart(interruptPart *Part, output any, metadata map[string]any) *Part {
	resp := NewResponseForToolRequest(interruptPart, output)
	resp.Metadata = map[string]any{metaInterruptResponse: true}
	if metadata != nil {
		resp.Metadata[metaInterruptResponse] = metadata
	}
	return resp
}

// resolveUniqueTools resolves the list of tool refs to a list of all tool names and new tools that must be registered.
// A [Toolset] is expanded into its tools. Unregistered tools from a toolset
// must not shadow a different registered tool of the same name; a toolset may
// return registered tools directly.
// Returns an error if there are tool refs with duplicate names.
func resolveUniqueTools(ctx context.Context, g *Genkit, toolRefs []ToolArg) (toolNames []string, newTools []AnyTool, err error) {
	toolMap := make(map[string]bool)
	add := func(name string) error {
		if toolMap[name] {
			return status.Errorf(status.ErrInvalidArgument, "duplicate tool %q", name)
		}
		toolMap[name] = true
		toolNames = append(toolNames, name)
		return nil
	}

	for _, toolRef := range toolRefs {
		if ts, ok := toolRef.(Toolset); ok {
			tools, err := ts.Tools(ctx)
			if err != nil {
				return nil, nil, fmt.Errorf("toolset %q: %w", ts.Name(), err)
			}
			for _, tool := range tools {
				if base.IsNil(tool) {
					return nil, nil, fmt.Errorf("toolset %q: returned a nil tool", ts.Name())
				}
				name := tool.Name()
				if err := add(name); err != nil {
					return nil, nil, err
				}
				if existing := LookupTool(g, name); existing != nil {
					if existing.toolAction() == tool.toolAction() {
						continue
					}
					return nil, nil, status.Errorf(status.ErrInvalidArgument, "tool %q of toolset %q has the name of a registered tool", name, ts.Name())
				}
				newTools = append(newTools, tool)
			}
			continue
		}

		name := toolRef.Name()
		if err := add(name); err != nil {
			return nil, nil, err
		}
		if LookupTool(g, name) == nil {
			if tool, ok := toolRef.(AnyTool); ok {
				newTools = append(newTools, tool)
			}
		}
	}

	return toolNames, newTools, nil
}
