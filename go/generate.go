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
	"iter"
	"log/slog"
	"maps"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
)

// ModelArg is the interface for model arguments. It is either a model value
// ([Model] or [BackgroundModel]), which generation calls directly whether or not
// it is registered, or a reference such as [ModelRef] whose name is looked up
// in the registry.
//
// ModelArg is sealed: only the models and references of this package satisfy
// it, so passing a tool or an embedder where a model is expected fails to
// compile.
type ModelArg interface {
	// Name returns the registry name of the model.
	Name() string
	modelArg()
}

// ModelRef holds a model name and optional default configuration.
//
// ModelRef marshals as a JSON object {"name": "...", "config": ...} and
// unmarshals from either that object or a plain model name string.
type ModelRef struct {
	name   string
	config any
}

// modelFunc is the untyped form of a model function that the built-in
// wrappers and middleware chain around: the config stays on the request.
type modelFunc = action.StreamingFunc[*ModelRequest, *ModelResponse, *ModelResponseChunk]

// ModelFunc generates a [ModelResponse] for a request, optionally streaming
// chunks through the callback. It receives the request's config as a typed
// Config: the framework deserializes the request's raw config into it before
// calling the function (see [NewModel]). Use any for a model that reads the
// config from the request itself.
type ModelFunc[Config any] = func(context.Context, *ModelRequest, Config, ModelStreamCallback) (*ModelResponse, error)

// ModelStreamCallback is a stream callback of a Model.
type ModelStreamCallback = func(context.Context, *ModelResponseChunk) error

// modelMiddleware wraps a [modelFunc]. Every model is built with a fixed chain
// of them (see [NewModel]); callers add behavior with [Middleware].
type modelMiddleware = func(modelFunc) modelFunc

// Model is a generative model backed by a registry action. Create one with
// [NewModel], or [Genkit.DefineModel] in an application, and find a registered one
// with [Genkit.LookupModel]. Pass it to [WithModel] to use it for generation, or
// return it from a plugin's Init for the framework to register.
//
// It implements [action.Any].
type Model struct {
	regBinder
	// action is a named field rather than an embedded one, as in every
	// primitive: callers cannot replace it, nothing is promoted, and the
	// methods declared on the type, all of which godoc shows, are its whole
	// surface.
	action *action.Action[*ModelRequest, *ModelResponse, *ModelResponseChunk]
}

func newModelHandle(act *action.Action[*ModelRequest, *ModelResponse, *ModelResponseChunk]) *Model {
	h := &Model{action: act}
	h.regBinder = base.NewRegisterBinder(h, func(g any) { registerAction(g.(*Genkit), act) })
	return h
}

// Pinned here so that breaking the interface fails the build at the type
// rather than at a call site.
var _ action.Any = (*Model)(nil)

// Name returns the registry name of the model, or "" for a nil model, so
// that a model a lookup did not find reads as no model rather than panicking.
func (m *Model) Name() string {
	if m == nil {
		return ""
	}
	return m.action.Name()
}

func (*Model) modelArg() {}

// Desc returns the model's action descriptor: its name, schemas, and metadata.
func (m *Model) Desc() action.Desc { return m.action.Desc() }

// RunJSON runs the model with a JSON-encoded [ModelRequest] and returns the
// JSON-encoded [ModelResponse]. The framework calls it to serve the model;
// application code calls [Model.Generate].
func (m *Model) RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (action.RunResult, error) {
	return m.action.RunJSON(ctx, input, cb)
}

// result is a generic struct for parallel operation results with index, value, and error.
type result[T any] struct {
	index int
	value T
	err   error
}

// resumeOptionOutput is the return type for resolveResumeOption.
type resumeOptionOutput struct {
	revisedRequest      *GenerateActionRequest
	interruptedResponse *ModelResponse
	toolMessage         *Message
	// failedMessage is the revised last message of a resume whose tool
	// failed, set beside the error.
	failedMessage *Message
}

// resumedToolRequestOutput is the return type for resolveResumedToolRequest.
type resumedToolRequestOutput struct {
	toolRequest  *Part
	toolResponse *Part
	interrupt    *Part
}

// ModelOptions represents the configuration options for a model.
type ModelOptions struct {
	// ConfigSchema is the JSON schema for the model's config. Inferred from the
	// constructor's Config type parameter when nil.
	ConfigSchema map[string]any
	// Label is a user-friendly name for the model. Defaults to its name.
	Label string
	// Stage indicates the maturity stage of the model.
	Stage ModelStage
	// Supports describes what the model can do. A nil value claims nothing.
	Supports *ModelSupports
	// Versions lists the model versions a request may pin through its config.
	Versions []string
	// Metadata is arbitrary key-value data attached to the action descriptor.
	Metadata map[string]any
}

// DefineGenerateAction defines and registers the "generate" utility action,
// which runs a [GenerateActionRequest] request through the generate loop.
// [genkit.Init] defines it.
func defineGenerateAction(g *Genkit) *action.Action[*GenerateActionRequest, *ModelResponse, *ModelResponseChunk] {
	a := action.NewStreaming(action.TypeUtil, "generate", nil,
		func(ctx context.Context, actionOpts *GenerateActionRequest, cb ModelStreamCallback) (resp *ModelResponse, err error) {
			// The action's own span records the request and response, and
			// stands in for the first turn's: opening one would nest a
			// duplicate "generate" span directly inside it.
			return generateWithRequest(ctx, g, actionOpts, nil, nil, cb, false /* spanTurnZero */)
		})
	registerAction(g, a)
	return a
}

// NewModel creates an unregistered [Model]: return it from a plugin's Init for
// the framework to register, or register it with [Genkit.RegisterActions]. Applications
// should define models with [Genkit.DefineModel].
//
// Config is the model's typed configuration; it is usually inferred from fn's
// signature. The framework deserializes the request's raw config into Config
// before calling fn: the exact Config type (or a pointer to it) and
// map[string]any (from the Dev UI and other JSON callers) are accepted, and
// mismatched types are rejected. The request's [ModelRequest.Config] is
// normalized to the converted value, so it always matches the typed
// parameter. The config's JSON schema is inferred from Config unless
// [ModelOptions.ConfigSchema] overrides it.
//
// The config schema is enforced by input validation on every call, so if
// Config's JSON marshaling diverges from its reflected schema (e.g. SDK
// wrapper types like Opt[float64] that marshal to primitives but reflect as
// objects), set [ModelOptions.ConfigSchema] explicitly or requests will be
// rejected at the action boundary.
func NewModel[Config any](
	name string,
	opts *ModelOptions,
	fn ModelFunc[Config],
) *Model {
	if name == "" {
		panic("NewModel: name is required")
	}

	o := ModelOptions{}
	if opts != nil {
		o = *opts
	}
	if o.Label == "" {
		o.Label = name
	}
	o.Supports = cloneModelSupports(o.Supports)
	o.Versions = slices.Clone(o.Versions)

	configSchema, inputSchema := modelConfigSchemas[Config](o.ConfigSchema, o.Versions)
	metadata := modelActionMetadata(action.TypeModel, &o, configSchema, o.Metadata)

	typedFn := func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		// req.Config was normalized to the exact Config type by
		// normalizeConfig below, so this hits the fast path.
		cfg, err := resolveConfig[Config](req.Config)
		if err != nil {
			return nil, err
		}
		return fn(ctx, req, cfg, cb)
	}

	// normalizeConfig runs outermost so that the built-in wrappers and the
	// model function all see the typed, converted config on the request.
	rawFn := chainModelMiddleware(
		normalizeConfig[Config](name, o.Versions),
		simulateSystemPrompt(&o, nil),
		validateSupport(name, &o),
		reportUsage(),
		addAutomaticTelemetry(),
	)(typedFn)

	return newModelHandle(action.NewStreaming(action.TypeModel, name, &action.Options{
		Metadata:    metadata,
		InputSchema: inputSchema,
	}, rawFn))
}

// modelActionMetadata builds the descriptor metadata shared by model and
// background-model actions.
func modelActionMetadata(actionType action.Type, opts *ModelOptions, configSchema map[string]any, callerMetadata ...map[string]any) map[string]any {
	model := map[string]any{
		"label": opts.Label,
		"supports": map[string]any{
			"media":       opts.Supports.Media,
			"multiturn":   opts.Supports.Multiturn,
			"systemRole":  opts.Supports.SystemRole,
			"tools":       opts.Supports.Tools,
			"toolChoice":  opts.Supports.ToolChoice,
			"constrained": opts.Supports.Constrained,
			"output":      opts.Supports.Output,
			"contentType": opts.Supports.ContentType,
			"longRunning": opts.Supports.LongRunning,
		},
		"versions":      opts.Versions,
		"stage":         opts.Stage,
		"customOptions": configSchema,
	}
	return actionMetadata(actionType, map[string]any{"model": model}, callerMetadata...)
}

// LookupModel retrieves a registered [Model] by its "<provider>/<model-id>"
// name (for example, "googlegenai/gemini-flash-latest") or full "/model/<name>"
// action key. It returns the model instance if found, or nil if no model with
// the given identifier is registered (e.g., via [Genkit.DefineModel] or a
// plugin) or if a key with a different action type prefix is passed. It will
// try to resolve the model dynamically by matching the provider prefix; this
// does not necessarily mean the model ID is valid.
func (g *Genkit) LookupModel(name string) *Model {
	act := resolveActionFor[*ModelRequest, *ModelResponse, *ModelResponseChunk](g, action.TypeModel, name)
	if act == nil {
		return nil
	}
	return newModelHandle(act)
}

// isAbnormal reports whether generation ended in a way known to carry no
// conforming output. Every code path that would otherwise parse a response
// against its output schema consults this predicate first: a schema error
// raised on such a response would mask the FinishReason and FinishMessage the
// caller needs to handle the outcome.
//
// FinishReasonUnknown is not in the set on purpose: plugins map unrecognized
// provider reasons to it, so treating it as abnormal would silently drop
// output validation for responses the model may well have completed.
//
// FinishReasonBlocked is in the set, because a refusal must skip parsing like
// any other abnormal finish, but the typed helpers test for it first and
// report [ErrGenerationBlocked] instead of reaching here.
func (fr FinishReason) isAbnormal() bool {
	switch fr {
	case FinishReasonBlocked, FinishReasonAborted, FinishReasonFailed, FinishReasonInterrupted, FinishReasonOther:
		return true
	default:
		return false
	}
}

// checkOutput checks that a final response holds output that parses in the
// requested format, as JS's assertValidSchema does. It reads the message and
// never rewrites it. A response that finished abnormally passes unchecked, so
// the caller reads the finish reason rather than a schema error. A failed
// check returns an [ErrInvalidOutput] error and records it on resp.
func checkOutput(ctx context.Context, model string, h FormatHandler, resp *ModelResponse, req *ModelRequest) error {
	if resp.FinishReason.isAbnormal() {
		logger.Warn(ctx, "model finished abnormally, skipping output parsing",
			"model", model,
			"finishReason", resp.FinishReason,
			"finishMessage", resp.FinishMessage)
		return nil
	}
	if _, perr := h.ParseMessage(resp.Message); perr != nil {
		logger.Debug(ctx, "model output does not match the expected schema", "model", model, "error", perr)
		// The response rides back with its original message and finish
		// reason, not marked aborted: the model finished, post-processing did
		// not, and the raw output is often exactly what the caller needs to
		// see. A background model's response is the one that leaves Request
		// unset.
		if resp.Request == nil {
			resp.Request = req
		}
		err := status.Errorf(status.ErrInvalidOutput, "model failed to generate output matching expected schema: %w", perr)
		resp.Error = responseError(err)
		return err
	}
	return nil
}

// blockedError reports a refusal as [ErrGenerationBlocked], carrying the
// provider's explanation when there is one. Only the typed helpers call it:
// they promise a value that a refusal cannot produce, whereas [Genkit.Generate]
// hands the response back and lets the caller read FinishReason.
func blockedError(resp *ModelResponse) error {
	if resp.FinishMessage == "" {
		return status.Errorf(ErrGenerationBlocked, "generation blocked")
	}
	return status.Errorf(ErrGenerationBlocked, "generation blocked: %s", resp.FinishMessage)
}

// responseError renders cause as the structured error a response carries
// alongside it. [status.Convert] supplies the status, classified or inferred,
// and the message is replaced with the error's own text so it matches the
// FinishMessage beside it: a wrapped error's sentinel carries only the
// innermost wording. A public error keeps the wording it was given, which was
// chosen for a caller to read.
func responseError(cause error) *status.Error {
	e := status.Convert(cause)
	if e == nil {
		return nil
	}
	if !e.Public && e.Message != cause.Error() {
		ne := *e
		ne.Message = cause.Error()
		return &ne
	}
	return e
}

// callerStopped reports whether the loop ended because the caller stopped it
// rather than because something inside it broke: it cancelled the context, its
// deadline expired, or the loop reached a limit it set ([ErrMaxTurnsExceeded],
// [ErrBudgetExceeded]).
// Those report [FinishReasonAborted]; everything else reports
// [FinishReasonFailed].
//
// It tests the context and the sentinels, never the classified status. A
// service that answers 409 or 504 lands on ABORTED or DEADLINE_EXCEEDED
// through the HTTP mapping in [status], and a provider stopping the request is
// not the caller stopping the run: reporting it aborted tells a retry client
// the one thing that is not true of it.
func callerStopped(ctx context.Context, cause error) bool {
	return ctx.Err() != nil ||
		errors.Is(cause, context.Canceled) ||
		errors.Is(cause, context.DeadlineExceeded) ||
		errors.Is(cause, ErrMaxTurnsExceeded) ||
		errors.Is(cause, ErrBudgetExceeded)
}

// failurePartial builds the partial [ModelResponse] that accompanies the
// error when the generate loop stops before it produced a final response.
//
// The partial ends at a turn seam: req carries the conversation as it stood
// when the failing turn began, which is either the caller's own messages or
// a run of completed [model with tool requests, tool with every response]
// rounds, and Message is cleared so nothing half-finished rides along. The
// failing turn's own output is dropped whatever it was, a partially streamed
// model message, a model message whose tools did not all answer, or the tool
// requests [WithMaxTurns] refused to run, because a conversation ending in
// an unanswered tool request is one no provider will accept back. What the
// caller gets is therefore a conversation it can re-send.
//
// base, when non-nil, supplies the accounting the turn already earned (usage,
// raw provider data, and metadata); it is copied, not mutated, since the model
// implementation and hooks may retain the original.
//
// The finish reason is [FinishReasonFailed] with the cause as the finish
// message, or [FinishReasonAborted] when the caller stopped the loop rather
// than anything breaking: a cancelled context, an expired deadline, or a
// limit the caller set such as [WithMaxTurns]. Error carries the same cause
// classified, so a consumer reading the response as data branches on a status
// rather than a string. Downstream consumers treat both finishes as abnormal:
// output parsing is skipped and the typed helpers extract nothing from it.
func failurePartial(ctx context.Context, base *ModelResponse, req *ModelRequest, cause error) *ModelResponse {
	p := ModelResponse{}
	if base != nil {
		p = *base
		p.Metadata = maps.Clone(base.Metadata)
	}
	p.Message = nil
	p.FinishReason = FinishReasonFailed
	if callerStopped(ctx, cause) {
		p.FinishReason = FinishReasonAborted
	}
	p.FinishMessage = cause.Error()
	p.Error = responseError(cause)
	if req != nil {
		p.Request = req
	}
	return &p
}

// GenerateWithRequest performs a model generation request using an explicitly
// provided [GenerateActionRequest]. It is the generation implementation that
// [Genkit.Generate], [Prompt.Execute], and the generate action share. It is
// typically used with prompts defined via [Genkit.DefinePrompt], where
// [Prompt.Render] produces the request. It allows fine-grained control over
// the request sent to the model.
//
// Middleware comes from req.Use (see [Middleware] and [WithUse]). Pass
// [WithStreaming] in opts to receive response chunks as they arrive. Failures
// follow the partial-response contract documented on [Genkit.Generate].
//
// [Prompt.Execute] attaches the conversation for the render; pairing Render
// with this method does not, so a prompt that places the conversation itself
// sees none unless the render context carries one. Pass it with
// [NewHistoryContext], which is how the agent runtime drives a prompt.
//
// Example (using a request rendered from a prompt):
//
//	myPrompt := g.LookupPrompt("myDefinedPrompt")
//	req, err := myPrompt.Render(ctx, map[string]any{"topic": "go programming"})
//	if err != nil {
//		// handle error
//	}
//
//	// Optional: Modify req here if needed (config is provider-specific)
//
//	resp, err := g.GenerateWithRequest(ctx, req)
//	if err != nil {
//		// handle error
//	}
//	fmt.Println(resp.Text())
func (g *Genkit) GenerateWithRequest(ctx context.Context, req *GenerateActionRequest, opts ...ExecutionOption) (*ModelResponse, error) {
	execOpts := &executionOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt.applyExecution(execOpts)
		}
	}
	return generateWithRequest(ctx, g, req, nil, nil, execOpts.Stream, true /* spanTurnZero */)
}

// withoutToolCall returns ctx without the state of a tool call it may run
// inside. A Generate called from a tool or a WrapTool hook is a call of its
// own: its WrapGenerate hooks, its model, and its tools see no restart and
// run in no hook stage, and none of them can attach parts to, stream
// through, or claim the enclosing call. The enclosing call keeps its state on its own context.
func withoutToolCall(ctx context.Context) context.Context {
	ctx = base.ToolCallKey.NewContext(ctx, nil)
	ctx = base.ToolRestartKey.NewContext(ctx, nil)
	ctx = base.ToolHookKey.NewContext(ctx, "")
	ctx = base.ToolResumeKey.NewContext(ctx, nil)
	ctx = base.ToolOriginalInputKey.NewContext(ctx, nil)
	ctx = base.ToolReleasedKey.NewContext(ctx, false)
	ctx = base.ToolPartSinkKey.NewContext(ctx, nil)
	return base.ToolChunkSenderKey.NewContext(ctx, nil)
}

// generateWithRequest runs the tool loop. model is the caller's model
// argument, if any, named by opts.Model (see [resolveModel]). extraResources
// carries the caller's [ResourceArg] values when present; otherwise
// opts.Resources names registered resources. spanTurnZero reports whether the
// first turn opens its own "generate" span; the generate action passes false
// because its own span already serves as that one.
func generateWithRequest(ctx context.Context, g *Genkit, opts *GenerateActionRequest, model ModelArg, extraResources []ResourceArg, cb ModelStreamCallback, spanTurnZero bool) (*ModelResponse, error) {
	// Every path into the loop (genkit.Generate, Prompt.Execute, the generate
	// action the Dev UI runs) puts the *genkit.Genkit backing r on the
	// context, so middleware that resolves other actions through
	// genkit.FromContext works the same on all of them. It replaces an
	// instance already there, so those lookups use the loop's registry.
	ctx = withGenkit(ctx, g)
	ctx = withoutToolCall(ctx)

	// Reject streaming + background before any resolution so an invalid
	// combination fails fast whether or not the model exists.
	if opts.Background && cb != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "GenerateWithRequest: background generation does not support streaming")
	}

	if opts.Model == "" {
		if defaultModel, ok := g.reg.lookupValue(base.DefaultModelKey).(ModelArg); ok && !base.IsNil(defaultModel) && defaultModel.Name() != "" {
			opts.Model = defaultModel.Name()
			model = defaultModel
			if modelRef, ok := defaultModel.(ModelRef); ok && opts.Config == nil {
				if cfg := modelRef.Config(); !base.IsNil(cfg) {
					opts.Config = cfg
				}
			}
			logger.Debug(ctx, "no model specified, using default model", "model", opts.Model)
		}
		if opts.Model == "" {
			return nil, status.Errorf(status.ErrInvalidArgument, "GenerateWithRequest: model is required")
		}
	}

	m, bm, err := resolveModel(g, opts.Model, model, opts.Background)
	if err != nil {
		return nil, err
	}

	useRefs := opts.Use
	if defaultUse, ok := g.reg.lookupValue(base.DefaultUseKey).([]*MiddlewareRef); ok && len(defaultUse) > 0 {
		useRefs = slices.Concat(defaultUse, opts.Use)
	}
	mws, err := resolveRefs(ctx, g, useRefs)
	if err != nil {
		return nil, err
	}
	defer closeMiddlewares(ctx, mws)

	// Tools contributed by middleware bundles are registered on a child
	// registry so this Generate() call sees them while outer callers do not.
	// Duplicate names across multiple middleware are rejected explicitly.
	//
	// Definitions keep declaration order (request tools, then middleware
	// tools) so identical calls send identical bytes, which provider-side
	// prompt caching depends on.
	toolNames := make(map[string]bool)
	toolDefs := make([]*ToolDefinition, 0, len(opts.Tools))
	for _, t := range opts.Tools {
		tool := g.LookupTool(t)
		if tool == nil {
			return nil, status.Errorf(ErrToolNotFound, "GenerateWithRequest: tool %q not found", t)
		}

		canonical := tool.Name()
		if toolNames[canonical] {
			continue
		}

		toolNames[canonical] = true
		toolDefs = append(toolDefs, tool.Definition())
	}
	var middlewareTools []AnyTool
	for _, mw := range mws {
		if mw.hooks == nil {
			continue
		}
		for _, t := range mw.hooks.Tools {
			if base.IsNil(t) {
				continue
			}
			if toolNames[t.Name()] {
				return nil, status.Errorf(status.ErrInvalidArgument, "GenerateWithRequest: tool %q is contributed by middleware but already declared elsewhere", t.Name())
			}
			toolNames[t.Name()] = true
			middlewareTools = append(middlewareTools, t)
		}
	}
	if len(middlewareTools) > 0 {
		g = g.newChild()
		ctx = withGenkit(ctx, g)
		// Capture definitions through the child registry so schema $refs
		// (e.g. from WithOutputSchemaName) resolve without mutating the tool.
		for _, t := range middlewareTools {
			t.registerDynamicTool(g)
			var def *ToolDefinition
			if bound := g.LookupTool(t.Name()); bound != nil {
				def = bound.Definition()
			} else {
				def = t.Definition()
			}
			toolDefs = append(toolDefs, def)
		}
	}

	resourceArgs := extraResources
	if len(resourceArgs) == 0 && len(opts.Resources) > 0 {
		resourceArgs = make([]ResourceArg, len(opts.Resources))
		for i, name := range opts.Resources {
			resourceArgs[i] = ResourceName(name)
		}
	}
	messages, err := processResources(ctx, g, opts.Messages, resourceArgs)
	if err != nil {
		return nil, err
	}

	maxTurns := opts.MaxTurns
	if maxTurns < 0 {
		return nil, status.Errorf(status.ErrInvalidArgument, "GenerateWithRequest: max turns must be greater than 0, got %d", maxTurns)
	}
	if maxTurns == 0 {
		maxTurns = 50 // Default max turns.
	}

	if opts.MaxToolConcurrency < 0 {
		return nil, status.Errorf(status.ErrInvalidArgument, "GenerateWithRequest: max tool concurrency must be >= 0, got %d", opts.MaxToolConcurrency)
	}

	var outputCfg ModelOutputConfig
	var formatHandler FormatHandler

	if opts.Output != nil {
		formatter, err := resolveFormat(g, opts.Output.JSONSchema, opts.Output.Format)
		if err != nil {
			return nil, err
		}

		formatHandler, err = formatter.Handler(opts.Output.JSONSchema)
		if err != nil {
			return nil, err
		}
		outputCfg = formatHandler.Config()

		// Native constrained output is enabled only when the user has
		// requested it, the model supports it, and there's a JSON schema.
		var modelDesc action.Desc
		if bm != nil {
			modelDesc = bm.Desc()
		} else if m != nil {
			modelDesc = m.Desc()
		}
		outputCfg.Constrained = opts.Output.JSONSchema != nil &&
			opts.Output.Constrained && outputCfg.Constrained && descSupportsConstrained(modelDesc, len(toolDefs) > 0)

		// Add schema instructions to prompt when not using native constraints.
		// Under a native constraint only the json format goes without its
		// default instructions: a plugin may constrain json alone, and an
		// array or enum request that reaches it with neither a constraint
		// nor instructions has nothing to follow. Explicit instructions are
		// always sent. This matches JS, where only json sets
		// defaultInstructions to false. This is a no-op for unstructured
		// output requests.
		if !outputCfg.Constrained || outputCfg.Format != OutputFormatJSON || opts.Output.Instructions != nil {
			instructions := ""
			if opts.Output.Instructions != nil {
				instructions = *opts.Output.Instructions
			} else {
				instructions = formatHandler.Instructions()
			}
			if instructions != "" {
				messages = injectInstructions(messages, instructions)
			}
		}
		if !outputCfg.Constrained {
			// This is optional to make the output config internally consistent.
			outputCfg.Schema = nil
		}
	}

	req := &ModelRequest{
		Messages:   messages,
		Config:     opts.Config,
		ToolChoice: opts.ToolChoice,
		Tools:      toolDefs,
		Output:     &outputCfg,
	}

	var initialModel ModelArg
	var initialRun modelFunc
	if bm != nil {
		initialModel = bm
		initialRun = bareToolNames()(backgroundModelToModelFn(bm.Start))
	} else {
		initialModel = m
		initialRun = fillRequest()(bareToolNames()(m.Generate))
	}
	terminal := func(ctx context.Context, params *ModelParams) (*ModelResponse, error) {
		if params == nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "middleware: model params is nil")
		}
		target := params.Model
		if base.IsNil(target) || target == initialModel {
			return initialRun(ctx, params.Request, params.Callback)
		}
		tm, tbm, err := resolveModel(g, target.Name(), target, opts.Background)
		if err != nil {
			return nil, err
		}
		if (tbm != nil && tbm == bm) || (tm != nil && tm == m) {
			return initialRun(ctx, params.Request, params.Callback)
		}
		callReq := params.Request
		if callReq != nil && callReq.Output != nil && callReq.Output.Constrained && formatHandler != nil && opts.Output != nil {
			var targetDesc action.Desc
			if tbm != nil {
				targetDesc = tbm.Desc()
			} else if tm != nil {
				targetDesc = tm.Desc()
			}
			if !descSupportsConstrained(targetDesc, len(callReq.Tools) > 0) {
				cp := *callReq
				out := *callReq.Output
				out.Constrained = false
				out.Schema = nil
				cp.Output = &out
				var instructions string
				if opts.Output.Instructions != nil {
					instructions = *opts.Output.Instructions
				} else {
					instructions = formatHandler.Instructions()
				}
				if instructions != "" {
					cp.Messages = injectInstructions(cp.Messages, instructions)
				}
				callReq = &cp
			}
		}
		var run modelFunc
		if tbm != nil {
			run = bareToolNames()(backgroundModelToModelFn(tbm.Start))
		} else {
			run = fillRequest()(bareToolNames()(tm.Generate))
		}
		return run(ctx, callReq, params.Callback)
	}

	// The run's total counts every model action call made under it: model
	// actions report their usage to the context's sink (see
	// [reportUsage]), so a call a hook makes to another model (a fallback, a
	// judge) counts as well as a retry, and so does a nested generate, whose
	// own sink forwards here. A response a cache serves never reaches a model
	// action and does not count. Calls can be concurrent, hence the lock.
	var (
		usageMu    sync.Mutex
		totalUsage *GenerationUsage
	)
	outerSink := base.UsageSinkFromContext(ctx)
	ctx = base.WithUsageSink(ctx, func(v any) {
		if u, ok := v.(*GenerationUsage); ok {
			usageMu.Lock()
			totalUsage = SumUsage(totalUsage, u)
			usageMu.Unlock()
		}
		if outerSink != nil {
			outerSink(v)
		}
	})

	// Build the full hook chains once: wrapping the model function with
	// WrapModel hooks from middleware, and wrapping the generate iteration
	// with WrapGenerate hooks. These chains are reused across every tool-loop
	// iteration rather than rebuilt each turn.
	fn := buildModelChain(mws, terminal)

	// middlewareCb is the callback given to WrapGenerate hooks. It attaches the
	// format handler, which middleware- and model-emitted chunks share so that
	// its per-index accumulation spans both, while preserving any Index/Role the
	// middleware set explicitly (the model path in wrappedCb assigns those from
	// role-based state).
	var middlewareCb ModelStreamCallback
	if cb != nil {
		middlewareCb = func(ctx context.Context, chunk *ModelResponseChunk) error {
			if chunk.Role == "" {
				chunk.Role = RoleModel
			}
			chunk.formatHandler = formatHandler
			return cb(ctx, chunk)
		}
	}

	runTool := buildToolRunner(mws, opts.FailOnToolError)

	var generate func(context.Context, *ModelRequest, int, int) (*ModelResponse, error)

	// The loop records the conversation behind each turn so a failure hands
	// back the rounds that completed: runTurn records each failing turn's
	// partial response, and lastReq tracks the conversation entering the
	// current turn as a fallback for errors raised outside a turn (e.g. by a
	// WrapGenerate hook). The loop is sequential, so neither needs
	// synchronization.
	var lastPartial *ModelResponse
	lastReq := req

	turnBody := func(ctx context.Context, params *GenerateParams) (*ModelResponse, error) {
		req := params.Request
		currentTurn := params.Iteration
		messageIndex := params.MessageIndex
		var wrappedCb ModelStreamCallback
		currentRole := RoleModel
		currentIndex := messageIndex

		if cb != nil {
			wrappedCb = func(ctx context.Context, chunk *ModelResponseChunk) error {
				if chunk.Role != currentRole && chunk.Role != "" {
					currentIndex++
					currentRole = chunk.Role
				}
				chunk.Index = currentIndex
				if chunk.Role == "" {
					chunk.Role = RoleModel
				}
				chunk.formatHandler = formatHandler
				return cb(ctx, chunk)
			}
		}

		// Resume on the first turn is handled here so that restarted tool
		// execution is both wrapped by WrapGenerate and recorded under this
		// turn's span (generate > tool > generate > model > tool).
		if currentTurn == 0 && resumeRequested(opts) {
			// The resume revises the conversation this turn received, so
			// what the WrapGenerate hooks changed carries into the resumed
			// turn, as it does from one turn to the next.
			turnOpts := *opts
			turnOpts.Messages = req.Messages
			resumeOutput, err := handleResumeOption(ctx, g, &turnOpts, runTool, wrappedCb)
			if err != nil {
				if resumeOutput == nil || resumeOutput.failedMessage == nil {
					return nil, err
				}
				// The partial keeps the resumed message rather than
				// ending at a turn seam: the caller's conversation
				// already ends on it, and it records the siblings that
				// finished, so a retry replays them instead of running
				// them again.
				failedReq := *req
				failedReq.Messages = req.Messages[:len(req.Messages)-1]
				partial := failurePartial(ctx, nil, &failedReq, err)
				partial.Message = resumeOutput.failedMessage
				return partial, err
			}

			// A restarted call may interrupt again: a later hook holds it,
			// or the tool asks its own question once a hook lets it
			// through. That is a pause like any other, answered the same
			// way, so it returns no error.
			if ir := resumeOutput.interruptedResponse; ir != nil {
				// ir.Message is the conversation's revised last message, so
				// the request carries the messages before it and History()
				// reproduces the full conversation. Copied from the turn's
				// request so a field added to ModelRequest carries through.
				irReq := *req
				irReq.Messages = req.Messages[:len(req.Messages)-1]
				ir.Request = &irReq
				return ir, nil
			}

			opts = resumeOutput.revisedRequest

			resumeReq := *req
			resumeReq.Messages = opts.Messages

			if resumeOutput.toolMessage != nil && wrappedCb != nil {
				if err := wrappedCb(ctx, &ModelResponseChunk{
					Content: resumeOutput.toolMessage.Content,
					Role:    RoleTool,
				}); err != nil {
					err = fmt.Errorf("streaming callback failed for resumed tool message: %w", err)
					return failurePartial(ctx, nil, &resumeReq, err), err
				}
			}

			return generate(ctx, &resumeReq, currentTurn+1, currentIndex)
		}

		// Tool requests the model streamed this turn, so the ones it only
		// put in its final message can be streamed for it below. Only the
		// model's own chunks are recorded, hence a callback separate from
		// wrappedCb, which also carries the chunks the loop sends.
		var streamedToolRequests map[string]bool
		modelCb := wrappedCb
		if wrappedCb != nil {
			streamedToolRequests = map[string]bool{}
			modelCb = func(ctx context.Context, chunk *ModelResponseChunk) error {
				for _, part := range chunk.Content {
					if part != nil && part.IsToolRequest() && part.ToolRequest != nil {
						streamedToolRequests[toolRequestKey(part.ToolRequest.Name, part.ToolRequest.Ref)] = true
					}
				}
				return wrappedCb(ctx, chunk)
			}
		}

		logger.Debug(ctx, "calling model", "model", opts.Model, "turn", currentTurn, "messages", len(req.Messages))
		resp, err := fn(ctx, &ModelParams{Model: initialModel, Request: req, Callback: modelCb})
		if err != nil {
			// The model's own output is dropped, complete or not: only the
			// conversation entering this turn survives. Chunks already
			// streamed reached the callback, so nothing observable is lost.
			return failurePartial(ctx, resp, req, err), err
		}

		// ToolRequests allocates a scan of the message, so only build the
		// log arguments when a handler accepts debug records.
		if logger.FromContext(ctx).Enabled(ctx, slog.LevelDebug) {
			modelArgs := []any{"model", opts.Model, "turn", currentTurn, "finishReason", resp.FinishReason, "toolRequests", len(resp.ToolRequests())}
			if resp.Usage != nil {
				modelArgs = append(modelArgs, "inputTokens", resp.Usage.InputTokens, "outputTokens", resp.Usage.OutputTokens)
			}
			logger.Debug(ctx, "model responded", modelArgs...)
		}

		// Ensure all tool requests have unique refs for matching during resume.
		ensureToolRequestRefs(resp.Message)

		// Background start actions return an operation rather than a finished
		// message: skip the tool loop and output schema validation, and ensure
		// an operation is always present when no error is returned.
		if opts.Background {
			if resp.Operation == nil {
				return nil, status.Errorf(status.ErrFailedPrecondition, "background model %q did not return an operation", opts.Model)
			}
			return resp, nil
		}

		resp.formatHandler = formatHandler

		// A stream should show a tool request before its response. Not every
		// model streams its tool requests (some only return them in the final
		// message), so the ones this turn's chunks did not carry are sent
		// here, whether the tools then run, interrupt, or go back to the
		// caller.
		if wrappedCb != nil {
			if unstreamed := unstreamedToolRequests(resp.Message, streamedToolRequests); len(unstreamed) > 0 {
				if err := wrappedCb(ctx, &ModelResponseChunk{
					Content: unstreamed,
					Role:    RoleModel,
				}); err != nil {
					err = fmt.Errorf("streaming callback failed for tool requests: %w", err)
					return failurePartial(ctx, resp, req, err), err
				}
			}
		}

		hasToolRequests := len(resp.ToolRequests()) > 0
		if !hasToolRequests || opts.ReturnToolRequests {
			// As in JS, only a final message is checked, and only against a
			// schema. Parsing reads the message and never rewrites it.
			if !hasToolRequests && formatHandler != nil && opts.Output.JSONSchema != nil {
				if err := checkOutput(ctx, opts.Model, formatHandler, resp, req); err != nil {
					return resp, err
				}
			}
			return resp, nil
		}

		if currentTurn+1 > maxTurns {
			err := status.Errorf(ErrMaxTurnsExceeded, "exceeded maximum tool call iterations (%d)", maxTurns)
			return failurePartial(ctx, resp, req, err), err
		}

		newReq, revisedMsg, err := handleToolRequests(ctx, g, req, resp, wrappedCb, currentIndex, runTool, opts.FailOnToolError, opts.MaxToolConcurrency)
		if err != nil {
			// The whole round goes, the model message that opened it
			// included: a failed tool leaves its request unanswered, and
			// [failurePartial] hands back a conversation that can be
			// re-sent.
			return failurePartial(ctx, resp, req, err), err
		}
		if revisedMsg != nil {
			logger.Debug(ctx, "generation paused by tool interrupts", "model", opts.Model, "turn", currentTurn)
			resp.FinishReason = "interrupted"
			resp.FinishMessage = "One or more tool calls resulted in interrupts."
			resp.Message = revisedMsg
			return resp, nil
		}
		if newReq == nil {
			return resp, nil
		}

		// The next turn runs inside this one's context, so context values a
		// WrapGenerate hook sets on turn 0 reach every later turn. A loop
		// that ran turns from a shared outer context would drop them after
		// the first turn.
		return generate(ctx, newReq, currentTurn+1, currentIndex+1)
	}

	// runTurn records the turn's partial result before it enters the
	// WrapGenerate chain, so a hook that drops the response on the way up
	// does not lose it.
	runTurn := func(ctx context.Context, params *GenerateParams) (*ModelResponse, error) {
		resp, err := turnBody(ctx, params)
		if err != nil && resp != nil {
			lastPartial = resp
		}
		return resp, err
	}

	// runGenerate opens the turn's span around runTurn. The span records the
	// messages this turn sends rather than the ones the call started with, and
	// is built after the WrapGenerate hooks so it includes theirs.
	runGenerate := func(ctx context.Context, params *GenerateParams) (*ModelResponse, error) {
		if params.Iteration == 0 && !spanTurnZero {
			return runTurn(ctx, params)
		}
		name := opts.StepName
		if name == "" {
			name = "generate"
		}
		// No subtype, as in TypeScript: the type says it all, and a subtype
		// would annotate the trace path as well.
		spanMetadata := &tracing.SpanMetadata{
			Name: name,
			Type: "util",
		}
		spanInput := turnOptions(opts)
		spanInput.Messages = params.Request.Messages

		return tracing.RunInNewSpan(ctx, spanMetadata, spanInput,
			func(ctx context.Context, _ *GenerateActionRequest) (*ModelResponse, error) {
				return runTurn(ctx, params)
			})
	}

	// Compose WrapGenerate hooks once; this chain is invoked for every
	// tool-loop iteration.
	hookedGenerate := buildGenerateChain(mws, runGenerate)

	generate = func(ctx context.Context, req *ModelRequest, currentTurn int, messageIndex int) (*ModelResponse, error) {
		// A fresh turn invalidates the previous turn's recorded partial: a
		// hook may have recovered that failure, and pairing its stale partial
		// with a later error would regress the conversation.
		lastReq = req
		lastPartial = nil
		return hookedGenerate(ctx, &GenerateParams{
			// The hooks get their own copy of the options: a hook writing to
			// it must reach neither the loop nor the turns after it.
			Options:      turnOptions(opts),
			Request:      req,
			Iteration:    currentTurn,
			MessageIndex: messageIndex,
			Callback:     middlewareCb,
		})
	}

	resolvedArgs := []any{
		"model", opts.Model,
		"messages", len(req.Messages),
		"tools", len(toolDefs),
		"maxTurns", maxTurns,
		"format", outputCfg.Format,
		"constrained", outputCfg.Constrained,
		"streaming", cb != nil,
		"background", opts.Background,
	}
	if len(mws) > 0 {
		resolvedArgs = append(resolvedArgs, "middleware", middlewareNames(mws))
	}
	logger.Debug(ctx, "generate request resolved", resolvedArgs...)

	resp, err := generate(ctx, req, 0, 0)
	if err != nil && resp == nil {
		// Every error after this point comes with a partial response. A
		// failing turn built its own; when it was lost on the way up (a
		// WrapGenerate hook that returns (nil, err)) the recorded one is
		// restored, and an error raised outside a turn gets one synthesized
		// from the conversation entering the current turn.
		if lastPartial != nil {
			resp = lastPartial
		} else {
			resp = failurePartial(ctx, nil, lastReq, err)
		}
	}
	if resp != nil {
		usageMu.Lock()
		resp.TotalUsage = totalUsage
		usageMu.Unlock()
	}
	return resp, err
}

// SumUsage returns the field-by-field sum of usages, adding
// [GenerationUsage.Custom] key by key. Nil entries are skipped; the result is
// nil when every entry is. It never mutates its arguments, so it is safe on
// usage a model or hook still holds.
func SumUsage(usages ...*GenerationUsage) *GenerationUsage {
	var sum *GenerationUsage
	for _, u := range usages {
		if u == nil {
			continue
		}
		if sum == nil {
			sum = &GenerationUsage{}
		}
		sum.InputTokens += u.InputTokens
		sum.OutputTokens += u.OutputTokens
		sum.TotalTokens += u.TotalTokens
		sum.InputCharacters += u.InputCharacters
		sum.OutputCharacters += u.OutputCharacters
		sum.InputImages += u.InputImages
		sum.OutputImages += u.OutputImages
		sum.InputVideos += u.InputVideos
		sum.OutputVideos += u.OutputVideos
		sum.InputAudioFiles += u.InputAudioFiles
		sum.OutputAudioFiles += u.OutputAudioFiles
		sum.ThoughtsTokens += u.ThoughtsTokens
		sum.CachedContentTokens += u.CachedContentTokens
		sum.CacheWriteTokens += u.CacheWriteTokens
		for k, v := range u.Custom {
			if sum.Custom == nil {
				sum.Custom = make(map[string]float64, len(u.Custom))
			}
			sum.Custom[k] += v
		}
	}
	return sum
}

// turnOptions returns a per-turn copy of opts for the WrapGenerate hooks and
// the turn's span. Messages and Resume are the fields the loop reads back, so
// the copy detaches both; everything else is shared.
func turnOptions(opts *GenerateActionRequest) *GenerateActionRequest {
	turn := *opts
	if turn.Resume != nil {
		resume := *turn.Resume
		turn.Resume = &resume
	}
	return &turn
}

// middlewareNames returns the names of the resolved middleware in chain
// order, for the request-resolved log line.
func middlewareNames(mws []namedHooks) []string {
	names := make([]string, len(mws))
	for i, mw := range mws {
		names[i] = mw.name
	}
	return names
}

// hookLogArgs builds the attributes for the "middleware hook finished" log
// record: the middleware and hook names, hook-specific extras, the duration,
// whether the hook short-circuited the chain (returned without invoking
// next), and any error it returned. Hooks have no spans of their own, so
// these records are the only per-hook visibility.
func hookLogArgs(name, hook string, start time.Time, nextCalled bool, err error, extra ...any) []any {
	args := make([]any, 0, len(extra)+10)
	args = append(args, "middleware", name, "hook", hook)
	args = append(args, extra...)
	args = append(args, "duration", time.Since(start).Round(time.Millisecond))
	if !nextCalled {
		args = append(args, "shortCircuited", true)
	}
	if err != nil {
		args = append(args, "error", err)
	}
	return args
}

// buildGenerateChain composes the WrapGenerate hooks from mws (outer-to-inner)
// around run. Middleware with a nil WrapGenerate hook is skipped. When debug
// logging is enabled, each hook invocation is bracketed by log records that
// attribute the layer, its duration, and whether it short-circuited the chain.
func buildGenerateChain(mws []namedHooks, run func(ctx context.Context, params *GenerateParams) (*ModelResponse, error)) func(ctx context.Context, params *GenerateParams) (*ModelResponse, error) {
	chain := run
	for i := len(mws) - 1; i >= 0; i-- {
		mw := mws[i]
		if mw.hooks == nil || mw.hooks.WrapGenerate == nil {
			continue
		}
		hook := mw.hooks.WrapGenerate
		name := mw.name
		next := chain
		chain = func(ctx context.Context, params *GenerateParams) (*ModelResponse, error) {
			if !logger.FromContext(ctx).Enabled(ctx, slog.LevelDebug) {
				return hook(ctx, params, next)
			}
			logger.Debug(ctx, "middleware hook started", "middleware", name, "hook", "generate", "iteration", params.Iteration)
			start := time.Now()
			var nextCalled atomic.Bool
			resp, err := hook(ctx, params, func(ctx context.Context, p *GenerateParams) (*ModelResponse, error) {
				nextCalled.Store(true)
				return next(ctx, p)
			})
			logger.Debug(ctx, "middleware hook finished",
				hookLogArgs(name, "generate", start, nextCalled.Load(), err, "iteration", params.Iteration)...)
			return resp, err
		}
	}
	return chain
}

// buildModelChain composes the WrapModel hooks from mws (outer-to-inner)
// around fn. Middleware with a nil WrapModel hook is skipped. Hook
// invocations are logged as in [buildGenerateChain].
func buildModelChain(mws []namedHooks, fn ModelNext) ModelNext {
	chain := fn
	for i := len(mws) - 1; i >= 0; i-- {
		mw := mws[i]
		if mw.hooks == nil || mw.hooks.WrapModel == nil {
			continue
		}
		hook := mw.hooks.WrapModel
		name := mw.name
		next := chain
		chain = func(ctx context.Context, params *ModelParams) (*ModelResponse, error) {
			if params == nil {
				return nil, status.Errorf(status.ErrInvalidArgument, "middleware: model params is nil")
			}
			// Each hook invocation gets its own ModelParams copy so a hook that
			// mutates params.Request (e.g. compression) does not overwrite the
			// params an outer retry or fallback hook holds across attempts.
			callParams := *params
			incomingModel := callParams.Model
			nextFn := func(ctx context.Context, p *ModelParams) (*ModelResponse, error) {
				if p != nil && base.IsNil(p.Model) && !base.IsNil(incomingModel) {
					cp := *p
					cp.Model = incomingModel
					p = &cp
				}
				return next(ctx, p)
			}
			if !logger.FromContext(ctx).Enabled(ctx, slog.LevelDebug) {
				return hook(ctx, &callParams, nextFn)
			}
			logger.Debug(ctx, "middleware hook started", "middleware", name, "hook", "model")
			start := time.Now()
			var nextCalled atomic.Bool
			resp, err := hook(ctx, &callParams,
				func(ctx context.Context, p *ModelParams) (*ModelResponse, error) {
					nextCalled.Store(true)
					return nextFn(ctx, p)
				})
			logger.Debug(ctx, "middleware hook finished",
				hookLogArgs(name, "model", start, nextCalled.Load(), err)...)
			return resp, err
		}
	}
	return chain
}

// toolRun records whether the innermost runner executed the tool, which lets
// the engine attribute a hook that short-circuits the call to the tool in
// traces.
type toolRun struct {
	ran bool
}

// toolRunKey carries the call's [toolRun]. It rides the context rather than
// ToolParams so that a WrapTool hook which rebuilds the params struct (to
// rewrite the request, say) cannot silently lose it: every hook that derives
// its context from the one it was handed keeps it.
var toolRunKey = base.NewContextKey[*toolRun]()

// toolStage is one WrapTool hook of a tool call's chain, in chain order; the
// tool itself is the stage after the last one. id identifies the stage on an
// interrupt it raises ([ToolInterrupt.RaisedBy]): the middleware's name, made
// unique within the chain with a "#n" suffix when the name repeats, as inline
// middleware's does.
type toolStage struct {
	id, name string
	hook     func(ctx context.Context, params *ToolParams, next ToolNext) (*ToolResult, error)
}

// toolStages lists the WrapTool hooks of mws in chain order, with their ids.
func toolStages(mws []namedHooks) []toolStage {
	var stages []toolStage
	seen := map[string]int{}
	for _, mw := range mws {
		if mw.hooks == nil || mw.hooks.WrapTool == nil {
			continue
		}
		seen[mw.name]++
		id := mw.name
		if n := seen[mw.name]; n > 1 {
			id = fmt.Sprintf("%s#%d", mw.name, n)
		}
		stages = append(stages, toolStage{id: id, name: mw.name, hook: mw.hooks.WrapTool})
	}
	return stages
}

// toolStageContext derives the context stage i of a call to the tool named
// toolName runs with, i == len(stages) being the tool itself. It names the
// stage, so that tool.Interrupt attributes an interrupt to it, marks the tool
// stage with a fresh [base.ToolCall] for the tool function to claim, and,
// when the call is a restart, delivers the restart to the stage it answers:
// that stage receives the resume payload and the original input; a stage
// before it, which ran and let the call through, is marked released; a stage
// after it, which never ran, sees a fresh call, as every stage does when the
// middleware that raised the interrupt is no longer in the chain. The keys
// are set on every stage, restart or not, so nothing a hook's context carries
// leaks into the next stage and nothing an enclosing tool call's context
// carries leaks into this one.
func toolStageContext(ctx context.Context, toolName string, stages []toolStage, i int) context.Context {
	id := ""
	var call *base.ToolCall
	if i < len(stages) {
		id = stages[i].id
	} else {
		call = &base.ToolCall{Name: toolName}
	}
	ctx = base.ToolHookKey.NewContext(ctx, id)
	ctx = base.ToolCallKey.NewContext(ctx, call)
	var resume, original any
	released := false
	if restart := base.ToolRestartKey.FromContext(ctx); restart != nil {
		answered := len(stages)
		if restart.RaisedBy != "" {
			answered = slices.IndexFunc(stages, func(s toolStage) bool { return s.id == restart.RaisedBy })
		}
		switch {
		case restart.RaisedBy == "" && restart.Released == nil:
			// The interrupt does not say which stage raised it, so every
			// stage reads the answer, as all did before stages were told
			// apart, and none counts as having let the call through.
			resume, original = restart.Resume, restart.OriginalInput
		case i == answered:
			resume, original = restart.Resume, restart.OriginalInput
		case i < len(stages):
			// A hook is released only if the interrupted call records that
			// it let the call through, and only for the input it saw then.
			// A hook the chain gained since, or one facing a replaced
			// input, sees a fresh call and decides again.
			released = restart.OriginalInput == nil && slices.Contains(restart.Released, stages[i].id)
		}
	}
	ctx = base.ToolResumeKey.NewContext(ctx, resume)
	ctx = base.ToolOriginalInputKey.NewContext(ctx, original)
	return base.ToolReleasedKey.NewContext(ctx, released)
}

// buildToolRunner composes the WrapTool hooks from mws (outer-to-inner) into
// a single function that executes a tool. The returned function is safe to
// invoke from concurrent goroutines; each invocation threads its own params
// through the shared hook chain. Each stage runs with the context
// toolStageContext derives for it. When no WrapTool hooks are configured, the
// tool is invoked directly without allocating a ToolParams wrapper.
func buildToolRunner(mws []namedHooks, failOnToolError bool) toolRunnerFunc {
	stages := toolStages(mws)
	if len(stages) == 0 {
		return func(ctx context.Context, tool AnyTool, req *ToolRequest) (*ToolResult, error) {
			ctx = base.ToolFailScopeKey.NewContext(ctx, &base.ToolFailScope{})
			resp, err := runToolRecovered(toolStageContext(ctx, tool.Name(), nil, 0), tool, req.Input)
			return answerToolError(ctx, tool.Name(), resp, err, failOnToolError)
		}
	}
	chain := func(ctx context.Context, params *ToolParams) (*ToolResult, error) {
		run := toolRunKey.FromContext(ctx)
		if run != nil {
			run.ran = true
		}
		return runToolRecovered(toolStageContext(ctx, params.Tool.Name(), stages, len(stages)), params.Tool, params.Request.Input)
	}
	for i := len(stages) - 1; i >= 0; i-- {
		stage := stages[i]
		next := chain
		chain = func(ctx context.Context, params *ToolParams) (*ToolResult, error) {
			ctx = toolStageContext(ctx, params.Tool.Name(), stages, i)
			debug := logger.FromContext(ctx).Enabled(ctx, slog.LevelDebug)
			var start time.Time
			if debug {
				logger.Debug(ctx, "middleware hook started", "middleware", stage.name, "hook", "tool", "tool", params.Tool.Name())
				start = time.Now()
			}
			var nextCalled atomic.Bool
			resp, err := stage.hook(ctx, params, func(ctx context.Context, p *ToolParams) (*ToolResult, error) {
				nextCalled.Store(true)
				return next(ctx, p)
			})
			// An interrupt raised further in passed through this hook, which
			// let the call through: recorded on the interrupt, so that the
			// restart answering it releases this hook and no other.
			var tie *base.ToolInterruptError
			if nextCalled.Load() && errors.As(err, &tie) && tie.RaisedBy != stage.id {
				tie.Released = append([]string{stage.id}, tie.Released...)
			}
			if debug {
				logger.Debug(ctx, "middleware hook finished",
					hookLogArgs(stage.name, "tool", start, nextCalled.Load(), err, "tool", params.Tool.Name())...)
			}
			return resp, err
		}
	}
	return func(ctx context.Context, tool AnyTool, req *ToolRequest) (*ToolResult, error) {
		ctx = base.ToolFailScopeKey.NewContext(ctx, &base.ToolFailScope{})
		var run toolRun
		resp, err := chain(toolRunKey.NewContext(ctx, &run), &ToolParams{Request: req, Tool: tool})
		if !run.ran {
			resp, err = recordToolShortCircuit(ctx, tool.Name(), req.Input, resp, err)
		}
		return answerToolError(ctx, tool.Name(), resp, err, failOnToolError)
	}
}

// recordToolShortCircuit emits the tool-shaped span that core/action.go would
// have created, attributing a WrapTool outcome (interrupt, cached response,
// injected error) to the tool in traces even though the tool never ran. The
// span wraps the already-known outcome and returns it unchanged, so it records
// what the tool call resolved to rather than how long the hooks took to
// resolve it.
func recordToolShortCircuit(ctx context.Context, name string, input any, resp *ToolResult, err error) (*ToolResult, error) {
	// Mirrors the span core builds for a tool action, subtype included, so the
	// two are indistinguishable in a trace.
	spanMeta := &tracing.SpanMetadata{
		Name:            name,
		Type:            "action",
		Subtype:         string(action.TypeToolV2),
		Metadata:        map[string]string{},
		TelemetryLabels: tracing.TelemetryLabelsFromContext(ctx),
	}
	if flowName := FlowNameFromContext(ctx); flowName != "" {
		spanMeta.Metadata["flow:name"] = flowName
	}
	return tracing.RunInNewSpan(ctx, spanMeta, input,
		func(context.Context, any) (*ToolResult, error) { return resp, err })
}

// Generate runs a model generation request configured with [GenerateOption]
// arguments. See [Genkit.GenerateText], [Genkit.GenerateData], [Genkit.GenerateStream], and
// [Genkit.GenerateDataStream] for convenience wrappers.
//
// # Options
//
// Model and Configuration:
//   - [WithModel]: Specify the model (accepts a [Model], [BackgroundModel], or [ModelRef])
//   - [WithModelName]: Specify model by name (e.g. "googlegenai/gemini-flash-latest")
//   - [WithBackground]: Resolve the model as a [BackgroundModel] and start a background operation
//   - [WithConfig]: Set provider-specific generation parameters
//
// Prompting (nothing is templated here; use [Genkit.DefinePrompt] for templates and
// input-driven prompts, and [WithMessagesTemplate] for multi-turn templates):
//   - [WithPrompt], [WithPromptFn], [WithPromptParts], [WithPromptPartsFn]
//   - [WithSystem], [WithSystemFn], [WithSystemParts], [WithSystemPartsFn]
//   - [WithMessages], [WithMessagesFn]
//
// Tools, Resources, and Resume:
//   - [WithTools]: Enable tools or toolsets the model can call
//   - [WithToolChoice]: Control whether tool calls are auto, required, or disabled
//   - [WithMaxTurns]: Set maximum tool-call iterations (defaults to 50)
//   - [WithReturnToolRequests]: Return tool requests instead of executing them
//   - [WithFailOnToolError]: Fail the generation on tool errors instead of returning them to the model
//   - [WithResources]: Attach resources or resource sets for [NewResourcePart]
//   - [WithResume]: Resume generation after an interrupt with restart/response parts
//
// Output:
//   - [WithOutputType], [WithOutputSchema], [WithOutputSchemaName]
//   - [WithOutputFormat], [WithOutputEnums]
//   - [WithOutputInstructions], [WithCustomConstrainedOutput]
//
// Streaming and Middleware:
//   - [WithStreaming]: Stream chunks via a [ModelStreamCallback]
//   - [WithUse]: Apply [Middleware] hooks
//   - [WithStepName]: Override the trace span name (defaults to "generate")
//
// Example:
//
//	resp, err := g.Generate(ctx,
//		genkit.WithModelName("googlegenai/gemini-flash-latest"),
//		genkit.WithPrompt("Write a short poem about clouds."),
//	)
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Println(resp.Text())
//
// # Failures
//
// Errors before a request starts (unknown model or tool, invalid options)
// return a nil response. Once the loop starts, failures return a classified
// error alongside a non-nil partial [ModelResponse]:
//
//   - A loop that stopped early leaves Message nil and sets FinishReason to
//     [FinishReasonFailed] (model or tool error) or [FinishReasonAborted]
//     (cancelled context, deadline, [ErrMaxTurnsExceeded], [ErrBudgetExceeded]),
//     with FinishMessage and Error carrying the cause. [ModelResponse.History]
//     ends at the last completed turn seam (never an unanswered tool request),
//     so callers can re-send it.
//   - A response the model finished that failed output schema validation keeps
//     its Message and model FinishReason.
//   - A resumed call whose restarted tool interrupts again returns no error
//     with [FinishReasonInterrupted]. If a restarted tool fails, the partial
//     response keeps the resumed message with completed siblings recorded so a
//     retry replays them instead of re-running them.
//   - Tool errors (including unknown tool names, input validation failures,
//     WrapTool hook errors, and recovered tool panics) return to the model as a
//     [Part.IsToolError] response by default so the model can recover. Return
//     [genkit.dev/genkit/v2/tool.Fail] or pass
//     [WithFailOnToolError] to stop the loop with [ErrToolFailed] instead.
//     Panics in tools or WrapTool hooks are caught and reported without leaking
//     the panic value ("tool panicked") while logging the stack trace.
func (g *Genkit) Generate(ctx context.Context, opts ...GenerateOption) (*ModelResponse, error) {
	genOpts := &generateOptions{}
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		opt.applyGenerate(genOpts)
	}

	if genOpts.Background && genOpts.Stream != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Generate: background generation does not support streaming")
	}

	if genOpts.OutputSchema != nil {
		resolved, err := resolveSchema(g.reg, genOpts.OutputSchema)
		if err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "Generate: invalid output schema: %w", err)
		}
		genOpts.OutputSchema = base.CloneMap(resolved)
		if genOpts.OutputFormat == "" {
			genOpts.OutputFormat = OutputFormatJSON
		}
	}

	var modelName string
	if genOpts.Model != nil {
		modelName = genOpts.Model.Name()
	}

	toolNames, dynamicTools, err := resolveUniqueTools(ctx, g, genOpts.Tools)
	if err != nil {
		return nil, err
	}

	if len(dynamicTools) > 0 {
		g = g.newChild()
		for _, t := range dynamicTools {
			t.registerDynamicTool(g)
		}
	}

	var resourceNames []string
	for _, res := range genOpts.Resources {
		if !base.IsNil(res) {
			resourceNames = append(resourceNames, res.Name())
		}
	}

	// Generate has no prompt input, so content functions get a nil raw input,
	// which each turns into the zero value of its own type, and no text is
	// compiled: there would be nothing to render it against.
	messages := []*Message{}
	if genOpts.SystemText != nil {
		messages = append(messages, NewSystemTextMessage(*genOpts.SystemText))
	} else if genOpts.SystemFn != nil {
		parts, err := genOpts.SystemFn(ctx, nil)
		if err != nil {
			return nil, err
		}
		if len(parts) > 0 {
			messages = append(messages, &Message{Role: RoleSystem, Content: parts})
		}
	}
	if genOpts.MessagesFn != nil {
		msgs, err := genOpts.MessagesFn(ctx, nil)
		if err != nil {
			return nil, err
		}

		messages = append(messages, msgs...)
	}
	if genOpts.PromptText != nil {
		messages = append(messages, NewUserTextMessage(*genOpts.PromptText))
	} else if genOpts.PromptFn != nil {
		parts, err := genOpts.PromptFn(ctx, nil)
		if err != nil {
			return nil, err
		}
		if len(parts) > 0 {
			messages = append(messages, &Message{Role: RoleUser, Content: parts})
		}
	}

	if modelRef, ok := genOpts.Model.(ModelRef); ok && genOpts.Config == nil {
		if cfg := modelRef.Config(); !base.IsNil(cfg) {
			genOpts.Config = cfg
		}
	}

	actionOpts := &GenerateActionRequest{
		Model:              modelName,
		Background:         genOpts.Background,
		Messages:           messages,
		Tools:              toolNames,
		Resources:          resourceNames,
		MaxTurns:           intVal(genOpts.MaxTurns),
		MaxToolConcurrency: intVal(genOpts.MaxToolConcurrency),
		Config:             genOpts.Config,
		ToolChoice:         genOpts.ToolChoice,
		ReturnToolRequests: genOpts.ReturnToolRequests != nil && *genOpts.ReturnToolRequests,
		FailOnToolError:    genOpts.FailOnToolError != nil && *genOpts.FailOnToolError,
		StepName:           genOpts.StepName,
		Output: &GenerateActionOutputConfig{
			JSONSchema:   genOpts.OutputSchema,
			Format:       genOpts.OutputFormat,
			Instructions: genOpts.OutputInstructions,
			Constrained:  !genOpts.CustomConstrained,
		},
	}

	if len(genOpts.pausedParts) > 0 {
		req := genOpts.pausedParts[0].ToolRequest
		refStr := req.Name
		if req.Ref != "" {
			refStr += "#" + req.Ref
		}
		return nil, status.Errorf(status.ErrInvalidArgument, "Generate: WithResume got tool request %q, which is still interrupted; resolve it with InterruptedCall.Restart or InterruptedCall.Respond, or with Part.ToToolRestart or Part.ToToolResponse", refStr)
	}
	if genOpts.resume || len(genOpts.RespondParts) > 0 || len(genOpts.RestartParts) > 0 {
		actionOpts.Resume = &GenerateActionResume{
			Respond: genOpts.RespondParts,
			Restart: genOpts.RestartParts,
		}
	}

	refs, err := configsToRefs(genOpts.Use)
	if err != nil {
		return nil, err
	}
	if len(refs) > 0 {
		actionOpts.Use = refs
	}

	return generateWithRequest(ctx, g, actionOpts, genOpts.Model, genOpts.Resources, genOpts.Stream, true /* spanTurnZero */)
}

// GenerateText performs a model generation request similar to [Genkit.Generate], but
// directly returns the generated text content as a string. It's a convenience
// wrapper for cases where only the textual output is needed. On error, the
// text of the partial response (see [Genkit.Generate]), usually empty, is returned
// with the error.
//
// GenerateText accepts the same options as [Genkit.Generate]. See [Genkit.Generate] for the full
// list of available options.
//
// Example:
//
//	joke, err := g.GenerateText(ctx,
//		genkit.WithPrompt("Tell me a funny programming joke."),
//	)
//	if err != nil {
//		log.Fatalf("GenerateText failed: %v", err)
//	}
//	fmt.Println(joke)
func (g *Genkit) GenerateText(ctx context.Context, opts ...GenerateOption) (string, error) {
	res, err := g.Generate(ctx, opts...)
	return res.Text(), err
}

// GenerateData runs a generate request and returns its output parsed into Out.
// Out is the type of the output itself, so pass a struct type, not a pointer
// to one: GenerateData[BookInfo] returns a BookInfo.
//
// GenerateData accepts the same options as [Genkit.Generate]. See [Genkit.Generate] for the full
// list of available options.
//
// A refusal is an error: when the response finished blocked, the output is the
// zero value of Out and the error is [ErrGenerationBlocked], carrying the
// provider's explanation. The response is still returned alongside it. A
// generation failure likewise returns its error alongside the partial response
// [Genkit.Generate] documents, with the zero value.
//
// Every other finish that yields nothing to extract is not an error. If the
// response carries no text (tool requests or interrupts instead), or ended
// aborted, interrupted, or other, the output is the zero value of Out and the
// error is nil.
// Check resp.FinishReason, resp.Interrupts(), and resp.ToolRequests().
//
// The output format is JSON with a schema inferred from Out; an explicit
// [WithOutputSchema] or [WithOutputSchemaName] overrides the schema while
// extraction into Out keeps working. Overriding the format itself with a
// non-JSON [WithOutputFormat] or [WithOutputEnums] breaks that extraction:
// the response text will not parse into Out.
//
// Example:
//
//	type BookInfo struct {
//		Title  string `json:"title"`
//		Author string `json:"author"`
//		Year   int    `json:"year"`
//	}
//
//	book, _, err := g.GenerateData[BookInfo](ctx,
//		genkit.WithPrompt("Tell me about 'The Hitchhiker's Guide to the Galaxy'."),
//	)
//	if err != nil {
//		log.Fatalf("GenerateData failed: %v", err)
//	}
//
//	log.Printf("Book: %+v\n", book) // Output: Book: {Title:The Hitchhiker's Guide to the Galaxy Author:Douglas Adams Year:1979}
func (g *Genkit) GenerateData[Out any](ctx context.Context, opts ...GenerateOption) (Out, *ModelResponse, error) {
	var value Out
	// Prepend the inferred output type so an explicit WithOutputSchema or
	// WithOutputSchemaName passed by the caller wins the schema slot (last set
	// wins). The typed Out still drives value extraction below, so structured
	// output keeps working whether or not the caller overrode the schema.
	opts = append([]GenerateOption{WithOutputType(value)}, opts...)

	resp, err := g.Generate(ctx, opts...)
	if err != nil {
		return value, resp, err
	}

	// A refusal cannot produce the value this helper promises, so it is
	// reported rather than handed back as a zero value that reads as success.
	// [Genkit.Generate] still returns the response unwrapped.
	if resp.FinishReason == FinishReasonBlocked {
		return value, resp, blockedError(resp)
	}

	// The remaining abnormal finishes, and a response with no text at all
	// (what a turn holding tool requests, interrupts, or media looks like), have
	// nothing to extract but are not failures. The response goes back unparsed
	// rather than as a schema error naming the wrong cause.
	if resp.FinishReason.isAbnormal() || !hasExtractableContent(resp) {
		return value, resp, nil
	}

	out, err := resp.OutputAs[Out]()
	return out, resp, err
}

// hasExtractableContent reports whether resp carries content the configured
// output format can extract: text for text/structured formats, or media for
// OutputFormatMedia.
func hasExtractableContent(resp *ModelResponse) bool {
	if resp.Text() != "" {
		return true
	}
	return resp.formatHandler != nil && resp.formatHandler.Config().Format == OutputFormatMedia && resp.Media() != ""
}

// GenerateStreamValue is either a streamed chunk or the final response of a generate request.
type GenerateStreamValue[Out, Stream any] struct {
	Done     bool
	Chunk    Stream         // valid if Done is false
	Output   Out            // valid if Done is true
	Response *ModelResponse // valid if Done is true
}

// ModelStreamValue is a stream value for a model response.
// Out is never set because the output is already available in the Response field.
type ModelStreamValue = GenerateStreamValue[struct{}, *ModelResponseChunk]

// GenerateStream generates a model response and streams the output.
// It returns an iterator that yields streaming results.
//
// If the yield function is passed a non-nil error, generation has failed with that
// error; the yield function will not be called again. The value beside it is
// still Done and still carries the partial Response, the same pair [Genkit.Generate]
// returns, so a consumer that streamed a tool loop reads the conversation it
// can send again.
//
// If the yield function's [ModelStreamValue] argument has Done == true, the value's
// Response field contains the final response; the yield function will not be called
// again.
//
// Otherwise the Chunk field of the passed [ModelStreamValue] holds a streamed chunk.
//
// GenerateStream accepts the same options as [Genkit.Generate]. See [Genkit.Generate] for the full
// list of available options.
//
// Example:
//
//	for result, err := range g.GenerateStream(ctx,
//		genkit.WithPrompt("Tell me a story about a brave knight."),
//	) {
//		if err != nil {
//			log.Fatalf("Stream error: %v", err)
//		}
//		if result.Done {
//			fmt.Println("\nFinal response:", result.Response.Text())
//		} else {
//			fmt.Print(result.Chunk.Text())
//		}
//	}
func (g *Genkit) GenerateStream(ctx context.Context, opts ...GenerateOption) iter.Seq2[ModelStreamValue, error] {
	return func(yield func(ModelStreamValue, error) bool) {
		done := false
		cb := func(ctx context.Context, chunk *ModelResponseChunk) error {
			if done {
				return errStop
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if !yield(ModelStreamValue{Chunk: chunk}, nil) {
				done = true
				return errStop
			}
			return nil
		}

		// Chain rather than set the callback so a caller-supplied
		// WithStreaming still receives every chunk.
		allOpts := append(slices.Clone(opts), withChainedStreaming(cb))

		resp, err := g.Generate(ctx, allOpts...)
		if done || errors.Is(err, errStop) {
			return
		}
		// A failure yields its partial beside the error, the same pair
		// [Genkit.Generate] returns, so a consumer that streamed a tool loop can
		// still read the conversation it should send again.
		yield(ModelStreamValue{Done: true, Response: resp}, err)
	}
}

// GenerateDataStream generates a model response with streaming and returns strongly-typed output.
// It returns an iterator that yields streaming results.
//
// If the yield function is passed a non-nil error, generation has failed with that
// error; the yield function will not be called again. The value beside it is
// still Done and still carries the partial Response (Output stays zero, since
// a failed call produced no value), the same pair [Genkit.GenerateData] returns.
//
// If the yield function's [GenerateStreamValue] argument has Done == true, the value's
// Output and Response fields contain the final typed output and response; the yield function
// will not be called again.
//
// Otherwise the Chunk field of the passed [GenerateStreamValue] holds a streamed chunk.
//
// GenerateDataStream accepts the same options as [Genkit.Generate]. See [Genkit.Generate] for the full
// list of available options.
//
// Like [Genkit.GenerateData], the output format is JSON with a schema inferred from
// Out; overriding the format with a non-JSON [WithOutputFormat] or
// [WithOutputEnums] breaks typed extraction. Also like [Genkit.GenerateData], a
// blocked response fails with [ErrGenerationBlocked], while a response with no
// text output or one that ended aborted, interrupted, or other yields
// zero-value Output and no error; check Response.FinishReason, Interrupts(),
// and ToolRequests() to handle those.
//
// Chunks are provisional. They are parsed as they arrive, before the finish
// reason exists, so a generation that streams partial output and then ends
// abnormally will have yielded chunks that the final value does not stand
// behind. The Done value is the authoritative one.
//
// Example:
//
//	type Story struct {
//		Title   string `json:"title"`
//		Content string `json:"content"`
//	}
//
//	for result, err := range g.GenerateDataStream[Story](ctx,
//		genkit.WithPrompt("Write a short story about a brave knight."),
//	) {
//		if err != nil {
//			log.Fatalf("Stream error: %v", err)
//		}
//		if result.Done {
//			fmt.Printf("Story: %+v\n", result.Output)
//		} else {
//			fmt.Print(result.Chunk.Title)
//		}
//	}
func (g *Genkit) GenerateDataStream[Out any](ctx context.Context, opts ...GenerateOption) iter.Seq2[GenerateStreamValue[Out, Out], error] {
	return func(yield func(GenerateStreamValue[Out, Out], error) bool) {
		done := false
		cb := func(ctx context.Context, chunk *ModelResponseChunk) error {
			if done {
				return errStop
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			streamValue, ok, err := chunk.parseOutput[Out]()
			if err != nil {
				yield(GenerateStreamValue[Out, Out]{}, err)
				done = true
				return err
			}
			// Skip chunks with no parseable output yet, such as incomplete JSON.
			if !ok {
				return nil
			}
			if !yield(GenerateStreamValue[Out, Out]{Chunk: streamValue}, nil) {
				done = true
				return errStop
			}
			return nil
		}

		// Prepend WithOutputType so the user can override the output format,
		// and chain the iterator callback so a caller-supplied WithStreaming
		// still receives every chunk.
		var value Out
		allOpts := append([]GenerateOption{WithOutputType(value)}, opts...)
		allOpts = append(allOpts, withChainedStreaming(cb))

		resp, err := g.Generate(ctx, allOpts...)
		if done || errors.Is(err, errStop) {
			return
		}
		if err != nil {
			// The partial rides along, as on [Genkit.Generate]; Output stays zero,
			// since a failed call produced no value to extract.
			yield(GenerateStreamValue[Out, Out]{Done: true, Response: resp}, err)
			return
		}

		// A refusal cannot produce the value this helper promises, so it is
		// reported rather than handed back as a zero value that reads as success.
		// [Genkit.Generate] still returns the response unwrapped.
		if resp.FinishReason == FinishReasonBlocked {
			yield(GenerateStreamValue[Out, Out]{Done: true, Response: resp}, blockedError(resp))
			return
		}

		// The remaining abnormal finishes, and a response with no text at all
		// (what a turn holding tool requests, interrupts, or media looks like), have
		// nothing to extract but are not failures. The response goes back unparsed
		// rather than as a schema error naming the wrong cause.
		if resp.FinishReason.isAbnormal() || !hasExtractableContent(resp) {
			yield(GenerateStreamValue[Out, Out]{Done: true, Response: resp}, nil)
			return
		}

		output, err := resp.OutputAs[Out]()
		if err != nil {
			yield(GenerateStreamValue[Out, Out]{Done: true, Response: resp}, err)
			return
		}

		yield(GenerateStreamValue[Out, Out]{Done: true, Output: output, Response: resp}, nil)
	}
}

// Generate applies the [action.Action] to provided request.
func (m *Model) Generate(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
	if m == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Model.Generate: generate called on a nil model; check that all models are defined")
	}

	return m.action.Run(ctx, req, cb)
}

// resolveModel returns the model or background model that serves name for the
// requested mode. Exactly one of regular or background is resolved: the same
// model name may be registered as both, and background chooses between them.
// A direct *Model or *BackgroundModel value must match background, or it is
// rejected with [status.ErrInvalidArgument].
func resolveModel(g *Genkit, name string, arg ModelArg, background bool) (*Model, *BackgroundModel, error) {
	switch v := arg.(type) {
	case *Model:
		if v != nil {
			if background {
				return nil, nil, status.Errorf(status.ErrInvalidArgument, "GenerateWithRequest: model %q is not a background model; drop WithBackground to call it", v.Name())
			}
			return v, nil, nil
		}
	case *BackgroundModel:
		if v != nil {
			if !background {
				return nil, nil, status.Errorf(status.ErrInvalidArgument, "GenerateWithRequest: model %q is a background model; pass WithBackground to call it", v.Name())
			}
			return nil, v, nil
		}
	}
	if background {
		bm := g.LookupBackgroundModel(name)
		if bm == nil {
			return nil, nil, status.Errorf(ErrModelNotFound, "GenerateWithRequest: background model %q not found; if it is a regular model, drop WithBackground", name)
		}
		return nil, bm, nil
	}
	m := g.LookupModel(name)
	if m == nil {
		return nil, nil, status.Errorf(ErrModelNotFound, "GenerateWithRequest: model %q not found; if it is a background model, pass WithBackground", name)
	}
	return m, nil, nil
}

// descSupportsConstrained returns whether the model described by desc supports
// constrained output.
func descSupportsConstrained(desc action.Desc, hasTools bool) bool {
	metadata := desc.Metadata
	if metadata == nil {
		return false
	}

	modelMeta, ok := metadata["model"].(map[string]any)
	if !ok {
		return false
	}

	supportsMeta, ok := modelMeta["supports"].(map[string]any)
	if !ok {
		return false
	}

	var constrained ConstrainedSupport
	switch v := supportsMeta["constrained"].(type) {
	case ConstrainedSupport:
		constrained = v
	case string:
		constrained = ConstrainedSupport(v)
	default:
		return false
	}

	if constrained == "" ||
		constrained == ConstrainedSupportNone ||
		(constrained == ConstrainedSupportNoTools && hasTools) {
		return false
	}

	return true
}

// ensureToolRequestRefs assigns unique refs to tool request parts that don't have one.
// This ensures that when there are multiple calls to the same tool, each can be
// individually matched when resuming with Restart or Respond directives.
func ensureToolRequestRefs(msg *Message) {
	if msg == nil {
		return
	}
	for _, part := range msg.Content {
		// The kind is a string a plugin sets, so the pointer it promises is
		// guarded too rather than dereferenced on trust.
		if part.IsToolRequest() && part.ToolRequest != nil && part.ToolRequest.Ref == "" {
			part.ToolRequest.Ref = base.NewUUID()
		}
	}
}

// toolRequestKey identifies a tool request within a turn: its ref, or its name
// without one.
func toolRequestKey(name, ref string) string {
	if ref != "" {
		return "ref:" + ref
	}
	return "name:" + name
}

// unstreamedToolRequests returns the tool request parts of msg, in message
// order, that streamed (keyed by [toolRequestKey]) does not cover.
func unstreamedToolRequests(msg *Message, streamed map[string]bool) []*Part {
	if msg == nil {
		return nil
	}
	var parts []*Part
	for _, part := range msg.Content {
		if part == nil || !part.IsToolRequest() || part.ToolRequest == nil {
			continue
		}
		tr := part.ToolRequest
		// A model may stream the request without the ref its final message
		// has, so a streamed name covers it too.
		if streamed[toolRequestKey(tr.Name, tr.Ref)] || streamed[toolRequestKey(tr.Name, "")] {
			continue
		}
		parts = append(parts, part)
	}
	return parts
}

// toolFailureError classifies a tool's error for the loop. A tool that failed
// on its own terms is [ErrToolFailed], which the loop reports as a failed
// generation. A tool that stopped because the call's context ended is not a
// tool failure at all: the cancellation is returned with its own status, so
// the partial response carries [FinishReasonAborted] rather than blaming the
// tool for a stop the caller asked for.
func toolFailureError(ctx context.Context, name string, cause error) error {
	if ctx.Err() != nil {
		return status.Errorf(status.ErrCancelled, "tool %q stopped: %w", name, cause)
	}
	return status.Errorf(ErrToolFailed, "tool %q failed: %w", name, cause)
}

// errToolPanicked is the error of a tool call that panicked. Its message is
// fixed: the error can reach the model as the call's answer, and the panic
// value can hold anything the tool had in hand, secrets included, so the value
// and its stack go only to the error log.
var errToolPanicked = errors.New("tool panicked")

// recoverToolPanic, deferred in a function that runs a call to the named
// tool, turns a panic into errToolPanicked on *err and logs the panic value
// and its stack.
func recoverToolPanic(ctx context.Context, name string, err *error) {
	if v := recover(); v != nil {
		logger.Error(ctx, "tool call panicked", "tool", name, "panic", v, "stack", string(debug.Stack()))
		*err = errToolPanicked
	}
}

// runToolRecovered runs tool on input, and fails with errToolPanicked when
// the tool panics, so the loop handles the panic as a tool error: WrapTool
// hooks see it, and it answers the call with the fixed message by default.
func runToolRecovered(ctx context.Context, tool AnyTool, input any) (resp *ToolResult, err error) {
	defer recoverToolPanic(ctx, tool.Name(), &err)
	return tool.RunRaw(ctx, input)
}

// toolStreamer lets the tools of one round, which run concurrently, stream
// model response chunks through cb with
// [genkit.dev/genkit/v2/tool.SendChunk]. cb, the wrapped stream
// callback, mutates shared role and index state and writes the single stream
// sink, neither of which is safe for concurrent use, so every tool-originated
// send is serialized under one mutex. Errors from cb are returned to the
// caller of SendChunk so the tool can decide whether to abort or continue.
// The zero value with a nil cb installs no senders.
type toolStreamer struct {
	cb     ModelStreamCallback
	mu     sync.Mutex
	closed bool
}

// close stops further chunk delivery so a detached sibling cannot invoke cb
// after the tool round has returned.
func (s *toolStreamer) close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
}

// send streams chunk through cb.
func (s *toolStreamer) send(ctx context.Context, chunk *ModelResponseChunk) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		if ctx != nil {
			return ctx.Err()
		}
		return nil
	}
	return s.cb(ctx, chunk)
}

// context returns ctx with the chunk sender installed, or ctx itself when
// there is no stream to send to.
func (s *toolStreamer) context(ctx context.Context) context.Context {
	if s == nil || s.cb == nil {
		return ctx
	}
	return base.ToolChunkSenderKey.NewContext(ctx, func(sendCtx context.Context, chunk any) error {
		if c, ok := chunk.(*ModelResponseChunk); ok {
			return s.send(sendCtx, c)
		}
		return nil
	})
}

// toolRunnerFunc runs a tool through the WrapTool hook chain and returns the
// raw [ToolResult], or the response that answers the call with an
// error the loop returns to the model. Returned by [buildToolRunner].
type toolRunnerFunc = func(ctx context.Context, tool AnyTool, req *ToolRequest) (*ToolResult, error)

// answerToolError returns err's answer to the call from [toolErrorAnswer] in
// place of err when there is one, and resp and err unchanged otherwise.
func answerToolError(ctx context.Context, name string, resp *ToolResult, err error, failOnToolError bool) (*ToolResult, error) {
	if err == nil {
		return resp, nil
	}
	if answer := toolErrorAnswer(ctx, name, err, failOnToolError); answer != nil {
		return answer, nil
	}
	return resp, err
}

// toolErrorAnswer returns the response that answers a call to the named tool
// with err, in the shape [Part.IsToolError] recognizes, or nil when err must
// fail the loop instead. By default, tool and WrapTool errors answer the call
// so the model can recover. Interrupts, caller cancellation (ctx.Err() != nil),
// early stream termination (errStop), errors made with [base.ToolFailError],
// and any error when failOnToolError is true stop the loop instead.
//
// Only a [toolCallError] no hook wrapped loses the tool-name prefix the
// response already carries; context a hook added by wrapping stays.
func toolErrorAnswer(ctx context.Context, name string, err error, failOnToolError bool) *ToolResult {
	var tie *base.ToolInterruptError
	scope := base.ToolFailScopeKey.FromContext(ctx)
	if failOnToolError || ctx.Err() != nil || errors.Is(err, errStop) || errors.As(err, &tie) || isToolFailError(err, scope) {
		return nil
	}
	msg := err.Error()
	if call, ok := err.(*toolCallError); ok {
		// A type assertion rather than errors.As, so a hook's wrapping keeps
		// the whole message.
		msg = call.err.Error()
	}
	logger.Debug(ctx, "tool failed, returning the error to the model", "tool", name, "error", err)
	return &ToolResult{
		Output:   map[string]any{"error": msg},
		Metadata: map[string]any{"isError": true},
	}
}

// isToolFailError reports whether err carries a [base.ToolFailError] raised for
// scope (or without a scope, outside any nested [Generate] boundary). Walking
// stops at a [status.Error] classified by [ErrToolFailed] so a hard failure
// returned from a nested [Generate] does not leak into an enclosing tool call.
func isToolFailError(err error, scope *base.ToolFailScope) bool {
	if err == nil {
		return false
	}
	if fail, ok := err.(*base.ToolFailError); ok {
		if fail.Scope == nil || fail.Scope == scope {
			return true
		}
		return isToolFailError(fail.Err, scope)
	}
	if s, ok := err.(*status.Error); ok && s.Is(ErrToolFailed) {
		return false
	}
	if u, ok := err.(interface{ Unwrap() error }); ok {
		return isToolFailError(u.Unwrap(), scope)
	}
	if u, ok := err.(interface{ Unwrap() []error }); ok {
		for _, sub := range u.Unwrap() {
			if isToolFailError(sub, scope) {
				return true
			}
		}
	}
	return false
}

// interruptedPart returns the copy of tool request p that records the
// interrupt raised for it, carrying the interrupt's data (nil for a bare
// interrupt) as typed state; the wire marker is written when the part is
// marshaled. The data is stored as the JSON object it serializes to, the
// shape it has after a wire hop, so a reader such as [Part.InterruptAs] sees one
// shape wherever the part came from. tool.Interrupt already normalized it;
// the conversion here covers an error built with a struct directly. The
// stage that raised the interrupt is recorded with it, for the restart to
// answer (see restartedToolResponse).
func interruptedPart(p *Part, tie *base.ToolInterruptError) (*Part, error) {
	data, err := base.ObjectPayload(tie.Data, "interrupt data")
	if err != nil {
		return nil, err
	}
	newPart := p.typedClone()
	newPart.Interrupt = &ToolInterrupt{Data: bareIfNil(data), RaisedBy: tie.RaisedBy, ReleasedBy: tie.Released}
	return newPart, nil
}

// resolvedPart returns the copy of tool request p that records its interrupt,
// if any, as resolved, for the message history.
func resolvedPart(p *Part) *Part {
	newPart := p.typedClone()
	if newPart.Interrupt != nil {
		newPart.Interrupt.Resolved = true
	}
	return newPart
}

// stripPendingKeys deletes the keys stampPendingToolOutcome writes from m in
// place and returns m, or nil when nothing is left.
func stripPendingKeys(m map[string]any) map[string]any {
	for _, key := range [...]string{"pendingOutput", "pendingMetadata", "pendingContent"} {
		delete(m, key)
	}
	if len(m) == 0 {
		return nil
	}
	return m
}

// stampPendingToolOutcome records a resolved tool call's response on its
// request part so a later resume replays it (see handleResumedToolRequest).
// The response's metadata and content ride under their own keys;
// pendingOutput itself stays output-only for cross-SDK parity.
func stampPendingToolOutcome(part *Part, resp *ToolResult) {
	if part.Metadata == nil {
		part.Metadata = make(map[string]any)
	}
	part.Metadata["pendingOutput"] = resp.Output
	if len(resp.Metadata) > 0 {
		part.Metadata["pendingMetadata"] = resp.Metadata
	}
	if len(resp.Content) > 0 {
		part.Metadata["pendingContent"] = resp.Content
	}
}

// handleToolRequests processes any tool requests in the response. On success
// it returns either a new request to continue the conversation, or, when a
// tool interrupted, a nil request and the revised model message carrying the
// interrupt metadata. On a hard tool error it cancels sibling tool contexts,
// stops launching queued tools, and returns no message: the caller drops the
// whole round, so the results that did arrive have nowhere to go. Soft tool
// errors are returned to the model as tool responses and do not cancel siblings.
func handleToolRequests(ctx context.Context, g *Genkit, req *ModelRequest, resp *ModelResponse, cb ModelStreamCallback, messageIndex int, runTool toolRunnerFunc, failOnToolError bool, maxConcurrency int) (*ModelRequest, *Message, error) {
	toolRequests := resp.ToolRequests()
	if len(toolRequests) == 0 {
		return nil, nil, nil
	}

	if logger.FromContext(ctx).Enabled(ctx, slog.LevelDebug) {
		toolNames := make([]string, 0, len(toolRequests))
		for _, p := range toolRequests {
			toolNames = append(toolNames, p.ToolRequest.Name)
		}
		logger.Debug(ctx, "executing tool requests", "tools", toolNames)
	}

	roundCtx, cancelRound := context.WithCancel(ctx)
	defer cancelRound()

	resultChan := make(chan result[*ToolResult], len(toolRequests))
	toolMsg := &Message{Role: RoleTool}
	// Answers replace elements of revisedMsg and never write to the parts
	// themselves, so a copy with its own Content slice keeps resp.Message
	// intact.
	revisedMsg := resp.Message.Clone()

	stream := &toolStreamer{cb: cb}
	defer stream.close()

	var sem chan struct{}
	if maxConcurrency > 0 {
		sem = make(chan struct{}, maxConcurrency)
	}

	launched := 0
	for i, part := range revisedMsg.Content {
		if !part.IsToolRequest() {
			continue
		}
		if sem != nil {
			if roundCtx.Err() != nil {
				break
			}
			select {
			case sem <- struct{}{}:
				if roundCtx.Err() != nil {
					<-sem
					break
				}
			case <-roundCtx.Done():
				break
			}
			if roundCtx.Err() != nil {
				break
			}
		} else if roundCtx.Err() != nil {
			break
		}

		launched++
		go func(idx int, p *Part) {
			if sem != nil {
				defer func() { <-sem }()
			}
			toolReq := p.ToolRequest
			res := result[*ToolResult]{index: idx}
			defer func() {
				// Queue the result before cancelling siblings so a failing
				// tool's error reaches resultChan ahead of any sibling
				// cancellation triggered by cancelRound.
				resultChan <- res
				var tie *base.ToolInterruptError
				if res.err != nil && !errors.As(res.err, &tie) {
					cancelRound()
				}
			}()
			// A panic outside the tool itself, in a WrapTool hook say, fails
			// the call rather than the process.
			var panicErr error
			defer func() {
				if panicErr != nil {
					res.value, res.err = nil, toolFailureError(ctx, toolReq.Name, panicErr)
				}
			}()
			defer recoverToolPanic(ctx, toolReq.Name, &panicErr)
			respond := func(resp *ToolResult) {
				// p is shared with the model message, and the stamp writes
				// only its metadata, so a shallow copy with its own map is
				// enough.
				newPart := p.typedClone()
				stampPendingToolOutcome(newPart, resp)
				revisedMsg.Content[idx] = newPart

				res.value = resp
			}

			tool := g.LookupTool(p.ToolRequest.Name)
			if tool == nil {
				err := status.Errorf(ErrToolNotFound, "tool %q not found", toolReq.Name)
				if roundCtx.Err() != nil {
					res.err = toolFailureError(roundCtx, toolReq.Name, err)
					return
				}
				if resp := toolErrorAnswer(roundCtx, toolReq.Name, err, failOnToolError); resp != nil {
					_, _ = recordToolShortCircuit(roundCtx, toolReq.Name, toolReq.Input, nil, err)
					respond(resp)
					return
				}
				res.err = err
				return
			}

			toolCtx := stream.context(roundCtx)

			// The part sink spans the whole call, WrapTool hooks included,
			// so a hook can attach parts before or after running the tool.
			// A fresh call answers no restart, including one an enclosing
			// tool call was answering when it called Generate.
			sink := &base.PartSink{}
			defer sink.Close() // On an error or interrupt, too.
			toolCtx = base.ToolPartSinkKey.NewContext(toolCtx, sink)
			toolCtx = base.ToolRestartKey.NewContext(toolCtx, nil)

			toolRes, err := runTool(toolCtx, tool, toolReq)
			if err != nil {
				var tie *base.ToolInterruptError
				if errors.As(err, &tie) {
					logger.Debug(roundCtx, "tool triggered an interrupt", "tool", toolReq.Name)
					interrupt, ierr := interruptedPart(p, tie)
					if ierr != nil {
						res.err = toolFailureError(ctx, toolReq.Name, ierr)
						return
					}
					revisedMsg.Content[idx] = interrupt
					res.err = tie
					return
				}
				res.err = toolFailureError(ctx, toolReq.Name, err)
				return
			}
			toolRes = foldAttachedParts(toolRes, sink)

			respond(toolRes)
		}(i, part)
	}

	// Tools run concurrently, so resultChan delivers responses in completion
	// order. Collect them keyed by the request's position in the model message
	// so they can be re-emitted in request order below.
	toolRespByIndex := make(map[int]*Part, len(toolRequests))
	receivedIndexes := make([]int, 0, launched)
	hasInterrupts := false
	var toolErr error
	for len(receivedIndexes) < launched && toolErr == nil {
		res := <-resultChan
		receivedIndexes = append(receivedIndexes, res.index)
		if res.err != nil {
			var tie *base.ToolInterruptError
			if errors.As(res.err, &tie) {
				hasInterrupts = true
				continue
			}
			toolErr = res.err
			cancelRound()
			continue
		}

		toolReq := revisedMsg.Content[res.index].ToolRequest
		newToolResp := NewToolResponsePart(&ToolResponse{
			Name:    toolReq.Name,
			Ref:     toolReq.Ref,
			Output:  res.value.Output,
			Content: res.value.Content,
		})
		newToolResp.Metadata = res.value.Metadata
		toolRespByIndex[res.index] = newToolResp
	}

	if toolErr == nil && launched < len(toolRequests) && ctx.Err() != nil {
		toolErr = toolFailureError(ctx, toolRequests[launched].ToolRequest.Name, ctx.Err())
	}

	if toolErr != nil {
		// Nothing rides back with the error. The caller drops the whole
		// round, the model message that opened it included, because a
		// conversation ending on a tool request nothing answered is one no
		// provider accepts. Siblings have been cancelled via cancelRound; any
		// still-unwinding sibling's send cannot block because resultChan
		// buffers one slot per request, and stream.close drops late chunks.
		return nil, nil, toolErr
	}

	if hasInterrupts {
		return nil, revisedMsg, nil
	}

	// Emit tool responses in the order their requests appear in the model
	// message, not the order the goroutines happened to finish, so the recorded
	// tool message is deterministic across runs.
	toolResps := make([]*Part, 0, len(toolRespByIndex))
	for i := range revisedMsg.Content {
		if part, ok := toolRespByIndex[i]; ok {
			toolResps = append(toolResps, part)
		}
	}

	toolMsg.Content = toolResps

	if cb != nil {
		err := cb(ctx, &ModelResponseChunk{
			Content: toolMsg.Content,
			Role:    RoleTool,
			Index:   messageIndex + 1,
		})
		if err != nil {
			return nil, nil, fmt.Errorf("streaming callback failed: %w", err)
		}
	}

	// The next turn gets its own request value: appending to the current one
	// would retroactively grow the request a WrapModel or WrapGenerate hook is
	// still holding.
	newReq := *req
	newReq.Messages = append(slices.Clone(req.Messages), resp.Message, toolMsg)

	return &newReq, nil, nil
}

// Text returns the concatenated text parts of the response's message, or ""
// if the response or message is nil or contains no text parts.
func (mr *ModelResponse) Text() string {
	if mr == nil || mr.Message == nil {
		return ""
	}
	return mr.Message.Text()
}

// History returns messages from the request combined with the response message
// to represent the conversation history. The request is the one the model
// recorded on the response, so a [Hooks.WrapModel] middleware that changes
// the messages decides what History returns. The result is always freshly
// allocated, so callers may retain or append to it without disturbing
// Request.Messages.
func (mr *ModelResponse) History() []*Message {
	if mr == nil {
		return nil
	}
	var reqMsgs []*Message
	if mr.Request != nil {
		reqMsgs = mr.Request.Messages
	}
	if mr.Message == nil {
		return slices.Clone(reqMsgs)
	}
	history := make([]*Message, len(reqMsgs)+1)
	copy(history, reqMsgs)
	history[len(reqMsgs)] = mr.Message
	return history
}

// Reasoning concatenates all reasoning parts present in the message.
func (mr *ModelResponse) Reasoning() string {
	if mr == nil {
		return ""
	}
	return mr.Message.Reasoning()
}

// OutputAs parses the structured output from the response into a value of type
// Out and returns it. If a format handler is set, it uses the handler's
// ParseMessage method. Otherwise, a string Out returns the response text as it
// is, and any other type falls back to parsing the response text as JSON.
//
//	joke, err := resp.OutputAs[Joke]()
func (mr *ModelResponse) OutputAs[Out any]() (Out, error) {
	var out Out
	if mr == nil || mr.Message == nil || len(mr.Message.Content) == 0 {
		return out, errors.New("no content in response")
	}

	if mr.formatHandler == nil {
		if _, ok := any(out).(string); ok {
			return any(mr.Text()).(Out), nil
		}
		if err := json.Unmarshal([]byte(base.ExtractJSONFromMarkdown(mr.Message.Text())), &out); err != nil {
			return base.Zero[Out](), err
		}
		return out, nil
	}

	output, err := mr.formatHandler.ParseMessage(mr.Message)
	if err != nil {
		return out, err
	}
	if typed, ok := output.(Out); ok {
		return typed, nil
	}

	b, err := json.Marshal(output)
	if err != nil {
		return out, fmt.Errorf("failed to marshal output: %w", err)
	}
	if err := json.Unmarshal(b, &out); err != nil {
		return base.Zero[Out](), fmt.Errorf("failed to unmarshal output: %w", err)
	}
	return out, nil
}

// ToolRequests returns the tool requests from the response.
func (mr *ModelResponse) ToolRequests() []*Part {
	if mr == nil {
		return nil
	}
	return mr.Message.ToolRequests()
}

// Interrupts returns the interrupted tool request parts from the response.
func (mr *ModelResponse) Interrupts() []*Part {
	if mr == nil {
		return nil
	}
	return mr.Message.Interrupts()
}

// Media returns the media content of the [ModelResponse] as a string.
//
// Only the first media part is returned, and its content type is left behind,
// so a response carrying more than one image, or one whose content type is
// needed to render it, is better read with [ModelResponse.MediaParts].
func (mr *ModelResponse) Media() string {
	if mr == nil {
		return ""
	}
	return mr.Message.Media()
}

// MediaParts returns every media part of the [ModelResponse], each carrying its
// content type alongside its data. It returns nil if the response has none.
//
// A model that may answer with media often answers with media alone, so this
// pairs with [ModelResponse.Text] rather than replacing it: the two read
// disjoint halves of a response and either may come back empty.
func (mr *ModelResponse) MediaParts() []*Part {
	if mr == nil {
		return nil
	}
	return mr.Message.MediaParts()
}

// Text returns the text content of the ModelResponseChunk as a string,
// concatenating its text parts and skipping every other kind, as
// [Message.Text] does. It returns an empty string if the chunk has none.
// For the parsed structured output, use [ModelResponseChunk.OutputAs] instead.
func (c *ModelResponseChunk) Text() string {
	if c == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range c.Content {
		// Data parts are deliberately excluded: their payload lives on Data (not
		// Text), so they contribute no text (e.g. A2UI envelope JSON must not
		// leak into Text()).
		if p.IsText() {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

// Reasoning returns the reasoning content of the ModelResponseChunk as a string.
// It returns an empty string if there is no Content in the response chunk.
func (c *ModelResponseChunk) Reasoning() string {
	if c == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range c.Content {
		if p.IsReasoning() {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

// Interrupts returns the interrupted tool request parts from the chunk.
func (c *ModelResponseChunk) Interrupts() []*Part {
	var parts []*Part
	if c == nil {
		return parts
	}
	for _, p := range c.Content {
		if p.IsInterrupt() {
			parts = append(parts, p)
		}
	}
	return parts
}

// ToolRequests returns the tool request parts from the chunk.
func (c *ModelResponseChunk) ToolRequests() []*Part {
	var parts []*Part
	if c == nil {
		return parts
	}
	for _, p := range c.Content {
		if p.IsToolRequest() {
			parts = append(parts, p)
		}
	}
	return parts
}

// ToolResponses returns the tool response parts from the chunk. Progress a
// tool streams with [genkit.dev/genkit/v2/tool.SendChunk] is not
// among them unless the tool builds it as a tool response itself: progress
// is usually a [RoleTool] chunk of text parts. A tool that streams a
// [NewPartialToolResponsePart] can be told from a final result with
// [Part.IsPartial].
func (c *ModelResponseChunk) ToolResponses() []*Part {
	var parts []*Part
	if c == nil {
		return parts
	}
	for _, p := range c.Content {
		if p.IsToolResponse() {
			parts = append(parts, p)
		}
	}
	return parts
}

// Media returns the first media part's URL or data URI from the chunk, or ""
// if the chunk has none. Use [ModelResponseChunk.MediaParts] when a chunk may
// carry multiple media parts or when the content type is needed.
func (c *ModelResponseChunk) Media() string {
	if c == nil {
		return ""
	}
	for _, p := range c.Content {
		if p.IsMedia() {
			return p.Text
		}
	}
	return ""
}

// MediaParts returns every media part of the chunk, each carrying its content
// type alongside its data. It returns nil if the chunk has none.
func (c *ModelResponseChunk) MediaParts() []*Part {
	if c == nil {
		return nil
	}
	var parts []*Part
	for _, p := range c.Content {
		if p.IsMedia() {
			parts = append(parts, p)
		}
	}
	return parts
}

// OutputAs parses the chunk into a value of type Out and returns it. If a
// format handler is set, it uses the handler's ParseChunk method. Otherwise, a
// string Out returns the chunk's text, and any other type returns an error.
func (c *ModelResponseChunk) OutputAs[Out any]() (Out, error) {
	out, _, err := c.parseOutput[Out]()
	return out, err
}

// parseOutput is [ModelResponseChunk.OutputAs] that also reports whether the
// chunk had any output to parse. A chunk that has none yet, such as one that
// ends inside the first JSON value, returns the zero value and false.
func (c *ModelResponseChunk) parseOutput[Out any]() (Out, bool, error) {
	var out Out
	if c == nil {
		return out, false, errors.New("chunk is nil")
	}
	if c.formatHandler == nil {
		if _, ok := any(out).(string); ok {
			return any(c.Text()).(Out), true, nil
		}
		return out, false, errors.New("output format chosen does not support parsing chunks")
	}

	output, err := c.formatHandler.ParseChunk(c)
	if err != nil {
		return out, false, err
	}
	if base.IsNil(output) {
		return out, false, nil
	}
	if typed, ok := output.(Out); ok {
		return typed, true, nil
	}

	b, err := json.Marshal(output)
	if err != nil {
		return out, false, fmt.Errorf("failed to marshal chunk output: %w", err)
	}
	if err := json.Unmarshal(b, &out); err != nil {
		return base.Zero[Out](), false, fmt.Errorf("failed to unmarshal output: %w", err)
	}
	return out, true, nil
}

// Text returns the textual contents of a [Message] as a string, concatenating
// its text parts and skipping every other kind. It returns an empty string if
// the message has none, which is what a message carrying only an image, only
// raw data, or only a tool request comes back as; read those with
// [Message.MediaParts] and [Message.ToolRequests] instead.
//
// A data part is deliberately not text: it holds structured or binary data
// rather than prose, so concatenating it here would splice raw data into text.
// For reasoning parts, use [Message.Reasoning].
func (m *Message) Text() string {
	if m == nil {
		return ""
	}
	if len(m.Content) == 0 {
		return ""
	}
	// Single-part messages are the common case and skip the builder, but they
	// are still filtered: a lone media part is not this message's text.
	if len(m.Content) == 1 {
		// Fast path only applies to a text part; a lone data part carries its
		// payload on Data (not Text) and must not be returned as message text.
		if m.Content[0].IsText() {
			return m.Content[0].Text
		}
	}
	var sb strings.Builder
	for _, p := range m.Content {
		// Data parts are deliberately excluded: their payload lives on Data (not
		// Text), so they contribute no text (e.g. A2UI envelope JSON must not
		// leak into Text()).
		if p.IsText() {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

// Reasoning concatenates all reasoning parts present in the message.
func (m *Message) Reasoning() string {
	if m == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range m.Content {
		if p.IsReasoning() {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

// ToolRequests returns the tool request parts from the message.
func (m *Message) ToolRequests() []*Part {
	if m == nil {
		return nil
	}
	var parts []*Part
	for _, p := range m.Content {
		if p.IsToolRequest() {
			parts = append(parts, p)
		}
	}
	return parts
}

// ToolResponses returns the tool response parts from the message.
func (m *Message) ToolResponses() []*Part {
	if m == nil {
		return nil
	}
	var parts []*Part
	for _, p := range m.Content {
		if p.IsToolResponse() {
			parts = append(parts, p)
		}
	}
	return parts
}

// Interrupts returns the interrupted tool request parts from the message.
func (m *Message) Interrupts() []*Part {
	if m == nil {
		return nil
	}
	var parts []*Part
	for _, p := range m.Content {
		if p.IsInterrupt() {
			parts = append(parts, p)
		}
	}
	return parts
}

// Media returns the first media part's URL or data URI from the message, or ""
// if the message has none. Use [Message.MediaParts] when a message may carry
// multiple media parts or when the content type is needed.
func (m *Message) Media() string {
	if m == nil {
		return ""
	}
	for _, p := range m.Content {
		if p.IsMedia() {
			return p.Text
		}
	}
	return ""
}

// MediaParts returns every media part of a [Message], each carrying its content
// type alongside its data. It returns nil if the message has none.
func (m *Message) MediaParts() []*Part {
	if m == nil {
		return nil
	}
	var parts []*Part
	for _, p := range m.Content {
		if p.IsMedia() {
			parts = append(parts, p)
		}
	}
	return parts
}

// NewResume constructs a [GenerateActionResume] from Part slices.
// This is useful when building [GenerateActionRequest] directly (e.g., from a
// rendered prompt) and need to set the Resume field from [*Part] values
// produced by [InterruptedCall.Restart] and [InterruptedCall.Respond], or
// [Part.ToToolRestart] and [Part.ToToolResponse]. [WithResume] is the
// same for [Genkit.Generate].
func NewResume(restarts, responds []*Part) *GenerateActionResume {
	return &GenerateActionResume{
		Restart: restarts,
		Respond: responds,
	}
}

// NewModelRef creates a new ModelRef with the given name and configuration.
func NewModelRef(name string, config any) ModelRef {
	return ModelRef{name: name, config: config}
}

func (ModelRef) modelArg() {}

// Name returns the name of the model.
func (m ModelRef) Name() string {
	return m.name
}

// Config returns the configuration to use by default for this model.
func (m ModelRef) Config() any {
	return m.config
}

// MarshalJSON implements [json.Marshaler]. ModelRef always marshals as a
// JSON object with "name" and optional "config" fields.
func (m ModelRef) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Name   string `json:"name"`
		Config any    `json:"config,omitempty"`
	}{
		Name:   m.name,
		Config: m.config,
	})
}

// UnmarshalJSON implements [json.Unmarshaler]. It accepts either a JSON
// object with "name" and optional "config" fields, or a plain string
// (interpreted as the model name).
func (m *ModelRef) UnmarshalJSON(data []byte) error {
	// Try string shorthand first.
	var name string
	if err := json.Unmarshal(data, &name); err == nil {
		m.name = name
		m.config = nil
		return nil
	}
	var obj struct {
		Name   string          `json:"name"`
		Config json.RawMessage `json:"config,omitempty"`
	}
	if err := json.Unmarshal(data, &obj); err != nil {
		return err
	}
	m.name = obj.Name
	if len(obj.Config) > 0 {
		var config any
		if err := json.Unmarshal(obj.Config, &config); err != nil {
			return err
		}
		m.config = config
	}
	return nil
}

// JSONSchema describes the ModelRef's wire form for schema inference, as
// [genkit.dev/genkit/v2/schema.Provider] defines it. Reflection
// over the struct would yield an empty object, since ModelRef has only
// unexported fields.
func (ModelRef) JSONSchema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{
				"type":        "string",
				"description": "Model name, e.g. \"googlegenai/gemini-flash-latest\".",
			},
			"config": map[string]any{
				"description": "Optional model configuration, applied to this model only.",
			},
		},
		"required": []any{"name"},
	}
}

// resumeStep is how one pending tool request of a resume resolves, decided
// by planResumedToolRequest before any tool runs.
type resumeStep struct {
	request *Part   // The request in history.
	tool    AnyTool // Nil when a pending output is replayed.
	respond *Part   // The Respond directive that answers the request, if any.
	restart *Part   // The Restart directive that re-executes it, if any.
}

// planResumedToolRequest decides how tool request p resolves in a resume:
// by replaying the pending output a previous run left on it, or by the
// Respond or Restart directive in genOpts.Resume that matches it. It runs for
// every pending request before any tool runs, and so does everything that can
// reject the resume without running a tool: a request with no resolution, a
// tool that is not found, a response that does not match the tool's output
// schema, a restart whose resume data is not a JSON object, and a restart
// payload for the tool that does not match its resume schema. A rejected
// resume thus leaves no tool half-run next to it.
func planResumedToolRequest(g *Genkit, genOpts *GenerateActionRequest, p *Part) (*resumeStep, error) {
	if p == nil || !p.IsToolRequest() {
		return nil, status.Errorf(ErrInvalidPart, "handleResumedToolRequest: part is not a tool request")
	}
	// The kind check alone lets through a tool request part with no request,
	// which history assembled by hand can carry; every step below reads it.
	if p.ToolRequest == nil {
		return nil, status.Errorf(ErrInvalidPart, "handleResumedToolRequest: tool request part has no request")
	}
	if _, ok := p.Metadata["pendingOutput"]; ok {
		return &resumeStep{request: p}, nil
	}

	toolReq := p.ToolRequest
	var respondPart, restartPart *Part
	if genOpts.Resume != nil {
		respondPart = resumePartFor(genOpts.Resume.Respond, toolReq, true)
		restartPart = resumePartFor(genOpts.Resume.Restart, toolReq, false)
	}
	if respondPart == nil && restartPart == nil {
		refStr := toolReq.Name
		if toolReq.Ref != "" {
			refStr += "#" + toolReq.Ref
		}
		// A hold a WrapTool hook raised is the one interrupt the tool's
		// typed claim declines, so a claim loop over the tools skips it
		// silently; say so, since that is the likeliest reason it went
		// unanswered.
		hint := ""
		if it := p.interruptState(); it != nil && it.RaisedBy != "" {
			hint = fmt.Sprintf(" The interrupt is a hold by middleware %q, which the tool's Interrupted does not claim; answer it with Part.ToToolRestart or Part.ToToolResponse.", it.RaisedBy)
		}
		return nil, status.Errorf(ErrUnresolvedToolRequest, "unresolved tool request %q was not handled by the Resume argument; you must supply Respond or Restart directives, or ensure there is pending output from a previous tool call.%s", refStr, hint)
	}

	tool := g.LookupTool(toolReq.Name)
	if tool == nil {
		// Not answered under a soft-failure policy: the caller named this
		// tool in the resume, not the model.
		return nil, status.Errorf(ErrToolNotFound, "handleResumedToolRequest: tool %q not found", toolReq.Name)
	}
	if respondPart != nil {
		if schema := tool.Definition().OutputSchema; len(schema) > 0 {
			if err := base.ValidateValue(respondPart.ToolResponse.Output, schema); err != nil {
				return nil, status.Errorf(status.ErrInvalidArgument, "handleResumedToolRequest: tool %q output validation failed: %w", tool.Name(), err)
			}
		}
		return &resumeStep{request: p, tool: tool, respond: respondPart}, nil
	}
	if rs := restartPart.restartState(); rs != nil {
		payload, err := resumePayload(rs)
		if err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "handleResumedToolRequest: tool %q: %w; a bare restart carries true or no payload", tool.Name(), err)
		}

		// A payload that reaches the tool, rather than a hook that held the
		// call, is checked by its JSON shape against the schema the tool
		// advertises for its resume type. The tool reads it the same way
		// when it runs; checking here as well is what keeps a bad payload
		// from failing the resume after a sibling ran. A tool that
		// advertises none (one behind a foreign action) is not checked.
		if it := p.interruptState(); it == nil || it.RaisedBy == "" {
			if schema, ok := tool.Definition().Metadata[toolResumeSchemaKey].(map[string]any); ok {
				m, err := base.ObjectPayload(payload, "resume data")
				if err == nil {
					err = base.ValidateValue(m, schema)
				}
				if err != nil {
					return nil, status.Errorf(status.ErrInvalidArgument, "handleResumedToolRequest: tool %q resume data validation failed: %w", tool.Name(), err)
				}
			}
		}
	}
	return &resumeStep{request: p, tool: tool, restart: restartPart}, nil
}

// handleResumedToolRequest carries out step: it replays the pending output,
// builds the response a Respond directive supplies, or re-executes the tool
// for a Restart directive.
func handleResumedToolRequest(ctx context.Context, step *resumeStep, runTool toolRunnerFunc, stream *toolStreamer) (*resumedToolRequestOutput, error) {
	p := step.request
	switch {
	case step.tool == nil:
		// Only the metadata map needs detaching from the caller's part; a
		// deep clone would JSON round-trip the (possibly large) pending
		// payload just to delete it.
		reqPart := *p
		reqPart.Metadata = maps.Clone(p.Metadata)
		delete(reqPart.Metadata, "pendingOutput")
		delete(reqPart.Metadata, "pendingMetadata")
		delete(reqPart.Metadata, "pendingContent")

		newRespPart := NewResponseForToolRequest(p, p.Metadata["pendingOutput"])
		newRespPart.Metadata = map[string]any{"source": "pending"}
		// Restore the response metadata and content parts the original call
		// carried, stashed next to pendingOutput. The content is []*Part in
		// process and generic JSON after a wire or persistence round-trip;
		// ConvertTo decodes both.
		if pm, ok := p.Metadata["pendingMetadata"].(map[string]any); ok {
			maps.Copy(newRespPart.Metadata, pm)
		}
		if content, ok := base.ConvertTo[[]*Part](p.Metadata["pendingContent"]); ok && len(content) > 0 {
			newRespPart.ToolResponse.Content = content
		}
		return &resumedToolRequestOutput{
			toolRequest:  &reqPart,
			toolResponse: newRespPart,
		}, nil

	case step.respond != nil:
		newToolResp := NewToolResponsePart(step.respond.ToolResponse)
		newToolResp.Metadata = step.respond.Metadata
		return &resumedToolRequestOutput{
			toolRequest:  resolvedPart(p),
			toolResponse: newToolResp,
		}, nil
	}

	// History records the request as it ran, so a restart that replaced the
	// input amends the request, whether the tool then completes or
	// interrupts again.
	p = withRestartInput(p, step.restart)
	newToolResp, interrupt, err := restartedToolResponse(ctx, step.tool, p, step.restart, runTool, stream)
	if interrupt != nil {
		return &resumedToolRequestOutput{interrupt: interrupt}, nil
	}
	if err != nil {
		return nil, err
	}
	return &resumedToolRequestOutput{
		toolRequest:  resolvedPart(p),
		toolResponse: newToolResp,
	}, nil
}

// resumePartFor returns the first of parts whose tool name and ref match req:
// the tool response of a Respond directive when respond is set, otherwise the
// tool request of a Restart directive. Nil when none matches.
func resumePartFor(parts []*Part, req *ToolRequest, respond bool) *Part {
	for _, p := range parts {
		if p == nil {
			continue
		}
		if respond {
			if p.ToolResponse != nil && p.ToolResponse.Name == req.Name && p.ToolResponse.Ref == req.Ref {
				return p
			}
		} else if p.ToolRequest != nil && p.ToolRequest.Name == req.Name && p.ToolRequest.Ref == req.Ref {
			return p
		}
	}
	return nil
}

// withRestartInput returns tool request p as restartPart re-executes it: p
// itself, or, when the restart replaced the input, a copy of p carrying the
// new input. The original input is not recorded on the copy: on a tool
// request in history that key would read as a restart.
func withRestartInput(p, restartPart *Part) *Part {
	rs := restartPart.restartState()
	if rs == nil || rs.OriginalInput == nil {
		return p
	}
	revised := p.typedClone()
	req := *p.ToolRequest
	req.Input = restartPart.ToolRequest.Input
	revised.ToolRequest = &req
	return revised
}

// resumePayload returns the payload restart rs delivers: its resume data,
// which must be a JSON object, or an empty map for a bare restart, so the
// call still reads as a resumption. A bare restart is nil or true, so a part
// built in memory with true reads as it does after a JSON round trip. Any
// other marker is an error, not a bare restart: a peer runtime may mark a
// restart with any truthy JSON value (the JS restartTool passes its
// resumedMetadata through as given), and reading "denied" as a bare restart
// would run the tool as if it had been approved.
func resumePayload(rs *ToolRestart) (any, error) {
	if base.IsNil(rs.Resume) || rs.Resume == true {
		return map[string]any{}, nil
	}
	if err := base.CheckObjectPayload(rs.Resume, "resume data"); err != nil {
		return nil, err
	}
	return rs.Resume, nil
}

// restartedToolResponse re-executes tool for a Restart directive and builds
// its tool response. The stage the restart answers, the WrapTool hook that
// held the call or the tool itself, sees it through the context: the resume
// payload it was given (an empty map for a bare restart, so the call still
// reads as a resumption) and, when the caller replaced the input, the
// original one. The payload rides as given, a map or the caller's struct, and
// each reader converts it to what it returns, so a typed restart reaches the
// tool's resume parameter without a conversion. A tool that interrupts again
// returns the interrupted copy of p instead of a response.
func restartedToolResponse(ctx context.Context, tool AnyTool, p, restartPart *Part, runTool toolRunnerFunc, stream *toolStreamer) (resp, interrupt *Part, err error) {
	name := restartPart.ToolRequest.Name
	resumedCtx := stream.context(ctx)
	var restart *base.ToolRestart
	if rs := restartPart.restartState(); rs != nil {
		resume, err := resumePayload(rs)
		if err != nil {
			// Checked when the resume was planned; kept for a caller that
			// runs a step it did not plan.
			return nil, nil, status.Errorf(status.ErrInvalidArgument, "tool %q: %w", name, err)
		}
		// A restart answers the stage that raised the interrupt: the
		// WrapTool hook the interrupted request in history names, or the
		// tool itself. The hook chain delivers the payload to that stage
		// alone (see toolStageContext), so a hook's hold never reaches the
		// tool's resume parameter: the tool re-executes as a fresh call
		// that may interrupt on its own.
		var (
			raisedBy string
			released []string
		)
		if it := p.interruptState(); it != nil {
			raisedBy, released = it.RaisedBy, it.ReleasedBy
		}
		// The payload is not checked here: a tool with a resume type knows
		// whether it arrived as that type, and validates it against its
		// resume schema when it did not (see NewResumableTool).
		restart = &base.ToolRestart{Resume: resume, OriginalInput: rs.OriginalInput, RaisedBy: raisedBy, Released: released}
	}
	// Set even when nil, so a restart an enclosing tool call was answering
	// does not reach this one.
	resumedCtx = base.ToolRestartKey.NewContext(resumedCtx, restart)

	sink := &base.PartSink{}
	defer sink.Close() // On an error or interrupt, too.
	resumedCtx = base.ToolPartSinkKey.NewContext(resumedCtx, sink)
	multipartResp, err := runTool(resumedCtx, tool, &ToolRequest{
		Name:  name,
		Ref:   restartPart.ToolRequest.Ref,
		Input: restartPart.ToolRequest.Input,
	})
	if err != nil {
		var tie *base.ToolInterruptError
		if errors.As(err, &tie) {
			logger.Debug(ctx, "restarted tool triggered an interrupt", "tool", name)
			interrupt, ierr := interruptedPart(p, tie)
			if ierr != nil {
				return nil, nil, toolFailureError(ctx, name, ierr)
			}
			return nil, interrupt, nil
		}
		return nil, nil, toolFailureError(ctx, name, err)
	}
	multipartResp = foldAttachedParts(multipartResp, sink)

	newToolResp := NewToolResponsePart(&ToolResponse{
		Name:    name,
		Ref:     restartPart.ToolRequest.Ref,
		Output:  multipartResp.Output,
		Content: multipartResp.Content,
	})
	newToolResp.Metadata = multipartResp.Metadata
	return newToolResp, nil, nil
}

// resumeRequested reports whether opts asks the loop to resume: a resume with
// directives, or an empty one over a conversation that ends on the model's
// tool requests, whose every request must then be resolved, by a pending
// output, for the resume to go through. An empty resume over any other
// conversation is a no-op, so a caller may pass one on every turn.
func resumeRequested(opts *GenerateActionRequest) bool {
	if opts.Resume == nil {
		return false
	}
	if len(opts.Resume.Respond) > 0 || len(opts.Resume.Restart) > 0 {
		return true
	}
	if len(opts.Messages) == 0 {
		return false
	}
	last := opts.Messages[len(opts.Messages)-1]
	return last != nil && last.Role == RoleModel && slices.ContainsFunc(last.Content, (*Part).IsToolRequest)
}

// handleResumeOption amends message history to handle `resume` arguments.
// It returns the amended history.
func handleResumeOption(ctx context.Context, g *Genkit, genOpts *GenerateActionRequest, runTool toolRunnerFunc, cb ModelStreamCallback) (*resumeOptionOutput, error) {
	if !resumeRequested(genOpts) {
		return &resumeOptionOutput{revisedRequest: genOpts}, nil
	}

	// Validate runs first so that a nil part, which a deprecated verb returns
	// for a request it cannot restart, is reported as nil rather than as the
	// wrong kind.
	for _, part := range genOpts.Resume.Respond {
		if err := part.Validate(); err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "handleResumeOption: respond part: %w", err)
		}
		if !part.IsToolResponse() {
			return nil, status.Errorf(status.ErrInvalidArgument, "handleResumeOption: respond part is not a tool response")
		}
	}
	for _, part := range genOpts.Resume.Restart {
		if err := part.Validate(); err != nil {
			return nil, status.Errorf(ErrInvalidPart, "handleResumeOption: restart part: %w", err)
		}
		if !part.IsToolRequest() {
			return nil, status.Errorf(ErrInvalidPart, "handleResumeOption: restart part is not a tool request")
		}
	}

	for _, t := range genOpts.Tools {
		if g.LookupTool(t) == nil {
			return nil, status.Errorf(ErrToolNotFound, "handleResumeOption: tool %q not found", t)
		}
	}

	messages := genOpts.Messages
	if len(messages) == 0 {
		return nil, status.Errorf(status.ErrFailedPrecondition, "handleResumeOption: cannot resume generation with no messages")
	}
	lastMessage := messages[len(messages)-1]

	if lastMessage.Role != RoleModel || !slices.ContainsFunc(lastMessage.Content, func(p *Part) bool { return p.IsToolRequest() }) {
		return nil, status.Errorf(status.ErrFailedPrecondition, "handleResumeOption: cannot resume generation unless the last message is by a model with at least one tool request")
	}

	toolReqCount := 0
	for _, part := range lastMessage.Content {
		if part.IsToolRequest() {
			toolReqCount++
		}
	}

	resultChan := make(chan result[*resumedToolRequestOutput], toolReqCount)
	newContent := make([]*Part, len(lastMessage.Content))
	// Restarted tools stream as the tools of a model turn do.
	stream := &toolStreamer{cb: cb}
	defer stream.close()

	// Every request is planned before any tool runs, so a resume that
	// cannot go through fails without having run part of it.
	steps := make(map[int]*resumeStep, toolReqCount)
	for i, part := range lastMessage.Content {
		if !part.IsToolRequest() {
			newContent[i] = part
			continue
		}
		step, err := planResumedToolRequest(g, genOpts, part)
		if err != nil {
			return nil, fmt.Errorf("handleResumeOption: failed to resolve resumed tool request: %w", err)
		}
		steps[i] = step
	}

	var sem chan struct{}
	if genOpts.MaxToolConcurrency > 0 {
		sem = make(chan struct{}, genOpts.MaxToolConcurrency)
	}

	launched := 0
	unlaunchedIdx := -1
	for i := range lastMessage.Content {
		step, ok := steps[i]
		if !ok {
			continue
		}
		if sem != nil {
			if ctx.Err() != nil {
				unlaunchedIdx = i
				break
			}
			select {
			case sem <- struct{}{}:
				if ctx.Err() != nil {
					<-sem
					unlaunchedIdx = i
					break
				}
			case <-ctx.Done():
				unlaunchedIdx = i
				break
			}
			if unlaunchedIdx != -1 {
				break
			}
		} else if ctx.Err() != nil {
			unlaunchedIdx = i
			break
		}
		launched++
		go func(idx int, step *resumeStep) {
			if sem != nil {
				defer func() { <-sem }()
			}
			res := result[*resumedToolRequestOutput]{index: idx}
			defer func() { resultChan <- res }()
			// A panic outside the tool itself, in a WrapTool hook say, fails
			// the call rather than the process.
			var panicErr error
			defer func() {
				if panicErr != nil {
					res.value, res.err = nil, toolFailureError(ctx, step.request.ToolRequest.Name, panicErr)
				}
			}()
			defer recoverToolPanic(ctx, step.request.ToolRequest.Name, &panicErr)
			res.value, res.err = handleResumedToolRequest(ctx, step, runTool, stream)
		}(i, step)
	}

	// Unlike a first run, a resume waits for every launched sibling even after
	// one fails: the caller approved these calls, and the failure below records
	// how the others ended, so a retry of the resume does not run a finished
	// one again.
	respByIndex := make(map[int]*Part, toolReqCount)
	interrupted := false
	failedIndex := -1
	var failure error

	for range launched {
		res := <-resultChan
		if res.err != nil {
			// The earliest failing request in the message is reported,
			// so the error does not depend on which tool finished first.
			if failure == nil || res.index < failedIndex {
				failedIndex, failure = res.index, res.err
			}
			continue
		}

		if res.value.interrupt != nil {
			interrupted = true
			newContent[res.index] = res.value.interrupt
		} else {
			respByIndex[res.index] = res.value.toolResponse
			newContent[res.index] = res.value.toolRequest
		}
	}

	if unlaunchedIdx != -1 {
		cancelErr := toolFailureError(ctx, steps[unlaunchedIdx].request.ToolRequest.Name, ctx.Err())
		if failure == nil || unlaunchedIdx < failedIndex {
			failedIndex, failure = unlaunchedIdx, cancelErr
		}
	}

	revisedLast := &Message{
		Role:     lastMessage.Role,
		Content:  newContent,
		Metadata: maps.Clone(lastMessage.Metadata),
	}

	if interrupted || failure != nil {
		// Siblings resolved in this resume (restarted runs, supplied
		// responses, replayed pending outputs) are preserved as
		// pendingOutput on their request parts, the way a first-run
		// interrupt preserves completed siblings, so the next resume
		// replays their outcomes instead of demanding new directives.
		for idx, respPart := range respByIndex {
			stampPendingToolOutcome(newContent[idx], &ToolResult{
				Output:   respPart.ToolResponse.Output,
				Content:  respPart.ToolResponse.Content,
				Metadata: respPart.Metadata,
			})
		}
	}

	if failure != nil {
		// A failed request keeps its part from history, so the next
		// resume answers it again.
		for idx, step := range steps {
			if newContent[idx] == nil {
				newContent[idx] = step.request
			}
		}
		return &resumeOptionOutput{failedMessage: revisedLast},
			fmt.Errorf("handleResumeOption: failed to resolve resumed tool request: %w", failure)
	}

	if interrupted {
		return &resumeOptionOutput{
			interruptedResponse: &ModelResponse{
				Message:       revisedLast,
				FinishReason:  "interrupted",
				FinishMessage: "One or more tools triggered interrupts while resuming generation. The model was not called.",
			},
		}, nil
	}

	if len(respByIndex) != toolReqCount {
		return nil, status.Errorf(status.ErrFailedPrecondition, "handleResumeOption: Expected %d tool responses but resolved to %d.", toolReqCount, len(respByIndex))
	}

	// Emit tool responses in the order their requests appear in the model
	// message, matching handleToolRequests, so the resumed tool message is
	// deterministic across runs.
	toolResps := make([]*Part, 0, len(respByIndex))
	for i := range newContent {
		if part, ok := respByIndex[i]; ok {
			toolResps = append(toolResps, part)
		}
	}

	// Message metadata, not part metadata: the typed restart state lives on the
	// individual tool request parts, while this marks the whole tool message as
	// the product of a resumption.
	toolMessage := &Message{
		Role:    RoleTool,
		Content: toolResps,
		Metadata: map[string]any{
			metaResumed: true,
		},
	}
	if genOpts.Resume.Metadata != nil {
		toolMessage.Metadata[metaResumed] = genOpts.Resume.Metadata
	}
	revisedMessages := slices.Clone(messages)
	revisedMessages[len(revisedMessages)-1] = revisedLast
	revisedMessages = append(revisedMessages, toolMessage)

	// Copied rather than rebuilt field by field, so that a field added to
	// GenerateActionRequest carries through a resume without being listed here.
	revised := *genOpts
	revised.Messages = revisedMessages
	revised.Resume = nil // These directives have now been applied.

	return &resumeOptionOutput{
		revisedRequest: &revised,
		toolMessage:    toolMessage,
	}, nil
}
