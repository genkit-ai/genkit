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
	"fmt"
	"maps"
	"reflect"
	"strings"
	"sync"
	"time"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/internal/metrics"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// An ActionType is the kind of an action.
type ActionType string

const (
	ActionTypeEmbedder         ActionType = "embedder"
	ActionTypeFlow             ActionType = "flow"
	ActionTypeModel            ActionType = "model"
	ActionTypeBackgroundModel  ActionType = "background-model"
	ActionTypeExecutablePrompt ActionType = "executable-prompt"
	ActionTypeResource         ActionType = "resource"
	ActionTypeTool             ActionType = "tool"
	ActionTypeToolV2           ActionType = "tool.v2"
	ActionTypeUtil             ActionType = "util"
	ActionTypeCustom           ActionType = "custom"
	ActionTypeAgentSnapshot    ActionType = "agent-snapshot"
	ActionTypeAgentWait        ActionType = "agent-wait"
	ActionTypeAgentAbort       ActionType = "agent-abort"
	ActionTypeCheckOperation   ActionType = "check-operation"
	ActionTypeCancelOperation  ActionType = "cancel-operation"
	ActionTypeAgent            ActionType = "agent"
)

// ActionDesc is a descriptor of an action.
type ActionDesc struct {
	Type         ActionType     `json:"type"`                   // Type of the action.
	Key          string         `json:"key"`                    // Key of the action.
	Name         string         `json:"name"`                   // Name of the action.
	Description  string         `json:"description"`            // Description of the action.
	InputSchema  map[string]any `json:"inputSchema"`            // JSON schema to validate against the action's input.
	OutputSchema map[string]any `json:"outputSchema"`           // JSON schema to validate against the action's output.
	StreamSchema map[string]any `json:"streamSchema,omitempty"` // JSON schema to validate against the action's outgoing streamed chunks.
	InitSchema   map[string]any `json:"initSchema,omitempty"`   // JSON schema to validate against the action's initial configuration (bidi only).
	Metadata     map[string]any `json:"metadata"`               // Metadata for the action.
}

// RunResult is the result of running an action through its JSON surface: the
// output and the trace and span IDs of the run. A run that fails after its
// span starts still has the IDs, and the output the action produced, if any.
type RunResult struct {
	// Output is the action's JSON-encoded output.
	Output json.RawMessage
	// TraceID is the ID of the trace the run was recorded in.
	TraceID string
	// SpanID is the ID of the run's span.
	SpanID string
}

// AnyAction is the type-erased interface that all Genkit primitives (e.g.
// flows, models, tools, embedders, resources, agents) implement.
type AnyAction interface {
	// Name returns the name of the action.
	Name() string
	// RunJSON runs the action with the given JSON input and streaming callback
	// and returns the output as JSON, with the run's trace and span IDs.
	RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (RunResult, error)
	// Desc returns a descriptor of the action.
	Desc() ActionDesc
}

// regBinder is an unexported alias of [base.RegisterBinder] embedded in
// concrete action types so internal registration never leaks into godoc.
type regBinder = base.RegisterBinder

// Func is an alias for non-streaming functions with input of type In and output of type Out.
type ActionFunc[In, Out any] = func(context.Context, In) (Out, error)

// StreamingFunc is an alias for streaming functions with input of type In, output of type Out, and outgoing stream chunk of type Stream.
type StreamingActionFunc[In, Out, Stream any] = func(context.Context, In, StreamCallback[Stream]) (Out, error)

// StreamCallback is a function that is called during streaming to return the next chunk of the outgoing stream.
type StreamCallback[Stream any] = func(context.Context, Stream) error

// An Action is a named, observable operation that underlies all Genkit primitives.
// It consists of a function that takes an input of type In and returns an output
// of type Out, optionally streaming values of type Stream incrementally by
// invoking a callback.
//
// It optionally has other metadata, like a description and JSON Schemas for its input and
// output which it validates against.
//
// Each time an Action is run, it results in a new trace span.
//
// For internal use only.
type Action[In, Out, Stream any] struct {
	regBinder
	fn       StreamingActionFunc[In, Out, Stream] // Function that is called during runtime. May not actually support streaming.
	desc     *ActionDesc                          // Descriptor of the action.
	registry *registry                            // Registry for schema resolution. Set when registered.
}

// ActionOptions configures the optional attributes of an [Action]. A nil
// options value is valid: schemas are inferred from the action's type
// parameters and the descriptor carries no metadata.
//
// Options structs in this package hold descriptor data (schemas, metadata),
// so a constructor reads as: identity, descriptor, implementation. An
// action's primary function is always a positional constructor argument, and
// typed customization of a single-function action composes by wrapping that
// function, which is why this struct stays non-generic. A bundle with
// separately-invoked lifecycle functions (a background action's check and
// cancel) carries them as typed options fields instead; holding those is
// what makes such an options struct generic. See [BackgroundActionOptions].
type ActionOptions struct {
	// Description is the action's human-readable description and is the field
	// tooling reads. When empty, Metadata["description"] is used if present,
	// which is how the deprecated flat constructors supply one. The fallback
	// is one-way: Metadata reaches the descriptor exactly as given, so a
	// caller setting both to different strings gets Description on the
	// descriptor and its own value left in the metadata map.
	Description string
	// Metadata is arbitrary key-value data attached to the action descriptor.
	Metadata map[string]any
	// InputSchema is the JSON schema for the action's input. Inferred from In if nil.
	InputSchema map[string]any
	// OutputSchema is the JSON schema for the action's output. Inferred from
	// Out if nil, except for a tool.v2 action: its output schema describes
	// the "output" field of the tool response it returns, and nil means none.
	OutputSchema map[string]any
	// StreamSchema is the JSON schema for outgoing stream chunks. Inferred
	// from Stream if nil; when nil, non-streaming actions advertise none. An
	// explicit schema is always advertised as given.
	StreamSchema map[string]any
}

type noStream = func(context.Context, struct{}) error

// NewAction creates a new non-streaming [Action] without
// registering it.
func NewAction[In, Out any](
	atype ActionType,
	name string,
	opts *ActionOptions,
	fn ActionFunc[In, Out],
) *Action[In, Out, struct{}] {
	return NewStreamingAction(atype, name, opts,
		func(ctx context.Context, in In, _ noStream) (Out, error) {
			return fn(ctx, in)
		})
}

// NewStreamingAction creates a new streaming [Action] without
// registering it.
func NewStreamingAction[In, Out, Stream any](
	atype ActionType,
	name string,
	opts *ActionOptions,
	fn StreamingActionFunc[In, Out, Stream],
) *Action[In, Out, Stream] {
	a := newAction[In, Out, Stream](atype, name, opts)
	a.fn = fn
	return a
}

// newAction builds an Action's descriptor from opts, inferring any schema not
// explicitly provided. The caller is expected to assign a.fn.
func newAction[In, Out, Stream any](atype ActionType, name string, opts *ActionOptions) *Action[In, Out, Stream] {
	if opts == nil {
		opts = &ActionOptions{}
	}

	description := opts.Description
	if description == "" {
		if d, ok := opts.Metadata["description"].(string); ok {
			description = d
		}
	}

	// A tool.v2 action returns the multipart tool-response envelope, and its
	// output schema is the tool's declared output, the envelope's "output"
	// field, as in the JS and Dart runtimes. So the schema is never inferred
	// from Out (see validateOutput).
	outputSchema := opts.OutputSchema
	if atype != ActionTypeToolV2 {
		outputSchema = schemaFor[Out](outputSchema, false)
	}

	a := &Action[In, Out, Stream]{
		desc: &ActionDesc{
			Type:         atype,
			Key:          KeyFromName(atype, name),
			Name:         name,
			Description:  description,
			InputSchema:  schemaFor[In](opts.InputSchema, false),
			OutputSchema: outputSchema,
			// Stream is struct{} for non-streaming actions; inferring a schema
			// from the sentinel would make every action advertise a bogus
			// streamSchema.
			StreamSchema: schemaFor[Stream](opts.StreamSchema, true),
			Metadata:     opts.Metadata,
		},
	}
	a.regBinder = base.NewRegisterBinder(a, func(g any) { a.register(g.(*Genkit).reg) })
	return a
}

// schemaFor returns the JSON schema describing values of type T: the explicit
// override when non-nil, otherwise a schema inferred from T. When
// unitMeansNone is true, the struct{} sentinel type ("no value") yields no
// schema at all; the stream and init slots use it so that actions without
// streaming or init don't advertise a schema for the sentinel.
func schemaFor[T any](override map[string]any, unitMeansNone bool) map[string]any {
	if override != nil {
		return override
	}
	if unitMeansNone && isUnitType[T]() {
		return nil
	}
	return base.SchemaMapFor[T]()
}

// isUnitType reports whether T is exactly struct{}, the sentinel type
// parameter meaning "no value" (no stream chunks, no init). Named empty
// struct types do not match and are treated as real types.
func isUnitType[T any]() bool {
	return reflect.TypeFor[T]() == reflect.TypeFor[struct{}]()
}

// isNilValue reports whether v is nil or a nil pointer, map, slice, or
// interface: a value that marshals to JSON null and carries nothing to
// validate against a schema.
func isNilValue(v any) bool {
	if v == nil {
		return true
	}
	switch rv := reflect.ValueOf(v); rv.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice, reflect.Interface:
		return rv.IsNil()
	default:
		return false
	}
}

// Name returns the Action's Name.
func (a *Action[In, Out, Stream]) Name() string { return a.desc.Name }

// Run executes the Action's function in a new trace span.
//
// A failure returns whatever the function produced alongside its error rather
// than a zero value: the generate loop returns the conversation it completed,
// and an output that failed its own schema is still the output. The value is
// the function's, so an action that returns nothing on error still yields the
// zero one, and a caller that checks err first sees no difference.
func (a *Action[In, Out, Stream]) Run(ctx context.Context, input In, cb StreamCallback[Stream]) (Out, error) {
	out, _, err := a.run(ctx, input, cb, a.fn, nil)
	return out, err
}

// run executes fn in a new trace span and returns its output with the span's
// trace info. fn is a parameter (rather than always a.fn) so that BidiAction
// can inject a per-call one-shot adapter; spanInit, when non-nil, is recorded
// as the span's genkit:init attribute.
func (a *Action[In, Out, Stream]) run(ctx context.Context, input In, cb StreamCallback[Stream], fn StreamingActionFunc[In, Out, Stream], spanInit any) (Out, tracing.TraceInfo, error) {
	var trace tracing.TraceInfo
	out, err := tracing.RunInNewSpan(ctx, a.spanMetadata(ctx, spanInit), input,
		// Named results, so the deferred metrics call sees the final error.
		func(ctx context.Context, input In) (output Out, err error) {
			trace = tracing.SpanTraceInfo(ctx)

			start := time.Now()
			defer func() { recordActionMetrics(ctx, a.desc.Name, start, err) }()

			var inputSchema map[string]any
			inputSchema, err = resolveSchema(a.registry, a.desc.InputSchema)
			if err != nil {
				return base.Zero[Out](), status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", a.desc.Key, err)
			}

			var outputSchema map[string]any
			outputSchema, err = a.resolveOutputSchema()
			if err != nil {
				return base.Zero[Out](), err
			}

			if err = base.ValidateValue(input, inputSchema); err != nil {
				return base.Zero[Out](), status.Errorf(status.ErrInvalidInput, "invalid input to action %q: %w", a.desc.Key, err)
			}

			output, err = fn(ctx, input, cb)
			if err != nil {
				return output, err
			}
			return output, a.validateOutput(output, outputSchema)
		},
	)
	return out, trace, err
}

// spanMetadata builds the trace span metadata for one run of this action.
// spanInit, when non-nil, is recorded as the span's genkit:init attribute.
func (a *Action[In, Out, Stream]) spanMetadata(ctx context.Context, spanInit any) *tracing.SpanMetadata {
	sm := &tracing.SpanMetadata{
		Name:            a.desc.Name,
		Type:            "action",
		Subtype:         string(a.desc.Type), // The actual action type becomes the subtype.
		Init:            spanInit,
		Metadata:        make(map[string]string),
		TelemetryLabels: tracing.TelemetryLabelsFromContext(ctx),
	}
	if flowName := FlowNameFromContext(ctx); flowName != "" {
		sm.Metadata["flow:name"] = flowName
	}
	return sm
}

// recordActionMetrics writes the success/failure metric for one action run.
func recordActionMetrics(ctx context.Context, name string, start time.Time, err error) {
	latency := time.Since(start)
	if err != nil {
		metrics.WriteActionFailure(ctx, name, latency, err)
	} else {
		metrics.WriteActionSuccess(ctx, name, latency)
	}
}

// resolveOutputSchema resolves the action's OutputSchema $refs through the
// registry.
func (a *Action[In, Out, Stream]) resolveOutputSchema() (map[string]any, error) {
	schema, err := resolveSchema(a.registry, a.desc.OutputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "invalid output schema for action %q: %w", a.desc.Key, err)
	}
	return schema, nil
}

// validateOutput checks a final output value against the resolved output
// schema. The output schema of a tool.v2 action describes only the "output"
// field of the envelope the action returns, and the tool's own types decide
// that field, so a tool's output is not checked.
func (a *Action[In, Out, Stream]) validateOutput(out Out, schema map[string]any) error {
	if a.desc.Type == ActionTypeToolV2 {
		return nil
	}
	if err := base.ValidateValue(out, schema); err != nil {
		return status.Errorf(status.ErrInvalidOutput, "invalid output from action %q: %w", a.desc.Key, err)
	}
	return nil
}

// RunJSON runs the action with a JSON input and returns the JSON output with
// the run's trace and span IDs. Like [Action.Run], a failure carries whatever
// the function produced.
func (a *Action[In, Out, Stream]) RunJSON(ctx context.Context, input json.RawMessage, cb StreamCallback[json.RawMessage]) (RunResult, error) {
	return a.runJSON(ctx, input, cb, a.fn, nil)
}

// runJSON is [Action.RunJSON] with the fn and spanInit of [Action.run], for
// BidiAction's one-shot path.
func (a *Action[In, Out, Stream]) runJSON(ctx context.Context, input json.RawMessage, cb StreamCallback[json.RawMessage], fn StreamingActionFunc[In, Out, Stream], spanInit any) (RunResult, error) {
	in, err := base.UnmarshalAndNormalize[In](input, a.desc.InputSchema)
	if err != nil {
		return RunResult{}, status.Errorf(status.ErrInvalidInput, "invalid input to action %q: %w", a.desc.Key, err)
	}

	var scb StreamCallback[Stream]
	if cb != nil {
		scb = func(ctx context.Context, s Stream) error {
			bytes, err := json.Marshal(s)
			if err != nil {
				return err
			}
			return cb(ctx, bytes)
		}
	}

	out, trace, err := a.run(ctx, in, scb, fn, spanInit)
	res := RunResult{TraceID: trace.TraceID, SpanID: trace.SpanID}
	if err != nil {
		// Carry the partial output the way [Action.Run] does. Guarded, since
		// a function that returns nothing on error would otherwise put a null
		// output on every failure; a marshal that fails is logged and dropped
		// rather than replacing the error the caller is waiting for.
		if !base.IsNil(out) {
			if bytes, merr := json.Marshal(out); merr != nil {
				logger.Error(ctx, "failed to marshal partial action output",
					"action", a.desc.Key, "error", merr)
			} else {
				res.Output = bytes
			}
		}
		return res, err
	}

	res.Output, err = json.Marshal(out)
	return res, err
}

// Desc returns a descriptor of the action with resolved schema references.
// Schema references that cannot be resolved (e.g., the action is not yet registered,
// or the referenced schema has not been defined) are returned as-is.
func (a *Action[In, Out, Stream]) Desc() ActionDesc {
	desc := *a.desc
	if a.registry == nil {
		return desc
	}
	for _, p := range []*map[string]any{&desc.InputSchema, &desc.OutputSchema, &desc.StreamSchema, &desc.InitSchema} {
		if resolved, err := resolveSchema(a.registry, *p); err == nil {
			*p = resolved
		}
	}
	return desc
}

// register registers the action with the given registry.
//
// register writes the action's registry reference (and, on definition-time
// registration, its metadata) without synchronization, like the constructors
// it composes with. Register an action before sharing it across goroutines;
// registering one that is concurrently in use is a data race.
func (a *Action[In, Out, Stream]) register(r *registry) {
	if shouldStripDynamicMarker(a.desc.Metadata, r) {
		a.desc.Metadata = withoutDynamicMarker(a.desc.Metadata)
	}
	a.registry = r
	r.registerAction(a.desc.Key, a)
}

// shouldStripDynamicMarker reports whether registering into r makes the
// "dynamic" metadata marker stale. The marker means "created at runtime,
// outside any registry" (constructors for detached actions, e.g. NewTool,
// stamp it). Definition-time registration makes that untrue, so the marker is
// dropped. Registration into a per-request child registry (e.g. Generate
// registering detached tools for one call) does not change what the action
// is, so the marker survives; that path must also never write to the
// metadata: detached actions are shared across concurrent requests.
func shouldStripDynamicMarker(metadata map[string]any, r *registry) bool {
	if r.isChild() {
		return false
	}
	_, ok := metadata["dynamic"]
	return ok
}

// withoutDynamicMarker returns a copy of metadata without the "dynamic"
// marker. It copies rather than deletes in place: the map may be caller-owned
// or shared with another action.
func withoutDynamicMarker(metadata map[string]any) map[string]any {
	m := maps.Clone(metadata)
	delete(m, "dynamic")
	return m
}

var _ AnyAction = (*Action[struct{}, struct{}, struct{}])(nil)

// KeyFromName creates a new action key from an action type and a name string (which may include a provider).
func KeyFromName(typ ActionType, name string) string {
	provider, id := ParseName(name)
	return NewKey(typ, provider, id)
}

// NewKey creates a new action key for the given type, provider, and name.
func NewKey(typ ActionType, provider, id string) string {
	if provider != "" {
		return fmt.Sprintf("/%s/%s/%s", typ, provider, id)
	}
	return fmt.Sprintf("/%s/%s", typ, id)
}

// ParseKey parses an action key into a type, provider, and name.
func ParseKey(key string) (ActionType, string, string) {
	parts := strings.Split(key, "/")
	if len(parts) < 4 || parts[0] != "" {
		// Return empty values if the key doesn't have the expected format.
		return "", "", ""
	}
	id := strings.Join(parts[3:], "/")
	return ActionType(parts[1]), parts[2], id
}

// NewName creates a new action name for the given provider and id.
func NewName(provider, id string) string {
	if provider != "" {
		return fmt.Sprintf("%s/%s", provider, id)
	}
	return id
}

// ParseName parses an action name into a provider and id.
func ParseName(name string) (string, string) {
	parts := strings.Split(name, "/")
	if len(parts) < 2 {
		return "", name
	}
	id := strings.Join(parts[1:], "/")
	return parts[0], id
}

type actionCtxKey struct{}

// actionCtxBox holds an immutable action context map and lazily caches its
// template-ready JSON representation so multi-turn prompt loops do not
// re-marshal struct values on every render, while requests that render no
// templates pay zero conversion cost.
type actionCtxBox struct {
	values   map[string]any
	once     sync.Once
	template map[string]any
}

// withActionContext returns a copy of ctx that carries m in place of any action
// context ctx already carries. The caller must not change m afterward.
func withActionContext(ctx context.Context, m map[string]any) context.Context {
	return context.WithValue(ctx, actionCtxKey{}, &actionCtxBox{values: m})
}

// actionContextFrom returns the action context that ctx carries, or nil. The
// map is shared with ctx; treat it as read-only.
func actionContextFrom(ctx context.Context) map[string]any {
	b, _ := ctx.Value(actionCtxKey{}).(*actionCtxBox)
	if b == nil {
		return nil
	}
	return b.values
}

// actionContextTemplateValues returns the action context values converted into
// JSON-shaped values for Dotprompt templates, computed at most once per context
// snapshot. The returned map is shared; treat it as read-only.
func actionContextTemplateValues(ctx context.Context) map[string]any {
	b, _ := ctx.Value(actionCtxKey{}).(*actionCtxBox)
	if b == nil || len(b.values) == 0 {
		return nil
	}
	b.once.Do(func() {
		out := make(map[string]any, len(b.values))
		for k, v := range b.values {
			out[k] = templateValue(v)
		}
		b.template = out
	})
	return b.template
}

// templateValue returns v in the form a Dotprompt template reads. The template
// engine resolves a struct field by its Go name, so a struct, or a pointer,
// slice, or map holding one, becomes its JSON form, and the template addresses
// fields by JSON name ({{@auth.uid}}). A value that is already JSON-shaped, or
// that does not encode, is returned unchanged.
func templateValue(v any) any {
	switch v.(type) {
	case nil, string, bool, float64, float32, int, int8, int16, int32, int64,
		uint, uint8, uint16, uint32, uint64, json.Number, map[string]any, []any:
		return v
	}
	b, err := json.Marshal(v)
	if err != nil {
		return v
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		return v
	}
	return out
}

// WithActionContextValue returns a copy of ctx whose action context holds
// value under name, alongside the values ctx already carries. It copies the
// map rather than changing it, so middleware can each add a value without
// affecting the parent context or one another.
//
// HTTP middleware uses it to pass request values, such as the caller's
// verified identity, to flows and to Dotprompt templates, which read them
// as {{@name}}. A struct value is read by its JSON field names
// ({{@auth.uid}}). Flows read it with [ActionContextValue]. For a value that
// only Go code reads, use [context.WithValue].
func WithActionContextValue(ctx context.Context, name string, value any) context.Context {
	m := maps.Clone(actionContextFrom(ctx))
	if m == nil {
		m = map[string]any{}
	}
	m[name] = value
	return withActionContext(ctx, m)
}

// ActionContextValue returns the action context value under name as a T. It
// reports false when the value is missing, nil, or does not convert to T.
//
// HTTP middleware stores Go values, but the Dev UI and the CLI (--context)
// store decoded JSON, so a value that is not already a T (or a *T) is
// converted through JSON: an object becomes a struct, and a number becomes an
// int. A struct of another type is not converted. ActionContextValue[any]
// returns the value as stored.
//
//	user, ok := genkit.ActionContextValue[User](ctx, "auth")
func ActionContextValue[T any](ctx context.Context, name string) (T, bool) {
	v, ok := actionContextFrom(ctx)[name]
	if !ok || v == nil {
		var zero T
		return zero, false
	}
	return base.ConvertTo[T](v)
}
