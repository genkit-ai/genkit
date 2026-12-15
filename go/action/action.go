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

package action

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"strings"
	"time"

	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/internal/metrics"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
)

// Type is the kind of an action.
type Type string

const (
	TypeEmbedder         Type = "embedder"
	TypeFlow             Type = "flow"
	TypeModel            Type = "model"
	TypeBackgroundModel  Type = "background-model"
	TypeExecutablePrompt Type = "executable-prompt"
	TypeResource         Type = "resource"
	TypeTool             Type = "tool"
	TypeToolV2           Type = "tool.v2"
	TypeUtil             Type = "util"
	TypeCustom           Type = "custom"
	TypeAgentSnapshot    Type = "agent-snapshot"
	TypeAgentWait        Type = "agent-wait"
	TypeAgentAbort       Type = "agent-abort"
	TypeCheckOperation   Type = "check-operation"
	TypeCancelOperation  Type = "cancel-operation"
	TypeAgent            Type = "agent"
)

// Desc is a descriptor of an action.
type Desc struct {
	Type         Type           `json:"type"`                   // Type of the action.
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

// Any is the type-erased interface that all Genkit primitives (e.g. flows,
// models, tools, embedders, resources, agents) implement.
type Any interface {
	// Name returns the name of the action.
	Name() string
	// RunJSON runs the action with the given JSON input and streaming callback
	// and returns the output as JSON, with the run's trace and span IDs.
	RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (RunResult, error)
	// Desc returns a descriptor of the action.
	Desc() Desc
}

// regBinder is an unexported alias of [base.RegisterBinder] embedded in
// concrete action types so internal registration never leaks into godoc.
type regBinder = base.RegisterBinder

// Func is an alias for non-streaming functions with input of type In and output of type Out.
type Func[In, Out any] = func(context.Context, In) (Out, error)

// StreamingFunc is an alias for streaming functions with input of type In, output of type Out, and outgoing stream chunk of type Stream.
type StreamingFunc[In, Out, Stream any] = func(context.Context, In, StreamCallback[Stream]) (Out, error)

// StreamCallback is a function that is called during streaming to return the next chunk of the outgoing stream.
type StreamCallback[Stream any] = func(context.Context, Stream) error

// An Action is a named, observable operation that underlies all Genkit primitives.
// It takes an input of type In and returns an output of type Out, optionally
// streaming values of type Stream incrementally via a callback, while validating
// inputs and outputs against JSON Schemas and recording a trace span per run.
//
// For plugin and framework extensions; applications typically use the higher-level
// Define* functions in package genkit.
type Action[In, Out, Stream any] struct {
	regBinder
	fn      StreamingFunc[In, Out, Stream] // Function that is called during runtime. May not actually support streaming.
	desc    *Desc                          // Descriptor of the action.
	schemas base.SchemaLookup              // Registry schema lookup. Set when registered.
}

// Options configures the optional attributes of an [Action]. A nil options
// value is valid: schemas are inferred from the action's type parameters and
// the descriptor carries no metadata.
type Options struct {
	// Description is the action's human-readable description and is the field
	// tooling reads. When empty, Metadata["description"] is used if present.
	// The fallback is one-way: Metadata reaches the descriptor as given, so a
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

// New creates a new non-streaming [Action] without registering it.
func New[In, Out any](
	atype Type,
	name string,
	opts *Options,
	fn Func[In, Out],
) *Action[In, Out, struct{}] {
	return NewStreaming(atype, name, opts,
		func(ctx context.Context, in In, _ noStream) (Out, error) {
			return fn(ctx, in)
		})
}

// NewStreaming creates a new streaming [Action] without registering it.
func NewStreaming[In, Out, Stream any](
	atype Type,
	name string,
	opts *Options,
	fn StreamingFunc[In, Out, Stream],
) *Action[In, Out, Stream] {
	a := newAction[In, Out, Stream](atype, name, opts)
	a.fn = fn
	return a
}

// newAction builds an Action's descriptor from opts, inferring any schema not
// explicitly provided. The caller is expected to assign a.fn.
func newAction[In, Out, Stream any](atype Type, name string, opts *Options) *Action[In, Out, Stream] {
	if opts == nil {
		opts = &Options{}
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
	var outputSchema map[string]any
	if atype == TypeToolV2 {
		outputSchema = base.CloneMap(opts.OutputSchema)
	} else {
		outputSchema = base.SchemaFor[Out](opts.OutputSchema, false)
	}

	a := &Action[In, Out, Stream]{
		desc: &Desc{
			Type:         atype,
			Key:          KeyFromName(atype, name),
			Name:         name,
			Description:  description,
			InputSchema:  base.SchemaFor[In](opts.InputSchema, false),
			OutputSchema: outputSchema,
			// Stream is struct{} for non-streaming actions; inferring a schema
			// from the sentinel would make every action advertise a bogus
			// streamSchema.
			StreamSchema: base.SchemaFor[Stream](opts.StreamSchema, true),
			Metadata:     base.CloneMap(opts.Metadata),
		},
	}
	a.regBinder = base.NewActionRegisterBinder(a, func(r base.ActionRegistrar) { a.register(r) })
	return a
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
// trace info. spanInit, when non-nil, is recorded as the span's genkit:init
// attribute.
func (a *Action[In, Out, Stream]) run(ctx context.Context, input In, cb StreamCallback[Stream], fn StreamingFunc[In, Out, Stream], spanInit any) (Out, tracing.TraceInfo, error) {
	var trace tracing.TraceInfo
	out, err := tracing.RunInNewSpan(ctx, a.spanMetadata(ctx, spanInit), input,
		// Named results, so the deferred metrics call sees the final error.
		func(ctx context.Context, input In) (output Out, err error) {
			trace = tracing.SpanTraceInfo(ctx)

			start := time.Now()
			defer func() { recordActionMetrics(ctx, a.desc.Name, start, err) }()

			var inputSchema map[string]any
			inputSchema, err = base.ResolveSchema(a.schemaLookup(ctx), a.desc.InputSchema)
			if err != nil {
				return base.Zero[Out](), status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", a.desc.Key, err)
			}

			var outputSchema map[string]any
			outputSchema, err = a.resolveOutputSchema(ctx)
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
func (a *Action[In, Out, Stream]) spanMetadata(ctx context.Context, spanInit any) *tracing.SpanMetadata {
	sm := &tracing.SpanMetadata{
		Name:            a.desc.Name,
		Type:            "action",
		Subtype:         string(a.desc.Type), // The actual action type becomes the subtype.
		Init:            spanInit,
		Metadata:        make(map[string]string),
		TelemetryLabels: tracing.TelemetryLabelsFromContext(ctx),
	}
	if fc := base.FlowContextKey.FromContext(ctx); fc != nil && fc.FlowName != "" {
		sm.Metadata["flow:name"] = fc.FlowName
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

// schemaLookup returns the action's bound schema lookup, falling back to the
// context's schema lookup for unregistered actions running in a request.
func (a *Action[In, Out, Stream]) schemaLookup(ctx context.Context) base.SchemaLookup {
	if a.schemas != nil {
		return a.schemas
	}
	return base.SchemaLookupKey.FromContext(ctx)
}

// resolveOutputSchema resolves the action's OutputSchema $refs through the
// registry.
func (a *Action[In, Out, Stream]) resolveOutputSchema(ctx context.Context) (map[string]any, error) {
	schema, err := base.ResolveSchema(a.schemaLookup(ctx), a.desc.OutputSchema)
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
	if a.desc.Type == TypeToolV2 {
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

func (a *Action[In, Out, Stream]) runJSON(ctx context.Context, input json.RawMessage, cb StreamCallback[json.RawMessage], fn StreamingFunc[In, Out, Stream], spanInit any) (RunResult, error) {
	inputSchema, err := base.ResolveSchema(a.schemaLookup(ctx), a.desc.InputSchema)
	if err != nil {
		return RunResult{}, status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", a.desc.Key, err)
	}
	in, err := base.UnmarshalAndNormalize[In](input, inputSchema)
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
// Returned schema and metadata maps are copies isolated from the action.
func (a *Action[In, Out, Stream]) Desc() Desc {
	desc := *a.desc
	if a.schemas != nil {
		for _, p := range []*map[string]any{&desc.InputSchema, &desc.OutputSchema, &desc.StreamSchema, &desc.InitSchema} {
			if resolved, err := base.ResolveSchema(a.schemas, *p); err == nil {
				*p = resolved
			}
		}
	}
	desc.InputSchema = base.CloneMap(desc.InputSchema)
	desc.OutputSchema = base.CloneMap(desc.OutputSchema)
	desc.StreamSchema = base.CloneMap(desc.StreamSchema)
	desc.InitSchema = base.CloneMap(desc.InitSchema)
	desc.Metadata = base.CloneMap(desc.Metadata)
	return desc
}

// bind sets the action's schema lookup and strips the stale "dynamic" marker on
// definition-time registration.
func (a *Action[In, Out, Stream]) bind(r base.ActionRegistrar) {
	if base.ShouldStripDynamicMarker(a.desc.Metadata, r) {
		a.desc.Metadata = base.WithoutDynamicMarker(a.desc.Metadata)
	}
	a.schemas = r
}

// register binds the action to r and registers it under its descriptor key.
//
// register writes the action's schema lookup (and, on definition-time
// registration, its metadata) without synchronization, like the constructors
// it composes with. Register an action before sharing it across goroutines;
// registering one that is concurrently in use is a data race.
func (a *Action[In, Out, Stream]) register(r base.ActionRegistrar) {
	a.bind(r)
	r.RegisterAction(a.desc.Key, a)
}

var _ Any = (*Action[struct{}, struct{}, struct{}])(nil)

// KeyFromName creates a new action key from an action type and a name string (which may include a provider).
func KeyFromName(typ Type, name string) string {
	provider, id := ParseName(name)
	return NewKey(typ, provider, id)
}

// NewKey creates a new action key for the given type, provider, and name.
func NewKey(typ Type, provider, id string) string {
	if provider != "" {
		return fmt.Sprintf("/%s/%s/%s", typ, provider, id)
	}
	return fmt.Sprintf("/%s/%s", typ, id)
}

// ParseKey parses an action key into a type, provider, and name.
// Both provider-qualified ("/<type>/<provider>/<id>") and providerless
// ("/<type>/<id>") keys produced by [NewKey] are accepted; malformed keys
// return empty values.
func ParseKey(key string) (Type, string, string) {
	parts := strings.Split(key, "/")
	if len(parts) < 3 || parts[0] != "" || parts[1] == "" {
		return "", "", ""
	}
	if len(parts) == 3 {
		if parts[2] == "" {
			return "", "", ""
		}
		return Type(parts[1]), "", parts[2]
	}
	id := strings.Join(parts[3:], "/")
	if parts[2] == "" || id == "" {
		return "", "", ""
	}
	return Type(parts[1]), parts[2], id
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

// WithContextValue returns a copy of ctx whose action context holds value
// under name, alongside the values ctx already carries. It copies the map
// rather than changing it, so middleware can each add a value without
// affecting the parent context or one another.
//
// HTTP middleware uses it to pass request values, such as the caller's
// verified identity, to flows and to Dotprompt templates, which read them
// as {{@name}}. A struct value is read by its JSON field names
// ({{@auth.uid}}). Flows read it with [ContextValueAs]. For a value that
// only Go code reads, use [context.WithValue].
func WithContextValue(ctx context.Context, name string, value any) context.Context {
	m := maps.Clone(base.ActionContextFrom(ctx))
	if m == nil {
		m = map[string]any{}
	}
	m[name] = value
	return base.WithActionContext(ctx, m)
}

// ContextValueAs returns the action context value under name as a T. It
// reports false when the value is missing, nil, or does not convert to T.
//
// HTTP middleware stores Go values, but the Dev UI and the CLI (--context)
// store decoded JSON, so a value that is not already a T (or a *T) is
// converted through JSON: an object becomes a struct, and a number becomes an
// int. A struct of another type is not converted. ContextValueAs[any]
// returns the value as stored.
//
//	user, ok := action.ContextValueAs[User](ctx, "auth")
func ContextValueAs[T any](ctx context.Context, name string) (T, bool) {
	v, ok := base.ActionContextFrom(ctx)[name]
	if !ok || v == nil {
		var zero T
		return zero, false
	}
	return base.ConvertTo[T](v)
}
