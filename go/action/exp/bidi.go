// Copyright 2026 Google LLC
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

package actionx

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"sync"
	"time"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/internal/bidibridge"
	"genkit.dev/genkit/v2/internal/metrics"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
)

func init() {
	bidibridge.Adapt = func(a any) (bidibridge.Target, bool) {
		b, ok := a.(AnyBidi)
		if !ok {
			return nil, false
		}
		return bidiBridgeTarget{b: b}, true
	}
}

type bidiBridgeTarget struct {
	b AnyBidi
}

func (t bidiBridgeTarget) RunBidiJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error, init json.RawMessage) (action.RunResult, error) {
	return t.b.RunBidiJSON(ctx, input, cb, &BidiJSONOptions{Init: init})
}

func (t bidiBridgeTarget) ConnectJSON(ctx context.Context, init json.RawMessage) (bidibridge.Connection, error) {
	return t.b.ConnectJSON(ctx, &BidiJSONOptions{Init: init})
}

// BidiFunc is the function signature for bidirectional streaming actions.
// It receives an initial configuration of type Init, reads incoming stream
// messages of type In from inCh, and writes outgoing stream messages of type
// Stream to outCh. It returns a final output of type Out when complete.
//
// The function must honor ctx cancellation: the framework signals shutdown
// (consumer error, invalid inbound chunk on the JSON transport, session
// cancellation) by cancelling ctx, and a function that ignores it blocks its
// session indefinitely. The framework owns closing outCh; the function must
// never close it. Writes to outCh apply backpressure: they block until the
// consumer reads earlier chunks. A panic in the function is recovered and
// reported as an INTERNAL error rather than crashing the process, since the
// function runs in a framework-owned goroutine.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type BidiFunc[In, Out, Stream, Init any] = func(ctx context.Context, init Init, inCh <-chan In, outCh chan<- Stream) (Out, error)

// BidiJSONOptions carries the options for a JSON-encoded call to a bidi
// action, used by both the one-shot [AnyBidi.RunBidiJSON] and the
// streaming [AnyBidi.ConnectJSON]. It is the JSON counterpart of the
// typed init argument. A nil value is equivalent to zero options. The struct
// may gain fields over time; construct it by field name.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type BidiJSONOptions struct {
	// Init is the JSON-encoded initial configuration for the call,
	// decoded into the action's Init type and validated against its
	// InitSchema. Empty or JSON-null means no init (the zero Init value).
	Init json.RawMessage
}

// AnyBidi is implemented by actions that support bidirectional streaming.
// Non-bidi actions do not implement this interface; callers may detect bidi
// support with a type assertion. The descriptor's "bidi" metadata carries the
// same signal for tooling that only sees serialized descriptors.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type AnyBidi interface {
	action.Any
	// RunBidiJSON runs the bidi action as a single one-shot call: input is
	// delivered as the only chunk on the input stream, outgoing chunks are
	// forwarded to cb, and opts carries the session init. Input is required;
	// only a streaming session can defer it past startup.
	RunBidiJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error, opts *BidiJSONOptions) (action.RunResult, error)
	// ConnectJSON starts a bidirectional streaming session using
	// JSON-encoded messages.
	ConnectJSON(ctx context.Context, opts *BidiJSONOptions) (BidiJSONConnection, error)
}

// BidiJSONConnection is a JSON-encoded view of an active bidirectional
// streaming session. It mirrors the typed [BidiConnection] API but works in
// terms of json.RawMessage payloads, allowing generic transports (e.g. the
// reflection API) to wire bidi actions without knowing their concrete types.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type BidiJSONConnection interface {
	// Send encodes chunk as the action's In type and sends it to the action.
	// A chunk that fails to decode or validate against the action's input
	// schema fails the session: the error is returned and also becomes the
	// session's terminal error, reported by Output. Transports that need
	// per-chunk tolerance must validate before calling Send.
	Send(chunk json.RawMessage) error
	// Close signals that no more inputs will be sent.
	Close() error
	// Receive yields outgoing stream chunks encoded as JSON. The iterator
	// completes when the action finishes.
	Receive() iter.Seq2[json.RawMessage, error]
	// Output returns the final output encoded as JSON, blocking until the
	// action completes or the context is cancelled.
	Output() (json.RawMessage, error)
}

type regBinder = base.RegisterBinder

// A Bidi is a named, observable bidirectional streaming operation. It
// receives an initial configuration of type Init when a session starts, then
// consumes a stream of In messages while producing a stream of Stream chunks,
// and finishes with a final output of type Out.
//
// Bidi also supports the regular unary surface (Run, RunJSON): the input
// is delivered as a single chunk on the input stream with the zero Init value.
// Use [Bidi.RunBidi] or [Bidi.RunBidiJSON] for one-shot calls that
// supply init.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type Bidi[In, Out, Stream, Init any] struct {
	regBinder
	desc    *action.Desc
	schemas base.SchemaLookup
	bidiFn  BidiFunc[In, Out, Stream, Init]
}

// BidiOptions configures the optional attributes of a [Bidi]. It
// is [action.Options] plus the init schema slot. A nil options value is valid:
// schemas are inferred from the action's type parameters and the descriptor
// carries no metadata.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type BidiOptions struct {
	Description  string         // Human-readable description of the action. Metadata["description"] is used if empty; see [action.Options].
	Metadata     map[string]any // Arbitrary key-value data attached to the action descriptor.
	InputSchema  map[string]any // JSON schema for messages streamed into the action. Inferred from In if nil.
	OutputSchema map[string]any // JSON schema for the action's final output. Inferred from Out if nil.
	StreamSchema map[string]any // JSON schema for outgoing streamed chunks. Inferred from Stream if nil.
	InitSchema   map[string]any // JSON schema for the session's initial configuration. Inferred from Init if nil.
}

// NewBidi creates a new bidirectional streaming [Bidi]
// without registering it.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func NewBidi[In, Out, Stream, Init any](
	atype action.Type,
	name string,
	opts *BidiOptions,
	fn BidiFunc[In, Out, Stream, Init],
) *Bidi[In, Out, Stream, Init] {
	if opts == nil {
		opts = &BidiOptions{}
	}

	description := opts.Description
	if description == "" {
		if d, ok := opts.Metadata["description"].(string); ok {
			description = d
		}
	}

	metadata := base.CloneMap(opts.Metadata)
	if metadata == nil {
		metadata = map[string]any{}
	}
	metadata["bidi"] = true

	var outputSchema map[string]any
	if atype == action.TypeToolV2 {
		outputSchema = base.CloneMap(opts.OutputSchema)
	} else {
		outputSchema = base.SchemaFor[Out](opts.OutputSchema, false)
	}

	b := &Bidi[In, Out, Stream, Init]{
		desc: &action.Desc{
			Type:         atype,
			Key:          action.KeyFromName(atype, name),
			Name:         name,
			Description:  description,
			InputSchema:  base.SchemaFor[In](opts.InputSchema, false),
			OutputSchema: outputSchema,
			StreamSchema: base.SchemaFor[Stream](opts.StreamSchema, true),
			InitSchema:   base.SchemaFor[Init](opts.InitSchema, true),
			Metadata:     metadata,
		},
		bidiFn: fn,
	}
	b.regBinder = base.NewActionRegisterBinder(b, func(r base.ActionRegistrar) { b.register(r) })
	return b
}

// Name returns the Bidi's Name.
func (b *Bidi[In, Out, Stream, Init]) Name() string { return b.desc.Name }

// Desc returns a descriptor of the action with resolved schema references.
// Returned schema and metadata maps are copies isolated from the action.
func (b *Bidi[In, Out, Stream, Init]) Desc() action.Desc {
	desc := *b.desc
	if b.schemas != nil {
		for _, p := range []*map[string]any{&desc.InputSchema, &desc.OutputSchema, &desc.StreamSchema, &desc.InitSchema} {
			if resolved, err := base.ResolveSchema(b.schemas, *p); err == nil {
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

// register registers the bidi action with r under its descriptor key so
// registry lookups satisfy [AnyBidi].
func (b *Bidi[In, Out, Stream, Init]) register(r base.ActionRegistrar) {
	if base.ShouldStripDynamicMarker(b.desc.Metadata, r) {
		b.desc.Metadata = base.WithoutDynamicMarker(b.desc.Metadata)
	}
	b.schemas = r
	r.RegisterAction(b.desc.Key, b)
}

func (b *Bidi[In, Out, Stream, Init]) schemaLookup(ctx context.Context) base.SchemaLookup {
	if b.schemas != nil {
		return b.schemas
	}
	return base.SchemaLookupKey.FromContext(ctx)
}

// Run executes the bidi action as a single one-shot call with the zero Init
// value.
func (b *Bidi[In, Out, Stream, Init]) Run(ctx context.Context, input In, cb action.StreamCallback[Stream]) (Out, error) {
	out, _, err := b.run(ctx, input, cb, b.oneShotFn(base.Zero[Init]()), nil)
	return out, err
}

// RunJSON runs the bidi action as a single one-shot call with JSON input and
// the zero Init value.
func (b *Bidi[In, Out, Stream, Init]) RunJSON(ctx context.Context, input json.RawMessage, cb action.StreamCallback[json.RawMessage]) (action.RunResult, error) {
	return b.runJSON(ctx, input, cb, b.oneShotFn(base.Zero[Init]()), nil)
}

func (b *Bidi[In, Out, Stream, Init]) run(ctx context.Context, input In, cb action.StreamCallback[Stream], fn action.StreamingFunc[In, Out, Stream], spanInit any) (Out, tracing.TraceInfo, error) {
	var trace tracing.TraceInfo
	out, err := tracing.RunInNewSpan(ctx, b.spanMetadata(ctx, spanInit), input,
		func(ctx context.Context, input In) (output Out, err error) {
			trace = tracing.SpanTraceInfo(ctx)

			start := time.Now()
			defer func() { recordActionMetrics(ctx, b.desc.Name, start, err) }()

			var inputSchema map[string]any
			inputSchema, err = base.ResolveSchema(b.schemaLookup(ctx), b.desc.InputSchema)
			if err != nil {
				return base.Zero[Out](), status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", b.desc.Key, err)
			}

			var outputSchema map[string]any
			outputSchema, err = b.resolveOutputSchema(ctx)
			if err != nil {
				return base.Zero[Out](), err
			}

			if err = base.ValidateValue(input, inputSchema); err != nil {
				return base.Zero[Out](), status.Errorf(status.ErrInvalidInput, "invalid input to action %q: %w", b.desc.Key, err)
			}

			output, err = fn(ctx, input, cb)
			if err != nil {
				return output, err
			}
			return output, b.validateOutput(output, outputSchema)
		},
	)
	return out, trace, err
}

func (b *Bidi[In, Out, Stream, Init]) runJSON(ctx context.Context, input json.RawMessage, cb action.StreamCallback[json.RawMessage], fn action.StreamingFunc[In, Out, Stream], spanInit any) (action.RunResult, error) {
	inputSchema, err := base.ResolveSchema(b.schemaLookup(ctx), b.desc.InputSchema)
	if err != nil {
		return action.RunResult{}, status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", b.desc.Key, err)
	}
	in, err := base.UnmarshalAndNormalize[In](input, inputSchema)
	if err != nil {
		return action.RunResult{}, status.Errorf(status.ErrInvalidInput, "invalid input to action %q: %w", b.desc.Key, err)
	}

	var scb action.StreamCallback[Stream]
	if cb != nil {
		scb = func(ctx context.Context, s Stream) error {
			bytes, err := json.Marshal(s)
			if err != nil {
				return err
			}
			return cb(ctx, bytes)
		}
	}

	out, trace, err := b.run(ctx, in, scb, fn, spanInit)
	res := action.RunResult{TraceID: trace.TraceID, SpanID: trace.SpanID}
	if err != nil {
		if !base.IsNil(out) {
			if bytes, merr := json.Marshal(out); merr != nil {
				logger.Error(ctx, "failed to marshal partial action output",
					"action", b.desc.Key, "error", merr)
			} else {
				res.Output = bytes
			}
		}
		return res, err
	}

	res.Output, err = json.Marshal(out)
	return res, err
}

func (b *Bidi[In, Out, Stream, Init]) spanMetadata(ctx context.Context, spanInit any) *tracing.SpanMetadata {
	sm := &tracing.SpanMetadata{
		Name:            b.desc.Name,
		Type:            "action",
		Subtype:         string(b.desc.Type),
		Init:            spanInit,
		Metadata:        make(map[string]string),
		TelemetryLabels: tracing.TelemetryLabelsFromContext(ctx),
	}
	if fc := base.FlowContextKey.FromContext(ctx); fc != nil && fc.FlowName != "" {
		sm.Metadata["flow:name"] = fc.FlowName
	}
	return sm
}

func (b *Bidi[In, Out, Stream, Init]) resolveOutputSchema(ctx context.Context) (map[string]any, error) {
	schema, err := base.ResolveSchema(b.schemaLookup(ctx), b.desc.OutputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "invalid output schema for action %q: %w", b.desc.Key, err)
	}
	return schema, nil
}

func (b *Bidi[In, Out, Stream, Init]) validateOutput(out Out, schema map[string]any) error {
	if b.desc.Type == action.TypeToolV2 {
		return nil
	}
	if err := base.ValidateValue(out, schema); err != nil {
		return status.Errorf(status.ErrInvalidOutput, "invalid output from action %q: %w", b.desc.Key, err)
	}
	return nil
}

func recordActionMetrics(ctx context.Context, name string, start time.Time, err error) {
	latency := time.Since(start)
	if err != nil {
		metrics.WriteActionFailure(ctx, name, latency, err)
	} else {
		metrics.WriteActionSuccess(ctx, name, latency)
	}
}

// oneShotFn adapts the bidi function into a single streaming call with the
// given init: the call's input becomes the only chunk on the input stream and
// outgoing chunks are forwarded to cb.
func (b *Bidi[In, Out, Stream, Init]) oneShotFn(init Init) action.StreamingFunc[In, Out, Stream] {
	return func(ctx context.Context, input In, cb action.StreamCallback[Stream]) (Out, error) {
		if err := b.validateInit(ctx, init); err != nil {
			return base.Zero[Out](), err
		}

		conn := newBidiConnection[In, Out, Stream](ctx)
		defer conn.cancel(nil)
		go conn.run(b.desc.Name, func(ctx context.Context) (Out, error) {
			return callBidiFn(ctx, b.desc.Name, b.bidiFn, init, conn.inputCh, conn.streamCh)
		})

		conn.inputCh <- input
		close(conn.inputCh)

		var cbErr error
		for chunk := range conn.streamCh {
			if cb == nil || cbErr != nil {
				continue
			}
			if err := cb(ctx, chunk); err != nil {
				cbErr = err
				conn.cancel(err)
			}
		}
		<-conn.doneCh
		if cbErr != nil {
			return base.Zero[Out](), cbErr
		}
		conn.mu.Lock()
		defer conn.mu.Unlock()
		return conn.output, conn.err
	}
}

func (b *Bidi[In, Out, Stream, Init]) spanInitValue(init Init) any {
	if base.IsUnitType[Init]() {
		return nil
	}
	return init
}

// RunBidi executes the bidi action as a single one-shot call with the
// given initial configuration: input is delivered as the only chunk on the
// input stream and outgoing chunks are forwarded to cb. Returns an error if
// init fails validation against the action's InitSchema.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func (b *Bidi[In, Out, Stream, Init]) RunBidi(ctx context.Context, init Init, input In, cb action.StreamCallback[Stream]) (Out, error) {
	out, _, err := b.run(ctx, input, cb, b.oneShotFn(init), b.spanInitValue(init))
	return out, err
}

// RunBidiJSON runs the bidi action as a single one-shot call: input is
// delivered as the only chunk on the input stream, outgoing chunks are
// forwarded to cb, and opts carries the session init. Returns an error if
// input is absent or init fails to decode or validate.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func (b *Bidi[In, Out, Stream, Init]) RunBidiJSON(ctx context.Context, input json.RawMessage, cb action.StreamCallback[json.RawMessage], opts *BidiJSONOptions) (action.RunResult, error) {
	if !base.HasJSONValue(input) {
		return action.RunResult{}, status.PublicErrorf(status.ErrInvalidArgument, "action %q requires input for a one-shot run; open a streaming session to defer input", b.desc.Key)
	}
	init, hasInit, err := b.decodeInit(ctx, opts)
	if err != nil {
		return action.RunResult{}, err
	}
	var spanInit any
	if hasInit {
		spanInit = init
	}
	return b.runJSON(ctx, input, cb, b.oneShotFn(init), spanInit)
}

// Connect starts a bidirectional streaming connection with the given
// initial configuration. For actions whose Init type is struct{} (no init),
// pass struct{}{}. Returns an error if init fails validation against the
// action's InitSchema.
// A trace span is created that remains open for the lifetime of the connection.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func (b *Bidi[In, Out, Stream, Init]) Connect(ctx context.Context, init Init) (*BidiConnection[In, Out, Stream], error) {
	if err := b.validateInit(ctx, init); err != nil {
		return nil, err
	}
	return b.startBidi(ctx, init, b.spanInitValue(init)), nil
}

// ConnectJSON starts a bidirectional streaming session using JSON-encoded
// messages. Returns an error if the init carried by opts fails to decode or
// validate.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func (b *Bidi[In, Out, Stream, Init]) ConnectJSON(ctx context.Context, opts *BidiJSONOptions) (BidiJSONConnection, error) {
	init, hasInit, err := b.decodeInit(ctx, opts)
	if err != nil {
		return nil, err
	}
	if err := b.validateInit(ctx, init); err != nil {
		return nil, err
	}
	inputSchema, err := base.ResolveSchema(b.schemaLookup(ctx), b.desc.InputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", b.desc.Key, err)
	}
	compiledInput, err := base.CompileSchema(inputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", b.desc.Key, err)
	}
	var spanInit any
	if hasInit {
		spanInit = init
	}
	conn := b.startBidi(ctx, init, spanInit)
	return &bidiJSONConn[In, Out, Stream]{
		conn:          conn,
		key:           b.desc.Key,
		inputSchema:   inputSchema,
		compiledInput: compiledInput,
	}, nil
}

func (b *Bidi[In, Out, Stream, Init]) decodeInit(ctx context.Context, opts *BidiJSONOptions) (Init, bool, error) {
	var init Init
	if opts == nil || !base.HasJSONValue(opts.Init) {
		return init, false, nil
	}
	schema, err := base.ResolveSchema(b.schemaLookup(ctx), b.desc.InitSchema)
	if err != nil {
		return init, false, status.Errorf(status.ErrInvalidSchema, "invalid init schema for action %q: %w", b.desc.Key, err)
	}
	init, err = base.UnmarshalAndNormalize[Init](opts.Init, schema)
	if err != nil {
		return init, false, status.Errorf(status.ErrInvalidInput, "invalid init for action %q: %w", b.desc.Key, err)
	}
	return init, true, nil
}

func (b *Bidi[In, Out, Stream, Init]) validateInit(ctx context.Context, init Init) error {
	if b.desc.InitSchema == nil {
		return nil
	}
	if base.IsNil(init) {
		return nil
	}
	schema, err := base.ResolveSchema(b.schemaLookup(ctx), b.desc.InitSchema)
	if err != nil {
		return status.Errorf(status.ErrInvalidSchema, "invalid init schema for action %q: %w", b.desc.Key, err)
	}
	if err := base.ValidateValue(init, schema); err != nil {
		return status.Errorf(status.ErrInvalidInput, "invalid init for action %q: %w", b.desc.Key, err)
	}
	return nil
}

func (b *Bidi[In, Out, Stream, Init]) startBidi(ctx context.Context, init Init, spanInit any) *BidiConnection[In, Out, Stream] {
	conn := newBidiConnection[In, Out, Stream](ctx)
	spanMetadata := b.spanMetadata(ctx, spanInit)

	go conn.run(b.desc.Name, func(ctx context.Context) (Out, error) {
		return tracing.RunInNewSpan(ctx, spanMetadata, nil,
			func(ctx context.Context, _ any) (out Out, err error) {
				start := time.Now()
				defer func() { recordActionMetrics(ctx, b.desc.Name, start, err) }()
				out, err = callBidiFn(ctx, b.desc.Name, b.bidiFn, init, conn.inputCh, conn.streamCh)
				if err != nil {
					return out, err
				}
				outputSchema, err := b.resolveOutputSchema(ctx)
				if err != nil {
					return out, err
				}
				return out, b.validateOutput(out, outputSchema)
			},
		)
	})

	return conn
}

func callBidiFn[In, Out, Stream, Init any](
	ctx context.Context,
	name string,
	fn BidiFunc[In, Out, Stream, Init],
	init Init,
	inCh <-chan In,
	outCh chan<- Stream,
) (out Out, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = status.Errorf(status.ErrPanic, "panic in bidi action %q: %v", name, r)
		}
	}()
	return fn(ctx, init, inCh, outCh)
}

// BidiConnection represents an active bidirectional streaming session.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type BidiConnection[In, Out, Stream any] struct {
	inputCh  chan In
	streamCh chan Stream
	doneCh   chan struct{}
	output   Out
	err      error
	ctx      context.Context
	cancelFn context.CancelCauseFunc
	abortErr error
	mu       sync.Mutex
	closed   bool
}

func newBidiConnection[In, Out, Stream any](ctx context.Context) *BidiConnection[In, Out, Stream] {
	ctx, cancel := context.WithCancelCause(ctx)
	return &BidiConnection[In, Out, Stream]{
		inputCh:  make(chan In, 1),
		streamCh: make(chan Stream, 1),
		doneCh:   make(chan struct{}),
		ctx:      ctx,
		cancelFn: cancel,
	}
}

func (c *BidiConnection[In, Out, Stream]) cancel(err error) {
	if err != nil && !errors.Is(err, context.Canceled) {
		c.mu.Lock()
		if c.abortErr == nil {
			c.abortErr = err
		}
		c.mu.Unlock()
	}
	c.cancelFn(err)
}

func (c *BidiConnection[In, Out, Stream]) ctxErr() error {
	if cause := context.Cause(c.ctx); cause != nil {
		return cause
	}
	return c.ctx.Err()
}

func (c *BidiConnection[In, Out, Stream]) run(name string, fn func(context.Context) (Out, error)) {
	defer c.cancel(nil)
	defer close(c.doneCh)
	closingStream := false
	defer func() {
		if r := recover(); r != nil {
			c.mu.Lock()
			if c.err == nil {
				if closingStream {
					c.err = status.Errorf(status.ErrInternal, "bidi action %q closed its output channel; the framework owns closing it", name)
				} else {
					c.err = status.Errorf(status.ErrPanic, "panic in bidi session %q: %v", name, r)
				}
			}
			c.mu.Unlock()
		}
	}()
	defer func() {
		closingStream = true
		close(c.streamCh)
		closingStream = false
	}()
	output, err := fn(c.ctx)
	c.mu.Lock()
	if c.abortErr != nil && (err == nil || errors.Is(err, context.Canceled)) {
		err = c.abortErr
	}
	c.output = output
	c.err = err
	c.mu.Unlock()
}

// ErrConnectionClosed indicates a Send on a connection whose input side
// was closed with [BidiConnection.Close]. Test with [errors.Is].
var ErrConnectionClosed = status.ErrFailedPrecondition.Subtype("connection is closed")

// ErrActionCompleted indicates a Send on a connection whose action has
// already returned. Test with [errors.Is]; the action's result is
// available via [BidiConnection.Output].
var ErrActionCompleted = status.ErrFailedPrecondition.Subtype("action has completed")

// Send sends an input message to the bidi action.
func (c *BidiConnection[In, Out, Stream]) Send(input In) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = status.Errorf(ErrConnectionClosed, "connection is closed")
		}
	}()

	select {
	case <-c.doneCh:
		return status.Errorf(ErrActionCompleted, "action has completed")
	default:
	}
	select {
	case <-c.ctx.Done():
		return c.completedOrCtxErr()
	default:
	}

	select {
	case c.inputCh <- input:
		return nil
	case <-c.ctx.Done():
		return c.completedOrCtxErr()
	case <-c.doneCh:
		return status.Errorf(ErrActionCompleted, "action has completed")
	}
}

func (c *BidiConnection[In, Out, Stream]) completedOrCtxErr() error {
	select {
	case <-c.doneCh:
		return status.Errorf(ErrActionCompleted, "action has completed")
	default:
	}
	return c.ctxErr()
}

// Close signals that no more inputs will be sent.
func (c *BidiConnection[In, Out, Stream]) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	close(c.inputCh)
	return nil
}

// Receive returns an iterator for receiving streamed response chunks.
func (c *BidiConnection[In, Out, Stream]) Receive() iter.Seq2[Stream, error] {
	return func(yield func(Stream, error) bool) {
		for {
			select {
			case chunk, ok := <-c.streamCh:
				if !ok {
					return
				}
				if !yield(chunk, nil) {
					return
				}
			case <-c.ctx.Done():
				for {
					select {
					case chunk, ok := <-c.streamCh:
						if !ok {
							return
						}
						if !yield(chunk, nil) {
							return
						}
					default:
						var zero Stream
						yield(zero, c.ctxErr())
						return
					}
				}
			}
		}
	}
}

// Output returns the final output after the action completes.
func (c *BidiConnection[In, Out, Stream]) Output() (Out, error) {
	select {
	case <-c.doneCh:
	case <-c.ctx.Done():
		select {
		case <-c.doneCh:
		default:
			var zero Out
			return zero, c.ctxErr()
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.output, c.err
}

// Cancel aborts the session by cancelling the connection's context.
func (c *BidiConnection[In, Out, Stream]) Cancel() {
	c.cancel(nil)
}

// Done returns a channel that is closed when the connection completes.
func (c *BidiConnection[In, Out, Stream]) Done() <-chan struct{} {
	return c.doneCh
}

type bidiJSONConn[In, Out, Stream any] struct {
	conn          *BidiConnection[In, Out, Stream]
	key           string
	inputSchema   map[string]any
	compiledInput *base.CompiledSchema
}

func (b *bidiJSONConn[In, Out, Stream]) Send(chunk json.RawMessage) error {
	in, err := base.UnmarshalAndNormalizeWith[In](chunk, b.inputSchema, b.compiledInput)
	if err == nil && len(chunk) == 0 {
		err = b.compiledInput.ValidateValue(in)
	}
	if err != nil {
		err = status.Errorf(status.ErrInvalidArgument, "invalid stream chunk for action %q: %w", b.key, err)
		b.conn.cancel(err)
		return err
	}
	return b.conn.Send(in)
}

func (b *bidiJSONConn[In, Out, Stream]) Close() error {
	return b.conn.Close()
}

func (b *bidiJSONConn[In, Out, Stream]) Receive() iter.Seq2[json.RawMessage, error] {
	return func(yield func(json.RawMessage, error) bool) {
		for chunk, err := range b.conn.Receive() {
			if err != nil {
				yield(nil, err)
				return
			}
			bytes, mErr := json.Marshal(chunk)
			if mErr != nil {
				b.conn.cancel(mErr)
				yield(nil, mErr)
				return
			}
			if !yield(bytes, nil) {
				return
			}
		}
	}
}

func (b *bidiJSONConn[In, Out, Stream]) Output() (json.RawMessage, error) {
	out, err := b.conn.Output()
	if err != nil {
		return nil, err
	}
	return json.Marshal(out)
}

var (
	_ action.Any = (*Bidi[struct{}, struct{}, struct{}, struct{}])(nil)
	_ AnyBidi    = (*Bidi[struct{}, struct{}, struct{}, struct{}])(nil)
)
