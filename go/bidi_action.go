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

package genkit

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"maps"
	"sync"
	"time"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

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
// action, used by both the one-shot [AnyBidiAction.RunBidiJSON] and the
// streaming [AnyBidiAction.ConnectJSON]. It is the JSON counterpart of the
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

// AnyBidiAction is implemented by actions that support bidirectional streaming.
// Non-bidi actions do not implement this interface; callers may detect bidi
// support with a type assertion. The descriptor's "bidi" metadata carries the
// same signal for tooling that only sees serialized descriptors.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type AnyBidiAction interface {
	AnyAction
	// RunBidiJSON runs the bidi action as a single one-shot call: input is
	// delivered as the only chunk on the input stream, outgoing chunks are
	// forwarded to cb, and opts carries the session init. Input is required;
	// only a streaming session can defer it past startup.
	RunBidiJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error, opts *BidiJSONOptions) (RunResult, error)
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

// A BidiAction is a named, observable bidirectional streaming operation. It
// receives an initial configuration of type Init when a session starts, then
// consumes a stream of In messages while producing a stream of Stream chunks,
// and finishes with a final output of type Out.
//
// BidiAction embeds [Action], so it can also be invoked through the regular
// unary surface (Run, RunJSON): the input is delivered as a single chunk on
// the input stream with the zero Init value. Use [BidiAction.RunBidi] or
// [BidiAction.RunBidiJSON] for one-shot calls that supply init.
//
// For plugin and framework extensions.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type BidiAction[In, Out, Stream, Init any] struct {
	regBinder
	*Action[In, Out, Stream]
	bidiFn BidiFunc[In, Out, Stream, Init]
}

// BidiActionOptions configures the optional attributes of a [BidiAction]. It
// is [ActionOptions] plus the init schema slot. A nil options value is valid:
// schemas are inferred from the action's type parameters and the descriptor
// carries no metadata.
//
// Experimental: bidirectional streaming is experimental and subject to change.
type BidiActionOptions struct {
	Description  string         // Human-readable description of the action. Metadata["description"] is used if empty; see [ActionOptions].
	Metadata     map[string]any // Arbitrary key-value data attached to the action descriptor.
	InputSchema  map[string]any // JSON schema for messages streamed into the action. Inferred from In if nil.
	OutputSchema map[string]any // JSON schema for the action's final output. Inferred from Out if nil.
	StreamSchema map[string]any // JSON schema for outgoing streamed chunks. Inferred from Stream if nil.
	InitSchema   map[string]any // JSON schema for the session's initial configuration. Inferred from Init if nil.
}

// NewBidiAction creates a new bidirectional streaming [BidiAction]
// without registering it.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func NewBidiAction[In, Out, Stream, Init any](
	atype ActionType,
	name string,
	opts *BidiActionOptions,
	fn BidiFunc[In, Out, Stream, Init],
) *BidiAction[In, Out, Stream, Init] {
	if opts == nil {
		opts = &BidiActionOptions{}
	}

	metadata := make(map[string]any, len(opts.Metadata)+1)
	maps.Copy(metadata, opts.Metadata)
	metadata["bidi"] = true

	b := &BidiAction[In, Out, Stream, Init]{
		Action: newAction[In, Out, Stream](atype, name, &ActionOptions{
			Description:  opts.Description,
			Metadata:     metadata,
			InputSchema:  opts.InputSchema,
			OutputSchema: opts.OutputSchema,
			StreamSchema: opts.StreamSchema,
		}),
		bidiFn: fn,
	}
	b.regBinder = base.NewRegisterBinder(b, func(g any) { b.register(g.(*Genkit).reg) })
	// The embedded action's fn backs the promoted unary surface (Run,
	// RunJSON): a one-shot session with the zero Init value.
	b.Action.fn = b.oneShotFn(base.Zero[Init]())
	b.desc.InitSchema = schemaFor[Init](opts.InitSchema, true)

	return b
}

// register registers the bidi action with the given registry. It overrides
// the embedded Action's register so that the registry holds the BidiAction
// itself; registry lookups must satisfy [AnyBidiAction].
func (b *BidiAction[In, Out, Stream, Init]) register(r *registry) {
	// See Action.register: the "dynamic" marker is dropped on
	// definition-time registration only, into a fresh map.
	if shouldStripDynamicMarker(b.desc.Metadata, r) {
		b.desc.Metadata = withoutDynamicMarker(b.desc.Metadata)
	}
	b.Action.registry = r
	r.registerAction(b.desc.Key, b)
}

// oneShotFn adapts the bidi function into a single streaming call with the
// given init: the call's input becomes the only chunk on the input stream and
// outgoing chunks are forwarded to cb. The call's span and metrics come from
// the unary path (run), so unlike startBidi the connection runs
// the function bare. Init is validated inside the call so that validation
// failures are recorded on the action's trace span, like input validation
// failures.
func (b *BidiAction[In, Out, Stream, Init]) oneShotFn(init Init) StreamingActionFunc[In, Out, Stream] {
	return func(ctx context.Context, input In, cb StreamCallback[Stream]) (Out, error) {
		if err := b.validateInit(init); err != nil {
			return base.Zero[Out](), err
		}

		conn := newBidiConnection[In, Out, Stream](ctx)
		// Released on every exit path, including a panicking callback below:
		// an unwinding panic must not strand the function goroutine blocked
		// on a stream write with no consumer. A cause recorded earlier (cb
		// error) wins; the first cancel is sticky.
		defer conn.cancel(nil)
		go conn.run(b.desc.Name, func(ctx context.Context) (Out, error) {
			return callBidiFn(ctx, b.desc.Name, b.bidiFn, init, conn.inputCh, conn.streamCh)
		})

		// inputCh is buffered, so delivering the single input cannot block.
		conn.inputCh <- input
		close(conn.inputCh)

		// Drain the stream until the function returns so its goroutine is
		// never blocked on a stream write, even after a callback failure
		// cancels the function's context.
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

// spanInitValue returns the value to record as the span's genkit:init
// attribute, or nil when Init is the no-init sentinel.
func (b *BidiAction[In, Out, Stream, Init]) spanInitValue(init Init) any {
	if isUnitType[Init]() {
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
func (b *BidiAction[In, Out, Stream, Init]) RunBidi(ctx context.Context, init Init, input In, cb StreamCallback[Stream]) (Out, error) {
	out, _, err := b.Action.run(ctx, input, cb, b.oneShotFn(init), b.spanInitValue(init))
	return out, err
}

// RunBidiJSON runs the bidi action as a single one-shot call: input is
// delivered as the only chunk on the input stream, outgoing chunks are
// forwarded to cb, and opts carries the session init. Returns an error if
// input is absent or init fails to decode or validate.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func (b *BidiAction[In, Out, Stream, Init]) RunBidiJSON(ctx context.Context, input json.RawMessage, cb StreamCallback[json.RawMessage], opts *BidiJSONOptions) (RunResult, error) {
	// A one-shot run with no input would start the function and run zero
	// turns, so reject it with a clearer message than the schema failure
	// it would otherwise hit (JSON null never satisfies an object input
	// schema). Deferring input past startup is a streaming session
	// capability; see ConnectJSON.
	if !base.HasJSONValue(input) {
		return RunResult{}, status.PublicErrorf(status.ErrInvalidArgument, "action %q requires input for a one-shot run; open a streaming session to defer input", b.desc.Key)
	}
	init, hasInit, err := b.decodeInit(opts)
	if err != nil {
		return RunResult{}, err
	}
	var spanInit any
	if hasInit {
		spanInit = init
	}
	return b.Action.runJSON(ctx, input, cb, b.oneShotFn(init), spanInit)
}

// Connect starts a bidirectional streaming connection with the given
// initial configuration. For actions whose Init type is struct{} (no init),
// pass struct{}{}. Returns an error if init fails validation against the
// action's InitSchema.
// A trace span is created that remains open for the lifetime of the connection.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func (b *BidiAction[In, Out, Stream, Init]) Connect(ctx context.Context, init Init) (*BidiConnection[In, Out, Stream], error) {
	if err := b.validateInit(init); err != nil {
		return nil, err
	}
	return b.startBidi(ctx, init, b.spanInitValue(init)), nil
}

// ConnectJSON starts a bidirectional streaming session using JSON-encoded
// messages. Returns an error if the init carried by opts fails to decode or
// validate.
//
// Experimental: bidirectional streaming is experimental and subject to change.
func (b *BidiAction[In, Out, Stream, Init]) ConnectJSON(ctx context.Context, opts *BidiJSONOptions) (BidiJSONConnection, error) {
	init, hasInit, err := b.decodeInit(opts)
	if err != nil {
		return nil, err
	}
	if err := b.validateInit(init); err != nil {
		return nil, err
	}
	inputSchema, err := resolveSchema(b.registry, b.desc.InputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", b.desc.Key, err)
	}
	// Compiled once per session: Send validates every inbound chunk, and
	// recompiling the schema per chunk would dominate the streaming hot path.
	compiledInput, err := base.CompileSchema(inputSchema)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidSchema, "invalid input schema for action %q: %w", b.desc.Key, err)
	}
	// Like RunBidiJSON, record init on the span only when the client actually
	// supplied one; the zero value from an absent init is not meaningful.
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

// decodeInit decodes the JSON init payload from opts into the action's Init
// type through the same validate-and-normalize pipeline the unary input path
// uses (base.UnmarshalAndNormalize against the resolved schema): the raw
// payload is validated before it is unmarshaled, and JSON values are normalized
// to the schema (e.g. number widening) exactly as input chunks are. Validating
// the raw payload is what rejects a field the InitSchema does not declare;
// decoding straight into a struct Init would drop it silently, leaving the
// typed-value validateInit that follows nothing to catch (by then the unknown
// field is already gone).
//
// Returns hasInit=false when opts is nil or the payload is empty or JSON null,
// so transports can pass the request's init field through unconditionally. An
// action with no InitSchema (e.g. a struct{} Init) resolves to a nil schema,
// which UnmarshalAndNormalize accepts and normalizes structurally, matching the
// input path's handling of a schemaless action.
func (b *BidiAction[In, Out, Stream, Init]) decodeInit(opts *BidiJSONOptions) (Init, bool, error) {
	var init Init
	if opts == nil || !base.HasJSONValue(opts.Init) {
		return init, false, nil
	}
	schema, err := resolveSchema(b.registry, b.desc.InitSchema)
	if err != nil {
		return init, false, status.Errorf(status.ErrInvalidSchema, "invalid init schema for action %q: %w", b.desc.Key, err)
	}
	init, err = base.UnmarshalAndNormalize[Init](opts.Init, schema)
	if err != nil {
		return init, false, status.Errorf(status.ErrInvalidInput, "invalid init for action %q: %w", b.desc.Key, err)
	}
	return init, true, nil
}

// validateInit checks an init value against the action's InitSchema (if any),
// resolving schema $refs through the registry first. Validation runs whenever
// InitSchema is present, even for the zero init value, so a struct Init with
// required fields surfaces as INVALID_ARGUMENT rather than silently
// defaulting. A nil init carries no value to validate and is skipped: it is
// the zero value of a pointer Init type, produced whenever the action runs
// without init (the unary surface, a JSON transport request with no init
// field), and would otherwise always fail the inferred object schema as JSON
// null. The action function receives the nil and applies its defaults.
func (b *BidiAction[In, Out, Stream, Init]) validateInit(init Init) error {
	if b.desc.InitSchema == nil {
		return nil
	}
	if isNilValue(init) {
		return nil
	}
	schema, err := resolveSchema(b.registry, b.desc.InitSchema)
	if err != nil {
		return status.Errorf(status.ErrInvalidSchema, "invalid init schema for action %q: %w", b.desc.Key, err)
	}
	if err := base.ValidateValue(init, schema); err != nil {
		return status.Errorf(status.ErrInvalidInput, "invalid init for action %q: %w", b.desc.Key, err)
	}
	return nil
}

// startBidi launches the bidi function in a goroutine with the given initial
// configuration and returns a live connection for sending/receiving chunks.
// The session gets its own span (open for the connection's lifetime) and
// metrics, unlike the one-shot path, which gets both from run.
// spanInit, when non-nil, is recorded as the span's genkit:init attribute.
func (b *BidiAction[In, Out, Stream, Init]) startBidi(ctx context.Context, init Init, spanInit any) *BidiConnection[In, Out, Stream] {
	conn := newBidiConnection[In, Out, Stream](ctx)

	// Init is recorded as its own span attribute (genkit:init), not as the
	// span input: the input slot describes per-call input, which a bidi
	// session receives incrementally over the connection.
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
				// Mirror the unary path: the final output is validated
				// against the action's OutputSchema.
				outputSchema, err := b.resolveOutputSchema()
				if err != nil {
					return out, err
				}
				return out, b.validateOutput(out, outputSchema)
			},
		)
	})

	return conn
}

// callBidiFn invokes the bidi function, converting a panic into an INTERNAL
// error. The function runs in a framework-owned goroutine, so an unrecovered
// panic would crash the process rather than fail the session.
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
// The connection applies backpressure: the action blocks writing a chunk
// until the consumer reads earlier ones, so a session that streams more than
// one chunk requires the caller to drain [BidiConnection.Receive] before (or
// concurrently with) waiting on [BidiConnection.Output].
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
	abortErr error // guarded by mu: why the framework poisoned the session; see cancel
	mu       sync.Mutex
	closed   bool
}

// newBidiConnection creates an idle connection whose context derives from ctx.
// The caller must start exactly one [BidiConnection.run] goroutine to operate
// it. The context carries a cancel cause so that an abort reason recorded by
// [BidiConnection.cancel] (e.g. an invalid inbound chunk poisoning the
// session) reaches a function selecting on the context, rather than flattening
// to context.Canceled.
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

// cancel aborts the session, cancelling the action's context. A non-nil err
// records why the framework poisoned this connection (an invalid inbound
// chunk, a failed stream marshal, a callback error), which makes it the
// session's terminal error; the first one recorded wins, as with the context's
// own cause. The reason is recorded here rather than read back off the
// connection context, whose cause the caller's own cancellation also sets; see
// [BidiConnection.run].
//
// A reason must say what failed. Aborting without one (teardown,
// [BidiConnection.Cancel]) passes nil, and a bare context.Canceled is the same
// statement: it says only that someone stopped waiting, so it cancels the
// context without becoming the session's error.
//
// Recording happens before the context is cancelled, and must stay that way:
// cancelling first would let the action wake, return, and settle in run
// against an abort reason this call has not stored yet, losing it.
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

// ctxErr returns the reason the connection's context was cancelled, preferring
// the recorded cause over the bare context error. Only meaningful once the
// context is done.
func (c *BidiConnection[In, Out, Stream]) ctxErr() error {
	if cause := context.Cause(c.ctx); cause != nil {
		return cause
	}
	return c.ctx.Err()
}

// run executes fn, which reads c.inputCh and writes c.streamCh, then records
// its result and settles the connection. It must be called exactly once, in
// its own goroutine. fn receives the connection's context and must honor its
// cancellation; convert panics inside fn with callBidiFn.
func (c *BidiConnection[In, Out, Stream]) run(name string, fn func(context.Context) (Out, error)) {
	// Deferred calls run in reverse order: the stream channel closes first,
	// then doneCh signals completion, then the connection context is
	// released. Receive/Output rely on this ordering to prefer delivering
	// results over reporting cancellation.
	defer c.cancel(nil)
	defer close(c.doneCh)
	closingStream := false
	defer func() {
		if r := recover(); r != nil {
			c.mu.Lock()
			if c.err == nil {
				if closingStream {
					// The close below panicked: the action closed the output
					// channel itself, which the framework owns.
					c.err = status.Errorf(status.ErrInternal, "bidi action %q closed its output channel; the framework owns closing it", name)
				} else {
					// A panic escaped fn's own wrapping (span, schema
					// resolution, metrics); report it as what it is rather
					// than misattributing it to the channel close.
					c.err = status.Errorf(status.ErrPanic, "panic in bidi session %q: %v", name, r)
				}
			}
			c.mu.Unlock()
		}
	}()
	defer func() {
		// closingStream brackets the close so the recover above can tell a
		// double-close panic apart from one unwinding out of fn.
		closingStream = true
		close(c.streamCh)
		closingStream = false
	}()
	output, err := fn(c.ctx)
	c.mu.Lock()
	// An abort recorded a cause (invalid inbound chunk, failed stream
	// marshal, callback error): that cause is the session's terminal error.
	// It overrides a nil error from a function that never observed the
	// cancellation and the bare Canceled it unwound with, but not a distinct
	// error the function chose to report.
	//
	// Only a recorded abort qualifies. A cause that reached the connection
	// through the caller's context (a deadline, a custom cancel cause) says
	// the caller stopped waiting, not that this session failed: a function
	// that committed its result anyway must return it. Discarding the result
	// would strand work the caller can no longer reach, such as the snapshot
	// ID a detached agent invocation returns for background work that is
	// already running.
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

// Send sends an input message to the bidi action. It blocks until the action
// reads the message (backpressure), the connection is cancelled, or the
// action completes. It fails with an error matching [ErrConnectionClosed]
// after [BidiConnection.Close], with one matching [ErrActionCompleted] once
// the action has returned, or with the context's error if the connection's
// context is cancelled. Typed inputs are not re-validated against the
// action's InputSchema; the JSON transport path is.
func (c *BidiConnection[In, Out, Stream]) Send(input In) (err error) {
	// Close may close inputCh concurrently with this send; sending on a
	// closed channel panics, and the recover converts that into the same
	// "connection is closed" error a pre-checked Send would return.
	defer func() {
		if r := recover(); r != nil {
			err = status.Errorf(ErrConnectionClosed, "connection is closed")
		}
	}()

	// A completed or aborted connection must fail deterministically: in the
	// blocking select below all arms can be ready at once (inputCh keeps a
	// free buffer slot once the action exits) and the runtime picks one at
	// random, which would let a post-completion Send "succeed" into a
	// channel nothing reads. Like Output, completion is preferred over
	// cancellation.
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

// completedOrCtxErr reports the reason a send cannot proceed, preferring
// completion over cancellation the way [BidiConnection.Output] and
// [BidiConnection.Receive] do. Completion closes doneCh and then releases the
// connection context, so a context that reads as done may already be the
// action's own teardown rather than an abort: a teardown landing between the
// checks above, or racing the blocking select, must still surface as
// [ErrActionCompleted] so the caller goes to Output for the real result
// instead of reporting a cancellation that never happened.
func (c *BidiConnection[In, Out, Stream]) completedOrCtxErr() error {
	select {
	case <-c.doneCh:
		return status.Errorf(ErrActionCompleted, "action has completed")
	default:
	}
	return c.ctxErr()
}

// Close signals that no more inputs will be sent. It does not terminate
// the session: the action keeps running until it returns on its own,
// typically after observing the closed input stream. To abort the session
// and the work behind it, use [BidiConnection.Cancel].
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
// The iterator completes when the action finishes.
//
// Breaking out of the loop stops consumption but does not abort the session:
// the action keeps running and later chunks remain subject to backpressure
// until Receive is iterated again or the session ends. Use
// [BidiConnection.Cancel] to abort the session. Chunks are delivered to a
// single consumer; concurrent Receive iterations split the stream between
// them.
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
				// Completion closes the stream channel before releasing the
				// connection context, so prefer delivering chunks (and the
				// clean end of stream) over reporting cancellation.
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
// Blocks until done or context cancelled. If the action streams more than
// one chunk, [BidiConnection.Receive] must be drained for the action to
// finish; see the BidiConnection doc.
func (c *BidiConnection[In, Out, Stream]) Output() (Out, error) {
	select {
	case <-c.doneCh:
	case <-c.ctx.Done():
		// Completion closes doneCh before releasing the connection context,
		// but both may be ready when this select runs; prefer the result.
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

// Cancel aborts the session by cancelling the connection's context: the
// action's context is cancelled and blocked Sends unblock. Output reports the
// cancellation only while the action is still running; once it has returned,
// Output reports its result, including from an action that ignored the cancel
// and finished anyway. Safe to call multiple times and after completion.
func (c *BidiConnection[In, Out, Stream]) Cancel() {
	c.cancel(nil)
}

// Done returns a channel that is closed when the connection completes.
func (c *BidiConnection[In, Out, Stream]) Done() <-chan struct{} {
	return c.doneCh
}

// bidiJSONConn adapts a typed BidiConnection to the JSON-encoded
// BidiJSONConnection interface.
type bidiJSONConn[In, Out, Stream any] struct {
	conn          *BidiConnection[In, Out, Stream]
	key           string               // action key, for error messages
	inputSchema   map[string]any       // resolved InputSchema, used for chunk normalization
	compiledInput *base.CompiledSchema // inputSchema compiled once; every inbound chunk validates against it
}

func (b *bidiJSONConn[In, Out, Stream]) Send(chunk json.RawMessage) error {
	// Mirrors the unary RunJSON path: normalize and validate every inbound
	// chunk against the action's input schema, since JSON transports carry
	// untrusted payloads. An explicit JSON null is validated like any other
	// payload.
	in, err := base.UnmarshalAndNormalizeWith[In](chunk, b.inputSchema, b.compiledInput)
	if err == nil && len(chunk) == 0 {
		// UnmarshalAndNormalizeWith skips validation entirely for empty
		// input; validate the zero value it produced so an absent chunk
		// payload cannot bypass a schema the zero value does not satisfy,
		// mirroring the unary path, which validates the decoded value.
		err = b.compiledInput.ValidateValue(in)
	}
	if err != nil {
		// An invalid chunk fails the session (matching the JS runtime and
		// the one-shot path, where invalid input fails the call): the error
		// poisons the connection as its cancel cause so Output reports it,
		// and is also returned for the transport to log or relay.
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
				// Later chunks of the same type would fail the same way,
				// leaving the session running with no consumer; abort it
				// with the marshal error as the cause so Output reports it.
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
	_ AnyAction     = (*BidiAction[struct{}, struct{}, struct{}, struct{}])(nil)
	_ AnyBidiAction = (*BidiAction[struct{}, struct{}, struct{}, struct{}])(nil)
)
