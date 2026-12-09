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

package genkithttp

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"

	genkit "github.com/genkit-ai/genkit-go/v2"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/internal/wire"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// durableWriteBufferSize bounds how many chunks can queue for async
// persistence before applying backpressure to the running action.
const durableWriteBufferSize = 64

// Handler serves a Genkit [genkit.AnyAction] over the Genkit HTTP wire protocol.
// Construct one with [NewHandler]. It implements [http.Handler].
type Handler struct {
	action genkit.AnyAction
	key    string
	cfg    handlerConfig

	detachedMu    sync.Mutex
	detachedCount int
	detachedIdle  chan struct{}
}

// NewHandler returns a [*Handler] that serves the action a (a flow, prompt,
// model, agent, or any other action) over the Genkit HTTP wire protocol: a
// POST with a {"data": ...} JSON body gets a {"result": ...} JSON response, or
// an SSE stream when the client asks for one. It panics if a is nil or an
// option is invalid.
//
// Mount it on any router at the path of your choice:
//
//	mux.Handle("POST /story", genkithttp.NewHandler(storyFlow))
func NewHandler(a genkit.AnyAction, opts ...HandlerOption) *Handler {
	if isNil(a) {
		panic("genkithttp.NewHandler: action is nil")
	}
	cfg := defaultHandlerConfig()
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt.applyHandler(&cfg); err != nil {
			panic(fmt.Errorf("genkithttp.NewHandler: %w", err))
		}
	}
	return &Handler{
		action: a,
		key:    a.Desc().Key,
		cfg:    cfg,
	}
}

// Action returns the Genkit action served by h.
func (h *Handler) Action() genkit.AnyAction {
	return h.action
}

// Shutdown waits for any detached durable-streaming runs started by h to
// finish and record their terminal state, or returns ctx.Err() if ctx expires
// first. Call it after [http.Server.Shutdown] so detached background runs do
// not get cut off when the process exits. When no detached runs are active,
// Shutdown returns nil immediately.
func (h *Handler) Shutdown(ctx context.Context) error {
	h.detachedMu.Lock()
	if h.detachedCount == 0 {
		h.detachedMu.Unlock()
		return nil
	}
	idle := h.detachedIdle
	h.detachedMu.Unlock()

	select {
	case <-idle:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (h *Handler) trackDetached() func() {
	h.detachedMu.Lock()
	if h.detachedCount == 0 {
		h.detachedIdle = make(chan struct{})
	}
	h.detachedCount++
	h.detachedMu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			h.detachedMu.Lock()
			h.detachedCount--
			if h.detachedCount == 0 {
				close(h.detachedIdle)
			}
			h.detachedMu.Unlock()
		})
	}
}

// scopedStreamID isolates durable stream storage keys per action so one
// StreamManager shared across multiple handlers cannot replay another action's
// stream. The prefix is hex-encoded so the key contains no "/" characters and
// stays safe for stores such as Firestore.
func (h *Handler) scopedStreamID(streamID string) string {
	sum := sha256.Sum256([]byte(h.key))
	return hex.EncodeToString(sum[:8]) + "-" + streamID
}

// isNil reports whether a is nil, including a typed nil pointer in the
// interface.
func isNil(a genkit.AnyAction) bool {
	if a == nil {
		return true
	}
	v := reflect.ValueOf(a)
	return v.Kind() == reflect.Pointer && v.IsNil()
}

// extractTraceContext attaches an incoming W3C traceparent/tracestate context
// to r.Context() when no middleware (such as otelhttp) has already extracted
// a valid span context.
func extractTraceContext(r *http.Request) context.Context {
	ctx := r.Context()
	if trace.SpanContextFromContext(ctx).IsValid() {
		return ctx
	}
	carrier := propagation.HeaderCarrier(r.Header)
	if extracted := otel.GetTextMapPropagator().Extract(ctx, carrier); trace.SpanContextFromContext(extracted).IsValid() {
		return extracted
	}
	return propagation.TraceContext{}.Extract(ctx, carrier)
}

func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	ctx := extractTraceContext(r)
	if ctx != r.Context() {
		r = r.WithContext(ctx)
	}

	start := time.Now()
	logger.Debug(ctx, "request started", "method", r.Method, "path", r.URL.Path)

	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		err := &httpStatusError{
			httpCode: http.StatusMethodNotAllowed,
			err:      status.PublicErrorf(status.ErrInvalidArgument, "method %s not allowed", r.Method),
		}
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}

	stream, err := wantsStream(r)
	if err != nil {
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}

	// Handle reconnects to an existing durable stream before decoding a request
	// body, since reconnect requests may omit or send an empty body.
	if streamID := r.Header.Get(wire.HeaderStreamID); streamID != "" {
		if h.cfg.streamManager == nil {
			h.handlePreStreamError(ctx, w, r,
				status.PublicErrorf(status.ErrUnimplemented, "durable streaming is not enabled for this handler"),
				start)
			return
		}
		if !stream {
			h.handlePreStreamError(ctx, w, r,
				status.PublicErrorf(status.ErrInvalidArgument, "%s requires a streaming request", wire.HeaderStreamID),
				start)
			return
		}
		h.subscribeToStream(ctx, w, r, streamID, start)
		return
	}

	body, err := decodeRequest(w, r, h.cfg.maxBodyBytes)
	if err != nil {
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}

	// Reject init on non-bidi actions before committing SSE headers so the
	// client receives an HTTP 400 rather than a 200 OK SSE error frame.
	if err := wire.CheckInitSupported(h.action, body.Init); err != nil {
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}

	// Mark the context so actions (such as agents) apply served-wire error
	// redaction outside dev mode.
	actionCtx := wire.WithServedAction(ctx, h.key)

	if stream {
		if h.cfg.streamManager != nil {
			h.serveDurableStream(actionCtx, w, r, body, start)
			return
		}
		h.serveStream(actionCtx, w, r, body, start)
		return
	}

	h.serveUnary(actionCtx, w, r, body, start)
}

func (h *Handler) serveUnary(ctx context.Context, w http.ResponseWriter, r *http.Request, body *wire.Request, start time.Time) {
	res, err := wire.RunActionWithOptionalInit(ctx, h.action, body.Data, body.Init, nil)
	if res.TraceID != "" {
		w.Header().Set(HeaderTraceID, res.TraceID)
	}
	if res.SpanID != "" {
		w.Header().Set(HeaderSpanID, res.SpanID)
	}
	if err != nil {
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}
	if err := writeResult(w, res.Output); err != nil {
		logger.Debug(ctx, "failed to write unary result", "error", err)
		return
	}
	logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))
}

func (h *Handler) serveStream(ctx context.Context, w http.ResponseWriter, r *http.Request, body *wire.Request, start time.Time) {
	sse := newSSEWriter(w)
	defer sse.stopHeartbeat()

	// Record trace IDs without committing HTTP 200 headers yet, so validation,
	// auth, and unknown-session failures return their real HTTP 4xx status.
	actionCtx := tracing.WithTelemetryCallback(ctx, sse.setTraceHeaders)
	sse.startHeartbeat(h.cfg.heartbeat)

	cb := func(_ context.Context, msg json.RawMessage) error {
		return sse.writeMessage(msg)
	}

	res, err := wire.RunActionWithOptionalInit(actionCtx, h.action, body.Data, body.Init, cb)
	sse.stopHeartbeat()

	if err != nil {
		if clientDisconnected(ctx, err) {
			h.logDisconnect(ctx, r, err, start)
			return
		}
		if !sse.isStarted() {
			if res.TraceID != "" {
				w.Header().Set(HeaderTraceID, res.TraceID)
			}
			if res.SpanID != "" {
				w.Header().Set(HeaderSpanID, res.SpanID)
			}
			h.handlePreStreamError(ctx, w, r, err, start)
			return
		}
		h.handleMidStreamError(ctx, sse, r, err, start)
		return
	}

	// Ensure trace headers are set even for custom actions that did not invoke
	// the telemetry callback during execution.
	if res.TraceID != "" || res.SpanID != "" {
		sse.setTraceHeaders(res.TraceID, res.SpanID)
	}

	if err := sse.writeResult(res.Output); err != nil {
		logger.Debug(ctx, "failed to write SSE result", "error", err)
		return
	}
	logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))
}

func (h *Handler) serveDurableStream(ctx context.Context, w http.ResponseWriter, r *http.Request, body *wire.Request, start time.Time) {
	streamID := base.NewUUID()
	storageID := h.scopedStreamID(streamID)
	durableStream, err := h.cfg.streamManager.Open(ctx, storageID)
	if err != nil {
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}

	w.Header().Set(wire.HeaderStreamID, streamID)
	sse := newSSEWriter(w)

	// Detach execution from the HTTP request lifecycle while preserving request
	// values (auth, logger, telemetry). WithStreamTimeout starts ticking only
	// if and when the client disconnects.
	detachCtx := newDetachTimeoutContext(context.WithoutCancel(ctx))
	runCtx := tracing.WithTelemetryCallback(detachCtx, sse.setTraceHeaders)
	sse.startHeartbeat(h.cfg.heartbeat)

	type runOutcome struct {
		res genkit.RunResult
		err error
	}
	done := make(chan runOutcome, 1)
	release := h.trackDetached()
	dw := newDurableWriter(detachCtx, durableStream, streamID)

	go func() {
		defer durableStream.Close()
		defer detachCtx.stop()

		var chunkSeq atomic.Int64
		cb := func(_ context.Context, msg json.RawMessage) error {
			seq := chunkSeq.Add(1)
			_ = sse.writeMessageWithID(strconv.FormatInt(seq, 10), msg)
			dw.write(msg)
			return nil
		}

		res, runErr := h.runRecovered(runCtx, body, cb)
		dw.closeAndWait()

		// runCtx is done when the run hit its post-disconnect timeout, and a
		// store that honors the context would then drop the terminal event,
		// leaving reconnecting clients without an end to the stream. Record it
		// on a fresh deadline that keeps the request's values.
		finishCtx, cancelFinish := context.WithTimeout(context.WithoutCancel(runCtx), streamFinishTimeout)
		var finishErr error
		if runErr != nil {
			finishErr = durableStream.Error(finishCtx, runErr)
		} else {
			finishErr = durableStream.Done(finishCtx, res.Output)
		}
		cancelFinish()
		if finishErr != nil {
			logger.Error(finishCtx, "failed to record the end of a durable stream",
				"streamID", streamID, "error", finishErr)
		}
		done <- runOutcome{res: res, err: runErr}
	}()

	select {
	case outcome := <-done:
		release()
		sse.stopHeartbeat()
		if outcome.err != nil {
			if !sse.isStarted() {
				w.Header().Del(wire.HeaderStreamID)
				if outcome.res.TraceID != "" {
					w.Header().Set(HeaderTraceID, outcome.res.TraceID)
				}
				if outcome.res.SpanID != "" {
					w.Header().Set(HeaderSpanID, outcome.res.SpanID)
				}
				h.handlePreStreamError(ctx, w, r, outcome.err, start)
				return
			}
			h.handleMidStreamError(ctx, sse, r, outcome.err, start)
			return
		}
		if outcome.res.TraceID != "" || outcome.res.SpanID != "" {
			sse.setTraceHeaders(outcome.res.TraceID, outcome.res.SpanID)
		}
		if err := sse.writeResult(outcome.res.Output); err != nil {
			logger.Debug(ctx, "failed to write SSE result", "error", err)
			return
		}
		logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))

	case <-ctx.Done():
		// Client disconnected: detach from w so the background goroutine never
		// touches the ResponseWriter after ServeHTTP returns, while continuing
		// to stream into durable storage bounded by WithStreamTimeout.
		sse.detach()
		if h.cfg.streamTimeout > 0 {
			detachCtx.startTimeout(h.cfg.streamTimeout)
		}
		h.logDisconnect(ctx, r, ctx.Err(), start)
		// No client is left to receive a failure of the detached run, so
		// report it here once it ends and hold Shutdown until it finishes.
		detachedReq := r.WithContext(context.WithoutCancel(ctx))
		go func() {
			defer release()
			if outcome := <-done; outcome.err != nil {
				h.reportError(detachedReq, "detached stream failed", outcome.err, start)
			}
		}()
	}
}

// runRecovered runs the action and turns a panic into an error. A durable run
// executes on its own goroutine, outside net/http's per-request recovery, so
// an unrecovered panic would end the process.
func (h *Handler) runRecovered(ctx context.Context, body *wire.Request, cb func(context.Context, json.RawMessage) error) (res genkit.RunResult, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = status.Errorf(status.ErrPanic, "panic in action %q: %v", h.action.Name(), p)
		}
	}()
	return wire.RunActionWithOptionalInit(ctx, h.action, body.Data, body.Init, cb)
}

func (h *Handler) subscribeToStream(ctx context.Context, w http.ResponseWriter, r *http.Request, streamID string, start time.Time) {
	var afterSeq int
	if raw := strings.TrimSpace(r.Header.Get(wire.HeaderLastEventID)); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			h.handlePreStreamError(ctx, w, r,
				status.PublicErrorf(status.ErrInvalidArgument, "invalid %s header", wire.HeaderLastEventID),
				start)
			return
		}
		afterSeq = n
	}

	events, unsubscribe, err := h.cfg.streamManager.Subscribe(ctx, h.scopedStreamID(streamID))
	if err != nil {
		if status.Of(err) == status.NotFound {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}
	defer unsubscribe()

	w.Header().Set(wire.HeaderStreamID, streamID)
	sse := newSSEWriter(w)
	defer sse.stopHeartbeat()

	if err := sse.start(); err != nil {
		logger.Debug(ctx, "failed to start SSE stream", "error", err)
		return
	}
	sse.startHeartbeat(h.cfg.heartbeat)

	var chunkSeq int
	for {
		select {
		case <-ctx.Done():
			h.logDisconnect(ctx, r, ctx.Err(), start)
			return
		case event, ok := <-events:
			if !ok {
				logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))
				return
			}
			switch event.Type {
			case genkitx.StreamEventChunk:
				chunkSeq++
				seq := event.Index
				if seq <= 0 {
					seq = chunkSeq
				}
				if seq <= afterSeq {
					continue
				}
				if err := sse.writeMessageWithID(strconv.Itoa(seq), event.Chunk); err != nil {
					logger.Debug(ctx, "failed to write SSE chunk", "error", err)
					return
				}
			case genkitx.StreamEventDone:
				sse.stopHeartbeat()
				if err := sse.writeResult(event.Output); err != nil {
					logger.Debug(ctx, "failed to write SSE result", "error", err)
					return
				}
				logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))
				return
			case genkitx.StreamEventError:
				// The run that failed reported this error when it ended;
				// replaying it to a reconnecting client is not a new failure.
				sse.stopHeartbeat()
				streamErr := event.Err
				if streamErr == nil {
					streamErr = errors.New("unknown error")
				}
				if err := sse.writeError(streamErr); err != nil {
					logger.Debug(ctx, "failed to write SSE error", "error", err)
				}
				return
			}
		}
	}
}

func (h *Handler) handlePreStreamError(ctx context.Context, w http.ResponseWriter, r *http.Request, err error, start time.Time) {
	if clientDisconnected(ctx, err) {
		h.logDisconnect(ctx, r, err, start)
		return
	}
	h.reportError(r, "request failed", err, start)
	WriteError(w, err)
}

func (h *Handler) handleMidStreamError(ctx context.Context, sse *sseWriter, r *http.Request, err error, start time.Time) {
	h.reportError(r, "streaming request failed", err, start)
	if werr := sse.writeError(err); werr != nil {
		logger.Debug(ctx, "failed to write SSE error", "error", werr)
	}
}

// reportError logs err and passes it to the WithOnError callback. A request
// the server rejects on purpose (see clientCaused) logs at debug level, so bad
// client input cannot flood the error log.
func (h *Handler) reportError(r *http.Request, msg string, err error, start time.Time) {
	log := logger.Error
	if clientCaused(err) {
		log = logger.Debug
	}
	log(r.Context(), msg,
		"method", r.Method,
		"path", r.URL.Path,
		"duration", time.Since(start).Round(time.Millisecond),
		"error", err)
	if h.cfg.onError != nil {
		h.cfg.onError(r, err)
	}
}

func (h *Handler) logDisconnect(ctx context.Context, r *http.Request, err error, start time.Time) {
	logger.Debug(ctx, "client disconnected",
		"method", r.Method,
		"path", r.URL.Path,
		"duration", time.Since(start).Round(time.Millisecond),
		"error", err)
}

// durableWriter persists streamed chunks asynchronously in FIFO order so live
// SSE delivery is not blocked on storage RPC latency, while guaranteeing all
// queued chunks finish writing before Done or Error is recorded.
type durableWriter struct {
	chunks chan json.RawMessage
	done   chan struct{}
}

func newDurableWriter(ctx context.Context, stream genkitx.StreamInput, streamID string) *durableWriter {
	dw := &durableWriter{
		chunks: make(chan json.RawMessage, durableWriteBufferSize),
		done:   make(chan struct{}),
	}
	go func() {
		defer close(dw.done)
		for chunk := range dw.chunks {
			if err := stream.Write(ctx, chunk); err != nil {
				logger.Warn(ctx, "failed to persist durable stream chunk",
					"streamID", streamID, "error", err)
			}
		}
	}()
	return dw
}

func (w *durableWriter) write(chunk json.RawMessage) {
	w.chunks <- slices.Clone(chunk)
}

func (w *durableWriter) closeAndWait() {
	close(w.chunks)
	<-w.done
}

// detachTimeoutContext is a context whose deadline begins only when
// startTimeout is called (on client disconnect), so a live connected stream is
// never cut off by WithStreamTimeout while a detached run is still bounded and
// fails with context.DeadlineExceeded.
type detachTimeoutContext struct {
	context.Context
	done     chan struct{}
	mu       sync.Mutex
	err      error
	deadline time.Time
	timer    *time.Timer
	stopped  bool
}

func newDetachTimeoutContext(parent context.Context) *detachTimeoutContext {
	return &detachTimeoutContext{
		Context: parent,
		done:    make(chan struct{}),
	}
}

func (c *detachTimeoutContext) startTimeout(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.stopped || c.err != nil || c.timer != nil {
		return
	}
	c.deadline = time.Now().Add(d)
	c.timer = time.AfterFunc(d, func() {
		c.mu.Lock()
		defer c.mu.Unlock()
		if c.stopped || c.err != nil {
			return
		}
		c.err = context.DeadlineExceeded
		close(c.done)
	})
}

func (c *detachTimeoutContext) stop() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.stopped = true
	if c.timer != nil {
		c.timer.Stop()
		c.timer = nil
	}
}

func (c *detachTimeoutContext) Deadline() (time.Time, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.deadline.IsZero() {
		return time.Time{}, false
	}
	return c.deadline, true
}

func (c *detachTimeoutContext) Done() <-chan struct{} {
	return c.done
}

func (c *detachTimeoutContext) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.err
}
