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
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"sync"
	"sync/atomic"
	"time"

	"github.com/google/uuid"

	"github.com/genkit-ai/genkit-go/v2/core/api"
	corex "github.com/genkit-ai/genkit-go/v2/core/exp"
	"github.com/genkit-ai/genkit-go/v2/core/logger"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/core/tracing"
	"github.com/genkit-ai/genkit-go/v2/internal/wire"
)

var requestID atomic.Int64

// NewHandler returns an [http.Handler] that serves the action a (a flow,
// prompt, model, agent, or any other action) over the Genkit HTTP wire
// protocol: a POST with a {"data": ...} body gets a {"result": ...} JSON
// response, or an SSE stream when the client asks for one. It panics if a is
// nil or an option is invalid.
//
// Mount it on any router at the path of your choice:
//
//	mux.Handle("POST /story", genkithttp.NewHandler(storyFlow))
func NewHandler(a api.Action, opts ...HandlerOption) http.Handler {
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
	return newActionHandler(a, cfg)
}

type actionHandler struct {
	action api.Action
	key    string
	cfg    handlerConfig
}

// isNil reports whether a is nil, including a typed nil pointer in the
// interface.
func isNil(a api.Action) bool {
	if a == nil {
		return true
	}
	v := reflect.ValueOf(a)
	return v.Kind() == reflect.Pointer && v.IsNil()
}

func newActionHandler(a api.Action, cfg handlerConfig) *actionHandler {
	return &actionHandler{
		action: a,
		key:    a.Desc().Key,
		cfg:    cfg,
	}
}

func (h *actionHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	log := logger.FromContext(r.Context()).With("reqId", requestID.Add(1))
	r = r.WithContext(logger.WithContext(r.Context(), log))
	ctx := r.Context()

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

	// Reconnect to an existing durable stream before decoding a request body,
	// since reconnect requests may omit or send an empty body.
	if stream {
		if streamID := r.Header.Get(HeaderStreamID); streamID != "" && h.cfg.streamManager != nil {
			h.subscribeToStream(ctx, w, r, streamID, start)
			return
		}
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

func (h *actionHandler) serveUnary(ctx context.Context, w http.ResponseWriter, r *http.Request, body *wire.Request, start time.Time) {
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

func (h *actionHandler) serveStream(ctx context.Context, w http.ResponseWriter, r *http.Request, body *wire.Request, start time.Time) {
	sse := newSSEWriter(w)
	defer sse.stopHeartbeat()

	var startOnce sync.Once
	startSSE := func(traceID, spanID string) {
		startOnce.Do(func() {
			_ = sse.startWithTraceHeaders(traceID, spanID)
			sse.startHeartbeat(h.cfg.heartbeat)
		})
	}

	actionCtx := tracing.WithTelemetryCallback(ctx, startSSE)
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
	if !sse.isStarted() && (res.TraceID != "" || res.SpanID != "") {
		startSSE(res.TraceID, res.SpanID)
		sse.stopHeartbeat()
	}

	if err := sse.writeResult(res.Output); err != nil {
		logger.Debug(ctx, "failed to write SSE result", "error", err)
		return
	}
	logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))
}

func (h *actionHandler) serveDurableStream(ctx context.Context, w http.ResponseWriter, r *http.Request, body *wire.Request, start time.Time) {
	streamID := uuid.New().String()
	durableStream, err := h.cfg.streamManager.Open(ctx, streamID)
	if err != nil {
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}

	w.Header().Set(HeaderStreamID, streamID)
	sse := newSSEWriter(w)

	// Detach execution from the HTTP request lifecycle while preserving request
	// values (auth, logger, telemetry), bounded by WithStreamTimeout.
	runCtx := context.WithoutCancel(ctx)
	var cancelTimeout context.CancelFunc
	if h.cfg.streamTimeout > 0 {
		runCtx, cancelTimeout = context.WithTimeout(runCtx, h.cfg.streamTimeout)
	}

	var startOnce sync.Once
	startSSE := func(traceID, spanID string) {
		startOnce.Do(func() {
			_ = sse.startWithTraceHeaders(traceID, spanID)
			sse.startHeartbeat(h.cfg.heartbeat)
		})
	}
	runCtx = tracing.WithTelemetryCallback(runCtx, startSSE)

	type runOutcome struct {
		res api.RunResult
		err error
	}
	done := make(chan runOutcome, 1)

	go func() {
		defer durableStream.Close()
		if cancelTimeout != nil {
			defer cancelTimeout()
		}

		cb := func(_ context.Context, msg json.RawMessage) error {
			_ = durableStream.Write(runCtx, msg)
			_ = sse.writeMessage(msg)
			return nil
		}

		res, runErr := h.runRecovered(runCtx, body, cb)

		// runCtx is done when the run hit its timeout, and a store that honors
		// the context would then drop the terminal event, leaving reconnecting
		// clients without an end to the stream. Record it on a fresh deadline
		// that keeps the request's values.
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
		sse.stopHeartbeat()
		if outcome.err != nil {
			if !sse.isStarted() {
				w.Header().Del(HeaderStreamID)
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
		if !sse.isStarted() && (outcome.res.TraceID != "" || outcome.res.SpanID != "") {
			startSSE(outcome.res.TraceID, outcome.res.SpanID)
			sse.stopHeartbeat()
		}
		if err := sse.writeResult(outcome.res.Output); err != nil {
			logger.Debug(ctx, "failed to write SSE result", "error", err)
			return
		}
		logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))

	case <-ctx.Done():
		// Client disconnected: detach from w so the background goroutine never
		// touches the ResponseWriter after ServeHTTP returns, while continuing
		// to stream into durable storage up to streamTimeout.
		sse.detach()
		h.logDisconnect(ctx, r, ctx.Err(), start)
		// No client is left to receive a failure of the detached run, so
		// report it here once it ends.
		detachedReq := r.WithContext(context.WithoutCancel(ctx))
		go func() {
			if outcome := <-done; outcome.err != nil {
				h.reportError(detachedReq, "detached stream failed", outcome.err, start)
			}
		}()
	}
}

// runRecovered runs the action and turns a panic into an error. A durable run
// executes on its own goroutine, outside net/http's per-request recovery, so
// an unrecovered panic would end the process.
func (h *actionHandler) runRecovered(ctx context.Context, body *wire.Request, cb func(context.Context, json.RawMessage) error) (res api.RunResult, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = status.Errorf(status.ErrPanic, "panic in action %q: %v", h.action.Name(), p)
		}
	}()
	return wire.RunActionWithOptionalInit(ctx, h.action, body.Data, body.Init, cb)
}

func (h *actionHandler) subscribeToStream(ctx context.Context, w http.ResponseWriter, r *http.Request, streamID string, start time.Time) {
	events, unsubscribe, err := h.cfg.streamManager.Subscribe(ctx, streamID)
	if err != nil {
		if status.Of(err) == status.NotFound {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		h.handlePreStreamError(ctx, w, r, err, start)
		return
	}
	defer unsubscribe()

	w.Header().Set(HeaderStreamID, streamID)
	sse := newSSEWriter(w)
	defer sse.stopHeartbeat()

	if err := sse.start(); err != nil {
		logger.Debug(ctx, "failed to start SSE stream", "error", err)
		return
	}
	sse.startHeartbeat(h.cfg.heartbeat)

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
			case corex.StreamEventChunk:
				if err := sse.writeMessage(event.Chunk); err != nil {
					logger.Debug(ctx, "failed to write SSE chunk", "error", err)
					return
				}
			case corex.StreamEventDone:
				sse.stopHeartbeat()
				if err := sse.writeResult(event.Output); err != nil {
					logger.Debug(ctx, "failed to write SSE result", "error", err)
					return
				}
				logger.Debug(ctx, "request finished", "duration", time.Since(start).Round(time.Millisecond))
				return
			case corex.StreamEventError:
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

func (h *actionHandler) handlePreStreamError(ctx context.Context, w http.ResponseWriter, r *http.Request, err error, start time.Time) {
	if clientDisconnected(ctx, err) {
		h.logDisconnect(ctx, r, err, start)
		return
	}
	h.reportError(r, "request failed", err, start)
	WriteError(w, err)
}

func (h *actionHandler) handleMidStreamError(ctx context.Context, sse *sseWriter, r *http.Request, err error, start time.Time) {
	h.reportError(r, "streaming request failed", err, start)
	if werr := sse.writeError(err); werr != nil {
		logger.Debug(ctx, "failed to write SSE error", "error", werr)
	}
}

// reportError logs err and passes it to the WithOnError callback. A request
// the server rejects on purpose (see clientCaused) logs at debug level, so bad
// client input cannot flood the error log.
func (h *actionHandler) reportError(r *http.Request, msg string, err error, start time.Time) {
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

func (h *actionHandler) logDisconnect(ctx context.Context, r *http.Request, err error, start time.Time) {
	logger.Debug(ctx, "client disconnected",
		"method", r.Method,
		"path", r.URL.Path,
		"duration", time.Since(start).Round(time.Millisecond),
		"error", err)
}
